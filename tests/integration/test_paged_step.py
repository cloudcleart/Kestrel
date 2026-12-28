"""Cross-layer commit, page lifetime and failure tests."""

import mlx.core as mx
import pytest

from tests.utils import tiny_qwen3_mlx_model
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.runtime.paged_kv_cache import OutOfPages, TinyKvPagedPool
from tiny_llm.serving.batch_kv_cache import BatchingKvCache


def model():
    return Qwen3PagedModel(
        tiny_qwen3_mlx_model(num_hidden_layers=3), page_size=2, unified_pages=True
    )


def test_once_per_page_and_release(monkeypatch):
    m = model()
    calls = []
    allocate = TinyKvPagedPool.allocate_page

    def count(pool):
        calls.append(1)
        return allocate(pool)

    monkeypatch.setattr(TinyKvPagedPool, "allocate_page", count)
    c = m.create_kv_cache()
    m(mx.array([[1, 2, 3]]), 0, c)
    assert len(calls) == 2
    assert all(layer.offset == 3 and layer.page_ids == [0, 1] for layer in c)
    old = c[0]._leases[1]
    for layer in c:
        layer.rewind(1)
    assert c[0].pool.free_page_ids == [1]
    m(mx.array([[4]]), 2, c)
    old.drop(m.page_coordinator, c[0].pool)
    assert c[0].pool.used_page_ids == {0, 1}
    for layer in c:
        layer.release()
        layer.release()
    assert all(p.free_page_ids == [0, 1] and not p.used_page_ids for p in m.page_pools)


def test_partial_failure_and_retry():
    m = model()
    a, b = m.create_kv_cache(), m.create_kv_cache()
    m(mx.array([[1]]), 0, a)
    m(mx.array([[2, 3]]), 0, b)
    original = m.layers_inner[1]

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        assert all(c.offset == 1 for c in a)
        raise RuntimeError("middle layer")

    m.layers_inner[1] = fail
    with pytest.raises(RuntimeError, match="middle layer"):
        m(mx.array([[4, 5, 6]]), 1, a)
    assert all(p.used_page_ids == {0, 1} for p in m.page_pools)
    assert all(c.offset == 2 for c in b)
    m.layers_inner[1] = original
    m(mx.array([[4, 5, 6]]), 1, a)
    assert all(c.offset == 4 for c in a)
    assert all(c.page_ids == [1] for c in b)


def test_batched_slots_and_limit():
    m = model()
    for p in m.page_pools:
        p.max_pages = 2
    batch = [BatchingKvCache(3, max_seq_len=8) for _ in m.page_pools]
    a, b = m.create_kv_cache(), m.create_kv_cache()
    for i, layer in enumerate(batch):
        layer.add_request(a[i], 0)
        layer.add_request(b[i], 2)
    m(mx.array([[1, 2], [0, 0], [3, 4]]), [0, 0, 0], batch)
    with pytest.raises(OutOfPages):
        m(mx.array([[1], [0], [3]]), [2, 0, 2], batch)
    assert all(c.offset == 2 for c in a + b)
    for layer in batch:
        layer.remove_request(0)
    m(mx.array([[0], [0], [3]]), [0, 0, 2], batch)
    assert all(c.page_ids == [1, 0] for c in b)


def test_device_failure_quarantines_pool(monkeypatch):
    m = model()
    c = m.create_kv_cache()

    def fail(*args):
        raise RuntimeError("device failed")

    monkeypatch.setattr(mx, "eval", fail)
    with pytest.raises(RuntimeError, match="device failed"):
        m(mx.array([[1]]), 0, c)
    assert all(layer.offset == 0 for layer in c)
    with pytest.raises(RuntimeError, match="rebuild"):
        m(mx.array([[1]]), 0, c)


def test_chunked_batch_matches_layer_local_generation():
    from tests.serving.test_chunked_prefill_materialization import Tokenizer
    from tiny_llm.serving.batch import batch_generate

    m = model()
    original = Qwen3PagedModel(m.mlx_model, page_size=2)

    def generate(instance):
        return sorted(
            batch_generate(
                instance,
                Tokenizer(),
                ["abc", "d", "efgh", "ij"],
                max_seq_len=7,
                batch_size=2,
                prefill_step=2,
            )
        )

    assert generate(m) == generate(original)
    assert all(not pool.used_page_ids for pool in m.page_pools)


def test_prefetch_close_rewinds_all_layers():
    from tiny_llm.runtime.generate import stream_tokens

    m = model()
    c = m.create_kv_cache()
    generator = stream_tokens(
        m, mx.array([1, 2]), max_tokens=5, eos_token_ids=set(), cache=c, prefetch=True
    )
    next(generator)
    generator.close()
    assert all(layer.offset == 2 and layer.page_ids == [0] for layer in c)
    assert all(p.used_page_ids == {0} for p in m.page_pools)


def test_different_request_or_wrong_offset_cannot_commit():
    m = model()
    a, b = m.create_kv_cache(), m.create_kv_cache()
    with pytest.raises(ValueError, match="Mismatched"):
        m(mx.array([[3]]), 0, [a[0], *b[1:]])
    with pytest.raises(ValueError, match="offset"):
        m(mx.array([[3]]), 1, a)
    assert not any(p.used_page_ids for p in m.page_pools)


def test_logits_match_through_growth_and_rewind():
    m = model()
    local = Qwen3PagedModel(m.mlx_model, page_size=2)
    a, b = m.create_kv_cache(), local.create_kv_cache()
    for n in (3, 4, 2, 7, 1):
        tokens = mx.arange(n)[None]
        x = m(tokens, a[0].offset, a)
        y = local(tokens, b[0].offset, b)
        assert mx.array_equal(x, y).item()
        for left, right in zip(a, b, strict=True):
            assert left.page_ids == right.page_ids
            assert left.pool.capacity == right.pool.capacity
            for lhs, rhs in zip(left.gather_dense(), right.gather_dense(), strict=True):
                assert mx.array_equal(lhs, rhs).item()
        if n == 7:
            for layer in a + b:
                layer.rewind(5)


def test_limit_of_smallest_layer_applies_before_first_write():
    m = model()
    m.page_pools[-1].max_pages = 2
    caches = m.create_kv_cache()
    for layer in caches:
        layer.prefill_token_budget = 5
    with pytest.raises(OutOfPages):
        m(mx.array([[1]]), 0, caches)
    assert all(not p.num_pages and not p.capacity for p in m.page_pools)


def test_release_cannot_recycle_in_flight_storage(monkeypatch):
    m = model()
    caches = m.create_kv_cache()
    m(mx.array([[1, 2]]), 0, caches)
    evaluate = mx.eval
    seen = []

    def observe(*args):
        seen.append(m.page_coordinator.active)
        with pytest.raises(RuntimeError, match="in-flight"):
            caches[0].release()
        assert all(c.offset == 2 for c in caches)
        assert all(p.used_page_ids == {0} for p in m.page_pools)
        return evaluate(*args)

    monkeypatch.setattr(mx, "eval", observe)
    m(mx.array([[3]]), 2, caches)
    assert seen and all(c.offset == 3 for c in caches)


def test_tail_reuses_shared_metadata_and_skips_allocator(monkeypatch):
    from tiny_llm.runtime import paged_step

    m = model()
    caches = m.create_kv_cache()
    m(mx.array([[1, 2, 3]]), 0, caches)
    first = caches[0]
    ids, lens, table = first.page_ids, first.page_lens, first.block_table()
    assert all(
        c._request is first._request and c._leases is first._leases for c in caches
    )
    assert all(c.page_ids is ids and c.page_lens is lens for c in caches)
    assert all(c.block_table() is table for c in caches)

    def unexpected(*args, **kwargs):
        pytest.fail("Tail decode must not clone pools or allocate pages")

    with monkeypatch.context() as patch:
        patch.setattr(paged_step, "copy", unexpected)
        patch.setattr(TinyKvPagedPool, "allocate_page", unexpected)
        m(mx.array([[4]]), 3, caches)
    assert all(c.offset == 4 and c.block_table() is table for c in caches)
    assert first.page_ids is ids and first.page_lens is lens and lens == [2, 2]
    m(mx.array([[5]]), 4, caches)
    assert first.block_table() is not table
    assert all(c.block_table() is first.block_table() for c in caches)


def test_tail_failure_does_not_publish_and_retry_matches():
    m = model()
    reference = Qwen3PagedModel(m.mlx_model, page_size=2)
    caches, other = m.create_kv_cache(), reference.create_kv_cache()
    m(mx.array([[1]]), 0, caches)
    reference(mx.array([[1]]), 0, other)
    layer = m.layers_inner[1]

    def fail(*args, **kwargs):
        layer(*args, **kwargs)
        raise RuntimeError("aborted tail")

    m.layers_inner[1] = fail
    with pytest.raises(RuntimeError, match="aborted tail"):
        m(mx.array([[2]]), 1, caches)
    assert all(c.offset == 1 and c.page_lens == [1] for c in caches)
    m.layers_inner[1] = layer
    assert mx.array_equal(
        m(mx.array([[3]]), 1, caches), reference(mx.array([[3]]), 1, other)
    ).item()


def test_batch_tail_reuses_table_until_slot_or_page_changes(monkeypatch):
    from tiny_llm.kernels import attention

    checks = []
    validate = attention._validate_page_table

    def record(table, lengths, *args):
        checks.append(lengths.tolist())
        return validate(table, lengths, *args)

    monkeypatch.setattr(attention, "_validate_page_table", record)
    m = model()
    a, b = m.create_kv_cache(), m.create_kv_cache()
    batch = [BatchingKvCache(2, max_seq_len=8) for _ in a]
    for layer, cache in zip(batch, a, strict=True):
        layer.add_request(cache, 0)
    m(mx.array([[1], [0]]), [0, 0], batch)
    table = m.page_coordinator.batch_table
    m(mx.array([[2], [0]]), [1, 0], batch)
    assert m.page_coordinator.batch_table is table
    m(mx.array([[3]]), 0, b)
    for layer, cache in zip(batch, b, strict=True):
        layer.add_request(cache, 1)
    m(mx.array([[4], [5]]), [2, 1], batch)
    assert m.page_coordinator.batch_table.tolist() == [[0, 2], [1, -1]]
    assert checks == [[1, 0], [2, 0], [1], [3, 2]]
    assert all(c.offset == 3 for c in a)
    assert all(c.offset == 2 for c in b)


def test_partial_rewind_blocks_forward_and_never_drops_page_twice():
    m = model()
    caches = m.create_kv_cache()
    m(mx.array([[1, 2, 3]]), 0, caches)
    caches[0].rewind(1)
    caches[0].rewind(1)
    with pytest.raises(ValueError, match="incomplete"):
        m(mx.array([[4]]), 3, caches)
    for cache in caches[1:]:
        cache.rewind(1)
    assert all(c.offset == 2 and c.page_ids == [0] for c in caches)
    assert all(c.pool.free_page_ids == [1] for c in caches)


@pytest.mark.parametrize("ahead", [True, False])
def test_prediction_and_cache_share_one_eval(monkeypatch, ahead):
    from tiny_llm.runtime.generate import stream_tokens

    m = model()
    caches = m.create_kv_cache()
    evaluate = mx.eval
    seen = []

    def observe(result, *buffers):
        assert result.shape == (1,) and result.dtype == mx.int32
        assert len(buffers) == 2 * len(caches)
        seen.append(caches[0].offset)
        evaluate(result, *buffers)

    monkeypatch.setattr(mx, "eval", observe)
    output = list(
        stream_tokens(
            m,
            mx.array([1, 2]),
            max_tokens=4,
            eos_token_ids=set(),
            cache=caches,
            prefetch=ahead,
        )
    )
    assert len(output) == 4
    assert seen == [0, 2, 3, 4]
    assert all(c.offset == 5 for c in caches)


def test_sampler_exception_aborts_pending_write():
    from tiny_llm.runtime.generate import stream_tokens

    m = model()
    caches = m.create_kv_cache()

    def fail(logprobs):
        assert logprobs.shape[-1] == m.vocab_size
        raise ValueError("sample failed")

    with pytest.raises(ValueError, match="sample failed"):
        next(
            stream_tokens(
                m,
                mx.array([1, 2]),
                max_tokens=2,
                eos_token_ids=set(),
                cache=caches,
                sampler=fail,
            )
        )
    assert all(c.offset == 0 and not c.pool.used_page_ids for c in caches)
    assert (
        len(
            list(
                stream_tokens(
                    m, mx.array([1, 2]), max_tokens=2, eos_token_ids=set(), cache=caches
                )
            )
        )
        == 2
    )


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_joint_sampling_preserves_slots_and_scores(grouped, mixed):
    from tiny_llm.runtime.sampler import greedy
    from tiny_llm.serving.engine import _sample_next_tokens

    m = model()
    original = Qwen3PagedModel(m.mlx_model, page_size=2)

    def choose(scores):
        return mx.argmin(scores, axis=-1).astype(mx.int32)

    def predict(instance):
        requests = [instance.create_kv_cache() for _ in range(2)]
        batch = [BatchingKvCache(3) for _ in instance.page_pools]
        for i, layer in enumerate(batch):
            layer.add_request(requests[0][i], 0)
            layer.add_request(requests[1][i], 2)
        return [
            _sample_next_tokens(
                instance,
                mx.array([[1], [0], [3]]),
                [i, 0, i],
                batch,
                [greedy, None, choose if mixed else greedy],
                grouped=grouped,
            )
            for i in range(3)
        ]

    actual = predict(m)
    assert actual == predict(original)
    assert all(row[1] == 0 for row in actual)


def test_joint_draft_verification_keeps_all_prediction_positions():
    from tiny_llm.runtime.generate import _greedy_step, _verify_draft

    m = model()
    original = Qwen3PagedModel(m.mlx_model, page_size=2)

    def verify(instance):
        cache = instance.create_kv_cache()
        token, offset = _greedy_step(instance, mx.array([1, 2]), 0, cache)
        result = _verify_draft(instance, token, mx.array([3, 4]), offset, cache)
        assert all(layer.offset == result.offset == 5 for layer in cache)
        return token.item(), result.matched_count, result.next_token.item()

    assert verify(m) == verify(original)


@pytest.mark.parametrize("unified", [True, False])
def test_page_table_checks_per_forward(monkeypatch, unified):
    from tiny_llm.kernels import attention

    m = Qwen3PagedModel(
        tiny_qwen3_mlx_model(num_hidden_layers=3), page_size=2, unified_pages=unified
    )
    caches = m.create_kv_cache()
    validate = attention._validate_page_table
    calls = []

    def record(table, lengths, *args):
        calls.append(lengths.item())
        return validate(table, lengths, *args)

    monkeypatch.setattr(attention, "_validate_page_table", record)
    for offset in range(4):
        m(mx.array([[1]]), offset, caches)
    assert calls == [n for n in range(1, 5) for _ in range(1 if unified else 3)]


def test_shared_validation_rejects_corrupt_table_and_retries(monkeypatch):
    from tiny_llm.runtime.paged_step import _Step

    m = model()
    caches = m.create_kv_cache()
    plan = _Step._plan_append

    def corrupt(step, batch):
        plan(step, batch)
        step.table = mx.array([[0, 0]])

    with monkeypatch.context() as patch:
        patch.setattr(_Step, "_plan_append", corrupt)
        with pytest.raises(ValueError, match="aliased"):
            m(mx.array([[1, 2, 3]]), 0, caches)
    assert all(c.offset == 0 and not c.pool.used_page_ids for c in caches)
    m(mx.array([[1, 2, 3]]), 0, caches)
    assert all(c.offset == 3 for c in caches)


@pytest.mark.parametrize("change", ["table", "lengths", "pages", "dtype"])
def test_shared_validation_still_checks_later_layers(monkeypatch, change):
    from tiny_llm.runtime.paged_step import _TailLayer

    m = model()
    caches = m.create_kv_cache()
    m(mx.array([[1]]), 0, caches)
    update = _TailLayer.update_and_fetch_paged

    def changed(layer, *args, **kwargs):
        data = update(layer, *args, **kwargs)
        if layer.pool is m.page_pools[1]:
            if change == "table":
                data.block_table = mx.array([[99]])
            elif change == "lengths":
                data.context_lens = mx.array([99])
            elif change == "pages":
                data.key_pages = data.key_pages[:0]
                data.value_pages = data.value_pages[:0]
            else:
                data.key_pages = data.key_pages.astype(mx.int32)
        return data

    with monkeypatch.context() as patch:
        patch.setattr(_TailLayer, "update_and_fetch_paged", changed)
        with pytest.raises(ValueError, match="Inconsistent|dtype"):
            m(mx.array([[2]]), 1, caches)
    assert all(c.offset == 1 for c in caches)
    m(mx.array([[2]]), 1, caches)
    assert all(c.offset == 2 for c in caches)
