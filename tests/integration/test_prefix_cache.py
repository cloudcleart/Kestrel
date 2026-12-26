"""Cross-request prompt reuse with real paged writes on a tiny Qwen3 model."""

import mlx.core as mx
import pytest

from tests.utils import tiny_qwen3_mlx_model
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.runtime.paged_kv_cache import OutOfPages
from tiny_llm.runtime.prefix_cache import PrefixCache
from tiny_llm.serving import SamplingParams, ServingEngine


def model():
    return Qwen3PagedModel(
        tiny_qwen3_mlx_model(num_hidden_layers=3), page_size=2, unified_pages=True
    )


def release(caches):
    for c in caches:
        c.release()


def prefill(m, tokens, index=None):
    caches = m.create_kv_cache()
    start = index.attach(caches, tokens) if index else 0
    for i in range(start, len(tokens), 2):
        logits = m(mx.array([tokens[i : i + 2]]), i, caches, logits_to_keep=1)
    if index:
        index.publish(caches, tokens)
    return caches, start, logits


def test_two_readers_rewind_retry_and_exact_logits():
    m = model()
    index = PrefixCache(m.page_coordinator, 8)
    a, _, _ = prefill(m, [1, 2, 3, 4, 5], index)
    b, hit, out = prefill(m, [1, 2, 3, 4, 6], index)
    assert hit == 4 and a[0].page_ids[:2] == b[0].page_ids[:2]
    assert a[0].page_ids[2] != b[0].page_ids[2]
    assert a[0]._leases[0] is not b[0]._leases[0]
    ref, _, expected = prefill(m, [1, 2, 3, 4, 6])
    assert mx.array_equal(out, expected).item()
    with pytest.raises(ValueError, match="shared prefix"):
        a[0].rewind(2)
    for c in a:
        c.rewind(1)
    m(mx.array([[9]]), 4, a)
    release(a)
    index.clear()
    assert len(index.pages) == 2
    assert mx.array_equal(m(mx.array([[7]]), 5, b), m(mx.array([[7]]), 5, ref)).item()
    release(b)
    release(ref)
    index.clear()
    assert not any(p.used_page_ids for p in m.page_pools)


@pytest.mark.parametrize(
    "tokens,expected",
    [
        ([1], 0),
        ([1, 2], 0),
        ([1, 2, 3, 4], 2),
        ([1, 2, 3, 4, 5], 4),
        ([1, 7, 3, 4, 5], 0),
        ([1, 2, 8, 4, 5], 2),
    ],
)
def test_partial_and_exact_page_hits(tokens, expected):
    m = model()
    index = PrefixCache(m.page_coordinator, 8)
    release(prefill(m, [1, 2, 3, 4], index)[0])
    c, hit, out = prefill(m, tokens, index)
    assert hit == expected
    ref, _, cold = prefill(m, tokens)
    assert mx.array_equal(out, cold).item()
    release(c)
    release(ref)
    index.clear()


def test_lru_reclaims_before_growth_and_never_evicts_pinned_pages():
    m = model()
    for p in m.page_pools:
        p.max_pages = 3
    index = PrefixCache(m.page_coordinator, 3)
    a, _, _ = prefill(m, [1, 2], index)
    release(prefill(m, [3, 4, 5, 6], index)[0])
    b, hit, _ = prefill(m, [7, 8], index)
    assert not hit and b[0].page_ids == [2]
    c = m.create_kv_cache()
    assert index.attach(c, [3, 4, 5, 6, 7]) == 2
    with pytest.raises(OutOfPages):
        m(mx.array([[1]]), 2, c)
    assert c[0].offset == 2
    release(b)
    m(mx.array([[1]]), 2, c)
    assert c[0].page_ids == [1, 2]
    release(c)
    release(a)
    index.clear()
    assert not any(p.used_page_ids for p in m.page_pools)


def test_exact_tokens_handle_hash_collision_and_isolate_domains():
    class Token(int):
        def __hash__(self):
            return 1

    m = model()
    index = PrefixCache(m.page_coordinator, 2)
    tokens = [Token(1), Token(2)]
    c = m.create_kv_cache()
    m(mx.array([[1, 2]]), 0, c)
    index.publish(c, tokens)
    release(c)
    assert hash(tuple(tokens)) == hash((Token(1), Token(3)))
    assert index.attach(c, [Token(1), Token(3), 4]) == 0
    other = PrefixCache(m.page_coordinator, 2)
    assert other.attach(c, tokens + [4]) == 0
    with pytest.raises(ValueError, match="fresh request"):
        index.attach(model().create_kv_cache(), tokens + [4])
    assert index.attach(c, tokens + [4]) == 2
    release(c)
    index.clear()


class _Detokenizer:
    text = ""

    def add_token(self, token):
        self.text += str(token)

    def finalize(self):
        pass


class _Tokenizer:
    eos_token_id = 999
    detokenizer = _Detokenizer()

    def encode(self, text, **kwargs):
        return list(map(int, text))


def engine(m, **options):
    return ServingEngine(
        m,
        _Tokenizer(),
        max_batch_size=2,
        prefill_step=2,
        prefix_cache_pages=4,
        **options,
    )


def test_cancel_during_prefill_and_decode_never_publishes_private_tokens():
    m = model()
    with engine(m) as e:
        first = e.submit("12345")
        e.step()
        assert e.cancel(first) and not e.prefix_cache.pages
        e.generate("12345", SamplingParams(max_tokens=1))
        second = e.submit("1234567")
        assert not e.step()
        assert e._pending_prefill.kv_cache[0].shared_len == 4
        assert e.cancel(second)
        third = e.submit("12345")
        e.step()
        assert e.cancel(third)
        assert len(e.prefix_cache.pages) == 2
        assert all(not p.readers for p in e.prefix_cache.pages.values())
        e.generate("98765", SamplingParams(max_tokens=1, temperature=0.7))
        # Non-greedy requests can evict idle pages but must not publish their own.
        assert all(
            page.tokens in ((1, 2), (3, 4)) for page in e.prefix_cache.pages.values()
        )
    assert not any(p.used_page_ids for p in m.page_pools)


def test_failed_prefill_releases_hits_without_publishing_suffix(monkeypatch):
    m = model()
    with engine(m) as e:
        e.generate("123", SamplingParams(max_tokens=1))

        def fail(*args, **kwargs):
            raise RuntimeError("interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(m, "_forward", fail)
            with pytest.raises(RuntimeError, match="interrupted"):
                e.generate("12345", SamplingParams(max_tokens=1))
        assert len(e.prefix_cache.pages) == 1
        assert not next(iter(e.prefix_cache.pages.values())).readers
        assert e.generate("12345", SamplingParams(max_tokens=1)).prompt_tokens == 5


def test_cache_configuration_and_disabled_default():
    m = model()
    with ServingEngine(m, _Tokenizer(), prefill_step=2) as e:
        assert e.prefix_cache is None
    with pytest.raises(ValueError, match="unified"):
        engine(Qwen3PagedModel(m.mlx_model))
    with pytest.raises(ValueError, match="divide"):
        ServingEngine(m, _Tokenizer(), prefill_step=3, prefix_cache_pages=1)


def test_concurrent_slots_keep_shared_prefix_when_one_is_cancelled():
    m = model()
    with engine(m) as e:
        a = e.submit("12345")
        for _ in range(3):
            e.step()
        b = e.submit("12346")
        e.step()
        left, right = e._decode_slots
        assert left.kv_cache[0].page_ids[:2] == right.kv_cache[0].page_ids[:2]
        assert left.kv_cache[0].page_ids[2] != right.kv_cache[0].page_ids[2]
        assert e.cancel(a)
        assert all(page.readers == 1 for page in e.prefix_cache.pages.values())
        assert e.step()[0].request_id == b
        assert e.cancel(b)
    assert not any(p.used_page_ids for p in m.page_pools)


def test_budget_evicts_least_recently_used_branch():
    m = model()
    index = PrefixCache(m.page_coordinator, 2)
    for pair in ([1, 2], [3, 4]):
        release(prefill(m, pair, index)[0])
    c = m.create_kv_cache()
    assert index.attach(c, [1, 2, 5]) == 2
    release(c)
    release(prefill(m, [5, 6], index)[0])
    assert index.attach(c, [3, 4, 7]) == 0
    assert index.attach(c, [1, 2, 8]) == 2
    release(c)
    index.clear()


def test_prefix_budget_is_lazy_and_respects_the_smallest_layer_limit():
    m = model()
    m.page_pools[-1].max_pages = 5
    index = PrefixCache(m.page_coordinator, 16, max_batch_size=4)
    assert all(p.capacity == 0 for p in m.page_pools)
    for token in range(6):
        c, _, _ = prefill(m, [token, token], index)
        release(c)
        assert all(p.capacity == (4 if token < 4 else 5) for p in m.page_pools)
    assert len(index.pages) == 5
    assert (None, (0, 0)) not in index.pages
    assert (None, (1, 1)) in index.pages
    index.clear()
    assert all(not p.used_page_ids for p in m.page_pools)


def test_long_request_can_exceed_prefix_target_and_keeps_explicit_reservation():
    m = model()
    index = PrefixCache(m.page_coordinator, 1)
    c = m.create_kv_cache()
    index.attach(c, [1, 2])
    c[0].prefill_token_budget = 10
    m(mx.array([[1, 2]]), 0, c)
    assert all(p.capacity == 5 for p in m.page_pools)
    release(c)
    c, _, _ = prefill(m, list(range(13)), index)
    assert all(p.capacity >= 7 for p in m.page_pools)
    assert c[0].shared_len == 2 and c[0].offset == 13
    release(c)
    index.clear()


def test_failed_growth_preserves_idle_history_and_retry(monkeypatch):
    m = model()
    index = PrefixCache(m.page_coordinator, 5, max_batch_size=2)
    for token in range(4):
        release(prefill(m, [token, token], index)[0])
    c = m.create_kv_cache()
    assert index.attach(c, [7, 8]) == 0
    forward = m._forward

    def fail(*args):
        forward(*args)
        raise RuntimeError("failed after growing storage")

    with monkeypatch.context() as patch:
        patch.setattr(m, "_forward", fail)
        with pytest.raises(RuntimeError, match="failed after growing"):
            m(mx.array([[7, 8]]), 0, c)
    assert c[0].offset == 0
    assert len(index.pages) == 4
    assert all(p.capacity == 4 and len(p.used_page_ids) == 4 for p in m.page_pools)
    m(mx.array([[7, 8]]), 0, c)
    assert all(p.capacity == 7 for p in m.page_pools)
    release(c)
    cached, hit, logits = prefill(m, [0, 0, 5], index)
    assert hit == 2
    ref, _, expected = prefill(m, [0, 0, 5])
    assert mx.array_equal(logits, expected).item()
    release(cached)
    release(ref)
    index.clear()
