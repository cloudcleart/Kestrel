"""Single-request lookahead and sampling regressions."""

from unittest.mock import Mock

import mlx.core as mx
import numpy as np
import pytest

from tiny_llm.runtime.generate import stream_tokens
from tiny_llm.runtime.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool
from tiny_llm.runtime.sampler import make_sampler


class CountingModel:
    """Append actual paged KV data and predict the next integer."""

    def __init__(self, fail_at=None):
        """Set up a two-position page boundary."""
        self.pool = TinyKvPagedPool(page_size=2)
        self.calls = []
        self.fail_at = fail_at

    def create_kv_cache(self):
        """Return one fresh request."""
        return [TinyKvPagedCache(self.pool)]

    def __call__(self, tokens, offset, caches, logits_to_keep):
        """Make each prediction depend on the latest page write."""
        self.calls.append(offset)
        layer = caches[0]
        assert layer.offset == offset
        x = mx.broadcast_to(
            tokens[:, None, :, None].astype(mx.float32), (1, 1, tokens.size, 4)
        )
        layer.update_and_fetch_paged(x, x)
        if offset == self.fail_at:
            raise RuntimeError("forward failed")
        keys, _ = layer.gather_dense()
        return (mx.arange(16) == keys[:, :, -1, :1] + 1).astype(mx.bfloat16)


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize(
    "limit,eos,expected",
    [(1, set(), [2]), (6, {2}, []), (6, {4}, [2, 3]), (5, set(), [2, 3, 4, 5, 6])],
)
def test_predictions_and_committed_cache(ahead, limit, eos, expected):
    """Never commit speculative KV or submit beyond a known limit."""
    model = CountingModel()
    cache = model.create_kv_cache()
    output = list(
        stream_tokens(
            model,
            mx.array([0, 1]),
            cache=cache,
            prefetch=ahead,
            eos_token_ids=eos,
            max_tokens=limit,
            sampler=make_sampler(),
        )
    )
    assert output == expected
    committed = 2 + len(expected) - int(len(expected) == limit)
    assert cache[0].offset == committed
    assert cache[0].gather_dense()[0][0, 0, :, 0].tolist() == list(range(committed))
    assert len(model.calls) == min(limit, len(expected) + 1 + int(ahead))
    cache[0].release()
    assert not model.pool.used_page_ids


def test_early_close_drains_before_rewind(monkeypatch):
    """An abandoned lookahead must not leak into a reused page."""
    model = CountingModel()
    layer = model.create_kv_cache()[0]
    sync = Mock(wraps=mx.synchronize)
    monkeypatch.setattr(mx, "synchronize", sync)
    stream = stream_tokens(
        model, mx.array([0, 1]), cache=[layer], eos_token_ids=set(), prefetch=True
    )
    assert next(stream) == 2
    assert model.calls == [0, 2]
    original = mx.default_stream(mx.default_device())
    with mx.stream(mx.cpu):
        stream.close()
    sync.assert_called_once_with(original)
    assert layer.offset == 2 and len(model.pool.used_page_ids) == 1
    layer.release()
    assert list(
        stream_tokens(
            model, mx.array([5, 6]), eos_token_ids=set(), max_tokens=2, prefetch=True
        )
    ) == [7, 8]
    assert not model.pool.used_page_ids


def test_non_rewindable_borrowed_cache_stays_synchronous():
    """A caller without rollback support must never see a speculative step."""
    model = Mock(return_value=mx.array([[[0.0, 1.0]]]))
    stream = stream_tokens(
        model, mx.array([0]), cache=[object()], eos_token_ids=set(), prefetch=True
    )
    assert next(stream) == 1
    stream.close()
    model.assert_called_once()


@pytest.mark.parametrize("owned", [True, False])
def test_partial_forward_failure(owned):
    """Roll back partial writes and drain the previous prediction on failure."""
    model = CountingModel(fail_at=2)
    cache = None if owned else model.create_kv_cache()
    with pytest.raises(RuntimeError, match="forward failed"):
        list(
            stream_tokens(
                model, mx.array([0, 1]), cache=cache, eos_token_ids=set(), prefetch=True
            )
        )
    assert not model.pool.used_page_ids


def test_sampler_stays_synchronous_and_receives_logprobs():
    """Early close must not invoke a user sampler for a second token."""
    model = CountingModel()
    sampler = Mock(return_value=mx.array([3]))
    stream = stream_tokens(
        model, mx.array([0, 1]), sampler=sampler, eos_token_ids=set(), prefetch=True
    )
    assert next(stream) == 3
    stream.close()
    sampler.assert_called_once()
    assert mx.exp(sampler.call_args.args[0]).sum().item() == pytest.approx(1, abs=0.02)
    assert not model.pool.used_page_ids


@pytest.mark.parametrize("sampler", [None, make_sampler()])
def test_greedy_uses_original_bfloat16_order(sampler):
    """Do not introduce artificial ties by subtracting a rounded normalizer."""
    x = mx.array([[0.0, 0.001, 0.001]], dtype=mx.bfloat16)
    assert mx.argmax(x - mx.logsumexp(x)).item() == 0
    model = Mock(return_value=x[:, None, :])
    model.create_kv_cache.return_value = []
    assert list(
        stream_tokens(
            model, mx.array([0]), max_tokens=1, eos_token_ids=set(), sampler=sampler
        )
    ) == [1]


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize(
    "k,p,expected",
    [
        (2, 0.99, [0, 0.25, 0.25, 0.5]),
        (2, None, [0, 0.25, 0.25, 0.5]),
        (None, 0.45, [0, 0, 0, 1]),
        (5, 0.45, [0, 0, 0, 1]),
        (1, 0.9, [0, 0, 0, 1]),
    ],
)
def test_nucleus_distribution_and_boundary_ties(k, p, expected, compact):
    """Both cutoff ties survive when k=2 and p permits all three tokens."""
    mx.random.seed(43)
    logits = mx.log(mx.array([0.0001, 1.0, 1.0, 2.0])) * 0.7
    draws = make_sampler(temp=0.7, top_k=k, top_p=p, compact=compact)(
        mx.broadcast_to(logits, (4096, 4))
    )
    actual = np.bincount(np.asarray(draws), minlength=4) / 4096
    np.testing.assert_allclose(actual, expected, atol=0.035)


def test_compact_maps_sorted_ids_back_to_vocabulary():
    """Each row has different winning positions and the scalar case also works."""
    x = mx.array([[0.0, 2.0, -5.0, 5.0], [6.0, -2.0, 3.0, 0.0]])
    sample = make_sampler(temp=1, top_k=2, top_p=0.5)
    assert sample(x).tolist() == [3, 0]
    assert sample(x[0]).item() == 3


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize("limit,pages", [(1, 1), (3, 2), (4, 3), (10, 6)])
def test_token_budget_reserves_only_cached_positions(ahead, limit, pages):
    """The final prediction never needs a KV position, even with prefetch."""
    model = CountingModel()
    cache = model.create_kv_cache()
    output = stream_tokens(
        model,
        mx.array([0, 1]),
        max_tokens=limit,
        cache=cache,
        eos_token_ids=set(),
        prefetch=ahead,
    )
    assert next(output) == 2
    assert model.pool.capacity == pages
    assert cache[0].num_pages == (2 if ahead and limit > 1 else 1)
    assert list(output) == list(range(3, limit + 2))
    assert cache[0].offset == limit + 1
    assert model.pool.storage_growths == 1
    assert model.pool.copied_bytes_on_growth == 0
    cache[0].release()
    assert not model.pool.used_page_ids


def test_early_eos_and_warm_pool_budget():
    """Unused capacity remains reusable and never counts as live pages."""
    model = CountingModel()
    for limit, expected_capacity in [(10, 6), (1, 6), (12, 7)]:
        output = stream_tokens(
            model, mx.array([0, 1]), max_tokens=limit, eos_token_ids={2}
        )
        assert list(output) == []
        assert model.pool.capacity == expected_capacity
        assert model.pool.num_pages == model.pool.num_free_pages == 1


def test_unbounded_stream_keeps_dynamic_growth():
    """A missing output limit keeps the geometric allocation strategy."""
    model = CountingModel()
    assert list(stream_tokens(model, mx.array([0, 1]), eos_token_ids={10})) == list(
        range(2, 10)
    )
    assert model.pool.capacity == 8
    assert model.pool.storage_growths == 2
