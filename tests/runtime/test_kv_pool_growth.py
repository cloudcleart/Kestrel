"""Regression tests for warm, shared and capacity-limited KV pools."""

import mlx.core as mx
import pytest

from tiny_llm.runtime.paged_kv_cache import (
    OutOfPages,
    TinyKvPagedCache,
    TinyKvPagedPool,
)


def append(cache, size, marker=1):
    """Append recognizable KV data and force pending device writes."""
    x = mx.full((1, 2, size, 4), marker, dtype=mx.float32)
    cache.update_and_fetch_paged(x, -x)
    cache.materialize()


@pytest.mark.parametrize("budget", [None, 38])
def test_released_pages_are_not_copied(budget):
    pool = TinyKvPagedPool(page_size=4)
    cache = TinyKvPagedCache(pool)
    append(cache, 16)
    cache.release()
    cache.prefill_token_budget = budget
    append(cache, 36, 2)
    assert pool.storage_growths == 2
    assert pool.copied_bytes_on_growth == 0
    assert pool.capacity == (16 if budget is None else 10)
    assert cache.num_pages == 9
    assert mx.all(cache.gather_dense()[0] == 2).item()


def test_shared_pool_preserves_live_prefix_only():
    pool = TinyKvPagedPool(page_size=4)
    first, second = TinyKvPagedCache(pool), TinyKvPagedCache(pool)
    append(first, 4)
    append(second, 12, 2)
    second.release()
    append(second, 32, 3)
    assert pool.copied_pages_on_growth == 1
    assert set(first.page_ids).isdisjoint(second.page_ids)
    for cache, marker in [(first, 1), (second, 3)]:
        key, value = cache.gather_dense()
        assert mx.all(key == marker).item()
        assert mx.all(value == -marker).item()


def test_pool_limit_rolls_back_and_allows_reuse():
    pool = TinyKvPagedPool(page_size=4, max_pages=3)
    first, second = TinyKvPagedCache(pool), TinyKvPagedCache(pool)
    append(first, 5)
    assert pool.capacity == 3
    second.prefill_token_budget = 8
    with pytest.raises(OutOfPages):
        append(second, 1)
    assert not second.page_ids
    with pytest.raises(OutOfPages):
        append(first, 8, 2)
    assert first.offset == 5 and first.page_lens == [4, 1]
    assert pool.used_page_ids == {0, 1}
    assert mx.all(first.gather_dense()[0] == 1).item()
    first.release()
    append(second, 8, 3)
    assert pool.capacity == 3
    assert mx.all(second.gather_dense()[0] == 3).item()


def test_random_pool_reuse_and_failure_preserve_request_contents():
    """Exercise fragmented pools with mixed appends, releases and rewinds."""
    import random

    rng = random.Random(42)
    pool = TinyKvPagedPool(page_size=4, max_pages=12)
    caches = [TinyKvPagedCache(pool) for _ in range(4)]
    expected = [[] for _ in caches]
    for step in range(1, 81):
        index = rng.randrange(len(caches))
        cache = caches[index]
        history = expected[index]
        if history and rng.random() < 0.4:
            count = rng.randint(1, len(history))
            cache.rewind(count)
            del history[-count:]
        else:
            size = rng.randint(1, 10)
            needed = (len(history) + size + 3) // 4 - cache.num_pages
            if needed + len(pool.used_page_ids) > 12:
                with pytest.raises(OutOfPages):
                    append(cache, size, step)
            else:
                append(cache, size, step)
                history.extend([step] * size)

        ids = [page for c in caches for page in c.page_ids]
        assert len(ids) == len(set(ids))
        assert set(ids) == pool.used_page_ids
        assert (
            len(ids) + len(pool.free_page_ids) == pool.num_pages <= pool.capacity <= 12
        )
        for c, values in zip(caches, expected, strict=True):
            assert c.offset == len(values)
            if values:
                assert c.gather_dense()[0][0, 0, :, 0].tolist() == values
