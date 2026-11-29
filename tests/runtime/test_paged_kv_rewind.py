"""Paged request lifecycle and transactional batch regression tests."""

import mlx.core as mx
import numpy as np
import pytest

from tiny_llm.serving.batch_kv_cache import BatchingKvCache
from tiny_llm.runtime.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool


pytestmark = pytest.mark.course(week=3, day=3)


def chunk(length, base=0):
    key = mx.arange(length * 8).reshape(1, 2, length, 4).astype(mx.float32) + base
    return key, key + 100


def check(cache, key, value):
    actual_key, actual_value = cache.gather_dense()
    np.testing.assert_array_equal(np.array(actual_key), np.array(key))
    np.testing.assert_array_equal(np.array(actual_value), np.array(value))
    assert sum(cache.page_lens) == cache.offset == key.shape[2]


def test_task_2_rewind_append_release_isolates_requests():
    pool = TinyKvPagedPool(page_size=4)
    first, second = TinyKvPagedCache(pool), TinyKvPagedCache(pool)
    k, v = chunk(9)
    other_k, other_v = chunk(3, 500)
    first.update_and_fetch_paged(k, v)
    second.update_and_fetch_paged(other_k, other_v)
    first.materialize()
    first.rewind(3)
    tail_k, tail_v = chunk(5, 1000)
    first.update_and_fetch_paged(tail_k, tail_v)
    check(
        first,
        mx.concatenate([k[:, :, :6], tail_k], axis=2),
        mx.concatenate([v[:, :, :6], tail_v], axis=2),
    )
    check(second, other_k, other_v)
    first.rewind(first.offset)
    first.release()
    assert first.page_ids == first.page_lens == []
    assert first.offset == 0
    assert pool.used_page_ids == set(second.page_ids)
    check(second, other_k, other_v)


def test_task_2_failed_append_preserves_materialized_prefix(monkeypatch):
    pool = TinyKvPagedPool(page_size=4)
    cache = TinyKvPagedCache(pool)
    k, v = chunk(3)
    cache.update_and_fetch_paged(k, v)
    cache.materialize()
    before = (cache._snapshot_state(), pool._snapshot_state())
    original = pool.write_page_slice
    count = 0

    def failing_write(*args):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected")
        original(*args)
        cache.materialize()

    monkeypatch.setattr(pool, "write_page_slice", failing_write)
    with pytest.raises(RuntimeError, match="injected"):
        cache.update_and_fetch_paged(*chunk(5, 900))
    assert cache.page_ids == before[0][0]
    assert cache.page_lens == before[0][1]
    assert pool._snapshot_state()[2:] == before[1][2:]
    check(cache, k, v)
    monkeypatch.setattr(pool, "write_page_slice", original)
    new_k, new_v = chunk(2, 200)
    cache.update_and_fetch_paged(new_k, new_v)
    check(cache, mx.concatenate([k, new_k], axis=2), mx.concatenate([v, new_v], axis=2))


def test_task_2_batch_metadata_and_rollback(monkeypatch):
    pool = TinyKvPagedPool(page_size=4)
    first, second = TinyKvPagedCache(pool), TinyKvPagedCache(pool)
    k, v = chunk(3)
    first.update_and_fetch_paged(k, v)
    second.update_and_fetch_paged(k[:, :, :1], v[:, :, :1])
    first.materialize()
    batch = BatchingKvCache(3, max_seq_len=10)
    batch.add_request(first, 0)
    batch.add_request(second, 2)
    keys, values = chunk(1, 200)
    keys, values = mx.repeat(keys, 3, axis=0), mx.repeat(values, 3, axis=0)
    original = second.update_and_fetch_paged

    def fail(*args, **kwargs):
        first.materialize()
        raise RuntimeError("injected batch failure")

    monkeypatch.setattr(second, "update_and_fetch_paged", fail)
    with pytest.raises(RuntimeError, match="injected batch"):
        batch.update_and_fetch_paged(keys, values)
    assert batch.HD is None
    check(first, k, v)
    check(second, k[:, :, :1], v[:, :, :1])
    monkeypatch.setattr(second, "update_and_fetch_paged", original)
    meta = batch.update_and_fetch_paged(keys, values)
    assert meta.context_lens.tolist() == [4, 0, 2]
    assert meta.block_table.tolist() == [first.page_ids, [-1], second.page_ids]
    assert batch.last_batch_bytes == 0
    batch.remove_request(0)
    assert first.offset == 0
    assert pool.used_page_ids == set(second.page_ids)
