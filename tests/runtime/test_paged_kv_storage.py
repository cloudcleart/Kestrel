"""Exercise the page pool independently of the later request/model tasks."""

import mlx.core as mx
import numpy as np
import pytest

from extensions import tiny_llm_ext
from tiny_llm.runtime.paged_kv_cache import TinyKvPagedPool


pytestmark = pytest.mark.course(week=3, day=3)


def chunk(length, dtype=mx.float32):
    key = mx.arange(2 * length * 4).reshape(1, 2, length, 4).astype(dtype)
    return key, key + 100


def assert_equal(actual, expected):
    np.testing.assert_array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_task_1_pool_slice_growth_and_reuse(dtype):
    pool = TinyKvPagedPool(page_size=4)
    expected = []
    for _ in range(5):
        page = pool.allocate_page()
        key, value = chunk(4, dtype)
        pool.write_page_slice(page, 0, key, value)
        expected.append((key, value))
    assert pool.num_pages == 5
    assert pool.capacity == 8
    assert pool.storage_growths == 2
    assert pool.copied_pages_on_growth == 4
    assert pool.copied_bytes_on_growth == 4 * 2 * 2 * 4 * 4 * (
        4 if dtype == mx.float32 else 2
    )
    assert pool.key_pages.shape == (5, 2, 4, 4)
    for page, (key, value) in enumerate(expected):
        actual_key, actual_value = pool.read_page(page)
        assert_equal(actual_key, key)
        assert_equal(actual_value, value)

    # A noncontiguous source must change only the destination slice.
    key, value = chunk(4, dtype)
    key, value = key[:, :, ::2, :] + 20, value[:, :, ::2, :] + 20
    pool.write_page_slice(2, 1, key, value)
    old_key, old_value = expected[2]
    assert_equal(
        pool.read_page(2)[0],
        mx.concatenate([old_key[:, :, :1], key, old_key[:, :, 3:]], axis=2),
    )
    assert_equal(
        pool.read_page(2)[1],
        mx.concatenate([old_value[:, :, :1], value, old_value[:, :, 3:]], axis=2),
    )
    assert_equal(pool.read_page(1)[0], expected[1][0])

    pool.free_page(2)
    assert pool.num_free_pages == 1
    assert pool.allocate_page() == 2
    assert pool.reused_page_allocations == 1
    assert pool.storage_growths == 2
    with pytest.raises(ValueError, match="live requests"):
        pool.reset()
    for page in range(5):
        pool.free_page(page)
    with pytest.raises(ValueError):
        pool.free_page(2)
    pool.reset()
    assert pool.capacity == pool.num_pages == pool.num_free_pages == 0
    assert (
        pool.storage_nbytes == pool.storage_growths == pool.copied_pages_on_growth == 0
    )
    assert pool.copied_bytes_on_growth == pool.reused_page_allocations == 0


def test_task_1_pool_rejects_invalid_writes_before_storage_changes():
    pool = TinyKvPagedPool(page_size=4)
    page = pool.allocate_page()
    key, value = chunk(2)
    pool.write_page_slice(page, 0, key, value)
    before = pool._snapshot_state()
    for target, start, k, v in [
        (page, -1, key, value),
        (page, 3, key, value),
        (9, 0, key, value),
        (page, 0, key, value[:, :, :1]),
        (page, 0, key.astype(mx.bfloat16), value.astype(mx.bfloat16)),
        (page, 0, key[:, :1], value[:, :1]),
    ]:
        with pytest.raises(ValueError):
            pool.write_page_slice(target, start, k, v)
        after = pool._snapshot_state()
        assert after[0] is before[0] and after[1] is before[1]
        assert after[2:] == before[2:]
    with pytest.raises(ValueError):
        pool.read_page(-1)
    with pytest.raises(ValueError):
        TinyKvPagedPool(page_size=0)


def test_task_1_pool_can_allocate_multiple_ids_before_writing():
    pool = TinyKvPagedPool(page_size=4)
    first = pool.allocate_page()
    key, value = chunk(4)
    pool.write_page_slice(first, 0, key, value)
    for _ in range(8):
        last = pool.allocate_page()
    pool.write_page_slice(last, 0, key + 1, value + 1)
    assert_equal(pool.read_page(first)[0], key)
    assert_equal(pool.read_page(last)[1], value + 1)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_task_1_primitive_aliases_storage_and_preserves_other_slots(dtype):
    pages = mx.zeros((3, 2, 4, 4), dtype=dtype)
    mx.eval(pages)
    values, _ = chunk(2, dtype)
    updated = tiny_llm_ext.paged_cache_update(pages, values, 1, 1)
    mx.eval(updated)
    assert_equal(updated[1:2, :, 1:3], values)
    assert_equal(pages, updated)  # The primitive mutates its owned state buffer.
    assert_equal(updated[0], mx.zeros((2, 4, 4)))
    assert_equal(updated[2], mx.zeros((2, 4, 4)))
    assert_equal(updated[1, :, 0], mx.zeros((2, 4)))
    assert_equal(updated[1, :, 3], mx.zeros((2, 4)))


def test_task_1_primitive_rejects_invalid_arguments():
    pages = mx.zeros((3, 2, 4, 4))
    values, _ = chunk(2)
    for page, start, source in [
        (-1, 0, values),
        (3, 0, values),
        (0, 3, values),
        (0, 0, values.astype(mx.float16)),
        (0, 0, values[0]),
    ]:
        with pytest.raises(RuntimeError):
            tiny_llm_ext.paged_cache_update(pages, source, page, start)
