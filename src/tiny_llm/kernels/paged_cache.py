"""Paged KV-cache physical page update kernel wrapper."""

import mlx.core as mx

from ._ext import tiny_llm_ext


def paged_cache_update(
    pages: mx.array,
    values: mx.array,
    page_id: int,
    start: int,
) -> mx.array:
    """
    Writes a contiguous slice of keys or values into one physical KV-cache page.

    Args:
        pages: Physical page storage tensor with shape (P, H_kv, page_size, D).
        values: New key or value tokens to write with shape (1, H_kv, L, D),
            where start + L <= page_size.
        page_id: Target physical page index in [0, P).
        start: Starting token slot offset within the target physical page.

    Returns:
        Updated physical page storage tensor with the same shape and dtype as pages.
    """
    return tiny_llm_ext.paged_cache_update(
        pages,
        mx.contiguous(values),
        page_id,
        start,
    )
