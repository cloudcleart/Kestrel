"""Attention operators: readable MLX reference kernels and custom Metal kernels."""

import mlx.core as mx

from ._ext import tiny_llm_ext
from .basics import softmax


def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    """
    Builds an additive (L, S) causal mask for L queries following S - L cached tokens.

    Query row i has absolute position S - L + i, so it may attend to key columns
    j <= S - L + i. Allowed entries are 0 and masked future entries are -inf.

    Args:
        L: Number of query positions in the current chunk.
        S: Total number of key/value positions (cached history + current chunk).
        dtype: Target floating-point dtype for the returned mask.

    Returns:
        Additive attention mask tensor with shape (L, S) and the requested dtype.
    """
    # When S > L, the extra key/value positions are already-existing context.
    # Shift the causal diagonal right so queries can attend to that history.
    mask = mx.tril(mx.ones((L, S)), k=S - L)
    return mx.where(mask, mx.array(0), mx.array(-mx.inf)).astype(dtype)


def scaled_dot_product_attention_simple(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    """
    Computes standard scaled dot-product attention without head grouping.

    Args:
        query: Query vectors with shape (..., L, D).
        key: Key vectors with shape (..., L, D).
        value: Value vectors with shape (..., L, D).
        scale: Optional multiplier for attention scores. Defaults to 1 / sqrt(D).
        mask: Optional additive mask with shape (..., L, L), added before softmax.

    Returns:
        Attention output with shape (..., L, D).
    """
    # Use the standard attention scale unless the caller provides one.
    factor = mx.rsqrt(query.shape[-1]) if scale is None else scale

    # Each query attends over every key position along the sequence dimension.
    scores = mx.matmul(query, key.swapaxes(-2, -1)) * factor
    if mask is not None:
        scores = scores + mask

    # Normalize attention scores over keys, then mix the value vectors.
    return mx.matmul(softmax(scores, axis=-1), value)


def scaled_dot_product_attention_grouped(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    """
    Computes grouped-query scaled dot-product attention in the input dtype.

    Args:
        query: Query vectors with shape (..., H_q, L, D).
        key: Key vectors with shape (..., H, S, D).
        value: Value vectors with shape (..., H, S, D).
        scale: Optional multiplier for attention scores. Defaults to 1 / sqrt(D).
        mask: Optional additive mask with shape broadcastable to (..., H_q, L, S),
            or the string "causal".

    Returns:
        Attention output with shape (..., H_q, L, D).
    """
    assert query.ndim >= 3
    assert key.ndim == query.ndim
    assert value.ndim == query.ndim
    assert key.shape == value.shape

    # Treat every leading dimension as batch; Task 1 tests 0, 1, and 2 batch dims.
    batch_shape = query.shape[:-3]
    H_q, L, D = query.shape[-3:]
    H, S, D_k = key.shape[-3:]

    assert key.shape[:-3] == batch_shape
    assert D == D_k
    assert H_q % H == 0

    # Split query heads into KV groups. Each KV head serves n_repeats query heads.
    n_repeats = H_q // H
    expected_shape = query.shape
    factor = mx.rsqrt(D) if scale is None else mx.array(scale)
    factor = factor.astype(query.dtype)

    # Insert the group dimension explicitly; K/V use size 1 so matmul broadcasts
    # the shared KV head across all query heads in the same group.
    query = query.reshape(*batch_shape, H, n_repeats, L, D)
    key = key.reshape(*batch_shape, H, 1, S, D)
    value = value.reshape(*batch_shape, H, 1, S, D)

    scores = mx.matmul(query, key.swapaxes(-2, -1)) * factor
    if mask is not None:
        if mask == "causal":
            scores = scores + causal_mask(L, S, scores.dtype)
        else:
            # Match the mask layout to grouped scores: (..., H, n_repeats, L, S).
            mask = mx.broadcast_to(mask, (*batch_shape, H_q, L, S))
            mask = mask.reshape(*batch_shape, H, n_repeats, L, S)
            scores = scores + mask

    # Collapse H and n_repeats back into the original H_q dimension.
    output = mx.matmul(softmax(scores, axis=-1), value)
    return output.reshape(expected_shape)


def scaled_dot_product_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float,
    mask: mx.array | str | None = None,
) -> mx.array:
    """
    Computes FP32-accumulated grouped-query attention as a readable reference oracle.

    Args:
        query: Query tensor with shape (B, H_q, L, D).
        key: Key tensor with shape (B, H_kv, S, D).
        value: Value tensor with shape (B, H_kv, S, D).
        scale: Scalar multiplier applied to QK^T attention logits.
        mask: Optional additive mask broadcastable to (B, H_q, L, S), or "causal".

    Returns:
        Attention output tensor with the same shape and dtype as query.

    Raises:
        ValueError: If tensor ranks, head grouping, or mask string are invalid.
    """
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("attention expects query, key, and value with four dimensions")

    batch_size, num_heads, query_length, head_dim = query.shape
    key_batch_size, num_kv_heads, context_length, key_head_dim = key.shape
    if batch_size != key_batch_size or key.shape != value.shape:
        raise ValueError(
            "query, key, and value batch dimensions and K/V shapes must match"
        )
    if head_dim != key_head_dim or num_kv_heads == 0 or num_heads % num_kv_heads != 0:
        raise ValueError("incompatible grouped-query attention shapes")
    if isinstance(mask, str) and mask != "causal":
        raise ValueError(f"unsupported attention mask: {mask}")

    repeats = num_heads // num_kv_heads
    # H_q = H_kv * repeats: each consecutive group of query heads shares one KV head.
    # Reshape Q to [B, H_kv, repeats, L, D]; insert a singleton dimension in K/V
    # for broadcasting without duplication. Use FP32 intermediates in this oracle.
    grouped_query = query.astype(mx.float32).reshape(
        batch_size, num_kv_heads, repeats, query_length, head_dim
    )
    grouped_key = key.astype(mx.float32).reshape(
        batch_size, num_kv_heads, 1, context_length, head_dim
    )
    grouped_value = value.astype(mx.float32).reshape(
        batch_size, num_kv_heads, 1, context_length, head_dim
    )
    # [L, D] @ [D, S] -> [L, S]: scaled dot products of each query with all keys.
    scores = mx.matmul(grouped_query, grouped_key.swapaxes(-2, -1)) * scale

    if isinstance(mask, str):
        # Q covers the final L positions of the cache; S - L is the history length.
        # Query i can attend only to keys with key_position <= S - L + i.
        query_positions = mx.arange(query_length) + context_length - query_length
        allowed = mx.arange(context_length)[None, :] <= query_positions[:, None]
        scores = mx.where(allowed, scores, -mx.inf)
    elif mask is not None:
        # Broadcast to the model-facing shape, then split heads to match grouped scores.
        grouped_mask = mx.broadcast_to(
            mask, (batch_size, num_heads, query_length, context_length)
        ).reshape(batch_size, num_kv_heads, repeats, query_length, context_length)
        scores = scores + grouped_mask.astype(mx.float32)

    # Normalize over S and weight V, then merge head groups and restore the input dtype.
    probabilities = mx.softmax(scores, axis=-1)
    output = mx.matmul(probabilities, grouped_value)
    return output.reshape(query.shape).astype(query.dtype)


# The extension always takes a mask array; reuse this unread placeholder when absent.
_NO_ATTENTION_MASK = mx.array(0.0, dtype=mx.float32)


def decode_attention_custom(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float,
    mask: mx.array | str | None = None,
) -> mx.array:
    """
    Runs the custom Metal online-softmax grouped-query attention kernel.

    Args:
        query: Query tensor with shape (B, H_q, L, D) and 1 <= D <= 256.
        key: Key tensor with shape (B, H_kv, S, D).
        value: Value tensor with shape (B, H_kv, S, D).
        scale: Scalar multiplier applied to QK^T attention logits.
        mask: Optional additive mask broadcastable to (B, H_q, L, S), or "causal".

    Returns:
        Attention output tensor with the same shape and dtype as query.

    Raises:
        ValueError: If input shapes, head dimensions, or mask string are invalid.
    """
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("attention expects query, key, and value with four dimensions")
    batch, heads, length, dim = query.shape
    key_batch, kv_heads, context, key_dim = key.shape
    if batch != key_batch or key.shape != value.shape:
        raise ValueError("query batch and K/V shapes must match")
    if kv_heads <= 0 or heads <= 0 or heads % kv_heads or dim != key_dim:
        raise ValueError("incompatible grouped-query attention shapes")
    if not 1 <= dim <= 256 or batch <= 0 or length <= 0 or context <= 0:
        raise ValueError("decode attention requires nonempty inputs and 1 <= D <= 256")
    if isinstance(mask, str) and mask != "causal":
        raise ValueError(f"unsupported attention mask: {mask}")
    # Unknown strings were rejected above. Pass a causal flag instead of building a mask.
    is_causal = isinstance(mask, str)
    has_mask = mask is not None and not is_causal
    if has_mask:
        # Normalize additive masks to contiguous FP32 [B*H_q, L, S] for row indexing.
        mask = mx.contiguous(
            mx.broadcast_to(mask, (batch, heads, length, context))
            .astype(mx.float32)
            .reshape(batch * heads, length, context)
        )
    else:
        mask = _NO_ATTENTION_MASK

    # Flatten batch/head, retaining H_q/H_kv so the kernel can recover the GQA mapping.
    # Materialize noncontiguous views, such as transposes, without changing Q/K/V dtypes.
    # BF16/FP16 values are converted to FP32 inside Metal registers.
    result = tiny_llm_ext.decode_attention(
        mx.contiguous(query.reshape(batch * heads, length, dim)),
        mx.contiguous(key.reshape(batch * kv_heads, context, dim)),
        mx.contiguous(value.reshape(batch * kv_heads, context, dim)),
        mask,
        scale,
        is_causal,
        has_mask,
        heads,
        kv_heads,
    )
    return result.reshape(query.shape)


class StepPageTable:
    """Bind immutable metadata to one coordinated forward pass."""

    def __init__(self, table, lengths, page_size, query_length):
        self.table = table
        self.lengths = lengths
        self.page_size = page_size
        self.query_length = query_length
        self._checked_pages = None

    def attend(self, query, keys, values, table, lengths, page_size, *, scale, mask):
        """Apply attention with this step's shared validation state."""
        return paged_attention(
            query, keys, values, table, lengths, page_size, scale, mask, _step=self
        )

    def validate(self, table, lengths, page_size, query_length, pages):
        """Reuse a successful content check only for the same physical bounds."""
        if (
            table is not self.table
            or lengths is not self.lengths
            or page_size != self.page_size
            or query_length != self.query_length
        ):
            raise ValueError("Inconsistent page metadata across layers")
        if self._checked_pages is None:
            _validate_page_table(table, lengths, page_size, query_length, pages)
            self._checked_pages = pages
        elif pages != self._checked_pages:
            raise ValueError("Inconsistent physical page count across layers")


def _validate_page_table(block_table, context_lens, page_size, L, P):
    """Check live page bounds, uniqueness, padding and sequence lengths."""
    # Validate the small metadata arrays before dispatch to prevent out-of-bounds page reads.
    # tolist synchronizes metadata only; it neither transfers nor reconstructs K/V.
    # Validate page tables before L so other argument errors do not hide corrupt metadata.
    lengths = context_lens.tolist()
    for length, row in zip(lengths, block_table.tolist()):
        if length < 0:
            raise ValueError("context lengths must be nonnegative")
        live_pages = (length + page_size - 1) // page_size
        if live_pages > len(row):
            raise ValueError("context length is not covered by block_table")
        live = row[:live_pages]
        if any(page < 0 or page >= P for page in live):
            raise ValueError("live page is outside physical page storage")
        if len(set(live)) != len(live):
            raise ValueError("live pages are aliased within a request")
        if any(page != -1 for page in row[live_pages:]):
            raise ValueError("unused block_table entries must use the -1 sentinel")
    if any(0 < length < L for length in lengths):
        raise ValueError("context length must be zero or at least query length")


def paged_attention(
    query: mx.array,
    key_pages: mx.array,
    value_pages: mx.array,
    block_table: mx.array,
    context_lens: mx.array,
    page_size: int,
    scale: float | None = None,
    mask: mx.array | str | None = None,
    *,
    _step: StepPageTable | None = None,
) -> mx.array:
    """
    Computes grouped-query attention directly over physical KV-cache pages.

    Args:
        query: Query tensor with shape (B, H_q, L, D) in float32 or bfloat16.
        key_pages: Physical key page pool with shape (P, H_kv, page_size, D).
        value_pages: Physical value page pool with shape (P, H_kv, page_size, D).
        block_table: Int32 page table of shape (B, max_pages) mapping logical
            pages to physical page IDs, using -1 for unused slots.
        context_lens: Int32 tensor of shape (B,) giving total cached length per
            request after appending the current L tokens.
        page_size: Number of token slots stored per physical page.
        scale: Optional logit scale factor. Defaults to 1 / sqrt(D).
        mask: Either None or "causal" (explicit dense masks are not supported).
        _step: Internal validation state scoped to one coordinated forward.

    Returns:
        Attention output tensor with the same shape and dtype as query.

    Raises:
        ValueError: If shapes, dtypes, page_size, mask, or block_table metadata
            are invalid or out of bounds.
    """
    if not isinstance(page_size, int) or isinstance(page_size, bool) or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if query.ndim != 4 or key_pages.ndim != 4 or value_pages.ndim != 4:
        raise ValueError("query and page storage must be 4D")
    B, H_q, L, D = query.shape
    P, H_kv, stored_page_size, D_k = key_pages.shape
    if min(B, H_q, L, D, H_kv) <= 0:
        raise ValueError("attention dimensions must be positive")
    if (
        key_pages.shape != value_pages.shape
        or D != D_k
        or page_size != stored_page_size
    ):
        raise ValueError("incompatible query and page storage shapes")
    if H_q % H_kv:
        raise ValueError("query head count must be divisible by KV head count")
    if query.dtype not in (mx.float32, mx.bfloat16) or not (
        query.dtype == key_pages.dtype == value_pages.dtype
    ):
        raise ValueError("query and pages must have the same float32 or bfloat16 dtype")
    if block_table.ndim != 2 or block_table.shape[0] != B or context_lens.shape != (B,):
        raise ValueError("metadata must have shapes [B, max_pages] and [B]")
    if block_table.dtype != mx.int32 or context_lens.dtype != mx.int32:
        raise ValueError("block_table and context_lens must be int32")
    if mask is not None and not (isinstance(mask, str) and mask == "causal"):
        raise ValueError('paged attention supports only None or "causal" masks')

    if _step is None:
        _validate_page_table(block_table, context_lens, page_size, L, P)
    else:
        _step.validate(block_table, context_lens, page_size, L, P)

    # Transposed Q and pool slices may be views; the extension requires contiguous buffers.
    # Normalize physical buffer layouts without gathering logical K/V for each request.
    return tiny_llm_ext.paged_attention(
        mx.contiguous(query.reshape(B * H_q, L, D)),
        mx.contiguous(key_pages),
        mx.contiguous(value_pages),
        mx.contiguous(block_table),
        mx.contiguous(context_lens),
        D**-0.5 if scale is None else float(scale),
        mask == "causal",
        H_kv,
        H_q,
    ).reshape(query.shape)
