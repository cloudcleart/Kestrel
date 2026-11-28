"""Slot-managed batching KV cache for continuous multi-request serving."""

import mlx.core as mx

from ..kernels.attention import causal_mask
from ..runtime.kv_cache import TinyKvCache
from ..runtime.paged_kv_cache import PagedKvMetadata, TinyKvPagedCache


class BatchingKvCache(TinyKvCache):
    """
    Aggregates per-request KV caches across fixed decode slots for batched execution.

    Supports both dense right-aligned batching (``update_and_fetch``) and
    zero-copy paged batching (``update_and_fetch_paged``) over a shared page pool.
    """

    def __init__(self, max_active_requests: int, max_seq_len: int | None = None):
        """
        Initializes an empty batching KV cache with fixed decode slots.

        Args:
            max_active_requests: Maximum number of concurrently active decode slots.
            max_seq_len: Optional maximum total token length enforced per request.
        """
        self.max_active_requests = max_active_requests
        self.max_seq_len = max_seq_len
        self.kv_caches: list[TinyKvCache | None] = [None] * max_active_requests
        self.last_batch_bytes = 0
        self.staging_copy_bytes = 0
        self.HD: tuple[int, int] | None = None

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, None, mx.array]:
        """
        Appends active slot rows and right-aligns their caches into a dense batch.

        Args:
            keys: Incoming batched key tensor with shape (B, H_kv, L, D).
            values: Incoming batched value tensor with shape (B, H_kv, L, D).
            mask_length: Query length for each slot's causal mask. Defaults to L.
            mask: Unused in dense batch mode (per-slot causal masks are built).

        Returns:
            Tuple of (batched_keys, batched_values, None, batch_mask), where
            batched_keys/values have shape (B, H_kv, S_max, D) and batch_mask has
            shape (B, 1, mask_length, S_max).

        Raises:
            ValueError: If input shapes are not 4D or do not match slot count B.
        """
        if keys.ndim != 4 or keys.shape != values.shape:
            raise ValueError("batch K/V must have matching [B, H, L, D] shapes")
        if keys.shape[0] != self.max_active_requests:
            raise ValueError("batch K/V must contain one row per decode slot")
        if mask_length is None:
            mask_length = keys.shape[2]

        updated = []
        source_length = 0
        for slot, cache in enumerate(self.kv_caches):
            if cache is None:
                continue
            request_keys, request_values, length, _ = cache.update_and_fetch(
                keys[slot : slot + 1], values[slot : slot + 1]
            )
            updated.append((slot, request_keys, request_values, length))
            source_length = max(source_length, length)

        batch, heads, _, dim = keys.shape
        shape = (batch, heads, source_length, dim)
        batched_keys = mx.zeros(shape, dtype=keys.dtype)
        batched_values = mx.zeros(shape, dtype=values.dtype)
        batch_mask = mx.full(
            (batch, 1, mask_length, source_length), -mx.inf, dtype=keys.dtype
        )
        copied_bytes = 0
        for slot, request_keys, request_values, length in updated:
            start = source_length - length
            batched_keys[slot, :, start:, :] = request_keys[0, :, :length, :]
            batched_values[slot, :, start:, :] = request_values[0, :, :length, :]
            batch_mask[slot, 0, :, start:] = causal_mask(
                mask_length, length, keys.dtype
            )
            copied_bytes += heads * length * dim * (keys.itemsize + values.itemsize)

        self.last_batch_bytes = batched_keys.nbytes + batched_values.nbytes
        self.staging_copy_bytes += copied_bytes
        # Per-request lengths are represented by the mask, not a shared offset.
        return batched_keys, batched_values, None, batch_mask

    def update_and_fetch_paged(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> PagedKvMetadata:
        """
        Appends active slot rows into a shared paged pool and builds a block table.

        Validates all active slots up front and snapshots pool/request state so
        any failure rolls back cleanly without partial batch mutations.

        Args:
            keys: Incoming batched key tensor with shape (B, H_kv, S, D).
            values: Incoming batched value tensor with shape (B, H_kv, S, D).
            mask_length: Optional query length forwarded to per-slot updates.
            mask: Optional mask mode ("causal" or None) recorded in metadata.

        Returns:
            PagedKvMetadata pointing to the shared physical pages, padded int32
            block table of shape (B, max_pages), and int32 context lengths (B,).

        Raises:
            ValueError: If shapes mismatch, slots hold non-paged or mixed-pool
                caches, no active requests exist, or max_seq_len would be exceeded.
        """
        if len(keys.shape) != 4 or len(values.shape) != 4:
            raise ValueError("Batched K/V chunks must be 4D [B, H, S, D]")
        if keys.shape != values.shape:
            raise ValueError("Batched K/V chunks must have the same shape")
        B, H, S, D = keys.shape
        if B != self.max_active_requests:
            raise ValueError(f"Expected batch size {self.max_active_requests}, got {B}")
        if self.HD is not None and self.HD != (H, D):
            raise ValueError(f"expect {self.HD} but got {H, D}")

        # Validate the complete active set before any request or allocator is
        # mutated. In particular, mixed pools must fail before row zero appends.
        pool = None
        active_caches = []
        for b in range(B):
            cache = self.kv_caches[b]
            if cache is None:
                continue
            if not isinstance(cache, TinyKvPagedCache):
                raise ValueError("BatchingKvCache contains a non-paged request cache")
            if pool is None:
                pool = cache.pool
            elif pool is not cache.pool:
                raise ValueError("Paged batch caches must share one page pool")
            if self.max_seq_len is not None and cache.offset + S > self.max_seq_len:
                raise ValueError("Paged batch append exceeds max_seq_len")
            cache.validate_append(keys[b : b + 1], values[b : b + 1])
            active_caches.append((b, cache))

        if pool is None:
            raise ValueError("Cannot build paged metadata without active requests")

        # Per-cache rollback cannot undo earlier successful batch rows. Snapshot
        # the shared pool once and save metadata for every active request.
        pool_state = pool._snapshot_state()
        cache_states = [(cache, cache._snapshot_state()) for _, cache in active_caches]
        old_hd = self.HD
        context_lens = [0] * B
        max_pages = 0
        try:
            for b, cache in active_caches:
                cache.update_and_fetch_paged(
                    keys[b : b + 1],
                    values[b : b + 1],
                    mask_length=mask_length,
                    mask=mask,
                )
                context_lens[b] = cache.offset
                max_pages = max(max_pages, cache.num_pages)
            self.HD = (H, D)
        except Exception:
            pool._restore_state(pool_state)
            for cache, state in cache_states:
                cache._restore_state(state)
            self.HD = old_hd
            raise

        # Returning shared pages and a block table avoids dense batch KV copies.
        self.last_batch_bytes = 0

        # Page IDs belong to this layer's pool; another layer's table cannot address it.
        # Preserve slot order: inactive slots have length zero and -1 page IDs.
        rows = []
        for cache in self.kv_caches:
            if cache is None:
                rows.append([-1] * max_pages)
            else:
                rows.append(cache.page_ids + [-1] * (max_pages - cache.num_pages))

        return PagedKvMetadata(
            key_pages=pool.key_pages,
            value_pages=pool.value_pages,
            block_table=mx.array(rows, dtype=mx.int32),
            context_lens=mx.array(context_lens, dtype=mx.int32),
            page_size=pool.page_size,
            mask=mask,
        )

    def add_request(self, prefilled: TinyKvCache, id: int) -> None:
        """
        Binds a prefilled per-request cache handle into an empty decode slot.

        Args:
            prefilled: Request-scoped KV cache ready to enter batched decode.
            id: Target decode slot index in [0, max_active_requests).

        Raises:
            IndexError: If id is outside [0, max_active_requests).
            ValueError: If the target decode slot is already occupied.
        """
        if not 0 <= id < self.max_active_requests:
            raise IndexError("decode slot out of range")
        if self.kv_caches[id] is not None:
            raise ValueError("decode slot is already occupied")
        self.kv_caches[id] = prefilled

    def remove_request(self, id: int) -> None:
        """
        Releases and clears the cache handle occupying a decode slot (idempotent).

        Args:
            id: Decode slot index in [0, max_active_requests).

        Raises:
            IndexError: If id is outside [0, max_active_requests).
        """
        if not 0 <= id < self.max_active_requests:
            raise IndexError("decode slot out of range")
        cache = self.kv_caches[id]
        if cache is not None:
            cache.release()
            self.kv_caches[id] = None
