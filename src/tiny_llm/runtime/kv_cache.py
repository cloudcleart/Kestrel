"""Base KV-cache interface and single-request contiguous (full) KV cache."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import mlx.core as mx

if TYPE_CHECKING:
    from .paged_kv_cache import PagedKvMetadata


class TinyKvCache(ABC):
    """
    Abstract base interface for per-layer key-value caches.
    """

    @abstractmethod
    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        """
        Appends incoming key/value states and returns the updated cache view.

        Args:
            key: Incoming key tensor with shape (B, H_kv, L_new, D).
            value: Incoming value tensor with shape (B, H_kv, L_new, D).
            mask_length: Optional query length used when building batch masks.
            mask: Optional attention mask or mask mode ("causal") to apply.

        Returns:
            Tuple of (keys, values, sequence_length, mask) ready for attention.
        """

    def release(self) -> None:
        """
        Releases any backing resources owned by this cache handle.
        """
        pass

    def materialize(self) -> None:
        """
        Evaluates owned K/V storage without changing its logical layout.
        """
        pass

    def update_and_fetch_paged(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        """
        Appends incoming key/value states into physical pages and returns paged metadata.

        Args:
            key: Incoming key tensor with shape (B, H_kv, L_new, D).
            value: Incoming value tensor with shape (B, H_kv, L_new, D).
            mask_length: Optional query length used in batched execution.
            mask: Optional attention mask mode ("causal" or None).

        Returns:
            PagedKvMetadata describing physical page pools, block table, and lengths.

        Raises:
            ValueError: Always raised by cache implementations that do not support
                paged runtime metadata.
        """
        # Paged attention requires explicit paged metadata; passing a dense cache is an error.
        raise ValueError("cache does not support paged runtime metadata")

    def rewind(self, n: int) -> None:
        """
        Discards the last n cached token positions (used by speculative decoding).

        Args:
            n: Number of trailing cached tokens to drop.
        """
        pass


class TinyKvFullCache(TinyKvCache):
    """
    Single-request contiguous KV cache that concatenates incoming states along sequence axis 2.
    """

    def __init__(self):
        """
        Initializes an empty contiguous KV cache.
        """
        self.key_values = None
        self.offset = 0

    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        """
        Updates the full key-value cache and fetches the concatenated tensors.

        Args:
            key: The key states to append with shape (B, H_kv, L_new, D).
            value: The value states to append with shape (B, H_kv, L_new, D).
            mask_length: Unused in single-request mode (accepted for interface parity).
            mask: Attention mask or mode passed through unchanged.

        Returns:
            Tuple of (updated_keys, updated_values, total_sequence_length, mask).
        """
        if self.key_values is None:
            self.key_values = (key, value)
        else:
            cached_key, cached_value = self.key_values
            self.key_values = (
                mx.concat([cached_key, key], axis=2),
                mx.concat([cached_value, value], axis=2),
            )

        self.offset += key.shape[2]
        key_cache, value_cache = self.key_values
        return key_cache, value_cache, self.offset, mask

    def materialize(self) -> None:
        """
        Forces MLX evaluation of the cached key and value tensors if populated.
        """
        if self.key_values is not None:
            # MLX evaluates lazily, so force both cached tensors to be computed.
            mx.eval(*self.key_values)

    def rewind(self, n: int) -> None:
        """
        Truncates the trailing n token positions from the cache.

        Args:
            n: Number of trailing positions to drop; clamped so length stays >= 0.
        """
        if n <= 0 or self.key_values is None:
            return

        # Clamp the retained sequence length at zero when rewinding past the cache.
        keep_len = max(self.offset - n, 0)
        key, value = self.key_values
        # The sequence dimension is axis 2 for tensors shaped (B, H, L, D).
        self.key_values = (key[:, :, :keep_len, :], value[:, :, :keep_len, :])
        self.offset = keep_len
