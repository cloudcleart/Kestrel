"""Fused elementwise and normalization Metal kernel wrappers."""

import mlx.core as mx

from ._ext import tiny_llm_ext


class FastRMSNorm:
    """
    Fused RMSNorm operator backed by the custom Metal extension kernel.
    """

    def __init__(self, dim: int, weight: mx.array, eps: float = 1e-5):
        """
        Initializes the RMSNorm kernel wrapper.

        Args:
            dim: Expected size of the normalized last dimension.
            weight: Learned scale vector with shape (dim,).
            eps: Small constant added to the mean square for numerical stability.
        """
        self.dim = dim
        self.weight = weight
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        """
        Normalizes the last dimension of x and scales by weight.

        Args:
            x: Input tensor with shape (..., dim).

        Returns:
            Normalized tensor with the same shape and dtype as x.

        Raises:
            ValueError: If the last dimension of x does not equal dim.
        """
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"FastRMSNorm expected final dimension {self.dim}, got {x.shape[-1]}"
            )
        return tiny_llm_ext.rms_norm(
            mx.contiguous(x),
            mx.contiguous(self.weight.astype(x.dtype)),
            self.eps,
        )


class FastRoPE:
    """
    Fused Rotary Position Embedding (RoPE) operator backed by the Metal kernel.
    """

    def __init__(
        self,
        dims: int,
        seq_len: int,
        base: int = 10000,
        traditional: bool = False,
    ):
        """
        Initializes the RoPE kernel wrapper.

        Args:
            dims: Number of rotary dimensions per head (must be even).
            seq_len: Maximum supported sequence length metadata.
            base: Rotary frequency base theta.
            traditional: Whether to pair adjacent even/odd channels instead of
                splitting the head dimension in half.
        """
        self.dims = dims
        self.seq_len = seq_len
        self.base = base
        self.traditional = traditional

    def __call__(self, x: mx.array, offset: int | list[int] | mx.array = 0) -> mx.array:
        """
        Applies rotary position embeddings to a 4D tensor.

        Args:
            x: Input tensor with shape (B, L, H, D).
            offset: Starting position offset, given as a scalar int, a list of B
                per-row offsets, a 0D array, or a 1D array of shape (B,).

        Returns:
            Tensor with the same shape and dtype as x after rotary rotation.

        Raises:
            ValueError: If x is not 4D or offset does not match batch size B.
        """
        if x.ndim != 4:
            raise ValueError("FastRoPE expects input with shape [B, L, H, D]")

        batch_size = x.shape[0]
        if isinstance(offset, int):
            offset = mx.full((batch_size,), offset, dtype=mx.int32)
        elif isinstance(offset, list):
            if len(offset) != batch_size:
                raise ValueError("FastRoPE needs one offset per batch row")
            offset = mx.array(offset, dtype=mx.int32)
        elif offset.ndim == 0:
            offset = mx.broadcast_to(offset.astype(mx.int32), (batch_size,))
        elif offset.shape != (batch_size,):
            raise ValueError("FastRoPE needs one offset per batch row")

        return tiny_llm_ext.rope(
            mx.contiguous(x),
            mx.contiguous(offset.astype(mx.int32)),
            self.dims,
            self.base,
            self.traditional,
        )


def swiglu(gate: mx.array, up: mx.array) -> mx.array:
    """
    Computes the fused SwiGLU activation: silu(gate) * up.

    Args:
        gate: Gate projection tensor of any shape.
        up: Up projection tensor with the same shape and dtype as gate.

    Returns:
        Activated tensor with the same shape and dtype as gate.
    """
    return tiny_llm_ext.swiglu(mx.contiguous(gate), mx.contiguous(up))
