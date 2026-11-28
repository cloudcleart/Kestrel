"""Dense and 4-bit quantized token embedding layers."""

import mlx.core as mx

from ...kernels.basics import linear
from ...kernels.quantize import (
    QuantizedWeights,
    dequantize_weights,
    quantized_embedding,
    quantized_linear,
)


class Embedding:
    """
    Dense token embedding lookup table that can also serve as a tied output head.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, weight: mx.array):
        """
        Initializes a dense embedding table.

        Args:
            vocab_size: Number of tokens in the vocabulary.
            embedding_dim: Width of each embedding vector.
            weight: Embedding matrix with shape (vocab_size, embedding_dim).
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        """
        Gathers embedding vectors for the given token indices.

        Args:
            x: Integer token index tensor with shape (...).

        Returns:
            Embedding tensor with shape (..., embedding_dim).
        """
        return self.weight[x, :]

    def as_linear(self, x: mx.array) -> mx.array:
        """
        Projects hidden states to vocabulary logits using the tied embedding weight.

        Args:
            x: Hidden state tensor with shape (..., embedding_dim).

        Returns:
            Logit tensor with shape (..., vocab_size).
        """
        return linear(x, self.weight)


class QuantizedEmbedding:
    """
    4-bit affine-quantized embedding table supporting fused custom lookup and
    tied quantized output projection.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        weight: QuantizedWeights,
        use_custom_kernel: bool = False,
    ):
        """
        Validates packed weight dimensions and initializes a quantized embedding layer.

        Args:
            vocab_size: Number of tokens in the vocabulary.
            embedding_dim: Unpacked width of each embedding vector.
            weight: Packed 4-bit quantized weight container of logical shape
                (vocab_size, embedding_dim).
            use_custom_kernel: Whether to dispatch lookups to the fused Metal
                quantized_embedding kernel.

        Raises:
            ValueError: If bits != 4 or packed weight shapes do not match
                (vocab_size, embedding_dim).
        """
        if weight.bits != 4:
            raise ValueError(
                f"only 4-bit embedding weights are supported, got bits={weight.bits}"
            )
        values_per_pack = 32 // weight.bits
        if weight.weight.ndim != 2:
            raise ValueError(
                f"embedding weight must be a matrix, got shape {weight.weight.shape}"
            )
        if weight.weight.shape[0] != vocab_size:
            raise ValueError(
                f"expected {vocab_size} embedding rows, got {weight.weight.shape[0]}"
            )
        if weight.weight.shape[1] * values_per_pack != embedding_dim:
            raise ValueError(
                f"expected embedding dimension {embedding_dim}, got "
                f"{weight.weight.shape[1] * values_per_pack}"
            )

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.weight = weight
        self.use_custom_kernel = use_custom_kernel

    def __call__(self, x: mx.array) -> mx.array:
        """
        Looks up and unpacks embedding vectors for the given token indices.

        Args:
            x: Integer token index tensor (int32 or uint32) with shape (...).

        Returns:
            Unpacked bfloat16 embedding tensor with shape (..., embedding_dim).
        """
        if self.use_custom_kernel:
            # Fuse token lookup, W4 unpacking, and dequantization into one kernel.
            # Avoid gathering separate packed-weight, scale, and bias intermediates.
            return quantized_embedding(x, self.weight)

        # Sampling may return uint32 token IDs, while MLX advanced indexing is
        # consistently supported with signed integer indices.
        indices = x.astype(mx.int32)

        # Gather packed rows and their group metadata first. This avoids
        # materializing the full dequantized vocabulary table for every lookup.
        biases = None if self.weight.biases is None else self.weight.biases[indices]
        return dequantize_weights(
            weight=self.weight.weight[indices],
            scales=self.weight.scales[indices],
            biases=biases,
            group_size=self.weight.group_size,
            bits=self.weight.bits,
        )

    def as_linear(self, x: mx.array) -> mx.array:
        """
        Projects hidden states to vocabulary logits through the quantized linear kernel.

        Args:
            x: Hidden state tensor with shape (..., embedding_dim).

        Returns:
            Logit tensor with shape (..., vocab_size).
        """
        # A tied output head must consume the packed table through the custom
        # quantized projection instead of dequantizing the whole vocabulary.
        return quantized_linear(x, self.weight)
