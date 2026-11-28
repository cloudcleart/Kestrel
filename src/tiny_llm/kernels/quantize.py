from math import prod
from typing import Any

import mlx.core as mx

from ._ext import tiny_llm_ext


def dequantize_linear(mx_layer: Any) -> mx.array:
    """
    Dequantizes an MLX quantized linear layer weight matrix to bfloat16.

    Args:
        mx_layer: MLX quantized layer exposing weight, scales, biases,
            group_size, and bits attributes.

    Returns:
        Dense weight tensor in bfloat16 with shape (O, I).
    """
    w = mx.dequantize(
        mx_layer.weight,
        mx_layer.scales,
        mx_layer.biases,
        mx_layer.group_size,
        mx_layer.bits,
    )
    return w.astype(mx.bfloat16)


class QuantizedWeights:
    """
    Packed affine-quantized weight container and kernel dispatch options.
    """

    def __init__(
        self,
        scales: mx.array,
        biases: mx.array | None,
        group_size: int,
        bits: int,
        weight: mx.array,
        use_simdgroup_matmul: bool = False,
        use_simdgroup_matvec: bool = True,
        use_split_k_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ):
        """
        Initializes a quantized weight descriptor with kernel schedule flags.

        Args:
            scales: Per-group scale tensor with shape (O, I // group_size).
            biases: Optional per-group affine bias tensor with shape (O, I // group_size).
            group_size: Number of consecutive input weights sharing each scale and bias.
            bits: Quantization bit-width per weight (e.g., 4).
            weight: Packed uint32 weight tensor with shape (O, I // (32 // bits)).
            use_simdgroup_matmul: Whether matrix-shaped prefill uses the simdgroup matmul kernel.
            use_simdgroup_matvec: Whether small-row inputs (<= 8 rows) use the cooperative matvec kernel.
            use_split_k_matmul: Whether prefill matmul uses the split-K reduction schedule.
            use_mlx_quantized_linear: Whether to dispatch to MLX's built-in quantized linear kernel.
        """
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits
        self.weight = weight
        self.use_simdgroup_matmul = use_simdgroup_matmul
        self.use_simdgroup_matvec = use_simdgroup_matvec
        self.use_split_k_matmul = use_split_k_matmul
        self.use_mlx_quantized_linear = use_mlx_quantized_linear

    @staticmethod
    def from_mlx_layer(
        mlx_layer: Any,
        use_simdgroup_matmul: bool = False,
        use_simdgroup_matvec: bool = True,
        use_split_k_matmul: bool = False,
        use_mlx_quantized_linear: bool = False,
    ) -> "QuantizedWeights":
        """
        Constructs a QuantizedWeights instance from an MLX quantized layer.

        Args:
            mlx_layer: MLX quantized layer providing weight, scales, biases,
                group_size, and bits.
            use_simdgroup_matmul: Whether matrix-shaped prefill uses the simdgroup matmul kernel.
            use_simdgroup_matvec: Whether small-row inputs (<= 8 rows) use the cooperative matvec kernel.
            use_split_k_matmul: Whether prefill matmul uses the split-K reduction schedule.
            use_mlx_quantized_linear: Whether to dispatch to MLX's built-in quantized linear kernel.

        Returns:
            QuantizedWeights with scales and optional biases cast to bfloat16.
        """
        biases = mlx_layer.biases
        return QuantizedWeights(
            scales=mlx_layer.scales.astype(mx.bfloat16),
            biases=None if biases is None else biases.astype(mx.bfloat16),
            group_size=mlx_layer.group_size,
            bits=mlx_layer.bits,
            weight=mlx_layer.weight,
            use_simdgroup_matmul=use_simdgroup_matmul,
            use_simdgroup_matvec=use_simdgroup_matvec,
            use_split_k_matmul=use_split_k_matmul,
            use_mlx_quantized_linear=use_mlx_quantized_linear,
        )


def mlx_quantized_linear(
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    """
    Applies a quantized linear projection using MLX's built-in kernel: y = x W^T + b.

    Args:
        x: Activation tensor with shape (..., I).
        w: Packed quantized weights representing a matrix of logical shape (O, I).
        bias: Optional bias tensor with shape (O,), added to each output vector.

    Returns:
        Output tensor with shape (..., O).
    """
    result = mx.quantized_matmul(
        x,
        w.weight,
        scales=w.scales,
        biases=w.biases,
        transpose=True,
        group_size=w.group_size,
        bits=w.bits,
    )
    return result if bias is None else result + bias


def quantized_matmul(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
    use_simdgroup: bool = False,
    use_split_k: bool = False,
) -> mx.array:
    """
    Multiplies dense activations by packed quantized weights via the custom Metal kernel.

    Args:
        scales: Per-group quantization scales matching the packed layout of b.
        biases: Per-group affine quantization biases matching scales.
        group_size: Number of logical weights per quantization group.
        bits: Quantization bit-width per weight.
        a: Activation tensor with shape (..., K) and at least one dimension.
        b: Packed uint32 weight matrix of logical shape (N, K) when transpose_b is True,
            or (K, N) otherwise.
        transpose_b: Whether b is stored transposed as (N, K).
        use_simdgroup: Whether to dispatch to the simdgroup-accelerated Metal kernel.
        use_split_k: Whether to use the split-K reduction schedule along K.

    Returns:
        Output tensor with shape (..., N).
    """
    if a.ndim == 0:
        raise ValueError("quantized_matmul expects at least one activation dimension")

    # The C++ primitive consumes a two-dimensional M x N activation matrix.
    # Flatten all leading dimensions here and restore them on the lazy output.
    input_shape = a.shape
    flat_a = mx.contiguous(a.reshape(-1, input_shape[-1]))
    result = tiny_llm_ext.quantized_matmul(
        mx.contiguous(scales),
        mx.contiguous(biases),
        group_size,
        bits,
        flat_a,
        mx.contiguous(b),
        transpose_b=transpose_b,
        use_simdgroup=use_simdgroup,
        use_split_k=use_split_k,
    )
    return result.reshape(*input_shape[:-1], result.shape[-1])


def dequantize_weights(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    group_size: int,
    bits: int,
) -> mx.array:
    """
    Unpacks 4-bit uint32 weights and applies per-group affine scaling to bfloat16.

    Args:
        weight: Packed uint32 tensor with shape (..., W_packed), where each uint32
            holds 32 // bits consecutive logical weights.
        scales: Per-group scale tensor with shape (..., W_logical // group_size).
        biases: Optional per-group bias tensor with the same shape as scales.
        group_size: Positive number of logical weights sharing each scale and bias.
        bits: Quantization bit-width per weight (currently must be 4).

    Returns:
        Dequantized bfloat16 tensor with shape (..., W_logical).
    """
    if bits != 4:
        raise ValueError(f"only 4-bit weights are supported, got bits={bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if weight.ndim == 0 or scales.ndim == 0:
        raise ValueError("weight and scales must have at least one dimension")
    if weight.dtype != mx.uint32:
        raise TypeError(f"packed weights must be uint32, got {weight.dtype}")

    # MLX packs eight consecutive W4 codes into one uint32. The least
    # significant nibble is the first logical weight in each pack.
    values_per_pack = 32 // bits
    logical_width = weight.shape[-1] * values_per_pack
    if logical_width % group_size != 0:
        raise ValueError(
            f"unpacked width {logical_width} must be divisible by group_size "
            f"{group_size}"
        )

    expected_scale_shape = (*weight.shape[:-1], logical_width // group_size)
    if scales.shape != expected_scale_shape:
        raise ValueError(
            f"expected scales shape {expected_scale_shape}, got {scales.shape}"
        )
    if biases is not None and biases.shape != expected_scale_shape:
        raise ValueError(
            f"expected biases shape {expected_scale_shape}, got {biases.shape}"
        )

    # Add a trailing lane for the eight nibbles, then collapse the pack and
    # nibble dimensions back into the original logical weight dimension.
    shifts = mx.arange(0, 32, bits, dtype=mx.uint32)
    mask = mx.array((1 << bits) - 1, dtype=mx.uint32)
    unpacked = ((weight[..., None] >> shifts) & mask).reshape(
        *weight.shape[:-1], logical_width
    )

    # A scale and bias are shared by every logical weight in a quantization
    # group. Keep the stored sign of the scale: both code orientations occur
    # in the supplied checkpoints.
    scales = mx.repeat(scales.astype(mx.bfloat16), group_size, axis=-1)
    result = unpacked.astype(mx.bfloat16) * scales
    if biases is not None:
        result = result + mx.repeat(biases.astype(mx.bfloat16), group_size, axis=-1)
    return result.astype(mx.bfloat16)


def quantized_matvec_custom(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    """
    Runs the simdgroup-accelerated quantized matrix-vector/matrix multiplication kernel.

    Args:
        scales: Per-group quantization scales matching the packed layout of b.
        biases: Per-group affine quantization biases matching scales.
        group_size: Number of logical weights per quantization group.
        bits: Quantization bit-width per weight.
        a: Activation tensor with shape (..., K).
        b: Packed uint32 weight matrix of logical shape (N, K) when transpose_b is True,
            or (K, N) otherwise.
        transpose_b: Whether b is stored transposed as (N, K).

    Returns:
        Output tensor with shape (..., N).
    """
    return quantized_matmul(
        scales=scales,
        biases=biases,
        group_size=group_size,
        bits=bits,
        a=a,
        b=b,
        transpose_b=transpose_b,
        use_simdgroup=True,
    )


def quantized_matmul_vanilla(
    scales: mx.array,
    biases: mx.array,
    group_size: int,
    bits: int,
    a: mx.array,
    b: mx.array,
    transpose_b: bool = False,
) -> mx.array:
    """
    Runs the baseline (non-simdgroup) quantized matrix multiplication kernel.

    Args:
        scales: Per-group quantization scales matching the packed layout of b.
        biases: Per-group affine quantization biases matching scales.
        group_size: Number of logical weights per quantization group.
        bits: Quantization bit-width per weight.
        a: Activation tensor with shape (..., K).
        b: Packed uint32 weight matrix of logical shape (N, K) when transpose_b is True,
            or (K, N) otherwise.
        transpose_b: Whether b is stored transposed as (N, K).

    Returns:
        Output tensor with shape (..., N).
    """
    return quantized_matmul(
        scales=scales,
        biases=biases,
        group_size=group_size,
        bits=bits,
        a=a,
        b=b,
        transpose_b=transpose_b,
        use_simdgroup=False,
    )


def quantized_linear(
    x: mx.array,
    w: QuantizedWeights,
    bias: mx.array | None = None,
) -> mx.array:
    """
    Applies a 4-bit quantized linear transformation: y = x W^T + b.

    Dispatches to the cooperative matvec kernel for small batch/sequence counts
    (<= 8 rows) and to the configured matmul kernel for larger inputs.

    Args:
        x: Input tensor with shape (..., I), where I is the logical input dimension.
        w: Packed 4-bit quantized weight container representing shape (O, I).
        bias: Optional bias tensor with shape (O,), added to each output vector.

    Returns:
        Output tensor with shape (..., O).
    """
    if w.use_mlx_quantized_linear:
        return mlx_quantized_linear(x, w, bias)

    if x.ndim == 0:
        raise ValueError("quantized_linear expects at least one input dimension")
    if w.bits != 4:
        raise ValueError(f"only 4-bit weights are supported, got bits={w.bits}")

    expected_input_dim = w.weight.shape[-1] * (32 // w.bits)
    if x.shape[-1] != expected_input_dim:
        raise ValueError(
            f"input dimension {x.shape[-1]} does not match packed weight "
            f"dimension {expected_input_dim}"
        )

    if w.biases is None:
        raise ValueError("quantized_linear requires affine quantization biases")

    num_rows = prod(x.shape[:-1])

    # Decode and other tiny inputs benefit from the cooperative matvec kernel;
    # matrix-shaped prefill stays on the matmul schedule.
    if w.use_simdgroup_matvec and num_rows <= 8:
        result = quantized_matvec_custom(
            scales=w.scales,
            biases=w.biases,
            group_size=w.group_size,
            bits=w.bits,
            a=x,
            b=w.weight,
            transpose_b=True,
        )
    else:
        result = quantized_matmul(
            scales=w.scales,
            biases=w.biases,
            group_size=w.group_size,
            bits=w.bits,
            a=x,
            b=w.weight,
            transpose_b=True,
            use_simdgroup=w.use_simdgroup_matmul,
            use_split_k=w.use_split_k_matmul,
        )

    if bias is not None:
        result = result + bias
    return result


def quantized_embedding(x: mx.array, w: QuantizedWeights) -> mx.array:
    """
    Looks up and dequantizes rows of a packed 4-bit embedding table in one kernel.

    Args:
        x: Token index tensor of int32 or uint32 dtype with shape (...).
        w: Packed 4-bit embedding weights with group_size=128 and logical shape (V, D).

    Returns:
        Dequantized embedding tensor in bfloat16 with shape (..., D).
    """
    if w.group_size != 128:
        raise ValueError("custom embedding requires group_size=128")
    if x.dtype not in (mx.int32, mx.uint32):
        raise ValueError("custom embedding indices must be int32 or uint32")
    indices = x.astype(mx.int32)
    biases = w.biases
    if biases is None:
        biases = mx.zeros_like(w.scales)
    return tiny_llm_ext.quantized_embedding(
        mx.contiguous(indices),
        mx.contiguous(w.scales.astype(mx.bfloat16)),
        mx.contiguous(biases.astype(mx.bfloat16)),
        mx.contiguous(w.weight),
        w.group_size,
        w.bits,
    )
