"""Low-level stateless tensor operators and native Metal kernel wrappers."""

from .attention import (
    causal_mask,
    decode_attention_custom,
    paged_attention,
    scaled_dot_product_attention,
    scaled_dot_product_attention_grouped,
    scaled_dot_product_attention_simple,
)
from .basics import linear, silu, softmax
from .fused import FastRMSNorm, FastRoPE, swiglu
from .paged_cache import paged_cache_update
from .quantize import (
    QuantizedWeights,
    dequantize_linear,
    dequantize_weights,
    mlx_quantized_linear,
    quantized_embedding,
    quantized_linear,
    quantized_matmul,
    quantized_matmul_vanilla,
    quantized_matvec_custom,
)

__all__ = [
    "FastRMSNorm",
    "FastRoPE",
    "QuantizedWeights",
    "causal_mask",
    "decode_attention_custom",
    "dequantize_linear",
    "dequantize_weights",
    "linear",
    "mlx_quantized_linear",
    "paged_attention",
    "paged_cache_update",
    "quantized_embedding",
    "quantized_linear",
    "quantized_matmul",
    "quantized_matmul_vanilla",
    "quantized_matvec_custom",
    "scaled_dot_product_attention",
    "scaled_dot_product_attention_grouped",
    "scaled_dot_product_attention_simple",
    "silu",
    "softmax",
    "swiglu",
]
