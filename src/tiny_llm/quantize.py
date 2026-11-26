# Compatibility shim: moved to tiny_llm.kernels.quantize.

from .kernels.quantize import (  # noqa: F401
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
    "QuantizedWeights",
    "dequantize_linear",
    "dequantize_weights",
    "mlx_quantized_linear",
    "quantized_embedding",
    "quantized_linear",
    "quantized_matmul",
    "quantized_matmul_vanilla",
    "quantized_matvec_custom",
]
