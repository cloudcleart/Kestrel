# Compatibility shim: split into tiny_llm.kernels.fused and
# tiny_llm.kernels.attention.

from .kernels.attention import (  # noqa: F401
    decode_attention_custom,
    scaled_dot_product_attention,
)
from .kernels.fused import FastRMSNorm, FastRoPE, swiglu  # noqa: F401

__all__ = [
    "FastRMSNorm",
    "FastRoPE",
    "decode_attention_custom",
    "scaled_dot_product_attention",
    "swiglu",
]
