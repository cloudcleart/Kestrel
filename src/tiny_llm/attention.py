# Compatibility shim: split into tiny_llm.kernels.attention and
# tiny_llm.models.layers.attention.

from .kernels.attention import (  # noqa: F401
    causal_mask,
    paged_attention,
    scaled_dot_product_attention_grouped,
    scaled_dot_product_attention_simple,
)
from .models.layers.attention import SimpleMultiHeadAttention  # noqa: F401

__all__ = [
    "SimpleMultiHeadAttention",
    "causal_mask",
    "paged_attention",
    "scaled_dot_product_attention_grouped",
    "scaled_dot_product_attention_simple",
]
