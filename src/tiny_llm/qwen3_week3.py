# Compatibility shim: moved to tiny_llm.models.qwen3.week3.

from .models.qwen3.week3 import (  # noqa: F401
    Qwen3MLP,
    Qwen3ModelWeek3,
    Qwen3MultiHeadAttention,
    Qwen3TransformerBlock,
    is_qwen3_moe_sparse_layer,
)

__all__ = [
    "Qwen3MLP",
    "Qwen3ModelWeek3",
    "Qwen3MultiHeadAttention",
    "Qwen3TransformerBlock",
    "is_qwen3_moe_sparse_layer",
]
