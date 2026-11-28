# Compatibility shim: moved to tiny_llm.models.qwen3.paged_model.

from .models.qwen3.paged_model import (  # noqa: F401
    Qwen3MLP,
    Qwen3ModelWeek3,
    Qwen3MultiHeadAttention,
    Qwen3PagedModel,
    Qwen3TransformerBlock,
    is_qwen3_moe_sparse_layer,
)

__all__ = [
    "Qwen3MLP",
    "Qwen3ModelWeek3",
    "Qwen3MultiHeadAttention",
    "Qwen3PagedModel",
    "Qwen3TransformerBlock",
    "is_qwen3_moe_sparse_layer",
]
