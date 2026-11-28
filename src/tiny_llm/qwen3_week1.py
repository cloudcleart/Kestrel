# Compatibility shim: moved to tiny_llm.models.qwen3.reference_model.

from .models.qwen3.reference_model import (  # noqa: F401
    Qwen3MLP,
    Qwen3ModelWeek1,
    Qwen3MultiHeadAttention,
    Qwen3ReferenceModel,
    Qwen3TransformerBlock,
)

__all__ = [
    "Qwen3MLP",
    "Qwen3ModelWeek1",
    "Qwen3MultiHeadAttention",
    "Qwen3ReferenceModel",
    "Qwen3TransformerBlock",
]
