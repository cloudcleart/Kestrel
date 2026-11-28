# Compatibility shim: moved to tiny_llm.models.qwen3.week1.

from .models.qwen3.week1 import (  # noqa: F401
    Qwen3MLP,
    Qwen3ModelWeek1,
    Qwen3MultiHeadAttention,
    Qwen3TransformerBlock,
)

__all__ = [
    "Qwen3MLP",
    "Qwen3ModelWeek1",
    "Qwen3MultiHeadAttention",
    "Qwen3TransformerBlock",
]
