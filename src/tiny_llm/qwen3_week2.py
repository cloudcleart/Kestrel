# Compatibility shim: moved to tiny_llm.models.qwen3.week2.

from .models.qwen3.week2 import (  # noqa: F401
    DECODE_ATTENTION_MAX_CONTEXT,
    DECODE_ATTENTION_MAX_QUERY,
    WEEK2_CHECKPOINTS,
    Qwen3MLP,
    Qwen3ModelWeek2,
    Qwen3MultiHeadAttention,
    Qwen3TransformerBlock,
)

__all__ = [
    "DECODE_ATTENTION_MAX_CONTEXT",
    "DECODE_ATTENTION_MAX_QUERY",
    "WEEK2_CHECKPOINTS",
    "Qwen3MLP",
    "Qwen3ModelWeek2",
    "Qwen3MultiHeadAttention",
    "Qwen3TransformerBlock",
]
