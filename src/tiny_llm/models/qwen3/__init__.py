"""Qwen3 model implementations: reference (stateless), fused (dense KV), and paged (paged KV/MoE)."""

from .fused_model import (
    DECODE_ATTENTION_MAX_CONTEXT,
    DECODE_ATTENTION_MAX_QUERY,
    WEEK2_CHECKPOINTS,
    Qwen3FusedModel,
    Qwen3ModelWeek2,
)
from .paged_model import (
    Qwen3ModelWeek3,
    Qwen3PagedModel,
    is_qwen3_moe_sparse_layer,
)
from .reference_model import Qwen3ModelWeek1, Qwen3ReferenceModel

__all__ = [
    "DECODE_ATTENTION_MAX_CONTEXT",
    "DECODE_ATTENTION_MAX_QUERY",
    "Qwen3FusedModel",
    "Qwen3ModelWeek1",
    "Qwen3ModelWeek2",
    "Qwen3ModelWeek3",
    "Qwen3PagedModel",
    "Qwen3ReferenceModel",
    "WEEK2_CHECKPOINTS",
    "is_qwen3_moe_sparse_layer",
]
