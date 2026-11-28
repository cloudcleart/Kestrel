"""Qwen3 model implementations across Week 1 (dense), Week 2 (fused), and Week 3 (paged/MoE)."""

from .week1 import Qwen3ModelWeek1
from .week2 import (
    DECODE_ATTENTION_MAX_CONTEXT,
    DECODE_ATTENTION_MAX_QUERY,
    WEEK2_CHECKPOINTS,
    Qwen3ModelWeek2,
)
from .week3 import Qwen3ModelWeek3, is_qwen3_moe_sparse_layer

__all__ = [
    "DECODE_ATTENTION_MAX_CONTEXT",
    "DECODE_ATTENTION_MAX_QUERY",
    "Qwen3ModelWeek1",
    "Qwen3ModelWeek2",
    "Qwen3ModelWeek3",
    "WEEK2_CHECKPOINTS",
    "is_qwen3_moe_sparse_layer",
]
