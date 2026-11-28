# Compatibility shim: moved to tiny_llm.models.layers.moe.

from .models.layers.moe import (  # noqa: F401
    Moe,
    grouped_expert_linear,
    route_topk,
)

__all__ = ["Moe", "grouped_expert_linear", "route_topk"]
