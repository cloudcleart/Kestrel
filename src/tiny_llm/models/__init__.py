"""Model implementations, layers, and model dispatch factories."""

from typing import Any

from .layers import (
    Embedding,
    Moe,
    QuantizedEmbedding,
    RMSNorm,
    RoPE,
    SimpleMultiHeadAttention,
    grouped_expert_linear,
    route_topk,
)
from .qwen3 import (
    DECODE_ATTENTION_MAX_CONTEXT,
    DECODE_ATTENTION_MAX_QUERY,
    WEEK2_CHECKPOINTS,
    Qwen3FusedModel,
    Qwen3ModelWeek1,
    Qwen3ModelWeek2,
    Qwen3ModelWeek3,
    Qwen3PagedModel,
    Qwen3ReferenceModel,
    is_qwen3_moe_sparse_layer,
)
from .registry import MODEL_SHORTCUTS, shortcut_name_to_full_name


def dispatch_model(model_name: str, mlx_model: Any, week: int, **kwargs: Any) -> Any:
    """
    Constructs the tiny_llm model wrapper for the given model name and tier.

    Args:
        model_name: Shortcut alias or full model name (e.g. "qwen3-4b").
        mlx_model: Loaded MLX reference model holding pretrained weights and args.
        week: Model implementation tier (1: reference, 2: fused, 3: paged).
        **kwargs: Additional keyword arguments forwarded to the model constructor.

    Returns:
        An initialized Qwen3ReferenceModel, Qwen3FusedModel, or Qwen3PagedModel.

    Raises:
        ValueError: If the model family or tier number is not supported.
    """
    model_name = shortcut_name_to_full_name(model_name)
    is_qwen3 = model_name.startswith("Qwen/Qwen3")
    if week == 1 and is_qwen3:
        return Qwen3ReferenceModel(mlx_model, **kwargs)
    elif week == 2 and is_qwen3:
        return Qwen3FusedModel(mlx_model, **kwargs)
    elif week == 3 and is_qwen3:
        return Qwen3PagedModel(mlx_model, **kwargs)
    else:
        raise ValueError(f"{model_name} for week {week} not supported")


def dispatch_week3_batch_model(model_name: str, mlx_model: Any) -> Any:
    """
    Builds the dense-cache batching scheduler model with MLX quantized projections.

    Args:
        model_name: Shortcut alias or full model name.
        mlx_model: Loaded MLX reference model holding pretrained weights and args.

    Returns:
        A Qwen3FusedModel instance configured to use MLX quantized linear layers.
    """
    return dispatch_model(model_name, mlx_model, week=2, use_mlx_quantized_linear=True)


__all__ = [
    "DECODE_ATTENTION_MAX_CONTEXT",
    "DECODE_ATTENTION_MAX_QUERY",
    "Embedding",
    "MODEL_SHORTCUTS",
    "Moe",
    "QuantizedEmbedding",
    "Qwen3FusedModel",
    "Qwen3ModelWeek1",
    "Qwen3ModelWeek2",
    "Qwen3ModelWeek3",
    "Qwen3PagedModel",
    "Qwen3ReferenceModel",
    "RMSNorm",
    "RoPE",
    "SimpleMultiHeadAttention",
    "WEEK2_CHECKPOINTS",
    "dispatch_model",
    "dispatch_week3_batch_model",
    "grouped_expert_linear",
    "is_qwen3_moe_sparse_layer",
    "route_topk",
    "shortcut_name_to_full_name",
]
