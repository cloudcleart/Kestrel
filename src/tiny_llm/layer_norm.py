# Compatibility shim: moved to tiny_llm.models.layers.layer_norm.

from .models.layers.layer_norm import RMSNorm  # noqa: F401

__all__ = ["RMSNorm"]
