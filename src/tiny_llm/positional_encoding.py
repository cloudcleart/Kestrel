# Compatibility shim: moved to tiny_llm.models.layers.rope.

from .models.layers.rope import RoPE  # noqa: F401

__all__ = ["RoPE"]
