# Compatibility shim: moved to tiny_llm.kernels.basics.

from .kernels.basics import linear, silu, softmax  # noqa: F401

__all__ = ["linear", "silu", "softmax"]
