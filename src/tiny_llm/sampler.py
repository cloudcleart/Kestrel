# Compatibility shim: moved to tiny_llm.runtime.sampler.

from .runtime.sampler import make_sampler  # noqa: F401

__all__ = ["make_sampler"]
