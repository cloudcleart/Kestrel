# Compatibility shim: moved to tiny_llm.runtime.generate.

from .runtime.generate import (  # noqa: F401
    _DraftVerification,
    _bounded_draft,
    _greedy_step,
    _release_kv_cache,
    _verify_draft,
    simple_generate,
    simple_generate_with_kv_cache,
    speculative_generate,
)

__all__ = [
    "simple_generate",
    "simple_generate_with_kv_cache",
    "speculative_generate",
]
