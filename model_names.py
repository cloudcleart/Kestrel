# Compatibility shim: moved to tiny_llm.models.registry.

from tiny_llm.models.registry import (  # noqa: F401
    MODEL_SHORTCUTS,
    shortcut_name_to_full_name,
)

__all__ = ["MODEL_SHORTCUTS", "shortcut_name_to_full_name"]
