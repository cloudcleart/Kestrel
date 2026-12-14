"""Unified inference engine adapters for Kestrel and MLX-LM."""

from __future__ import annotations

from typing import Any

from .base import (
    DecodeOutput,
    EngineMetadata,
    InferenceEngineAdapter,
    NativeGenerateResult,
    PrefillOutput,
    resolve_local_model_path,
)
from .kestrel import (
    KESTREL_VARIANTS,
    KestrelFusedAdapter,
    KestrelPagedAdapter,
    KestrelPagedCustomLinearAdapter,
    KestrelReferenceAdapter,
)
from .mlx_lm import MlxLmAdapter

ENGINE_ALIASES: dict[str, str] = {
    "kestrel": "kestrel-paged",
    "mlx": "mlx-lm",
    "mlx_lm": "mlx-lm",
    "reference": "kestrel-reference",
    "fused": "kestrel-fused",
    "paged": "kestrel-paged",
    "paged-custom-linear": "kestrel-paged-custom-linear",
}

ALL_ENGINES: tuple[str, ...] = (
    "mlx-lm",
    "kestrel-paged",
    "kestrel-fused",
    "kestrel-reference",
    "kestrel-paged-custom-linear",
)


def normalize_engine_name(name: str) -> str:
    """
    Normalizes an engine alias to its canonical benchmark identifier.

    Args:
        name: User-supplied engine name or alias.

    Returns:
        Canonical engine identifier from ``ALL_ENGINES``.

    Raises:
        ValueError: If ``name`` is not a recognized engine identifier or alias.
    """
    key = name.strip().lower()
    canonical = ENGINE_ALIASES.get(key, key)
    if canonical not in ALL_ENGINES:
        raise ValueError(
            f"Unknown engine {name!r}; expected one of {ALL_ENGINES} "
            f"(aliases: {sorted(ENGINE_ALIASES)})"
        )
    return canonical


def create_adapter(engine_name: str, **kwargs: Any) -> InferenceEngineAdapter:
    """
    Instantiates the requested inference engine adapter.

    Args:
        engine_name: Canonical engine name or alias.
        **kwargs: Optional engine-specific constructor arguments (e.g. ``page_size``).

    Returns:
        Uninitialized ``InferenceEngineAdapter`` instance.
    """
    canonical = normalize_engine_name(engine_name)
    if canonical == "mlx-lm":
        return MlxLmAdapter()
    if canonical == "kestrel-reference":
        return KestrelReferenceAdapter()
    if canonical == "kestrel-fused":
        return KestrelFusedAdapter(**kwargs)
    if canonical == "kestrel-paged":
        return KestrelPagedAdapter(**kwargs)
    if canonical == "kestrel-paged-custom-linear":
        return KestrelPagedCustomLinearAdapter(**kwargs)
    raise ValueError(f"Unsupported engine: {canonical}")


__all__ = [
    "ALL_ENGINES",
    "DecodeOutput",
    "ENGINE_ALIASES",
    "EngineMetadata",
    "InferenceEngineAdapter",
    "KESTREL_VARIANTS",
    "KestrelFusedAdapter",
    "KestrelPagedAdapter",
    "KestrelPagedCustomLinearAdapter",
    "KestrelReferenceAdapter",
    "MlxLmAdapter",
    "NativeGenerateResult",
    "PrefillOutput",
    "create_adapter",
    "normalize_engine_name",
    "resolve_local_model_path",
]
