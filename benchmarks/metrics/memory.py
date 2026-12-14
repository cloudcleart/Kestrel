"""Memory telemetry for MLX unified memory, process RSS, and KV cache accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import resource
import sys
from typing import Any

BYTES_PER_MIB = 1024.0 * 1024.0

UNIFIED_MEMORY_NOTE = (
    "Apple Silicon uses unified memory: Process RSS and MLX GPU allocations overlap "
    "in physical RAM and must NOT be summed."
)


def compute_kv_fragmentation(allocated_bytes: int | None, used_bytes: int | None) -> float | None:
    """
    Computes KV cache internal fragmentation ratio in ``[0.0, 1.0]``.

    Formula: ``(allocated_bytes - used_bytes) / allocated_bytes``.

    Args:
        allocated_bytes: Total allocated backing bytes for KV cache storage.
        used_bytes: Logical bytes occupied by valid cached tokens.

    Returns:
        Internal fragmentation fraction, or ``None`` if inputs are unavailable
        or ``allocated_bytes <= 0``.
    """
    if allocated_bytes is None or used_bytes is None or allocated_bytes <= 0:
        return None
    wasted = max(0, allocated_bytes - used_bytes)
    return float(wasted) / float(allocated_bytes)


def compute_memory_amplification(
    allocated_bytes: int | None, used_bytes: int | None
) -> float | None:
    """
    Computes KV cache memory amplification factor (``allocated / used``).

    Args:
        allocated_bytes: Total allocated backing bytes.
        used_bytes: Logical bytes occupied by valid tokens.

    Returns:
        Amplification ratio (>= 1.0 for normal over-allocation), or ``None`` if
        unavailable or ``used_bytes <= 0``.
    """
    if allocated_bytes is None or used_bytes is None or used_bytes <= 0:
        return None
    return float(allocated_bytes) / float(used_bytes)


def collect_process_rss_bytes() -> tuple[int | None, str | None]:
    """
    Reads current process resident set size (RSS) in bytes.

    Prefers ``psutil`` when installed for instantaneous RSS; otherwise falls
    back to ``resource.getrusage(RUSAGE_SELF).ru_maxrss`` (peak RSS on macOS,
    already in bytes; KiB on Linux).

    Returns:
        Tuple of ``(rss_bytes, na_reason)``.
    """
    try:
        import psutil  # type: ignore[import-untyped]

        return int(psutil.Process().memory_info().rss), None
    except Exception:
        pass

    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return int(usage), "fallback: ru_maxrss (peak RSS, psutil unavailable)"
        return int(usage) * 1024, "fallback: ru_maxrss (peak RSS, psutil unavailable)"
    except Exception as exc:
        return None, f"process RSS unavailable: {exc}"


@dataclass(frozen=True)
class MemorySnapshot:
    """
    Point-in-time memory reading combining MLX allocator metrics and process RSS.

    Attributes:
        active_bytes: Live MLX array bytes (``mx.get_active_memory()``).
        peak_bytes: Peak MLX active bytes since last reset (``mx.get_peak_memory()``).
        cache_bytes: Cached MLX allocator pool bytes (``mx.get_cache_memory()``).
        process_rss_bytes: OS process RSS in bytes (not additive with MLX memory).
        na_reasons: Explanations for any metric that could not be collected.
    """

    active_bytes: int | None
    peak_bytes: int | None
    cache_bytes: int | None
    process_rss_bytes: int | None
    na_reasons: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serializes snapshot with both byte and MiB representations."""
        return {
            "active_bytes": self.active_bytes,
            "active_mb": None if self.active_bytes is None else self.active_bytes / BYTES_PER_MIB,
            "peak_bytes": self.peak_bytes,
            "peak_mb": None if self.peak_bytes is None else self.peak_bytes / BYTES_PER_MIB,
            "cache_bytes": self.cache_bytes,
            "cache_mb": None if self.cache_bytes is None else self.cache_bytes / BYTES_PER_MIB,
            "process_rss_bytes": self.process_rss_bytes,
            "process_rss_mb": (
                None if self.process_rss_bytes is None else self.process_rss_bytes / BYTES_PER_MIB
            ),
            "na_reasons": dict(self.na_reasons),
            "unified_memory_note": UNIFIED_MEMORY_NOTE,
        }


@dataclass(frozen=True)
class KvCacheStats:
    """
    KV cache allocation, occupancy, fragmentation, and copy accounting.

    Attributes:
        cache_type: Descriptive cache identifier (e.g. ``"kestrel_paged"``).
        allocated_bytes: Total allocated backing bytes across all layers.
        used_bytes: Logical bytes currently occupied by live KV entries.
        internal_fragmentation: ``(allocated - used) / allocated`` ratio.
        memory_amplification: ``allocated / used`` ratio.
        allocation_count: Number of page or buffer allocations observed.
        growth_count: Number of backing-storage resizes/growths.
        copied_bytes: Bytes copied during storage growth or dense staging.
        live_pages: Active logical pages (paged caches only).
        capacity_pages: Backing pool capacity in pages (paged caches only).
        page_size: Token slots per physical page (paged caches only).
        na_reasons: Reasons for any field unavailable for this engine/cache.
    """

    cache_type: str
    allocated_bytes: int | None = None
    used_bytes: int | None = None
    internal_fragmentation: float | None = None
    memory_amplification: float | None = None
    allocation_count: int | None = None
    growth_count: int | None = None
    copied_bytes: int | None = None
    live_pages: int | None = None
    capacity_pages: int | None = None
    page_size: int | None = None
    na_reasons: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serializes KV cache stats with byte and MiB fields."""
        data = asdict(self)
        data["allocated_mb"] = (
            None if self.allocated_bytes is None else self.allocated_bytes / BYTES_PER_MIB
        )
        data["used_mb"] = (
            None if self.used_bytes is None else self.used_bytes / BYTES_PER_MIB
        )
        data["copied_mb"] = (
            None if self.copied_bytes is None else self.copied_bytes / BYTES_PER_MIB
        )
        return data


@dataclass(frozen=True)
class MemoryReport:
    """
    Structured memory breakdown separating resident weights, inference delta, and peak.

    Attributes:
        model_weight_bytes: Resident MLX active memory attributed to loaded weights.
        peak_memory_bytes: Whole-run peak MLX active memory.
        inference_delta_bytes: Additional peak MLX memory above resident weights.
        active_memory_bytes: Post-run active MLX memory.
        mlx_cache_memory_bytes: Post-run MLX allocator cache memory.
        process_rss_bytes: Process RSS at measurement time.
        kv_cache: Optional KV cache breakdown.
        na_reasons: Reasons for any unmeasurable metric.
        unified_memory_note: Reminder that RSS and MLX memory overlap on Apple Silicon.
    """

    model_weight_bytes: int | None
    peak_memory_bytes: int | None
    inference_delta_bytes: int | None
    active_memory_bytes: int | None
    mlx_cache_memory_bytes: int | None
    process_rss_bytes: int | None
    kv_cache: KvCacheStats | None = None
    na_reasons: dict[str, str] = field(default_factory=dict)
    unified_memory_note: str = UNIFIED_MEMORY_NOTE

    def to_dict(self) -> dict[str, Any]:
        """Serializes memory report to a JSON-compatible dictionary."""
        return {
            "model_weight_bytes": self.model_weight_bytes,
            "model_weight_mb": (
                None if self.model_weight_bytes is None else self.model_weight_bytes / BYTES_PER_MIB
            ),
            "peak_memory_bytes": self.peak_memory_bytes,
            "peak_memory_mb": (
                None if self.peak_memory_bytes is None else self.peak_memory_bytes / BYTES_PER_MIB
            ),
            "inference_delta_bytes": self.inference_delta_bytes,
            "inference_delta_mb": (
                None
                if self.inference_delta_bytes is None
                else self.inference_delta_bytes / BYTES_PER_MIB
            ),
            "active_memory_bytes": self.active_memory_bytes,
            "active_memory_mb": (
                None if self.active_memory_bytes is None else self.active_memory_bytes / BYTES_PER_MIB
            ),
            "mlx_cache_memory_bytes": self.mlx_cache_memory_bytes,
            "mlx_cache_memory_mb": (
                None
                if self.mlx_cache_memory_bytes is None
                else self.mlx_cache_memory_bytes / BYTES_PER_MIB
            ),
            "process_rss_bytes": self.process_rss_bytes,
            "process_rss_mb": (
                None if self.process_rss_bytes is None else self.process_rss_bytes / BYTES_PER_MIB
            ),
            "kv_cache": None if self.kv_cache is None else self.kv_cache.to_dict(),
            "na_reasons": dict(self.na_reasons),
            "unified_memory_note": self.unified_memory_note,
        }


def _import_mlx() -> Any | None:
    """Lazily imports ``mlx.core`` without failing headless CPU-only unit tests."""
    try:
        import mlx.core as mx

        return mx
    except Exception:
        return None


def reset_mlx_peak_memory() -> bool:
    """
    Resets MLX's peak memory watermark using the official top-level API.

    Returns:
        True if the reset succeeded, False if MLX or Metal is unavailable.
    """
    mx = _import_mlx()
    if mx is None:
        return False
    reset_fn = getattr(mx, "reset_peak_memory", None)
    if reset_fn is None and hasattr(mx, "metal"):
        reset_fn = getattr(mx.metal, "reset_peak_memory", None)
    if reset_fn is None:
        return False
    try:
        reset_fn()
        return True
    except Exception:
        return False


def capture_memory_snapshot(*, synchronize: bool = True) -> MemorySnapshot:
    """
    Captures MLX active/peak/cache memory and process RSS.

    Uses official top-level MLX memory APIs (``mx.get_active_memory``,
    ``mx.get_peak_memory``, ``mx.get_cache_memory``) with graceful fallback
    and explicit ``na_reasons`` when unavailable (e.g. headless/no-GPU runs).

    Args:
        synchronize: Whether to call ``mx.synchronize()`` before reading stats.

    Returns:
        Populated ``MemorySnapshot``.
    """
    na_reasons: dict[str, str] = {}
    active_bytes: int | None = None
    peak_bytes: int | None = None
    cache_bytes: int | None = None

    mx = _import_mlx()
    if mx is None:
        reason = "MLX runtime unavailable in this environment"
        na_reasons["active_memory"] = reason
        na_reasons["peak_memory"] = reason
        na_reasons["mlx_cache_memory"] = reason
    else:
        if synchronize:
            sync_fn = getattr(mx, "synchronize", None)
            if callable(sync_fn):
                try:
                    sync_fn()
                except Exception:
                    pass

        for field_name, attr_name in (
            ("active_memory", "get_active_memory"),
            ("peak_memory", "get_peak_memory"),
            ("mlx_cache_memory", "get_cache_memory"),
        ):
            getter = getattr(mx, attr_name, None)
            if getter is None and hasattr(mx, "metal"):
                getter = getattr(mx.metal, attr_name, None)
            if getter is None:
                na_reasons[field_name] = f"MLX API {attr_name} not available"
                continue
            try:
                value = int(getter())
                if field_name == "active_memory":
                    active_bytes = value
                elif field_name == "peak_memory":
                    peak_bytes = value
                else:
                    cache_bytes = value
            except Exception as exc:
                na_reasons[field_name] = f"{attr_name} failed: {exc}"

    rss_bytes, rss_note = collect_process_rss_bytes()
    if rss_note is not None:
        na_reasons["process_rss"] = rss_note

    return MemorySnapshot(
        active_bytes=active_bytes,
        peak_bytes=peak_bytes,
        cache_bytes=cache_bytes,
        process_rss_bytes=rss_bytes,
        na_reasons=na_reasons,
    )
