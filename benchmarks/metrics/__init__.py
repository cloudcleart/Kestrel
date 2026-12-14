"""Latency, throughput, memory, and correctness metric primitives."""

from .correctness import (
    CorrectnessThresholds,
    FreeGenerationResult,
    LogitsComparison,
    TeacherForcingResult,
    compute_logits_comparison,
    compute_sequence_agreement,
    evaluate_correctness,
)
from .latency import (
    LatencySummary,
    RequestTimingTrace,
    compute_itl_ms,
    compute_latency_summary,
    percentile,
)
from .memory import (
    KvCacheStats,
    MemoryReport,
    MemorySnapshot,
    capture_memory_snapshot,
    collect_process_rss_bytes,
    compute_kv_fragmentation,
    compute_memory_amplification,
    reset_mlx_peak_memory,
)
from .throughput import (
    InferenceMetrics,
    compute_decode_throughput,
    compute_output_throughput,
    compute_prefill_throughput,
    compute_request_metrics,
    compute_tpot_ms,
)

__all__ = [
    "CorrectnessThresholds",
    "FreeGenerationResult",
    "InferenceMetrics",
    "KvCacheStats",
    "LatencySummary",
    "LogitsComparison",
    "MemoryReport",
    "MemorySnapshot",
    "RequestTimingTrace",
    "TeacherForcingResult",
    "capture_memory_snapshot",
    "collect_process_rss_bytes",
    "compute_decode_throughput",
    "compute_itl_ms",
    "compute_kv_fragmentation",
    "compute_latency_summary",
    "compute_logits_comparison",
    "compute_memory_amplification",
    "compute_output_throughput",
    "compute_prefill_throughput",
    "compute_request_metrics",
    "compute_sequence_agreement",
    "compute_tpot_ms",
    "evaluate_correctness",
    "percentile",
    "reset_mlx_peak_memory",
]
