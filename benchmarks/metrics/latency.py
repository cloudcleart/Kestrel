"""Latency distribution statistics and raw nanosecond timing traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Sequence


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """
    Computes the linear-interpolated percentile (R-7 / NumPy default) on sorted data.

    Args:
        sorted_values: Non-empty ascending sequence of numeric values.
        q: Percentile in ``[0.0, 100.0]``.

    Returns:
        Interpolated percentile value as a float.

    Raises:
        ValueError: If ``sorted_values`` is empty or ``q`` is outside ``[0, 100]``.
    """
    if not sorted_values:
        raise ValueError("sorted_values must not be empty")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile q must be in [0, 100], got {q}")
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = (q / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def tail_confidence(sample_count: int, quantile: float) -> str:
    """
    Classifies statistical reliability for a tail quantile given sample size.

    Args:
        sample_count: Number of observed samples.
        quantile: Target percentile (e.g. ``95.0`` or ``99.0``).

    Returns:
        Confidence label: ``"reliable"``, ``"low_confidence"``, or ``"insufficient"``.
    """
    if sample_count <= 0:
        return "insufficient"
    if quantile >= 99.0:
        if sample_count >= 100:
            return "reliable"
        if sample_count >= 20:
            return "low_confidence"
        return "insufficient"
    if quantile >= 95.0:
        if sample_count >= 20:
            return "reliable"
        if sample_count >= 5:
            return "low_confidence"
        return "insufficient"
    return "reliable" if sample_count >= 5 else "low_confidence"


@dataclass(frozen=True)
class LatencySummary:
    """
    Summary statistics for a latency distribution in milliseconds.

    Attributes:
        scope: Distribution scope (``"request"``, ``"token_itl"``, or ``"operator"``).
        count: Number of samples.
        mean_ms: Arithmetic mean in milliseconds.
        median_ms: Median (P50) in milliseconds.
        p50_ms: Alias equal to ``median_ms``.
        p90_ms: 90th percentile in milliseconds.
        p95_ms: 95th percentile in milliseconds.
        p99_ms: 99th percentile in milliseconds.
        min_ms: Minimum sample in milliseconds.
        max_ms: Maximum sample in milliseconds.
        std_ms: Sample standard deviation (``ddof=1`` when ``count > 1``).
        cv: Coefficient of variation (``std_ms / mean_ms``).
        p95_confidence: Statistical confidence label for P95.
        p99_confidence: Statistical confidence label for P99.
    """

    scope: str
    count: int
    mean_ms: float
    median_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    cv: float
    p95_confidence: str
    p99_confidence: str

    def to_dict(self) -> dict[str, Any]:
        """Serializes the latency summary to a JSON-compatible dictionary."""
        return asdict(self)


def compute_latency_summary(
    samples_ms: Sequence[float],
    *,
    scope: str = "request",
) -> LatencySummary:
    """
    Computes full distribution statistics from latency samples in milliseconds.

    Args:
        samples_ms: Sequence of latency observations in milliseconds.
        scope: Scope label distinguishing request-level vs token-level ITL stats.

    Returns:
        Populated ``LatencySummary`` instance. When ``samples_ms`` is empty,
        numeric fields are ``0.0`` and tail confidences are ``"insufficient"``.
    """
    count = len(samples_ms)
    if count == 0:
        return LatencySummary(
            scope=scope,
            count=0,
            mean_ms=0.0,
            median_ms=0.0,
            p50_ms=0.0,
            p90_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
            std_ms=0.0,
            cv=0.0,
            p95_confidence="insufficient",
            p99_confidence="insufficient",
        )

    ordered = sorted(float(v) for v in samples_ms)
    mean_val = sum(ordered) / count
    if count > 1:
        variance = sum((v - mean_val) ** 2 for v in ordered) / (count - 1)
        std_val = math.sqrt(variance)
    else:
        std_val = 0.0
    cv_val = std_val / mean_val if mean_val > 0.0 else 0.0
    p50 = percentile(ordered, 50.0)

    return LatencySummary(
        scope=scope,
        count=count,
        mean_ms=mean_val,
        median_ms=p50,
        p50_ms=p50,
        p90_ms=percentile(ordered, 90.0),
        p95_ms=percentile(ordered, 95.0),
        p99_ms=percentile(ordered, 99.0),
        min_ms=ordered[0],
        max_ms=ordered[-1],
        std_ms=std_val,
        cv=cv_val,
        p95_confidence=tail_confidence(count, 95.0),
        p99_confidence=tail_confidence(count, 99.0),
    )


def compute_itl_ms(token_timestamps_ns: Sequence[int]) -> list[float]:
    """
    Computes inter-token latencies (ITL) in milliseconds from monotonic timestamps.

    Args:
        token_timestamps_ns: Sequence of ``time.perf_counter_ns()`` timestamps
            recorded immediately after each output token becomes available
            (index 0 is the first token emitted by prefill).

    Returns:
        List of ``max(0, len(token_timestamps_ns) - 1)`` inter-token intervals
        in milliseconds.
    """
    if len(token_timestamps_ns) < 2:
        return []
    return [
        (token_timestamps_ns[i] - token_timestamps_ns[i - 1]) / 1_000_000.0
        for i in range(1, len(token_timestamps_ns))
    ]


@dataclass
class RequestTimingTrace:
    """
    Raw monotonic nanosecond timestamps and per-stage breakdowns for one request.

    Preserves raw timestamps so downstream analysis can inspect ITL spikes,
    page-boundary crossings, and exact phase boundaries without relying solely
    on pre-aggregated summaries.

    Attributes:
        request_start_ns: Monotonic timestamp at request start.
        request_end_ns: Monotonic timestamp at request completion.
        input_tokens: Number of prompt input tokens.
        output_tokens: Total number of emitted output tokens (including first token).
        token_timestamps_ns: Completion timestamp for each emitted token.
        tokenize_ns: Total tokenization duration in nanoseconds.
        prefill_forward_ns: Prefill model forward pass duration in nanoseconds.
        prefill_sample_ns: First-token sampling duration in nanoseconds.
        decode_forward_ns: Forward durations, or host token intervals including
            sampling when Native generation cannot separate these operations.
        decode_sample_ns: Per-decode-step sampling durations in nanoseconds.
        detokenize_ns: Total detokenization duration in nanoseconds.
        model_load_ns: Model loading & weight materialization time (if measured).
        generation_end_ns: Optional time the token iterator finished.
        device_drained_ns: Optional time after the end-of-stream device fence.
        cleanup_end_ns: Optional time after memory sampling and cache cleanup.
    """

    request_start_ns: int
    request_end_ns: int
    input_tokens: int
    output_tokens: int
    token_timestamps_ns: list[int] = field(default_factory=list)
    tokenize_ns: int = 0
    prefill_forward_ns: int = 0
    prefill_sample_ns: int = 0
    decode_forward_ns: list[int] = field(default_factory=list)
    decode_sample_ns: list[int] = field(default_factory=list)
    detokenize_ns: int = 0
    model_load_ns: int | None = None
    generation_end_ns: int | None = None
    device_drained_ns: int | None = None
    cleanup_end_ns: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializes raw timing trace to a JSON-compatible dictionary."""
        return asdict(self)
