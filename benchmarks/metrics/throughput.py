"""Inference throughput and phase-breakdown metric calculations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .latency import (
    LatencySummary,
    RequestTimingTrace,
    compute_itl_ms,
    compute_latency_summary,
)

NS_PER_MS = 1_000_000.0
NS_PER_S = 1_000_000_000.0


def compute_prefill_throughput(input_tokens: int, prefill_time_s: float) -> float:
    """
    Computes prefill throughput in tokens/second.

    Formula: ``Input Tokens / Prefill Time``.

    Args:
        input_tokens: Number of input prompt tokens.
        prefill_time_s: Prefill wall-clock duration in seconds.

    Returns:
        Prefill throughput in tokens/second, or ``0.0`` if time is non-positive.
    """
    if input_tokens <= 0 or prefill_time_s <= 0.0:
        return 0.0
    return float(input_tokens) / float(prefill_time_s)


def compute_decode_throughput(output_tokens: int, decode_time_s: float) -> float:
    """
    Computes decode throughput in tokens/second, excluding the first token.

    The first output token is generated during prefill and is therefore excluded
    from decode token counts: ``(Output Tokens - 1) / Decode Time``.

    Args:
        output_tokens: Total output tokens generated (including the first token).
        decode_time_s: Decode wall-clock duration in seconds.

    Returns:
        Decode throughput in tokens/second, or ``0.0`` when fewer than 2 tokens
        were generated or decode time is non-positive.
    """
    decode_tokens = output_tokens - 1
    if decode_tokens <= 0 or decode_time_s <= 0.0:
        return 0.0
    return float(decode_tokens) / float(decode_time_s)


def compute_tpot_ms(output_tokens: int, decode_time_ms: float) -> float:
    """
    Computes time per output token (TPOT) in milliseconds/token.

    Formula: ``Decode Time / (Output Tokens - 1)``.

    Args:
        output_tokens: Total output tokens generated (including the first token).
        decode_time_ms: Total decode duration in milliseconds.

    Returns:
        Average decode latency per post-prefill token in milliseconds, or ``0.0``
        when ``output_tokens <= 1``.
    """
    decode_tokens = output_tokens - 1
    if decode_tokens <= 0 or decode_time_ms <= 0.0:
        return 0.0
    return float(decode_time_ms) / float(decode_tokens)


def compute_output_throughput(output_tokens: int, e2e_time_s: float) -> float:
    """
    Computes end-to-end output throughput in tokens/second.

    Formula: ``Output Tokens / E2E Time``.

    Args:
        output_tokens: Total generated output tokens.
        e2e_time_s: Complete end-to-end request duration in seconds.

    Returns:
        Output throughput in tokens/second, or ``0.0`` if duration is non-positive.
    """
    if output_tokens <= 0 or e2e_time_s <= 0.0:
        return 0.0
    return float(output_tokens) / float(e2e_time_s)


@dataclass(frozen=True)
class InferenceMetrics:
    """
    Complete set of standardized inference performance metrics for one request.

    Attributes:
        input_tokens: Number of prompt input tokens.
        output_tokens: Total generated tokens (first token from prefill + decode).
        decode_tokens: Post-prefill generated tokens (``max(0, output_tokens - 1)``).
        model_load_time_ms: Time to load and materialize weights, if measured.
        prefill_time_ms: Prefill duration (forward + first-token sample) in ms.
        decode_time_ms: Decode duration for tokens 2..N in ms.
        prefill_throughput_tok_s: ``input_tokens / (prefill_time_ms / 1000)``.
        decode_throughput_tok_s: ``(output_tokens - 1) / (decode_time_ms / 1000)``.
        ttft_ms: Time to first token from request start in ms.
        tpot_ms: Time per output token after the first token in ms/token.
        e2e_latency_ms: Complete end-to-end request latency in ms.
        output_throughput_tok_s: ``output_tokens / (e2e_latency_ms / 1000)``.
        itl_summary: Token-level inter-token latency distribution summary.
        tokenize_time_ms: Tokenization overhead in ms.
        prefill_forward_ms: Model forward time during prefill in ms.
        prefill_sample_ms: Sampling time for the first token in ms.
        decode_forward_ms: Sum of decode model forward durations in ms.
        decode_sample_ms: Sum of decode sampling durations in ms.
        detokenize_time_ms: Detokenization overhead in ms.
    """

    input_tokens: int
    output_tokens: int
    decode_tokens: int
    model_load_time_ms: float | None
    prefill_time_ms: float
    decode_time_ms: float
    prefill_throughput_tok_s: float
    decode_throughput_tok_s: float
    ttft_ms: float
    tpot_ms: float
    e2e_latency_ms: float
    output_throughput_tok_s: float
    itl_summary: LatencySummary
    tokenize_time_ms: float
    prefill_forward_ms: float
    prefill_sample_ms: float
    decode_forward_ms: float
    decode_sample_ms: float
    detokenize_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serializes the metrics record to a JSON-compatible dictionary."""
        data = asdict(self)
        data["itl_summary"] = self.itl_summary.to_dict()
        return data


def compute_request_metrics(trace: RequestTimingTrace) -> InferenceMetrics:
    """
    Derives all standardized inference metrics from a raw ``RequestTimingTrace``.

    Prefill time is taken as ``prefill_forward_ns + prefill_sample_ns`` when
    populated, or falls back to ``token_timestamps_ns[0] - request_start_ns - tokenize_ns``.
    Decode time is taken as ``token_timestamps_ns[-1] - token_timestamps_ns[0]``
    when at least 2 token timestamps exist, or falls back to the sum of per-step
    decode forward + sample durations.

    Args:
        trace: Raw nanosecond timing trace for one completed request.

    Returns:
        Computed ``InferenceMetrics`` adhering to all standardized formulas.
    """
    e2e_ns = max(0, trace.request_end_ns - trace.request_start_ns)
    e2e_ms = e2e_ns / NS_PER_MS

    if trace.token_timestamps_ns:
        ttft_ns = max(0, trace.token_timestamps_ns[0] - trace.request_start_ns)
    else:
        ttft_ns = max(
            0, trace.tokenize_ns + trace.prefill_forward_ns + trace.prefill_sample_ns
        )
    ttft_ms = ttft_ns / NS_PER_MS

    explicit_prefill_ns = trace.prefill_forward_ns + trace.prefill_sample_ns
    if explicit_prefill_ns > 0:
        prefill_ns = explicit_prefill_ns
    else:
        prefill_ns = max(0, ttft_ns - trace.tokenize_ns)
    prefill_ms = prefill_ns / NS_PER_MS

    itl_ms_values = compute_itl_ms(trace.token_timestamps_ns)
    if len(trace.token_timestamps_ns) >= 2:
        decode_ns = max(0, trace.token_timestamps_ns[-1] - trace.token_timestamps_ns[0])
    else:
        decode_ns = sum(trace.decode_forward_ns) + sum(trace.decode_sample_ns)
    decode_ms = decode_ns / NS_PER_MS

    decode_tokens = max(0, trace.output_tokens - 1)
    itl_summary = compute_latency_summary(itl_ms_values, scope="token_itl")

    return InferenceMetrics(
        input_tokens=trace.input_tokens,
        output_tokens=trace.output_tokens,
        decode_tokens=decode_tokens,
        model_load_time_ms=(
            None if trace.model_load_ns is None else trace.model_load_ns / NS_PER_MS
        ),
        prefill_time_ms=prefill_ms,
        decode_time_ms=decode_ms,
        prefill_throughput_tok_s=compute_prefill_throughput(
            trace.input_tokens, prefill_ms / 1000.0
        ),
        decode_throughput_tok_s=compute_decode_throughput(
            trace.output_tokens, decode_ms / 1000.0
        ),
        ttft_ms=ttft_ms,
        tpot_ms=compute_tpot_ms(trace.output_tokens, decode_ms),
        e2e_latency_ms=e2e_ms,
        output_throughput_tok_s=compute_output_throughput(
            trace.output_tokens, e2e_ms / 1000.0
        ),
        itl_summary=itl_summary,
        tokenize_time_ms=trace.tokenize_ns / NS_PER_MS,
        prefill_forward_ms=trace.prefill_forward_ns / NS_PER_MS,
        prefill_sample_ms=trace.prefill_sample_ns / NS_PER_MS,
        decode_forward_ms=sum(trace.decode_forward_ns) / NS_PER_MS,
        decode_sample_ms=sum(trace.decode_sample_ns) / NS_PER_MS,
        detokenize_time_ms=trace.detokenize_ns / NS_PER_MS,
    )
