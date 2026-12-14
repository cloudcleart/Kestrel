"""Unit tests for latency, throughput, memory, and correctness metrics (no GPU required)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from benchmarks.metrics import (
    CorrectnessThresholds,
    RequestTimingTrace,
    capture_memory_snapshot,
    compute_decode_throughput,
    compute_itl_ms,
    compute_kv_fragmentation,
    compute_latency_summary,
    compute_logits_comparison,
    compute_memory_amplification,
    compute_output_throughput,
    compute_prefill_throughput,
    compute_request_metrics,
    compute_sequence_agreement,
    compute_tpot_ms,
    evaluate_correctness,
    percentile,
)


def test_latency_summary_and_tail_confidence():
    samples = [10.0, 12.0, 14.0, 16.0, 18.0]
    summary = compute_latency_summary(samples, scope="request")

    assert summary.count == 5
    assert summary.scope == "request"
    assert math.isclose(summary.mean_ms, 14.0)
    assert math.isclose(summary.median_ms, 14.0)
    assert math.isclose(summary.p50_ms, 14.0)
    assert math.isclose(summary.min_ms, 10.0)
    assert math.isclose(summary.max_ms, 18.0)
    assert math.isclose(summary.std_ms, math.sqrt(10.0))
    assert math.isclose(summary.cv, math.sqrt(10.0) / 14.0)
    assert summary.p95_confidence == "low_confidence"
    assert summary.p99_confidence == "insufficient"

    large_summary = compute_latency_summary([float(i) for i in range(1, 101)], scope="token_itl")
    assert large_summary.p95_confidence == "reliable"
    assert large_summary.p99_confidence == "reliable"
    assert math.isclose(percentile([1.0, 2.0, 3.0, 4.0], 50.0), 2.5)


def test_throughput_formulas_exclude_first_token_from_decode():
    assert math.isclose(compute_prefill_throughput(512, 0.25), 2048.0)
    # 128 output tokens => 127 decode tokens
    assert math.isclose(compute_decode_throughput(128, 2.0), 63.5)
    assert math.isclose(compute_tpot_ms(128, 2000.0), 2000.0 / 127.0)
    assert math.isclose(compute_output_throughput(128, 2.5), 51.2)
    assert compute_decode_throughput(1, 0.1) == 0.0
    assert compute_tpot_ms(1, 100.0) == 0.0


def test_compute_request_metrics_from_raw_timestamps():
    base = 1_000_000_000
    # Prefill takes 50 ms, then 3 decode tokens take 10 ms, 12 ms, 14 ms, detok takes 4 ms.
    ts = [
        base + 50_000_000,
        base + 60_000_000,
        base + 72_000_000,
        base + 86_000_000,
    ]
    trace = RequestTimingTrace(
        request_start_ns=base,
        request_end_ns=base + 90_000_000,
        input_tokens=200,
        output_tokens=4,
        token_timestamps_ns=ts,
        tokenize_ns=2_000_000,
        prefill_forward_ns=48_000_000,
        prefill_sample_ns=0,
        decode_forward_ns=[10_000_000, 12_000_000, 14_000_000],
        decode_sample_ns=[0, 0, 0],
        detokenize_ns=4_000_000,
        model_load_ns=500_000_000,
    )
    metrics = compute_request_metrics(trace)

    assert metrics.decode_tokens == 3
    assert math.isclose(metrics.ttft_ms, 50.0)
    assert math.isclose(metrics.prefill_time_ms, 48.0)
    assert math.isclose(metrics.decode_time_ms, 36.0)
    assert math.isclose(metrics.tpot_ms, 12.0)
    assert math.isclose(metrics.decode_throughput_tok_s, 3.0 / 0.036)
    assert math.isclose(metrics.prefill_throughput_tok_s, 200.0 / 0.048)
    assert math.isclose(metrics.e2e_latency_ms, 90.0)
    assert math.isclose(metrics.output_throughput_tok_s, 4.0 / 0.09)
    assert math.isclose(metrics.model_load_time_ms or 0.0, 500.0)
    assert compute_itl_ms(ts) == [10.0, 12.0, 14.0]
    assert math.isclose(metrics.itl_summary.median_ms, 12.0)


def test_memory_fragmentation_and_snapshot_fallback():
    assert math.isclose(compute_kv_fragmentation(1000, 750) or 0.0, 0.25)
    assert math.isclose(compute_memory_amplification(1000, 500) or 0.0, 2.0)
    assert compute_kv_fragmentation(0, 0) is None
    assert compute_memory_amplification(100, 0) is None

    # capture_memory_snapshot must never crash even without Metal/GPU.
    snap = capture_memory_snapshot(synchronize=False)
    assert snap.process_rss_bytes is None or snap.process_rss_bytes > 0


def test_correctness_logits_and_sequence_agreement():
    ref = np.array([[0.1, 2.5, -0.3, 1.2, 0.8, 3.0]], dtype=np.float32)
    cand = np.array([[0.12, 2.48, -0.25, 1.22, 0.79, 2.98]], dtype=np.float32)
    cmp = compute_logits_comparison(ref, cand)

    assert cmp.positions_compared == 1
    assert cmp.max_abs_error < 0.06
    assert cmp.mean_abs_error < 0.03
    assert cmp.cosine_similarity > 0.9998
    assert cmp.top1_agreement == 1.0
    assert cmp.top5_overlap == 1.0

    seq_ok = compute_sequence_agreement([10, 20, 30, 40], [10, 20, 30, 40])
    assert seq_ok.exact_match is True
    assert seq_ok.agreement_rate == 1.0
    assert seq_ok.first_mismatch_index is None

    seq_diff = compute_sequence_agreement([10, 20, 30, 40], [10, 20, 99, 40])
    assert seq_diff.exact_match is False
    assert seq_diff.agreement_rate == 0.75
    assert seq_diff.first_mismatch_index == 2
    assert seq_diff.prefix_match_length == 2

    verdict = evaluate_correctness(cmp, seq_ok, CorrectnessThresholds())
    assert verdict["passed"] is True

    bad_verdict = evaluate_correctness(
        cmp, seq_diff, CorrectnessThresholds(min_greedy_agreement=0.95)
    )
    assert bad_verdict["passed"] is False
    assert any("greedy_agreement" in f for f in bad_verdict["failures"])
