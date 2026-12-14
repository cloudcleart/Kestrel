"""Unit tests for reports, SVG visualization, and regression detection (no GPU)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from benchmarks.regression import (
    RegressionThresholds,
    check_comparability,
    compare_summaries,
)
from benchmarks.reports import (
    compute_relative_metrics,
    generate_all_charts,
    render_markdown_report,
    write_csv_reports,
    write_json_reports,
    write_markdown_report,
)


def _sample_summary(
    *,
    kestrel_decode: float = 90.0,
    kestrel_prefill: float = 500.0,
    kestrel_ttft: float = 250.0,
    kestrel_peak_mb: float = 900.0,
    decode_std: float = 1.0,
    correctness_passed: bool = True,
    max_abs_err: float = 0.05,
) -> dict:
    return {
        "model": {
            "model_id": "Qwen/Qwen3-0.6B-MLX-4bit",
            "revision": "abc123",
            "quantization": {"bits": 4, "group_size": 128, "mode": "affine"},
        },
        "environment": {
            "timestamp_utc": "2026-12-12T00:00:00+00:00",
            "git": {"commit_sha": "deadbeef", "working_tree_dirty": False},
            "host": {
                "cpu_model": "Apple M1",
                "gpu_model": "Apple M1",
                "gpu_core_count": "8",
                "physical_memory": "8 GB",
                "physical_memory_bytes": 8589934592,
                "macos_version": "15.0",
            },
            "software": {
                "python_version": "3.12.10",
                "mlx_version": "0.32.0",
                "mlx_lm_version": "0.31.3",
            },
        },
        "inference_controlled": {
            "engines": {
                "mlx-lm": {
                    "engine_id": "mlx-lm",
                    "weight_format": "W4",
                    "attention_backend": "mx.fast.sdpa",
                    "linear_backend": "mx.quantized_matmul",
                    "kv_cache_type": "mlx_lm.KVCache",
                    "custom_kernels": [],
                },
                "kestrel-paged": {
                    "engine_id": "kestrel-paged",
                    "weight_format": "W4",
                    "attention_backend": "Kestrel paged_attention",
                    "linear_backend": "mx.quantized_matmul",
                    "kv_cache_type": "TinyKvPagedCache",
                    "custom_kernels": ["paged_attention", "rms_norm"],
                },
            },
            "cases": [
                {
                    "engine": "mlx-lm",
                    "sample_id": "synthetic_in128_out128_b1",
                    "dataset": "synthetic",
                    "bucket": "0-256",
                    "mode": "controlled",
                    "ignore_eos": True,
                    "input_tokens": 128,
                    "output_tokens_median": 128.0,
                    "num_observations": 3,
                    "model_load_time_ms": 300.0,
                    "prefill_throughput_tok_s": {"median": 600.0, "std": 5.0},
                    "decode_throughput_tok_s": {"median": 100.0, "std": 1.0},
                    "output_throughput_tok_s": {"median": 80.0, "std": 1.0},
                    "ttft_ms": {"median_ms": 200.0, "p95_ms": 210.0, "std_ms": 2.0, "p95_confidence": "insufficient"},
                    "tpot_ms": {"median_ms": 10.0, "p95_ms": 10.5},
                    "e2e_latency_ms": {"median_ms": 1470.0},
                    "itl_ms": {"median_ms": 10.0, "p95_ms": 10.5, "p99_ms": 11.0, "count": 381, "p99_confidence": "reliable"},
                    "tokenize_time_ms_median": 0.0,
                    "detokenize_time_ms_median": 0.0,
                    "memory": {
                        "model_weight_mb": 400.0,
                        "peak_memory_mb": 1000.0,
                        "inference_delta_mb": 600.0,
                        "kv_allocated_mb": 14.0,
                        "kv_used_mb": 7.0,
                        "process_rss_mb": 1200.0,
                    },
                },
                {
                    "engine": "kestrel-paged",
                    "sample_id": "synthetic_in128_out128_b1",
                    "dataset": "synthetic",
                    "bucket": "0-256",
                    "mode": "controlled",
                    "ignore_eos": True,
                    "input_tokens": 128,
                    "output_tokens_median": 128.0,
                    "num_observations": 3,
                    "model_load_time_ms": 320.0,
                    "prefill_throughput_tok_s": {"median": kestrel_prefill, "std": 5.0},
                    "decode_throughput_tok_s": {"median": kestrel_decode, "std": decode_std},
                    "output_throughput_tok_s": {"median": 72.0, "std": 1.0},
                    "ttft_ms": {"median_ms": kestrel_ttft, "p95_ms": kestrel_ttft + 5.0, "std_ms": 2.0, "p95_confidence": "insufficient"},
                    "tpot_ms": {"median_ms": 11.1, "p95_ms": 11.5},
                    "e2e_latency_ms": {"median_ms": 1660.0},
                    "itl_ms": {"median_ms": 11.1, "p95_ms": 11.5, "p99_ms": 12.0, "count": 381, "p99_confidence": "reliable"},
                    "tokenize_time_ms_median": 0.0,
                    "detokenize_time_ms_median": 0.0,
                    "memory": {
                        "model_weight_mb": 400.0,
                        "peak_memory_mb": kestrel_peak_mb,
                        "inference_delta_mb": kestrel_peak_mb - 400.0,
                        "kv_allocated_mb": 14.0,
                        "kv_used_mb": 7.0,
                        "process_rss_mb": 1150.0,
                    },
                },
            ],
        },
        "correctness": {
            "overall_passed": correctness_passed,
            "engines": {
                "kestrel-paged": {
                    "passed": correctness_passed,
                    "mean_greedy_agreement": 1.0,
                    "aggregate_logits": {
                        "max_abs_error": max_abs_err,
                        "mean_abs_error": 0.005,
                        "cosine_similarity": 0.99999,
                        "top1_agreement": 1.0,
                        "top5_overlap": 1.0,
                    },
                }
            },
        },
        "kernel": {
            "results": [
                {
                    "operator": "RMSNorm",
                    "phase": "decode",
                    "shape": "B=1, L=1, D=1024",
                    "dtype": "bfloat16",
                    "mlx_us": 40.0,
                    "kestrel_us": 35.0,
                    "speedup": 40.0 / 35.0,
                    "max_abs_error": 1e-3,
                    "kestrel_bandwidth_gb_s": 0.2,
                    "kestrel_gflops": 0.1,
                }
            ]
        },
        "kv_cache": {
            "context_growth": [
                {
                    "cache_backend": "kestrel_paged",
                    "context_length": 128,
                    "kv_used_mb_model": 7.5,
                    "kv_allocated_mb_model": 28.0,
                    "internal_fragmentation": 0.73,
                    "growth_count_model": 28,
                    "copied_bytes_model": 0,
                    "decode_latency_ms": {"median_ms": 0.4},
                    "attention_latency_ms": {"median_ms": 0.2},
                }
            ],
            "lifecycle_check": {
                "passed": True,
                "reused_page_allocations": 27,
                "leaked_pages_detected": False,
                "memory_growth_after_first_cycle_mb": 0.0,
            },
        },
    }


def test_relative_metrics_formulas():
    summary = _sample_summary()
    rel = compute_relative_metrics(summary["inference_controlled"]["cases"])
    assert len(rel) == 1
    row = rel[0]
    # Kestrel decode 90 / MLX 100 * 100% = 90%
    assert math.isclose(row["decode_rel_pct"], 90.0)
    # Latency: MLX 200 / Kestrel 250 * 100% = 80%
    assert math.isclose(row["ttft_rel_pct"], 80.0)
    # Memory saving: (1000 - 900) / 1000 * 100% = +10%
    assert math.isclose(row["memory_saving_pct"], 10.0)


def test_report_writers_and_svg_charts(tmp_path: Path):
    summary = _sample_summary()
    env = summary["environment"]

    json_paths = write_json_reports(
        tmp_path,
        environment=env,
        config={"suite": "quick"},
        summary=summary,
        raw_samples=[{"engine": "mlx-lm", "input_tokens": 128}],
    )
    assert all(p.exists() for p in json_paths.values())

    csv_paths = write_csv_reports(tmp_path, summary)
    assert csv_paths["summary_csv"].exists()
    with csv_paths["summary_csv"].open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2

    md_path = write_markdown_report(tmp_path, summary, env)
    md_text = md_path.read_text(encoding="utf-8")
    assert "### Inference Performance" in md_text
    assert "### Relative Performance (MLX-LM = 100%)" in md_text
    assert "## Kernel Performance" in md_text
    assert "## KV Cache Performance" in md_text
    assert "Apple Silicon Unified Memory Note" in md_text

    charts = generate_all_charts(tmp_path / "charts", summary)
    assert "decode_throughput" in charts
    assert "relative_performance" in charts
    assert "kernel_speedup" in charts
    assert "kv_cache_memory" in charts
    for paths in charts.values():
        assert paths["svg"].exists()
        svg_text = paths["svg"].read_text(encoding="utf-8")
        assert "<svg" in svg_text
        ET.fromstring(svg_text)


def test_regression_detection_and_comparability():
    base = _sample_summary(kestrel_decode=100.0, kestrel_ttft=200.0, kestrel_peak_mb=900.0)
    # 10% decode drop with small std -> WARNING
    regressed = _sample_summary(kestrel_decode=88.0, kestrel_ttft=200.0, kestrel_peak_mb=900.0, decode_std=0.5)
    report = compare_summaries(base, regressed, thresholds=RegressionThresholds())
    assert report["status"] == "WARNING"
    assert report["comparable"] is True
    assert any(f["metric"] == "decode_throughput_tok_s" and f["severity"] == "WARNING" for f in report["findings"])

    # Large variance makes a 7% drop statistically non-significant (INFO_NOISE, not WARNING)
    noisy = _sample_summary(kestrel_decode=93.0, kestrel_ttft=200.0, kestrel_peak_mb=900.0, decode_std=15.0)
    noisy_report = compare_summaries(base, noisy, thresholds=RegressionThresholds())
    assert noisy_report["status"] == "PASS"
    assert any(f["severity"] == "INFO_NOISE" for f in noisy_report["findings"])

    # Numerical error violation -> FAILURE
    bad_num = _sample_summary(correctness_passed=False, max_abs_err=1.2)
    fail_report = compare_summaries(base, bad_num, thresholds=RegressionThresholds())
    assert fail_report["status"] == "FAILURE"

    # Hardware mismatch flagged by comparability check
    diff_hw = json.loads(json.dumps(base))
    diff_hw["environment"]["host"]["gpu_model"] = "Apple M4 Pro"
    issues = check_comparability(base, diff_hw)
    assert any("gpu_model" in i for i in issues)
