"""CSV report generator for tabular spreadsheet and statistical analysis."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


INFERENCE_CSV_COLUMNS: tuple[str, ...] = (
    "mode",
    "dataset",
    "engine",
    "model",
    "sample_id",
    "bucket",
    "ignore_eos",
    "input_tokens",
    "output_tokens_median",
    "num_observations",
    "model_load_time_ms",
    "prefill_tok_s_median",
    "prefill_tok_s_std",
    "decode_tok_s_median",
    "decode_tok_s_std",
    "output_tok_s_median",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p95_confidence",
    "tpot_p50_ms",
    "tpot_p95_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "itl_p99_ms",
    "itl_p99_confidence",
    "e2e_p50_ms",
    "tokenize_ms",
    "detokenize_ms",
    "model_weight_mb",
    "peak_memory_mb",
    "inference_delta_mb",
    "kv_allocated_mb",
    "kv_used_mb",
    "process_rss_mb",
)


def _flatten_inference_case(case: dict[str, Any], model_name: str) -> dict[str, Any]:
    mem = case.get("memory") or {}
    ttft = case.get("ttft_ms") or {}
    tpot = case.get("tpot_ms") or {}
    itl = case.get("itl_ms") or {}
    e2e = case.get("e2e_latency_ms") or {}
    prefill = case.get("prefill_throughput_tok_s") or {}
    decode = case.get("decode_throughput_tok_s") or {}
    output = case.get("output_throughput_tok_s") or {}

    return {
        "mode": case.get("mode", "controlled"),
        "dataset": case.get("dataset", ""),
        "engine": case.get("engine", ""),
        "model": model_name,
        "sample_id": case.get("sample_id", ""),
        "bucket": case.get("bucket", ""),
        "ignore_eos": case.get("ignore_eos", True),
        "input_tokens": case.get("input_tokens", 0),
        "output_tokens_median": case.get("output_tokens_median", 0),
        "num_observations": case.get("num_observations", 0),
        "model_load_time_ms": case.get("model_load_time_ms"),
        "prefill_tok_s_median": prefill.get("median"),
        "prefill_tok_s_std": prefill.get("std"),
        "decode_tok_s_median": decode.get("median"),
        "decode_tok_s_std": decode.get("std"),
        "output_tok_s_median": output.get("median"),
        "ttft_p50_ms": ttft.get("median_ms"),
        "ttft_p95_ms": ttft.get("p95_ms"),
        "ttft_p95_confidence": ttft.get("p95_confidence"),
        "tpot_p50_ms": tpot.get("median_ms"),
        "tpot_p95_ms": tpot.get("p95_ms"),
        "itl_p50_ms": itl.get("median_ms"),
        "itl_p95_ms": itl.get("p95_ms"),
        "itl_p99_ms": itl.get("p99_ms"),
        "itl_p99_confidence": itl.get("p99_confidence"),
        "e2e_p50_ms": e2e.get("median_ms"),
        "tokenize_ms": case.get("tokenize_time_ms_median"),
        "detokenize_ms": case.get("detokenize_time_ms_median"),
        "model_weight_mb": mem.get("model_weight_mb"),
        "peak_memory_mb": mem.get("peak_memory_mb"),
        "inference_delta_mb": mem.get("inference_delta_mb"),
        "kv_allocated_mb": mem.get("kv_allocated_mb"),
        "kv_used_mb": mem.get("kv_used_mb"),
        "process_rss_mb": mem.get("process_rss_mb"),
    }


def write_csv_reports(output_dir: Path, summary: dict[str, Any]) -> dict[str, Path]:
    """
    Exports flattened benchmark summaries to ``summary.csv`` (plus kernel/KV CSVs if present).

    Args:
        output_dir: Destination directory for CSV outputs.
        summary: Aggregated benchmark summary dictionary.

    Returns:
        Mapping from CSV report kind to written ``Path``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    model_name = (summary.get("model") or {}).get("model_id") or "unknown"

    rows: list[dict[str, Any]] = []
    for section_key in ("inference_controlled", "inference_native_e2e"):
        section = summary.get(section_key)
        if not section:
            continue
        for case in section.get("cases", []):
            rows.append(_flatten_inference_case(case, model_name))

    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(INFERENCE_CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    written["summary_csv"] = summary_csv

    kernel = summary.get("kernel")
    if kernel and kernel.get("results"):
        kernel_csv = output_dir / "kernel_summary.csv"
        fields = [
            "operator",
            "phase",
            "shape",
            "dtype",
            "mlx_us",
            "kestrel_us",
            "speedup",
            "max_abs_error",
            "mean_abs_error",
            "kestrel_bandwidth_gb_s",
            "mlx_bandwidth_gb_s",
            "kestrel_gflops",
            "mlx_gflops",
        ]
        with kernel_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for item in kernel["results"]:
                writer.writerow(item)
        written["kernel_csv"] = kernel_csv

    kv = summary.get("kv_cache")
    if kv and kv.get("context_growth"):
        kv_csv = output_dir / "kv_cache_summary.csv"
        fields = [
            "cache_backend",
            "context_length",
            "decode_latency_p50_ms",
            "attention_latency_p50_ms",
            "kv_used_mb_model",
            "kv_allocated_mb_model",
            "internal_fragmentation",
            "memory_amplification",
            "growth_count_model",
            "copied_bytes_model",
        ]
        with kv_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for item in kv["context_growth"]:
                writer.writerow(
                    {
                        "cache_backend": item.get("cache_backend"),
                        "context_length": item.get("context_length"),
                        "decode_latency_p50_ms": (item.get("decode_latency_ms") or {}).get(
                            "median_ms"
                        ),
                        "attention_latency_p50_ms": (
                            item.get("attention_latency_ms") or {}
                        ).get("median_ms"),
                        "kv_used_mb_model": item.get("kv_used_mb_model"),
                        "kv_allocated_mb_model": item.get("kv_allocated_mb_model"),
                        "internal_fragmentation": item.get("internal_fragmentation"),
                        "memory_amplification": item.get("memory_amplification"),
                        "growth_count_model": item.get("growth_count_model"),
                        "copied_bytes_model": item.get("copied_bytes_model"),
                    }
                )
        written["kv_cache_csv"] = kv_csv

    return written
