"""Cross-commit performance regression detection with comparability and variance guards."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RegressionThresholds:
    """
    Configurable thresholds for cross-commit regression detection.

    Attributes:
        decode_throughput_drop_pct: Warning threshold for decode tok/s drop (default 5%).
        prefill_throughput_drop_pct: Warning threshold for prefill tok/s drop (default 5%).
        ttft_increase_pct: Warning threshold for TTFT latency increase (default 5%).
        peak_memory_increase_pct: Warning threshold for peak memory growth (default 5%).
        max_numerical_abs_error: Failure threshold for max logit absolute error.
        noise_sigma_multiplier: Variance guard multiplier; shifts smaller than
            ``noise_sigma_multiplier * combined_std`` are tagged as within measurement
            noise instead of definite regressions.
    """

    decode_throughput_drop_pct: float = 5.0
    prefill_throughput_drop_pct: float = 5.0
    ttft_increase_pct: float = 5.0
    peak_memory_increase_pct: float = 5.0
    max_numerical_abs_error: float = 0.5
    noise_sigma_multiplier: float = 1.5


def check_comparability(
    baseline: dict[str, Any],
    current: dict[str, Any],
) -> list[str]:
    """
    Verifies that baseline and current summaries were collected under comparable conditions.

    Checks hardware, model ID, quantization parameters, MLX / MLX-LM versions,
    and benchmark configuration.

    Args:
        baseline: Baseline summary JSON dictionary.
        current: Current summary JSON dictionary.

    Returns:
        List of human-readable comparability mismatch strings (empty if comparable).
    """
    issues: list[str] = []
    b_env = baseline.get("environment") or {}
    c_env = current.get("environment") or {}

    b_host = b_env.get("host") or {}
    c_host = c_env.get("host") or {}
    for field in ("cpu_model", "gpu_model", "physical_memory_bytes"):
        bv, cv = b_host.get(field), c_host.get(field)
        if bv is not None and cv is not None and bv != cv:
            issues.append(f"Hardware mismatch on {field}: baseline={bv!r} vs current={cv!r}")

    b_sw = b_env.get("software") or {}
    c_sw = c_env.get("software") or {}
    for field in ("mlx_version", "mlx_lm_version"):
        bv, cv = b_sw.get(field), c_sw.get(field)
        if bv is not None and cv is not None and bv != cv:
            issues.append(f"Dependency version mismatch on {field}: baseline={bv!r} vs current={cv!r}")

    b_model = baseline.get("model") or b_env.get("model") or {}
    c_model = current.get("model") or c_env.get("model") or {}
    if b_model.get("model_id") and c_model.get("model_id"):
        if b_model["model_id"] != c_model["model_id"]:
            issues.append(
                f"Model mismatch: baseline={b_model['model_id']!r} vs current={c_model['model_id']!r}"
            )
    if b_model.get("quantization") and c_model.get("quantization"):
        if b_model["quantization"] != c_model["quantization"]:
            issues.append(
                f"Quantization mismatch: baseline={b_model['quantization']} vs current={c_model['quantization']}"
            )
    return issues


def _exceeds_noise(
    delta_abs: float,
    base_std: float | None,
    curr_std: float | None,
    multiplier: float,
) -> bool:
    if base_std is None or curr_std is None:
        return True
    combined_std = math.sqrt(base_std**2 + curr_std**2)
    if combined_std <= 0.0:
        return True
    return delta_abs > multiplier * combined_std


def compare_summaries(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    thresholds: RegressionThresholds | None = None,
) -> dict[str, Any]:
    """
    Compares two benchmark ``summary.json`` payloads across commits.

    Applies variance-aware checks so minor single-run noise does not trigger
    spurious regression warnings, while numerical accuracy violations always
    trigger a hard ``FAILURE``.

    Args:
        baseline: Baseline summary dictionary.
        current: Current summary dictionary.
        thresholds: Optional ``RegressionThresholds``.

    Returns:
        Structured comparison report with ``status`` (``"PASS"``, ``"WARNING"``,
        or ``"FAILURE"``), ``comparability_issues``, ``findings``, and ``deltas``.
    """
    cfg = thresholds or RegressionThresholds()
    comparability_issues = check_comparability(baseline, current)
    findings: list[dict[str, Any]] = []
    deltas: list[dict[str, Any]] = []

    for section_key in ("inference_controlled", "inference_native_e2e"):
        b_sec = baseline.get(section_key) or {}
        c_sec = current.get(section_key) or {}
        b_index = {
            (c["engine"], c["sample_id"]): c for c in b_sec.get("cases", [])
        }
        for c_case in c_sec.get("cases", []):
            key = (c_case["engine"], c_case["sample_id"])
            b_case = b_index.get(key)
            if b_case is None:
                continue

            b_dec = (b_case.get("decode_throughput_tok_s") or {}).get("median", 0.0)
            c_dec = (c_case.get("decode_throughput_tok_s") or {}).get("median", 0.0)
            b_dec_std = (b_case.get("decode_throughput_tok_s") or {}).get("std")
            c_dec_std = (c_case.get("decode_throughput_tok_s") or {}).get("std")

            b_pre = (b_case.get("prefill_throughput_tok_s") or {}).get("median", 0.0)
            c_pre = (c_case.get("prefill_throughput_tok_s") or {}).get("median", 0.0)
            b_pre_std = (b_case.get("prefill_throughput_tok_s") or {}).get("std")
            c_pre_std = (c_case.get("prefill_throughput_tok_s") or {}).get("std")

            b_ttft = (b_case.get("ttft_ms") or {}).get("median_ms", 0.0)
            c_ttft = (c_case.get("ttft_ms") or {}).get("median_ms", 0.0)
            b_ttft_std = (b_case.get("ttft_ms") or {}).get("std_ms")
            c_ttft_std = (c_case.get("ttft_ms") or {}).get("std_ms")

            b_mem = (b_case.get("memory") or {}).get("peak_memory_mb")
            c_mem = (c_case.get("memory") or {}).get("peak_memory_mb")

            dec_pct = ((c_dec - b_dec) / b_dec * 100.0) if b_dec > 0 else 0.0
            pre_pct = ((c_pre - b_pre) / b_pre * 100.0) if b_pre > 0 else 0.0
            ttft_pct = ((c_ttft - b_ttft) / b_ttft * 100.0) if b_ttft > 0 else 0.0
            mem_pct = (
                ((c_mem - b_mem) / b_mem * 100.0)
                if b_mem is not None and c_mem is not None and b_mem > 0
                else None
            )

            deltas.append(
                {
                    "section": section_key,
                    "engine": key[0],
                    "sample_id": key[1],
                    "decode_tok_s_change_pct": dec_pct,
                    "prefill_tok_s_change_pct": pre_pct,
                    "ttft_ms_change_pct": ttft_pct,
                    "peak_memory_change_pct": mem_pct,
                }
            )

            if dec_pct < -cfg.decode_throughput_drop_pct:
                significant = _exceeds_noise(
                    abs(c_dec - b_dec), b_dec_std, c_dec_std, cfg.noise_sigma_multiplier
                )
                findings.append(
                    {
                        "severity": "WARNING" if significant else "INFO_NOISE",
                        "metric": "decode_throughput_tok_s",
                        "section": section_key,
                        "engine": key[0],
                        "sample_id": key[1],
                        "baseline": b_dec,
                        "current": c_dec,
                        "change_pct": dec_pct,
                        "statistically_significant": significant,
                    }
                )

            if pre_pct < -cfg.prefill_throughput_drop_pct:
                significant = _exceeds_noise(
                    abs(c_pre - b_pre), b_pre_std, c_pre_std, cfg.noise_sigma_multiplier
                )
                findings.append(
                    {
                        "severity": "WARNING" if significant else "INFO_NOISE",
                        "metric": "prefill_throughput_tok_s",
                        "section": section_key,
                        "engine": key[0],
                        "sample_id": key[1],
                        "baseline": b_pre,
                        "current": c_pre,
                        "change_pct": pre_pct,
                        "statistically_significant": significant,
                    }
                )

            if ttft_pct > cfg.ttft_increase_pct:
                significant = _exceeds_noise(
                    abs(c_ttft - b_ttft), b_ttft_std, c_ttft_std, cfg.noise_sigma_multiplier
                )
                findings.append(
                    {
                        "severity": "WARNING" if significant else "INFO_NOISE",
                        "metric": "ttft_ms",
                        "section": section_key,
                        "engine": key[0],
                        "sample_id": key[1],
                        "baseline": b_ttft,
                        "current": c_ttft,
                        "change_pct": ttft_pct,
                        "statistically_significant": significant,
                    }
                )

            if mem_pct is not None and mem_pct > cfg.peak_memory_increase_pct:
                findings.append(
                    {
                        "severity": "WARNING",
                        "metric": "peak_memory_mb",
                        "section": section_key,
                        "engine": key[0],
                        "sample_id": key[1],
                        "baseline": b_mem,
                        "current": c_mem,
                        "change_pct": mem_pct,
                        "statistically_significant": True,
                    }
                )

    # Check numerical error failures in current run
    curr_corr = current.get("correctness") or {}
    for eng_id, entry in (curr_corr.get("engines") or {}).items():
        agg = entry.get("aggregate_logits") or {}
        max_err = agg.get("max_abs_error")
        if not entry.get("passed", True) or (
            max_err is not None and max_err > cfg.max_numerical_abs_error
        ):
            findings.append(
                {
                    "severity": "FAILURE",
                    "metric": "numerical_error",
                    "section": "correctness",
                    "engine": eng_id,
                    "sample_id": "aggregate",
                    "baseline": None,
                    "current": max_err,
                    "change_pct": None,
                    "statistically_significant": True,
                }
            )

    severities = {f["severity"] for f in findings}
    if "FAILURE" in severities:
        status = "FAILURE"
    elif "WARNING" in severities:
        status = "WARNING"
    else:
        status = "PASS"

    return {
        "status": status,
        "comparable": len(comparability_issues) == 0,
        "comparability_issues": comparability_issues,
        "thresholds": asdict(cfg),
        "findings": findings,
        "deltas": deltas,
    }


def compare_summary_files(
    baseline_path: Path,
    current_path: Path,
    *,
    thresholds: RegressionThresholds | None = None,
) -> dict[str, Any]:
    """Loads two ``summary.json`` files from disk and runs regression comparison."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    current = json.loads(current_path.read_text(encoding="utf-8"))
    report = compare_summaries(baseline, current, thresholds=thresholds)
    report["baseline_path"] = str(baseline_path)
    report["current_path"] = str(current_path)
    return report
