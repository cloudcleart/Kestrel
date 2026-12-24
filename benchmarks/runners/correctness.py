"""Numerical comparisons on identical histories, isolated from timed inference."""

from __future__ import annotations

from dataclasses import asdict
import statistics
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np

from benchmarks.adapters import create_adapter, normalize_engine_name
from benchmarks.adapters.base import InferenceEngineAdapter
from benchmarks.datasets.base import BenchmarkSample
from benchmarks.datasets.synthetic import SyntheticCase, filter_feasible_cases
from benchmarks.metrics.correctness import (
    CorrectnessThresholds,
    LogitsComparison,
    compute_logits_comparison,
    compute_sequence_agreement,
    evaluate_correctness,
    to_float32_numpy,
)


def _collect(
    adapter: InferenceEngineAdapter,
    sample: BenchmarkSample,
    steps: int,
    forced: list[int] | None = None,
    *,
    logits: bool = True,
) -> tuple[list[int], list[np.ndarray]]:
    """Collect predictions from a fresh cache, optionally forcing reference inputs."""
    ids, rows = [], []
    cache = adapter.create_cache()
    try:
        for i in range(steps):
            if i == 0:
                out = adapter.prefill(
                    sample.prompt_token_ids,
                    cache,
                    logits_to_keep=1,
                    return_logits=logits,
                )
            else:
                token = (forced if forced is not None else ids)[i - 1]
                out = adapter.decode(
                    token,
                    len(sample.prompt_token_ids) + i - 1,
                    cache,
                    return_logits=logits,
                )
            ids.append(int(out.token_id))
            if logits:
                rows.append(to_float32_numpy(out.logits).reshape(-1).copy())
    finally:
        adapter.reset_cache(cache, reset_pools=True)
    return ids, rows


def _top_two(row: np.ndarray) -> dict[str, Any]:
    """Return the winning IDs, logits and margin, preferring lower IDs on ties."""
    if row.size < 2:
        return {"ids": [0], "logits": [float(row[0])], "margin": None}
    first = int(row.argmax())
    remaining = row.copy()
    remaining[first] = -np.inf
    second = int(remaining.argmax())
    return {
        "ids": [first, second],
        "logits": [float(row[first]), float(row[second])],
        "margin": float(row[first]) - float(row[second]),
    }


def _aggregate(metrics: list[LogitsComparison]) -> LogitsComparison:
    """Combine comparisons by row count without stacking a corpus of logits."""
    n = sum(m.positions_compared for m in metrics)

    def average(name: str) -> float:
        """Weight every predicted position equally."""
        return sum(getattr(m, name) * m.positions_compared for m in metrics) / n

    return LogitsComparison(
        max_abs_error=max(m.max_abs_error for m in metrics),
        mean_abs_error=average("mean_abs_error"),
        cosine_similarity=average("cosine_similarity"),
        top1_agreement=average("top1_agreement"),
        top5_overlap=average("top5_overlap"),
        positions_compared=n,
    )


def _compare_rows(reference, candidate):
    """Report zero-based predictions, including the last prompt position at step 0."""
    metrics, steps = [], []
    for index, (ref, cand) in enumerate(zip(reference, candidate, strict=True)):
        ref, cand = to_float32_numpy(ref), to_float32_numpy(cand)
        metric = compute_logits_comparison(ref, cand)
        metrics.append(metric)
        steps.append(
            {
                "index": index,
                "phase": "prefill" if index == 0 else "decode",
                "reference": _top_two(ref),
                "candidate": _top_two(cand),
                **metric.to_dict(),
            }
        )
    combined = _aggregate(metrics)
    return combined, {
        "first_mismatch_index": next(
            (s["index"] for s in steps if not s["top1_agreement"]), None
        ),
        "steps": steps,
        "prompt_logits": metrics[0].to_dict(),
        "decode_steps_logits": _aggregate(metrics[1:]).to_dict()
        if len(metrics) > 1
        else None,
        "combined_logits": combined.to_dict(),
        "per_step_max_abs_error": [m.max_abs_error for m in metrics[1:]],
        "per_step_top1_match": [bool(m.top1_agreement) for m in metrics[1:]],
    }


def _reference_controls(adapter, sample, ids, rows):
    """Repeat MLX and change only Qwen3 SDPA input precision on the same history."""
    import mlx.core as mx
    from mlx_lm.models import qwen3

    original = qwen3.scaled_dot_product_attention
    calls = 0

    def fp32_sdpa(q, k, v, **kwargs):
        """Keep the surrounding model and KV cache in their original dtype."""
        nonlocal calls
        calls += 1
        return original(
            q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), **kwargs
        ).astype(q.dtype)

    _, repeat = _collect(adapter, sample, len(ids), ids)
    with patch.object(qwen3, "scaled_dot_product_attention", fp32_sdpa):
        _, alternate = _collect(adapter, sample, len(ids), ids)
    if not calls:
        raise RuntimeError("Qwen3 FP32 attention control was not exercised")
    return {
        "mlx_repeat": _compare_rows(rows, repeat)[1],
        "mlx_fp32_sdpa": _compare_rows(rows, alternate)[1],
        "sdpa_calls": calls,
    }


def run_correctness_benchmark(
    *,
    model: str,
    candidate_engines: Sequence[str],
    samples: Sequence[BenchmarkSample],
    decode_steps: int = 32,
    device: str = "gpu",
    offline: bool = False,
    thresholds: CorrectnessThresholds | None = None,
    reference_controls: bool = False,
    ablation_lengths: Sequence[int] = (),
    physical_memory_bytes: int | None = None,
) -> dict[str, Any]:
    """Compare forced logits and independent greedy outputs against MLX-LM.

    Args:
        model: Model name or snapshot.
        candidate_engines: Kestrel engines to evaluate.
        samples: Unique single-request cases.
        decode_steps: Maximum predictions including the prefill prediction.
        device: Execution device.
        offline: Require local weights.
        thresholds: Per-sample acceptance limits.
        reference_controls: Also measure repeatability and FP32 Qwen3 SDPA.
        ablation_lengths: Prompt lengths for Qwen3 paged layer diagnostics.
        physical_memory_bytes: Device budget input for dense attention checks.

    Returns:
        Per-engine, per-sample and per-step results with strict verdicts.
    """
    engines = list(dict.fromkeys(normalize_engine_name(e) for e in candidate_engines))
    engines = [e for e in engines if e != "mlx-lm"]
    if not samples or not engines or decode_steps < 1:
        raise ValueError("Correctness requires samples, candidates and positive steps")
    if len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("Duplicate correctness sample ID")
    if any(
        s.batch_size != 1 or s.max_new_tokens < 1 or not s.prompt_token_ids
        for s in samples
    ):
        raise ValueError("Correctness requires nonempty single-request cases")

    cfg = thresholds or CorrectnessThresholds()
    references, controls = {}, {}
    adapter = create_adapter("mlx-lm")
    try:
        adapter.load_model(model, device=device, offline=offline)
        for sample in samples:
            steps = min(decode_steps, sample.max_new_tokens)
            ids, rows = _collect(adapter, sample, steps)
            references[sample.sample_id] = (ids, rows)
            if reference_controls:
                controls[sample.sample_id] = _reference_controls(
                    adapter, sample, ids, rows
                )
    finally:
        adapter.cleanup()

    results = {}
    issues = []
    for engine in engines:
        adapter = create_adapter(engine)
        cases, metrics, agreements = [], [], []
        try:
            adapter.load_model(model, device=device, offline=offline)
            for sample in samples:
                ids, rows = references[sample.sample_id]
                if engine in {"kestrel-reference", "kestrel-fused"}:
                    _, skipped = filter_feasible_cases(
                        [SyntheticCase(len(sample.prompt_token_ids), len(ids))],
                        max_position_embeddings=adapter.max_position_embeddings,
                        physical_memory_bytes=physical_memory_bytes,
                        model_config=adapter.model_config,
                        engine_id=engine,
                    )
                    if skipped:
                        issues.append(
                            f"{engine} {sample.sample_id}: {skipped[0]['reason']}"
                        )
                        continue
                _, forced = _collect(adapter, sample, len(ids), ids)
                combined, teacher = _compare_rows(rows, forced)
                greedy, _ = _collect(adapter, sample, len(ids), logits=False)
                free = compute_sequence_agreement(ids, greedy)
                verdict = evaluate_correctness(combined, free, cfg)
                if (
                    reference_controls
                    and controls[sample.sample_id]["mlx_repeat"]["combined_logits"][
                        "max_abs_error"
                    ]
                ):
                    verdict["failures"].append("MLX repeat was not identical")
                    verdict["passed"] = False
                diagnostics = {}
                if (
                    engine == "kestrel-paged"
                    and len(sample.prompt_token_ids) in ablation_lengths
                ):
                    from .qwen3_diagnostics import diagnose_paged

                    diagnostics = diagnose_paged(adapter, sample, ids, rows)
                    if diagnostics["kv_max_abs"] != 0:
                        verdict["failures"].append(
                            "Paged KV write differs from its input"
                        )
                        verdict["passed"] = False
                metrics.append(combined)
                agreements.append(free.agreement_rate)
                cases.append(
                    {
                        "sample_id": sample.sample_id,
                        "input_tokens": len(sample.prompt_token_ids),
                        "decode_steps": len(ids),
                        "teacher_forcing": teacher,
                        "diagnostics": diagnostics,
                        "free_generation": free.to_dict(),
                        "verdict": verdict,
                    }
                )
            results[engine] = {
                "engine": engine,
                "metadata": adapter.metadata.to_dict(),
                "aggregate_logits": _aggregate(metrics).to_dict() if metrics else {},
                "mean_greedy_agreement": statistics.fmean(agreements)
                if agreements
                else None,
                "passed": len(cases) == len(samples)
                and all(case["verdict"]["passed"] for case in cases),
                "samples": cases,
            }
        finally:
            adapter.cleanup()
    return {
        "reference_engine": "mlx-lm",
        "model": model,
        "decode_steps": decode_steps,
        "thresholds": asdict(cfg),
        "reference_controls": controls,
        "coverage_issues": issues,
        "overall_passed": all(entry["passed"] for entry in results.values()),
        "engines": results,
    }
