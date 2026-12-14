"""Controlled, Native E2E, and Correctness inference benchmark runners."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from benchmarks.adapters import create_adapter, normalize_engine_name
from benchmarks.adapters.base import InferenceEngineAdapter
from benchmarks.datasets.base import BenchmarkSample
from benchmarks.metrics.correctness import (
    CorrectnessThresholds,
    compute_logits_comparison,
    compute_sequence_agreement,
    evaluate_correctness,
)
from benchmarks.metrics.latency import (
    RequestTimingTrace,
    compute_latency_summary,
)
from benchmarks.metrics.memory import (
    MemoryReport,
    reset_mlx_peak_memory,
)
from benchmarks.metrics.throughput import InferenceMetrics, compute_request_metrics


@dataclass(frozen=True)
class InferenceRunConfig:
    """
    Configuration for running controlled or native E2E inference benchmarks.

    Attributes:
        model: Model alias, HF repo ID, or local snapshot path.
        engines: Ordered engine identifiers to compare.
        mode: ``"controlled"`` (shared step driver) or ``"native_e2e"`` (native entrypoints).
        device: Execution device (``"gpu"`` or ``"cpu"``).
        warmup: Warmup iterations executed per sample before measurement.
        repeats: Number of fresh-process repeats per engine.
        dataset_repeats: Whole-dataset repeats (default ``1`` for real datasets).
        seed: Random seed for reproducibility.
        ignore_eos: Whether to force full ``max_new_tokens`` generation.
        logits_to_keep: Prefill logits suffix length (default ``1``).
        offline: Disallow network downloads.
        cooldown_seconds: Optional pause between fresh worker processes.
        isolate_processes: Run each ``(engine, repeat)`` in a fresh subprocess.
        detokenize: Whether to include detokenization in timing breakdown.
        reset_pools_after_warmup: Reset paged KV pools after warmup before measuring.
    """

    model: str
    engines: tuple[str, ...]
    mode: str = "controlled"
    device: str = "gpu"
    warmup: int = 2
    repeats: int = 10
    dataset_repeats: int = 1
    seed: int = 42
    ignore_eos: bool = True
    logits_to_keep: int | None = 1
    offline: bool = False
    cooldown_seconds: float = 0.0
    isolate_processes: bool = True
    detokenize: bool = False
    reset_pools_after_warmup: bool = True


def run_controlled_request(
    adapter: InferenceEngineAdapter,
    sample: BenchmarkSample,
    *,
    ignore_eos: bool = True,
    logits_to_keep: int | None = 1,
    detokenize: bool = False,
    measure_tokenize: bool = False,
) -> dict[str, Any]:
    """
    Executes one controlled prefill+decode request under uniform synchronization.

    Args:
        adapter: Loaded ``InferenceEngineAdapter``.
        sample: Pre-tokenized ``BenchmarkSample``.
        ignore_eos: If True, continue decoding until ``sample.max_new_tokens``.
        logits_to_keep: Trailing prompt positions for which to compute logits.
        detokenize: Whether to detokenize output tokens and measure detokenization time.
        measure_tokenize: If True and ``sample.prompt_text`` is present, time tokenization
            separately (the pre-tokenized ``sample.prompt_token_ids`` are still fed to
            the model so all engines receive identical token IDs).

    Returns:
        Dictionary with ``metrics``, ``trace``, ``memory``, ``kv_cache``,
        ``finish_reason``, and ``generated_tokens``.
    """
    cache = adapter.create_cache()
    reset_mlx_peak_memory()

    tokenize_ns = 0
    if measure_tokenize and sample.prompt_text:
        t_tok0 = time.perf_counter_ns()
        _ = adapter.tokenize(sample.prompt_text, add_special_tokens=False)
        tokenize_ns = time.perf_counter_ns() - t_tok0

    token_ids: list[int] = []
    token_timestamps_ns: list[int] = []
    decode_forward_ns: list[int] = []
    decode_sample_ns: list[int] = []
    finish_reason = "length"
    kv_stats = None

    try:
        req_start_ns = time.perf_counter_ns()
        prefill_out = adapter.prefill(
            sample.prompt_token_ids,
            cache,
            logits_to_keep=logits_to_keep,
            return_logits=False,
        )
        first_token_ts = time.perf_counter_ns()
        first_id = prefill_out.token_id

        if not ignore_eos and first_id in adapter.eos_token_ids:
            finish_reason = "stop"
        else:
            token_ids.append(first_id)
            token_timestamps_ns.append(first_token_ts)
            cur_token = first_id
            offset = len(sample.prompt_token_ids)

            for _ in range(sample.max_new_tokens - 1):
                dec_out = adapter.decode(
                    cur_token, offset, cache, return_logits=False
                )
                step_ts = time.perf_counter_ns()
                next_id = dec_out.token_id
                offset += 1
                if not ignore_eos and next_id in adapter.eos_token_ids:
                    finish_reason = "stop"
                    break
                token_ids.append(next_id)
                token_timestamps_ns.append(step_ts)
                decode_forward_ns.append(dec_out.forward_ns)
                decode_sample_ns.append(dec_out.sample_ns)
                cur_token = next_id

        detok_start = time.perf_counter_ns()
        if detokenize and token_ids:
            _ = adapter.detokenize(token_ids)
        detok_end = time.perf_counter_ns()
        req_end_ns = detok_end

        kv_stats = adapter.get_kv_cache_stats(cache)
        snap = adapter.get_memory_stats()
    finally:
        adapter.reset_cache(cache, reset_pools=False)

    trace = RequestTimingTrace(
        request_start_ns=req_start_ns,
        request_end_ns=req_end_ns,
        input_tokens=len(sample.prompt_token_ids),
        output_tokens=len(token_ids),
        token_timestamps_ns=token_timestamps_ns,
        tokenize_ns=tokenize_ns,
        prefill_forward_ns=prefill_out.forward_ns,
        prefill_sample_ns=prefill_out.sample_ns,
        decode_forward_ns=decode_forward_ns,
        decode_sample_ns=decode_sample_ns,
        detokenize_ns=detok_end - detok_start,
        model_load_ns=(
            None
            if adapter.model_load_time_ms is None
            else int(adapter.model_load_time_ms * 1_000_000)
        ),
    )
    metrics = compute_request_metrics(trace)
    inference_delta = (
        None
        if snap.peak_bytes is None or adapter.model_weight_bytes is None
        else max(0, snap.peak_bytes - adapter.model_weight_bytes)
    )
    memory_report = MemoryReport(
        model_weight_bytes=adapter.model_weight_bytes,
        peak_memory_bytes=snap.peak_bytes,
        inference_delta_bytes=inference_delta,
        active_memory_bytes=snap.active_bytes,
        mlx_cache_memory_bytes=snap.cache_bytes,
        process_rss_bytes=snap.process_rss_bytes,
        kv_cache=kv_stats,
        na_reasons=snap.na_reasons,
    )
    return {
        "sample_id": sample.sample_id,
        "dataset": sample.dataset,
        "bucket": sample.bucket,
        "task": sample.task,
        "input_tokens": len(sample.prompt_token_ids),
        "max_new_tokens": sample.max_new_tokens,
        "output_tokens": len(token_ids),
        "finish_reason": finish_reason,
        "metrics": metrics.to_dict(),
        "trace": trace.to_dict(),
        "memory": memory_report.to_dict(),
        "kv_cache": kv_stats.to_dict() if kv_stats is not None else None,
    }


def _run_worker_in_process(
    engine: str,
    config: InferenceRunConfig,
    samples: Sequence[BenchmarkSample],
    repeat_index: int,
) -> dict[str, Any]:
    """Executes one complete repeat for a single engine inside the current process."""
    adapter = create_adapter(engine)
    try:
        load_ms = adapter.load_model(
            config.model,
            device=config.device,
            offline=config.offline,
        )
        post_load_mem = adapter.get_memory_stats()

        # Warmup on the first sample (keeps warmup bounded even on 100-sample datasets).
        if config.warmup > 0 and samples:
            warmup_sample = samples[0]
            for _ in range(config.warmup):
                if config.mode == "native_e2e":
                    adapter.generate(
                        warmup_sample.prompt_token_ids,
                        max_new_tokens=min(warmup_sample.max_new_tokens, 16),
                        ignore_eos=config.ignore_eos,
                        detokenize_output=False,
                    )
                else:
                    run_controlled_request(
                        adapter,
                        warmup_sample,
                        ignore_eos=config.ignore_eos,
                        logits_to_keep=config.logits_to_keep,
                        detokenize=False,
                    )
            if config.reset_pools_after_warmup:
                adapter.reset_cache(None, reset_pools=True)

        records: list[dict[str, Any]] = []
        for ds_repeat in range(config.dataset_repeats):
            for sample in samples:
                if config.mode == "native_e2e":
                    native_res = adapter.generate(
                        sample.prompt_token_ids,
                        max_new_tokens=sample.max_new_tokens,
                        ignore_eos=config.ignore_eos,
                        detokenize_output=config.detokenize,
                    )
                    metrics = compute_request_metrics(native_res.trace)
                    record = {
                        "sample_id": sample.sample_id,
                        "dataset": sample.dataset,
                        "bucket": sample.bucket,
                        "task": sample.task,
                        "input_tokens": len(sample.prompt_token_ids),
                        "max_new_tokens": sample.max_new_tokens,
                        "output_tokens": len(native_res.token_ids),
                        "finish_reason": native_res.finish_reason,
                        "metrics": metrics.to_dict(),
                        "trace": native_res.trace.to_dict(),
                        "memory": native_res.memory_report.to_dict(),
                        "kv_cache": (
                            native_res.kv_stats.to_dict()
                            if native_res.kv_stats is not None
                            else None
                        ),
                    }
                else:
                    record = run_controlled_request(
                        adapter,
                        sample,
                        ignore_eos=config.ignore_eos,
                        logits_to_keep=config.logits_to_keep,
                        detokenize=config.detokenize,
                        measure_tokenize=(sample.dataset != "synthetic"),
                    )

                record["engine"] = adapter.metadata.engine_id
                record["mode"] = config.mode
                record["ignore_eos"] = config.ignore_eos
                record["repeat"] = repeat_index
                record["dataset_repeat"] = ds_repeat
                records.append(record)

        return {
            "engine": adapter.metadata.engine_id,
            "metadata": adapter.metadata.to_dict(),
            "model_id": adapter.model_id,
            "model_revision": adapter.model_revision,
            "model_config": adapter.model_config,
            "model_load_time_ms": load_ms,
            "model_weight_bytes": adapter.model_weight_bytes,
            "post_load_memory": post_load_mem.to_dict(),
            "repeat": repeat_index,
            "records": records,
        }
    finally:
        adapter.cleanup()


def _run_worker_subprocess(
    root: Path,
    engine: str,
    config: InferenceRunConfig,
    samples_path: Path,
    result_path: Path,
    repeat_index: int,
) -> dict[str, Any]:
    """Spawns a fresh Python process for one ``(engine, repeat)`` measurement."""
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.runners.inference",
        "--worker",
        "--engine",
        engine,
        "--model",
        config.model,
        "--mode",
        config.mode,
        "--device",
        config.device,
        "--warmup",
        str(config.warmup),
        "--dataset-repeats",
        str(config.dataset_repeats),
        "--seed",
        str(config.seed),
        "--repeat-index",
        str(repeat_index),
        "--samples-file",
        str(samples_path),
        "--result-file",
        str(result_path),
    ]
    if not config.ignore_eos:
        cmd.append("--allow-eos")
    if config.logits_to_keep is None:
        cmd.append("--all-prefill-logits")
    if config.offline:
        cmd.append("--offline")
    if config.detokenize:
        cmd.append("--detokenize")
    if not config.reset_pools_after_warmup:
        cmd.append("--keep-warmup-pools")

    env = os.environ.copy()
    src_path = str(root / "src")
    repo_root = str(root)
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in (src_path, repo_root, existing) if p]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if config.offline:
        env["HF_HUB_OFFLINE"] = "1"

    completed = subprocess.run(
        cmd,
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        raise subprocess.CalledProcessError(completed.returncode, cmd)
    return json.loads(result_path.read_text(encoding="utf-8"))


def aggregate_inference_records(
    records: Sequence[dict[str, Any]],
    *,
    engine_metadata: dict[str, dict[str, Any]],
    load_times_by_engine: dict[str, list[float]],
) -> dict[str, Any]:
    """
    Aggregates raw request records by ``(engine, sample_id)`` and by bucket.

    Preserves both request-level latency distributions and token-level ITL
    distributions with explicit sample-count confidence tags.

    Args:
        records: Flat list of raw sample execution records.
        engine_metadata: Mapping ``engine_id -> EngineMetadata.to_dict()``.
        load_times_by_engine: Measured model load times per engine across repeats.

    Returns:
        Structured summary dictionary keyed by case and by bucket.
    """
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (rec["engine"], rec["sample_id"])
        grouped.setdefault(key, []).append(rec)
        bucket_key = (rec["engine"], rec.get("bucket", "unknown"))
        by_bucket.setdefault(bucket_key, []).append(rec)

    def _summarize_group(group: list[dict[str, Any]]) -> dict[str, Any]:
        first = group[0]
        prefill_tps = [r["metrics"]["prefill_throughput_tok_s"] for r in group]
        decode_tps = [r["metrics"]["decode_throughput_tok_s"] for r in group]
        output_tps = [r["metrics"]["output_throughput_tok_s"] for r in group]
        ttft_ms = [r["metrics"]["ttft_ms"] for r in group]
        tpot_ms = [r["metrics"]["tpot_ms"] for r in group]
        e2e_ms = [r["metrics"]["e2e_latency_ms"] for r in group]
        prefill_ms = [r["metrics"]["prefill_time_ms"] for r in group]
        decode_ms = [r["metrics"]["decode_time_ms"] for r in group]
        tokenize_ms = [r["metrics"]["tokenize_time_ms"] for r in group]
        detok_ms = [r["metrics"]["detokenize_time_ms"] for r in group]

        all_itl_ms: list[float] = []
        for r in group:
            ts = r["trace"].get("token_timestamps_ns", [])
            for i in range(1, len(ts)):
                all_itl_ms.append((ts[i] - ts[i - 1]) / 1_000_000.0)

        peak_mbs = [
            r["memory"]["peak_memory_mb"]
            for r in group
            if r.get("memory") and r["memory"].get("peak_memory_mb") is not None
        ]
        weight_mbs = [
            r["memory"]["model_weight_mb"]
            for r in group
            if r.get("memory") and r["memory"].get("model_weight_mb") is not None
        ]
        delta_mbs = [
            r["memory"]["inference_delta_mb"]
            for r in group
            if r.get("memory") and r["memory"].get("inference_delta_mb") is not None
        ]
        rss_mbs = [
            r["memory"]["process_rss_mb"]
            for r in group
            if r.get("memory") and r["memory"].get("process_rss_mb") is not None
        ]
        kv_alloc_mbs = [
            r["kv_cache"]["allocated_mb"]
            for r in group
            if r.get("kv_cache") and r["kv_cache"].get("allocated_mb") is not None
        ]
        kv_used_mbs = [
            r["kv_cache"]["used_mb"]
            for r in group
            if r.get("kv_cache") and r["kv_cache"].get("used_mb") is not None
        ]

        eng = first["engine"]
        loads = load_times_by_engine.get(eng, [])
        return {
            "engine": eng,
            "sample_id": first["sample_id"],
            "dataset": first["dataset"],
            "bucket": first.get("bucket", ""),
            "mode": first.get("mode", "controlled"),
            "ignore_eos": first.get("ignore_eos", True),
            "input_tokens": first["input_tokens"],
            "output_tokens_median": float(
                statistics.median(r["output_tokens"] for r in group)
            ),
            "num_observations": len(group),
            "model_load_time_ms": (
                float(statistics.median(loads)) if loads else None
            ),
            "prefill_throughput_tok_s": {
                "median": float(statistics.median(prefill_tps)),
                "mean": float(statistics.fmean(prefill_tps)),
                "std": float(statistics.stdev(prefill_tps)) if len(prefill_tps) > 1 else 0.0,
                "min": float(min(prefill_tps)),
                "max": float(max(prefill_tps)),
            },
            "decode_throughput_tok_s": {
                "median": float(statistics.median(decode_tps)),
                "mean": float(statistics.fmean(decode_tps)),
                "std": float(statistics.stdev(decode_tps)) if len(decode_tps) > 1 else 0.0,
                "min": float(min(decode_tps)),
                "max": float(max(decode_tps)),
            },
            "output_throughput_tok_s": {
                "median": float(statistics.median(output_tps)),
                "mean": float(statistics.fmean(output_tps)),
                "std": float(statistics.stdev(output_tps)) if len(output_tps) > 1 else 0.0,
            },
            "ttft_ms": compute_latency_summary(ttft_ms, scope="request").to_dict(),
            "tpot_ms": compute_latency_summary(tpot_ms, scope="request").to_dict(),
            "e2e_latency_ms": compute_latency_summary(e2e_ms, scope="request").to_dict(),
            "prefill_time_ms": compute_latency_summary(prefill_ms, scope="request").to_dict(),
            "decode_time_ms": compute_latency_summary(decode_ms, scope="request").to_dict(),
            "itl_ms": compute_latency_summary(all_itl_ms, scope="token_itl").to_dict(),
            "tokenize_time_ms_median": float(statistics.median(tokenize_ms)),
            "detokenize_time_ms_median": float(statistics.median(detok_ms)),
            "memory": {
                "model_weight_mb": float(statistics.median(weight_mbs)) if weight_mbs else None,
                "peak_memory_mb": float(statistics.median(peak_mbs)) if peak_mbs else None,
                "peak_memory_max_mb": float(max(peak_mbs)) if peak_mbs else None,
                "inference_delta_mb": float(statistics.median(delta_mbs)) if delta_mbs else None,
                "process_rss_mb": float(statistics.median(rss_mbs)) if rss_mbs else None,
                "kv_allocated_mb": float(statistics.median(kv_alloc_mbs)) if kv_alloc_mbs else None,
                "kv_used_mb": float(statistics.median(kv_used_mbs)) if kv_used_mbs else None,
            },
        }

    cases = [_summarize_group(group) for group in grouped.values()]
    cases.sort(key=lambda c: (c["input_tokens"], c["output_tokens_median"], c["engine"]))

    buckets = {}
    for (eng, bucket), group in sorted(by_bucket.items()):
        entry = _summarize_group(group)
        entry["sample_id"] = f"bucket:{bucket}"
        buckets[f"{eng}::{bucket}"] = entry

    return {
        "engines": engine_metadata,
        "cases": cases,
        "buckets": buckets,
    }


def run_inference_benchmark(
    config: InferenceRunConfig,
    samples: Sequence[BenchmarkSample],
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """
    Runs sequential inference benchmarks across engines with alternating repeat order.

    Never runs two engines concurrently. Each repeat executes in alternating
    forward/reverse order across fresh subprocesses (when ``isolate_processes=True``)
    to minimize allocator residue and thermal drift.

    Args:
        config: ``InferenceRunConfig`` specifying engines, repeats, mode, and warmup.
        samples: Shared pre-tokenized ``BenchmarkSample`` sequence.
        repo_root: Repository root directory for subprocess execution.

    Returns:
        Dictionary containing ``execution_order``, ``summary``, ``raw_records``,
        ``model_info``, and ``config``.
    """
    root = repo_root or Path(__file__).resolve().parents[2]
    engines = [normalize_engine_name(e) for e in config.engines]
    execution_order: list[list[str]] = []
    raw_records: list[dict[str, Any]] = []
    engine_metadata: dict[str, dict[str, Any]] = {}
    load_times_by_engine: dict[str, list[float]] = {e: [] for e in engines}
    model_info: dict[str, Any] = {}

    total_runs = config.repeats * len(engines)
    completed = 0

    with tempfile.TemporaryDirectory(prefix="kestrel-bench-") as tmp:
        tmp_dir = Path(tmp)
        samples_path = tmp_dir / "samples.json"
        samples_path.write_text(
            json.dumps([s.to_dict() for s in samples]),
            encoding="utf-8",
        )

        for repeat in range(config.repeats):
            ordered = engines if repeat % 2 == 0 else list(reversed(engines))
            execution_order.append(list(ordered))
            for engine in ordered:
                completed += 1
                print(
                    f"[{completed}/{total_runs}] mode={config.mode} engine={engine} repeat={repeat + 1}/{config.repeats}",
                    file=sys.stderr,
                    flush=True,
                )
                if config.isolate_processes:
                    res_path = tmp_dir / f"res_r{repeat}_{engine}.json"
                    worker_out = _run_worker_subprocess(
                        root, engine, config, samples_path, res_path, repeat
                    )
                else:
                    worker_out = _run_worker_in_process(
                        engine, config, samples, repeat
                    )

                eng_id = worker_out["engine"]
                engine_metadata[eng_id] = worker_out["metadata"]
                if worker_out.get("model_load_time_ms") is not None:
                    load_times_by_engine.setdefault(eng_id, []).append(
                        float(worker_out["model_load_time_ms"])
                    )
                if not model_info and worker_out.get("model_id"):
                    model_info = {
                        "model_id": worker_out["model_id"],
                        "model_revision": worker_out.get("model_revision"),
                        "model_config": worker_out.get("model_config", {}),
                    }
                raw_records.extend(worker_out["records"])

                if config.cooldown_seconds > 0.0 and completed < total_runs:
                    time.sleep(config.cooldown_seconds)

    summary = aggregate_inference_records(
        raw_records,
        engine_metadata=engine_metadata,
        load_times_by_engine=load_times_by_engine,
    )
    return {
        "mode": config.mode,
        "config": asdict(config),
        "model_info": model_info,
        "execution_order": execution_order,
        "summary": summary,
        "raw_records": raw_records,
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
) -> dict[str, Any]:
    """
    Runs separated numerical correctness tests comparing Kestrel engines vs MLX-LM.

    Evaluates BOTH:
    1. Teacher Forcing: feeds MLX-LM's exact reference tokens into each candidate
       engine so logit error at step ``t`` is never corrupted by earlier divergence.
    2. Free Generation: independent greedy decoding from identical prompt tokens.

    Args:
        model: Model alias, HF ID, or local path.
        candidate_engines: Kestrel engine identifiers to validate against MLX-LM.
        samples: Pre-tokenized prompts to test.
        decode_steps: Number of decode steps per prompt (capped by sample.max_new_tokens).
        device: Execution device.
        offline: Disallow network downloads.
        thresholds: Pass/fail numerical thresholds.

    Returns:
        Structured correctness report dictionary.
    """
    import numpy as np

    cfg = thresholds or CorrectnessThresholds()
    ref_adapter = create_adapter("mlx-lm")
    ref_outputs: dict[str, dict[str, Any]] = {}
    try:
        ref_adapter.load_model(model, device=device, offline=offline)
        for sample in samples:
            steps = min(decode_steps, sample.max_new_tokens)
            cache = ref_adapter.create_cache()
            try:
                p_out = ref_adapter.prefill(
                    sample.prompt_token_ids,
                    cache,
                    logits_to_keep=1,
                    return_logits=True,
                )
                ref_prompt_logits = np.asarray(
                    p_out.logits.astype(__import__("mlx.core").core.float32),
                    dtype=np.float32,
                )
                ref_tokens = [p_out.token_id]
                ref_decode_logits: list[np.ndarray] = []
                cur = p_out.token_id
                offset = len(sample.prompt_token_ids)
                for _ in range(max(0, steps - 1)):
                    d_out = ref_adapter.decode(cur, offset, cache, return_logits=True)
                    ref_decode_logits.append(
                        np.asarray(
                            d_out.logits.astype(__import__("mlx.core").core.float32),
                            dtype=np.float32,
                        )
                    )
                    ref_tokens.append(d_out.token_id)
                    cur = d_out.token_id
                    offset += 1
                ref_outputs[sample.sample_id] = {
                    "prompt_logits": ref_prompt_logits,
                    "decode_logits": ref_decode_logits,
                    "tokens": ref_tokens,
                }
            finally:
                ref_adapter.reset_cache(cache, reset_pools=True)
    finally:
        ref_adapter.cleanup()

    results_by_engine: dict[str, Any] = {}
    overall_passed = True

    for eng_name in candidate_engines:
        canonical = normalize_engine_name(eng_name)
        if canonical == "mlx-lm":
            continue
        cand_adapter = create_adapter(canonical)
        per_sample: list[dict[str, Any]] = []
        all_ref_rows: list[np.ndarray] = []
        all_cand_rows: list[np.ndarray] = []
        free_agreements: list[float] = []

        try:
            cand_adapter.load_model(model, device=device, offline=offline)
            for sample in samples:
                ref = ref_outputs[sample.sample_id]
                ref_tokens = ref["tokens"]
                steps = len(ref_tokens)

                # 1. Teacher Forcing (feed MLX-LM reference tokens)
                tf_cache = cand_adapter.create_cache()
                try:
                    p_out = cand_adapter.prefill(
                        sample.prompt_token_ids,
                        tf_cache,
                        logits_to_keep=1,
                        return_logits=True,
                    )
                    cand_prompt_logits = np.asarray(
                        p_out.logits.astype(__import__("mlx.core").core.float32),
                        dtype=np.float32,
                    )
                    prompt_cmp = compute_logits_comparison(
                        ref["prompt_logits"], cand_prompt_logits
                    )
                    all_ref_rows.append(ref["prompt_logits"])
                    all_cand_rows.append(cand_prompt_logits)

                    cand_decode_logits: list[np.ndarray] = []
                    per_step_max_err: list[float] = []
                    per_step_top1: list[bool] = []
                    offset = len(sample.prompt_token_ids)
                    for step_idx in range(max(0, steps - 1)):
                        forced_input = ref_tokens[step_idx]
                        d_out = cand_adapter.decode(
                            forced_input, offset, tf_cache, return_logits=True
                        )
                        cand_row = np.asarray(
                            d_out.logits.astype(__import__("mlx.core").core.float32),
                            dtype=np.float32,
                        )
                        ref_row = ref["decode_logits"][step_idx]
                        step_cmp = compute_logits_comparison(ref_row, cand_row)
                        cand_decode_logits.append(cand_row)
                        per_step_max_err.append(step_cmp.max_abs_error)
                        per_step_top1.append(step_cmp.top1_agreement == 1.0)
                        all_ref_rows.append(ref_row)
                        all_cand_rows.append(cand_row)
                        offset += 1

                    if cand_decode_logits:
                        decode_cmp = compute_logits_comparison(
                            np.stack(ref["decode_logits"], axis=0),
                            np.stack(cand_decode_logits, axis=0),
                        )
                    else:
                        decode_cmp = prompt_cmp
                finally:
                    cand_adapter.reset_cache(tf_cache, reset_pools=True)

                # 2. Free Generation (greedy)
                fg_cache = cand_adapter.create_cache()
                try:
                    p_fg = cand_adapter.prefill(
                        sample.prompt_token_ids,
                        fg_cache,
                        logits_to_keep=1,
                        return_logits=False,
                    )
                    cand_free_tokens = [p_fg.token_id]
                    cur = p_fg.token_id
                    offset = len(sample.prompt_token_ids)
                    for _ in range(max(0, steps - 1)):
                        d_fg = cand_adapter.decode(
                            cur, offset, fg_cache, return_logits=False
                        )
                        cand_free_tokens.append(d_fg.token_id)
                        cur = d_fg.token_id
                        offset += 1
                finally:
                    cand_adapter.reset_cache(fg_cache, reset_pools=True)

                free_cmp = compute_sequence_agreement(ref_tokens, cand_free_tokens)
                free_agreements.append(free_cmp.agreement_rate)

                combined_cmp = compute_logits_comparison(
                    np.stack([ref["prompt_logits"], *ref["decode_logits"]], axis=0),
                    np.stack([cand_prompt_logits, *cand_decode_logits], axis=0),
                )
                verdict = evaluate_correctness(combined_cmp, free_cmp, cfg)
                if not verdict["passed"]:
                    overall_passed = False

                per_sample.append(
                    {
                        "sample_id": sample.sample_id,
                        "input_tokens": len(sample.prompt_token_ids),
                        "decode_steps": steps,
                        "teacher_forcing": {
                            "prompt_logits": prompt_cmp.to_dict(),
                            "decode_steps_logits": decode_cmp.to_dict(),
                            "combined_logits": combined_cmp.to_dict(),
                            "per_step_max_abs_error": per_step_max_err,
                            "per_step_top1_match": per_step_top1,
                        },
                        "free_generation": free_cmp.to_dict(),
                        "verdict": verdict,
                    }
                )

            agg_logits = compute_logits_comparison(
                np.stack(all_ref_rows, axis=0),
                np.stack(all_cand_rows, axis=0),
            )
            mean_free = float(statistics.fmean(free_agreements)) if free_agreements else 1.0
            results_by_engine[canonical] = {
                "engine": canonical,
                "metadata": cand_adapter.metadata.to_dict(),
                "aggregate_logits": agg_logits.to_dict(),
                "mean_greedy_agreement": mean_free,
                "passed": all(item["verdict"]["passed"] for item in per_sample),
                "samples": per_sample,
            }
        finally:
            cand_adapter.cleanup()

    return {
        "reference_engine": "mlx-lm",
        "model": model,
        "decode_steps": decode_steps,
        "thresholds": asdict(cfg),
        "overall_passed": overall_passed,
        "engines": results_by_engine,
    }


def _worker_main() -> None:
    parser = argparse.ArgumentParser(description="Internal inference benchmark worker.")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("controlled", "native_e2e"), default="controlled")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dataset-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat-index", type=int, default=0)
    parser.add_argument("--allow-eos", action="store_true")
    parser.add_argument("--all-prefill-logits", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--detokenize", action="store_true")
    parser.add_argument("--keep-warmup-pools", action="store_true")
    parser.add_argument("--samples-file", type=Path, required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    args = parser.parse_args()

    raw_samples = json.loads(args.samples_file.read_text(encoding="utf-8"))
    samples = [BenchmarkSample.from_dict(s) for s in raw_samples]
    config = InferenceRunConfig(
        model=args.model,
        engines=(args.engine,),
        mode=args.mode,
        device=args.device,
        warmup=args.warmup,
        repeats=1,
        dataset_repeats=args.dataset_repeats,
        seed=args.seed,
        ignore_eos=not args.allow_eos,
        logits_to_keep=None if args.all_prefill_logits else 1,
        offline=args.offline,
        isolate_processes=False,
        detokenize=args.detokenize,
        reset_pools_after_warmup=not args.keep_warmup_pools,
    )
    payload = _run_worker_in_process(args.engine, config, samples, args.repeat_index)
    args.result_file.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    _worker_main()
