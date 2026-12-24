"""Unified CLI entrypoint for the Kestrel LLM inference benchmark suite."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import yaml

from benchmarks.adapters import create_adapter, normalize_engine_name
from benchmarks.datasets import (
    DatasetUnavailableError,
    STANDARD_SYNTHETIC_MATRIX,
    SyntheticCase,
    build_synthetic_bundle,
    filter_feasible_cases,
    load_longbench_dataset,
    load_sharegpt_dataset,
)
from benchmarks.regression import RegressionThresholds, compare_summary_files
from benchmarks.reports import (
    collect_environment_metadata,
    generate_all_charts,
    write_csv_reports,
    write_json_reports,
    write_markdown_report,
)
from benchmarks.runners import (
    InferenceRunConfig,
    KernelBenchConfig,
    KvCacheBenchConfig,
    run_correctness_benchmark,
    run_inference_benchmark,
    run_kernel_benchmark,
    run_kv_cache_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
VALID_CATEGORIES = ("inference", "native-e2e", "correctness", "kv-cache", "kernel")


def load_suite_config(suite_name: str) -> dict[str, Any]:
    """
    Loads a named YAML benchmark suite configuration (``quick``, ``standard``, ``full``, ``b1``).

    Args:
        suite_name: Suite name or path to a YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the YAML configuration file does not exist.
    """
    candidate = Path(suite_name)
    if candidate.exists():
        path = candidate
    else:
        path = CONFIGS_DIR / f"{suite_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Suite config {suite_name!r} not found at {path}"
        )
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def _parse_int_list(values: Sequence[str] | None) -> list[int] | None:
    if not values:
        return None
    result: list[int] = []
    for item in values:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                result.append(int(part))
    return result


def _parse_str_list(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    result: list[str] = []
    for item in values:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                result.append(part)
    return result


def build_parser() -> argparse.ArgumentParser:
    """
    Constructs the command-line parser for ``pdm run benchmark``.

    Returns:
        Configured ``argparse.ArgumentParser``.
    """
    parser = argparse.ArgumentParser(
        prog="kestrel-benchmark",
        description="Kestrel on-device LLM inference benchmark suite (baseline: MLX-LM).",
    )
    parser.add_argument(
        "--suite",
        choices=("quick", "standard", "full", "b1"),
        default=None,
        help="Run a predefined benchmark suite config (quick | standard | full | b1).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional custom YAML suite configuration file.",
    )
    parser.add_argument(
        "--model",
        action="append",
        help="Model alias, HF repo ID, or local path (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--engine",
        action="append",
        help=(
            "Engine to benchmark (repeatable or comma-separated): "
            "mlx-lm, kestrel, kestrel-paged, kestrel-fused, "
            "kestrel-reference, kestrel-paged-custom-linear."
        ),
    )
    parser.add_argument(
        "--category",
        action="append",
        choices=VALID_CATEGORIES,
        help="Benchmark category to execute (repeatable).",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=("synthetic", "sharegpt", "longbench"),
        help="Dataset to evaluate (repeatable).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of samples to draw for real-world datasets (ShareGPT/LongBench).",
    )
    parser.add_argument(
        "--sharegpt-mode",
        choices=("both", "fixed", "natural"),
        default="both",
        help="ShareGPT generation stop mode: fixed (ignore EOS), natural (allow EOS), or both.",
    )
    parser.add_argument(
        "--input-len",
        action="append",
        help="Synthetic input length(s) in tokens (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--output-len",
        action="append",
        help="Synthetic output length(s) in tokens (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Request batch size (default: 1).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Warmup iterations before timed runs.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Fresh-process repeats per engine.",
    )
    parser.add_argument(
        "--dataset-repeats",
        type=int,
        default=1,
        help="Whole-dataset repeats inside each run (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--device",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Execution device (default: gpu).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require cached local models and datasets; disallow network downloads.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Explicit output directory (default: benchmark_results/<YYYYMMDD_HHMMSS>/).",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=None,
        help="Cooldown pause in seconds between fresh processes.",
    )
    parser.add_argument(
        "--no-isolate",
        action="store_true",
        help="Run engines sequentially in the current process instead of subprocesses.",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CURRENT_JSON"),
        type=Path,
        default=None,
        help="Compare two summary.json files for cross-commit performance regressions.",
    )
    parser.add_argument(
        "--regression-threshold-pct",
        type=float,
        default=5.0,
        help="Percentage warning threshold for throughput/latency/memory regressions.",
    )
    return parser


def _resolve_model_profile_name(model_id: str) -> str:
    low = model_id.lower()
    if "4b" in low:
        return "qwen3-4b"
    if "1.7b" in low:
        return "qwen3-1.7b"
    return "qwen3-0.6b"


def _build_synthetic_cases(
    suite_cfg: dict[str, Any],
    input_lens: list[int] | None,
    output_lens: list[int] | None,
    batch_size: int,
) -> list[SyntheticCase]:
    if input_lens is not None or output_lens is not None:
        ins = input_lens or [128, 512, 2048]
        outs = output_lens or [128]
        return [
            SyntheticCase(inp, out, batch_size)
            for inp in ins
            for out in outs
        ]

    syn_cfg = suite_cfg.get("synthetic") or {}
    if "cases" in syn_cfg:
        return [
            SyntheticCase(int(c[0]), int(c[1]), int(c[2]) if len(c) > 2 else batch_size)
            for c in syn_cfg["cases"]
        ]
    if "input_lengths" in syn_cfg:
        ins = [int(x) for x in syn_cfg["input_lengths"]]
        outs = [int(x) for x in syn_cfg.get("output_lengths", [128])]
        bs = int(syn_cfg.get("batch_size", batch_size))
        return [SyntheticCase(inp, out, bs) for inp in ins for out in outs]
    return list(STANDARD_SYNTHETIC_MATRIX[:3])


def _inspect_model_tokenizer(
    model_id: str,
    *,
    device: str,
    offline: bool,
) -> dict[str, Any]:
    """Loads tokenizer + metadata via MLX-LM adapter once to prepare shared datasets."""
    adapter = create_adapter("mlx-lm")
    try:
        adapter.load_model(model_id, device=device, offline=offline)
        return {
            "model_id": adapter.model_id,
            "model_revision": adapter.model_revision,
            "model_config": adapter.model_config,
            "vocab_size": adapter.vocab_size,
            "special_token_ids": adapter.special_token_ids,
            "max_position_embeddings": adapter.max_position_embeddings,
            "tokenizer": adapter.tokenizer,
            "tokenize_fn": lambda text: adapter.tokenize(text, add_special_tokens=False),
        }
    finally:
        # Keep tokenizer lightweight; release model weights before timed subprocesses.
        adapter._model = None


def _run_compare_cli(args: argparse.Namespace) -> int:
    baseline_path, current_path = args.compare
    thresh = RegressionThresholds(
        decode_throughput_drop_pct=args.regression_threshold_pct,
        prefill_throughput_drop_pct=args.regression_threshold_pct,
        ttft_increase_pct=args.regression_threshold_pct,
        peak_memory_increase_pct=args.regression_threshold_pct,
    )
    report = compare_summary_files(baseline_path, current_path, thresholds=thresh)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] == "FAILURE":
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """
    Main CLI entrypoint executing selected benchmark categories and generating reports.

    Args:
        argv: Optional command-line argument list.

    Returns:
        Process exit status code (0 on pass/warning, 2 on correctness failure).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.compare is not None:
        return _run_compare_cli(args)

    suite_cfg: dict[str, Any] = {}
    if args.config is not None:
        suite_cfg = load_suite_config(str(args.config))
    elif args.suite is not None:
        suite_cfg = load_suite_config(args.suite)

    models = _parse_str_list(args.model) or list(
        suite_cfg.get("models") or ["qwen3-0.6b"]
    )
    raw_engines = _parse_str_list(args.engine) or list(
        suite_cfg.get("engines") or ["kestrel-paged", "mlx-lm"]
    )
    engines = [normalize_engine_name(e) for e in raw_engines]

    categories = list(args.category) if args.category else list(
        suite_cfg.get("categories") or ["inference"]
    )
    datasets = list(args.dataset) if args.dataset else list(
        suite_cfg.get("datasets") or ["synthetic"]
    )
    warmup = args.warmup if args.warmup is not None else int(suite_cfg.get("warmup", 2))
    repeats = args.repeats if args.repeats is not None else int(suite_cfg.get("repeats", 3))
    cooldown = (
        args.cooldown_seconds
        if args.cooldown_seconds is not None
        else float(suite_cfg.get("cooldown_seconds", 0.0))
    )
    input_lens = _parse_int_list(args.input_len)
    output_lens = _parse_int_list(args.output_len)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output_dir = args.output_dir or (REPO_ROOT / "benchmark_results" / run_ts)

    overall_exit_code = 0

    for model_idx, model_name in enumerate(models):
        out_dir = (
            base_output_dir
            if len(models) == 1
            else base_output_dir / _resolve_model_profile_name(model_name)
        )
        notices: list[str] = []
        raw_samples: list[dict[str, Any]] = []
        datasets_info: dict[str, Any] = {}
        model_info: dict[str, Any] = {"model_id": model_name}

        needs_model = any(
            cat in categories for cat in ("inference", "native-e2e", "correctness")
        )
        tok_ctx: dict[str, Any] | None = None
        if needs_model:
            try:
                tok_ctx = _inspect_model_tokenizer(
                    model_name, device=args.device, offline=args.offline
                )
                model_info = {
                    "model_id": tok_ctx["model_id"],
                    "model_revision": tok_ctx["model_revision"],
                    "model_config": tok_ctx["model_config"],
                }
            except FileNotFoundError as exc:
                notices.append(f"Skipped model {model_name}: {exc}")
                print(f"[SKIP] {exc}", file=sys.stderr)
                if "correctness" in categories:
                    overall_exit_code = 2
                continue

        env_meta = collect_environment_metadata(
            repo_root=REPO_ROOT,
            model_info=model_info,
            datasets_info=datasets_info,
            benchmark_config={
                "suite": args.suite,
                "model": model_name,
                "engines": engines,
                "categories": categories,
                "datasets": datasets,
                "warmup": warmup,
                "repeats": repeats,
                "dataset_repeats": args.dataset_repeats,
                "seed": args.seed,
                "device": args.device,
                "offline": args.offline,
                "cooldown_seconds": cooldown,
            },
        )
        phys_mem_bytes = (env_meta.get("host") or {}).get("physical_memory_bytes")

        summary: dict[str, Any] = {
            "model": model_info,
            "environment": env_meta,
            "notices": notices,
        }

        # Prepare shared tokenized samples once so every engine gets identical inputs.
        all_samples = []
        if tok_ctx is not None:
            if "synthetic" in datasets:
                raw_cases = _build_synthetic_cases(
                    suite_cfg, input_lens, output_lens, args.batch_size
                )
                feasible, skipped = filter_feasible_cases(
                    raw_cases,
                    max_position_embeddings=tok_ctx["max_position_embeddings"],
                    physical_memory_bytes=phys_mem_bytes,
                    model_config=tok_ctx["model_config"],
                )
                for sk in skipped:
                    notices.append(f"Skipped synthetic case {sk['case']}: {sk['reason']}")
                bundle = build_synthetic_bundle(
                    feasible,
                    vocab_size=tok_ctx["vocab_size"],
                    seed=args.seed,
                    excluded_token_ids=tok_ctx["special_token_ids"],
                    tokenizer_id=tok_ctx["model_id"],
                )
                datasets_info["synthetic"] = bundle.manifest.to_dict()
                all_samples.extend(bundle.samples)

            if "sharegpt" in datasets:
                sg_cfg = suite_cfg.get("sharegpt") or {}
                sg_count = args.num_samples or int(sg_cfg.get("num_samples", 100))
                try:
                    bundle = load_sharegpt_dataset(
                        tokenizer=tok_ctx["tokenizer"],
                        tokenize_fn=tok_ctx["tokenize_fn"],
                        num_samples=sg_count,
                        max_new_tokens=int(sg_cfg.get("max_new_tokens", 128)),
                        max_input_tokens=int(sg_cfg.get("max_input_tokens", 8192)),
                        seed=args.seed,
                        tokenizer_id=tok_ctx["model_id"],
                        offline=args.offline,
                    )
                    datasets_info["sharegpt"] = bundle.manifest.to_dict()
                    all_samples.extend(bundle.samples)
                except DatasetUnavailableError as exc:
                    notices.append(f"ShareGPT unavailable: {exc}")
                    print(f"[WARN] {exc}", file=sys.stderr)

            if "longbench" in datasets:
                lb_cfg = suite_cfg.get("longbench") or {}
                lb_count = args.num_samples or int(lb_cfg.get("num_samples", 50))
                try:
                    bundle = load_longbench_dataset(
                        tokenizer=tok_ctx["tokenizer"],
                        tokenize_fn=tok_ctx["tokenize_fn"],
                        num_samples=lb_count,
                        max_new_tokens=int(lb_cfg.get("max_new_tokens", 128)),
                        max_input_tokens=int(lb_cfg.get("max_input_tokens", 16384)),
                        seed=args.seed,
                        tokenizer_id=tok_ctx["model_id"],
                        offline=args.offline,
                    )
                    datasets_info["longbench"] = bundle.manifest.to_dict()
                    all_samples.extend(bundle.samples)
                except DatasetUnavailableError as exc:
                    notices.append(f"LongBench unavailable: {exc}")
                    print(f"[WARN] {exc}", file=sys.stderr)

        # Controlled Inference Benchmark
        if "inference" in categories and all_samples:
            has_sharegpt = any(s.dataset == "sharegpt" for s in all_samples)
            modes_to_run = [True]
            if has_sharegpt and args.sharegpt_mode == "both":
                modes_to_run = [True, False]
            elif has_sharegpt and args.sharegpt_mode == "natural":
                modes_to_run = [False]

            combined_cases = []
            combined_engines: dict[str, Any] = {}
            for ignore_eos in modes_to_run:
                subset = (
                    all_samples
                    if ignore_eos
                    else [s for s in all_samples if s.dataset == "sharegpt"]
                )
                if not subset:
                    continue
                # Avoid running massive repeat counts over 100-sample public datasets.
                eff_repeats = (
                    repeats
                    if all(s.dataset == "synthetic" for s in subset)
                    else min(repeats, 2)
                )
                inf_cfg = InferenceRunConfig(
                    model=model_name,
                    engines=tuple(engines),
                    mode="controlled",
                    device=args.device,
                    warmup=warmup,
                    repeats=eff_repeats,
                    dataset_repeats=args.dataset_repeats,
                    seed=args.seed,
                    ignore_eos=ignore_eos,
                    offline=args.offline,
                    cooldown_seconds=cooldown,
                    isolate_processes=not args.no_isolate,
                )
                res = run_inference_benchmark(inf_cfg, subset, repo_root=REPO_ROOT)
                raw_samples.extend(res["raw_records"])
                combined_cases.extend(res["summary"]["cases"])
                combined_engines.update(res["summary"]["engines"])
            summary["inference_controlled"] = {
                "engines": combined_engines,
                "cases": combined_cases,
            }

        # Native E2E Benchmark
        if "native-e2e" in categories and all_samples:
            e2e_cfg = InferenceRunConfig(
                model=model_name,
                engines=tuple(engines),
                mode="native_e2e",
                device=args.device,
                warmup=warmup,
                repeats=repeats,
                dataset_repeats=args.dataset_repeats,
                seed=args.seed,
                ignore_eos=True,
                offline=args.offline,
                cooldown_seconds=cooldown,
                isolate_processes=not args.no_isolate,
                detokenize=True,
            )
            e2e_res = run_inference_benchmark(
                e2e_cfg, all_samples, repo_root=REPO_ROOT
            )
            raw_samples.extend(e2e_res["raw_records"])
            summary["inference_native_e2e"] = e2e_res["summary"]

        # Correctness Benchmark (strictly separated from perf runs)
        if "correctness" in categories:
            candidates = [e for e in engines if e != "mlx-lm"]
            # Cover every requested synthetic shape. Bound public dataset diagnostics
            # independently so synthetic samples cannot crowd them out.
            selected = [s for s in all_samples if s.dataset == "synthetic"]
            for dataset in ("sharegpt", "longbench"):
                selected.extend([s for s in all_samples if s.dataset == dataset][:2])
            missing = sorted(set(datasets) - {s.dataset for s in selected})
            issues = list(notices)
            if "synthetic" in datasets:
                measured = {
                    s.sample_id: len(s.prompt_token_ids)
                    for s in selected if s.dataset == "synthetic"
                }
                for case in feasible:
                    if measured.get(case.sample_id) != case.input_tokens:
                        issues.append(f"Missing or incorrect input length for {case.sample_id}")
            if missing:
                issues.append(f"Missing datasets: {missing}")
            if not candidates:
                issues.append("No candidate engine selected")
            if selected and candidates:
                corr_res = run_correctness_benchmark(
                    model=model_name,
                    candidate_engines=candidates,
                    samples=selected,
                    decode_steps=int(suite_cfg.get("correctness_decode_steps", 16)),
                    device=args.device,
                    offline=args.offline,
                    reference_controls=bool(suite_cfg.get("reference_controls", False)),
                    ablation_lengths=suite_cfg.get("ablation_lengths", []),
                    physical_memory_bytes=phys_mem_bytes,
                )
            else:
                corr_res = {"overall_passed": False, "engines": {}}
            issues.extend(corr_res.get("coverage_issues", []))
            corr_res["coverage_issues"] = issues
            corr_res["selected_sample_ids"] = [s.sample_id for s in selected]
            if issues:
                corr_res["overall_passed"] = False
                for issue in issues:
                    print(f"[INCOMPLETE] {issue}", file=sys.stderr)
            summary["correctness"] = corr_res
            if not corr_res["overall_passed"]:
                overall_exit_code = 2

        # KV Cache Benchmark
        if "kv-cache" in categories:
            kv_yaml = suite_cfg.get("kv_cache") or {}
            m_cfg = model_info.get("model_config") or {}
            kv_cfg = KvCacheBenchConfig(
                page_size=int(kv_yaml.get("page_size", 128)),
                num_layers=int(m_cfg.get("num_hidden_layers", 28)),
                num_query_heads=int(m_cfg.get("num_attention_heads", 16)),
                num_kv_heads=int(m_cfg.get("num_key_value_heads", 8)),
                head_dim=int(m_cfg.get("head_dim", 128)),
                max_boundary_context=int(kv_yaml.get("max_boundary_context", 2048)),
                growth_contexts=tuple(
                    int(x)
                    for x in kv_yaml.get(
                        "growth_contexts", [128, 256, 512, 1024, 2048, 4096]
                    )
                ),
                decode_steps=int(kv_yaml.get("decode_steps", 16)),
                lifecycle_cycles=int(kv_yaml.get("lifecycle_cycles", 10)),
                seed=args.seed,
            )
            summary["kv_cache"] = run_kv_cache_benchmark(kv_cfg)

        # Kernel Benchmark
        if "kernel" in categories:
            k_yaml = suite_cfg.get("kernel") or {}
            k_cfg = KernelBenchConfig(
                model_profile=_resolve_model_profile_name(model_name),
                warmup=int(k_yaml.get("warmup", 6)),
                iterations=int(k_yaml.get("iterations", 20)),
                seq_lengths=tuple(
                    int(x) for x in k_yaml.get("seq_lengths", [128, 512, 1024])
                ),
                batch_sizes=tuple(int(x) for x in k_yaml.get("batch_sizes", [1, 4])),
                seed=args.seed,
            )
            summary["kernel"] = run_kernel_benchmark(k_cfg)

        # Write all reports and Anthropic-style SVG/PNG charts
        env_meta["datasets"] = datasets_info
        write_json_reports(
            out_dir,
            environment=env_meta,
            config={
                "suite": args.suite,
                "model": model_name,
                "engines": engines,
                "categories": categories,
                "datasets": datasets,
                "warmup": warmup,
                "repeats": repeats,
                "dataset_repeats": args.dataset_repeats,
                "seed": args.seed,
                "device": args.device,
                "offline": args.offline,
                "cooldown_seconds": cooldown,
            },
            summary=summary,
            raw_samples=raw_samples,
        )
        write_csv_reports(out_dir, summary)
        md_path = write_markdown_report(out_dir, summary, env_meta)
        charts = generate_all_charts(out_dir / "charts", summary)
        print(
            f"Benchmark results written to {out_dir} "
            f"(report: {md_path.name}, charts: {len(charts)})"
        )

    return overall_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
