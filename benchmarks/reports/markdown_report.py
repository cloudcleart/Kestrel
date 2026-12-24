"""Markdown comparison report generator with normalized MLX-LM baseline tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt(val: float | int | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}{suffix}"


def _fmt_bytes_mb(byte_val: int | float | None) -> str:
    if byte_val is None:
        return "N/A"
    return f"{float(byte_val) / (1024.0 * 1024.0):.2f} MB"


def compute_relative_metrics(
    cases: list[dict[str, Any]],
    *,
    baseline_engine: str = "mlx-lm",
) -> list[dict[str, Any]]:
    """
    Computes MLX-LM-normalized (100%) relative performance for every matched case.

    Formulas (explicit direction):
    - Throughput Relative Performance (%) = ``Kestrel / MLX-LM * 100%`` (higher is better)
    - Latency Relative Performance (%) = ``MLX-LM / Kestrel * 100%`` (higher is better)
    - Memory Saving (%) = ``(MLX-LM - Kestrel) / MLX-LM * 100%`` (positive = Kestrel uses less)

    Args:
        cases: Aggregated case summaries from an inference section.
        baseline_engine: Engine normalized to 100% (default ``"mlx-lm"``).

    Returns:
        List of relative comparison rows for all non-baseline engines paired with baseline.
    """
    baseline_by_sample: dict[str, dict[str, Any]] = {}
    for case in cases:
        if case.get("engine") == baseline_engine:
            baseline_by_sample[case["sample_id"]] = case

    relative_rows: list[dict[str, Any]] = []
    for case in cases:
        engine = case.get("engine")
        if engine == baseline_engine:
            continue
        base = baseline_by_sample.get(case["sample_id"])
        if base is None:
            continue

        k_pre = (case.get("prefill_throughput_tok_s") or {}).get("median", 0.0)
        b_pre = (base.get("prefill_throughput_tok_s") or {}).get("median", 0.0)
        k_dec = (case.get("decode_throughput_tok_s") or {}).get("median", 0.0)
        b_dec = (base.get("decode_throughput_tok_s") or {}).get("median", 0.0)
        k_ttft = (case.get("ttft_ms") or {}).get("median_ms", 0.0)
        b_ttft = (base.get("ttft_ms") or {}).get("median_ms", 0.0)
        k_tpot = (case.get("tpot_ms") or {}).get("median_ms", 0.0)
        b_tpot = (base.get("tpot_ms") or {}).get("median_ms", 0.0)
        k_mem = (case.get("memory") or {}).get("peak_memory_mb")
        b_mem = (base.get("memory") or {}).get("peak_memory_mb")

        prefill_rel = (k_pre / b_pre * 100.0) if b_pre > 0 else None
        decode_rel = (k_dec / b_dec * 100.0) if b_dec > 0 else None
        ttft_rel = (b_ttft / k_ttft * 100.0) if k_ttft > 0 and b_ttft > 0 else None
        tpot_rel = (b_tpot / k_tpot * 100.0) if k_tpot > 0 and b_tpot > 0 else None
        mem_saving = (
            ((b_mem - k_mem) / b_mem * 100.0)
            if k_mem is not None and b_mem is not None and b_mem > 0
            else None
        )

        relative_rows.append(
            {
                "engine": engine,
                "baseline_engine": baseline_engine,
                "sample_id": case["sample_id"],
                "input_tokens": case["input_tokens"],
                "output_tokens": case["output_tokens_median"],
                "prefill_rel_pct": prefill_rel,
                "decode_rel_pct": decode_rel,
                "ttft_rel_pct": ttft_rel,
                "tpot_rel_pct": tpot_rel,
                "memory_saving_pct": mem_saving,
            }
        )
    return relative_rows


def _render_inference_section(
    title: str,
    section: dict[str, Any],
    model_name: str,
) -> list[str]:
    lines = [f"## {title}", ""]
    cases = section.get("cases", [])
    if not cases:
        lines.append("_No inference cases recorded._\n")
        return lines

    lines.append("### Inference Performance")
    lines.append("")
    lines.append(
        "| Engine | Model | Input | Output | Prefill tok/s | Decode tok/s | TTFT ms | TPOT ms | Peak Memory MB |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in cases:
        prefill = (c.get("prefill_throughput_tok_s") or {}).get("median")
        decode = (c.get("decode_throughput_tok_s") or {}).get("median")
        ttft = (c.get("ttft_ms") or {}).get("median_ms")
        tpot = (c.get("tpot_ms") or {}).get("median_ms")
        peak = (c.get("memory") or {}).get("peak_memory_mb")
        lines.append(
            f"| {c['engine']} | {model_name} | {c['input_tokens']} | "
            f"{int(round(c['output_tokens_median']))} | {_fmt(prefill)} | "
            f"{_fmt(decode)} | {_fmt(ttft)} | {_fmt(tpot)} | {_fmt(peak, 1)} |"
        )
    lines.append("")

    # Relative performance table normalized to MLX-LM = 100%
    rel_rows = compute_relative_metrics(cases, baseline_engine="mlx-lm")
    if rel_rows:
        lines.append("### Relative Performance (MLX-LM = 100%)")
        lines.append("")
        lines.append(
            "- **Prefill / Decode Relative (%)**: `Kestrel Throughput / MLX-LM Throughput × 100%` (higher is better; >100% = Kestrel faster)"
        )
        lines.append(
            "- **TTFT / TPOT Relative (%)**: `MLX-LM Latency / Kestrel Latency × 100%` (higher is better; >100% = Kestrel lower latency)"
        )
        lines.append(
            "- **Memory Saving (%)**: `(MLX-LM Peak - Kestrel Peak) / MLX-LM Peak × 100%` (positive = Kestrel uses less peak memory)"
        )
        lines.append("")
        lines.append(
            "| Engine | Input | Output | Prefill Rel (%) ↑ | Decode Rel (%) ↑ | TTFT Rel (%) ↑ | TPOT Rel (%) ↑ | Peak Memory Saving (%) ↑ |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rel_rows:
            lines.append(
                f"| {r['engine']} | {r['input_tokens']} | {int(round(r['output_tokens']))} | "
                f"{_fmt(r['prefill_rel_pct'], 1, '%')} | {_fmt(r['decode_rel_pct'], 1, '%')} | "
                f"{_fmt(r['ttft_rel_pct'], 1, '%')} | {_fmt(r['tpot_rel_pct'], 1, '%')} | "
                f"{_fmt(r['memory_saving_pct'], 1, '%')} |"
            )
        lines.append("")

    # Latency distribution & tail confidence table
    lines.append("### Latency Distribution & Tail Confidence")
    lines.append("")
    lines.append(
        "| Engine | Input | N (req) | TTFT P50 / P95 (ms) | E2E P50 (ms) | ITL P50 / P95 / P99 (ms) | ITL P99 Confidence | Load ms |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
    for c in cases:
        ttft = c.get("ttft_ms") or {}
        e2e = c.get("e2e_latency_ms") or {}
        itl = c.get("itl_ms") or {}
        lines.append(
            f"| {c['engine']} | {c['input_tokens']} | {c['num_observations']} | "
            f"{_fmt(ttft.get('median_ms'))} / {_fmt(ttft.get('p95_ms'))} ({ttft.get('p95_confidence', 'n/a')}) | "
            f"{_fmt(e2e.get('median_ms'))} | "
            f"{_fmt(itl.get('median_ms'))} / {_fmt(itl.get('p95_ms'))} / {_fmt(itl.get('p99_ms'))} | "
            f"{itl.get('p99_confidence', 'n/a')} (n={itl.get('count', 0)}) | "
            f"{_fmt(c.get('model_load_time_ms'), 1)} |"
        )
    lines.append("")

    # Memory breakdown
    lines.append("### Memory Breakdown")
    lines.append("")
    lines.append(
        "> **Apple Silicon Unified Memory Note**: Process RSS and MLX GPU memory "
        "overlap in unified physical RAM and must **not** be summed."
    )
    lines.append("")
    lines.append(
        "| Engine | Input | Model Weight MB | Peak MLX MB | Inference Delta MB | KV Allocated MB | KV Used MB | Process RSS MB |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in cases:
        m = c.get("memory") or {}
        lines.append(
            f"| {c['engine']} | {c['input_tokens']} | "
            f"{_fmt(m.get('model_weight_mb'), 1)} | {_fmt(m.get('peak_memory_mb'), 1)} | "
            f"{_fmt(m.get('inference_delta_mb'), 1)} | {_fmt(m.get('kv_allocated_mb'), 2)} | "
            f"{_fmt(m.get('kv_used_mb'), 2)} | {_fmt(m.get('process_rss_mb'), 1)} |"
        )
    lines.append("")
    return lines


def render_markdown_report(
    summary: dict[str, Any],
    environment: dict[str, Any],
) -> str:
    """
    Renders a complete Markdown benchmark comparison report.

    Args:
        summary: Aggregated benchmark summary dictionary.
        environment: Environment provenance metadata dictionary.

    Returns:
        Formatted GitHub-Flavored Markdown report string.
    """
    host = environment.get("host") or {}
    sw = environment.get("software") or {}
    git = environment.get("git") or {}
    model = environment.get("model") or summary.get("model") or {}
    model_name = model.get("model_id") or "unknown"

    lines: list[str] = [
        "# Kestrel On-Device LLM Benchmark Report",
        "",
        "## Environment & Provenance",
        "",
        f"- **Timestamp (UTC)**: `{environment.get('timestamp_utc', 'N/A')}`",
        f"- **Git Commit**: `{git.get('commit_sha', 'N/A')}` (dirty=`{git.get('working_tree_dirty')}`)",
        f"- **Hardware**: `{host.get('cpu_model', 'N/A')}` / GPU `{host.get('gpu_model', 'N/A')}` "
        f"({host.get('gpu_core_count', 'N/A')} cores) / Memory `{host.get('physical_memory', host.get('physical_memory_gb'))}`",
        f"- **OS / Python**: macOS `{host.get('macos_version', 'N/A')}` / Python `{sw.get('python_version', 'N/A')}`",
        f"- **MLX / MLX-LM**: `mlx {sw.get('mlx_version', 'N/A')}` / `mlx-lm {sw.get('mlx_lm_version', 'N/A')}`",
        f"- **Model**: `{model_name}` (revision=`{model.get('revision', 'N/A')}`, quantization=`{model.get('quantization', {})}`)",
        "",
    ]

    # Engine backend disclosure table
    engines_meta: dict[str, dict[str, Any]] = {}
    for sec in ("inference_controlled", "inference_native_e2e"):
        if summary.get(sec) and summary[sec].get("engines"):
            engines_meta.update(summary[sec]["engines"])
    if engines_meta:
        lines.append("## Engine Backend Disclosure")
        lines.append("")
        lines.append(
            "| Engine | Weight Format | Attention Backend | Linear Backend | KV Cache | Custom Metal Kernels |"
        )
        lines.append("|---|---|---|---|---|---|")
        for eng_id, meta in engines_meta.items():
            kernels = ", ".join(meta.get("custom_kernels") or ()) or "None (MLX native)"
            lines.append(
                f"| `{eng_id}` | {meta.get('weight_format', 'N/A')} | "
                f"{meta.get('attention_backend', 'N/A')} | {meta.get('linear_backend', 'N/A')} | "
                f"{meta.get('kv_cache_type', 'N/A')} | {kernels} |"
            )
        lines.append("")

    if summary.get("inference_controlled"):
        lines.extend(
            _render_inference_section(
                "Controlled Benchmark (Unified Sync & Step Driver)",
                summary["inference_controlled"],
                model_name,
            )
        )

    if summary.get("inference_native_e2e"):
        lines.extend(
            _render_inference_section(
                "Native E2E Benchmark (Real Engine Generation Entrypoints)",
                summary["inference_native_e2e"],
                model_name,
            )
        )

    # Correctness section
    corr = summary.get("correctness")
    if corr:
        lines.append("## Correctness Verification (Reference: MLX-LM)")
        lines.append("")
        lines.append("**Overall: " + ("PASS" if corr["overall_passed"] else "FAIL") + "**")
        for issue in corr.get("coverage_issues", []):
            lines.append(f"- Incomplete coverage: {issue}")
        lines.append("")
        lines.append(
            "| Engine | Max Abs Error | Mean Abs Error | Cosine Sim | Top-1 Agreement | Top-5 Overlap | Greedy Free Agreement | Status |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for eng_id, entry in corr["engines"].items():
            agg = entry.get("aggregate_logits") or {}
            status = "PASS" if entry.get("passed") else "FAIL"
            lines.append(
                f"| `{eng_id}` | {_fmt(agg.get('max_abs_error'), 5)} | "
                f"{_fmt(agg.get('mean_abs_error'), 5)} | {_fmt(agg.get('cosine_similarity'), 6)} | "
                f"{_fmt((agg.get('top1_agreement') or 0) * 100, 1, '%')} | "
                f"{_fmt((agg.get('top5_overlap') or 0) * 100, 1, '%')} | "
                f"{_fmt((entry.get('mean_greedy_agreement') or 0) * 100, 1, '%')} | **{status}** |"
            )
        lines.append("")

        for engine, entry in corr["engines"].items():
            if not entry.get("samples"):
                continue
            lines.extend([
                f"### {engine} by sample",
                "",
                "Prediction indices start at 0 (prefill). TF = teacher forcing.",
                "",
                "| Sample | Steps | Max abs | Mean abs | First TF mismatch | First greedy mismatch | Verdict |",
                "|---|---:|---:|---:|---:|---:|---|",
            ])
            for case in entry["samples"]:
                teacher = case["teacher_forcing"]
                metric = teacher["combined_logits"]
                tf = teacher.get("first_mismatch_index")
                greedy = case["free_generation"]["first_mismatch_index"]
                reasons = ", ".join(case["verdict"]["failures"]) or "PASS"
                lines.append(
                    f"| {case['sample_id']} | {case['decode_steps']} | "
                    f"{metric['max_abs_error']:.5f} | {metric['mean_abs_error']:.5f} | "
                    f"{tf if tf is not None else '—'} | {greedy if greedy is not None else '—'} | {reasons} |"
                )
            lines.append("")
            for case in entry["samples"]:
                diag = case.get("diagnostics")
                if not diag:
                    continue
                trace = diag["prefill"]
                qkv = max(max(layer["projection_max_abs"].values()) for layer in trace["layers"])
                lines.extend([
                    f"#### MLX substitutions for {case['sample_id']}",
                    "",
                    f"Prefill max abs by stage: embedding {trace['embedding']:.7f}, "
                    f"same-input Q/K/V {qkv:.7f}, same-input head {trace['head']:.7f}. "
                    f"KV suffix readback: {diag['kv_writes']} writes, max abs {diag['kv_max_abs']:.7f}.",
                    "",
                    "| Substitution | Max abs | Mean abs | Top-1 agreement |",
                    "|---|---:|---:|---:|",
                ])
                for name, values in diag["substitutions"].items():
                    lines.append(
                        f"| {name} | {values['max_abs_error']:.5f} | "
                        f"{values['mean_abs_error']:.5f} | {values['top1_agreement']:.1%} |"
                    )
                lines.append("")
        if corr.get("reference_controls"):
            lines.extend([
                "### MLX reference controls (same token history)",
                "",
                "| Sample | Repeat max abs | FP32 SDPA max abs | FP32 SDPA mean abs |",
                "|---|---:|---:|---:|",
            ])
            for sample_id, control in corr["reference_controls"].items():
                repeat = control["mlx_repeat"]["combined_logits"]
                fp32 = control["mlx_fp32_sdpa"]["combined_logits"]
                lines.append(
                    f"| {sample_id} | {repeat['max_abs_error']:.5f} | "
                    f"{fp32['max_abs_error']:.5f} | {fp32['mean_abs_error']:.5f} |"
                )
            lines.append("")

    # Kernel Performance section
    kernel = summary.get("kernel")
    if kernel and kernel.get("results"):
        lines.append("## Kernel Performance")
        lines.append("")
        lines.append(
            "> **Note**: Bandwidth (GB/s) and GFLOPS columns are analytical estimates "
            "from tensor traffic/FLOPs divided by wall-clock latency, not hardware counters."
        )
        lines.append("")
        lines.append(
            "| Operator | Shape | MLX μs | Kestrel μs | Speedup | Numerical Error | Kestrel BW (GB/s est.) | Kestrel GFLOPS (est.) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in kernel["results"]:
            err = "N/A" if r.get("max_abs_error") is None else f"{r['max_abs_error']:.2e}"
            lines.append(
                f"| {r['operator']} | `{r['shape']}` | {_fmt(r.get('mlx_us'), 1)} | "
                f"{_fmt(r.get('kestrel_us'), 1)} | {_fmt(r.get('speedup'), 2, 'x')} | "
                f"{err} | {_fmt(r.get('kestrel_bandwidth_gb_s'), 1)} | "
                f"{_fmt(r.get('kestrel_gflops'), 1)} |"
            )
        lines.append("")

    # KV Cache Performance section
    kv = summary.get("kv_cache")
    if kv and kv.get("context_growth"):
        lines.append("## KV Cache Performance")
        lines.append("")
        lines.append(
            "| Backend | Context Length | KV Used | KV Allocated | Fragmentation | Growth Count | Copied Bytes | Decode P50 ms | Attn P50 ms |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in kv["context_growth"]:
            frag = (
                "N/A"
                if r.get("internal_fragmentation") is None
                else f"{r['internal_fragmentation'] * 100.0:.1f}%"
            )
            lines.append(
                f"| `{r['cache_backend']}` | {r['context_length']} | "
                f"{_fmt(r.get('kv_used_mb_model'), 2, ' MB')} | "
                f"{_fmt(r.get('kv_allocated_mb_model'), 2, ' MB')} | {frag} | "
                f"{r.get('growth_count_model', 'N/A')} | "
                f"{_fmt_bytes_mb(r.get('copied_bytes_model'))} | "
                f"{_fmt((r.get('decode_latency_ms') or {}).get('median_ms'), 3)} | "
                f"{_fmt((r.get('attention_latency_ms') or {}).get('median_ms'), 3)} |"
            )
        lines.append("")

        lifecycle = kv.get("lifecycle_check")
        if lifecycle:
            lines.append(
                f"- **Lifecycle / Leak Check**: passed=`{lifecycle.get('passed')}`, "
                f"reused_pages=`{lifecycle.get('reused_page_allocations')}`, "
                f"leaked_pages=`{lifecycle.get('leaked_pages_detected')}`, "
                f"post_warmup_mem_delta=`{_fmt(lifecycle.get('memory_growth_after_first_cycle_mb'), 3, ' MB')}`"
            )
            lines.append("")

    # Dataset unavailability / skipped notices
    notices = summary.get("notices") or []
    if notices:
        lines.append("## Warnings & Skipped Workloads")
        lines.append("")
        for note in notices:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_markdown_report(
    output_dir: Path,
    summary: dict[str, Any],
    environment: dict[str, Any],
) -> Path:
    """
    Renders and saves ``comparison.md`` in ``output_dir``.

    Args:
        output_dir: Destination directory for the report.
        summary: Aggregated benchmark summary dictionary.
        environment: Environment provenance dictionary.

    Returns:
        Path to the generated ``comparison.md`` file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "comparison.md"
    path.write_text(render_markdown_report(summary, environment), encoding="utf-8")
    return path
