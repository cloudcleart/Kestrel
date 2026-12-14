"""Anthropic-editorial-style SVG + PNG benchmark chart generator (zero heavy deps)."""

from __future__ import annotations

from html import escape
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Sequence

from .markdown_report import compute_relative_metrics

# Anthropic editorial palette tokens
MATTE_BG = "#E5E4DC"
CANVAS_BG = "#FAFAF7"
INK_PRIMARY = "#1F1E1C"
INK_SECONDARY = "#69645C"
INK_MUTED = "#8C867C"
GRID_STROKE = "#E6E3DA"
AXIS_STROKE = "#C9C5BA"
BASELINE_STROKE = "#4A6F8A"

ENGINE_COLORS: dict[str, str] = {
    "mlx-lm": "#4A6F8A",
    "kestrel-paged": "#C96848",
    "kestrel-fused": "#5C8A6D",
    "kestrel-paged-custom-linear": "#B8893E",
    "kestrel-reference": "#8A7296",
    "mlx_lm_cache": "#4A6F8A",
    "kestrel_paged": "#C96848",
    "kestrel_dense": "#5C8A6D",
}

ENGINE_LABELS: dict[str, str] = {
    "mlx-lm": "MLX-LM (Baseline)",
    "kestrel-paged": "Kestrel Paged",
    "kestrel-fused": "Kestrel Fused",
    "kestrel-paged-custom-linear": "Kestrel Paged (Custom Linear)",
    "kestrel-reference": "Kestrel Reference",
    "mlx_lm_cache": "MLX-LM KVCache",
    "kestrel_paged": "Kestrel Paged KV",
    "kestrel_dense": "Kestrel Dense KV",
}

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def _color_for(key: str) -> str:
    return ENGINE_COLORS.get(key, "#7B8794")


def _label_for(key: str) -> str:
    return ENGINE_LABELS.get(key, key)


def _nice_ticks(max_val: float, count: int = 5) -> list[float]:
    if max_val <= 0:
        return [0.0, 1.0]
    raw_step = max_val / max(1, count - 1)
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    top = math.ceil(max_val / step) * step
    ticks = []
    cur = 0.0
    while cur <= top + step * 1e-6:
        ticks.append(round(cur, 6))
        cur += step
    return ticks


def _fmt_tick(val: float) -> str:
    if val == 0:
        return "0"
    if abs(val) >= 1000:
        return f"{val:,.0f}"
    if abs(val) >= 10:
        return f"{val:.0f}"
    if abs(val) >= 1:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _svg_wrapper(width: int, height: int, title: str, subtitle: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{MATTE_BG}"/>\n'
        f'  <rect x="12" y="12" width="{width - 24}" height="{height - 24}" '
        f'rx="12" fill="{CANVAS_BG}" stroke="#DBD8CE" stroke-width="1"/>\n'
        f'  <text x="40" y="50" font-family="{FONT_SANS}" font-size="18" '
        f'font-weight="600" fill="{INK_PRIMARY}">{escape(title)}</text>\n'
        f'  <text x="40" y="72" font-family="{FONT_SANS}" font-size="12" '
        f'fill="{INK_SECONDARY}">{escape(subtitle)}</text>\n'
        f"{body}\n"
        f"</svg>\n"
    )


def render_line_chart_svg(
    *,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    series: dict[str, list[tuple[float, float]]],
    width: int = 860,
    height: int = 440,
) -> str:
    """
    Renders an Anthropic-style multi-series line chart as clean standalone SVG.

    Args:
        title: Chart title.
        subtitle: Subtitle clarifying units, model, and measurement basis.
        x_label: X-axis label.
        y_label: Y-axis label.
        series: Mapping ``series_key -> sorted list of (x, y)`` coordinates.
        width: SVG canvas width in pixels.
        height: SVG canvas height in pixels.

    Returns:
        Standalone SVG XML string.
    """
    ml, mr, mt, mb = 84, 36, 108, 72
    pw = width - ml - mr
    ph = height - mt - mb

    all_x = sorted({x for pts in series.values() for x, _ in pts})
    all_y = [y for pts in series.values() for _, y in pts]
    if not all_x or not all_y:
        return _svg_wrapper(width, height, title, subtitle, "")

    max_y = max(all_y) * 1.12
    ticks = _nice_ticks(max_y, count=5)
    y_top = ticks[-1] if ticks[-1] > 0 else 1.0

    # Use evenly spaced categorical x slots for power-of-2 context sweeps so
    # 128..2048..8192 stay cleanly readable without crowding on the left.
    x_positions: dict[float, float] = {}
    if len(all_x) == 1:
        x_positions[all_x[0]] = ml + pw * 0.5
    else:
        for idx, x_val in enumerate(all_x):
            x_positions[x_val] = ml + (idx / (len(all_x) - 1)) * pw

    def y_to_px(val: float) -> float:
        return mt + ph - (val / y_top) * ph

    elems: list[str] = []

    # Legend at top right
    lx = ml
    ly = 92
    for key in series:
        col = _color_for(key)
        lbl = _label_for(key)
        elems.append(
            f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" '
            f'stroke="{col}" stroke-width="2.6" stroke-linecap="round"/>'
        )
        elems.append(f'  <circle cx="{lx + 9}" cy="{ly - 4}" r="3.5" fill="{col}"/>')
        elems.append(
            f'  <text x="{lx + 24}" y="{ly}" font-family="{FONT_SANS}" '
            f'font-size="11.5" fill="{INK_PRIMARY}">{escape(lbl)}</text>'
        )
        lx += 36 + len(lbl) * 6.8

    # Horizontal grid + y ticks
    for tick in ticks:
        py = y_to_px(tick)
        elems.append(
            f'  <line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" '
            f'stroke="{GRID_STROKE}" stroke-width="1"/>'
        )
        elems.append(
            f'  <text x="{ml - 10}" y="{py + 4:.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="10.5" fill="{INK_SECONDARY}">'
            f"{escape(_fmt_tick(tick))}</text>"
        )

    # Axes
    elems.append(
        f'  <line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" '
        f'stroke="{AXIS_STROKE}" stroke-width="1.2"/>'
    )
    elems.append(
        f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" '
        f'stroke="{AXIS_STROKE}" stroke-width="1.2"/>'
    )

    # X ticks
    for x_val in all_x:
        px = x_positions[x_val]
        elems.append(
            f'  <line x1="{px:.1f}" y1="{mt + ph}" x2="{px:.1f}" y2="{mt + ph + 5}" '
            f'stroke="{AXIS_STROKE}" stroke-width="1"/>'
        )
        elems.append(
            f'  <text x="{px:.1f}" y="{mt + ph + 20}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="10.5" fill="{INK_SECONDARY}">'
            f"{int(x_val) if float(x_val).is_integer() else x_val}</text>"
        )

    # Axis titles
    elems.append(
        f'  <text x="{ml + pw / 2:.1f}" y="{height - 22}" text-anchor="middle" '
        f'font-family="{FONT_SANS}" font-size="12" fill="{INK_SECONDARY}">'
        f"{escape(x_label)}</text>"
    )
    elems.append(
        f'  <text x="26" y="{mt + ph / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 26 {mt + ph / 2:.1f})" font-family="{FONT_SANS}" '
        f'font-size="12" fill="{INK_SECONDARY}">{escape(y_label)}</text>'
    )

    # Lines and points (with simple vertical anti-overlap for point value labels)
    placed_labels: list[tuple[float, float]] = []
    for key, pts in series.items():
        if not pts:
            continue
        col = _color_for(key)
        ordered = sorted(pts, key=lambda p: p[0])
        path_pts = " ".join(
            f"{x_positions[x]:.1f},{y_to_px(y):.1f}" for x, y in ordered
        )
        if len(ordered) > 1:
            elems.append(
                f'  <polyline fill="none" stroke="{col}" stroke-width="2.5" '
                f'stroke-linejoin="round" stroke-linecap="round" points="{path_pts}"/>'
            )
        for x, y in ordered:
            px, py = x_positions[x], y_to_px(y)
            elems.append(
                f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{CANVAS_BG}" '
                f'stroke="{col}" stroke-width="2.2"/>'
            )
            label_y = py - 9.0
            for prev_x, prev_y in placed_labels:
                if abs(prev_x - px) < 28.0 and abs(prev_y - label_y) < 12.0:
                    label_y = py + 15.0
                    break
            placed_labels.append((px, label_y))
            elems.append(
                f'  <text x="{px:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="9.5" fill="{col}">'
                f"{_fmt_tick(y)}</text>"
            )

    return _svg_wrapper(width, height, title, subtitle, "\n".join(elems))


def render_horizontal_bar_chart_svg(
    *,
    title: str,
    subtitle: str,
    x_label: str,
    bars: Sequence[tuple[str, float, str]],
    baseline_x: float | None = None,
    baseline_label: str = "100% Baseline (MLX-LM)",
    value_suffix: str = "",
    width: int = 880,
) -> str:
    """
    Renders a clean horizontal bar chart with an optional vertical baseline reference.

    Args:
        title: Chart title.
        subtitle: Subtitle clarifying units and direction.
        x_label: X-axis caption.
        bars: Sequence of ``(label, value, color_hex)`` tuples.
        baseline_x: Optional vertical reference line value (e.g. ``1.0`` or ``100.0``).
        baseline_label: Caption for the vertical baseline line.
        value_suffix: Suffix appended to value labels (e.g. ``"%"`` or ``"x"``).
        width: Canvas width in pixels.

    Returns:
        Standalone SVG XML string.
    """
    row_h = 34
    mt, mb = 104, 64
    ml, mr = 250, 84
    height = max(280, mt + mb + len(bars) * row_h + 16)
    pw = width - ml - mr
    ph = height - mt - mb

    max_v = max([v for _, v, _ in bars] + ([baseline_x] if baseline_x else [1.0])) * 1.15
    ticks = _nice_ticks(max_v, count=5)
    x_top = ticks[-1] if ticks[-1] > 0 else 1.0

    def x_to_px(v: float) -> float:
        return ml + (max(0.0, v) / x_top) * pw

    elems: list[str] = []
    for tick in ticks:
        px = x_to_px(tick)
        elems.append(
            f'  <line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" '
            f'stroke="{GRID_STROKE}" stroke-width="1"/>'
        )
        elems.append(
            f'  <text x="{px:.1f}" y="{mt + ph + 18}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="10.5" fill="{INK_SECONDARY}">'
            f"{escape(_fmt_tick(tick))}{escape(value_suffix)}</text>"
        )

    elems.append(
        f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" '
        f'stroke="{AXIS_STROKE}" stroke-width="1.2"/>'
    )
    elems.append(
        f'  <line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" '
        f'stroke="{AXIS_STROKE}" stroke-width="1.2"/>'
    )

    for idx, (label, val, color) in enumerate(bars):
        cy = mt + 10 + idx * row_h
        bar_h = 20
        bw = max(2.0, x_to_px(val) - ml)
        short_label = label if len(label) <= 34 else label[:31] + "..."
        elems.append(
            f'  <text x="{ml - 10}" y="{cy + 14}" text-anchor="end" '
            f'font-family="{FONT_SANS}" font-size="11.5" fill="{INK_PRIMARY}">'
            f"{escape(short_label)}</text>"
        )
        elems.append(
            f'  <rect x="{ml}" y="{cy}" width="{bw:.1f}" height="{bar_h}" '
            f'rx="4" fill="{color}" fill-opacity="0.88"/>'
        )
        elems.append(
            f'  <text x="{ml + bw + 8:.1f}" y="{cy + 14}" '
            f'font-family="{FONT_MONO}" font-size="10.5" fill="{INK_PRIMARY}">'
            f"{val:.2f}{escape(value_suffix)}</text>"
        )

    if baseline_x is not None:
        bx = x_to_px(baseline_x)
        elems.append(
            f'  <line x1="{bx:.1f}" y1="{mt - 8}" x2="{bx:.1f}" y2="{mt + ph}" '
            f'stroke="{BASELINE_STROKE}" stroke-width="1.6" stroke-dasharray="5,4"/>'
        )
        elems.append(
            f'  <text x="{bx:.1f}" y="{mt - 14}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="10.5" fill="{BASELINE_STROKE}">'
            f"{escape(baseline_label)}</text>"
        )

    elems.append(
        f'  <text x="{ml + pw / 2:.1f}" y="{height - 20}" text-anchor="middle" '
        f'font-family="{FONT_SANS}" font-size="12" fill="{INK_SECONDARY}">'
        f"{escape(x_label)}</text>"
    )

    return _svg_wrapper(width, height, title, subtitle, "\n".join(elems))


def save_svg_and_png(svg_text: str, charts_dir: Path, stem: str) -> dict[str, Path]:
    """
    Saves an SVG chart and exports a 2x crisp PNG via ``rsvg-convert`` when installed.

    Args:
        svg_text: Standalone SVG XML content.
        charts_dir: Output ``charts/`` directory.
        stem: Filename stem without extension (e.g. ``"decode_throughput"``).

    Returns:
        Dictionary containing ``"svg"`` and (if exported) ``"png"`` paths.
    """
    charts_dir.mkdir(parents=True, exist_ok=True)
    svg_path = charts_dir / f"{stem}.svg"
    png_path = charts_dir / f"{stem}.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    out: dict[str, Path] = {"svg": svg_path}

    rsvg = shutil.which("rsvg-convert")
    if rsvg is None:
        for candidate in ("/opt/homebrew/bin/rsvg-convert", "/usr/local/bin/rsvg-convert"):
            if Path(candidate).exists():
                rsvg = candidate
                break
    if rsvg:
        try:
            completed = subprocess.run(
                [rsvg, "-z", "2", str(svg_path), "-o", str(png_path)],
                capture_output=True,
                timeout=15,
            )
            if completed.returncode == 0 and png_path.exists():
                out["png"] = png_path
        except Exception:
            pass
    return out


def generate_all_charts(
    charts_dir: Path,
    summary: dict[str, Any],
) -> dict[str, dict[str, Path]]:
    """
    Generates all applicable SVG + PNG charts strictly from measured benchmark data.

    Produces up to 8 charts:
    - ``prefill_throughput``
    - ``decode_throughput``
    - ``ttft``
    - ``tpot``
    - ``peak_memory``
    - ``kv_cache_memory``
    - ``kernel_speedup``
    - ``relative_performance``

    Args:
        charts_dir: Target ``charts/`` directory.
        summary: Aggregated benchmark summary dictionary.

    Returns:
        Mapping from chart name to ``{"svg": Path, "png": Path}``.
    """
    generated: dict[str, dict[str, Path]] = {}
    model_name = (summary.get("model") or {}).get("model_id") or "Model"

    inf = summary.get("inference_controlled") or summary.get("inference_native_e2e")
    if inf and inf.get("cases"):
        cases = inf["cases"]
        # Filter to constant output length if multiple output lengths exist for clean x-axis.
        output_lens = sorted({int(round(c["output_tokens_median"])) for c in cases})
        primary_out = 128 if 128 in output_lens else output_lens[0]
        line_cases = [
            c for c in cases if int(round(c["output_tokens_median"])) == primary_out
        ] or cases

        def build_series(extractor: Any) -> dict[str, list[tuple[float, float]]]:
            out: dict[str, list[tuple[float, float]]] = {}
            for c in line_cases:
                val = extractor(c)
                if val is not None:
                    out.setdefault(c["engine"], []).append(
                        (float(c["input_tokens"]), float(val))
                    )
            return out

        for stem, title, y_label, extractor in (
            (
                "prefill_throughput",
                "Prefill Throughput vs Input Length",
                "Throughput (tokens/s)",
                lambda c: (c.get("prefill_throughput_tok_s") or {}).get("median"),
            ),
            (
                "decode_throughput",
                "Decode Throughput vs Input Length",
                "Throughput (tokens/s)",
                lambda c: (c.get("decode_throughput_tok_s") or {}).get("median"),
            ),
            (
                "ttft",
                "Time to First Token (TTFT) vs Input Length",
                "TTFT (ms, lower is better)",
                lambda c: (c.get("ttft_ms") or {}).get("median_ms"),
            ),
            (
                "tpot",
                "Time Per Output Token (TPOT) vs Input Length",
                "TPOT (ms/token, lower is better)",
                lambda c: (c.get("tpot_ms") or {}).get("median_ms"),
            ),
            (
                "peak_memory",
                "Peak MLX Active Memory vs Input Length",
                "Peak Memory (MB, lower is better)",
                lambda c: (c.get("memory") or {}).get("peak_memory_mb"),
            ),
        ):
            series = build_series(extractor)
            if series:
                svg = render_line_chart_svg(
                    title=title,
                    subtitle=f"{model_name} · Output={primary_out} tokens · Controlled median",
                    x_label="Input Prompt Length (tokens)",
                    y_label=y_label,
                    series=series,
                )
                generated[stem] = save_svg_and_png(svg, charts_dir, stem)

        # Relative Performance bar chart (100% MLX-LM baseline line)
        rel_rows = compute_relative_metrics(cases, baseline_engine="mlx-lm")
        if rel_rows:
            bars: list[tuple[str, float, str]] = []
            for r in rel_rows:
                eng = r["engine"]
                col = _color_for(eng)
                tag = f"{_label_for(eng)} (in={r['input_tokens']})"
                if r["prefill_rel_pct"] is not None:
                    bars.append((f"{tag} · Prefill", float(r["prefill_rel_pct"]), col))
                if r["decode_rel_pct"] is not None:
                    bars.append((f"{tag} · Decode", float(r["decode_rel_pct"]), col))
            if bars:
                svg = render_horizontal_bar_chart_svg(
                    title="Relative Throughput vs MLX-LM Baseline (100%)",
                    subtitle=f"{model_name} · Kestrel / MLX-LM × 100% (higher is better)",
                    x_label="Relative Throughput (% of MLX-LM)",
                    bars=bars[:16],
                    baseline_x=100.0,
                    baseline_label="100% MLX-LM Baseline",
                    value_suffix="%",
                )
                generated["relative_performance"] = save_svg_and_png(
                    svg, charts_dir, "relative_performance"
                )

    # KV Cache Memory chart
    kv = summary.get("kv_cache")
    if kv and kv.get("context_growth"):
        kv_series: dict[str, list[tuple[float, float]]] = {}
        for row in kv["context_growth"]:
            alloc = row.get("kv_allocated_mb_model")
            if alloc is not None:
                kv_series.setdefault(row["cache_backend"], []).append(
                    (float(row["context_length"]), float(alloc))
                )
        if kv_series:
            svg = render_line_chart_svg(
                title="KV Cache Allocated Memory vs Context Length",
                subtitle="Model-scaled allocated KV storage across all layers (BF16)",
                x_label="Context Length (tokens)",
                y_label="KV Allocated Memory (MB)",
                series=kv_series,
            )
            generated["kv_cache_memory"] = save_svg_and_png(
                svg, charts_dir, "kv_cache_memory"
            )

    # Kernel Speedup chart: pick the largest/most representative shape per (operator, phase)
    # so all 11 operator families appear clearly without truncation.
    kernel = summary.get("kernel")
    if kernel and kernel.get("results"):
        picked: dict[tuple[str, str], dict[str, Any]] = {}
        for item in kernel["results"]:
            if item.get("speedup") is None:
                continue
            key = (str(item["operator"]), str(item["phase"]))
            # Keep the last (largest seq/batch) shape for each (operator, phase)
            picked[key] = item
        bars = []
        for (op, phase), item in picked.items():
            sp = float(item["speedup"])
            short_op = op.replace("Quantized Linear ", "QuantLin ").replace(
                "Flash Attention (Paged MMA)", "FlashAttn MMA"
            ).replace("Attention (Decode Custom)", "DecodeAttn")
            label = f"{short_op} ({phase})"
            col = "#5C8A6D" if sp >= 1.0 else "#C96848"
            bars.append((label, sp, col))
        if bars:
            svg = render_horizontal_bar_chart_svg(
                title="Kernel Speedup: Kestrel vs MLX Native (1.0x = Parity)",
                subtitle="MLX median μs / Kestrel median μs (>1.0x = Kestrel faster · largest shape per op/phase)",
                x_label="Speedup Factor (×)",
                bars=bars[:22],
                baseline_x=1.0,
                baseline_label="1.0x MLX Parity",
                value_suffix="x",
            )
            generated["kernel_speedup"] = save_svg_and_png(
                svg, charts_dir, "kernel_speedup"
            )

    return generated
