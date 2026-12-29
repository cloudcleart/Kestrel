"""Measure exclusive scheduler phases on the direct M3 burst trace.

Run with HF_HUB_OFFLINE=1 pdm run python -m benchmarks.scheduler_profile
--mode model --waves 6. This single-thread driver patches call boundaries only
during the timed waves. Wall time includes device waits. Thread CPU excludes
MLX worker threads. No extra synchronization is introduced.
Use --fixed-page-backend rust to alternate schedulers with identical KV management.
"""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import gc
from itertools import permutations
import json
from pathlib import Path
import random
import statistics
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

import mlx.core as mx

from benchmarks import rust_runtime_bench as bench
from tiny_llm.serving import SamplingParams
from tiny_llm.serving import engine as serving


class _Timers:
    """Charge nested work to the innermost active phase exactly once."""

    def __init__(self):
        """Initialize counters for a single engine run."""
        self.wall = Counter()
        self.cpu = Counter()
        self.calls = Counter()
        self.current = None

    def wrap(self, phase, function):
        """Measure one function, removing its inclusive time from its parent.

        Args:
            phase: Name of the exclusive cost bucket.
            function: Bound or unbound callable being measured.

        Returns:
            A wrapper forwarding the original arguments and result.
        """

        def timed(*args, **kwargs):
            """Track a nested invocation on the scheduler thread."""
            parent = self.current
            self.current = phase
            start = perf_counter_ns()
            cpu_start = thread_time_ns()
            try:
                return function(*args, **kwargs)
            finally:
                cpu = thread_time_ns() - cpu_start
                wall = perf_counter_ns() - start
                self.current = parent
                self.calls[phase] += 1
                self.wall[phase] += wall
                self.cpu[phase] += cpu
                if parent is not None:
                    self.wall[parent] -= wall
                    self.cpu[parent] -= cpu

        return timed

    def summary(self):
        """Return exclusive milliseconds per scheduler tick and share of each clock."""
        steps = self.calls["slots_dispatch"]
        wall, cpu = self.wall.total(), self.cpu.total()
        return {
            "steps": steps,
            "wall_ms_per_step": wall / steps / 1e6,
            "cpu_ms_per_step": cpu / steps / 1e6,
            "phases": {
                phase: {
                    "calls": self.calls[phase],
                    "wall_ms": ns / steps / 1e6,
                    "wall_pct": 100 * ns / wall,
                    "cpu_ms": self.cpu[phase] / steps / 1e6,
                    "cpu_pct": 100 * self.cpu[phase] / cpu,
                }
                for phase, ns in self.wall.items()
            },
        }


@contextmanager
def _instrument(engine):
    """Instrument submit_tokens and step, separating nested CPU and MLX work.

    Args:
        engine: Unified-page engine with asynchronous decode enabled.

    Yields:
        Exclusive counters for the measured waves.
    """
    timers = _Timers()
    pages = engine.model.page_coordinator
    targets = [
        (engine, "submit_tokens", "admission"),
        (engine, "step", "slots_dispatch"),
        (engine, "_plan_decode_locked", "decode_plan"),
        (serving._ActiveRequest, "__init__", "admission"),
        (engine, "_make_detokenizer", "detokenizer"),
        (engine.prefix_cache, "attach", "prefix_lookup"),
        (engine.prefix_cache, "publish", "pages"),
        (pages, "run", "pages"),
        (pages, "submit_async", "pages"),
        (engine.model, "_forward", "forward_sampling"),
        (serving, "_unpack_sampled_ids", "forward_sampling"),
        (mx, "async_eval", "forward_sampling"),
        (mx, "eval", "eval"),
        (engine, "_complete_in_flight_locked", "completion"),
        (serving._ActiveRequest, "_consume_token", "completion"),
        (pages, "_unpin_pages", "unpin_reclaim"),
    ]
    build = serving._build_sampler_transform

    def sampler(*args, **kwargs):
        """Time the lazy sampling closure inside each page transaction."""
        active, greedy, draw = build(*args, **kwargs)
        return active, greedy, timers.wrap("forward_sampling", draw)

    with ExitStack() as stack:
        stack.enter_context(patch.object(serving, "_build_sampler_transform", sampler))
        for obj, name, phase in targets:
            stack.enter_context(
                patch.object(obj, name, timers.wrap(phase, getattr(obj, name)))
            )
        yield timers


def _profile(engine, trace, args):
    """Warm up and profile one backend with the same queue as the M3 matrix.

    Args:
        engine: Fresh engine for one page backend.
        trace: Deterministic warmup and measured bursts.
        args: Parsed benchmark options.

    Returns:
        Exclusive timing summary and token IDs with finish reasons.

    Raises:
        RuntimeError: A required phase was missed or page references leaked.
    """
    params = SamplingParams(max_tokens=args.tokens)
    backend = engine.page_backend
    with engine:
        for burst in trace[: args.warmup]:
            bench._burst(engine, None, backend, burst, params)
        gc.collect()
        with _instrument(engine) as timers:
            rows = [
                bench._burst(engine, None, backend, burst, params)
                for burst in trace[args.warmup :]
            ]
        requests = sum(len(row["latency"]) for row in rows)
        if (
            timers.calls["detokenizer"] != requests
            or timers.calls["prefix_lookup"] != requests
            or not timers.calls["eval"]
            or not timers.calls["unpin_reclaim"]
        ):
            raise RuntimeError(f"Missing scheduler phases: {timers.calls}")
    if bench._pages(engine)["cached_pages"]:
        raise RuntimeError("Engine retained cached pages")
    latency = sorted(ms for row in rows for ms in row["latency"])
    result = dict(
        backend=backend,
        scheduler_backend=engine.scheduler_backend,
        requests=requests,
        tokens_per_sec=sum(row["tokens"] for row in rows)
        * 1e9
        / sum(row["wall"] for row in rows),
        queue_inclusive_p99_ms=bench.percentile(latency, 99),
        p99_confidence=bench.tail_confidence(requests, 99),
        **timers.summary(),
    )
    return result, [r["output"] for r in rows]


def _paired_compare(weights, tokenizer, size, trace, args):
    """Run wave-level balanced A/B/C permutations with an identical Python control."""
    params = SamplingParams(max_tokens=args.tokens)
    pages = args.fixed_page_backend or "rust"
    labels = {"A": "python", "B": "rust", "C": "python"}
    perms = list(permutations(labels))
    rng = random.Random(401)
    orders = []
    while len(orders) < args.waves:
        rng.shuffle(perms)
        orders.extend(perms)
    waves = []
    with ExitStack() as stack:
        engines = {
            key: stack.enter_context(
                bench._engine(weights, tokenizer, size, pages, scheduler_backend=sched)
            )
            for key, sched in labels.items()
        }
        for idx, burst in enumerate(trace):
            wave_idx = idx - args.warmup
            order = orders[wave_idx] if wave_idx >= 0 else tuple(labels)
            ref = None
            row_data = {}
            for key in order:
                engine = engines[key]
                row = bench._burst(engine, None, pages, burst, params)
                sig = (row.pop("output"), bench._pages(engine))
                if ref is not None and ref != sig:
                    raise RuntimeError(f"Output or page mismatch at wave {wave_idx}")
                ref = sig
                row_data[key] = row
            if wave_idx == -1:
                gc.collect()
            if wave_idx >= 0:
                waves.append({"wave": wave_idx, "order": list(order), "rows": row_data})

    summary = {}
    for key, sched in labels.items():
        walls = [w["rows"][key]["wall"] / 1e6 for w in waves]
        cpus = [w["rows"][key]["cpu"] / 1e6 for w in waves]
        toks = sum(w["rows"][key]["tokens"] for w in waves)
        summary[key] = {
            "scheduler_backend": sched,
            "mean_wall_ms": statistics.mean(walls),
            "median_wall_ms": statistics.median(walls),
            "stdev_wall_ms": statistics.stdev(walls) if len(walls) > 1 else 0.0,
            "mean_cpu_ms": statistics.mean(cpus),
            "median_cpu_ms": statistics.median(cpus),
            "tokens_per_sec": toks / (sum(walls) / 1000.0),
        }
    diffs = {}
    for left, right in (("B", "A"), ("B", "C"), ("C", "A")):
        delta = [
            (w["rows"][left]["wall"] - w["rows"][right]["wall"]) / 1e6 for w in waves
        ]
        diffs[f"{left}_minus_{right}"] = {
            "mean_ms": statistics.mean(delta),
            "median_ms": statistics.median(delta),
            "stdev_ms": statistics.stdev(delta) if len(delta) > 1 else 0.0,
            "left_faster_waves": sum(d < 0 for d in delta),
            "total_waves": len(delta),
        }
    return {"page_backend": pages, "summary": summary, "paired_diffs": diffs}


def main():
    """Alternate backend order across rounds and export the per-run profiles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "model"), default="synthetic")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-MLX-4bit")
    parser.add_argument("--waves", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--fixed-page-backend",
        choices=("python", "rust"),
        help="compare schedulers with the specified page manager held constant",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="run balanced wave-level A(python)/B(rust)/C(python) permutations",
    )
    args = parser.parse_args()
    if min(args.rounds, args.waves, args.warmup) < 1 or args.tokens < 2:
        parser.error("Use positive rounds, waves and warmup, and at least two tokens")
    weights, tokenizer, size, revision = bench._weights(args)
    trace = list(bench._trace(args, tokenizer, size))
    if args.paired:
        paired = _paired_compare(weights, tokenizer, size, trace, args)
        report = json.dumps(
            dict(
                mode=args.mode,
                revision=revision,
                waves=args.waves,
                warmup=args.warmup,
                tokens=args.tokens,
                **paired,
            ),
            indent=2,
        )
        if args.json:
            args.json.write_text(report + "\n")
        else:
            print(report)
        return
    runs = []
    expected = None
    for index in range(args.rounds):
        order = ("rust", "python") if index % 2 else ("python", "rust")
        for backend in order:
            pages = args.fixed_page_backend or backend
            scheduler = backend if args.fixed_page_backend else "python"
            engine = bench._engine(
                weights, tokenizer, size, pages, scheduler_backend=scheduler
            )
            run, output = _profile(engine, trace, args)
            if expected is not None and expected != output:
                raise RuntimeError("Different tokens or finish reasons across runs")
            expected = output
            runs.append(run)
            print(
                f"pages={pages} scheduler={scheduler} {run['steps']} steps: {run['wall_ms_per_step']:.4f} ms wall, "
                f"{run['cpu_ms_per_step']:.4f} ms thread CPU per step",
                flush=True,
            )
            del engine
    report = json.dumps(
        dict(
            mode=args.mode,
            revision=revision,
            waves=args.waves,
            warmup=args.warmup,
            tokens=args.tokens,
            runs=runs,
        ),
        indent=2,
    )
    if args.json:
        args.json.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
