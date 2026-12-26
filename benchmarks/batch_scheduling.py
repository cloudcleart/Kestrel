"""Benchmark mixed long/short chunked prefill, 1-step lookahead, and backpressure."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from statistics import median
from time import perf_counter, sleep

import mlx.core as mx

from benchmarks.adapters import create_adapter
from benchmarks.metrics import percentile
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.serving import SamplingParams, ServingEngine


def _mixed_prompts(tokenizer) -> list[tuple[str, str]]:
    """Build two short prompts and two long prompts with fixed arrival order."""
    short_a = "Summarize why chunked prefill helps interactive latency in two sentences."
    short_b = "List three benefits of continuous batching for LLM serving."
    long_body = " ".join(
        f"Log entry {i}: request latency stayed below budget during batch step {i}."
        for i in range(1, 36)
    )
    long_a = f"Review the following service log and summarize key trends:\n{long_body}\nSummary:"
    long_b = f"Audit the following inference trace for anomalies:\n{long_body}\nFindings:"
    # Interleave short requests with long requests to test head-of-line blocking.
    return [
        ("short", short_a),
        ("long", long_a),
        ("short", short_b),
        ("long", long_b),
    ]


def _run_mixed_case(
    weights,
    tokenizer,
    prompts: list[tuple[str, str]],
    *,
    prefill_step: int,
    prefetch: bool,
    tokens: int,
):
    model = Qwen3PagedModel(weights, unified_pages=True)
    with ServingEngine(
        model,
        tokenizer,
        max_batch_size=4,
        max_seq_len=1024,
        prefill_step=prefill_step,
        grouped_sampling=True,
        prefetch=prefetch,
    ) as engine:
        params = SamplingParams(max_tokens=tokens)
        start = perf_counter()
        records = {}
        for idx, (kind, text) in enumerate(prompts):
            submit_t = perf_counter()
            rid = engine.submit(text, params, request_id=f"r-{idx}")
            records[rid] = dict(kind=kind, submit=submit_t, times=[], text=[])
        while engine.has_pending_work():
            chunks = engine.step()
            now = perf_counter()
            for chunk in chunks:
                rec = records[chunk.request_id]
                rec["times"].append(now)
                rec["text"].append(chunk.delta_text)
        mx.synchronize()
        elapsed = perf_counter() - start
    stats = model.page_coordinator.page_stats()
    mx.clear_cache()
    if stats["active_pages"] or stats["pending_pages"] or stats["in_flight_refs"]:
        raise RuntimeError(f"Leaked pages after mixed run: {stats}")

    short_itls = []
    all_itls = []
    short_ttfts = []
    all_ttfts = []
    outputs = {}
    for rid, rec in records.items():
        ts = rec["times"]
        ttft = (ts[0] - rec["submit"]) * 1000
        itls = [(ts[i] - ts[i - 1]) * 1000 for i in range(1, len(ts))]
        all_ttfts.append(ttft)
        all_itls.extend(itls)
        if rec["kind"] == "short":
            short_ttfts.append(ttft)
            short_itls.extend(itls)
        outputs[rid] = "".join(rec["text"])

    return outputs, dict(
        prefill_step=prefill_step,
        prefetch=prefetch,
        requests_per_s=round(len(prompts) / elapsed, 3),
        ttft_p50_ms=round(percentile(sorted(all_ttfts), 50), 2),
        short_ttft_p50_ms=round(percentile(sorted(short_ttfts), 50), 2),
        itl_p99_ms=round(percentile(sorted(all_itls), 99), 2),
        short_itl_p99_ms=round(percentile(sorted(short_itls), 99), 2),
        total_ms=round(elapsed * 1000, 2),
    )


def _run_backpressure_case(
    weights,
    tokenizer,
    *,
    stream_window: int | None,
    prefetch: bool,
    tokens: int,
    slow_delay_ms: float,
):
    """Run 1 slow disconnecting client alongside 3 normal streaming clients."""
    model = Qwen3PagedModel(weights, unified_pages=True)
    with ServingEngine(
        model,
        tokenizer,
        max_batch_size=4,
        max_seq_len=512,
        prefill_step=128,
        grouped_sampling=True,
        prefetch=prefetch,
        stream_window=stream_window,
    ) as engine:
        params = SamplingParams(max_tokens=tokens)
        prompts = [
            "Explain backpressure in streaming servers.",
            "List four systems programming principles.",
            "Describe how paged KV caches reduce fragmentation.",
            "Explain continuous batching for autoregressive models.",
        ]
        normal_latencies = []
        wasted_steps = 0

        def run_client(idx: int) -> None:
            nonlocal wasted_steps
            req_id = f"bp-{idx}"
            t0 = perf_counter()
            for step_idx, _chunk in enumerate(
                engine.stream(prompts[idx], params, request_id=req_id), start=1
            ):
                if idx == 0:
                    # Slow reader blocks on chunk 1, then disconnects after chunk 1.
                    sleep(slow_delay_ms / 1000.0)
                    with engine._lock:
                        req = next(
                            (r for r in engine._decode_slots if r and r.request_id == req_id),
                            None,
                        )
                        if req is not None:
                            wasted_steps = req.computed_decode_steps
                    return
            normal_latencies.append((perf_counter() - t0) * 1000)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(run_client, i) for i in range(4)]
            for f in futs:
                f.result()
        mx.synchronize()

    stats = model.page_coordinator.page_stats()
    mx.clear_cache()
    if stats["active_pages"] or stats["pending_pages"] or stats["in_flight_refs"]:
        raise RuntimeError(f"Leaked pages after backpressure run: {stats}")
    return dict(
        stream_window=stream_window,
        prefetch=prefetch,
        normal_total_p50_ms=round(median(normal_latencies), 2),
        normal_total_max_ms=round(max(normal_latencies), 2),
        slow_wasted_decode_steps=wasted_steps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--slow-delay-ms", type=float, default=250.0)
    args = parser.parse_args()

    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    try:
        weights = adapter._model.mlx_model
        tokenizer = adapter.tokenizer
        prompts = _mixed_prompts(tokenizer)

        # Warmup once.
        _run_mixed_case(weights, tokenizer, prompts[:1], prefill_step=128, prefetch=False, tokens=4)

        configs = [
            (512, False),
            (128, False),
            (64, False),
            (128, True),
        ]
        references: dict[int, dict[str, str]] = {}
        mixed_rows = {cfg: [] for cfg in configs}
        for rep in range(args.repeats):
            order = configs[rep % len(configs) :] + configs[: rep % len(configs)]
            for prefill_step, prefetch in order:
                outputs, metrics = _run_mixed_case(
                    weights,
                    tokenizer,
                    prompts,
                    prefill_step=prefill_step,
                    prefetch=prefetch,
                    tokens=args.tokens,
                )
                ref = references.setdefault(prefill_step, outputs)
                if outputs != ref:
                    raise RuntimeError(
                        f"Output drift for prefill_step={prefill_step}, prefetch={prefetch}"
                    )
                mixed_rows[(prefill_step, prefetch)].append(metrics)
                print(json.dumps(dict(section="mixed", rep=rep, **metrics)), flush=True)

        for cfg, rows in mixed_rows.items():
            summary = {
                "section": "mixed_summary",
                "prefill_step": cfg[0],
                "prefetch": cfg[1],
                "requests_per_s": round(median(r["requests_per_s"] for r in rows), 3),
                "ttft_p50_ms": round(median(r["ttft_p50_ms"] for r in rows), 2),
                "short_ttft_p50_ms": round(median(r["short_ttft_p50_ms"] for r in rows), 2),
                "itl_p99_ms": round(median(r["itl_p99_ms"] for r in rows), 2),
                "short_itl_p99_ms": round(median(r["short_itl_p99_ms"] for r in rows), 2),
                "total_ms": round(median(r["total_ms"] for r in rows), 2),
            }
            print(json.dumps(summary), flush=True)

        bp_configs = [
            (None, False),
            (1, False),
            (2, True),
            (4, True),
        ]
        bp_rows = {cfg: [] for cfg in bp_configs}
        for rep in range(args.repeats):
            order = bp_configs[rep % len(bp_configs) :] + bp_configs[: rep % len(bp_configs)]
            for window, prefetch in order:
                metrics = _run_backpressure_case(
                    weights,
                    tokenizer,
                    stream_window=window,
                    prefetch=prefetch,
                    tokens=args.tokens,
                    slow_delay_ms=args.slow_delay_ms,
                )
                bp_rows[(window, prefetch)].append(metrics)
                print(json.dumps(dict(section="backpressure", rep=rep, **metrics)), flush=True)

        for cfg, rows in bp_rows.items():
            summary = {
                "section": "backpressure_summary",
                "stream_window": cfg[0],
                "prefetch": cfg[1],
                "normal_total_p50_ms": round(median(r["normal_total_p50_ms"] for r in rows), 2),
                "normal_total_max_ms": round(median(r["normal_total_max_ms"] for r in rows), 2),
                "slow_wasted_decode_steps": int(median(r["slow_wasted_decode_steps"] for r in rows)),
            }
            print(json.dumps(summary), flush=True)
    finally:
        adapter.cleanup()


if __name__ == "__main__":
    main()
