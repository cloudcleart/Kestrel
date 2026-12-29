"""Replay bursts of four chat sessions against the real paged scheduler."""

import argparse
from collections import defaultdict
import json
from time import perf_counter_ns

import mlx.core as mx

from benchmarks.adapters import create_adapter
from benchmarks.metrics import percentile
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.serving import SamplingParams, ServingEngine


class _ObservedModel(Qwen3PagedModel):
    """Record actual prefill work independently of the index's contents."""

    def __call__(self, inputs, offset, cache, **kwargs):
        if not hasattr(cache[0], "kv_caches"):
            self.processed += inputs.shape[1]
        return super().__call__(inputs, offset, cache, **kwargs)

    processed = 0


def sessions(wave):
    """Two frequent sessions and three rotating pairs."""
    first = 2 + 2 * (wave % 3)
    return (0, 1, first, first + 1)


def prompt(tokenizer, session, turn):
    """Build a fixed history plus a variable follow-up for each session."""
    messages = [
        dict(
            role="user",
            content=f"项目 {session} 的性能记录如下。请先概括其中的问题。\n"
            + "\n".join(
                f"请求 {i} 的输入长度为 {128 * i}，生成了 32 个 token。"
                for i in range(1, 8)
            ),
        ),
        dict(
            role="assistant",
            content="这些请求输出长度相同，但输入长度不同，需要分别测量预填充和解码。",
        ),
        dict(
            role="user",
            content=f"第 {turn} 次评审，请列出五个具体的优化步骤，并解释每一步的原因。",
        ),
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def workload(tokenizer, waves):
    """Check page geometry so the capacity experiment remains interpretable."""
    blocks = {}
    for wave in range(waves):
        burst = []
        for session in sessions(wave):
            text = prompt(tokenizer, session, wave)
            ids = tokenizer.encode(text, add_special_tokens=False)
            block = tuple(ids[:128])
            if not 128 < len(ids) <= 248 or blocks.setdefault(session, block) != block:
                raise ValueError(
                    f"Expected one stable full page and a private tail, got {len(ids)} tokens"
                )
            if len(set(blocks.values())) != len(blocks):
                raise ValueError("Sessions unexpectedly share their first page")
            burst.append((session, text, len(ids)))
        yield burst


def setup(weights, tokenizer, budget, capacity=0, *, index_only=False):
    """Prepare identical weights and optional backing capacity, with no live pages."""
    model = _ObservedModel(weights, unified_pages=True)
    if capacity:
        cache = model.create_kv_cache()
        try:
            cache[0].prefill_token_budget = capacity * model.page_size
            model(mx.array([[1]]), 0, cache)
        finally:
            for c in cache:
                c.release()
    engine = ServingEngine(
        model,
        tokenizer,
        max_batch_size=4,
        max_seq_len=256,
        prefill_step=128,
        prefix_cache_pages=budget,
    )
    if index_only:
        # Reproduce the original eviction threshold without a production flag.
        engine.prefix_cache.pool_target = 0
    return engine


def burst(engine, requests, wave):
    """Measure queue-inclusive TTFT and completion at scheduler delivery."""
    model = engine.model
    pool = model.page_pools[0]
    index = engine.prefix_cache
    previous = set(index.pages.values()) if index else set()
    params = SamplingParams(max_tokens=9)
    rows = {}
    peak = evicted = active = 0
    for session, text, n in requests:
        start = perf_counter_ns()
        rid = engine.submit(text, params)
        rows[rid] = dict(session=session, n=n, start=start, tokens=[])
    while engine.has_pending_work():
        if engine._pending_prefill is None and engine._queue:
            current = rows[engine._queue[0].request_id]
            current["queue"] = (perf_counter_ns() - current["start"]) / 1e6
            model.processed = 0
        chunks = engine.step()
        delivered = perf_counter_ns()
        active = max(active, sum(r is not None for r in engine._decode_slots))
        peak = max(peak, len(pool.used_page_ids))
        if index:
            pages = set(index.pages.values())
            evicted += len(previous - pages)
            previous = pages
        for chunk in chunks:
            row = rows[chunk.request_id]
            elapsed = (delivered - row["start"]) / 1e6
            if not row["tokens"]:
                row["ttft"] = elapsed
                row["hit"] = row["n"] - model.processed
                if row["hit"] not in (0, 128):
                    raise RuntimeError("Unexpected prefill reuse")
            row["tokens"].append(chunk.token_id)
            if chunk.finish_reason:
                row["total"] = elapsed
    if any(len(row["tokens"]) != 9 or "total" not in row for row in rows.values()):
        raise RuntimeError("Expected nine output tokens per request")
    if len(pool.used_page_ids) != len(previous) or any(p.readers for p in previous):
        raise RuntimeError("Live requests after drain")
    return dict(
        wave=wave,
        rows=list(rows.values()),
        peak=peak,
        active=active,
        evictions=evicted,
        retained=len(previous),
        capacity=pool.capacity,
        pool_mib=sum(p.storage_nbytes for p in model.page_pools) / 2**20,
        cumulative_copy_mib=sum(p.copied_bytes_on_growth for p in model.page_pools)
        / 2**20,
    )


def summary(bursts):
    """Aggregate individual requests, not per-burst quantiles."""
    rows = [r for b in bursts for r in b["rows"]]

    # Use the elapsed time of each burst, not the sum of overlapping latencies.
    elapsed_ms = sum(
        max((r["start"] - b["rows"][0]["start"]) / 1e6 + r["total"] for r in b["rows"])
        for b in bursts
    )

    def rate(group):
        return round(100 * sum(r["hit"] > 0 for r in group) / len(group), 2)

    return dict(
        requests=len(rows),
        requests_per_s=round(len(rows) * 1000 / elapsed_ms, 3),
        hits=sum(r["hit"] > 0 for r in rows),
        hit_pct=rate(rows),
        frequent_pct=rate([r for r in rows if r["session"] < 2]),
        rotating_pct=rate([r for r in rows if r["session"] >= 2]),
        token_pct=round(
            100 * sum(r["hit"] for r in rows) / sum(r["n"] for r in rows), 2
        ),
        evictions=sum(b["evictions"] for b in bursts),
        peak_pages=max(b["peak"] for b in bursts),
        retained_pages=bursts[-1]["retained"],
        capacity=bursts[-1]["capacity"],
        pool_mib=bursts[-1]["pool_mib"],
        active=max(b["active"] for b in bursts),
        **{
            f"{key}_p{p}": round(percentile(sorted(r[key] for r in rows), p), 2)
            for key in ("queue", "ttft", "total")
            for p in (50, 95, 99)
        },
    )


def main():
    """Rotate execution order and check each generated sequence against control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waves", type=int, default=32)
    parser.add_argument(
        "--compare-reservation",
        action="store_true",
        help="replay the initial index-only and fixed preallocation experiment",
    )
    args = parser.parse_args()
    if args.waves < 1:
        parser.error("Expected positive --waves")
    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    engines = {}
    results = defaultdict(list)
    try:
        weights = adapter._model.mlx_model
        tokenizer = adapter.tokenizer
        prompts = list(workload(tokenizer, args.waves))
        with setup(weights, tokenizer, 0, 0) as warmup:
            burst(warmup, prompts[0], -1)
        engines["off"] = setup(weights, tokenizer, 0)
        if args.compare_reservation:
            engines["small"] = setup(weights, tokenizer, 4, index_only=True)
        engines["index_only"] = setup(weights, tokenizer, 8, index_only=True)
        if args.compare_reservation:
            engines["reserved"] = setup(weights, tokenizer, 8, 12, index_only=True)
        else:
            engines["planned"] = setup(weights, tokenizer, 8)
        names = list(engines)
        for i, requests in enumerate(prompts):
            for name in names[i % len(names) :] + names[: i % len(names)]:
                b = burst(engines[name], requests, i)
                results[name].append(b)
                print(json.dumps(dict(mode=name, **b)), flush=True)
            ref = [r["tokens"] for r in results["off"][-1]["rows"]]
            for name in names[1:]:
                if [r["tokens"] for r in results[name][-1]["rows"]] != ref:
                    raise RuntimeError(f"Token drift: wave {i}, mode {name}")
        for name, bursts in results.items():
            report = dict(mode=name, summary=summary(bursts))
            if len(bursts) > 3:
                report["after_first_cycle"] = summary(bursts[3:])
            print(json.dumps(report), flush=True)
    finally:
        for engine in engines.values():
            engine.close()
        adapter.cleanup()
    if any(p.used_page_ids for e in engines.values() for p in e.model.page_pools):
        raise RuntimeError("Leaked pages after close")


if __name__ == "__main__":
    main()
