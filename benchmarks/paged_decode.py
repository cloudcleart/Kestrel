"""Offline diagnostics for page growth and long-context Qwen3 decode."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx

from benchmarks.adapters import create_adapter
from benchmarks.datasets import SyntheticCase, build_synthetic_bundle
from tiny_llm.models.qwen3 import paged_model
from tiny_llm.runtime import paged_kv_cache


def prepare(adapter, mode, pages, layout):
    """Prepare empty, preallocated or previously written pools outside timing."""
    pools = adapter._model.page_pools
    adapter.reset_cache([], reset_pools=True)
    if mode == "cold":
        return
    heads, dim, dtype = layout
    if mode == "reserved":
        # Allocate the same backing capacity as geometric growth, without
        # assigning any physical IDs or changing the live request's page order.
        capacity = max(4, 1 << (pages - 1).bit_length())
        for pool in pools:
            shape = (capacity, heads, pool.page_size, dim)
            pool._key_pages = mx.zeros(shape, dtype=dtype)
            pool._value_pages = mx.zeros(shape, dtype=dtype)
            mx.eval(pool._key_pages, pool._value_pages)
    else:
        cache = adapter.create_cache()
        try:
            for layer in cache:
                x = mx.zeros((1, heads, pages * layer.pool.page_size, dim), dtype=dtype)
                layer.update_and_fetch_paged(x, x)
                layer.materialize()
        finally:
            adapter.reset_cache(cache)
    mx.synchronize()


def counters(pools):
    """Return per-layer capacity and model-wide growth counters."""
    capacities = {pool.capacity for pool in pools}
    if len(capacities) != 1:
        raise RuntimeError("Unequal layer capacities")
    return (
        capacities.pop(),
        sum(pool.storage_growths for pool in pools),
        sum(pool.copied_bytes_on_growth for pool in pools),
    )


def measure(adapter, prompt, steps):
    """Record prefill and decode separately using the controlled adapter."""
    cache = adapter.create_cache()
    pools = adapter._model.page_pools
    rows, tokens = [], []
    try:
        for step in range(steps + 1):
            before, growths, copied = counters(pools)
            offset = len(prompt) + step - 1 if step else 0
            start = perf_counter_ns()
            if step:
                result = adapter.decode(tokens[-1], offset, cache)
            else:
                result = adapter.prefill(prompt, cache)
            elapsed = (perf_counter_ns() - start) / 1e6
            tokens.append(result.token_id)
            capacity, count, size = counters(pools)
            rows.append(
                dict(
                    step=step,
                    offset=offset,
                    ms=elapsed,
                    before=before,
                    capacity=capacity,
                    growths=count - growths,
                    copied_bytes=size - copied,
                )
            )
        if any(layer.offset != len(prompt) + steps for layer in cache):
            raise RuntimeError("Invalid cache offset")
        return tokens, rows
    finally:
        adapter.reset_cache(cache)
        if any(pool.used_page_ids for pool in pools):
            raise RuntimeError("Leaked KV pages")


def capture(calls, fn, *args, **kwargs):
    """Save one actual invocation for later isolated replay."""
    calls.append(partial(fn, *args, **kwargs))
    return fn(*args, **kwargs)


def replay(adapter, prompt, repeats):
    """Replay one decode step by operator family, outside throughput runs.

    Inputs are already materialized. Each group has one final device wait.
    Independent replays do not reproduce model dependencies or add up to ITL.
    """
    cache = adapter.create_cache()
    calls = defaultdict(list)
    try:
        token = adapter.prefill(prompt, cache).token_id
        # Cross the growth boundary before recording a steady-state step.
        token = adapter.decode(token, len(prompt), cache).token_id
        targets = [
            (paged_model, "paged_attention"),
            (paged_kv_cache, "paged_cache_update"),
            (mx, "quantized_matmul"),
        ]
        with ExitStack() as stack:
            for module, name in targets:
                stack.enter_context(
                    patch.object(
                        module,
                        name,
                        partial(capture, calls[name], getattr(module, name)),
                    )
                )
            adapter.decode(token, len(prompt) + 1, cache)
        # Dense SDPA is a compute reference only. Gather once, outside timing.
        for op, layer in zip(calls["paged_attention"], cache, strict=True):
            key, value = layer.gather_dense()
            mx.eval(key, value)
            calls["dense_sdpa"].append(
                partial(
                    mx.fast.scaled_dot_product_attention,
                    op.args[0],
                    key,
                    value,
                    scale=op.keywords["scale"],
                )
            )
        # The captured updates rewrite the same values to the same locations.
        # No subsequent generation uses this request.
        for name, group in calls.items():
            if not group:
                raise RuntimeError(f"No {name} calls captured")
            times = []
            for i in range(repeats + 2):
                start = perf_counter_ns()
                outputs = [fn() for fn in group]
                mx.async_eval(*outputs)
                submit = perf_counter_ns()
                mx.eval(*outputs)
                finish = perf_counter_ns()
                if i >= 2:
                    times.append(((submit - start) / 1e6, (finish - start) / 1e6))
            print(
                json.dumps(
                    dict(
                        length=len(prompt),
                        op=name,
                        calls=len(group),
                        submit_ms=median(t[0] for t in times),
                        elapsed_ms=median(t[1] for t in times),
                    )
                ),
                flush=True,
            )
    finally:
        adapter.reset_cache(cache, reset_pools=True)


def compare_dispatch(adapter, prompt, steps, repeats):
    """Alternate decode schedules over one prefilled, rewound KV prefix.

    The general schedule is selected by padding the table to 33 entries.
    Each arm uses the same Python wrapper and its own warmup. Time only
    decode calls, excluding rewind and the initial page allocation.
    """
    cache = adapter.create_cache()
    original = paged_kv_cache.TinyKvPagedCache.block_table
    expected = None
    try:
        initial = adapter.prefill(prompt, cache).token_id
        for rep in range(-1, repeats):
            for general in (True, False) if rep % 2 else (False, True):

                def table(layer, max_pages=None):
                    """Force the general path using legal, unused padding."""
                    return original(layer, 33 if general else max_pages)

                ids = [initial]
                with patch.object(
                    paged_kv_cache.TinyKvPagedCache, "block_table", table
                ):
                    start = perf_counter_ns()
                    for i in range(steps):
                        ids.append(
                            adapter.decode(ids[-1], len(prompt) + i, cache).token_id
                        )
                    elapsed = perf_counter_ns() - start
                if expected is not None and ids != expected:
                    raise RuntimeError(f"Token drift at length {len(prompt)}")
                expected = ids
                for layer in cache:
                    layer.rewind(steps)
                if rep >= 0:
                    print(
                        json.dumps(
                            dict(
                                length=len(prompt),
                                general=general,
                                rep=rep,
                                tok_s=steps * 1e9 / elapsed,
                            )
                        ),
                        flush=True,
                    )
    finally:
        adapter.reset_cache(cache, reset_pools=True)


def trace_first_decode(adapter, prompt, repeats, layout):
    """Separate graph submission from host waits at fixed pool capacity."""
    model = adapter._model
    expected = None
    for rep in range(repeats):
        for sync in (False, True) if rep % 2 == 0 else (True, False):
            page = model.page_pools[0].page_size
            prepare(adapter, "reserved", (len(prompt) + 2 + page - 1) // page, layout)
            cache = adapter.create_cache()
            try:
                tokens = mx.array([prompt], dtype=mx.int32)
                mx.eval(tokens)
                ids, timings = [], []
                for offset in (0, len(prompt), len(prompt) + 1):
                    start = perf_counter_ns()
                    logits = model(tokens, offset, cache, logits_to_keep=1)
                    tokens = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
                    mx.async_eval(tokens)
                    submit = perf_counter_ns()
                    if sync and not offset:
                        mx.synchronize()
                    ids.append(int(tokens.item()))
                    end = perf_counter_ns()
                    timings.append(
                        dict(
                            submit_ms=(submit - start) / 1e6,
                            wait_ms=(end - submit) / 1e6,
                        )
                    )
                if expected is not None and ids != expected:
                    raise RuntimeError("Different tokens after synchronization")
                expected = ids
                print(json.dumps(dict(rep=rep, sync=sync, steps=timings)), flush=True)
            finally:
                adapter.reset_cache(cache)


def compare_first_decode(adapter, prompt, steps, repeats):
    """Alternate cold requests with and without up-front KV storage."""
    pools = adapter._model.page_pools
    expected = None
    for rep in range(repeats):
        for native in (True, False):
            for reserve in (False, True) if rep % 2 == 0 else (True, False):
                adapter.reset_cache([], reset_pools=True)
                with ExitStack() as stack:
                    if not reserve:
                        stack.enter_context(
                            patch.object(
                                paged_kv_cache.TinyKvPagedPool,
                                "reserve_prefill",
                                lambda *args: None,
                            )
                        )
                    mx.reset_peak_memory()
                    if native:
                        result = adapter.generate(prompt, max_new_tokens=steps + 1)
                        ids = result.token_ids
                        trace = result.trace
                        times = [trace.prefill_forward_ns / 1e6]
                        times.extend(t / 1e6 for t in trace.decode_forward_ns)
                        total = (trace.request_end_ns - trace.request_start_ns) / 1e6
                    else:
                        ids, rows = measure(adapter, prompt, steps)
                        times = [row["ms"] for row in rows]
                        total = sum(times)
                if len(ids) != steps + 1 or (expected is not None and ids != expected):
                    raise RuntimeError("Different output tokens across requests")
                expected = ids
                if any(pool.used_page_ids for pool in pools):
                    raise RuntimeError("Leaked KV pages")
                capacity, growths, copied = counters(pools)
                print(
                    json.dumps(
                        dict(
                            mode="native" if native else "controlled",
                            rep=rep,
                            reserve=reserve,
                            length=len(prompt),
                            outputs=len(ids),
                            ttft_ms=times[0],
                            first_ms=times[1],
                            later_ms=median(times[2:]),
                            total_ms=total,
                            capacity=capacity,
                            growths=growths,
                            copied_mib=copied / 2**20,
                            peak_mib=mx.get_peak_memory() / 2**20,
                        )
                    ),
                    flush=True,
                )


def main():
    """Rotate pool conditions and compare identical token histories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=3)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true")
    modes.add_argument("--compare-dispatch", action="store_true")
    modes.add_argument("--compare-first-decode", action="store_true")
    modes.add_argument("--trace-first-decode", action="store_true")
    args = parser.parse_args()
    if args.steps < 2 or args.repeats < 1:
        parser.error("Need at least two decode steps and one repeat")
    if args.compare_dispatch and args.steps > 128:
        parser.error("Keep the decode window within 128 positions")
    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    try:
        lengths = (128, 512, 2048) if args.replay else (2047, 2048, 2049)
        if args.compare_first_decode or args.trace_first_decode:
            lengths = (2048,)
        if args.compare_dispatch:
            lengths = (512, 1024, 2048, 3968)
        bundle = build_synthetic_bundle(
            [SyntheticCase(n, 128) for n in lengths],
            vocab_size=adapter.vocab_size,
            excluded_token_ids=adapter.special_token_ids,
            tokenizer_id=adapter.model_id,
            seed=42,
        )
        pool = adapter._model.page_pools[0]
        measure(adapter, bundle.samples[0].prompt_token_ids[:128], 2)
        h, page, d = pool.key_pages.shape[1:]
        layout = h, d, pool.key_pages.dtype
        modes = ["cold", "reserved", "reused"]
        for sample in bundle.samples:
            prompt = sample.prompt_token_ids
            if args.trace_first_decode:
                trace_first_decode(adapter, prompt, args.repeats, layout)
                continue
            if args.compare_first_decode:
                compare_first_decode(adapter, prompt, args.steps, args.repeats)
                continue
            if args.compare_dispatch:
                compare_dispatch(adapter, prompt, args.steps, args.repeats)
                continue
            if args.replay:
                replay(adapter, prompt, args.repeats)
                continue
            expected = None
            pages = (len(prompt) + args.steps + page - 1) // page
            for i in range(args.repeats):
                for mode in modes:
                    prepare(adapter, mode, pages, layout)
                    ids, rows = measure(adapter, prompt, args.steps)
                    if expected is not None and ids != expected:
                        raise RuntimeError(f"Token drift at {len(prompt)} in {mode}")
                    expected = ids
                    print(
                        json.dumps(
                            dict(length=len(prompt), mode=mode, rep=i, steps=rows)
                        ),
                        flush=True,
                    )
                modes = modes[1:] + modes[:1]
    finally:
        adapter.cleanup()


if __name__ == "__main__":
    main()
