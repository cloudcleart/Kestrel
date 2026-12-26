"""Measure reused KV storage and alternative growth policies outside inference."""

import argparse
import json
from statistics import median
from time import perf_counter

import mlx.core as mx

from tiny_llm.runtime.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool


def chunk(size):
    """Build a Qwen3-0.6B layer's BF16 KV input outside the timed region."""
    x = mx.ones((1, 8, size, 128), dtype=mx.bfloat16)
    mx.eval(x)
    return x


def trial(prompt, extra, policy):
    """Time prefill and decode writes, including storage initialization."""
    pool = TinyKvPagedPool()
    warm = chunk(512)
    one = chunk(1)
    if policy.startswith("reuse"):
        previous = TinyKvPagedCache(pool)
        previous.update_and_fetch_paged(warm, warm)
        previous.materialize()
        previous.release()
    cache = TinyKvPagedCache(pool)
    if policy in ("reuse-budget", "static"):
        cache.prefill_token_budget = prompt.shape[2] + extra
    growths = pool.storage_growths
    copied = pool.copied_bytes_on_growth
    mx.synchronize()
    mx.reset_peak_memory()
    initial = mx.get_active_memory()
    start = perf_counter()
    cache.update_and_fetch_paged(prompt, prompt)
    cache.materialize()
    prefill = perf_counter()
    for _ in range(extra):
        if cache.offset == pool.capacity * pool.page_size and policy in (
            "step",
            "quarter",
        ):
            increment = 4 if policy == "step" else (pool.capacity + 3) // 4
            pool._ensure_page_storage(one, one, minimum_pages=pool.capacity + increment)
        cache.update_and_fetch_paged(one, one)
        cache.materialize()
    end = perf_counter()
    peak = mx.get_peak_memory()
    if cache.offset != prompt.shape[2] + extra:
        raise RuntimeError("Unexpected final position")
    result = dict(
        prefill_ms=(prefill - start) * 1000,
        decode_ms=(end - prefill) * 1000,
        total_ms=(end - start) * 1000,
        growths=pool.storage_growths - growths,
        copied_mib=(pool.copied_bytes_on_growth - copied) / 2**20,
        pages=pool.capacity,
        unused_pct=100 * (1 - cache.offset / (pool.capacity * pool.page_size)),
        peak_delta_mib=(peak - initial) / 2**20,
    )
    cache.release()
    if pool.used_page_ids:
        raise RuntimeError("Leaked pages")
    return result


def run_model():
    """Replay a longer request after releasing a 512-token request."""
    from benchmarks.paged_decode import (
        SyntheticCase,
        build_synthetic_bundle,
        create_adapter,
        measure,
    )

    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    try:
        bundle = build_synthetic_bundle(
            [SyntheticCase(n, 128) for n in (2047, 2048, 2049, 4096)],
            vocab_size=adapter.vocab_size,
            excluded_token_ids=adapter.special_token_ids,
            tokenizer_id=adapter.model_id,
            seed=42,
        )
        for sample in bundle.samples:
            prompt = sample.prompt_token_ids
            adapter.reset_cache([], reset_pools=True)
            measure(adapter, prompt[:512], 2)
            tokens, rows = measure(adapter, prompt, 7)
            print(
                json.dumps(dict(length=len(prompt), tokens=tokens, steps=rows)),
                flush=True,
            )
    finally:
        adapter.cleanup()


def main():
    """Rotate the policy order and report per-layer medians."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--extra", type=int, default=129)
    parser.add_argument(
        "--model", action="store_true", help="run the fixed full-model replay"
    )
    args = parser.parse_args()
    if args.model:
        run_model()
        return
    if args.repeats < 1 or args.extra < 1:
        parser.error("repeats and extra must be positive")
    trial(chunk(128), 2, "dynamic")
    for length in (2047, 2048, 2049, 4096):
        prompt = chunk(length)
        policies = ["reuse", "reuse-budget", "dynamic", "static", "step", "quarter"]
        samples = {name: [] for name in policies}
        for _ in range(args.repeats):
            for name in policies:
                samples[name].append(trial(prompt, args.extra, name))
            policies = policies[1:] + policies[:1]
        for name, rows in samples.items():
            metrics = {
                key: round(median(row[key] for row in rows), 3) for key in rows[0]
            }
            print(
                json.dumps(
                    dict(length=length, extra=args.extra, policy=name, **metrics)
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
