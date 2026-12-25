"""Benchmark token generation, KV metadata, row sampling, and batch serving offline."""

from __future__ import annotations

import argparse
import json
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from benchmarks.adapters import create_adapter
from benchmarks.datasets import SyntheticCase, build_synthetic_bundle
from tiny_llm.runtime.generate import stream_tokens
from tiny_llm.runtime.sampler import make_sampler
from tiny_llm.serving import SamplingParams, ServingEngine
from tiny_llm.serving.engine import _sample_next_tokens


def _rows(n, repeats):
    """Compare serialized and grouped greedy reads on identical device logits."""
    logits = mx.random.normal((n, 1, 151936)).astype(mx.bfloat16)
    tokens = mx.zeros((n, 1), dtype=mx.int32)
    samplers = [make_sampler()] * n
    mx.eval(logits, tokens)

    def serial():
        """Read each row separately with the same greedy rule."""
        return [int(fn(logits[i, 0]).item()) for i, fn in enumerate(samplers)]

    def grouped():
        """Run the serving sampling function without measuring a model."""
        return _sample_next_tokens(
            lambda *a, **kw: logits, tokens, [0] * n, [], samplers, grouped=True
        )

    expected = serial()
    timings = {"serial_us": [], "grouped_us": []}
    for rep in range(repeats + 3):
        for fn in (serial, grouped) if rep % 2 == 0 else (grouped, serial):
            start = perf_counter()
            result = fn()
            elapsed = perf_counter() - start
            if result != expected:
                raise RuntimeError("Grouped argmax changed a token")
            if rep >= 3:
                timings[fn.__name__ + "_us"].append(elapsed * 1e6)
    return {key: median(values) for key, values in timings.items()}


def _single(adapter, prompt, limit, prefetch):
    """Time host-visible tokens and check the final position of each layer."""
    tokens = mx.array(prompt, dtype=mx.int32)
    mx.eval(tokens)
    cache = adapter.create_cache()
    ids, times = [], []
    mx.synchronize()
    mx.reset_peak_memory()
    try:
        start = perf_counter()
        for token in stream_tokens(
            adapter._model,
            tokens,
            max_tokens=limit,
            eos_token_ids=set(),
            prefetch=prefetch,
            cache=cache,
        ):
            times.append(perf_counter())
            ids.append(token)
        mx.synchronize()
        if len(ids) != limit or any(
            layer.offset != len(prompt) + limit - 1 for layer in cache
        ):
            raise RuntimeError("Incorrect output length or KV offset")
        return ids, {
            "decode_tok_s": (limit - 1) / (times[-1] - times[0]),
            "ttft_ms": 1000 * (times[0] - start),
            "itl_p99_ms": float(np.percentile(np.diff(times) * 1000, 99)),
            "peak_mib": mx.get_peak_memory() / 2**20,
        }
    finally:
        adapter.reset_cache(cache, reset_pools=True)


def _batch(adapter, concurrency, limit, grouped):
    """Measure a simultaneous burst, including tokenization and queueing."""
    with ServingEngine(
        adapter._model,
        adapter.tokenizer,
        max_batch_size=concurrency,
        max_seq_len=512,
        prefill_step=8,
        grouped_sampling=grouped,
    ) as engine:
        mx.synchronize()
        start = perf_counter()
        arrivals = {
            engine.submit(
                f"List integers from 1 to 100, starting with {i}.",
                SamplingParams(max_tokens=limit),
            ): []
            for i in range(concurrency)
        }
        while engine.has_pending_work():
            chunks = engine.step()
            now = perf_counter()
            for chunk in chunks:
                if chunk.token_id is not None:
                    arrivals[chunk.request_id].append(now)
        mx.synchronize()
        elapsed = perf_counter() - start
    if any(pool.used_page_ids for pool in adapter._model.page_pools):
        raise RuntimeError("Batch leaked pages")
    if any(len(ts) < 2 for ts in arrivals.values()):
        raise RuntimeError("Too few tokens to measure ITL")
    return {
        "requests_s": concurrency / elapsed,
        "ttft_ms": 1000 * median(ts[0] - start for ts in arrivals.values()),
        "itl_p99_ms": float(
            np.percentile(
                np.concatenate([np.diff(ts) for ts in arrivals.values()]) * 1000, 99
            )
        ),
        "output_tokens": sum(map(len, arrivals.values())),
    }


def _metadata():
    """Estimate single-row construction and host reads at 2048 positions."""
    pages = list(range(16))
    samples = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(1000):
            table = mx.array([pages], dtype=mx.int32)
            lengths = mx.array([2048], dtype=mx.int32)
            table.tolist()
            lengths.tolist()
        samples.append((perf_counter() - start) * 1000)
    return {"build_read_us": median(samples)}


def main():
    """Run alternating warm comparisons or a serving burst on cached weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["single", "batch", "metadata", "rows"], required=True
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    if args.mode == "metadata":
        print(json.dumps(_metadata()))
        return
    if args.tokens < 2 or args.repeats < 1:
        parser.error("Use at least two output tokens and one repeat")
    if args.mode == "rows":
        mx.random.seed(42)
        for n in (1, 2, 4):
            print(json.dumps(dict(batch=n, **_rows(n, args.repeats))))
        return
    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    try:
        if args.mode == "batch":
            for n in (1, 2, 4):
                for rep in range(-1, args.repeats):
                    for grouped in (False, True) if rep % 2 == 0 else (True, False):
                        stats = _batch(
                            adapter, n, 4 if rep < 0 else args.tokens, grouped
                        )
                        if rep >= 0:
                            print(
                                json.dumps(
                                    dict(rep=rep, batch=n, grouped=grouped, **stats)
                                ),
                                flush=True,
                            )
            return
        bundle = build_synthetic_bundle(
            [SyntheticCase(n, 128) for n in (128, 512, 2048)],
            vocab_size=adapter.vocab_size,
            excluded_token_ids=adapter.special_token_ids,
            tokenizer_id=adapter.model_id,
            seed=42,
        )
        for ahead in (False, True):
            _single(adapter, bundle.samples[0].prompt_token_ids, 4, ahead)
        for sample in bundle.samples:
            prompt = sample.prompt_token_ids
            expected = None
            for rep in range(args.repeats):
                for ahead in (False, True) if rep % 2 == 0 else (True, False):
                    ids, stats = _single(adapter, prompt, args.tokens, ahead)
                    if expected is not None and ids != expected:
                        raise RuntimeError(f"Generation drift at length {len(prompt)}")
                    expected = ids
                    print(
                        json.dumps(
                            dict(rep=rep, length=len(prompt), prefetch=ahead, **stats)
                        ),
                        flush=True,
                    )
    finally:
        adapter.cleanup()


if __name__ == "__main__":
    main()
