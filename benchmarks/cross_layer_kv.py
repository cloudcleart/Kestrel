"""Alternate per-layer and coordinated allocation on identical Qwen3 weights."""

import argparse
import json
from statistics import median

import mlx.core as mx

from benchmarks.adapters import create_adapter
from benchmarks.datasets import SyntheticCase, build_synthetic_bundle
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel


class _SeparateSampling(Qwen3PagedModel):
    """Reproduce the previous logits barrier on the same unified KV path."""

    def __call__(self, *args, output_transform=None, **kwargs):
        logits = super().__call__(*args, **kwargs)
        return logits if output_transform is None else output_transform(logits)


class _PerLayerValidation(Qwen3PagedModel):
    """Keep coordinated allocation and sampling but validate each layer."""

    def _forward(self, inputs, offset, cache, logits_to_keep):
        cache[0].step.validation = None
        return super()._forward(inputs, offset, cache, logits_to_keep)


def verify(adapter, models, compare_sampling=False):
    """Check exact logits and greedy tokens over the numerical baseline shapes."""
    for seed in (42, 43):
        bundle = build_synthetic_bundle(
            [SyntheticCase(n, 128) for n in (127, 128, 129, 512, 1024, 2048, 4096)],
            vocab_size=adapter.vocab_size,
            excluded_token_ids=adapter.special_token_ids,
            tokenizer_id=adapter.model_id,
            seed=seed,
        )
        for sample in bundle.samples:
            prompt = sample.prompt_token_ids
            if compare_sampling:
                outputs = []
                for model in models:
                    adapter._model = model
                    outputs.append(
                        adapter.generate(prompt, max_new_tokens=16).token_ids
                    )
                    if any(pool.used_page_ids for pool in model.page_pools):
                        raise RuntimeError("Leaked KV pages")
                    adapter.reset_cache([], reset_pools=True)
                if len(outputs[0]) != 16 or outputs[0] != outputs[1]:
                    raise RuntimeError(
                        f"Sampling drift at seed={seed}, length={len(prompt)}"
                    )
                print(
                    json.dumps(dict(seed=seed, length=len(prompt), equal_tokens=16)),
                    flush=True,
                )
                continue
            baseline = []
            for model in models:
                adapter._model = model
                cache = adapter.create_cache()
                try:
                    for i in range(16):
                        if i == 0:
                            row = adapter.prefill(prompt, cache, return_logits=True)
                        else:
                            row = adapter.decode(
                                row.token_id,
                                len(prompt) + i - 1,
                                cache,
                                return_logits=True,
                            )
                        if model is models[0]:
                            baseline.append(row)
                        elif (
                            row.token_id != baseline[i].token_id
                            or not mx.array_equal(row.logits, baseline[i].logits).item()
                        ):
                            raise RuntimeError(
                                f"Drift at seed={seed}, length={len(prompt)}, step={i}"
                            )
                finally:
                    adapter.reset_cache(cache, reset_pools=True)
            print(
                json.dumps(
                    dict(seed=seed, length=len(prompt), equal_steps=len(baseline))
                ),
                flush=True,
            )


def main():
    """Compare native generation, final pool sizes and greedy tokens."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--verify", action="store_true")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--compare-validation",
        action="store_true",
        help="compare per-layer and shared validation with unified pages",
    )
    comparison.add_argument(
        "--compare-sampling",
        action="store_true",
        help="compare separate and joint evaluation with unified pages",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.tokens < 2:
        parser.error("Need at least one repeat and two tokens")
    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    original = adapter._model
    try:
        baseline = original
        if args.compare_sampling:
            baseline = _SeparateSampling(original.mlx_model, unified_pages=True)
        elif args.compare_validation:
            baseline = _PerLayerValidation(original.mlx_model, unified_pages=True)
        models = [baseline, Qwen3PagedModel(original.mlx_model, unified_pages=True)]
        if args.verify:
            verify(adapter, models, args.compare_sampling)
            return
        bundle = build_synthetic_bundle(
            [SyntheticCase(n, 128) for n in (128, 2048)],
            vocab_size=adapter.vocab_size,
            excluded_token_ids=adapter.special_token_ids,
            tokenizer_id=adapter.model_id,
            seed=42,
        )
        for model in models:
            adapter._model = model
            adapter.generate(bundle.samples[0].prompt_token_ids, max_new_tokens=3)
            adapter.reset_cache([], reset_pools=True)
        for sample in bundle.samples:
            prompt = sample.prompt_token_ids
            reference = None
            for rep in range(args.repeats):
                for model in models if rep % 2 == 0 else reversed(models):
                    adapter._model = model
                    result = adapter.generate(prompt, max_new_tokens=args.tokens)
                    trace = result.trace
                    page_size = model.page_pools[0].page_size
                    within_page = [
                        ns
                        for i, ns in enumerate(trace.decode_forward_ns)
                        if (len(prompt) + i) % page_size
                    ]
                    capacities = [pool.capacity for pool in model.page_pools]
                    actual = (result.token_ids, capacities)
                    if reference is not None and actual != reference:
                        raise RuntimeError(
                            "Divergent generated tokens or pool capacities"
                        )
                    reference = actual
                    if any(p.used_page_ids for p in model.page_pools):
                        raise RuntimeError("Leaked KV pages")
                    print(
                        json.dumps(
                            dict(
                                length=len(prompt),
                                rep=rep,
                                unified=model is not original,
                                joint_sampling=model is not original
                                and not isinstance(model, _SeparateSampling),
                                shared_validation=model is not original
                                and not isinstance(model, _PerLayerValidation),
                                ttft_ms=trace.prefill_forward_ns / 1e6,
                                decode_ms=median(trace.decode_forward_ns) / 1e6,
                                within_page_steps=len(within_page),
                                within_page_ms=median(within_page) / 1e6
                                if within_page
                                else None,
                                total_ms=(trace.request_end_ns - trace.request_start_ns)
                                / 1e6,
                            )
                        ),
                        flush=True,
                    )
                    adapter.reset_cache([], reset_pools=True)
    finally:
        adapter._model = original
        adapter.cleanup()


if __name__ == "__main__":
    main()
