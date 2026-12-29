"""CLI entrypoint for continuous-batching multi-prompt generation."""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence

from tiny_llm.models.registry import shortcut_name_to_full_name

_SHANGHAI_CONTEXT = (
    "Shanghai[a] is a direct-administered municipality and the most populous urban area "
    "in China. The city is located on the Chinese shoreline on the southern estuary of "
    "the Yangtze River, with the Huangpu River flowing through it. The population of the "
    "city proper is the second largest in the world after Chongqing, with around 24.87 "
    "million inhabitants in 2023, while the urban area is the most populous in China, "
    "with 29.87 million residents. As of 2022, the Greater Shanghai metropolitan area was "
    "estimated to produce a gross metropolitan product (nominal) of nearly 13 trillion "
    "RMB ($1.9 trillion).[13] Shanghai is one of the world's major centers for finance, "
    "business and economics, research, science and technology, manufacturing, "
    "transportation, tourism, and culture. The Port of Shanghai is the world's busiest "
    "container port.Based on the previous information, "
)

DEFAULT_PROMPTS: tuple[str, ...] = (
    _SHANGHAI_CONTEXT + "Where is Shanghai?",
    _SHANGHAI_CONTEXT + "How much is the population of Shanghai?",
    _SHANGHAI_CONTEXT + "What is the GDP of Shanghai?",
    _SHANGHAI_CONTEXT + "What is the population of Shanghai?",
    _SHANGHAI_CONTEXT + "What is the second largest city proper in China?",
    _SHANGHAI_CONTEXT + "What is Shanghai known for?",
    _SHANGHAI_CONTEXT + "What are the rivers in Shanghai?",
    _SHANGHAI_CONTEXT + "Shanghai is the major center for what?",
    "What is the capital of France?",
    "Where is New York City?",
    "Where is Tokyo?",
    "What is the capital of China?",
    "Where is Pittsburgh?",
    "Where is Vancouver?",
    "Where is Toronto?",
    "Give me a short introduction to large language model.",
)


def build_parser() -> argparse.ArgumentParser:
    """
    Constructs the argument parser for batched serving generation.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="Run continuous-batching generation with tiny_llm.serving."
    )
    parser.add_argument("--model", type=str, default="qwen3-0.6b")
    parser.add_argument("--solution", type=str, default="tiny_llm")
    parser.add_argument(
        "--loader", type=str, choices=["week2", "week3"], default="week2"
    )
    parser.add_argument("--device", type=str, default="gpu")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--prefill-step", type=int, default=128)
    parser.add_argument(
        "--scheduler-backend",
        choices=["python", "rust"],
        default="python",
        help="continuous batching and chunked prefill planner (rust requires kestrel_core)",
    )
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--unified-pages",
        action="store_true",
        help="commit paged KV updates across all Week 3 layers after device completion",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Parses CLI options, loads the requested model, and runs continuous batching.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]`` when None.

    Returns:
        Process exit status code (0 on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.unified_pages and (args.loader != "week3"):
        parser.error("--unified-pages requires the Week 3 paged model")

    if args.device != "gpu":
        parser.error("The completed Week 2 and Week 3 models require --device gpu")

    if args.solution == "tiny_llm":
        print("Using your tiny_llm solution")
        from tiny_llm import models
        from tiny_llm.serving import batch_generate
    else:
        raise ValueError(f"Solution {args.solution} not supported")

    import mlx.core as mx
    from mlx_lm import load

    prompts = list(DEFAULT_PROMPTS)
    random.shuffle(prompts)

    args.model = shortcut_name_to_full_name(args.model)
    mlx_model, tokenizer = load(args.model)

    with mx.stream(mx.gpu if args.device == "gpu" else mx.cpu):
        print(
            f"Using {args.loader} loader with thinking={args.enable_thinking} for {args.model}"
        )
        if args.loader == "week2":
            tiny_llm_model = models.dispatch_week3_batch_model(args.model, mlx_model)
        else:
            tiny_llm_model = models.dispatch_model(
                args.model, mlx_model, week=3, unified_pages=args.unified_pages
            )
        encoded_prompts = []
        for idx, prompt in enumerate(prompts):
            print(f"Prompt {idx}: {prompt}")
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ]
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=args.enable_thinking,
            )
            encoded_prompts.append(rendered)
        result = batch_generate(
            tiny_llm_model,
            tokenizer,
            encoded_prompts,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size,
            prefill_step=args.prefill_step,
            scheduler_backend=args.scheduler_backend,
        )
        for prompt_idx, text in result:
            print(f"--- {prompt_idx} ---")
            print(f"Q: {prompts[prompt_idx]}")
            print(f"A: {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
