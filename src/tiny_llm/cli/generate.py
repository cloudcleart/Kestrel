"""CLI entrypoint for single-request and speculative text generation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from tiny_llm.models.registry import shortcut_name_to_full_name


def build_parser() -> argparse.ArgumentParser:
    """
    Constructs the argument parser for single-request generation.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="Run single-request or speculative generation with tiny_llm."
    )
    parser.add_argument("--model", type=str, default="qwen3-0.6b")
    parser.add_argument("--draft-model", type=str, default=None)
    parser.add_argument(
        "--prompt",
        type=str,
        default="Give me a short introduction to large language model.",
    )
    parser.add_argument("--solution", type=str, default="tiny_llm")
    parser.add_argument("--loader", type=str, default="week1")
    parser.add_argument("--device", type=str, default="gpu")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="limit generated tokens and size paged KV storage for the request",
    )
    parser.add_argument("--sampler-temp", type=float, default=0)
    parser.add_argument("--sampler-top-p", type=float, default=None)
    parser.add_argument("--sampler-top-k", type=int, default=None)
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="submit one greedy token ahead for single-request Week 2/3 inference",
    )
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--disable-paged-attention",
        action="store_true",
        help="run the Week 3 Day 4 dense-gather compatibility checkpoint",
    )
    parser.add_argument(
        "--week2-checkpoint",
        choices=(
            "kv-cache",
            "quantized-matvec",
            "decode-attention",
            "rmsnorm",
            "rope",
            "swiglu",
            "simd-matmul",
            "split-k",
        ),
        help="run one cumulative Week 2 model checkpoint",
    )
    parser.add_argument(
        "--unified-pages",
        action="store_true",
        help="commit paged KV updates across all Week 3 layers after device completion",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Parses CLI options, loads the requested local model, and runs generation.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]`` when None.

    Returns:
        Process exit status code (0 on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.unified_pages and (
        args.loader != "week3"
        or args.solution != "tiny_llm"
        or args.disable_paged_attention
    ):
        parser.error("--unified-pages requires the Week 3 paged model")

    if args.max_tokens is not None:
        if args.max_tokens <= 0:
            parser.error("--max-tokens must be positive")
        if args.solution == "tiny_llm" and args.loader == "week1":
            parser.error("--max-tokens requires --loader week2 or week3 with tiny_llm")

    output_limit = {} if args.max_tokens is None else {"max_tokens": args.max_tokens}

    if args.prefetch and (
        args.solution != "tiny_llm"
        or args.loader not in ("week2", "week3")
        or args.draft_model
        or args.sampler_temp != 0
    ):
        parser.error(
            "--prefetch requires greedy tiny_llm week2/3 without a draft model"
        )

    if args.week2_checkpoint is not None and args.loader != "week2":
        parser.error("--week2-checkpoint requires --loader week2")
    if args.week2_checkpoint is not None and args.solution == "mlx":
        parser.error("--week2-checkpoint is not supported with --solution mlx")
    if (
        args.solution != "mlx"
        and args.device != "gpu"
        and (
            args.loader == "week3"
            or (args.loader == "week2" and args.week2_checkpoint != "kv-cache")
        )
    ):
        parser.error(
            "The completed Week 2 and Week 3 custom-kernel models are GPU-only; "
            "use the Week 2 kv-cache checkpoint for the readable pre-kernel path"
        )
    if args.disable_paged_attention and args.loader != "week3":
        parser.error("--disable-paged-attention requires --loader week3")
    if args.disable_paged_attention and args.solution == "mlx":
        parser.error("--disable-paged-attention is not supported with --solution mlx")

    import mlx.core as mx
    import mlx_lm.sample_utils
    from mlx_lm import load

    use_mlx = False
    if args.solution == "tiny_llm":
        print("Using your tiny_llm solution")
        from tiny_llm import models
        from tiny_llm.runtime import (
            make_sampler,
            simple_generate,
            simple_generate_with_kv_cache,
            speculative_generate,
        )
    elif args.solution == "mlx":
        use_mlx = True
        from mlx_lm.generate import stream_generate

        print("Using the original mlx model")
    else:
        raise ValueError(f"Solution {args.solution} not supported")

    args.model = shortcut_name_to_full_name(args.model)
    mlx_model, tokenizer = load(args.model)

    if args.draft_model:
        args.draft_model = shortcut_name_to_full_name(args.draft_model)
        draft_mlx_model, draft_tokenizer = load(args.draft_model)
        if args.loader == "week1":
            raise ValueError("Draft model not supported for week1")
    else:
        draft_mlx_model = None
        draft_tokenizer = None

    with mx.stream(mx.gpu if args.device == "gpu" else mx.cpu):
        draft_tiny_llm_model = None
        if use_mlx:
            tiny_llm_model = mlx_model
        else:
            if args.loader == "week1":
                print(f"Using week1 loader for {args.model}")
                tiny_llm_model = models.dispatch_model(args.model, mlx_model, week=1)
            elif args.loader == "week2":
                print(
                    f"Using week2 loader with thinking={args.enable_thinking} for {args.model}"
                )
                dispatch_kwargs = {}
                if args.week2_checkpoint is not None:
                    dispatch_kwargs["checkpoint"] = args.week2_checkpoint
                tiny_llm_model = models.dispatch_model(
                    args.model, mlx_model, week=2, **dispatch_kwargs
                )
                if draft_mlx_model is not None:
                    print(f"Using draft model {args.draft_model}")
                    draft_tiny_llm_model = models.dispatch_model(
                        args.draft_model,
                        draft_mlx_model,
                        week=2,
                        **dispatch_kwargs,
                    )
            elif args.loader == "week3":
                print(
                    f"Using week3 loader with paged_attention={not args.disable_paged_attention} "
                    f"thinking={args.enable_thinking} for {args.model}"
                )
                tiny_llm_model = models.dispatch_model(
                    args.model,
                    mlx_model,
                    week=3,
                    enable_paged_attention=not args.disable_paged_attention,
                    unified_pages=args.unified_pages,
                )
                if draft_mlx_model is not None:
                    print(f"Using draft model {args.draft_model}")
                    draft_tiny_llm_model = models.dispatch_model(
                        args.draft_model,
                        draft_mlx_model,
                        week=3,
                        enable_paged_attention=not args.disable_paged_attention,
                        unified_pages=args.unified_pages,
                    )
            else:
                raise ValueError(f"Loader {args.loader} not supported")

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": args.prompt},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.enable_thinking,
        )
        if not use_mlx:
            sampler = make_sampler(
                args.sampler_temp, top_p=args.sampler_top_p, top_k=args.sampler_top_k
            )
            if args.loader == "week1":
                simple_generate(tiny_llm_model, tokenizer, prompt, sampler=sampler)
            elif args.loader in ("week2", "week3"):
                if draft_tiny_llm_model is not None:
                    speculative_generate(
                        draft_tiny_llm_model,
                        tiny_llm_model,
                        draft_tokenizer,
                        tokenizer,
                        prompt,
                        **output_limit,
                    )
                else:
                    simple_generate_with_kv_cache(
                        tiny_llm_model,
                        tokenizer,
                        prompt,
                        sampler=sampler,
                        prefetch=args.prefetch,
                        **output_limit,
                    )
        else:
            sampler = mlx_lm.sample_utils.make_sampler(
                args.sampler_temp, top_p=args.sampler_top_p, top_k=args.sampler_top_k
            )
            for resp in stream_generate(
                tiny_llm_model,
                tokenizer,
                prompt,
                sampler=sampler,
                **output_limit,
            ):
                print(resp.text, end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
