"""CLI entrypoint for launching the OpenAI-compatible tiny_llm HTTP server."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from tiny_llm.models.registry import shortcut_name_to_full_name


def build_parser() -> argparse.ArgumentParser:
    """
    Constructs the argument parser for the local OpenAI-compatible serving CLI.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="Serve a local tiny_llm model over an OpenAI-compatible HTTP API."
    )
    parser.add_argument("--model", type=str, default="qwen3-0.6b")
    parser.add_argument(
        "--loader", type=str, choices=["week2", "week3"], default="week3"
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--prefill-step", type=int, default=128)
    parser.add_argument(
        "--scheduler-backend",
        choices=["python", "rust"],
        default="python",
        help="continuous batching and chunked prefill planner (rust requires kestrel_core)",
    )
    parser.add_argument(
        "--unified-pages",
        action="store_true",
        help="commit paged KV updates across all Week 3 layers after device completion",
    )
    parser.add_argument(
        "--prefix-cache-pages",
        type=int,
        default=0,
        help=(
            "retain full prompt pages for greedy requests in one trust domain "
            "and plan pool space for these pages plus one tail per slot (default: off)"
        ),
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="allow one asynchronously submitted lookahead decode step (default: off)",
    )
    parser.add_argument(
        "--stream-window",
        type=int,
        default=None,
        help="maximum unacknowledged tokens plus reserved decode steps per request",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Loads the requested model, starts ``ServingEngine``, and serves HTTP requests.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]`` when None.

    Returns:
        Process exit status code (0 on clean shutdown).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.unified_pages and (args.loader != "week3"):
        parser.error("--unified-pages requires the Week 3 paged model")
    if args.prefix_cache_pages < 0 or (
        args.prefix_cache_pages and not args.unified_pages
    ):
        parser.error(
            "--prefix-cache-pages must be nonnegative and requires --unified-pages when enabled"
        )
    if args.stream_window is not None and args.stream_window <= 0:
        parser.error("--stream-window must be a positive integer")
    if args.device != "gpu":
        parser.error("The serving models require --device gpu")

    import mlx.core as mx
    from mlx_lm import load

    from tiny_llm import models
    from tiny_llm.serving import ServingEngine, create_http_server

    model_name = shortcut_name_to_full_name(args.model)
    mlx_model, tokenizer = load(model_name)

    with mx.stream(mx.gpu):
        if args.loader == "week2":
            tiny_model = models.dispatch_week3_batch_model(model_name, mlx_model)
        else:
            tiny_model = models.dispatch_model(
                model_name, mlx_model, week=3, unified_pages=args.unified_pages
            )

        with ServingEngine(
            tiny_model,
            tokenizer,
            max_batch_size=args.max_batch_size,
            max_seq_len=args.max_seq_len,
            prefill_step=args.prefill_step,
            scheduler_backend=args.scheduler_backend,
            prefix_cache_pages=args.prefix_cache_pages,
            prefetch=args.prefetch,
            stream_window=args.stream_window,
            model_name=model_name,
        ) as engine:
            server = create_http_server(engine, host=args.host, port=args.port)
            actual_host, actual_port = server.server_address[:2]
            print(
                f"tiny_llm serving {model_name} on http://{actual_host}:{actual_port}",
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nShutting down server...", flush=True)
            finally:
                server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
