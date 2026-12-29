"""CLI entrypoint for the Unix domain socket GPU worker (``tiny_llm.cli.worker``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import signal
import sys

from tiny_llm.models.registry import shortcut_name_to_full_name


def build_parser() -> argparse.ArgumentParser:
    """
    Builds the argument parser for ``python -m tiny_llm.cli.worker``.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        description="Run the Kestrel GPU inference worker over a Unix domain socket."
    )
    parser.add_argument(
        "--socket",
        type=str,
        default="/tmp/kestrel-worker.sock",
        help="Unix domain socket path to bind",
    )
    parser.add_argument("--model", type=str, default="qwen3-0.6b")
    parser.add_argument(
        "--loader",
        type=str,
        choices=["week2", "week3"],
        default="week3",
        help="Model architecture loader",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["gpu", "cpu"],
        default="gpu",
    )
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
        "--page-backend",
        choices=["python", "rust"],
        default="python",
        help="KV page manager for this worker (rust requires --unified-pages)",
    )
    parser.add_argument(
        "--prefix-cache-pages",
        type=int,
        default=0,
        help="maximum indexed prompt pages for greedy reuse (requires --unified-pages)",
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="allow one asynchronously submitted lookahead decode step",
    )
    parser.add_argument(
        "--stream-window",
        type=int,
        default=None,
        help="default per-request backpressure window when not specified per submit",
    )
    parser.add_argument(
        "--grouped-sampling",
        action="store_true",
        help="evaluate active batch sampling rows in one device read",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Loads the model and runs the UDS GPU worker until interrupted.

    Args:
        argv: Optional CLI argument sequence (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on clean shutdown).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.unified_pages and args.loader != "week3":
        parser.error("--unified-pages requires --loader week3")
    if args.page_backend == "rust" and not args.unified_pages:
        parser.error("--page-backend rust requires --unified-pages")
    if args.prefix_cache_pages < 0 or (
        args.prefix_cache_pages and not args.unified_pages
    ):
        parser.error(
            "--prefix-cache-pages must be nonnegative and requires --unified-pages"
        )
    if args.stream_window is not None and args.stream_window <= 0:
        parser.error("--stream-window must be a positive integer")
    if args.device != "gpu":
        parser.error("The GPU worker requires --device gpu")

    import mlx.core as mx
    from mlx_lm import load

    from tiny_llm import models
    from tiny_llm.serving import ServingEngine, ServingWorker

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
            page_backend=args.page_backend,
            prefix_cache_pages=args.prefix_cache_pages,
            grouped_sampling=args.grouped_sampling,
            prefetch=args.prefetch,
            stream_window=args.stream_window,
            model_name=model_name,
        ) as engine:
            worker = ServingWorker(engine, args.socket)

            def _handle_signal(_signum, _frame) -> None:
                worker.stop()

            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)
            print(
                f"kestrel-worker listening on {args.socket} (model={model_name})",
                file=sys.stderr,
                flush=True,
            )
            worker.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
