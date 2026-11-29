"""CLI entrypoint for running the local coding-agent harness."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from tiny_llm import harness
from tiny_llm.models.registry import shortcut_name_to_full_name


def build_parser() -> argparse.ArgumentParser:
    """
    Constructs the argument parser for the local coding-agent CLI.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="Run the tiny_llm coding-agent harness with a real local model."
    )
    parser.add_argument("task", nargs="+", help="one natural-language goal")
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="pre-created disposable workspace containing no secrets",
    )
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument(
        "--backend",
        choices=["tiny_llm", "mlx"],
        default="tiny_llm",
        help="inference backend: tiny_llm ServingEngine (default) or mlx_lm.generate",
    )
    parser.add_argument(
        "--loader",
        choices=["week2", "week3"],
        default="week3",
        help="tiny_llm model tier when --backend tiny_llm is selected",
    )
    parser.add_argument(
        "--server-url",
        default=None,
        help="optional OpenAI-compatible HTTP server URL (e.g. http://127.0.0.1:8000)",
    )
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument(
        "--allow-writes",
        action="store_true",
        help="enable approved write_file and edit_file calls",
    )
    parser.add_argument(
        "--allow-command",
        action="append",
        default=[],
        metavar="COMMAND",
        help="allow one exact command; repeat to allow another",
    )
    parser.add_argument(
        "--receipt-log",
        type=Path,
        metavar="RELATIVE_PATH",
        help="append effect receipts to this workspace-relative JSONL path",
    )
    return parser


def parse_allowed_commands(values: list[str]) -> tuple[tuple[str, ...], ...]:
    """
    Splits CLI ``--allow-command`` strings into exact argument tuples.

    Args:
        values: Raw command strings passed via ``--allow-command``.

    Returns:
        Tuple of non-empty command argument tuples.

    Raises:
        ValueError: If any command string splits into an empty sequence.
    """
    commands = []
    for value in values:
        command = tuple(shlex.split(value))
        if not command:
            raise ValueError("--allow-command must not be empty")
        commands.append(command)
    return tuple(commands)


def receipt_path(root: Path, raw: Path | None) -> Path | None:
    """
    Validates and resolves an optional workspace-relative receipt log path.

    Args:
        root: Resolved workspace root directory.
        raw: Optional relative path supplied via ``--receipt-log``.

    Returns:
        Resolved file path under ``root``, or None when ``raw`` is None.

    Raises:
        ValueError: If ``raw`` is absolute, traverses parent directories, or
            has a missing parent directory.
    """
    if raw is None:
        return None
    if raw.is_absolute() or ".." in raw.parts or not raw.name:
        raise ValueError("--receipt-log must be a workspace-relative file path")
    path = root.joinpath(raw)
    if not path.parent.is_dir():
        raise ValueError("--receipt-log parent directory must exist")
    return path


def confirm_tool(action: harness.ToolAction) -> bool:
    """
    Prompts a TTY operator to approve or deny a side-effecting tool action.

    Args:
        action: Validated tool action awaiting operator confirmation.

    Returns:
        True only when an interactive TTY operator explicitly answers yes.
    """
    payload = {"tool": action.tool, **action.arguments}
    print("\napproval requested> " + json.dumps(payload, sort_keys=True))
    if action.tool == "run_command":
        print("warning> an allowed command is not confined by the workspace boundary")
        print(
            "warning> approved commands may create or change additional filesystem "
            "paths; command receipts record the command and result, not a complete "
            "filesystem diff"
        )
    if not sys.stdin.isatty():
        print("approval denied> interactive confirmation requires a TTY")
        return False
    try:
        answer = input("approve this effect? [y/N] ")
    except EOFError:
        print("\napproval denied> no answer received")
        return False
    approved = answer.strip().casefold() in {"y", "yes"}
    print("approval> " + ("yes" if approved else "no"))
    return approved


def show_event(event: harness.AgentEvent) -> None:
    """
    Prints one step's model response, parsed tool action, and tool observation.

    Args:
        event: Auditable agent event emitted by the session loop.
    """
    print(f"\n[{event.step}] model> {event.response}")
    if isinstance(event.action, harness.ToolAction):
        payload = {"tool": event.action.tool, **event.action.arguments}
        print("action> " + json.dumps(payload, sort_keys=True))
    if event.result is not None:
        print(f"observation> {event.result}")


def show_file_tool_changes(paths: Sequence[str]) -> None:
    """
    Prints the JSON list of workspace-relative paths modified by file tools.

    Args:
        paths: Sequence of modified relative file paths.
    """
    print("file-tool changes> " + json.dumps(list(paths)))


def main(argv: Sequence[str] | None = None) -> int:
    """
    Parses CLI options, initializes the workspace and local model, and runs the agent.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]`` when None.

    Returns:
        0 if the agent completed its task, 1 otherwise.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    task = " ".join(args.task).strip()
    if not task:
        parser.error("task must not be empty")
    if args.max_steps <= 0 or args.max_tokens <= 0:
        parser.error("generation limits must be positive")
    if not args.root.is_dir():
        parser.error("--root must be a pre-created directory")
    try:
        commands = parse_allowed_commands(args.allow_command)
        policy = harness.ToolPolicy(
            args.root,
            allow_writes=args.allow_writes,
            allowed_commands=commands,
        )
        log_path = receipt_path(policy.root, args.receipt_log)
        store = harness.ReceiptStore(log_path)
    except ValueError as error:
        parser.error(str(error))

    workspace = harness.Workspace(policy, confirm_tool, store)
    limits = harness.AgentLimits(max_steps=args.max_steps)
    model_name = shortcut_name_to_full_name(args.model)

    print("model> " + model_name)
    print("workspace> " + str(policy.root))
    print("goal> " + task)
    print("tools> " + ", ".join(sorted(workspace.available_tools)))
    if log_path is not None:
        print("receipt log> " + str(log_path))

    if args.server_url is not None:
        generate = harness.make_http_chat_generator(
            args.server_url,
            model=model_name,
            max_tokens=args.max_tokens,
            enable_thinking=args.enable_thinking,
        )
        result = harness.run_agent(task, generate, workspace, limits, show_event)
    else:
        try:
            import mlx.core as mx
            from mlx_lm import load

            mlx_model, tokenizer = load(model_name)
        except Exception as error:
            parser.exit(1, f"error: could not load local model {model_name}: {error}\n")

        with mx.stream(mx.gpu if args.device == "gpu" else mx.cpu):
            if args.backend == "tiny_llm":
                from tiny_llm import models
                from tiny_llm.serving import ServingEngine

                if args.loader == "week2":
                    tiny_model = models.dispatch_week3_batch_model(
                        model_name, mlx_model
                    )
                else:
                    tiny_model = models.dispatch_model(model_name, mlx_model, week=3)
                with ServingEngine(
                    tiny_model,
                    tokenizer,
                    max_batch_size=1,
                    max_seq_len=args.max_seq_len,
                    model_name=model_name,
                ) as engine:
                    generate = harness.make_serving_generator(
                        engine,
                        max_tokens=args.max_tokens,
                        enable_thinking=args.enable_thinking,
                    )
                    result = harness.run_agent(
                        task, generate, workspace, limits, show_event
                    )
            else:

                def generate(messages: list[dict[str, str]]) -> str:
                    from mlx_lm import generate as mlx_generate

                    prompt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=args.enable_thinking,
                    )
                    return mlx_generate(
                        mlx_model,
                        tokenizer,
                        prompt,
                        max_tokens=args.max_tokens,
                        verbose=False,
                    )

                result = harness.run_agent(
                    task, generate, workspace, limits, show_event
                )

    if result.completed:
        print("\nfinished> " + (result.final or ""))
    else:
        print("\nstopped> " + result.reason)
    show_file_tool_changes(workspace.modified_files)
    return 0 if result.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
