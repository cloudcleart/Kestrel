"""Smoke tests for CLI argument parsers under tiny_llm.cli."""

from pathlib import Path

import pytest

from tiny_llm.cli import agent as agent_cli
from tiny_llm.cli import batch as batch_cli
from tiny_llm.cli import generate as generate_cli
from tiny_llm.cli import serve as serve_cli
from tiny_llm.cli import worker as worker_cli


def test_generate_cli_parser_defaults_and_flags():
    args = generate_cli.build_parser().parse_args(
        ["--model", "qwen3-4b", "--loader", "week3", "--enable-thinking"]
    )
    assert args.model == "qwen3-4b"
    assert args.loader == "week3"
    assert args.enable_thinking is True
    assert args.device == "gpu"


def test_batch_cli_parser_defaults_and_flags():
    args = batch_cli.build_parser().parse_args(
        ["--loader", "week3", "--batch-size", "4", "--max-seq-len", "256"]
    )
    assert args.loader == "week3"
    assert args.batch_size == 4
    assert args.max_seq_len == 256


def test_agent_cli_parser_and_helpers(tmp_path: Path):
    args = agent_cli.build_parser().parse_args(
        [
            "--root",
            str(tmp_path),
            "--allow-writes",
            "--allow-command",
            "pytest -q",
            "fix",
            "bug",
        ]
    )
    assert args.root == tmp_path
    assert args.allow_writes is True
    assert args.task == ["fix", "bug"]
    assert agent_cli.parse_allowed_commands(args.allow_command) == (("pytest", "-q"),)
    assert agent_cli.receipt_path(tmp_path, Path("receipts.jsonl")) == (
        tmp_path / "receipts.jsonl"
    )
    with pytest.raises(ValueError, match="workspace-relative"):
        agent_cli.receipt_path(tmp_path, Path("../escape.jsonl"))


def test_generate_cli_output_limit():
    args = generate_cli.build_parser().parse_args(
        ["--loader", "week3", "--max-tokens", "512"]
    )
    assert args.max_tokens == 512
    assert generate_cli.build_parser().parse_args([]).max_tokens is None
    with pytest.raises(SystemExit):
        generate_cli.main(["--loader", "week3", "--max-tokens", "0"])


@pytest.mark.parametrize("cli", [generate_cli, batch_cli, serve_cli])
def test_unified_pages_requires_week3(cli):
    assert (
        cli.build_parser()
        .parse_args(["--loader", "week3", "--unified-pages"])
        .unified_pages
    )
    assert not cli.build_parser().parse_args([]).unified_pages
    with pytest.raises(SystemExit):
        cli.main(["--loader", "week2", "--unified-pages"])


def test_prefix_cache_is_opt_in_and_requires_unified_pages():
    parser = serve_cli.build_parser()
    assert parser.parse_args([]).prefix_cache_pages == 0
    args = parser.parse_args(["--unified-pages", "--prefix-cache-pages", "16"])
    assert args.prefix_cache_pages == 16
    with pytest.raises(SystemExit):
        serve_cli.main(["--prefix-cache-pages", "16"])
    with pytest.raises(SystemExit):
        serve_cli.main(["--unified-pages", "--prefix-cache-pages", "-1"])


def test_serve_prefetch_and_stream_window_flags():
    parser = serve_cli.build_parser()
    defaults = parser.parse_args([])
    assert defaults.prefetch is False
    assert defaults.stream_window is None
    args = parser.parse_args(["--prefetch", "--stream-window", "2"])
    assert args.prefetch is True
    assert args.stream_window == 2
    with pytest.raises(SystemExit):
        serve_cli.main(["--stream-window", "0"])
    with pytest.raises(SystemExit):
        serve_cli.main(["--stream-window", "-2"])


def test_worker_cli_flags():
    parser = worker_cli.build_parser()
    defaults = parser.parse_args([])
    assert defaults.socket == "/tmp/kestrel-worker.sock"
    assert defaults.unified_pages is False
    assert defaults.prefix_cache_pages == 0
    assert defaults.prefetch is False
    assert defaults.stream_window is None
    args = parser.parse_args(
        [
            "--socket",
            "/tmp/custom.sock",
            "--unified-pages",
            "--prefix-cache-pages",
            "8",
            "--prefetch",
            "--stream-window",
            "4",
        ]
    )
    assert args.socket == "/tmp/custom.sock"
    assert args.unified_pages is True
    assert args.prefix_cache_pages == 8
    assert args.prefetch is True
    assert args.stream_window == 4
    with pytest.raises(SystemExit):
        worker_cli.main(["--prefix-cache-pages", "8"])
    with pytest.raises(SystemExit):
        worker_cli.main(["--stream-window", "0"])
