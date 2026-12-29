"""Check the Worker CLI's per-engine KV page backend selection."""

from unittest.mock import patch

import pytest

from tiny_llm.cli import worker


def test_worker_page_backend_options():
    """Default to Python and reject unsupported backend names."""
    parser = worker.build_parser()
    assert parser.parse_args([]).page_backend == "python"
    args = parser.parse_args(["--unified-pages", "--page-backend", "rust"])
    assert args.page_backend == "rust"
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--page-backend", "unknown"])
    assert exc.value.code == 2


def test_rust_backend_requires_unified_pages(capsys):
    """Reject an incompatible backend before loading model weights.

    Args:
        capsys: Pytest capture fixture for the CLI diagnostic.
    """
    with pytest.raises(SystemExit) as exc:
        worker.main(["--page-backend", "rust"])
    assert exc.value.code == 2
    assert "--page-backend rust requires --unified-pages" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, backend, scheduler",
    [
        ([], "python", "python"),
        (["--unified-pages", "--page-backend", "rust"], "rust", "python"),
        (["--scheduler-backend", "rust"], "python", "rust"),
    ],
)
def test_worker_passes_backends_to_engine(argv, backend, scheduler):
    """Verify the CLI forwards the selection without starting a server.

    Args:
        argv: Worker command-line arguments.
        backend: Expected engine backend.
        scheduler: Expected batch planner.
    """
    with (
        patch("mlx_lm.load", return_value=(object(), object())),
        patch("tiny_llm.models.dispatch_model"),
        patch("tiny_llm.serving.ServingEngine") as engine,
        patch("tiny_llm.serving.ServingWorker"),
        patch("signal.signal"),
    ):
        assert worker.main(argv) == 0
    assert engine.call_args.kwargs["page_backend"] == backend
    assert engine.call_args.kwargs["scheduler_backend"] == scheduler
