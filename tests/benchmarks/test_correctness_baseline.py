"""B1 coverage and diagnostic regressions, independent of MLX and weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import main
from benchmarks.datasets import BenchmarkSample
from benchmarks.reports.markdown_report import render_markdown_report
from benchmarks.runners import correctness as runner


def _engine(first):
    """Predict the first ID and then echo the last input ID."""
    adapter = Mock()
    adapter.metadata.to_dict.return_value = {}

    def prediction(token):
        """Produce one prediction with an unambiguous margin."""
        return SimpleNamespace(
            token_id=token, logits=np.eye(6, dtype=np.float32)[token]
        )

    adapter.prefill.return_value = prediction(first)
    adapter.decode.side_effect = lambda token, *args, **kwargs: prediction(token)
    return adapter


def test_forced_and_free_histories_are_independent(monkeypatch):
    """A prefill mismatch must propagate only through the free run."""
    ref, cand = _engine(1), _engine(2)
    monkeypatch.setattr(runner, "create_adapter", Mock(side_effect=[ref, cand]))
    report = runner.run_correctness_benchmark(
        model="test",
        candidate_engines=["kestrel-paged"],
        samples=[
            BenchmarkSample("a", "synthetic", [2, 3], 3),
            BenchmarkSample("b", "synthetic", [2], 1),
        ],
        decode_steps=3,
    )
    entry = report["engines"]["kestrel-paged"]
    a, b = entry["samples"]
    assert not report["overall_passed"]
    assert entry["aggregate_logits"]["top1_agreement"] == 0.5
    assert a["teacher_forcing"]["first_mismatch_index"] == 0
    assert a["teacher_forcing"]["per_step_top1_match"] == [True, True]
    assert a["free_generation"]["candidate_tokens"] == [2, 2, 2]
    assert b["teacher_forcing"]["decode_steps_logits"] is None
    assert [call.args[:2] for call in cand.decode.call_args_list] == [
        (1, 2),
        (1, 3),
        (2, 2),
        (2, 3),
    ]
    assert cand.reset_cache.call_count == 4
    assert ref.reset_cache.call_count == 2
    md = render_markdown_report({"correctness": report}, {})
    assert "**Overall: FAIL**" in md and "| a | 3 |" in md


def test_margin_ties_and_nonfinite_rows():
    """Preserve the top-two ordering, and fail closed on nonfinite data."""
    ref = np.array([3.0, 3.0, 0.0])
    cand = np.array([0.0, 2.0, 2.25])
    _, teacher = runner._compare_rows([ref, ref], [ref, cand])
    assert teacher["first_mismatch_index"] == 1
    row = teacher["steps"][1]
    assert row["reference"]["ids"] == [0, 1]
    assert row["reference"]["margin"] == 0
    assert row["candidate"]["ids"] == [2, 1]
    assert row["candidate"]["margin"] == 0.25
    with pytest.raises(ValueError, match="finite"):
        runner._compare_rows([ref], [cand * np.nan])


def test_failed_forward_releases_cache():
    """Clean up a partial request even when model evaluation fails."""
    engine = _engine(0)
    engine.decode.side_effect = RuntimeError("failed decode")
    with pytest.raises(RuntimeError, match="failed decode"):
        runner._collect(engine, BenchmarkSample("a", "synthetic", [1], 2), 2)
    engine.reset_cache.assert_called_once_with(
        engine.create_cache.return_value, reset_pools=True
    )


@pytest.mark.parametrize("limit,exit_code", [(8192, 0), (4096, 2), (100, 2)])
def test_target_lengths_and_incomplete_coverage(
    monkeypatch, tmp_path, limit, exit_code
):
    """Exercise the real CLI and report path with synthetic, bounded inputs."""
    monkeypatch.setattr(
        main,
        "_inspect_model_tokenizer",
        Mock(
            return_value={
                "model_id": "test",
                "model_revision": "test",
                "model_config": {},
                "max_position_embeddings": limit,
                "vocab_size": 200,
                "special_token_ids": set(),
            }
        ),
    )
    monkeypatch.setattr(main, "collect_environment_metadata", Mock(return_value={}))
    monkeypatch.setenv("KESTREL_BENCHMARK_CACHE_DIR", str(tmp_path))
    mock = Mock(return_value={"engines": {}, "overall_passed": True})
    monkeypatch.setattr(main, "run_correctness_benchmark", mock)
    assert (
        main.main(["--suite", "b1", "--offline", "--output-dir", str(tmp_path)])
        == exit_code
    )
    if limit == 100:
        mock.assert_not_called()
    else:
        args = mock.call_args.kwargs
        assert args["reference_controls"]
        assert [len(s.prompt_token_ids) for s in args["samples"]] == [
            n for n in [127, 128, 129, 512, 1024, 2048, 4096] if n + 128 <= limit
        ]
    assert ("Incomplete coverage" in (tmp_path / "comparison.md").read_text()) == bool(
        exit_code
    )


def test_reference_limit_is_incomplete_not_passed(monkeypatch):
    """Skip unsafe dense recomputation without silently passing an empty matrix."""
    ref, cand = _engine(1), _engine(1)
    cand.max_position_embeddings = 8192
    cand.model_config = {}
    monkeypatch.setattr(runner, "create_adapter", Mock(side_effect=[ref, cand]))
    report = runner.run_correctness_benchmark(
        model="test",
        candidate_engines=["kestrel-reference"],
        samples=[BenchmarkSample("long", "synthetic", [1] * 2048, 1)],
    )
    assert not report["overall_passed"]
    assert report["engines"]["kestrel-reference"]["samples"] == []
    assert "long" in report["coverage_issues"][0]
    cand.prefill.assert_not_called()


def test_control_drift_fails_even_for_equal_candidates(monkeypatch):
    """Reference repeatability failures cannot be hidden by the aggregate."""
    monkeypatch.setattr(
        runner, "create_adapter", Mock(side_effect=[_engine(1), _engine(1)])
    )
    monkeypatch.setattr(
        runner,
        "_reference_controls",
        Mock(
            return_value={
                "mlx_repeat": {"combined_logits": {"max_abs_error": 0.001}},
            }
        ),
    )
    report = runner.run_correctness_benchmark(
        model="test",
        candidate_engines=["kestrel-paged"],
        samples=[BenchmarkSample("short", "synthetic", [1], 1)],
        reference_controls=True,
    )
    assert not report["overall_passed"]
    case = report["engines"]["kestrel-paged"]["samples"][0]
    assert case["verdict"]["failures"] == ["MLX repeat was not identical"]
