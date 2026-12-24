"""Exercise the production KV stream without downloading model weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.adapters.kestrel import KestrelPagedAdapter


@pytest.fixture
def generation():
    """Import device dependencies only for tests that exercise generation."""
    mx = pytest.importorskip("mlx.core")
    from tiny_llm.runtime import generate

    return mx, generate


@pytest.fixture
def adapter(generation):
    """Build a deterministic model that predicts 2, 3, 4 for prompt [0, 1]."""
    mx, _ = generation
    engine = KestrelPagedAdapter()
    engine._eos_ids = {4}
    engine._tokenizer = SimpleNamespace(decode=lambda ids: "".join(map(str, ids)))
    layer = Mock()
    engine._model = Mock()
    engine._model.create_kv_cache.return_value = [layer]
    engine._model.side_effect = lambda tokens, offset, cache, logits_to_keep: (
        mx.arange(8)[None, None, :] == tokens[:, -1:, None] + 1
    ).astype(mx.float32)
    engine.get_kv_cache_stats = Mock(return_value=None)
    return engine


@pytest.mark.parametrize(
    "eos,limit,ignore,expected,reason",
    [
        (2, 5, False, [], "stop"),
        (4, 5, False, [2, 3], "stop"),
        (2, 3, True, [2, 3, 4], "length"),
        (4, 1, False, [2], "length"),
    ],
)
def test_native_stream(
    adapter, generation, monkeypatch, eos, limit, ignore, expected, reason
):
    """Check CLI stream delegation, host timestamps, offsets, and ownership."""
    _, runtime = generation
    spy = Mock(wraps=runtime.stream_tokens)
    monkeypatch.setattr(runtime, "stream_tokens", spy)
    adapter._eos_ids = {eos}
    result = adapter.generate([0, 1], max_new_tokens=limit, ignore_eos=ignore)
    spy.assert_called_once()
    assert result.token_ids == expected
    assert result.finish_reason == reason
    assert result.text == "".join(map(str, expected))
    trace = result.trace
    assert len(trace.token_timestamps_ns) == len(expected)
    assert len(trace.decode_forward_ns) == max(0, len(expected) - 1)
    times = [
        trace.request_start_ns,
        *trace.token_timestamps_ns,
        trace.generation_end_ns,
        trace.device_drained_ns,
        trace.request_end_ns,
        trace.cleanup_end_ns,
    ]
    assert times == sorted(times)
    offsets = [call.args[1] for call in adapter._model.call_args_list]
    steps = len(expected) + int(reason == "stop")
    assert offsets == [0, *range(2, steps + 1)]
    adapter._model.create_kv_cache.return_value[0].release.assert_called_once()


def test_cli_and_native_match(adapter, generation, monkeypatch, capsys):
    """Verify the CLI consumes the same stream and does not print EOS."""
    _, runtime = generation
    spy = Mock(wraps=runtime.stream_tokens)
    monkeypatch.setattr(runtime, "stream_tokens", spy)
    detok = SimpleNamespace(text="", reset=Mock())

    def append(token):
        """Append a decimal digit to the test tokenizer."""
        detok.last_segment = str(token)
        detok.text += detok.last_segment

    detok.add_token = append
    tokenizer = SimpleNamespace(
        encode=Mock(return_value=[0, 1]), eos_token_ids={4}, detokenizer=detok
    )
    cli_text = runtime.simple_generate_with_kv_cache(
        adapter._model, tokenizer, "prompt"
    )
    result = adapter.generate([0, 1], max_new_tokens=5, ignore_eos=False)
    assert spy.call_count == 2
    assert cli_text == capsys.readouterr().out == result.text == "23"


def test_close_and_failure(adapter, generation):
    """Release owned caches once and leave borrowed caches to their caller."""
    mx, runtime = generation
    layer = adapter._model.create_kv_cache.return_value[0]
    stream = runtime.stream_tokens(adapter._model, mx.array([0, 1]), eos_token_ids={4})
    assert next(stream) == 2
    stream.close()
    layer.release.assert_called_once()
    layer.release.reset_mock()
    adapter._model.side_effect = RuntimeError("forward failed")
    with pytest.raises(RuntimeError, match="forward failed"):
        adapter.generate([0], max_new_tokens=2)
    layer.release.assert_called_once()
    borrowed = Mock()
    with pytest.raises(RuntimeError, match="forward failed"):
        adapter.generate([0], max_new_tokens=2, cache=[borrowed])
    borrowed.release.assert_not_called()


def test_native_matrix(monkeypatch, tmp_path):
    """Keep all requested synthetic lengths, engines and repeat counts."""
    from benchmarks import main

    monkeypatch.setattr(
        main,
        "_inspect_model_tokenizer",
        Mock(
            return_value={
                "model_id": "test",
                "model_revision": "test",
                "model_config": {},
                "max_position_embeddings": 8192,
                "vocab_size": 200,
                "special_token_ids": set(),
            }
        ),
    )
    monkeypatch.setattr(main, "collect_environment_metadata", Mock(return_value={}))
    bundle = main.build_synthetic_bundle
    monkeypatch.setattr(
        main,
        "build_synthetic_bundle",
        lambda *args, **kwargs: bundle(*args, **kwargs, use_cache=False),
    )
    run = Mock(
        return_value={"raw_records": [], "summary": {"cases": [], "engines": {}}}
    )
    monkeypatch.setattr(main, "run_inference_benchmark", run)
    for name in (
        "write_json_reports",
        "write_csv_reports",
        "write_markdown_report",
        "generate_all_charts",
    ):
        monkeypatch.setattr(
            main,
            name,
            Mock(return_value=tmp_path if name == "write_markdown_report" else []),
        )

    assert (
        main.main(
            [
                "--suite",
                "quick",
                "--category",
                "inference",
                "--category",
                "native-e2e",
                "--input-len",
                "128,512,1024,2048",
                "--repeats",
                "4",
                "--dataset-repeats",
                "2",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert [call.args[0].mode for call in run.call_args_list] == [
        "controlled",
        "native_e2e",
    ]
    for call in run.call_args_list:
        config, samples = call.args
        assert config.engines == ("kestrel-paged", "mlx-lm")
        assert (config.repeats, config.dataset_repeats) == (4, 2)
        assert [len(s.prompt_token_ids) for s in samples] == [128, 512, 1024, 2048]


def test_custom_sampler_and_borrowed_cache(adapter, generation):
    """Preserve the CLI sampler contract and leave an external cache intact."""
    mx, runtime = generation
    borrowed = Mock()
    sampler = Mock(return_value=mx.array([6]))
    ids = list(
        runtime.stream_tokens(
            adapter._model,
            mx.array([0, 1]),
            max_tokens=1,
            eos_token_ids=set(),
            sampler=sampler,
            cache=[borrowed],
        )
    )
    assert ids == [6]
    logprobs = sampler.call_args.args[0]
    assert logprobs.shape == (1, 8)
    assert mx.exp(logprobs).sum().item() == pytest.approx(1.0)
    adapter._model.create_kv_cache.assert_not_called()
    borrowed.release.assert_not_called()
