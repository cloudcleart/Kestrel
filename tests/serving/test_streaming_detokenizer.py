"""Check streaming isolation and vocabulary reuse without downloading weights."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

from mlx_lm.tokenizer_utils import (
    BPEStreamingDetokenizer,
    SPMStreamingDetokenizer,
    TokenizerWrapper,
)
import pytest

from tests.serving.test_scheduling_and_backpressure import (
    _ByteTokenizer,
    _DigitDetokenizer,
    _ScriptedBatchModel,
)
from tiny_llm.serving import SamplingParams, ServingEngine


def _wrapper():
    """Build an mlx-lm BPE wrapper with one ID per byte.

    Returns:
        A wrapper with real byte decoding and single-character test prompts.
    """
    BPEStreamingDetokenizer.make_byte_decoder()
    vocab = dict(BPEStreamingDetokenizer._byte_decoder)
    inner = SimpleNamespace(
        vocab=vocab,
        get_vocab=vocab.copy,
        chat_template=None,
        clean_up_tokenization_spaces=True,
        eos_token_id=999,
        encode=lambda text, **kwargs: list(text.encode()),
    )
    return TokenizerWrapper(inner, BPEStreamingDetokenizer)


@pytest.mark.parametrize("prefetch", [False, True])
def test_interleaved_streams_match_isolated_utf8_and_stop(prefetch):
    """Exercise partial UTF-8, trailing space flush and stops across concurrent streams."""
    sequences = {65: list("猫!ENDx".encode()), 66: list("🦊?EN ".encode())}
    params = SamplingParams(max_tokens=12, stop=("END",))

    def run(engine, prompt, barrier=None):
        """Collect every delta, forcing both streams to be live before draining."""
        stream = engine.stream(prompt, params, request_id=prompt)
        first = next(stream)
        if barrier is not None:
            barrier.wait(timeout=10)
        return [first, *stream]

    expected = {}
    for prompt in "AB":
        with ServingEngine(_ScriptedBatchModel(sequences), _wrapper()) as engine:
            expected[prompt] = run(engine, prompt)
    assert "".join(c.delta_text for c in expected["A"]) == "猫!"
    assert "".join(c.delta_text for c in expected["B"]) == "🦊?EN "
    with (
        ServingEngine(
            _ScriptedBatchModel(sequences),
            _wrapper(),
            max_batch_size=2,
            prefetch=prefetch,
        ) as engine,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        barrier = Barrier(2)
        futures = {p: pool.submit(run, engine, p, barrier) for p in "AB"}
        assert {p: f.result(timeout=15) for p, f in futures.items()} == expected
        assert not engine.has_pending_work()


def test_bpe_constructed_once_and_only_when_text_is_needed(monkeypatch):
    """Count vocabulary builds and inspect both live streams during admission."""
    builds = []
    init = BPEStreamingDetokenizer.__init__

    def count(instance, tokenizer):
        """Record each invocation of the real vocabulary constructor."""
        builds.append(instance)
        init(instance, tokenizer)

    monkeypatch.setattr(BPEStreamingDetokenizer, "__init__", count)
    model = _ScriptedBatchModel({65: list(b"first"), 66: list(b"second")})
    with ServingEngine(model, _wrapper(), max_batch_size=2) as engine:
        engine.submit_tokens([65], SamplingParams(max_tokens=1), detokenize=False)
        assert engine.step()[0].delta_text == ""
        assert not builds
        engine.submit_tokens([65], SamplingParams(stop=("st",)), detokenize=False)
        engine.submit_tokens([66])
        chunks = engine.step() + engine.step()
        left, right = [r.detokenizer for r in engine._decode_slots]
        assert len(builds) == 1
        assert left is not right and left.tokens is not right.tokens
        assert left.tokenmap is right.tokenmap
        assert isinstance(left.tokenmap, tuple)
        while engine.has_pending_work():
            chunks.extend(engine.step())
        assert (
            "".join(
                c.delta_text for c in chunks if c.request_id == chunks[0].request_id
            )
            == "fir"
        )
        assert engine.generate("B").text == "second"
        assert len(builds) == 1
    with ServingEngine(model, _wrapper()) as other:
        assert other.generate("A").text == "first"
        assert len(builds) == 2


def test_spm_respects_wrapper_configuration():
    """Keep the wrapper's non-default leading-space behavior on every request."""
    vocab = {"▁hello": 0}
    tokenizer = TokenizerWrapper(
        SimpleNamespace(
            vocab=vocab, get_vocab=vocab.copy, chat_template=None, eos_token_id=999
        ),
        partial(SPMStreamingDetokenizer, trim_space=False),
    )
    with ServingEngine(_ScriptedBatchModel({1: [0]}), tokenizer) as engine:
        for _ in range(2):
            engine.submit_tokens([1], SamplingParams(max_tokens=1))
            assert engine.step()[0].delta_text == " hello"


@pytest.mark.parametrize(
    ("tokenizer", "expected"),
    [
        (SimpleNamespace(detokenizer=_DigitDetokenizer(), eos_token_id=999), "1,2"),
        (
            Mock(
                spec=TokenizerWrapper,
                detokenizer=_DigitDetokenizer(),
                eos_token_ids={999},
            ),
            "1,2",
        ),
        (_ByteTokenizer({1: b"x", 2: b"y"}, {}), "xy"),
    ],
)
def test_custom_prototypes_remain_independent(tokenizer, expected):
    """Preserve both no-argument and inner-tokenizer constructors for mocks."""
    with ServingEngine(_ScriptedBatchModel({7: [1, 2]}), tokenizer) as engine:
        requests = [engine.submit_tokens([7]) for _ in range(2)]
        text = dict.fromkeys(requests, "")
        while engine.has_pending_work():
            for chunk in engine.step():
                text[chunk.request_id] += chunk.delta_text
        assert list(text.values()) == [expected, expected]
        assert tokenizer.detokenizer.text == ""
