"""Unit tests for runtime.sampler and serving.ServingEngine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import pytest

from tiny_llm.runtime.kv_cache import TinyKvCache
from tiny_llm.runtime.sampler import make_sampler
from tiny_llm.serving import (
    BatchingKvCache,
    GenerationChunk,
    SamplingParams,
    ServingEngine,
)


class _TrackingCache(TinyKvCache):
    """Minimal request cache recording materialize() and release() calls."""

    def __init__(self) -> None:
        self.materialized = 0
        self.released = 0

    def update_and_fetch(self, key, value, mask_length=None, mask=None):
        return key, value, 1, mask

    def materialize(self) -> None:
        self.materialized += 1

    def release(self) -> None:
        self.released += 1


class _FakeDetokenizer:
    """Character-level detokenizer mapping token IDs to single characters."""

    _CHARS = {
        1: "a",
        2: "b",
        3: "c",
        4: "d",
        5: "S",
        6: "T",
        7: "O",
        8: "P",
        9: "x",
    }

    def __init__(self, _inner=None) -> None:
        self.tokens: list[int] = []

    def add_token(self, token: int) -> None:
        self.tokens.append(int(token))

    def finalize(self) -> None:
        pass

    @property
    def text(self) -> str:
        return "".join(self._CHARS.get(tok, str(tok)) for tok in self.tokens)


class _FakeTokenizer:
    """Deterministic toy tokenizer with chat template support."""

    eos_token_id = 99

    def __init__(self) -> None:
        self._tokenizer = object()
        self.detokenizer = _FakeDetokenizer()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        mapping = {
            "p1": [10],
            "p2": [20, 21],
            "p3": [30, 31, 32],
            "stop_demo": [40],
            "long_demo": [50],
            "chat:hi": [10],
        }
        if text in mapping:
            return list(mapping[text])
        if not text:
            return []
        return [10]

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        return "chat:" + messages[-1]["content"]


class _FakeModel:
    """Deterministic transition-table model tracking cache lifecycle and batch calls."""

    num_hidden_layers = 2

    def __init__(self) -> None:
        self.created_caches: list[_TrackingCache] = []
        self.batched_calls = 0
        self._next = {
            # p1: 10 -> 1(a) -> 2(b) -> EOS(99)
            10: 1,
            1: 2,
            2: 99,
            # p2: [20, 21] -> 3(c) -> 4(d) -> EOS(99)
            20: 99,
            21: 3,
            3: 4,
            4: 99,
            # p3: [30, 31, 32] -> 9(x) -> EOS(99)
            30: 99,
            31: 99,
            32: 9,
            9: 99,
            # stop_demo: 40 -> 1(a) -> 5(S) -> 6(T) -> 7(O) -> 8(P) -> 9(x) -> EOS
            40: 1,
            5: 6,
            6: 7,
            7: 8,
            8: 9,
            # long_demo: 50 -> 50 -> 50 ... (infinite until max_tokens)
            50: 50,
        }

    def create_kv_cache(self) -> list[_TrackingCache]:
        caches = [_TrackingCache() for _ in range(self.num_hidden_layers)]
        self.created_caches.extend(caches)
        return caches

    def __call__(self, inputs: mx.array, offsets, kv_cache, logits_to_keep: int = 1):
        if isinstance(kv_cache[0], BatchingKvCache):
            self.batched_calls += 1
        batch = inputs.shape[0]
        logits = mx.full((batch, 1, 100), -20.0, dtype=mx.float32)
        for row, tok in enumerate(inputs[:, -1].tolist()):
            if tok in self._next:
                target = self._next[tok]
            else:
                target = 99
            # Make p1 vs stop_demo distinguishable after token 1 via offset?
            logits[row, 0, target] = 20.0
        return logits


class _StopDemoModel(_FakeModel):
    """Emits a -> S -> T -> O -> P -> x -> EOS from prompt token 40."""

    def __init__(self) -> None:
        super().__init__()
        self._next[1] = 5


def test_sampler_greedy_top_k_and_top_p():
    logprobs = mx.array([-10.0, -0.1, -0.2, -5.0, -10.0], dtype=mx.float32)
    greedy = make_sampler(temp=0.0)
    assert int(greedy(logprobs).item()) == 1

    mx.random.seed(42)
    top_k_sampler = make_sampler(temp=1.0, top_k=2)
    draws = {int(top_k_sampler(logprobs).item()) for _ in range(30)}
    assert draws.issubset({1, 2})

    mx.random.seed(42)
    # Token 1 has ~0.52 prob, token 2 has ~0.47 prob; top_p=0.5 keeps only token 1.
    top_p_narrow = make_sampler(temp=1.0, top_p=0.5)
    assert {int(top_p_narrow(logprobs).item()) for _ in range(15)} == {1}

    # Batched 2D logprobs work as well.
    batched = mx.stack([logprobs, mx.array([-10.0, -10.0, -0.1, -10.0, -10.0])])
    assert greedy(batched).tolist() == [1, 2]

    with pytest.raises(ValueError, match="temp"):
        make_sampler(temp=-0.1)
    with pytest.raises(ValueError, match="top_p"):
        make_sampler(temp=1.0, top_p=0.0)
    with pytest.raises(ValueError, match="top_k"):
        make_sampler(temp=1.0, top_k=0)


def test_serving_engine_continuous_batching_reuses_slots_and_releases_caches():
    model = _FakeModel()
    tokenizer = _FakeTokenizer()
    engine = ServingEngine(model, tokenizer, max_batch_size=2, prefill_step=2)

    id1 = engine.submit("p1")
    id2 = engine.submit("p2")
    id3 = engine.submit("p3")

    collected: dict[str, list[GenerationChunk]] = {id1: [], id2: [], id3: []}
    while engine.has_pending_work():
        for chunk in engine.step():
            collected[chunk.request_id].append(chunk)

    assert "".join(c.delta_text for c in collected[id1]) == "ab"
    assert "".join(c.delta_text for c in collected[id2]) == "cd"
    assert "".join(c.delta_text for c in collected[id3]) == "x"
    assert all(collected[rid][-1].finish_reason == "stop" for rid in (id1, id2, id3))
    assert model.batched_calls > 0
    assert all(cache.released == 1 for cache in model.created_caches)


def test_submit_tokens_output_mode_is_per_request():
    """Keep text by default and honor stops alongside a token-only request."""
    with ServingEngine(_StopDemoModel(), _FakeTokenizer(), max_batch_size=3) as engine:
        params = SamplingParams(max_tokens=5)
        default = engine.submit_tokens([40], params)
        raw = engine.submit_tokens([40], params, detokenize=False)
        stopped = engine.submit_tokens(
            [40], SamplingParams(max_tokens=5, stop=("STOP",)), detokenize=False
        )
        chunks = {default: [], raw: [], stopped: []}
        while engine.has_pending_work():
            for chunk in engine.step():
                chunks[chunk.request_id].append(chunk)

    assert "".join(c.delta_text for c in chunks[default]) == "aSTOP"
    assert all(c.delta_text == "" for c in chunks[raw])
    for rid in (default, raw):
        assert [c.token_id for c in chunks[rid]] == [1, 5, 6, 7, 8]
        assert chunks[rid][-1].finish_reason == "length"
        assert chunks[rid][-1].completion_tokens == 5
    assert "".join(c.delta_text for c in chunks[stopped]) == "a"
    assert chunks[stopped][-1].finish_reason == "stop"
    assert chunks[stopped][-1].completion_tokens == 4


def test_token_only_context_limit_and_cancellation():
    """Skip detokenizer construction even for a full prompt or cancelled decode."""
    model = _FakeModel()
    with ServingEngine(model, object(), max_seq_len=3) as engine:
        full = engine.submit_tokens([30, 31, 32], detokenize=False)
        assert engine.step() == [GenerationChunk(full, "", None, "length", 3, 0)]
        active = engine.submit_tokens([50], detokenize=False, stream_window=1)
        queued = engine.submit_tokens([10], detokenize=False)
        assert engine.step() == [GenerationChunk(active, "", 50, None, 1, 1)]
        assert engine.cancel(queued)
        assert engine.cancel(active)
        assert not engine.has_pending_work()
        assert all(cache.released == 1 for cache in model.created_caches)


def test_submit_tokens_stop_visible_only_on_finalize():
    """Exclude a stop trigger that becomes visible at the length limit."""

    class _BufferedDetokenizer(_FakeDetokenizer):
        """Expose the last character only when the stream is flushed."""

        flushed = False

        def finalize(self):
            """Make buffered text available for stop matching."""
            self.flushed = True

        @property
        def text(self):
            """Return the currently visible prefix."""
            return super().text if self.flushed else super().text[:-1]

    tokenizer = _FakeTokenizer()
    tokenizer.detokenizer = _BufferedDetokenizer()
    with ServingEngine(_StopDemoModel(), tokenizer) as engine:
        rid = engine.submit_tokens(
            [40], SamplingParams(max_tokens=5, stop=("STOP",)), detokenize=False
        )
        chunks = []
        while engine.has_pending_work():
            chunks.extend(engine.step())
        assert "".join(c.delta_text for c in chunks) == "a"
        assert chunks[-1] == GenerationChunk(rid, "", None, "stop", 1, 4)


def test_serving_engine_respects_max_tokens_and_stop_sequences():
    model = _StopDemoModel()
    tokenizer = _FakeTokenizer()
    engine = ServingEngine(model, tokenizer, max_batch_size=2)

    # Stop sequence "STOP" should never leak any prefix of "STOP" in streamed deltas.
    chunks = list(engine.stream("stop_demo", SamplingParams(max_tokens=16, stop=("STOP",))))
    assert "".join(c.delta_text for c in chunks) == "a"
    assert chunks[-1].finish_reason == "stop"

    # max_tokens caps infinite generation cleanly with finish_reason="length".
    result = engine.generate("long_demo", SamplingParams(max_tokens=4))
    assert result.finish_reason == "length"
    assert result.completion_tokens == 4
    assert all(cache.released == 1 for cache in model.created_caches)


def test_serving_engine_cancel_releases_queued_and_active_caches():
    model = _FakeModel()
    tokenizer = _FakeTokenizer()
    engine = ServingEngine(model, tokenizer, max_batch_size=2, prefill_step=1)

    req_active = engine.submit("long_demo", SamplingParams(max_tokens=20))
    req_queued = engine.submit("p2")
    # Advance one step so req_active enters a decode slot while req_queued stays queued.
    engine.step()

    assert engine.cancel(req_queued) is True
    assert engine.cancel(req_queued) is False
    assert engine.cancel(req_active) is True
    assert not engine.has_pending_work()
    assert all(cache.released == 1 for cache in model.created_caches)


def test_serving_engine_concurrent_streams_and_chat():
    model = _FakeModel()
    tokenizer = _FakeTokenizer()
    engine = ServingEngine(model, tokenizer, max_batch_size=2)

    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(engine.generate, "p1")
        f2 = pool.submit(engine.generate, "p2")
        f3 = pool.submit(engine.generate, "p3")
        r1, r2, r3 = f1.result(), f2.result(), f3.result()

    assert (r1.text, r2.text, r3.text) == ("ab", "cd", "x")
    chat = engine.generate_chat([{"role": "user", "content": "hi"}])
    assert chat.text == "ab"
    assert chat.finish_reason == "stop"
    assert all(cache.released == 1 for cache in model.created_caches)
