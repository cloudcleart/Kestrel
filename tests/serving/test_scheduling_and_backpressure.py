"""Tests for chunked prefill boundaries, 1-step lookahead, backpressure, and stopping."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
import threading
import time

import mlx.core as mx
import pytest

from tests.utils import tiny_qwen3_mlx_model
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.runtime.paged_kv_cache import OutOfPages
from tiny_llm.serving import GenerationChunk, SamplingParams, ServingEngine


class _ByteDetokenizer:
    """Streaming detokenizer that maps token IDs to UTF-8 chunks or raw bytes."""

    def __init__(self, mapping: dict[int, bytes]):
        self._mapping = mapping
        self._buf = bytearray()

    def add_token(self, token: int) -> None:
        self._buf.extend(self._mapping[int(token)])

    def finalize(self) -> None:
        pass

    @property
    def text(self) -> str:
        return self._buf.decode("utf-8", errors="replace")


class _ByteTokenizer:
    """Tokenizer supporting multi-byte UTF-8 fragments and arbitrary token lists."""

    eos_token_id = 999

    def __init__(self, vocab: dict[int, bytes], prompts: dict[str, list[int]]):
        self._vocab = vocab
        self._prompts = prompts
        self._tokenizer = vocab
        self.detokenizer = _ByteDetokenizer(vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._prompts[text])


class _ScriptedBatchModel:
    """Deterministic multi-request model with configurable per-prompt token streams."""

    num_hidden_layers = 1

    def __init__(self, sequences: dict[int, list[int]]):
        self._sequences = sequences
        self._pos: dict[int, int] = {}
        self._req_seq: dict[int, list[int]] = {}
        self.created_caches: list[_TrackedCache] = []
        self.decode_calls = 0
        self.prefill_calls = 0

    def create_kv_cache(self):
        cache = _TrackedCache()
        self.created_caches.append(cache)
        return [cache]

    def __call__(self, inputs: mx.array, offsets, kv_cache, logits_to_keep: int = 1):
        batch = inputs.shape[0]
        layer = kv_cache[0]
        if hasattr(layer, "kv_caches"):
            self.decode_calls += 1
            slot_caches = layer.kv_caches
        else:
            self.prefill_calls += 1
            slot_caches = [layer]

        logits = mx.full((batch, 1, 1024), -20.0, dtype=mx.float32)
        for row, cache in enumerate(slot_caches):
            if cache is None:
                continue
            key = id(cache)
            if key not in self._req_seq:
                first_tok = int(inputs[row, 0].item())
                self._req_seq[key] = list(self._sequences[first_tok])
                self._pos[key] = 0
            # Emit next token only on final prefill chunk or decode step.
            seq = self._req_seq[key]
            idx = self._pos[key]
            tok = seq[idx] if idx < len(seq) else 999
            if hasattr(layer, "kv_caches") or (
                isinstance(offsets, list)
                and offsets[row] + inputs.shape[1] >= cache.prompt_len
            ):
                self._pos[key] = idx + 1
            logits[row, 0, tok] = 20.0
        return logits


class _TrackedCache:
    """Minimal cache handle recording release count and optional prompt length."""

    def __init__(self) -> None:
        self.released = 0
        self.prompt_len = 0

    def materialize(self) -> None:
        pass

    def release(self) -> None:
        self.released += 1


class _DigitDetokenizer:
    """Maps integer token IDs to string digits for tiny paged Qwen3 tests."""

    def __init__(self, _inner=None) -> None:
        self.tokens: list[int] = []

    def add_token(self, token: int) -> None:
        self.tokens.append(int(token))

    def finalize(self) -> None:
        pass

    @property
    def text(self) -> str:
        return ",".join(str(t) for t in self.tokens)


class _DigitTokenizer:
    """Encodes decimal digits directly to small token IDs for tiny Qwen3."""

    eos_token_id = 999

    def __init__(self) -> None:
        self._tokenizer = object()
        self.detokenizer = _DigitDetokenizer()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [int(ch) for ch in text]


def _paged_model(*, page_size: int = 2, max_pages: int | None = None):
    model = Qwen3PagedModel(
        tiny_qwen3_mlx_model(num_hidden_layers=2),
        page_size=page_size,
        unified_pages=True,
    )
    if max_pages is not None:
        for pool in model.page_pools:
            pool.max_pages = max_pages
    return model


def test_chunked_prefill_interleaves_with_active_decode_and_respects_max_seq_len():
    model = _paged_model(page_size=4)
    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=2,
        max_seq_len=12,
        prefill_step=2,
    ) as engine:
        short_id = engine.submit("12", SamplingParams(max_tokens=5))
        engine.step()  # Short prefills and enters decode.
        long_id = engine.submit("12345678", SamplingParams(max_tokens=2))
        short_emits_during_long_prefill = 0
        long_started_output = False
        while engine.has_pending_work():
            chunks = engine.step()
            ids = {c.request_id for c in chunks}
            if long_id in ids:
                long_started_output = True
            if short_id in ids and not long_started_output:
                short_emits_during_long_prefill += 1
        assert short_emits_during_long_prefill >= 2

        # Prompt length exactly at max_seq_len must not write out of bounds or emit tokens.
        exact = engine.generate("123456789012", SamplingParams(max_tokens=4))
        assert exact.finish_reason == "length"
        assert exact.completion_tokens == 0
        assert exact.text == ""

        # Prompt length at max_seq_len - 1 emits one token and stops without decode write.
        one_left = engine.generate("12345678901", SamplingParams(max_tokens=4))
        assert one_left.finish_reason == "length"
        assert one_left.completion_tokens == 1
    assert model.page_coordinator.page_stats()["active_pages"] == 0
    assert model.page_coordinator.page_stats()["pending_pages"] == 0


def test_lookahead_cancel_a_allocate_b_then_late_complete_a():
    """Control exact order: A in-flight -> cancel A -> B allocates -> A completes late."""
    model = _paged_model(page_size=2)
    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=2,
        max_seq_len=16,
        prefill_step=2,
        prefix_cache_pages=4,
        prefetch=True,
        grouped_sampling=True,
    ) as engine:
        # Reference output for B and C without any cancellation interference.
        ref_b = engine.generate("34", SamplingParams(max_tokens=4)).text
        ref_c = engine.generate("56", SamplingParams(max_tokens=4)).text
        engine.prefix_cache.clear()

        req_a = engine.submit("123", SamplingParams(max_tokens=6))
        req_c = engine.submit("56", SamplingParams(max_tokens=4))

        # Tick 1: first prefill chunk of A ("12").
        assert engine.step() == []
        # Tick 2: final prefill chunk of A ("3"), enters slot 0, submits Step 1 for A.
        c1 = engine.step()
        assert [c.request_id for c in c1] == [req_a]
        assert engine._in_flight_decode is not None
        step1 = engine._in_flight_decode
        assert step1.step_id >= 1 and step1.predecessor_id is not None

        # Tick 3: C prefills ("56", enters slot 1), Step 1 completes for A, Step 2 submits for A + C.
        c2 = engine.step()
        assert {c.request_id for c in c2} == {req_a, req_c}
        step2 = engine._in_flight_decode
        assert step2 is not None
        assert step2.predecessor_id == step1.step_id
        assert {r.request_id for r in step2.rows} == {req_a, req_c}

        a_req = engine._decode_slots[0]
        assert a_req is not None and a_req.request_id == req_a
        a_pages = set(a_req.kv_cache[0].page_ids)

        # 1. Cancel A while Step 2 is still in flight.
        assert engine.cancel(req_a) is True
        # Duplicate cancel must be idempotent.
        assert engine.cancel(req_a) is False
        stats_after_cancel = model.page_coordinator.page_stats()
        assert stats_after_cancel["pending_pages"] >= 1
        assert stats_after_cancel["in_flight_refs"] >= len(a_pages)
        assert (
            stats_after_cancel["active_pages"]
            + stats_after_cancel["pending_pages"]
            + stats_after_cancel["cached_pages"]
            + stats_after_cancel["free_pages"]
            == stats_after_cancel["total_pages"]
        )

        # 2. Submit B ("34"); on next step, B prefills & allocates pages BEFORE Step 2 completes,
        #    occupies slot 0 (with a new slot version), and then Step 2 completes late.
        req_b = engine.submit("34", SamplingParams(max_tokens=4))
        collected = {
            req_a: [],
            req_b: [],
            req_c: [c for c in c2 if c.request_id == req_c],
        }

        # Step once: B prefills first (must NOT reuse A's pending pages),
        # enters slot 0, then Step 2 completes (A discarded, C committed, A's pending pages freed).
        c3 = engine.step()
        for chunk in c3:
            collected[chunk.request_id].append(chunk)
        assert not collected[req_a]  # A received nothing after cancel.
        b_req = engine._decode_slots[0]
        assert b_req is not None and b_req.request_id == req_b
        assert a_pages.isdisjoint(set(b_req.kv_cache[0].page_ids))

        # Drain B and C to completion.
        while engine.has_pending_work():
            for chunk in engine.step():
                collected[chunk.request_id].append(chunk)

        assert not collected[req_a]
        assert "".join(c.delta_text for c in collected[req_b]) == ref_b
        assert "".join(c.delta_text for c in collected[req_c]) == ref_c
        # Every request terminated exactly once.
        for rid in (req_b, req_c):
            terminals = [c for c in collected[rid] if c.finish_reason is not None]
            assert len(terminals) == 1

        # After all requests drain, active and pending pages must be zero.
        drained = model.page_coordinator.page_stats()
        assert drained["active_pages"] == 0
        assert drained["pending_pages"] == 0
        assert drained["in_flight_refs"] == 0

        # Clearing prefix cache frees every page.
        engine.prefix_cache.clear()
        cleared = model.page_coordinator.page_stats()
        assert cleared["cached_pages"] == 0
        assert cleared["free_pages"] == cleared["total_pages"]


def test_cancel_during_queue_prefill_decode_and_natural_finish_race():
    model = _paged_model(page_size=2)
    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=2,
        max_seq_len=16,
        prefill_step=2,
        prefix_cache_pages=4,
        prefetch=True,
    ) as engine:
        # Cancel during multi-chunk prefill must never publish prefix pages.
        prefill_req = engine.submit("12345", SamplingParams(max_tokens=3))
        queued_req = engine.submit("67890", SamplingParams(max_tokens=3))
        engine.step()  # First chunk of prefill_req.
        assert engine.cancel(queued_req) is True
        assert engine.cancel(prefill_req) is True
        assert not engine.prefix_cache.pages
        assert not engine.has_pending_work()

        # Natural finish race: once a request finishes naturally, cancel returns False.
        short_req = engine.submit("12", SamplingParams(max_tokens=1))
        chunks = engine.step()
        assert len(chunks) == 1 and chunks[0].finish_reason == "length"
        assert engine.cancel(short_req) is False

    stats = model.page_coordinator.page_stats()
    assert stats["active_pages"] == 0 and stats["pending_pages"] == 0
    assert stats["free_pages"] == stats["total_pages"]


def test_lookahead_out_of_pages_and_partial_failure_leave_no_leaks():
    model = _paged_model(page_size=2, max_pages=2)
    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=2,
        max_seq_len=16,
        prefill_step=2,
        prefetch=True,
    ) as engine:
        engine.submit("12", SamplingParams(max_tokens=6))
        engine.submit("34", SamplingParams(max_tokens=6))
        with pytest.raises(OutOfPages):
            while engine.has_pending_work():
                engine.step()
    stats = model.page_coordinator.page_stats()
    assert stats["active_pages"] == 0
    assert stats["pending_pages"] == 0
    assert stats["in_flight_refs"] == 0
    assert stats["free_pages"] == stats["total_pages"]


def test_stop_sequences_overlapping_cross_token_utf8_and_unconfirmed_usage():
    # Token IDs:
    # 1='a', 2='b', 3='c', 4='d', 5='S', 6='T', 7='O', 8='P', 9='x'
    # 10=b'\xe4', 11=b'\xb8', 12=b'\xad' -> UTF-8 '中'
    vocab = {
        1: b"a",
        2: b"b",
        3: b"c",
        4: b"d",
        5: b"S",
        6: b"T",
        7: b"O",
        8: b"P",
        9: b"x",
        10: b"\xe4",
        11: b"\xb8",
        12: b"\xad",
    }
    prompts = {
        "cross": [100],
        "overlap": [101],
        "utf8_stop": [102],
        "utf8_emit": [103],
        "partial_eof": [104],
    }
    sequences = {
        100: [1, 5, 6, 7, 8, 9, 999],  # a S T O P x EOS
        101: [1, 2, 3, 4, 999],  # a b c d EOS
        102: [9, 1, 10, 11, 12, 9, 999],  # x a <中 split 3 bytes> x EOS
        103: [1, 10, 11, 12, 2, 999],  # a <中 split 3 bytes> b EOS
        104: [1, 5, 6, 999],  # a S T EOS (partial prefix flushed on EOS)
    }

    for prefetch in (False, True):
        model = _ScriptedBatchModel(sequences)
        tok = _ByteTokenizer(vocab, prompts)
        with ServingEngine(model, tok, max_batch_size=2, prefetch=prefetch) as engine:
            # 1. Cross-token stop "STOP": triggering token 'P' is unconfirmed.
            chunks = list(
                engine.stream("cross", SamplingParams(max_tokens=16, stop=("STOP",)))
            )
            assert "".join(c.delta_text for c in chunks) == "a"
            assert chunks[-1].finish_reason == "stop"
            assert chunks[-1].token_id is None
            assert chunks[-1].completion_tokens == 4  # a, S, T, O (P not confirmed)
            assert len([c for c in chunks if c.finish_reason is not None]) == 1

            # 2. Overlapping stop strings ("abc", "bc"): earliest match at pos 0 -> "".
            res_overlap = engine.generate(
                "overlap", SamplingParams(max_tokens=16, stop=("abc", "bc"))
            )
            assert res_overlap.text == ""
            assert res_overlap.finish_reason == "stop"
            assert res_overlap.completion_tokens == 2

            # 3. UTF-8 fragmented stop string "a中": holds back 'a' and incomplete bytes.
            utf8_chunks = list(
                engine.stream("utf8_stop", SamplingParams(max_tokens=16, stop=("a中",)))
            )
            assert all("\ufffd" not in c.delta_text for c in utf8_chunks)
            assert "".join(c.delta_text for c in utf8_chunks) == "x"
            assert utf8_chunks[-1].finish_reason == "stop"
            assert utf8_chunks[-1].token_id is None

            # 4. UTF-8 fragmented normal output never leaks replacement char.
            emit_chunks = list(
                engine.stream("utf8_emit", SamplingParams(max_tokens=16, stop=("Z",)))
            )
            assert all("\ufffd" not in c.delta_text for c in emit_chunks)
            assert "".join(c.delta_text for c in emit_chunks) == "a中b"
            assert emit_chunks[-1].finish_reason == "stop"

            # 5. Unmatched suffix "ST" is flushed cleanly on EOS.
            eof_res = engine.generate(
                "partial_eof", SamplingParams(max_tokens=16, stop=("STOP",))
            )
            assert eof_res.text == "aST"
            assert eof_res.finish_reason == "stop"

        assert all(c.released == 1 for c in model.created_caches)


@pytest.mark.parametrize("window", [1, 2])
def test_backpressure_window_pauses_slow_request_and_bounds_credit(window):
    model = _paged_model(page_size=4)
    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=2,
        max_seq_len=32,
        prefill_step=4,
        prefetch=True,
        stream_window=window,
    ) as engine:
        slow_id = engine.submit("12", SamplingParams(max_tokens=12))
        fast_id = engine.submit("34", SamplingParams(max_tokens=5))

        fast_chunks: list[GenerationChunk] = []
        slow_chunks: list[GenerationChunk] = []

        # Never ack slow_id while fast_id acks every chunk immediately.
        for _ in range(30):
            chunks = engine.step()
            for chunk in chunks:
                if chunk.request_id == fast_id:
                    fast_chunks.append(chunk)
                    if chunk.finish_reason is None:
                        engine.ack(fast_id)
                elif chunk.request_id == slow_id:
                    slow_chunks.append(chunk)
            # Check credit invariant on slow_id every tick.
            slow_req = next(
                (r for r in engine._decode_slots if r and r.request_id == slow_id),
                None,
            )
            if slow_req is not None:
                assert slow_req.unacked_tokens + slow_req.reserved_steps <= window
            if fast_chunks and fast_chunks[-1].finish_reason is not None:
                break

        # Fast request completed cleanly while slow request remained bounded at W.
        assert fast_chunks[-1].finish_reason == "length"
        assert len(fast_chunks) == 5
        assert len(slow_chunks) <= window

        # Cancelling a paused slow request succeeds immediately.
        assert engine.cancel(slow_id) is True
        while engine.has_pending_work():
            assert not engine.step()

    stats = model.page_coordinator.page_stats()
    assert stats["active_pages"] == 0 and stats["pending_pages"] == 0


def test_eight_streams_cancel_one_leaves_others_unchanged():
    model = _paged_model(page_size=4)
    tok = _DigitTokenizer()
    prompts = [f"{i}{i + 1}" for i in range(1, 9)]
    params = SamplingParams(max_tokens=6)

    with ServingEngine(
        model, tok, max_batch_size=4, max_seq_len=32, prefill_step=4, prefetch=True
    ) as baseline_engine:
        expected = {
            p: baseline_engine.generate(p, params).text for p in prompts
        }

    with ServingEngine(
        model,
        tok,
        max_batch_size=4,
        max_seq_len=32,
        prefill_step=4,
        prefetch=True,
        stream_window=2,
    ) as engine:
        def run_one(idx: int, prompt: str) -> str | None:
            parts = []
            for step_i, chunk in enumerate(engine.stream(prompt, params)):
                parts.append(chunk.delta_text)
                if idx == 3 and step_i == 1:
                    return None  # Disconnect early; generator finally cancels.
            return "".join(parts)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(run_one, i, p) for i, p in enumerate(prompts)]
            outputs = [f.result() for f in futs]

        for i, (prompt, out) in enumerate(zip(prompts, outputs, strict=True)):
            if i == 3:
                assert out is None
            else:
                assert out == expected[prompt]

    stats = model.page_coordinator.page_stats()
    assert stats["active_pages"] == 0 and stats["pending_pages"] == 0


@pytest.mark.parametrize("window", [1, 2, 4])
def test_fifty_concurrent_streams_with_slow_readers_and_disconnects(window):
    vocab = {i: bytes([ord("a") + (i % 26)]) for i in range(1, 60)}
    prompts = {f"req-{i}": [i + 1] for i in range(50)}
    sequences = {i + 1: [(i + j) % 26 + 1 for j in range(10)] + [999] for i in range(50)}
    model = _ScriptedBatchModel(sequences)
    tok = _ByteTokenizer(vocab, prompts)
    rng = random.Random(42)
    disconnect_at = {i: rng.randint(1, 3) for i in range(0, 50, 5)}
    slow_ids = {i for i in range(1, 50, 7)}

    with ServingEngine(
        model,
        tok,
        max_batch_size=8,
        max_seq_len=32,
        prefill_step=4,
        prefetch=True,
        stream_window=window,
    ) as engine:
        lock = threading.Lock()
        completed_normal: dict[int, str] = {}

        def worker(idx: int) -> None:
            params = SamplingParams(max_tokens=10)
            parts = []
            for count, chunk in enumerate(engine.stream(f"req-{idx}", params), start=1):
                parts.append(chunk.delta_text)
                if idx in slow_ids:
                    time.sleep(0.002)
                if idx in disconnect_at and count >= disconnect_at[idx]:
                    return
            with lock:
                completed_normal[idx] = "".join(parts)

        with ThreadPoolExecutor(max_workers=20) as pool:
            futs = [pool.submit(worker, i) for i in range(50)]
            for f in futs:
                f.result()

        # Reconnect after disconnects and verify normal completion.
        reconnected = engine.generate("req-0", SamplingParams(max_tokens=10))
        assert len(reconnected.text) == 10
        assert reconnected.finish_reason == "length"

        for idx, text in completed_normal.items():
            assert len(text) == 10

    assert all(c.released == 1 for c in model.created_caches)
