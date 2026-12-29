"""Run the same online Qwen3 requests with Python and Rust KV management."""

from contextlib import contextmanager
from copy import copy
from importlib.util import find_spec
from pathlib import Path
import random
import socket

import pytest

from tests.serving.test_scheduling_and_backpressure import _DigitTokenizer, _paged_model
from tests.serving.test_worker_ipc import _recv, _send, _start_worker_thread
from tiny_llm.runtime.paged_kv_cache import OutOfPages
from tiny_llm.serving import SamplingParams, ServingEngine
from tiny_llm.serving.worker import PROTOCOL_VERSION


@contextmanager
def _engines(*, limit=None, **options):
    """Run two independent engines with identical weights and layer limits."""
    extension = Path(__file__).resolve().parents[2] / "target/release/kestrel_core.so"
    if not extension.exists() and find_spec("kestrel_core") is None:
        pytest.skip("Build the kestrel_core Python extension to run online parity")
    model = _paged_model(page_size=2)
    model.page_pools[-1].max_pages = limit
    tokenizer = _DigitTokenizer()
    kwargs = dict(max_batch_size=2, max_seq_len=32, prefill_step=2, **options)
    with (
        ServingEngine(model, tokenizer, **kwargs) as python,
        ServingEngine(model, tokenizer, page_backend="rust", **kwargs) as rust,
    ):
        assert python.model is model and python.page_backend == "python"
        owner = rust.model.page_coordinator
        assert owner is not model.page_coordinator
        assert isinstance(owner.allocator, owner.core.PageAllocator)
        assert all(
            a is not b for a, b in zip(model.page_pools, owner.pools, strict=True)
        )
        if rust.prefix_cache:
            assert isinstance(rust.prefix_cache.pages, owner.core.PrefixTrie)
        yield python, rust
    for engine in (python, rust):
        stats = _snapshot(engine)[0]
        assert stats["free_pages"] == stats["total_pages"]
        assert stats["in_flight_refs"] == 0


def _snapshot(engine):
    """Check independent physical and logical counts, including cancelled rows."""
    stats = engine.stats()["page_stats"]
    used = sum(stats[k] for k in ("active_pages", "pending_pages", "cached_pages"))
    assert stats["total_pages"] == used + stats["free_pages"]
    if not engine.has_pending_work():
        assert stats["active_pages"] == stats["pending_pages"] == 0
        assert stats["in_flight_refs"] == 0
    owner = engine.model.page_coordinator
    pool = owner.pools[0]
    for layer in owner.pools:
        assert layer.capacity == stats["total_pages"]
        assert layer.used_page_ids == pool.used_page_ids
        assert layer.free_page_ids == pool.free_page_ids
        assert len(layer.used_page_ids) == used
        assert used + layer.num_free_pages == layer.num_pages
        assert set(layer.free_page_ids).isdisjoint(layer.used_page_ids)
    active = [
        (req.request_id, tuple(req.kv_cache[0].page_ids), req.kv_cache[0].shared_len)
        for req in [engine._pending_prefill, *engine._decode_slots]
        if req is not None
    ]
    return (
        stats,
        active,
        owner.generations.copy(),
        pool.free_page_ids.copy(),
        pool.reused_page_allocations,
    )


def _tick(pair):
    """Compare every token, text fragment, finish reason and lease transition."""
    python, rust = pair
    chunks = python.step()
    assert rust.step() == chunks
    assert _snapshot(python) == _snapshot(rust)
    return chunks


def _drain(pair):
    """Finish the trace with a bounded loop so scheduler stalls fail quickly."""
    chunks = []
    for _ in range(64):
        if not any(engine.has_pending_work() for engine in pair):
            return chunks
        chunks.extend(_tick(pair))
    pytest.fail("The engines did not drain")


def _hit(engine, tokens):
    """Probe the reusable prefix without performing fresh device writes."""
    caches = engine.model.create_kv_cache()
    try:
        return engine.prefix_cache.attach(caches, tokens)
    finally:
        for cache in caches:
            cache.release()


def test_invalid_backend_and_non_unified_model():
    """Reject unsupported configurations before admitting work."""
    with pytest.raises(ValueError, match="page_backend"):
        ServingEngine(object(), _DigitTokenizer(), page_backend="unknown")
    with pytest.raises(ValueError, match="unified"):
        ServingEngine(object(), _DigitTokenizer(), page_backend="rust")


@pytest.mark.parametrize("prefetch", [False, True])
def test_online_prefix_parent_protection_and_generation_reuse(prefetch):
    """Evict a leaf under pressure, preserve its parent and skip duplicate pages."""
    with _engines(prefix_cache_pages=2, prefetch=prefetch) as pair:
        for prompt, expected in [
            ("1234", 4),  # Cold parent and child.
            ("1234", 4),  # Recompute the last block for logits.
            ("56", 2),  # Evict 34, retaining parent 12.
            ("12345", 4),  # Rebuild 34 under the pinned 12.
        ]:
            for engine in pair:
                engine.submit_tokens(
                    list(map(int, prompt)), SamplingParams(max_tokens=1)
                )
            chunks = _drain(pair)
            assert len(chunks) == 1 and chunks[0].delta_text
            for engine in pair:
                assert _hit(engine, [1, 2, 3, 4, 5]) == expected
                assert _hit(engine, [1, 2]) == 0
                assert _snapshot(engine)[0]["cached_pages"] == 2

        for engine in pair:
            engine.submit("12346", SamplingParams(max_tokens=6))
        chunks = _tick(pair)
        assert chunks[0].token_id is not None  # Both prompt pages hit.
        assert len(chunks + _drain(pair)) == 6
        assert max(pair[1].model.page_coordinator.generations.values()) > 1


def test_inflight_cancel_shared_readers_and_late_completion():
    """Cancel a shared reader and reuse its slot before the old GPU step drains."""
    with _engines(prefix_cache_pages=2, prefetch=True, grouped_sampling=True) as pair:
        for engine in pair:
            engine.submit("123", SamplingParams(max_tokens=7), request_id="a")
            engine.submit("124", SamplingParams(max_tokens=5), request_id="b")
        assert not _tick(pair)
        assert [c.request_id for c in _tick(pair)] == ["a"]
        assert {c.request_id for c in _tick(pair)} == {"a", "b"}
        for engine in pair:
            a, b = engine._decode_slots
            assert a.kv_cache[0].page_ids[0] == b.kv_cache[0].page_ids[0]
            assert engine.cancel("a") and not engine.cancel("a")
            stats = _snapshot(engine)[0]
            assert stats["pending_pages"] == 2  # Private tail and staged page.
            assert stats["in_flight_refs"] > 0
            engine.submit("56", SamplingParams(max_tokens=4), request_id="c")
        assert _snapshot(pair[0]) == _snapshot(pair[1])
        occupied = pair[0].model.page_pools[0].used_page_ids.copy()
        chunks = _tick(pair)
        for engine in pair:
            c = engine._decode_slots[0]
            assert c.request_id == "c"
            assert occupied.isdisjoint(c.kv_cache[0].page_ids)
        chunks.extend(_drain(pair))
        assert {c.request_id for c in chunks if c.finish_reason} == {"b", "c"}
        assert all(c.request_id != "a" for c in chunks)


@pytest.mark.parametrize("prefetch", [False, True])
def test_decode_failure_rolls_back_then_serves_next_request(monkeypatch, prefetch):
    """Fail after staged writes and retry without losing the committed prefix."""
    with _engines(prefix_cache_pages=2, prefetch=prefetch) as pair:
        for engine in pair:
            forward = engine.model._forward

            def fail_decode(inputs, offsets, caches, logits_to_keep):
                """Raise after all layers write the first batched decode."""
                result = forward(inputs, offsets, caches, logits_to_keep)
                if inputs.shape[0] == 2:
                    raise RuntimeError("injected decode failure")
                return result

            with monkeypatch.context() as patch:
                patch.setattr(engine.model, "_forward", fail_decode)
                with pytest.raises(RuntimeError, match="injected decode failure"):
                    engine.generate("12", SamplingParams(max_tokens=4))
            assert not engine.has_pending_work()
            assert _snapshot(engine)[0]["cached_pages"] == 1
            assert engine.model.page_coordinator.generations == {0: 1}
            engine.submit("123", SamplingParams(max_tokens=3))
        assert len(_drain(pair)) == 3


def test_partial_prefill_cancel_and_capacity_exhaustion():
    """Never publish partial prompts or reuse pages before their final unpin."""
    with _engines(limit=2, prefix_cache_pages=3, prefetch=True) as pair:
        for engine in pair:
            engine.submit("12345", request_id="partial")
        assert not _tick(pair)
        for engine in pair:
            assert engine.cancel("partial")
            assert _snapshot(engine)[0]["cached_pages"] == 0
            with pytest.raises(OutOfPages):
                engine.generate("12345", SamplingParams(max_tokens=1))
            assert not engine.has_pending_work()
            assert _snapshot(engine)[0]["free_pages"] == 2
            engine.submit("12", SamplingParams(max_tokens=3), request_id="decode")
        _tick(pair)
        for engine in pair:
            assert engine.cancel("decode")
            assert _snapshot(engine)[0]["pending_pages"] == 2
            engine.prefix_cache.clear()
            assert len(engine.prefix_cache.pages) == 1
        assert not _drain(pair)
        for engine in pair:
            assert _snapshot(engine)[0]["cached_pages"] == 1
            engine.submit("3456", SamplingParams(max_tokens=1))
        assert len(_drain(pair)) == 1
        for engine in pair:
            assert _hit(engine, [1, 2, 3]) == 0
            assert _hit(engine, [3, 4, 5, 6, 7]) == 4


def test_no_prefix_stale_generation_cannot_drop_a_reused_page():
    """Replay a stale lease while a later request owns the same physical ID."""
    with _engines(prefetch=True) as pair:
        for engine in pair:
            engine.submit("1", SamplingParams(max_tokens=2))
        _tick(pair)
        stale = [copy(e._decode_slots[0].kv_cache[0]._leases[0]) for e in pair]
        _drain(pair)
        for engine in pair:
            engine.submit("2", SamplingParams(max_tokens=2))
        _tick(pair)
        for engine, lease in zip(pair, stale, strict=True):
            owner = engine.model.page_coordinator
            assert owner.generations == {0: 2}
            lease.drop(owner, owner.pools[0])
            assert _snapshot(engine)[0]["active_pages"] == 1
        _drain(pair)


def _worker_trace(engine):
    """Exercise worker IPC with both token IDs and text using a warm model."""
    engine.generate("1", SamplingParams(max_tokens=1))
    worker, thread, path, tmpdir = _start_worker_thread(engine)
    frames = []
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(str(path))
            buf = bytearray()
            _send(
                sock,
                {"type": "hello", "protocol_version": PROTOCOL_VERSION, "conn_gen": 1},
            )
            assert _recv(sock, buf)["type"] == "ready"
            for request in ({"prompt_tokens": [1, 2, 3]}, {"prompt": "124"}):
                _send(
                    sock,
                    {
                        "type": "submit",
                        "conn_gen": 1,
                        "request_id": "r",
                        "max_tokens": 3,
                        **request,
                    },
                )
                for _ in range(3):
                    token = _recv(sock, buf)
                    assert token["type"] == "token"
                    frames.append(token)
                finished = _recv(sock, buf)
                assert finished["type"] == "finished"
                frames.append(finished)
                _send(sock, {"type": "get_stats"})
                stats = _recv(sock, buf)["page_stats"]
                assert stats["active_pages"] == stats["pending_pages"] == 0
                assert stats["in_flight_refs"] == 0
                assert stats["cached_pages"] == 1
                assert (
                    stats["free_pages"] + stats["cached_pages"] == stats["total_pages"]
                )
                frames.append(stats)
        return frames
    finally:
        worker.stop()
        thread.join(timeout=5)
        tmpdir.cleanup()
        assert not thread.is_alive()


def test_worker_uds_token_and_text_equivalence():
    """Compare token IDs, deltas, accounting and terminal frames on the wire."""
    with _engines(prefix_cache_pages=2, prefetch=True) as pair:
        assert _worker_trace(pair[0]) == _worker_trace(pair[1])


def test_mixed_request_trace():
    """Compare 128 interleaved requests with deterministic cancellation and reuse."""
    with _engines(prefetch=True, grouped_sampling=True, prefix_cache_pages=5) as pair:
        rng = random.Random(401)
        submitted = 0
        live = set()
        for _ in range(1800):
            if submitted < 128 and pair[0].stats()["queued"] < 2:
                base = rng.choice(["123456", "1234", "123", "98", "7", "984321", "98"])
                prompt = base + str(rng.randrange(1, 9))
                params = SamplingParams(max_tokens=rng.randrange(1, 10))
                for engine in pair:
                    engine.submit(prompt, params, request_id=str(submitted))
                live.add(str(submitted))
                submitted += 1
            if live and rng.random() < 0.12:
                request_id = rng.choice(sorted(live))
                for engine in pair:
                    assert engine.cancel(request_id)
                live.remove(request_id)
                assert _snapshot(pair[0]) == _snapshot(pair[1])
            for chunk in _tick(pair):
                assert chunk.request_id in live
                if chunk.finish_reason is not None:
                    live.remove(chunk.request_id)
            if submitted == 128 and not any(e.has_pending_work() for e in pair):
                assert not live
                return
        pytest.fail("Mixed request trace did not drain")
