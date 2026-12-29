"""Exercise bounded page pools through repeated cancellation and recovery waves."""

import gc
from importlib.util import find_spec
from pathlib import Path
import tracemalloc
from unittest.mock import patch
from weakref import WeakValueDictionary

import mlx.core as mx
import pytest

from benchmarks.metrics import collect_process_rss_bytes
from tests.serving.test_page_backends import _engines, _snapshot
from tests.serving.test_scheduling_and_backpressure import _DigitTokenizer, _paged_model
from tiny_llm.runtime.paged_kv_cache import OutOfPages
from tiny_llm.serving import SamplingParams, ServingEngine

_LIMIT = 10
_OPTIONS = dict(prefetch=True, grouped_sampling=True, prefix_cache_pages=4)


def _drained(engine):
    """Check physical pools, scheduler ownership and the prefix index together.

    Args:
        engine: Engine expected to have completed or cancelled every request.

    Returns:
        Validated logical page counts for cross-backend comparison.
    """
    assert not engine.has_pending_work()
    assert not engine._known_ids and not engine._subscribers
    stats = _snapshot(engine)[0]
    assert stats["total_pages"] <= _LIMIT
    assert stats["cached_pages"] == len(engine.prefix_cache.pages) <= 4
    assert stats["free_pages"] + stats["cached_pages"] == stats["total_pages"]
    assert len(engine.model.page_coordinator.generations) <= _LIMIT
    return stats


def _fail_decode(engine):
    """Raise after both layers write a staged batch and let stream() cancel it.

    Args:
        engine: Idle engine whose next batched decode will fail.
    """
    forward = engine.model._forward

    def fail(inputs, offsets, caches, logits_to_keep):
        """Inject a decode-only device failure before publishing the step.

        Args:
            inputs: Prefill or batched decode tokens.
            offsets: Committed sequence offsets.
            caches: Staged layer views.
            logits_to_keep: Number of logits requested by the engine.

        Returns:
            Original prefill output.

        Raises:
            RuntimeError: The two-slot decode has completed its staged writes.
        """
        result = forward(inputs, offsets, caches, logits_to_keep)
        if inputs.shape[0] == 2:
            raise RuntimeError("staged decode failure")
        return result

    with patch.object(engine.model, "_forward", fail):
        with pytest.raises(RuntimeError, match="staged decode failure"):
            engine.generate("12", SamplingParams(max_tokens=4))


def _wave(engine, wave, live=None):
    """Replay one bounded burst, retaining only value snapshots for parity.

    Args:
        engine: Two-slot engine with two-token pages and lookahead enabled.
        wave: Determines fresh prefix keys and request IDs.
        live: Optional weak registry of requests and private cache handles.

    Returns:
        Token chunks and page transitions, including intermediate cancellations.
    """
    trace = []

    def tick():
        """Check conservation across every successful scheduler transition."""
        chunks = engine.step()
        if live is not None:
            for req in (engine._pending_prefill, *engine._decode_slots):
                if req is not None:
                    for obj in (req, *req.kv_cache):
                        live[id(obj)] = obj
        trace.append((chunks, _snapshot(engine)))
        return chunks

    prefix = [10 + wave % 100, 10 + wave // 100]
    a, b, partial, *paused = [f"{wave}-{i}" for i in range(7)]
    for rid, tail in [(a, [1]), (b, [2]), (partial, [3, 4, 5, 6, 7])]:
        engine.submit_tokens(
            prefix + tail, SamplingParams(max_tokens=7), request_id=rid
        )
    for i, rid in enumerate(paused):
        engine.submit_tokens(
            [20 + i, wave % 100, 1],
            SamplingParams(max_tokens=3),
            request_id=rid,
            stream_window=1,
        )
    assert not tick()
    assert tick()[0].request_id == a
    assert {c.request_id for c in tick()} == {a, b}
    left, right = engine._decode_slots
    assert left.kv_cache[0].page_ids[0] == right.kv_cache[0].page_ids[0]
    assert {c.request_id for c in tick()} == {a, b}
    assert engine._pending_prefill.request_id == partial
    assert not engine._pending_prefill.is_prefill_done
    for rid in (partial, a):
        assert engine.cancel(rid)
        trace.append(_snapshot(engine))
    stats = engine.stats()["page_stats"]
    assert stats["pending_pages"] > 0 and stats["in_flight_refs"] > 0

    # Hold credits until both slots and the prefill slot are blocked.
    finished = []
    blocked = False
    for _ in range(32):
        if not engine.has_pending_work():
            break
        if not engine.has_runnable_work():
            if not blocked:
                assert engine.stats()["queued"] == 1
                blocked = True
            for rid in paused:
                engine.ack(rid)
        for chunk in tick():
            assert chunk.request_id not in (a, partial)
            if chunk.finish_reason:
                finished.append(chunk.request_id)
    assert blocked and sorted(finished) == sorted([b, *paused])
    trace.append(_drained(engine))

    # The failed prompt must not be published. Reuse the same pool immediately.
    with pytest.raises(OutOfPages):
        engine.generate("9" * (2 * _LIMIT + 1), SamplingParams(max_tokens=1))
    trace.append(_drained(engine))
    _fail_decode(engine)
    trace.append(_drained(engine))
    engine.submit("123", SamplingParams(max_tokens=3), request_id=a)
    assert [c.request_id for _ in range(3) for c in tick()] == [a] * 3
    trace.append(_drained(engine))
    return trace


def test_page_backend_churn_parity():
    """Compare all tokens, shared pages, generations and free lists across waves."""
    with _engines(limit=_LIMIT, **_OPTIONS) as (python, rust):
        for wave in range(12):
            assert _wave(python, wave) == _wave(rust, wave)


def _memory():
    """Sample retained allocations after deferred device work and GC finish.

    Returns:
        Process RSS and traced live Python memory, both in bytes.
    """
    mx.synchronize()
    gc.collect()
    rss, reason = collect_process_rss_bytes()
    assert rss is not None, reason
    return rss, tracemalloc.get_traced_memory()[0]


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_page_backend_retained_memory(backend):
    """Bound host growth and reject retained requests under repeated pressure.

    Args:
        backend: Python or Rust page manager selected by pytest.
    """
    extension = Path(__file__).resolve().parents[2] / "target/release/kestrel_core.so"
    if (
        backend == "rust"
        and not extension.exists()
        and find_spec("kestrel_core") is None
    ):
        pytest.skip("Build kestrel_core to check native page retention")
    model = _paged_model(max_pages=_LIMIT)
    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=2,
        max_seq_len=32,
        prefill_step=2,
        page_backend=backend,
        **_OPTIONS,
    ) as engine:
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            for wave in range(4):
                _wave(engine, wave)
            live = WeakValueDictionary()
            rss, heap = _memory()
            for wave in range(4, 28):
                _wave(engine, wave, live)
                if (wave - 3) % 8 == 0:
                    current_rss, current_heap = _memory()
                    assert not live
                    # Allow allocator arenas and MLX command buffers to fluctuate.
                    assert current_rss - rss < 32 * 1024**2
                    assert current_heap - heap < 512 * 1024
        finally:
            if not tracing:
                tracemalloc.stop()
    assert _drained(engine)["cached_pages"] == 0
