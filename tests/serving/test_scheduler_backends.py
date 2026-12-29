"""Cross-check Rust and Python decisions through both Week 3 executors."""

from importlib.util import find_spec
from pathlib import Path

import mlx.core as mx
import pytest

from tests.serving.test_chunked_prefill import FakeTokenizer, PagedFakeModel
from tests.serving.test_continuous_batching import (
    SchedulerFakeModel,
    SchedulerFakeTokenizer,
)
from tests.serving.test_page_backend_stress import _wave
from tests.serving.test_page_backends import _snapshot, _worker_trace
from tests.serving.test_scheduling_and_backpressure import _DigitTokenizer, _paged_model
from tiny_llm.cli import batch, serve, worker
from tiny_llm.serving import SamplingParams, ServingEngine, batch_generate, scheduler

native = pytest.mark.skipif(
    not (
        Path(__file__).resolve().parents[2] / "target/release/kestrel_core.so"
    ).exists()
    and find_spec("kestrel_core") is None,
    reason="Build kestrel_core with the python feature for Rust scheduling",
)


@pytest.mark.parametrize("cli", [batch, serve, worker])
def test_scheduler_cli(cli):
    """Check that all three launch surfaces accept Rust without unified pages."""
    parser = cli.build_parser()
    assert parser.parse_args([]).scheduler_backend == "python"
    args = parser.parse_args(["--scheduler-backend", "rust"])
    assert args.scheduler_backend == "rust" and not args.unified_pages


def test_explicit_backend_errors(monkeypatch):
    """Keep Python independent of a missing or stale native module."""
    monkeypatch.setattr(scheduler, "load_core", lambda: object())
    assert isinstance(
        scheduler.make_scheduler("python", 8, 2), scheduler.PythonScheduler
    )
    with pytest.raises(ValueError, match="scheduler_backend"):
        ServingEngine(object(), object(), scheduler_backend="unknown")
    with pytest.raises(ImportError, match="Rebuild"):
        ServingEngine(object(), object(), scheduler_backend="rust")


@native
@pytest.mark.course(week=3, day=1)
@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("pages", ["python", "rust"])
def test_step_parity_with_pauses_and_id_reuse(pages, prefetch):
    """Compare every reservation, generation and emitted token with fixed weights."""

    def replay(backend):
        """Collect one bounded trace, including a cancelled and reused ID."""
        mx.random.seed(401)
        trace = []
        with ServingEngine(
            _paged_model(),
            _DigitTokenizer(),
            max_batch_size=2,
            max_seq_len=16,
            prefill_step=2,
            prefix_cache_pages=3,
            prefetch=prefetch,
            page_backend=pages,
            scheduler_backend=backend,
        ) as engine:
            assert (type(engine._scheduler).__module__ == "kestrel_core") == (
                backend == "rust"
            )
            params = SamplingParams(max_tokens=6)
            engine.submit("123", params, request_id="a")
            engine.submit("124", params, request_id="slow", stream_window=1)
            engine.submit("56", params, request_id="cancel")
            assert engine.cancel("cancel") and not engine.cancel("cancel")
            for tick in range(30):
                if tick == 3:
                    assert engine.cancel("a")
                    engine.submit("78", params, request_id="a")
                if tick >= 5:
                    engine.ack("slow")
                chunks = engine.step()
                slots = [
                    (
                        r.request_id,
                        r.generation,
                        r.offset,
                        r.unacked_tokens,
                        r.reserved_steps,
                    )
                    if r
                    else None
                    for r in [engine._pending_prefill, *engine._decode_slots]
                ]
                trace.append(
                    (
                        chunks,
                        slots,
                        engine.stats(),
                        engine.has_runnable_work(),
                        _snapshot(engine),
                    )
                )
                if not engine.has_pending_work():
                    break
            assert not engine.has_pending_work()
            assert {
                c.request_id for event in trace for c in event[0] if c.finish_reason
            } == {"a", "slow"}
        return trace

    assert replay("python") == replay("rust")


@native
@pytest.mark.course(week=3, day=2)
def test_shared_prefix_pressure_and_recovery():
    """Exercise partial prefill cancellation, paused slots, OOM and failed decode."""
    model = _paged_model(max_pages=10)
    traces = []
    for backend in ("python", "rust"):
        with ServingEngine(
            model,
            _DigitTokenizer(),
            max_batch_size=2,
            max_seq_len=32,
            prefill_step=2,
            prefetch=True,
            grouped_sampling=True,
            prefix_cache_pages=4,
            page_backend="rust",
            scheduler_backend=backend,
        ) as engine:
            traces.append(_wave(engine, 0))
    assert traces[0] == traces[1]


@native
def test_worker_frames():
    """Verify UDS text and token paths with a fixed page backend."""
    model = _paged_model()
    traces = []
    for backend in ("python", "rust"):
        with ServingEngine(
            model,
            _DigitTokenizer(),
            max_batch_size=2,
            max_seq_len=32,
            prefill_step=2,
            prefetch=True,
            prefix_cache_pages=2,
            page_backend="rust",
            scheduler_backend=backend,
        ) as engine:
            traces.append(_worker_trace(engine))
    assert traces[0] == traces[1]


@native
@pytest.mark.course(week=3, day=1)
@pytest.mark.parametrize("width", [1, 2])
def test_offline_slots_and_completion_order(width):
    """Compare slot identities and final output for full and chunked prompts."""
    traces = []
    for backend in ("python", "rust"):
        model = SchedulerFakeModel()
        results = batch_generate(
            model,
            SchedulerFakeTokenizer(),
            ["a", "bb", "c", "bb"],
            batch_size=width,
            prefill_step=width,
            scheduler_backend=backend,
        )
        traces.append((results, model.prefill_records, model.active_slots))
    assert traces[0] == traces[1]


@native
@pytest.mark.course(week=3, day=2)
@pytest.mark.parametrize("fail", [None, "prefill", "materialize", "decode"])
def test_offline_tail_and_cleanup(fail):
    """Check a short tail and release every cache on device errors."""
    model = PagedFakeModel(fail_at=fail)
    options = dict(
        batch_size=1, prefill_step=3, max_seq_len=9, scheduler_backend="rust"
    )
    if fail:
        with pytest.raises(RuntimeError, match="injected"):
            batch_generate(model, FakeTokenizer(), ["1"], **options)
    else:
        assert batch_generate(model, FakeTokenizer(), ["1234567"], **options) == [
            (0, "11")
        ]
        assert model.calls == [(0, 3), (3, 3), (6, 1), (7, 1)]
    assert not model.pool.used_page_ids


@native
def test_stateful_scheduler_parity_and_id_reuse():
    """Verify O(1) cancel + ID reuse and stateful slot transitions across backends."""
    schedulers = [scheduler.make_scheduler(b, 16, 4, 3) for b in ("python", "rust")]
    for s in schedulers:
        for i in range(100):
            s.enqueue(f"q-{i}", i)
            if i % 2 == 0:
                assert s.cancel(f"q-{i}")
        s.enqueue("q-0", 999)
        assert len(s) == 51
        admitted = []
        while (item := s.admit(False)) is not None:
            admitted.append(item)
        assert admitted[0] == 1 and admitted[-2] == 99 and admitted[-1] == 999

        assert not s.has_runnable_decode()
        s0 = s.admit_slot(4, 10, 1, 3, 0, 0, 1, False)
        s1 = s.admit_slot(5, 20, 0, 2, 0, 0, None, False)
        assert (s0, s1) == (0, 1)
        assert s.plan_decode_slots() == ([0, 1], [10, 20, 0], [4, 5, 0])
        s.reserve_slots([0, 1])
        assert s.plan_decode_slots() == ([1], [0, 20, 0], [0, 5, 0])
        s.unreserve_slots([0, 1])
        s.update_slot(0, 5, 11, 2, 1, False)
        s.release_slot(1)
        assert not s.has_runnable_decode()
        s.ack_slot(0, 1)
        assert s.has_runnable_decode()
        assert s.plan_decode_slots() == ([0], [11, 0, 0], [5, 0, 0])
        s.clear_slots()
        assert not s.has_runnable_decode()


@native
def test_unified_prefill_avoids_redundant_materialize(monkeypatch):
    """Unified prefill already evaluates all layer buffers in PageCoordinator.run."""
    model = _paged_model()
    eval_calls = 0
    real_eval = mx.eval

    def counting_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", counting_eval)
    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=2,
        max_seq_len=16,
        prefill_step=2,
        prefetch=True,
        grouped_sampling=True,
        page_backend="rust",
        scheduler_backend="rust",
    ) as engine:
        engine.submit("1234", SamplingParams(max_tokens=3))
        while engine.has_pending_work():
            engine.step()
    # 2 prefill chunks (2 evals in PageCoordinator.run) + 2 decode steps (2 evals) = 4.
    assert eval_calls == 4
