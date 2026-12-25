"""Mixed active rows and slot lifecycle checks."""

import mlx.core as mx
import pytest

from tiny_llm.runtime.sampler import make_sampler
from tiny_llm.serving import SamplingParams, ServingEngine
from tiny_llm.serving.engine import _sample_next_tokens
from tests.serving.test_serving_engine import _FakeModel, _FakeTokenizer


def test_mixed_sampling_preserves_holes_and_row_parameters():
    """Retain request order even when active slots are noncontiguous."""

    def forward(*args, **kwargs):
        """Return three rows, two of which are active."""
        return mx.array([[[0.0, 9.0, 2.0]], [[9.0, 0.0, 1.0]], [[0.0, 1.0, 8.0]]])

    for last in [
        make_sampler(),
        make_sampler(temp=0.7, top_k=1, top_p=0.9, compact=False),
    ]:
        assert _sample_next_tokens(
            forward,
            mx.zeros((3, 1)),
            [1, 0, 3],
            [],
            [make_sampler(), None, last],
            grouped=True,
        ) == [1, 0, 2]


@pytest.mark.parametrize("grouped", [False, True])
def test_mixed_prefill_cancel_and_reuse(grouped):
    """A reused slot must not deliver output from its previous occupant."""
    model = _FakeModel()
    with ServingEngine(
        model,
        _FakeTokenizer(),
        max_batch_size=2,
        prefill_step=1,
        grouped_sampling=grouped,
    ) as engine:
        active = engine.submit("long_demo", SamplingParams(max_tokens=20))
        engine.step()
        second = engine.submit(
            "p2", SamplingParams(temperature=0.7, top_k=1, top_p=0.9)
        )
        engine.step()
        assert engine.cancel(active)
        third = engine.submit("p3")
        events = []
        while engine.has_pending_work():
            events.extend(engine.step())
        assert {c.request_id for c in events} == {second, third}
        assert "".join(c.delta_text for c in events if c.request_id == second) == "cd"
        assert "".join(c.delta_text for c in events if c.request_id == third) == "x"
    assert all(c.released == 1 for c in model.created_caches)
