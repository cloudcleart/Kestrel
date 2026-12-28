"""Coverage for concurrent prompt replay and its request-level metrics."""

import pytest

from benchmarks.prefix_concurrency import burst, sessions, setup, summary
from tests.utils import tiny_qwen3_mlx_model
from tiny_llm.runtime.paged_kv_cache import OutOfPages
from tests.integration.test_prefix_cache import _Tokenizer


def test_request_weighting_and_overlapping_time():
    rows = [
        dict(session=i, n=n, hit=hit, start=i * 1_000_000, queue=0, ttft=t, total=t + 1)
        for i, n, hit, t in [(0, 200, 128, 9), (2, 160, 0, 3)]
    ]
    report = summary(
        [
            dict(
                rows=rows,
                evictions=1,
                retained=1,
                capacity=4,
                pool_mib=56,
                peak=3,
                active=2,
            )
        ]
    )
    assert report["requests_per_s"] == 200
    assert report["hit_pct"] == 50
    assert report["frequent_pct"] == 100 and report["rotating_pct"] == 0
    assert report["token_pct"] == 35.56
    assert report["ttft_p99"] == 8.94


def requests(wave):
    return [(s, str(s) * 128 + "123", 131) for s in sessions(wave)]


@pytest.mark.parametrize("index_only,expected_hits", [(True, 2), (False, 4)])
def test_pool_budget_limits_prefix_reuse(index_only, expected_hits):
    with setup(
        tiny_qwen3_mlx_model(), _Tokenizer(), 8, index_only=index_only
    ) as engine:
        results = [burst(engine, requests(i), i) for i in range(4)]
        assert sum(r["hit"] > 0 for r in results[-1]["rows"]) == expected_hits
        assert results[-1]["active"] == 4
        assert results[-1]["evictions"] == (2 if index_only else 0)
        assert results[0]["capacity"] == 8
        assert results[-1]["capacity"] == (8 if index_only else 12)
        assert results[-1]["retained"] == (4 if index_only else 8)
        assert all(
            p.copied_pages_on_growth == (4 if index_only else 12)
            for p in engine.model.page_pools
        )
    assert all(not pool.used_page_ids for pool in engine.model.page_pools)


def test_active_pages_cannot_be_reclaimed_under_pressure():
    engine = setup(tiny_qwen3_mlx_model(), _Tokenizer(), 8, 0)
    for pool in engine.model.page_pools:
        pool.max_pages = 7
    with engine:
        with pytest.raises(OutOfPages):
            burst(engine, requests(0), 0)
        assert len(engine.model.page_pools[0].used_page_ids) == 7
        assert all(p.readers for p in engine.prefix_cache.pages.values())
    assert all(not pool.used_page_ids for pool in engine.model.page_pools)
