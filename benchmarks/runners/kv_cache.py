"""Specialized KV Cache benchmark runner: page boundaries, context growth, and lifecycle."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import statistics
import time
from typing import Any, Sequence

from benchmarks.metrics.latency import compute_latency_summary
from benchmarks.metrics.memory import (
    BYTES_PER_MIB,
    capture_memory_snapshot,
    compute_kv_fragmentation,
    compute_memory_amplification,
    reset_mlx_peak_memory,
)


@dataclass(frozen=True)
class KvCacheBenchConfig:
    """
    Configuration for Kestrel KV Cache specialized benchmarks.

    Attributes:
        page_size: Physical page size in tokens (default ``128``).
        num_layers: Number of Transformer layers simulated (Qwen3-0.6B: 28, 4B: 36).
        num_query_heads: Number of query attention heads.
        num_kv_heads: Number of KV heads for GQA.
        head_dim: Attention head dimension.
        max_boundary_context: Upper context length bound for boundary sweep.
        growth_contexts: Context lengths evaluated in the context-growth sweep.
        decode_steps: Fixed decode steps measured at each context length.
        warmup_steps: Warmup iterations for operator attention timing.
        lifecycle_cycles: Repeated allocate/use/release cycles for leak verification.
        seed: Random seed.
    """

    page_size: int = 128
    num_layers: int = 28
    num_query_heads: int = 16
    num_kv_heads: int = 8
    head_dim: int = 128
    max_boundary_context: int = 2048
    growth_contexts: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096)
    decode_steps: int = 16
    warmup_steps: int = 2
    lifecycle_cycles: int = 10
    seed: int = 42


def compute_page_boundaries(
    page_size: int,
    *,
    max_context: int = 2048,
) -> list[int]:
    """
    Dynamically generates boundary test lengths ``{m - 1, m, m + 1}`` around page multiples.

    For ``page_size = 128`` and ``max_context = 2048``, generates powers-of-two multiples:
    ``127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049``.

    Args:
        page_size: Positive page size in token slots.
        max_context: Maximum base multiple to include.

    Returns:
        Sorted list of unique positive boundary token lengths.

    Raises:
        ValueError: If ``page_size <= 0`` or ``max_context < page_size``.
    """
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if max_context < page_size:
        raise ValueError(
            f"max_context ({max_context}) must be >= page_size ({page_size})"
        )
    points: set[int] = set()
    multiple = page_size
    while multiple <= max_context:
        for delta in (-1, 0, 1):
            val = multiple + delta
            if val > 0:
                points.add(val)
        multiple *= 2
    return sorted(points)


def _run_page_boundary_mode(
    cfg: KvCacheBenchConfig,
    *,
    fresh_pool: bool,
) -> list[dict[str, Any]]:
    """
    Measures page-boundary crossings with either fresh pools or pre-warmed reused pools.

    Testing fresh pools separately prevents warmup from pre-expanding backing
    tensors and hiding geometric pool-growth copy costs.
    """
    import mlx.core as mx
    from tiny_llm.kernels.attention import paged_attention
    from tiny_llm.runtime.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool

    mx.random.seed(cfg.seed)
    scale = cfg.head_dim**-0.5
    boundaries = compute_page_boundaries(
        cfg.page_size, max_context=cfg.max_boundary_context
    )
    # Single-layer representative query & token KV tensors (replicated across layers for memory accounting).
    q = mx.random.normal((1, cfg.num_query_heads, 1, cfg.head_dim)).astype(mx.bfloat16)
    k_one = mx.random.normal((1, cfg.num_kv_heads, 1, cfg.head_dim)).astype(mx.bfloat16)
    v_one = mx.random.normal((1, cfg.num_kv_heads, 1, cfg.head_dim)).astype(mx.bfloat16)
    mx.eval(q, k_one, v_one)
    mx.synchronize()

    shared_pool = TinyKvPagedPool(page_size=cfg.page_size)
    if not fresh_pool:
        # Warm the pool up to max boundary size + 1 token, then release so pages are reusable.
        warm_cache = TinyKvPagedCache(pool=shared_pool)
        max_len = max(boundaries)
        k_warm = mx.zeros((1, cfg.num_kv_heads, max_len, cfg.head_dim), dtype=mx.bfloat16)
        v_warm = mx.zeros((1, cfg.num_kv_heads, max_len, cfg.head_dim), dtype=mx.bfloat16)
        mx.eval(k_warm, v_warm)
        warm_cache.update_and_fetch_paged(k_warm, v_warm)
        warm_cache.materialize()
        warm_cache.release()
        mx.synchronize()

    results: list[dict[str, Any]] = []
    for target_len in boundaries:
        pool = TinyKvPagedPool(page_size=cfg.page_size) if fresh_pool else shared_pool
        cache = TinyKvPagedCache(pool=pool)

        # Prefill up to target_len - 1 tokens, then measure crossing into target_len
        # plus 4 steps around the boundary to isolate ITL spikes.
        prefix_len = max(0, target_len - 1)
        if prefix_len > 0:
            k_pre = mx.zeros(
                (1, cfg.num_kv_heads, prefix_len, cfg.head_dim), dtype=mx.bfloat16
            )
            v_pre = mx.zeros(
                (1, cfg.num_kv_heads, prefix_len, cfg.head_dim), dtype=mx.bfloat16
            )
            mx.eval(k_pre, v_pre)
            cache.update_and_fetch_paged(k_pre, v_pre)
            cache.materialize()
            mx.synchronize()

        growths_before = pool.storage_growths
        copied_before = pool.copied_bytes_on_growth
        allocs_before = pool.num_allocated_pages + pool.reused_page_allocations
        reset_mlx_peak_memory()
        mx.synchronize()

        # Step landing on target_len (e.g., 127 -> 128 or 128 -> 129)
        t_alloc0 = time.perf_counter_ns()
        metadata = cache.update_and_fetch_paged(k_one, v_one)
        mx.eval(metadata.key_pages, metadata.value_pages)
        mx.synchronize()
        t_alloc1 = time.perf_counter_ns()

        t_attn0 = time.perf_counter_ns()
        out = paged_attention(
            q,
            metadata.key_pages,
            metadata.value_pages,
            metadata.block_table,
            metadata.context_lens,
            metadata.page_size,
            scale=scale,
        )
        mx.eval(out)
        mx.synchronize()
        t_attn1 = time.perf_counter_ns()

        boundary_step_ms = (t_attn1 - t_alloc0) / 1_000_000.0
        update_ms = (t_alloc1 - t_alloc0) / 1_000_000.0
        attn_ms = (t_attn1 - t_attn0) / 1_000_000.0

        # Measure 3 subsequent non-boundary steps as local ITL baseline.
        post_step_ms: list[float] = []
        for _ in range(3):
            s0 = time.perf_counter_ns()
            md = cache.update_and_fetch_paged(k_one, v_one)
            step_out = paged_attention(
                q,
                md.key_pages,
                md.value_pages,
                md.block_table,
                md.context_lens,
                md.page_size,
                scale=scale,
            )
            mx.eval(step_out)
            mx.synchronize()
            s1 = time.perf_counter_ns()
            post_step_ms.append((s1 - s0) / 1_000_000.0)

        snap = capture_memory_snapshot(synchronize=True)
        # Compute stats at exact target_len before the 3 probe steps were added
        # by scaling single-layer pool stats to full model layer count for interpretability.
        allocated_layer = int(pool.storage_nbytes)
        bytes_per_token_layer = 2 * cfg.num_kv_heads * cfg.head_dim * 2
        used_layer = target_len * bytes_per_token_layer
        baseline_post_ms = statistics.median(post_step_ms) if post_step_ms else boundary_step_ms
        itl_spike_ratio = boundary_step_ms / baseline_post_ms if baseline_post_ms > 0 else 1.0

        results.append(
            {
                "pool_mode": "fresh_pool" if fresh_pool else "reused_pool",
                "target_context_len": target_len,
                "is_page_boundary_crossing": (target_len % cfg.page_size == 1),
                "is_page_full": (target_len % cfg.page_size == 0),
                "kv_update_ms": update_ms,
                "attention_ms": attn_ms,
                "total_step_ms": boundary_step_ms,
                "post_step_median_ms": baseline_post_ms,
                "itl_spike_ratio": itl_spike_ratio,
                "step_growth_count": pool.storage_growths - growths_before,
                "total_pool_growths": pool.storage_growths,
                "step_copied_bytes": pool.copied_bytes_on_growth - copied_before,
                "total_copied_bytes": pool.copied_bytes_on_growth,
                "step_page_allocations": (
                    pool.num_allocated_pages + pool.reused_page_allocations - allocs_before
                ),
                "layer_kv_allocated_bytes": allocated_layer,
                "layer_kv_used_bytes": used_layer,
                "model_scaled_kv_allocated_mb": (
                    allocated_layer * cfg.num_layers / BYTES_PER_MIB
                ),
                "model_scaled_kv_used_mb": (
                    used_layer * cfg.num_layers / BYTES_PER_MIB
                ),
                "internal_fragmentation": compute_kv_fragmentation(
                    allocated_layer, used_layer
                ),
                "peak_memory_mb": (
                    None if snap.peak_bytes is None else snap.peak_bytes / BYTES_PER_MIB
                ),
            }
        )
        cache.release()
        mx.clear_cache()

    return results


def _run_context_growth_sweep(cfg: KvCacheBenchConfig) -> list[dict[str, Any]]:
    """
    Compares Kestrel Dense KV, Kestrel Paged KV, and MLX-LM KVCache across contexts.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache as MlxKVCache
    from tiny_llm.kernels.attention import (
        decode_attention_custom,
        paged_attention,
        scaled_dot_product_attention_grouped,
    )
    from tiny_llm.runtime.kv_cache import TinyKvFullCache
    from tiny_llm.runtime.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool

    mx.random.seed(cfg.seed)
    scale = cfg.head_dim**-0.5
    q = mx.random.normal((1, cfg.num_query_heads, 1, cfg.head_dim)).astype(mx.bfloat16)
    k_one = mx.random.normal((1, cfg.num_kv_heads, 1, cfg.head_dim)).astype(mx.bfloat16)
    v_one = mx.random.normal((1, cfg.num_kv_heads, 1, cfg.head_dim)).astype(mx.bfloat16)
    mx.eval(q, k_one, v_one)

    rows: list[dict[str, Any]] = []
    bytes_per_token_layer = 2 * cfg.num_kv_heads * cfg.head_dim * 2

    for ctx in cfg.growth_contexts:
        k_init = mx.random.normal((1, cfg.num_kv_heads, ctx, cfg.head_dim)).astype(
            mx.bfloat16
        )
        v_init = mx.random.normal((1, cfg.num_kv_heads, ctx, cfg.head_dim)).astype(
            mx.bfloat16
        )
        mx.eval(k_init, v_init)
        mx.synchronize()

        # 1. Kestrel Paged KV + paged_attention
        paged_pool = TinyKvPagedPool(page_size=cfg.page_size)
        paged_cache = TinyKvPagedCache(pool=paged_pool)
        paged_cache.update_and_fetch_paged(k_init, v_init)
        paged_cache.materialize()
        mx.synchronize()
        paged_decode_ms: list[float] = []
        paged_attn_ms: list[float] = []
        for step in range(cfg.warmup_steps + cfg.decode_steps):
            t0 = time.perf_counter_ns()
            md = paged_cache.update_and_fetch_paged(k_one, v_one)
            mx.eval(md.key_pages, md.value_pages)
            mx.synchronize()
            t1 = time.perf_counter_ns()
            out = paged_attention(
                q,
                md.key_pages,
                md.value_pages,
                md.block_table,
                md.context_lens,
                md.page_size,
                scale=scale,
            )
            mx.eval(out)
            mx.synchronize()
            t2 = time.perf_counter_ns()
            if step >= cfg.warmup_steps:
                paged_decode_ms.append((t2 - t0) / 1_000_000.0)
                paged_attn_ms.append((t2 - t1) / 1_000_000.0)

        paged_alloc_layer = int(paged_pool.storage_nbytes)
        paged_used_layer = paged_cache.offset * bytes_per_token_layer
        rows.append(
            {
                "cache_backend": "kestrel_paged",
                "context_length": ctx,
                "final_context_length": paged_cache.offset,
                "decode_latency_ms": compute_latency_summary(
                    paged_decode_ms, scope="operator"
                ).to_dict(),
                "attention_latency_ms": compute_latency_summary(
                    paged_attn_ms, scope="operator"
                ).to_dict(),
                "kv_used_bytes_layer": paged_used_layer,
                "kv_allocated_bytes_layer": paged_alloc_layer,
                "kv_used_mb_model": paged_used_layer * cfg.num_layers / BYTES_PER_MIB,
                "kv_allocated_mb_model": paged_alloc_layer * cfg.num_layers / BYTES_PER_MIB,
                "memory_amplification": compute_memory_amplification(
                    paged_alloc_layer, paged_used_layer
                ),
                "internal_fragmentation": compute_kv_fragmentation(
                    paged_alloc_layer, paged_used_layer
                ),
                "growth_count_layer": paged_pool.storage_growths,
                "growth_count_model": paged_pool.storage_growths * cfg.num_layers,
                "copied_bytes_layer": paged_pool.copied_bytes_on_growth,
                "copied_bytes_model": paged_pool.copied_bytes_on_growth * cfg.num_layers,
            }
        )
        paged_cache.release()

        # 2. Kestrel Dense KV (TinyKvFullCache)
        dense_cache = TinyKvFullCache()
        dense_cache.update_and_fetch(k_init, v_init)
        dense_cache.materialize()
        mx.synchronize()
        dense_decode_ms: list[float] = []
        dense_attn_ms: list[float] = []
        dense_copied_bytes = 0
        dense_growths = 0
        for step in range(cfg.warmup_steps + cfg.decode_steps):
            prev_len = dense_cache.offset
            t0 = time.perf_counter_ns()
            dk, dv, _, _ = dense_cache.update_and_fetch(k_one, v_one)
            mx.eval(dk, dv)
            mx.synchronize()
            t1 = time.perf_counter_ns()
            if dk.shape[-2] <= 256:
                out = decode_attention_custom(q, dk, dv, scale=scale)
            else:
                out = scaled_dot_product_attention_grouped(
                    q.astype(mx.float32),
                    dk.astype(mx.float32),
                    dv.astype(mx.float32),
                    scale=scale,
                ).astype(mx.bfloat16)
            mx.eval(out)
            mx.synchronize()
            t2 = time.perf_counter_ns()
            # Every mx.concat copies the full existing prefix into a new buffer.
            dense_growths += 1
            dense_copied_bytes += prev_len * bytes_per_token_layer
            if step >= cfg.warmup_steps:
                dense_decode_ms.append((t2 - t0) / 1_000_000.0)
                dense_attn_ms.append((t2 - t1) / 1_000_000.0)

        dense_alloc_layer = int(dk.nbytes + dv.nbytes)
        dense_used_layer = dense_cache.offset * bytes_per_token_layer
        rows.append(
            {
                "cache_backend": "kestrel_dense",
                "context_length": ctx,
                "final_context_length": dense_cache.offset,
                "decode_latency_ms": compute_latency_summary(
                    dense_decode_ms, scope="operator"
                ).to_dict(),
                "attention_latency_ms": compute_latency_summary(
                    dense_attn_ms, scope="operator"
                ).to_dict(),
                "kv_used_bytes_layer": dense_used_layer,
                "kv_allocated_bytes_layer": dense_alloc_layer,
                "kv_used_mb_model": dense_used_layer * cfg.num_layers / BYTES_PER_MIB,
                "kv_allocated_mb_model": dense_alloc_layer * cfg.num_layers / BYTES_PER_MIB,
                "memory_amplification": compute_memory_amplification(
                    dense_alloc_layer, dense_used_layer
                ),
                "internal_fragmentation": compute_kv_fragmentation(
                    dense_alloc_layer, dense_used_layer
                ),
                "growth_count_layer": dense_growths,
                "growth_count_model": dense_growths * cfg.num_layers,
                "copied_bytes_layer": dense_copied_bytes,
                "copied_bytes_model": dense_copied_bytes * cfg.num_layers,
            }
        )

        # 3. MLX-LM KVCache + mx.fast.scaled_dot_product_attention
        mlx_cache = MlxKVCache()
        mk, mv = mlx_cache.update_and_fetch(k_init, v_init)
        mx.eval(mk, mv)
        mx.synchronize()
        mlx_decode_ms: list[float] = []
        mlx_attn_ms: list[float] = []
        mlx_growths = 0
        mlx_copied_bytes = 0
        for step in range(cfg.warmup_steps + cfg.decode_steps):
            prev_cap = mlx_cache.keys.shape[2] if mlx_cache.keys is not None else 0
            prev_off = mlx_cache.offset
            t0 = time.perf_counter_ns()
            mk, mv = mlx_cache.update_and_fetch(k_one, v_one)
            mx.eval(mk, mv)
            mx.synchronize()
            t1 = time.perf_counter_ns()
            out = mx.fast.scaled_dot_product_attention(q, mk, mv, scale=scale)
            mx.eval(out)
            mx.synchronize()
            t2 = time.perf_counter_ns()
            new_cap = mlx_cache.keys.shape[2] if mlx_cache.keys is not None else 0
            if new_cap > prev_cap:
                mlx_growths += 1
                mlx_copied_bytes += prev_off * bytes_per_token_layer
            if step >= cfg.warmup_steps:
                mlx_decode_ms.append((t2 - t0) / 1_000_000.0)
                mlx_attn_ms.append((t2 - t1) / 1_000_000.0)

        mlx_alloc_layer = int(mlx_cache.nbytes)
        mlx_used_layer = mlx_cache.offset * bytes_per_token_layer
        rows.append(
            {
                "cache_backend": "mlx_lm_cache",
                "context_length": ctx,
                "final_context_length": mlx_cache.offset,
                "decode_latency_ms": compute_latency_summary(
                    mlx_decode_ms, scope="operator"
                ).to_dict(),
                "attention_latency_ms": compute_latency_summary(
                    mlx_attn_ms, scope="operator"
                ).to_dict(),
                "kv_used_bytes_layer": mlx_used_layer,
                "kv_allocated_bytes_layer": mlx_alloc_layer,
                "kv_used_mb_model": mlx_used_layer * cfg.num_layers / BYTES_PER_MIB,
                "kv_allocated_mb_model": mlx_alloc_layer * cfg.num_layers / BYTES_PER_MIB,
                "memory_amplification": compute_memory_amplification(
                    mlx_alloc_layer, mlx_used_layer
                ),
                "internal_fragmentation": compute_kv_fragmentation(
                    mlx_alloc_layer, mlx_used_layer
                ),
                "growth_count_layer": mlx_growths,
                "growth_count_model": mlx_growths * cfg.num_layers,
                "copied_bytes_layer": mlx_copied_bytes,
                "copied_bytes_model": mlx_copied_bytes * cfg.num_layers,
            }
        )
        mx.clear_cache()

    return rows


def _run_lifecycle_leak_check(cfg: KvCacheBenchConfig) -> dict[str, Any]:
    """
    Verifies KV cache resource release, physical page reuse, and bounded memory over cycles.
    """
    import mlx.core as mx
    from tiny_llm.runtime.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool

    pool = TinyKvPagedPool(page_size=cfg.page_size)
    chunk_len = cfg.page_size * 2 + 17
    k_chunk = mx.zeros((1, cfg.num_kv_heads, chunk_len, cfg.head_dim), dtype=mx.bfloat16)
    v_chunk = mx.zeros((1, cfg.num_kv_heads, chunk_len, cfg.head_dim), dtype=mx.bfloat16)
    mx.eval(k_chunk, v_chunk)
    mx.synchronize()

    active_history_mb: list[float] = []
    leaked_pages_detected = False
    for _ in range(cfg.lifecycle_cycles):
        cache = TinyKvPagedCache(pool=pool)
        cache.update_and_fetch_paged(k_chunk, v_chunk)
        cache.materialize()
        cache.release()
        mx.synchronize()
        if len(pool.used_page_ids) != 0:
            leaked_pages_detected = True
        active_history_mb.append(mx.get_active_memory() / BYTES_PER_MIB)

    # After cycle 1, active memory should stabilize (no monotonic leak).
    mem_growth_after_warmup_mb = (
        active_history_mb[-1] - active_history_mb[1]
        if len(active_history_mb) >= 2
        else 0.0
    )
    reused_allocations = int(pool.reused_page_allocations)
    pool.reset()
    gc.collect()
    mx.clear_cache()
    mx.synchronize()
    post_reset_active_mb = mx.get_active_memory() / BYTES_PER_MIB

    return {
        "cycles": cfg.lifecycle_cycles,
        "tokens_per_cycle": chunk_len,
        "leaked_pages_detected": leaked_pages_detected,
        "reused_page_allocations": reused_allocations,
        "active_memory_history_mb": active_history_mb,
        "memory_growth_after_first_cycle_mb": mem_growth_after_warmup_mb,
        "post_reset_active_mb": post_reset_active_mb,
        "passed": (not leaked_pages_detected) and (mem_growth_after_warmup_mb < 1.0),
    }


def run_kv_cache_benchmark(config: KvCacheBenchConfig | None = None) -> dict[str, Any]:
    """
    Runs the complete KV Cache benchmark suite (page boundary, context growth, lifecycle).

    Args:
        config: Optional ``KvCacheBenchConfig``; defaults to Qwen3-0.6B geometry.

    Returns:
        Structured KV cache benchmark report dictionary.
    """
    cfg = config or KvCacheBenchConfig()
    fresh_boundary = _run_page_boundary_mode(cfg, fresh_pool=True)
    reused_boundary = _run_page_boundary_mode(cfg, fresh_pool=False)
    context_growth = _run_context_growth_sweep(cfg)
    lifecycle = _run_lifecycle_leak_check(cfg)

    return {
        "config": asdict(cfg),
        "page_boundaries": compute_page_boundaries(
            cfg.page_size, max_context=cfg.max_boundary_context
        ),
        "page_boundary_fresh_pool": fresh_boundary,
        "page_boundary_reused_pool": reused_boundary,
        "context_growth": context_growth,
        "lifecycle_check": lifecycle,
    }
