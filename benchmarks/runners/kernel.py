"""Standalone operator-level Kernel Benchmark comparing Kestrel vs MLX native ops."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import statistics
import time
from typing import Any, Callable, Sequence

import numpy as np

from benchmarks.metrics.correctness import to_float32_numpy
from benchmarks.metrics.latency import compute_latency_summary


@dataclass(frozen=True)
class ModelShapeProfile:
    """Real Qwen3 tensor geometry used to construct operator benchmark shapes."""

    name: str
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    group_size: int = 128
    bits: int = 4


QWEN3_SHAPE_PROFILES: dict[str, ModelShapeProfile] = {
    "qwen3-0.6b": ModelShapeProfile(
        name="Qwen3-0.6B",
        hidden_size=1024,
        intermediate_size=3072,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
    ),
    "qwen3-1.7b": ModelShapeProfile(
        name="Qwen3-1.7B",
        hidden_size=2048,
        intermediate_size=6144,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
    ),
    "qwen3-4b": ModelShapeProfile(
        name="Qwen3-4B",
        hidden_size=2560,
        intermediate_size=9728,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=151936,
    ),
}


@dataclass(frozen=True)
class KernelBenchConfig:
    """
    Configuration for operator-level kernel microbenchmarks.

    Attributes:
        model_profile: Qwen3 shape profile key (e.g. ``"qwen3-0.6b"`` or ``"qwen3-4b"``).
        warmup: Warmup rounds per operator case.
        iterations: Timed rounds per operator case (alternates Kestrel/MLX order).
        seq_lengths: Sequence lengths tested for prefill / attention operators.
        batch_sizes: Batch sizes tested.
        operators: Optional subset of operator families to benchmark.
        seed: Random seed.
    """

    model_profile: str = "qwen3-0.6b"
    warmup: int = 6
    iterations: int = 20
    seq_lengths: tuple[int, ...] = (128, 512, 1024)
    batch_sizes: tuple[int, ...] = (1, 4)
    operators: tuple[str, ...] | None = None
    seed: int = 42


def _bench_pair(
    kestrel_fn: Callable[[], Any],
    mlx_fn: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    check_numerics: bool = True,
) -> dict[str, Any]:
    """
    Times Kestrel vs MLX operator implementations with alternating execution order.

    Numerical error is computed strictly outside the timed loop.
    """
    import mlx.core as mx

    # Compute numerical error once before timed iterations.
    max_abs_err: float | None = None
    mean_abs_err: float | None = None
    if check_numerics:
        k_out = kestrel_fn()
        m_out = mlx_fn()
        mx.eval(k_out, m_out)
        mx.synchronize()
        k_np = to_float32_numpy(k_out)
        m_np = to_float32_numpy(m_out)
        diff = np.abs(k_np - m_np)
        max_abs_err = float(np.max(diff))
        mean_abs_err = float(np.mean(diff))

    for i in range(warmup):
        order = (kestrel_fn, mlx_fn) if i % 2 == 0 else (mlx_fn, kestrel_fn)
        for fn in order:
            out = fn()
            mx.eval(out)
    mx.synchronize()

    k_samples_us: list[float] = []
    m_samples_us: list[float] = []
    for i in range(iterations):
        pair = (
            [("kestrel", kestrel_fn), ("mlx", mlx_fn)]
            if i % 2 == 0
            else [("mlx", mlx_fn), ("kestrel", kestrel_fn)]
        )
        for name, fn in pair:
            mx.synchronize()
            t0 = time.perf_counter_ns()
            out = fn()
            mx.eval(out)
            mx.synchronize()
            elapsed_us = (time.perf_counter_ns() - t0) / 1_000.0
            if name == "kestrel":
                k_samples_us.append(elapsed_us)
            else:
                m_samples_us.append(elapsed_us)

    k_med = float(statistics.median(k_samples_us))
    m_med = float(statistics.median(m_samples_us))
    speedup = m_med / k_med if k_med > 0.0 else 0.0
    k_stats = compute_latency_summary([v / 1000.0 for v in k_samples_us], scope="operator")
    m_stats = compute_latency_summary([v / 1000.0 for v in m_samples_us], scope="operator")

    return {
        "kestrel_median_us": k_med,
        "mlx_median_us": m_med,
        "kestrel_p95_us": k_stats.p95_ms * 1000.0,
        "mlx_p95_us": m_stats.p95_ms * 1000.0,
        "kestrel_std_us": k_stats.std_ms * 1000.0,
        "mlx_std_us": m_stats.std_ms * 1000.0,
        "speedup": speedup,
        "max_abs_error": max_abs_err,
        "mean_abs_error": mean_abs_err,
        "kestrel_samples_us": k_samples_us,
        "mlx_samples_us": m_samples_us,
    }


def _analytical_throughput(
    latency_us: float,
    *,
    estimated_bytes: int,
    estimated_flops: int,
) -> dict[str, Any]:
    """
    Computes analytical effective memory bandwidth (GB/s) and FLOPS estimates.

    Explicitly tagged as theoretical analytical estimates derived from tensor
    dimensions and wall-clock latency, NOT hardware performance counters.
    """
    seconds = latency_us / 1_000_000.0
    bw_gb_s = (estimated_bytes / 1e9) / seconds if seconds > 0 and estimated_bytes > 0 else 0.0
    gflops = (estimated_flops / 1e9) / seconds if seconds > 0 and estimated_flops > 0 else 0.0
    return {
        "effective_bandwidth_gb_s": bw_gb_s,
        "effective_gflops": gflops,
        "estimated_bytes": estimated_bytes,
        "estimated_flops": estimated_flops,
        "estimation_basis": "analytical_tensor_traffic_estimate (not hardware counter)",
    }


def _record(
    operator: str,
    phase: str,
    shape: str,
    dtype: str,
    timing: dict[str, Any],
    *,
    estimated_bytes: int,
    estimated_flops: int,
    notes: str = "",
) -> dict[str, Any]:
    k_eff = _analytical_throughput(
        timing["kestrel_median_us"],
        estimated_bytes=estimated_bytes,
        estimated_flops=estimated_flops,
    )
    m_eff = _analytical_throughput(
        timing["mlx_median_us"],
        estimated_bytes=estimated_bytes,
        estimated_flops=estimated_flops,
    )
    return {
        "operator": operator,
        "phase": phase,
        "shape": shape,
        "dtype": dtype,
        "mlx_us": timing["mlx_median_us"],
        "kestrel_us": timing["kestrel_median_us"],
        "mlx_p95_us": timing["mlx_p95_us"],
        "kestrel_p95_us": timing["kestrel_p95_us"],
        "speedup": timing["speedup"],
        "max_abs_error": timing["max_abs_error"],
        "mean_abs_error": timing["mean_abs_error"],
        "kestrel_bandwidth_gb_s": k_eff["effective_bandwidth_gb_s"],
        "mlx_bandwidth_gb_s": m_eff["effective_bandwidth_gb_s"],
        "kestrel_gflops": k_eff["effective_gflops"],
        "mlx_gflops": m_eff["effective_gflops"],
        "estimation_basis": k_eff["estimation_basis"],
        "notes": notes,
    }


def run_kernel_benchmark(config: KernelBenchConfig | None = None) -> dict[str, Any]:
    """
    Runs standalone operator benchmarks covering all 11 Kestrel kernel families.

    Args:
        config: Optional ``KernelBenchConfig``; defaults to Qwen3-0.6B shapes.

    Returns:
        Dictionary containing profile metadata and per-operator benchmark rows.
    """
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler as mlx_make_sampler
    from tiny_llm.kernels.attention import decode_attention_custom, paged_attention
    from tiny_llm.kernels.basics import linear, softmax
    from tiny_llm.kernels.fused import FastRMSNorm, FastRoPE, swiglu
    from tiny_llm.kernels.quantize import QuantizedWeights, quantized_linear
    from tiny_llm.runtime.paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool
    from tiny_llm.runtime.sampler import make_sampler as kestrel_make_sampler

    cfg = config or KernelBenchConfig()
    profile_key = cfg.model_profile.lower()
    profile = QWEN3_SHAPE_PROFILES.get(profile_key, QWEN3_SHAPE_PROFILES["qwen3-0.6b"])
    selected = (
        {op.lower() for op in cfg.operators}
        if cfg.operators
        else {
            "gemm",
            "gemv",
            "quantized_linear",
            "rmsnorm",
            "rope",
            "softmax",
            "swiglu",
            "attention",
            "paged_attention",
            "flash_attention",
            "sampling",
        }
    )

    mx.random.seed(cfg.seed)
    results: list[dict[str, Any]] = []
    E = profile.hidden_size
    I = profile.intermediate_size
    Hq = profile.num_heads
    Hkv = profile.num_kv_heads
    D = profile.head_dim
    V = profile.vocab_size
    bpe = 2  # bfloat16 bytes per element

    with mx.stream(mx.gpu):
        # 1. GEMM (BF16 dense prefill)
        if "gemm" in selected:
            w_dense = mx.random.normal((I, E)).astype(mx.bfloat16)
            mx.eval(w_dense)
            for seq_len in cfg.seq_lengths[:2]:
                x = mx.random.normal((1, seq_len, E)).astype(mx.bfloat16)
                mx.eval(x)
                t = _bench_pair(
                    lambda x=x, w=w_dense: linear(x, w),
                    lambda x=x, w=w_dense: mx.matmul(x, w.T),
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                results.append(
                    _record(
                        "GEMM",
                        "prefill",
                        f"M={seq_len}, K={E}, N={I}",
                        "bfloat16",
                        t,
                        estimated_bytes=(seq_len * E + I * E + seq_len * I) * bpe,
                        estimated_flops=2 * seq_len * E * I,
                        notes="Kestrel basics.linear delegates to mx.matmul(x, w.T)",
                    )
                )

        # 2. GEMV (BF16 dense decode M=1)
        if "gemv" in selected:
            w_dense = mx.random.normal((I, E)).astype(mx.bfloat16)
            mx.eval(w_dense)
            for b in cfg.batch_sizes:
                x = mx.random.normal((b, 1, E)).astype(mx.bfloat16)
                mx.eval(x)
                t = _bench_pair(
                    lambda x=x, w=w_dense: linear(x, w),
                    lambda x=x, w=w_dense: mx.matmul(x, w.T),
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                results.append(
                    _record(
                        "GEMV",
                        "decode",
                        f"B={b}, M=1, K={E}, N={I}",
                        "bfloat16",
                        t,
                        estimated_bytes=(b * E + I * E + b * I) * bpe,
                        estimated_flops=2 * b * E * I,
                        notes="Dense BF16 matvec (basics.linear vs mx.matmul)",
                    )
                )

        # 3. Quantized Linear (W4 group_size=128: decode matvec + prefill simd/split-k)
        if "quantized_linear" in selected:
            for proj_name, out_dim, in_dim in (
                ("q_proj", Hq * D, E),
                ("gate_proj", I, E),
                ("down_proj", E, I),
            ):
                w_fp = mx.random.normal((out_dim, in_dim)).astype(mx.bfloat16)
                packed, scales, biases = mx.quantize(
                    w_fp, group_size=profile.group_size, bits=profile.bits
                )
                qw = QuantizedWeights(
                    scales=scales.astype(mx.bfloat16),
                    biases=biases.astype(mx.bfloat16),
                    group_size=profile.group_size,
                    bits=profile.bits,
                    weight=packed,
                    use_simdgroup_matmul=True,
                    use_simdgroup_matvec=True,
                    use_split_k_matmul=True,
                    use_mlx_quantized_linear=False,
                )
                mx.eval(qw.weight, qw.scales, qw.biases)
                weight_bytes = int(qw.weight.nbytes + qw.scales.nbytes + qw.biases.nbytes)

                # Decode M=1 (cooperative matvec) and M=4
                for rows in (1, 4):
                    x = mx.random.normal((1, rows, in_dim)).astype(mx.bfloat16)
                    mx.eval(x)
                    t = _bench_pair(
                        lambda x=x, qw=qw: quantized_linear(x, qw),
                        lambda x=x, qw=qw: mx.quantized_matmul(
                            x,
                            qw.weight,
                            qw.scales,
                            qw.biases,
                            transpose=True,
                            group_size=qw.group_size,
                            bits=qw.bits,
                        ),
                        warmup=cfg.warmup,
                        iterations=cfg.iterations,
                    )
                    results.append(
                        _record(
                            f"Quantized Linear ({proj_name})",
                            "decode",
                            f"M={rows}, K={in_dim}, N={out_dim}",
                            "W4A16 (g=128)",
                            t,
                            estimated_bytes=weight_bytes + (rows * in_dim + rows * out_dim) * bpe,
                            estimated_flops=2 * rows * in_dim * out_dim,
                            notes="Kestrel Metal cooperative matvec vs mx.quantized_matmul",
                        )
                    )

                # Prefill M=128, 512 (SIMD + Split-K)
                for seq_len in cfg.seq_lengths[:2]:
                    x = mx.random.normal((1, seq_len, in_dim)).astype(mx.bfloat16)
                    mx.eval(x)
                    t = _bench_pair(
                        lambda x=x, qw=qw: quantized_linear(x, qw),
                        lambda x=x, qw=qw: mx.quantized_matmul(
                            x,
                            qw.weight,
                            qw.scales,
                            qw.biases,
                            transpose=True,
                            group_size=qw.group_size,
                            bits=qw.bits,
                        ),
                        warmup=cfg.warmup,
                        iterations=cfg.iterations,
                    )
                    results.append(
                        _record(
                            f"Quantized Linear ({proj_name})",
                            "prefill",
                            f"M={seq_len}, K={in_dim}, N={out_dim}",
                            "W4A16 (g=128)",
                            t,
                            estimated_bytes=(
                                weight_bytes + (seq_len * in_dim + seq_len * out_dim) * bpe
                            ),
                            estimated_flops=2 * seq_len * in_dim * out_dim,
                            notes="Kestrel Metal SIMD+Split-K vs mx.quantized_matmul",
                        )
                    )

        # 4. RMSNorm
        if "rmsnorm" in selected:
            w_rms = mx.ones((E,), dtype=mx.bfloat16)
            fast_rms = FastRMSNorm(E, w_rms, eps=1e-6)
            mx.eval(w_rms)
            for phase, seq_len in (("decode", 1), ("prefill", cfg.seq_lengths[0]), ("prefill", cfg.seq_lengths[1] if len(cfg.seq_lengths) > 1 else 512)):
                x = mx.random.normal((1, seq_len, E)).astype(mx.bfloat16)
                mx.eval(x)
                t = _bench_pair(
                    lambda x=x: fast_rms(x),
                    lambda x=x: mx.fast.rms_norm(x, w_rms, 1e-6),
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                results.append(
                    _record(
                        "RMSNorm",
                        phase,
                        f"B=1, L={seq_len}, D={E}",
                        "bfloat16",
                        t,
                        estimated_bytes=(2 * seq_len * E + E) * bpe,
                        estimated_flops=4 * seq_len * E,
                        notes="Kestrel Metal FastRMSNorm vs mx.fast.rms_norm",
                    )
                )

        # 5. RoPE
        if "rope" in selected:
            fast_rope = FastRoPE(D, 32768, 1_000_000)
            for phase, seq_len in (("decode", 1), ("prefill", cfg.seq_lengths[0]), ("prefill", cfg.seq_lengths[1] if len(cfg.seq_lengths) > 1 else 512)):
                x_k = mx.random.normal((1, seq_len, Hq, D)).astype(mx.bfloat16)
                x_m = mx.contiguous(x_k.transpose(0, 2, 1, 3))
                mx.eval(x_k, x_m)
                t = _bench_pair(
                    lambda x=x_k: fast_rope(x, 17),
                    lambda x=x_m: mx.fast.rope(
                        x, D, traditional=False, base=1_000_000, scale=1.0, offset=17
                    ).transpose(0, 2, 1, 3),
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                results.append(
                    _record(
                        "RoPE",
                        phase,
                        f"B=1, L={seq_len}, H={Hq}, D={D}",
                        "bfloat16",
                        t,
                        estimated_bytes=2 * seq_len * Hq * D * bpe,
                        estimated_flops=6 * seq_len * Hq * D,
                        notes="Kestrel Metal FastRoPE vs mx.fast.rope (+layout align)",
                    )
                )

        # 6. Softmax
        if "softmax" in selected:
            for phase, shape in (
                ("decode", (1, Hq, 1, 512)),
                ("prefill", (1, Hq, 128, 128)),
                ("vocab", (1, 1, V)),
            ):
                x = mx.random.normal(shape).astype(mx.float32)
                mx.eval(x)
                n_elem = int(np.prod(shape))
                t = _bench_pair(
                    lambda x=x: softmax(x, axis=-1),
                    lambda x=x: mx.softmax(x, axis=-1),
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                results.append(
                    _record(
                        "Softmax",
                        phase,
                        "x".join(str(d) for d in shape),
                        "float32",
                        t,
                        estimated_bytes=2 * n_elem * 4,
                        estimated_flops=5 * n_elem,
                        notes="Kestrel basics.softmax currently delegates directly to mx.softmax",
                    )
                )

        # 7. SwiGLU
        if "swiglu" in selected:
            for phase, seq_len in (("decode", 1), ("prefill", cfg.seq_lengths[0]), ("prefill", cfg.seq_lengths[1] if len(cfg.seq_lengths) > 1 else 512)):
                gate = mx.random.normal((1, seq_len, I)).astype(mx.bfloat16)
                up = mx.random.normal((1, seq_len, I)).astype(mx.bfloat16)
                mx.eval(gate, up)
                t = _bench_pair(
                    lambda g=gate, u=up: swiglu(g, u),
                    lambda g=gate, u=up: g * mx.sigmoid(g) * u,
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                results.append(
                    _record(
                        "SwiGLU",
                        phase,
                        f"B=1, L={seq_len}, I={I}",
                        "bfloat16",
                        t,
                        estimated_bytes=3 * seq_len * I * bpe,
                        estimated_flops=5 * seq_len * I,
                        notes="Kestrel Metal fused SwiGLU vs MLX gate * sigmoid(gate) * up",
                    )
                )

        # 8. Attention (Kestrel Week 2 custom online-softmax decode attention)
        if "attention" in selected:
            scale = D**-0.5
            for ctx in (64, 128, 256):
                q = mx.random.normal((1, Hq, 1, D)).astype(mx.bfloat16)
                k = mx.random.normal((1, Hkv, ctx, D)).astype(mx.bfloat16)
                v = mx.random.normal((1, Hkv, ctx, D)).astype(mx.bfloat16)
                mx.eval(q, k, v)
                t = _bench_pair(
                    lambda q=q, k=k, v=v: decode_attention_custom(q, k, v, scale=scale),
                    lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale
                    ),
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                results.append(
                    _record(
                        "Attention (Decode Custom)",
                        "decode",
                        f"B=1, Hq={Hq}, Hkv={Hkv}, L=1, S={ctx}, D={D}",
                        "bfloat16",
                        t,
                        estimated_bytes=(2 * Hq * D + 2 * Hkv * ctx * D) * bpe,
                        estimated_flops=4 * Hq * ctx * D,
                        notes="Kestrel Metal decode_attention_custom vs mx.fast.sdpa",
                    )
                )

        # 9. Paged Attention (Decode L=1)
        if "paged_attention" in selected:
            scale = D**-0.5
            for ctx in cfg.seq_lengths:
                q = mx.random.normal((1, Hq, 1, D)).astype(mx.bfloat16)
                k = mx.random.normal((1, Hkv, ctx, D)).astype(mx.bfloat16)
                v = mx.random.normal((1, Hkv, ctx, D)).astype(mx.bfloat16)
                pool = TinyKvPagedPool(page_size=128)
                cache = TinyKvPagedCache(pool=pool)
                md = cache.update_and_fetch_paged(k, v)
                mx.eval(q, k, v, md.key_pages, md.value_pages)
                t = _bench_pair(
                    lambda q=q, md=md: paged_attention(
                        q,
                        md.key_pages,
                        md.value_pages,
                        md.block_table,
                        md.context_lens,
                        md.page_size,
                        scale=scale,
                    ),
                    lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale
                    ),
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                results.append(
                    _record(
                        "Paged Attention",
                        "decode",
                        f"B=1, Hq={Hq}, Hkv={Hkv}, L=1, S={ctx}, D={D}, P=128",
                        "bfloat16",
                        t,
                        estimated_bytes=(2 * Hq * D + 2 * Hkv * ctx * D) * bpe,
                        estimated_flops=4 * Hq * ctx * D,
                        notes="Kestrel Metal BF16 paged decode (shape-dependent dispatch) vs mx.fast.sdpa",
                    )
                )
                cache.release()

        # 10. Flash Attention (Paged MMA Tiled Prefill)
        if "flash_attention" in selected:
            scale = D**-0.5
            for seq_len in cfg.seq_lengths:
                q = mx.random.normal((1, Hq, seq_len, D)).astype(mx.bfloat16)
                k = mx.random.normal((1, Hkv, seq_len, D)).astype(mx.bfloat16)
                v = mx.random.normal((1, Hkv, seq_len, D)).astype(mx.bfloat16)
                pool = TinyKvPagedPool(page_size=128)
                cache = TinyKvPagedCache(pool=pool)
                md = cache.update_and_fetch_paged(k, v, mask="causal")
                mx.eval(q, k, v, md.key_pages, md.value_pages)
                t = _bench_pair(
                    lambda q=q, md=md: paged_attention(
                        q,
                        md.key_pages,
                        md.value_pages,
                        md.block_table,
                        md.context_lens,
                        md.page_size,
                        scale=scale,
                        mask="causal",
                    ),
                    lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask="causal"
                    ),
                    warmup=cfg.warmup,
                    iterations=cfg.iterations,
                )
                # Causal FlashAttention performs half the quadratic QK^T + PV FLOPs.
                causal_flops = 2 * Hq * seq_len * seq_len * D
                results.append(
                    _record(
                        "Flash Attention (Paged MMA)",
                        "prefill",
                        f"B=1, Hq={Hq}, Hkv={Hkv}, L={seq_len}, S={seq_len}, D={D}",
                        "bfloat16",
                        t,
                        estimated_bytes=(2 * Hq * seq_len * D + 2 * Hkv * seq_len * D) * bpe,
                        estimated_flops=causal_flops,
                        notes="Kestrel Metal paged_attention_mma_bf16_d128 vs mx.fast.sdpa",
                    )
                )
                cache.release()

        # 11. Sampling (Greedy & Top-p/Top-k on full Qwen3 vocab)
        if "sampling" in selected:
            logprobs = mx.random.normal((1, V)).astype(mx.float32)
            mx.eval(logprobs)

            k_greedy = kestrel_make_sampler(temp=0.0)
            m_greedy = mlx_make_sampler(temp=0.0)
            t_g = _bench_pair(
                lambda lp=logprobs: k_greedy(lp),
                lambda lp=logprobs: m_greedy(lp),
                warmup=cfg.warmup,
                iterations=cfg.iterations,
            )
            results.append(
                _record(
                    "Sampling (Greedy)",
                    "decode",
                    f"B=1, V={V}",
                    "float32",
                    t_g,
                    estimated_bytes=V * 4,
                    estimated_flops=V,
                    notes="Kestrel make_sampler(temp=0) vs mlx_lm.make_sampler(temp=0)",
                )
            )

            k_top = kestrel_make_sampler(temp=0.7, top_p=0.9, top_k=50)
            m_top = mlx_make_sampler(temp=0.7, top_p=0.9, top_k=50)
            t_s = _bench_pair(
                lambda lp=logprobs: k_top(lp),
                lambda lp=logprobs: m_top(lp),
                warmup=cfg.warmup,
                iterations=cfg.iterations,
                check_numerics=False,  # Stochastic categorical draw
            )
            results.append(
                _record(
                    "Sampling (Top-k/Top-p)",
                    "decode",
                    f"B=1, V={V}, k=50, p=0.9",
                    "float32",
                    t_s,
                    estimated_bytes=3 * V * 4,
                    estimated_flops=5 * V,
                    notes="Stochastic sampling latency (numerical diff N/A)",
                )
            )

        mx.clear_cache()

    return {
        "profile": asdict(profile),
        "config": asdict(cfg),
        "results": results,
    }
