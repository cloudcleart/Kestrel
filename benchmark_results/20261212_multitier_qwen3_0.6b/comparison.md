# Kestrel On-Device LLM Benchmark Report

## Environment & Provenance

- **Timestamp (UTC)**: `2026-12-12T15:43:09.435722+00:00`
- **Git Commit**: `9fa4a512688f42f3efcbf660876437e6befcb72f` (dirty=`True`)
- **Hardware**: `Apple M1` / GPU `Apple M1` (7 cores) / Memory `8 GB`
- **OS / Python**: macOS `27.2.1 (26B131)` / Python `3.12.10`
- **MLX / MLX-LM**: `mlx 0.32.0` / `mlx-lm 0.31.3`
- **Model**: `Qwen/Qwen3-0.6B-MLX-4bit` (revision=`173234aa840d113125e9f2271100ddbaf16c9620`, quantization=`{'bits': 4, 'group_size': 128, 'mode': 'affine'}`)

## Engine Backend Disclosure

| Engine | Weight Format | Attention Backend | Linear Backend | KV Cache | Custom Metal Kernels |
|---|---|---|---|---|---|
| `mlx-lm` | W4 affine packed (group_size=128) | MLX native mx.fast.scaled_dot_product_attention | MLX native mx.quantized_matmul | mlx_lm.models.cache.KVCache (step=256 preallocated chunks) | None (MLX native) |
| `kestrel-paged` | W4 affine packed (group_size=128) | Kestrel Metal paged_attention (paged_attention_decode_bf16_d128 + paged_attention_mma_bf16_d128) | MLX native mx.quantized_matmul (Qwen3PagedModel default) | TinyKvPagedCache (page_size=128, shared layer pools) | quantized_embedding, rms_norm, rope, swiglu, paged_cache_update, paged_attention (decode + MMA FlashAttention prefill) |
| `kestrel-paged-custom-linear` | W4 affine packed (group_size=128) | Kestrel Metal paged_attention (paged_attention_decode_bf16_d128 + paged_attention_mma_bf16_d128) | Kestrel Metal quantized_matvec / simd-matmul+split-k | TinyKvPagedCache (page_size=128, shared layer pools) | quantized_embedding, quantized_matmul (matvec/simd/split-k), rms_norm, rope, swiglu, paged_cache_update, paged_attention (decode + MMA FlashAttention prefill) |
| `kestrel-fused` | W4 affine packed (group_size=128) | Kestrel Metal decode_attention (L<=2, S<=256); Kestrel readable grouped SDPA FP32 (>256 or prefill) | Kestrel Metal quantized_matvec (<=8 rows) / simd-matmul+split-k (prefill) [checkpoint=split-k] | TinyKvFullCache (dense mx.concat per step) | quantized_matmul (matvec/simd/split-k), rms_norm, rope, swiglu, decode_attention (S<=256) |

## Controlled Benchmark (Unified Sync & Step Driver)

### Inference Performance

| Engine | Model | Input | Output | Prefill tok/s | Decode tok/s | TTFT ms | TPOT ms | Peak Memory MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-fused | Qwen/Qwen3-0.6B-MLX-4bit | 128 | 128 | 543.14 | 69.30 | 235.94 | 14.48 | 464.7 |
| kestrel-paged | Qwen/Qwen3-0.6B-MLX-4bit | 128 | 128 | 821.78 | 75.35 | 155.96 | 13.33 | 535.3 |
| kestrel-paged-custom-linear | Qwen/Qwen3-0.6B-MLX-4bit | 128 | 128 | 550.03 | 71.66 | 232.95 | 13.96 | 499.8 |
| mlx-lm | Qwen/Qwen3-0.6B-MLX-4bit | 128 | 128 | 885.98 | 96.10 | 144.58 | 10.41 | 498.8 |
| kestrel-fused | Qwen/Qwen3-0.6B-MLX-4bit | 512 | 128 | 511.42 | 27.61 | 1002.53 | 44.20 | 1105.9 |
| kestrel-paged | Qwen/Qwen3-0.6B-MLX-4bit | 512 | 128 | 869.24 | 60.03 | 589.91 | 16.66 | 744.1 |
| kestrel-paged-custom-linear | Qwen/Qwen3-0.6B-MLX-4bit | 512 | 128 | 559.03 | 58.17 | 916.01 | 17.19 | 744.1 |
| mlx-lm | Qwen/Qwen3-0.6B-MLX-4bit | 512 | 128 | 910.71 | 85.77 | 563.58 | 11.66 | 809.4 |

### Relative Performance (MLX-LM = 100%)

- **Prefill / Decode Relative (%)**: `Kestrel Throughput / MLX-LM Throughput × 100%` (higher is better; >100% = Kestrel faster)
- **TTFT / TPOT Relative (%)**: `MLX-LM Latency / Kestrel Latency × 100%` (higher is better; >100% = Kestrel lower latency)
- **Memory Saving (%)**: `(MLX-LM Peak - Kestrel Peak) / MLX-LM Peak × 100%` (positive = Kestrel uses less peak memory)

| Engine | Input | Output | Prefill Rel (%) ↑ | Decode Rel (%) ↑ | TTFT Rel (%) ↑ | TPOT Rel (%) ↑ | Peak Memory Saving (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-fused | 128 | 128 | 61.3% | 72.1% | 61.3% | 71.9% | 6.8% |
| kestrel-paged | 128 | 128 | 92.8% | 78.4% | 92.7% | 78.1% | -7.3% |
| kestrel-paged-custom-linear | 128 | 128 | 62.1% | 74.6% | 62.1% | 74.6% | -0.2% |
| kestrel-fused | 512 | 128 | 56.2% | 32.2% | 56.2% | 26.4% | -36.6% |
| kestrel-paged | 512 | 128 | 95.4% | 70.0% | 95.5% | 70.0% | 8.1% |
| kestrel-paged-custom-linear | 512 | 128 | 61.4% | 67.8% | 61.5% | 67.8% | 8.1% |

### Latency Distribution & Tail Confidence

| Engine | Input | N (req) | TTFT P50 / P95 (ms) | E2E P50 (ms) | ITL P50 / P95 / P99 (ms) | ITL P99 Confidence | Load ms |
|---|---:|---:|---:|---:|---:|---|---:|
| kestrel-fused | 128 | 2 | 235.94 / 241.10 (insufficient) | 2075.21 | 14.06 / 18.18 / 21.03 | reliable (n=254) | 657.5 |
| kestrel-paged | 128 | 2 | 155.96 / 159.70 (insufficient) | 1848.31 | 12.51 / 15.49 / 31.45 | reliable (n=254) | 568.5 |
| kestrel-paged-custom-linear | 128 | 2 | 232.95 / 237.90 (insufficient) | 2005.38 | 13.58 / 16.16 / 17.26 | reliable (n=254) | 643.2 |
| mlx-lm | 128 | 2 | 144.58 / 146.10 (insufficient) | 1466.12 | 10.23 / 12.30 / 12.78 | reliable (n=254) | 592.4 |
| kestrel-fused | 512 | 2 | 1002.53 / 1024.39 (insufficient) | 6615.71 | 25.17 / 72.58 / 448.68 | reliable (n=254) | 657.5 |
| kestrel-paged | 512 | 2 | 589.91 / 608.97 (insufficient) | 2705.44 | 15.99 / 19.39 / 31.01 | reliable (n=254) | 568.5 |
| kestrel-paged-custom-linear | 512 | 2 | 916.01 / 919.52 (insufficient) | 3099.46 | 16.78 / 19.59 / 21.44 | reliable (n=254) | 643.2 |
| mlx-lm | 512 | 2 | 563.58 / 580.27 (insufficient) | 2044.34 | 11.08 / 13.85 / 17.98 | reliable (n=254) | 592.4 |

### Memory Breakdown

> **Apple Silicon Unified Memory Note**: Process RSS and MLX GPU memory overlap in unified physical RAM and must **not** be summed.

| Engine | Input | Model Weight MB | Peak MLX MB | Inference Delta MB | KV Allocated MB | KV Used MB | Process RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-fused | 128 | 302.1 | 464.7 | 162.6 | 27.89 | 27.89 | 318.8 |
| kestrel-paged | 128 | 302.1 | 535.3 | 233.3 | 56.00 | 27.89 | 439.4 |
| kestrel-paged-custom-linear | 128 | 302.1 | 499.8 | 197.8 | 56.00 | 27.89 | 574.6 |
| mlx-lm | 128 | 302.1 | 498.8 | 196.8 | 28.00 | 27.89 | 635.1 |
| kestrel-fused | 512 | 302.1 | 1105.9 | 803.8 | 69.89 | 69.89 | 158.6 |
| kestrel-paged | 512 | 302.1 | 744.1 | 442.0 | 112.00 | 69.89 | 420.5 |
| kestrel-paged-custom-linear | 512 | 302.1 | 744.1 | 442.0 | 112.00 | 69.89 | 454.1 |
| mlx-lm | 512 | 302.1 | 809.4 | 507.3 | 84.00 | 69.89 | 431.2 |

## Correctness Verification (Reference: MLX-LM)

| Engine | Max Abs Error | Mean Abs Error | Cosine Sim | Top-1 Agreement | Top-5 Overlap | Greedy Free Agreement | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `kestrel-paged` | 0.59375 | 0.06483 | 0.999619 | 96.9% | 98.8% | 90.6% | **FAIL** |
| `kestrel-paged-custom-linear` | 0.43750 | 0.05790 | 0.999712 | 100.0% | 99.4% | 100.0% | **FAIL** |
| `kestrel-fused` | 0.43750 | 0.05623 | 0.999722 | 96.9% | 97.5% | 90.6% | **FAIL** |
