# Kestrel On-Device LLM Benchmark Report

## Environment & Provenance

- **Timestamp (UTC)**: `2026-12-12T15:33:18.833269+00:00`
- **Git Commit**: `9fa4a512688f42f3efcbf660876437e6befcb72f` (dirty=`True`)
- **Hardware**: `Apple M1` / GPU `Apple M1` (7 cores) / Memory `8 GB`
- **OS / Python**: macOS `27.2.1 (26B131)` / Python `3.12.10`
- **MLX / MLX-LM**: `mlx 0.32.0` / `mlx-lm 0.31.3`
- **Model**: `Qwen/Qwen3-0.6B-MLX-4bit` (revision=`173234aa840d113125e9f2271100ddbaf16c9620`, quantization=`{'bits': 4, 'group_size': 128, 'mode': 'affine'}`)

## Engine Backend Disclosure

| Engine | Weight Format | Attention Backend | Linear Backend | KV Cache | Custom Metal Kernels |
|---|---|---|---|---|---|
| `kestrel-paged` | W4 affine packed (group_size=128) | Kestrel Metal paged_attention (paged_attention_decode_bf16_d128 + paged_attention_mma_bf16_d128) | MLX native mx.quantized_matmul (Qwen3PagedModel default) | TinyKvPagedCache (page_size=128, shared layer pools) | quantized_embedding, rms_norm, rope, swiglu, paged_cache_update, paged_attention (decode + MMA FlashAttention prefill) |
| `mlx-lm` | W4 affine packed (group_size=128) | MLX native mx.fast.scaled_dot_product_attention | MLX native mx.quantized_matmul | mlx_lm.models.cache.KVCache (step=256 preallocated chunks) | None (MLX native) |

## Controlled Benchmark (Unified Sync & Step Driver)

### Inference Performance

| Engine | Model | Input | Output | Prefill tok/s | Decode tok/s | TTFT ms | TPOT ms | Peak Memory MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-paged | Qwen/Qwen3-0.6B-MLX-4bit | 128 | 128 | 819.44 | 72.42 | 156.28 | 13.81 | 535.3 |
| mlx-lm | Qwen/Qwen3-0.6B-MLX-4bit | 128 | 128 | 853.29 | 89.40 | 150.10 | 11.19 | 498.8 |
| kestrel-paged | Qwen/Qwen3-0.6B-MLX-4bit | 512 | 128 | 873.35 | 57.43 | 586.38 | 17.41 | 744.1 |
| mlx-lm | Qwen/Qwen3-0.6B-MLX-4bit | 512 | 128 | 901.07 | 77.97 | 568.32 | 12.82 | 809.4 |
| kestrel-paged | Qwen/Qwen3-0.6B-MLX-4bit | 2048 | 128 | 760.40 | 29.52 | 2693.58 | 33.87 | 1078.1 |
| mlx-lm | Qwen/Qwen3-0.6B-MLX-4bit | 2048 | 128 | 799.87 | 50.36 | 2561.14 | 19.86 | 1182.1 |

### Relative Performance (MLX-LM = 100%)

- **Prefill / Decode Relative (%)**: `Kestrel Throughput / MLX-LM Throughput × 100%` (higher is better; >100% = Kestrel faster)
- **TTFT / TPOT Relative (%)**: `MLX-LM Latency / Kestrel Latency × 100%` (higher is better; >100% = Kestrel lower latency)
- **Memory Saving (%)**: `(MLX-LM Peak - Kestrel Peak) / MLX-LM Peak × 100%` (positive = Kestrel uses less peak memory)

| Engine | Input | Output | Prefill Rel (%) ↑ | Decode Rel (%) ↑ | TTFT Rel (%) ↑ | TPOT Rel (%) ↑ | Peak Memory Saving (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-paged | 128 | 128 | 96.0% | 81.0% | 96.0% | 81.0% | -7.3% |
| kestrel-paged | 512 | 128 | 96.9% | 73.7% | 96.9% | 73.7% | 8.1% |
| kestrel-paged | 2048 | 128 | 95.1% | 58.6% | 95.1% | 58.6% | 8.8% |

### Latency Distribution & Tail Confidence

| Engine | Input | N (req) | TTFT P50 / P95 (ms) | E2E P50 (ms) | ITL P50 / P95 / P99 (ms) | ITL P99 Confidence | Load ms |
|---|---:|---:|---:|---:|---:|---|---:|
| kestrel-paged | 128 | 3 | 156.28 / 160.14 (insufficient) | 1909.83 | 13.32 / 15.26 / 19.17 | reliable (n=381) | 688.5 |
| mlx-lm | 128 | 3 | 150.10 / 151.47 (insufficient) | 1570.71 | 11.16 / 12.35 / 12.70 | reliable (n=381) | 719.8 |
| kestrel-paged | 512 | 3 | 586.38 / 594.62 (insufficient) | 2797.77 | 17.02 / 19.99 / 31.09 | reliable (n=381) | 688.5 |
| mlx-lm | 512 | 3 | 568.32 / 585.32 (insufficient) | 2197.08 | 12.24 / 14.69 / 16.29 | reliable (n=381) | 719.8 |
| kestrel-paged | 2048 | 3 | 2693.58 / 2715.90 (insufficient) | 6995.19 | 32.51 / 36.24 / 50.28 | reliable (n=381) | 688.5 |
| mlx-lm | 2048 | 3 | 2561.14 / 2594.75 (insufficient) | 5120.55 | 18.80 / 23.23 / 26.32 | reliable (n=381) | 719.8 |

### Memory Breakdown

> **Apple Silicon Unified Memory Note**: Process RSS and MLX GPU memory overlap in unified physical RAM and must **not** be summed.

| Engine | Input | Model Weight MB | Peak MLX MB | Inference Delta MB | KV Allocated MB | KV Used MB | Process RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-paged | 128 | 302.1 | 535.3 | 233.3 | 56.00 | 27.89 | 819.4 |
| mlx-lm | 128 | 302.1 | 498.8 | 196.8 | 28.00 | 27.89 | 819.0 |
| kestrel-paged | 512 | 302.1 | 744.1 | 442.0 | 112.00 | 69.89 | 655.3 |
| mlx-lm | 512 | 302.1 | 809.4 | 507.3 | 84.00 | 69.89 | 560.9 |
| kestrel-paged | 2048 | 302.1 | 1078.1 | 776.0 | 448.00 | 237.89 | 327.5 |
| mlx-lm | 2048 | 302.1 | 1182.1 | 880.0 | 252.00 | 237.89 | 372.9 |

## Native E2E Benchmark (Real Engine Generation Entrypoints)

### Inference Performance

| Engine | Model | Input | Output | Prefill tok/s | Decode tok/s | TTFT ms | TPOT ms | Peak Memory MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-paged | Qwen/Qwen3-0.6B-MLX-4bit | 128 | 128 | 787.63 | 69.63 | 162.51 | 14.36 | 535.3 |
| mlx-lm | Qwen/Qwen3-0.6B-MLX-4bit | 128 | 128 | 723.94 | 107.55 | 176.81 | 9.30 | 498.8 |
| kestrel-paged | Qwen/Qwen3-0.6B-MLX-4bit | 512 | 128 | 851.02 | 56.25 | 601.63 | 17.78 | 744.1 |
| mlx-lm | Qwen/Qwen3-0.6B-MLX-4bit | 512 | 128 | 865.86 | 93.90 | 591.32 | 10.65 | 769.1 |
| kestrel-paged | Qwen/Qwen3-0.6B-MLX-4bit | 2048 | 128 | 756.64 | 28.24 | 2706.69 | 35.41 | 1078.1 |
| mlx-lm | Qwen/Qwen3-0.6B-MLX-4bit | 2048 | 128 | 784.39 | 63.25 | 2610.95 | 15.81 | 1162.1 |

### Relative Performance (MLX-LM = 100%)

- **Prefill / Decode Relative (%)**: `Kestrel Throughput / MLX-LM Throughput × 100%` (higher is better; >100% = Kestrel faster)
- **TTFT / TPOT Relative (%)**: `MLX-LM Latency / Kestrel Latency × 100%` (higher is better; >100% = Kestrel lower latency)
- **Memory Saving (%)**: `(MLX-LM Peak - Kestrel Peak) / MLX-LM Peak × 100%` (positive = Kestrel uses less peak memory)

| Engine | Input | Output | Prefill Rel (%) ↑ | Decode Rel (%) ↑ | TTFT Rel (%) ↑ | TPOT Rel (%) ↑ | Peak Memory Saving (%) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-paged | 128 | 128 | 108.8% | 64.7% | 108.8% | 64.7% | -7.3% |
| kestrel-paged | 512 | 128 | 98.3% | 59.9% | 98.3% | 59.9% | 3.3% |
| kestrel-paged | 2048 | 128 | 96.5% | 44.7% | 96.5% | 44.7% | 7.2% |

### Latency Distribution & Tail Confidence

| Engine | Input | N (req) | TTFT P50 / P95 (ms) | E2E P50 (ms) | ITL P50 / P95 / P99 (ms) | ITL P99 Confidence | Load ms |
|---|---:|---:|---:|---:|---:|---|---:|
| kestrel-paged | 128 | 3 | 162.51 / 163.42 (insufficient) | 1987.52 | 13.98 / 16.27 / 17.88 | reliable (n=381) | 674.1 |
| mlx-lm | 128 | 3 | 176.81 / 178.66 (insufficient) | 1357.93 | 9.16 / 10.61 / 11.43 | reliable (n=381) | 681.0 |
| kestrel-paged | 512 | 3 | 601.63 / 609.30 (insufficient) | 2852.67 | 17.55 / 19.85 / 21.74 | reliable (n=381) | 674.1 |
| mlx-lm | 512 | 3 | 591.32 / 613.75 (insufficient) | 1969.38 | 10.80 / 12.41 / 13.30 | reliable (n=381) | 681.0 |
| kestrel-paged | 2048 | 3 | 2706.69 / 2727.72 (insufficient) | 7185.85 | 32.90 / 41.84 / 110.70 | reliable (n=381) | 674.1 |
| mlx-lm | 2048 | 3 | 2610.95 / 2777.22 (insufficient) | 4627.50 | 15.60 / 18.70 / 21.09 | reliable (n=381) | 681.0 |

### Memory Breakdown

> **Apple Silicon Unified Memory Note**: Process RSS and MLX GPU memory overlap in unified physical RAM and must **not** be summed.

| Engine | Input | Model Weight MB | Peak MLX MB | Inference Delta MB | KV Allocated MB | KV Used MB | Process RSS MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| kestrel-paged | 128 | 302.1 | 535.3 | 233.3 | 56.00 | 27.89 | 818.8 |
| mlx-lm | 128 | 302.1 | 498.8 | 196.8 | 28.00 | 28.00 | 755.7 |
| kestrel-paged | 512 | 302.1 | 744.1 | 442.0 | 112.00 | 69.89 | 556.9 |
| mlx-lm | 512 | 302.1 | 769.1 | 467.0 | 84.00 | 70.00 | 606.7 |
| kestrel-paged | 2048 | 302.1 | 1078.1 | 776.0 | 448.00 | 237.89 | 362.8 |
| mlx-lm | 2048 | 302.1 | 1162.1 | 860.0 | 252.00 | 238.00 | 423.2 |

## Correctness Verification (Reference: MLX-LM)

| Engine | Max Abs Error | Mean Abs Error | Cosine Sim | Top-1 Agreement | Top-5 Overlap | Greedy Free Agreement | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `kestrel-paged` | 0.59375 | 0.06483 | 0.999619 | 96.9% | 98.8% | 90.6% | **FAIL** |
