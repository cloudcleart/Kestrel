# Kestrel On-Device LLM Benchmark Guide

This guide documents Kestrel's standardized on-device LLM inference benchmark suite (`benchmarks/`), using **MLX-LM** as the sole external baseline.

## Architecture Overview

```text
benchmarks/
├── adapters/      # Unified InferenceEngineAdapter (Kestrel tiers + MLX-LM baseline)
├── datasets/      # Deterministic Synthetic matrix, ShareGPT, LongBench + local cache
├── metrics/       # Latency (P50/P90/P95/P99 + confidence), Throughput, Memory, Correctness
├── runners/       # Controlled & Native E2E inference, Correctness, KV Cache, Kernel
├── reports/       # Environment metadata, JSON/JSONL, CSV, Markdown, Anthropic-style SVG+PNG
├── configs/       # quick.yaml, standard.yaml, full.yaml
├── regression.py  # Cross-commit comparison with comparability & variance guards
└── main.py        # Unified CLI entrypoint (`pdm run benchmark`)
```

Dependency direction is strictly one-way: `benchmarks/` depends on `tiny_llm` (Kestrel) and `mlx_lm`, while `src/tiny_llm/` never imports `benchmarks/`.

## Compared Engine Configurations

Every benchmark report explicitly discloses weight format, quantization, attention backend, linear backend, KV cache implementation, and custom Metal kernels:

| Engine ID | Model Class | Linear Backend | Attention Backend | KV Cache |
|---|---|---|---|---|
| `mlx-lm` | `mlx_lm` Qwen3 (Baseline) | `mx.quantized_matmul` | `mx.fast.scaled_dot_product_attention` | `mlx_lm.KVCache` (`step=256`) |
| `kestrel-paged` (`kestrel`) | `Qwen3PagedModel` (default) | `mx.quantized_matmul` | Kestrel Metal `paged_attention` (decode + MMA FlashAttention) | `TinyKvPagedCache` (`page_size=128`) |
| `kestrel-paged-custom-linear` | `Qwen3PagedModel` (`use_mlx_quantized_linear=False`) | Kestrel Metal `quantized_matvec` / `simd-matmul+split-k` | Kestrel Metal `paged_attention` | `TinyKvPagedCache` (`page_size=128`) |
| `kestrel-fused` | `Qwen3FusedModel` (`checkpoint="split-k"`) | Kestrel Metal `quantized_matvec` / `simd-matmul+split-k` | Kestrel Metal `decode_attention` (`S<=256`) / FP32 grouped SDPA | `TinyKvFullCache` (dense `mx.concat`) |
| `kestrel-reference` | `Qwen3ReferenceModel` | `mx.matmul` (dequantized BF16) | Readable FP32 grouped SDPA | None (full recompute) |

## Standardized Metric Formulas

- **Prefill Throughput**: `Input Tokens / Prefill Time` (tokens/s)
- **Decode Throughput**: `(Output Tokens - 1) / Decode Time` (tokens/s; the first output token is produced by prefill and excluded from decode)
- **TPOT**: `Decode Time / (Output Tokens - 1)` (ms/token)
- **Output Throughput**: `Output Tokens / E2E Time` (tokens/s)
- **Relative Throughput (MLX-LM = 100%)**: `Kestrel Throughput / MLX-LM Throughput × 100%` (higher is better)
- **Relative Latency (MLX-LM = 100%)**: `MLX-LM Latency / Kestrel Latency × 100%` (higher is better)
- **Memory Saving**: `(MLX-LM Memory - Kestrel Memory) / MLX-LM Memory × 100%` (positive = Kestrel uses less)

> **Apple Silicon Unified Memory Note**: Process RSS and MLX GPU allocations overlap in physical RAM and are always reported separately — never summed.

## Benchmark Suites & CLI Usage

### Predefined Suites

```bash
# Quick developer regression check (Qwen3-0.6B, Synthetic 128/512/2048, Kestrel Paged vs MLX-LM)
pdm run benchmark --suite quick --offline

# Qwen3 correctness only, including page boundaries, MLX controls and ablations
pdm run benchmark --suite b1 --offline --seed 42

# Standard daily comparison (Qwen3-0.6B + Qwen3-4B, Synthetic + ShareGPT, all available tiers)
pdm run benchmark --suite standard

# Full milestone evaluation (all models, Synthetic + ShareGPT + LongBench + KV Cache + Kernels + Correctness)
pdm run benchmark --suite full
```

### Targeted Runs

```bash
# Single engine & model
pdm run benchmark --engine kestrel --model qwen3-4b
pdm run benchmark --engine mlx-lm --model qwen3-4b

# Public datasets (cached outside Git under ~/.cache/kestrel_benchmarks/datasets)
pdm run benchmark --dataset sharegpt --num-samples 100 --sharegpt-mode both
pdm run benchmark --dataset longbench --num-samples 50

# Specialized categories
pdm run benchmark --category kernel --model qwen3-0.6b
pdm run benchmark --category kv-cache --model qwen3-0.6b
pdm run benchmark --category correctness --model qwen3-0.6b --engine kestrel-paged --engine kestrel-fused
pdm run benchmark --category native-e2e --model qwen3-0.6b

# Cross-commit regression comparison
pdm run benchmark --compare benchmark_results/<baseline>/summary.json benchmark_results/<current>/summary.json
```

### Common Options

- `--model`, `--engine`, `--dataset`, `--category`
- `--input-len`, `--output-len`, `--batch-size`
- `--warmup`, `--repeats`, `--dataset-repeats`, `--seed` (default `42`)
- `--offline`, `--output-dir`, `--cooldown-seconds`, `--no-isolate`

## Fairness & Synchronization Protocol

1. **Two Separated Measurement Regimes**:
   - **Controlled Benchmark**: Unified step-by-step driver (`logits_to_keep=1`, greedy argmax, explicit `mx.synchronize()` before start and `mx.eval()` + `mx.synchronize()` before stop, `time.perf_counter_ns()`).
   - **Native E2E Benchmark**: Calls MLX-LM's real `generate_step` (retaining `mx.async_eval` pipelining and chunked prefill) vs Kestrel's native single-request loop.
2. **Process & Thermal Isolation**: Engines never execute concurrently. Each `(engine, repeat)` runs sequentially in a fresh Python subprocess with alternating forward/reverse order across repeats.
3. **Separated Correctness Verification**: Logits comparisons (Teacher Forcing + Greedy Free Generation) run separately so copying logits never perturbs performance runs.
4. **Zero Download Pollution**: Hugging Face snapshots are resolved before timing `load_model()`.

## Output Structure

Each run writes a self-contained directory under `benchmark_results/<YYYYMMDD_HHMMSS>/`:

- `environment.json`: Git SHA, dirty flag, macOS/CPU/GPU/RAM, MLX/MLX-LM versions, model revision, dataset manifests.
- `config.json`: Exact run parameters.
- `raw_samples.jsonl`: Full raw per-request records including nanosecond token timestamps.
- `summary.json` / `summary.csv`: Aggregated medians, latency percentiles with tail-confidence tags, and memory stats.
- `comparison.md`: Standardized Markdown report with Inference, Relative, Kernel, KV Cache, Memory, and Correctness tables.
- `charts/`: Publication-grade SVG + PNG charts (`prefill_throughput`, `decode_throughput`, `ttft`, `tpot`, `peak_memory`, `kv_cache_memory`, `kernel_speedup`, `relative_performance`).

## Numerical diagnostics

The [inference numerical regression protocol](evolution/02-inference-numerical-regression.md) includes per-prediction top-two logits, margins, forced histories, independent greedy sequences and strict per-sample verdicts. Prediction 0 is the prefill result. The `b1` regression suite additionally runs MLX repeatability and FP32 attention controls, plus Qwen3 Paged substitutions at the lengths selected by `ablation_lengths`. These diagnostics run outside timed inference. A correctness failure or incomplete coverage returns status 2. Inspect `comparison.md` and `summary.json` before treating a run as a baseline.

## Running Benchmark Unit Tests (No GPU Required)

```bash
pdm run pytest tests/benchmarks
```
