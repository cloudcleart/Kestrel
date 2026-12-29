<h1><img src="diagrams/kestrel-logo.svg" alt="Kestrel logo" width="38" height="38" align="absmiddle" />&nbsp;&nbsp;Kestrel</h1>

A modular LLM inference, serving, and coding-agent engine for Apple Silicon,
built on MLX arrays and custom C++/Metal kernels (Python package: `tiny_llm`).

> **Upstream attribution**: Forked from [skyzh/tiny-llm](https://github.com/skyzh/tiny-llm).
> Building on the original course codebase, this fork refactors the project
> into five Python layers (`kernels → models → runtime → serving → harness`),
> adds a thread-safe `ServingEngine` with an OpenAI-compatible HTTP API, wires
> the coding-agent harness end-to-end onto the serving stack, and consolidates
> CLI entrypoints and layered tests.

## Highlights

- **Custom C++/Metal Kernels (`kernels` + `src/extensions`)**: Hand-written
  4-bit quantized matvec, fused RMSNorm / RoPE / SwiGLU, FlashAttention,
  tiled SIMD-matrix and Split-K prefill, direct paged decode attention, and
  paged FlashAttention.
- **Multi-Tier Qwen3 Models (`models`)**: Reference, fused-kernel, and
  paged-KV Qwen3 implementations behind a unified model registry and dispatch
  interface, plus MoE layers.
- **Single-Request Runtime (`runtime`)**: Dense and paged KV caches,
  configurable sampling (`temperature`, `top_p`, `top_k`), autoregressive
  decoding, and speculative decoding.
- **Continuous-Batching Serving (`serving`)**: Thread-safe `ServingEngine`
  with chunked prefill, per-request sampling, streaming, stop sequences, and
  cancellation, exposed via a zero-dependency OpenAI-compatible HTTP server
  (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` JSON & SSE).
- **Coding-Agent Harness (`harness`)**: Bounded tool-calling loop with
  workspace isolation, operator approval & effect receipts, checkpoint/resume,
  receipt-backed context compaction, inspect-and-steer pauses, prefix-reusing
  branch evaluation, and bounded range-retrievable tool evidence.

## Architecture

Rust packages follow the same layer boundaries under [runtime](rust/runtime),
[serving](rust/serving) and [harness](rust/harness). Kernels and models
keep their existing Python, MLX and C++/Metal implementations.
The [Rust CLI](rust/cli) mirrors the Python [cli](src/tiny_llm/cli) layout
with [agent.rs](rust/cli/agent.rs) and [serve.rs](rust/cli/serve.rs).
See the [Rust architecture and migration guide](docs/evolution/09-rust-gateway-and-worker.md)
for the current serving paths, target design, known limitations, benchmarks
and setup instructions for the Rust gateway and Python worker.

### Python package

`src/tiny_llm` follows a strictly downward dependency graph, enforced by AST
checks in [`tests/test_architecture_layers.py`](tests/test_architecture_layers.py):

![Kestrel Python package layers](diagrams/architecture.svg)

| Layer | Path | Scope |
|---|---|---|
| **Kernels** | `src/tiny_llm/kernels/` | Core primitives (`basics`, `attention`, `fused`, `quantize`, `paged_cache`) and the sole native extension loader (`_ext.py`). |
| **Models** | `src/tiny_llm/models/` | Model shortcuts (`registry.py`), reusable layers (`layers/`), and Qwen3 tiers (`qwen3/{reference_model,fused_model,paged_model}`). |
| **Runtime** | `src/tiny_llm/runtime/` | Dense/paged KV caches (`kv_cache`, `paged_kv_cache`), sampling (`sampler`), and single-request / speculative generation (`generate`). |
| **Serving** | `src/tiny_llm/serving/` | Batched KV cache (`batch_kv_cache`), continuous batching (`batch`), `ServingEngine` (`engine`), HTTP API (`api`) and UDS worker (`worker`). |
| **Harness** | `src/tiny_llm/harness/` | Protocol (`protocol/`), workspace/receipts/evidence (`tools/`), loop/checkpoints/steering (`session/`), compaction (`context/`), evaluation (`eval/`), branching (`branching.py`), and serving/HTTP clients (`model_client.py`). |
| **CLI** | `src/tiny_llm/cli/` | Command-line entrypoints (`generate`, `batch`, `serve`, `worker`, `agent`). |

Native C++ and Metal kernel sources reside in `src/extensions/`.

## Requirements & Setup

- macOS on Apple Silicon (Metal GPU required for custom-kernel tiers)
- Python `>=3.10, <3.13` and [PDM](https://pdm-project.org/)
- Rust and Cargo for the optional Rust gateway, agent and core tests

```bash
pdm install -v
pdm run build-ext
pdm run check-installation
```

> Run `pdm run build-ext` to rebuild native extensions whenever files under
> `src/extensions/src/` change.

## Usage

### Rust CLI

```bash
cargo run --bin kestrel-agent -- --help
cargo run --bin kestrel-gateway -- --help
```

To build a single command with only its dependencies, run
`cargo build -p kestrel-cli --no-default-features --features agent` or use `serve`.

### Single-Request & Speculative Generation

```bash
# Run Qwen3-0.6B with paged KV & custom kernels (--loader week1 | week2 | week3)
pdm run main --model qwen3-0.6b --loader week3 --prompt "Explain paged attention."

# Loader shortcuts
pdm run main-week1 --model qwen3-0.6b
pdm run main-week2 --model qwen3-0.6b
pdm run main-week3 --model qwen3-0.6b
```

### Continuous Batching

```bash
pdm run batch-main --model qwen3-0.6b --loader week3 --batch-size 4 --prefill-step 128
```

`batch-main`, `serve` and `worker` default to Python scheduling. To use the
Rust planner for continuous batching and chunked prefill on macOS, build
the extension and select it per process.

```bash
PYO3_PYTHON="$PWD/.venv/bin/python" cargo build --locked --release -p kestrel-core --features python
cp target/release/libkestrel_core.dylib target/release/kestrel_core.so
pdm run batch-main --loader week3 --scheduler-backend rust
pdm run worker --scheduler-backend rust --unified-pages --page-backend rust
```

The Python APIs `ServingEngine` and `batch_generate` accept
`scheduler_backend="rust"` independently of KV storage. Only Rust page
management requires unified pages. MLX forward passes, sampling and GPU
completion stay in the Python process.

### Local OpenAI-Compatible HTTP Server

Start `ServingEngine` behind a local HTTP server (built on Python's stdlib
`ThreadingHTTPServer`, no external web framework required):

```bash
pdm run serve --model qwen3-0.6b --loader week3 --host 127.0.0.1 --port 8000
```

Endpoints:

- `GET /health` — liveness probe (`{"status": "ok"}`)
- `GET /v1/models` — active model metadata
- `POST /v1/chat/completions` — OpenAI-compatible chat completions supporting
  JSON responses and `stream: true` SSE, `temperature`, `top_p`, `top_k`,
  `max_tokens`, and `stop` sequences

Example:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-0.6b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128,
    "stream": false
  }'
```

### Local Coding Agent

The coding-agent CLI runs on an embedded `tiny_llm.serving.ServingEngine` by
default, and can also talk to a running `pdm run serve` instance or fall back
to `mlx_lm`:

```bash
# Embedded ServingEngine (default: --backend tiny_llm --loader week3)
pdm run agent --root /tmp/demo-workspace --model qwen3-4b "Inspect README.md and summarize it."

# Connect to a local OpenAI-compatible server
pdm run agent --root /tmp/demo-workspace --server-url http://127.0.0.1:8000 "Inspect README.md."

# Enable operator-approved edits, allow-listed validation command, and receipt log
pdm run agent --root /tmp/demo-workspace \
  --allow-writes \
  --allow-command "pytest -q" \
  --receipt-log receipts.jsonl \
  "Fix the failing test."
```

> Always point `--root` to a disposable workspace without secrets when enabling
> writes or shell commands.

## Testing & Benchmarks

Tests under `tests/` are organized by architecture layer (`kernels`, `models`,
`runtime`, `serving`, `harness`, `integration`) alongside
`test_architecture_layers.py`, `test_cli.py`, and `test_dev_tools.py`.

```bash
# Python test suite
pdm run test

# Run tests for a single layer
pdm run pytest tests/kernels
pdm run pytest tests/serving
pdm run pytest tests/harness

# Verify architecture import boundaries
pdm run pytest tests/test_architecture_layers.py

# Filter by course chapter markers or pytest expressions
pdm run test --week 3 --day 5
pdm run test --week 2 --day 3 -- -k task_3
```

Model-dependent tests skip automatically when the corresponding local weights
are not downloaded.

### Unified Benchmark Suite (Kestrel vs MLX-LM)

Kestrel includes a modular on-device LLM benchmark suite under `benchmarks/`
using **MLX-LM** as the sole external baseline, covering Controlled and Native
E2E inference, Teacher-Forcing / Greedy correctness, Paged KV Cache boundary
& context-growth analysis, standalone Metal kernel benchmarks, Anthropic-style
SVG/PNG charts, and cross-commit regression detection. See
[`docs/benchmarking.md`](docs/benchmarking.md) for the full methodology and
metric definitions.

```bash
# Quick developer regression check (Qwen3-0.6B, Synthetic, Kestrel Paged vs MLX-LM)
pdm run benchmark --suite quick --offline

# Daily standard comparison / full milestone evaluation
pdm run benchmark --suite standard
pdm run benchmark --suite full

# Targeted category benchmarks
pdm run benchmark --category kernel --model qwen3-0.6b
pdm run benchmark --category kv-cache --model qwen3-0.6b
pdm run benchmark --category correctness --model qwen3-0.6b

# Cross-commit performance regression check (replace both example paths)
pdm run benchmark --compare baseline/summary.json current/summary.json
```

Legacy course progression benchmark scripts remain available in `pyproject.toml`:

```bash
pdm run bench
pdm run bench-week2-operators
pdm run bench-serving-progression
pdm run bench-chunked-prefill
pdm run bench-week3-attention
```

## Acknowledgements & License

- **Upstream project**: This repository is forked from
  [skyzh/tiny-llm](https://github.com/skyzh/tiny-llm) by Alex Chi (`skyzh`)
  and contributors. The original course book is available at
  [skyzh.github.io/tiny-llm](https://skyzh.github.io/tiny-llm/).
- **License**: Released under the [Apache License 2.0](LICENSE), preserving the
  upstream license.
