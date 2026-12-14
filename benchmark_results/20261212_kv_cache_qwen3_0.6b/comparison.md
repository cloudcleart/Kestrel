# Kestrel On-Device LLM Benchmark Report

## Environment & Provenance

- **Timestamp (UTC)**: `2026-12-12T15:45:43.839715+00:00`
- **Git Commit**: `9fa4a512688f42f3efcbf660876437e6befcb72f` (dirty=`True`)
- **Hardware**: `Apple M1` / GPU `Apple M1` (7 cores) / Memory `8 GB`
- **OS / Python**: macOS `27.2.1 (26B131)` / Python `3.12.10`
- **MLX / MLX-LM**: `mlx 0.32.0` / `mlx-lm 0.31.3`
- **Model**: `qwen3-0.6b` (revision=`None`, quantization=`{'bits': None, 'group_size': None, 'mode': None}`)

## KV Cache Performance

| Backend | Context Length | KV Used | KV Allocated | Fragmentation | Growth Count | Copied Bytes | Decode P50 ms | Attn P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kestrel_paged` | 128 | 15.97 MB | 56.00 MB | 71.5% | 28 | 0.00 MB | 0.563 | 0.321 |
| `kestrel_dense` | 128 | 15.97 MB | 15.97 MB | 0.0% | 504 | 268.73 MB | 0.654 | 0.360 |
| `mlx_lm_cache` | 128 | 15.97 MB | 28.00 MB | 43.0% | 0 | 0.00 MB | 0.646 | 0.342 |
| `kestrel_paged` | 256 | 29.97 MB | 56.00 MB | 46.5% | 28 | 0.00 MB | 0.904 | 0.560 |
| `kestrel_dense` | 256 | 29.97 MB | 29.97 MB | 0.0% | 504 | 520.73 MB | 0.789 | 0.477 |
| `mlx_lm_cache` | 256 | 29.97 MB | 56.00 MB | 46.5% | 28 | 28.00 MB | 0.623 | 0.349 |
| `kestrel_paged` | 512 | 57.97 MB | 112.00 MB | 48.2% | 56 | 56.00 MB | 0.871 | 0.603 |
| `kestrel_dense` | 512 | 57.97 MB | 57.97 MB | 0.0% | 504 | 1024.73 MB | 0.907 | 0.548 |
| `mlx_lm_cache` | 512 | 57.97 MB | 84.00 MB | 31.0% | 28 | 56.00 MB | 0.581 | 0.336 |
| `kestrel_paged` | 1024 | 113.97 MB | 224.00 MB | 49.1% | 84 | 168.00 MB | 1.111 | 0.861 |
| `kestrel_dense` | 1024 | 113.97 MB | 113.97 MB | 0.0% | 504 | 2032.73 MB | 1.472 | 0.855 |
| `mlx_lm_cache` | 1024 | 113.97 MB | 140.00 MB | 18.6% | 28 | 112.00 MB | 0.668 | 0.432 |
| `kestrel_paged` | 2048 | 225.97 MB | 448.00 MB | 49.6% | 112 | 392.00 MB | 1.960 | 1.510 |
| `kestrel_dense` | 2048 | 225.97 MB | 225.97 MB | 0.0% | 504 | 4048.73 MB | 3.039 | 1.675 |
| `mlx_lm_cache` | 2048 | 225.97 MB | 252.00 MB | 10.3% | 28 | 224.00 MB | 1.135 | 0.737 |
| `kestrel_paged` | 4096 | 449.97 MB | 896.00 MB | 49.8% | 140 | 840.00 MB | 2.362 | 1.941 |
| `kestrel_dense` | 4096 | 449.97 MB | 449.97 MB | 0.0% | 504 | 8080.73 MB | 3.907 | 2.811 |
| `mlx_lm_cache` | 4096 | 449.97 MB | 476.00 MB | 5.5% | 28 | 448.00 MB | 1.195 | 0.861 |

- **Lifecycle / Leak Check**: passed=`True`, reused_pages=`27`, leaked_pages=`False`, post_warmup_mem_delta=`0.000 MB`
