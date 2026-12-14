# Kestrel On-Device LLM Benchmark Report

## Environment & Provenance

- **Timestamp (UTC)**: `2026-12-12T15:41:48.436087+00:00`
- **Git Commit**: `9fa4a512688f42f3efcbf660876437e6befcb72f` (dirty=`True`)
- **Hardware**: `Apple M1` / GPU `Apple M1` (7 cores) / Memory `8 GB`
- **OS / Python**: macOS `27.2.1 (26B131)` / Python `3.12.10`
- **MLX / MLX-LM**: `mlx 0.32.0` / `mlx-lm 0.31.3`
- **Model**: `qwen3-0.6b` (revision=`None`, quantization=`{'bits': None, 'group_size': None, 'mode': None}`)

## Kernel Performance

> **Note**: Bandwidth (GB/s) and GFLOPS columns are analytical estimates from tensor traffic/FLOPs divided by wall-clock latency, not hardware counters.

| Operator | Shape | MLX μs | Kestrel μs | Speedup | Numerical Error | Kestrel BW (GB/s est.) | Kestrel GFLOPS (est.) |
|---|---|---:|---:|---:|---:|---:|---:|
| GEMM | `M=128, K=1024, N=3072` | 831.4 | 826.2 | 1.01x | 0.00e+00 | 8.9 | 974.7 |
| GEMM | `M=512, K=1024, N=3072` | 2321.4 | 2313.6 | 1.00x | 0.00e+00 | 4.5 | 1392.3 |
| GEMV | `B=1, M=1, K=1024, N=3072` | 353.0 | 352.4 | 1.00x | 0.00e+00 | 17.9 | 17.9 |
| GEMV | `B=4, M=1, K=1024, N=3072` | 932.9 | 844.5 | 1.10x | 0.00e+00 | 7.5 | 29.8 |
| Quantized Linear (q_proj) | `M=1, K=1024, N=2048` | 255.4 | 253.4 | 1.01x | 1.00e+00 | 4.4 | 16.5 |
| Quantized Linear (q_proj) | `M=4, K=1024, N=2048` | 395.9 | 376.1 | 1.05x | 1.00e+00 | 3.0 | 44.6 |
| Quantized Linear (q_proj) | `M=128, K=1024, N=2048` | 983.5 | 1358.4 | 0.72x | 1.00e+00 | 1.4 | 395.2 |
| Quantized Linear (q_proj) | `M=512, K=1024, N=2048` | 2582.4 | 4204.1 | 0.61x | 0.00e+00 | 1.0 | 510.8 |
| Quantized Linear (gate_proj) | `M=1, K=1024, N=3072` | 305.2 | 305.6 | 1.00x | 5.00e-01 | 5.5 | 20.6 |
| Quantized Linear (gate_proj) | `M=4, K=1024, N=3072` | 376.7 | 362.1 | 1.04x | 1.00e+00 | 4.7 | 69.5 |
| Quantized Linear (gate_proj) | `M=128, K=1024, N=3072` | 1170.1 | 1761.2 | 0.66x | 0.00e+00 | 1.5 | 457.2 |
| Quantized Linear (gate_proj) | `M=512, K=1024, N=3072` | 3800.4 | 6324.0 | 0.60x | 0.00e+00 | 0.9 | 509.4 |
| Quantized Linear (down_proj) | `M=1, K=3072, N=1024` | 293.2 | 304.2 | 0.96x | 1.19e+00 | 5.5 | 20.7 |
| Quantized Linear (down_proj) | `M=4, K=3072, N=1024` | 355.3 | 351.5 | 1.01x | 1.62e+00 | 4.8 | 71.6 |
| Quantized Linear (down_proj) | `M=128, K=3072, N=1024` | 1192.3 | 1781.1 | 0.67x | 2.00e+00 | 1.5 | 452.1 |
| Quantized Linear (down_proj) | `M=512, K=3072, N=1024` | 3853.7 | 6331.0 | 0.61x | 0.00e+00 | 0.9 | 508.8 |
| RMSNorm | `B=1, L=1, D=1024` | 254.2 | 242.9 | 1.05x | 0.00e+00 | 0.0 | 0.0 |
| RMSNorm | `B=1, L=128, D=1024` | 277.7 | 286.2 | 0.97x | 0.00e+00 | 1.8 | 1.8 |
| RMSNorm | `B=1, L=512, D=1024` | 286.6 | 292.4 | 0.98x | 0.00e+00 | 7.2 | 7.2 |
| RoPE | `B=1, L=1, H=16, D=128` | 229.6 | 240.6 | 0.95x | 0.00e+00 | 0.0 | 0.1 |
| RoPE | `B=1, L=128, H=16, D=128` | 251.6 | 264.9 | 0.95x | 3.91e-03 | 4.0 | 5.9 |
| RoPE | `B=1, L=512, H=16, D=128` | 308.3 | 336.9 | 0.92x | 7.81e-03 | 12.5 | 18.7 |
| Softmax | `1x16x1x512` | 191.6 | 204.7 | 0.94x | 0.00e+00 | 0.3 | 0.2 |
| Softmax | `1x16x128x128` | 264.3 | 257.6 | 1.03x | 0.00e+00 | 8.1 | 5.1 |
| Softmax | `1x1x151936` | 262.0 | 266.0 | 0.99x | 0.00e+00 | 4.6 | 2.9 |
| SwiGLU | `B=1, L=1, I=3072` | 192.5 | 184.9 | 1.04x | 3.12e-02 | 0.1 | 0.1 |
| SwiGLU | `B=1, L=128, I=3072` | 447.2 | 368.6 | 1.21x | 3.12e-02 | 6.4 | 5.3 |
| SwiGLU | `B=1, L=512, I=3072` | 824.7 | 528.0 | 1.56x | 6.25e-02 | 17.9 | 14.9 |
| Attention (Decode Custom) | `B=1, Hq=16, Hkv=8, L=1, S=64, D=128` | 288.0 | 339.3 | 0.85x | 0.00e+00 | 0.8 | 1.5 |
| Attention (Decode Custom) | `B=1, Hq=16, Hkv=8, L=1, S=128, D=128` | 308.4 | 393.7 | 0.78x | 0.00e+00 | 1.4 | 2.7 |
| Attention (Decode Custom) | `B=1, Hq=16, Hkv=8, L=1, S=256, D=128` | 380.9 | 532.5 | 0.72x | 5.96e-08 | 2.0 | 3.9 |
| Paged Attention | `B=1, Hq=16, Hkv=8, L=1, S=128, D=128, P=128` | 310.9 | 390.8 | 0.80x | 0.00e+00 | 1.4 | 2.7 |
| Paged Attention | `B=1, Hq=16, Hkv=8, L=1, S=512, D=128, P=128` | 389.9 | 540.6 | 0.72x | 2.44e-04 | 3.9 | 7.8 |
| Paged Attention | `B=1, Hq=16, Hkv=8, L=1, S=1024, D=128, P=128` | 432.1 | 631.4 | 0.68x | 9.54e-07 | 6.7 | 13.3 |
| Flash Attention (Paged MMA) | `B=1, Hq=16, Hkv=8, L=128, S=128, D=128` | 554.5 | 634.1 | 0.87x | 1.56e-02 | 2.5 | 105.8 |
| Flash Attention (Paged MMA) | `B=1, Hq=16, Hkv=8, L=512, S=512, D=128` | 1367.8 | 1461.8 | 0.94x | 1.56e-02 | 4.3 | 734.5 |
| Flash Attention (Paged MMA) | `B=1, Hq=16, Hkv=8, L=1024, S=1024, D=128` | 4290.3 | 4766.9 | 0.90x | 1.56e-02 | 2.6 | 901.0 |
| Sampling (Greedy) | `B=1, V=151936` | 276.7 | 274.1 | 1.01x | 0.00e+00 | 2.2 | 0.6 |
| Sampling (Top-k/Top-p) | `B=1, V=151936, k=50, p=0.9` | 1798.8 | 2556.0 | 0.70x | N/A | 0.7 | 0.3 |
