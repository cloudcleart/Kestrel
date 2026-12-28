# 01 · 生成性能基准校准

实施顺序从这里开始。本阶段建立可重复的同步对照，暂不引入异步优化。通用指标见[基准指南](../benchmarking.md)。

## 为什么要先改基准

改造前，[Native 适配器](../../benchmarks/adapters/kestrel.py) 自行执行模型前向、贪心采样和逐步同步，最后统一反分词。只修改 [runtime/generate.py](../../src/tiny_llm/runtime/generate.py) 时，这条路径不会随之变化。

下表取自本地 `benchmark_results/20261212_233313/`。当时为 Apple M1 8 GB、Qwen3-0.6B 4-bit、输出 128 token、每组 3 次，提交 `9fa4a51` 带未提交改动。单位为 Decode tokens/s，不能直接用作新实现的验收基线。

| 输入 token | Kestrel Controlled | Kestrel Native | MLX-LM Controlled | MLX-LM Native |
|---:|---:|---:|---:|---:|
| 128 | 72.42 | 69.63 | 89.40 | 107.55 |
| 512 | 57.43 | 56.25 | 77.97 | 93.90 |
| 2048 | 29.52 | 28.24 | 50.36 | 63.25 |

相对各自的 Controlled，Kestrel Native 低约 2%～5%，MLX-LM Native 高约 20%～26%。两套引擎的执行路径不同，这组数据无法单独量化 Kestrel 引入 `async_eval` 的收益。

## 改造与验证

1. 从单请求运行时提取可逐 token 消费的生成接口。CLI 与 Native 适配器调用同一实现，统一缓存、offset、EOS、长度上限和异常释放。打印与计时分别留给调用方。MLX-LM Native 继续调用其原生生成入口。
2. 在 `tests/benchmarks/` 验证适配器确实调用共享接口，核对相同输入的 token 序列、结束原因和缓存释放。覆盖首 token 即 EOS、固定长度忽略 EOS、提前关闭迭代器和异常退出。对照迁移前后的同步输出，单独记录接口改造开销。
3. Controlled 继续使用统一驱动、贪心采样和逐步同步。Native 在调用方取得可用 token 时记录时间，保留真实反分词路径，不额外逐步同步。区分设备任务提交、token 可用、文本输出和请求清理完成，收尾时核对未完成 GPU 工作。首 token 计入预填充，解码分子为输出数减一。
4. 验证两个模式都实际跑到指定长度和引擎。[入口](../../benchmarks/main.py) 已解除 Native 的 3 样本和 3 次重复上限，按实际传入的样本和重复数执行。检查每个引擎在每种长度下的 `num_observations`，同时查阅跳过记录。大数据集可用 `--num-samples` 缩小范围。

## 实现边界

- Week 2/3 非推测 CLI 与 Kestrel Fused、Paged 系列 Native 共用 `stream_tokens`。保留 CLI 的 logprobs 计算和自定义采样契约。CLI 逐步反分词并打印，两个 Native 引擎按原基准约定在生成完成后统一反分词，TTFT 表示首个可用 token 的时间。Reference 全序列重算与推测解码保持独立。
- Kestrel KV Native 原始 trace 依次记录 token 到达、迭代结束（`generation_end_ns`）、设备排空（`device_drained_ns`）、文本就绪（`request_end_ns`）和采集内存及清理结束（`cleanup_end_ns`）。端到端延迟截至文本就绪。设备提交时间未单独插桩，分析提交与执行重叠时需配合外部跟踪。Native 的逐步间隔包含采样，不能作为纯 GPU 前向耗时。
- [回归测试](../../tests/benchmarks/test_native_generation.py) 检查共享入口、EOS、长度、offset、异常与缓存所有权，以及超过三个长度的基准矩阵。

## 复测方式

在仓库根目录执行。`--offline` 要求模型已缓存。第一次在共享同步实现上保存报告，后续在候选版本上重复相同命令。比较时将示例中的目录替换为各自的实际输出目录。

```bash
pdm run pytest tests/benchmarks
pdm run benchmark --suite quick --offline --category inference --category native-e2e
pdm run benchmark --compare benchmark_results/BASE/summary.json benchmark_results/CURRENT/summary.json
```

**通过条件**：新旧同步输出等价，两种模式的 128、512、2048 输入均有结果，Native 的调用路径有回归测试。对齐设备、模型修订、量化、依赖、输入、种子、预热、重复次数和缓存状态。按长度报告吞吐中位数、波动、首 token 延迟（TTFT）、相邻 token 间隔（ITL）及峰值内存。差异落在波动范围内时增加独立重复，暂不认定提速。若数值回归排查后修复了生产路径，须重建同步基线。

## 首次同步基线（2026-12-24）

本地报告位于 `benchmark_results/20261224_195258/`。运行环境为 `1773b29` 加生成基准校准的工作区改动，Apple M1 8 GB，MLX 0.32.0，MLX-LM 0.31.3，Qwen3-0.6B-MLX-4bit 修订 `173234aa840d113125e9f2271100ddbaf16c9620`。Quick 合成输入，种子 42，每组预热 1 次、独立重复 3 次，两个引擎和两种模式共 36 条记录，每条输出 128 token。

下表为 Kestrel Paged，吞吐列为 Decode 中位数（tokens/s），括号内为样本标准差。旧 Native 为同机单独运行，未与新版本交替，不能据此断言微小变化来自接口改造。

| 输入 token | 旧 Native | 共享循环 Native | Controlled | 新 Native TTFT 中位数 ms | 新 Native ITL P99 ms | 新 Native 峰值 MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 75.07 (1.04) | 74.67 (1.21) | 73.60 (0.89) | 152.37 | 16.09 | 535.34 |
| 512 | 58.08 (0.47) | 58.48 (0.80) | 58.58 (0.59) | 558.17 | 21.11 | 744.10 |
| 2048 | 29.28 (0.80) | 29.61 (1.05) | 29.27 (0.43) | 2552.43 | 60.79 | 1078.10 |

另用相同三组输入逐 token 对照旧、新 Kestrel 适配器，384 个输出 ID、文本和结束原因均一致。同步接口切换未显示超出本轮波动的吞吐差异。这项检查只验证迁移前后行为，跨引擎数值误差留给 [推理数值回归基线](02-inference-numerical-regression.md)。
