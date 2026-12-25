# Metal 长上下文分页注意力优化

前置为 [Python 生成与采样优化](generation-and-sampling.md) 已验收的版本。历史 Controlled Decode 相对 MLX-LM 从 128 输入的 81.0% 降至 2048 输入的 58.6%。先定位耗时，再决定是否调整内核。

## 分离稳定耗时与延迟尖峰

在 2048 输入、128 输出下分别记录 Controlled 和 Native。用外部 GPU 跟踪或独立基准区分 `paged_attention`、`paged_cache_update`、线性层、CPU 提交和池扩容。避免在正式吞吐测量里逐算子强制同步。对齐每步 offset、页边界、容量变化、`storage_growths`、拷贝字节与 ITL。

本地 `20261212_233313/raw_samples.jsonl` 的历史复算如下。每组 3 个请求，各有 127 个解码间隔。诊断列只移除每个请求从第一个输出到第二个输出的间隔，正式结果保留全部样本。

| 2048 输入 | ITL P99，381 个间隔 | 去掉首个间隔后 P99，378 个间隔 | 去掉后最大值 |
|---|---:|---:|---:|
| Controlled | 50.28 ms | 40.31 ms | 61.55 ms |
| Native E2E | 110.70 ms | 59.99 ms | 150.48 ms |

分别对照冷池、预留足够容量的池和已复用的池。复测 2047、2048、2049 等页边界，确认尖峰是否随扩容位置移动。把可重复的扩容证据交给 [KV 页分配与跨层提交](kv-cache-and-scheduling.md#allocator)，其他异常单独排查。若注意力占比不足以解释整体差距，先处理已确认的主要瓶颈。

## GQA 与 Split-KV 联合实验

现有 [Metal 解码内核](../../src/extensions/src/paged_attention.metal#L71) 在同一 threadgroup 内用 32 个 SIMD 组分摊扫描。新增 Split-KV 实验按页区间跨 threadgroup 并行。下表针对解码 L=1，B 为批大小，P 为分区数。

| 变体 | 主内核 threadgroup 数量 | 重点观察 |
|---|---:|---|
| 当前实现 | B × Hq | 基线耗时与带宽 |
| 仅 GQA 共享读取 | B × Hkv | 同组 Q head 复用 K/V，寄存器压力和并行度变化 |
| 仅 Split-KV | B × Hq × P | 分区带来的并行收益和归并成本 |
| 两者组合 | B × Hkv × P | 能否同时降低访存与保持并行度 |

Qwen3-0.6B、B=1 时仅共享读取会使主内核组数从 16 降至 8。比较端到端耗时，不能用逻辑读取次数推算加速比。将 S=512 作为候选切换点，根据设备、长度、批大小与分组比选择分区数，短上下文保留单次执行路径。

每个非空分区计算局部最大值、指数和及未归一化加权输出。归并时统一到全局最大值，指数和与加权输出用相同系数重标后再相除。跳过空分区，全空槽单独处理，避免出现 NaN。计入临时缓冲区、第二次调度及归并耗时。

## 在已有 D=128 特化上验证向量加载

[C++](../../src/extensions/src/paged_attention.cpp#L130) 已分派 BF16 D=128 专用内核。检查编译后是否还有冗余边界判断，单独比较当前标量访问与 64-bit 向量读取（4 × bf16）。验证对齐、寄存器占用和尾页处理，保留其他维度、类型与不满足对齐要求的通用路径。

## 验收

修改 `src/extensions/src/` 后，先重建扩展再运行测试。

```bash
pdm run build-ext
pdm run pytest tests/kernels
pdm run pytest tests/integration
pdm run benchmark --category kernel --model qwen3-0.6b
pdm run benchmark --suite quick --offline
```

- 默认 kernel 基准只测 S=128、512、1024，Paged Decode 为 B=1。另在独立基准扩展至 2048、4096、多批大小、不同 GQA 比例和切换点两侧。对比乱序物理页、未满页、空槽及跨页输出，并复跑 [推理数值回归基线](inference-numerical-regression.md)。
- 探索目标为 S=1024 注意力耗时比（MLX 耗时 / Kestrel 耗时）≥ 0.95，2048 输入的 Controlled Decode 吞吐达到 MLX-LM 的 85%。分别报告内核、整模型、尾延迟和额外内存。只对稳定受益且正确性通过的形状启用新路径。
