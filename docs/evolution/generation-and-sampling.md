# Python 生成与采样优化

前置为 [生成性能基准校准](generation-benchmark-calibration.md) 和 [推理数值回归基线](inference-numerical-regression.md)。分别测量单请求贪心生成、随机采样和批量服务，三类收益分开报告。

## 单请求生成流水线

在 CLI 与 Native 基准共用的生成循环中，先保持同步基线，再尝试提前提交一步。第 `t` 步的设备 token 可直接作为下一步输入，提交 `mx.async_eval` 后再读取第 `t` 步结果并反分词。避免把 token 先转成 Python 整数再构造下一步输入。

- 已知达到长度上限时不再提交。EOS、Stop、取消或异常使预提交结果失效时，禁止输出或发布这部分 KV，等相关设备工作完成后再复用页。首版最多提前一步，先验证贪心路径。
- [simple_generate](../../src/tiny_llm/runtime/generate.py#L112) 的默认贪心路径可尝试直接对 logits 取 `argmax`，已有的直接取最大值路径无需重复修改。验证低精度舍入及并列最大值的结果，保留自定义 sampler 的 logprobs 输入契约。
- 固定同一组输入分别比较同步与异步版本。核对 token、结束原因、缓存位置和释放，覆盖首 token 即结束、只生成一个 token、跨页、提前退出和模型异常。报告 TTFT、Decode、ITL P99、峰值内存及额外计算步数。

## Top-k 和 Top-p 采样与页表校验

[当前 sampler](../../src/tiny_llm/runtime/sampler.py#L52) 对 Top-k 使用第 k 大值作阈值，并列项可能超过 k 个。先保持这个语义，常规情形只对候选排序，遇到边界并列时保留所有并列项或回退到等价路径。Top-p 在候选分布上归一化，采样后按排序索引映射回 token ID，省去反向全词表排序。

单独验证温度、仅 Top-p、k 超过词表、并列、批量输入及采样分布。固定种子便于复现，索引顺序变化时还要检查候选概率。历史微基准为 2.556 ms（B=1、V=151936、k=50、p=0.9），探索目标低于 0.3 ms。Native 的贪心测试不经过该分支。

[paged_attention](../../src/tiny_llm/kernels/attention.py#L324) 目前承担页号范围、重复页、长度和填充值检查，[C++ 边界](../../src/extensions/src/paged_attention.cpp#L78) 只检查布局等条件。保留默认检查。先测量元数据构造和读取成本，只有在上游已验证同一份不可变页表时才考虑消除重复检查，保留非法输入测试。

## 批量采样与请求取消

先在 [ServingEngine](../../src/tiny_llm/serving/engine.py#L141) 合并活跃行的采样求值，保留每行采样参数、空槽与请求顺序。单独比较逐行和批量求值。再尝试批量提前提交，记录每一步的请求身份与槽位版本，迟到结果不得交给新请求。无法保证在途页面安全时继续使用同步批解码，待 [批调度与异步取消](kv-cache-and-scheduling.md#scheduler) 支持安全回收后再启用。

使用独立服务测试和压测覆盖混合采样、分块预填充、不同停止条件、取消与槽位复用。按并发数报告请求吞吐、TTFT 和 ITL，单请求 Native 不能代替批服务验收。

## 验收

```bash
pdm run pytest tests/runtime tests/kernels
pdm run pytest tests/serving tests/benchmarks
pdm run benchmark --category kernel --model qwen3-0.6b
pdm run benchmark --suite quick --offline --category inference --category native-e2e
```

按生成性能基准的校准方法比较同步与候选报告，复跑推理数值回归套件。原定 Native Decode 提升 15% 作为探索目标，按输入长度分别报告。只有输出和资源行为符合约定、目标场景稳定受益、Controlled 及其他关键场景无超出噪声的回退，才切换对应默认路径。

## 实测结果与默认策略

Apple M1 8 GB，MLX 0.32.0，模型和修订同 [推理数值回归基线](inference-numerical-regression.md)。保留同步生成、逐行服务采样和完整页表校验。单请求用 `pdm run main-week3 --prefetch` 开启一步预提交，批服务用 `ServingEngine(..., grouped_sampling=True)` 合并采样。两者独立。批解码仍同步，当前调度器没有为在途计算保留页和槽位版本。

**数值回归未发现新增差异，原验收仍失败。** 种子 42 的 `correctness` 全部字段与历史报告一致。种子 43 本次额外开启了算子消融，排除旧报告未运行的 `diagnostics` 后全部字段一致。两个种子的 14 个样本平均绝对误差均超过原阈值 0.05，两次仍返回 2。数值回归套件使用独立的模型比较循环，生成路径另行核对。

### 单请求

固定种子 42，每个输入生成 32 个 token，不启用 EOS，交替运行两轮，取中位数。表内均为同步 / 提前一步。两种模式的 token 和最终 KV 位置一致，另与 `f71e64c` 的同步循环逐 token 核对，三组均一致。

| 输入 | Decode tok/s | TTFT ms | ITL P99 ms | 峰值 MiB |
|---:|---:|---:|---:|---:|
| 128 | 44.58 / 35.89 | 408 / 445 | 26.87 / 96.07 | 535.34 / 535.34 |
| 512 | 28.09 / 39.06 | 1353 / 1494 | 77.55 / 33.47 | 725.60 / 725.60 |
| 2048 | 17.14 / 16.27 | 7770 / 7140 | 278.46 / 174.07 | 1033.10 / 1037.72 |

仅 512 的 Decode 增幅超过 15%。到长度上限额外计算 0 步，提前遇到 EOS 或关闭生成器最多多算 1 步。调用方借出的缓存需由生成器独占至耗尽或显式关闭，关闭时等待未完成的计算，再回退未消费的 KV。不支持回退的借用缓存与自定义 sampler 走同步路径。贪心直接取原始 logits 的第一个最大值，BF16 下可能与减去归一化常数后产生的并列结果不同。自定义 sampler 仍收到 logprobs。

Quick 基准每例输出 128 个 token，三轮。相对本地报告 `20261224_195258`，比较器返回 **WARNING**。按输入 128、512、2048 排列，Kestrel 同步 Native Decode 从 74.67、58.48、29.61 降至 50.59、39.36、22.53 tok/s，Controlled 从 73.60、58.58、29.27 降至 49.32、35.98、21.79。同期未改动的 MLX-LM Native 也从 110.53、95.56、61.03 降至 58.66、53.10、37.49。跨时段测量存在明显波动，无法把这些下降单独归因于生成与采样优化，性能验收仍有告警。

### 随机采样和元数据

- B=1、V=151936、k=50、p=0.9，Kernel 报告中 Kestrel 从 7.508 降至 1.752 ms，同期 MLX-LM 从 7.104 降至 2.835 ms。未达到 0.3 ms，不能将跨时段比值当作稳定加速比。单请求检查第 k 与第 k+1 名是否并列，需要一次主机读取。并列时保留全部阈值候选。合并采样时用全行掩码避免逐行读取。排序后直接映射回 ID，随机数与 ID 的对应顺序可能变化，测试按候选概率验收。
- 单行 16 页、2048 个位置，构造页表和长度并读回约 2.33 µs。该值不含注意力计算或完整校验。上游没有提供已验证的不可变页表，保留边界检查。

### 批服务

表内为逐行 / 合并。单独测量相同 BF16 logits 上的贪心读取，交替 40 轮。完整服务每轮同时提交请求，分块大小 8，每请求生成 12 个 token，交替 4 轮取中位数。TTFT 包含排队，ITL 按调用方收到每批结果的时刻计算。小样本 P99 仅供观察。

| 并发 | 贪心读取 µs | 请求/s | TTFT ms | ITL P99 ms |
|---:|---:|---:|---:|---:|
| 1 | 291 / 295 | 1.78 / 1.96 | 427 / 369 | 23 / 19 |
| 2 | 756 / 382 | 1.65 / 1.58 | 645 / 603 | 310 / 283 |
| 4 | 1508 / 387 | 1.66 / 1.60 | 1110 / 1127 | 432 / 396 |

合并读取在多行时更快，端到端吞吐未稳定提高。另一次与旧提交交替运行的并发 4 测量为 1.54 / 1.33 请求每秒。

### 独立复测

从仓库根目录运行，需已缓存模型和已构建扩展。原始结果写至标准输出。

```bash
PYTHONPATH=src:. pdm run python -m benchmarks.generation_and_serving --mode single --tokens 32 --repeats 2
PYTHONPATH=src:. pdm run python -m benchmarks.generation_and_serving --mode metadata
PYTHONPATH=src:. pdm run python -m benchmarks.generation_and_serving --mode rows --repeats 40
PYTHONPATH=src:. pdm run python -m benchmarks.generation_and_serving --mode batch --tokens 12 --repeats 4
```
