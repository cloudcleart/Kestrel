# M0 Python 执行面热路径

前置为 [B0 基准校准](b0-benchmark.md) 和 [B1 正确性基线](b1-correctness.md)。分别测量单请求贪心生成、随机采样和批量服务，三类收益分开报告。

## T0.1 单请求生成流水线

在 B0 提取的共享循环中，先保持同步基线，再尝试提前提交一步。第 `t` 步的设备 token 可直接作为下一步输入，提交 `mx.async_eval` 后再读取第 `t` 步结果并反分词。避免把 token 先转成 Python 整数再构造下一步输入。

- 已知达到长度上限时不再提交。EOS、Stop、取消或异常使预提交结果失效时，禁止输出或发布这部分 KV，等相关设备工作完成后再复用页。首版最多提前一步，先验证贪心路径。
- [simple_generate](../../src/tiny_llm/runtime/generate.py#L112) 的默认贪心路径可尝试直接对 logits 取 `argmax`，已有的直接取最大值路径无需重复修改。验证低精度舍入及并列最大值的结果，保留自定义 sampler 的 logprobs 输入契约。
- 固定同一组输入分别比较同步与异步版本。核对 token、结束原因、缓存位置和释放，覆盖首 token 即结束、只生成一个 token、跨页、提前退出和模型异常。报告 TTFT、Decode、ITL P99、峰值内存及额外计算步数。

## T0.2 采样与元数据

[当前 sampler](../../src/tiny_llm/runtime/sampler.py#L52) 对 Top-k 使用第 k 大值作阈值，并列项可能超过 k 个。先保持这个语义，常规情形只对候选排序，遇到边界并列时保留所有并列项或回退到等价路径。Top-p 在候选分布上归一化，采样后按排序索引映射回 token ID，省去反向全词表排序。

单独验证温度、仅 Top-p、k 超过词表、并列、批量输入及采样分布。固定种子便于复现，索引顺序变化时还要检查候选概率。历史微基准为 2.556 ms（B=1、V=151936、k=50、p=0.9），探索目标低于 0.3 ms。Native 的贪心测试不经过该分支。

[paged_attention](../../src/tiny_llm/kernels/attention.py#L324) 目前承担页号范围、重复页、长度和填充值检查，[C++ 边界](../../src/extensions/src/paged_attention.cpp#L78) 只检查布局等条件。保留默认检查。先测量元数据构造和读取成本，只有在上游已验证同一份不可变页表时才考虑消除重复检查，保留非法输入测试。

## T0.3 批量服务

先在 [ServingEngine](../../src/tiny_llm/serving/engine.py#L141) 合并活跃行的采样求值，保留每行采样参数、空槽与请求顺序。单独比较逐行和批量求值。再尝试批量提前提交，记录每一步的请求身份与槽位版本，迟到结果不得交给新请求。无法保证在途页面安全时继续使用同步批解码，待 [M2.3](m2-control-plane.md#scheduler) 再启用。

使用独立服务测试和压测覆盖混合采样、分块预填充、不同停止条件、取消与槽位复用。按并发数报告请求吞吐、TTFT 和 ITL，单请求 Native 不能代替批服务验收。

## 验收

```bash
pdm run pytest tests/runtime tests/kernels
pdm run pytest tests/serving tests/benchmarks
pdm run benchmark --category kernel --model qwen3-0.6b
pdm run benchmark --suite quick --offline --category inference --category native-e2e
```

按 B0 比较同步与候选报告，复跑 B1。原定 Native Decode 提升 15% 作为探索目标，按输入长度分别报告。只有输出和资源行为符合约定、目标场景稳定受益、Controlled 及其他关键场景无超出噪声的回退，才切换对应默认路径。
