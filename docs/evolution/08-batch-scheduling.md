# 08 · 批调度与流式背压优化

## 背景

[生成与采样实验](03-generation-and-sampling.md)中，4 个活跃请求的贪心采样结果读取耗时从 1508 降到 387 µs，同一并发下的完整请求吞吐从 1.66 变为 1.60 请求/秒。还需测量请求排队、批执行和流式输出各自的影响。

## 问题

**单步采样变快后，整批请求仍没有更快完成。需要查清哪些等待能缩短，哪些工作可以直接省掉。**

- 一个长输入开始预填充时，正在输出的短请求可能要等它处理完才能继续解码。
- 客户端读取很慢时，继续生成会积压输出。用户已断开或已命中停止字符串时，多算的 token 还会占用其他请求的 GPU 时间。
- 提前提交下一步可以尝试减少等待，但如果 A 取消后槽位交给 B，A 的迟到结果可能被误交给 B。

## 方案

1. **分块预填充**。[ServingEngine](../../src/tiny_llm/serving/engine.py)通过 `prefill_step` 限制每轮预填充 token 数，使长输入与活跃解码槽交错推进。修正 `prompt_len == max_seq_len` 边界：提示词已达长度上限时直接以 `finish_reason="length"` 结束且不生成越界 token；`prompt_len == max_seq_len - 1` 时仅输出 1 个 token 后终止，不再进入解码写缓存。
2. **提前提交一步**。通过 `--prefetch`（默认关闭）启用 1 步异步解码。每次提交记录单调步骤号、前驱步骤号、请求代次和槽位版本；统一分页模式下由 [PageCoordinator](../../src/tiny_llm/runtime/paged_step.py) 的 `submit_async` 登记在途引用（`in_flight_refs`），取消请求时先将页转入 `pending_drops`（统计为 `pending_pages`），待 `AsyncStepHandle.complete()` 确认 GPU 完成后才归还空闲列表。仅按序提交仍有效的行，失效行单独丢弃；所有在途行均有效时优先回收结果并释放暂存张量句柄，避免与预填充扩容叠加峰值内存。
3. **按请求限制积压**。通过 `--stream-window W`（默认关闭）启用每请求流控窗口，保证 `unacked_tokens + reserved_steps <= W`。`stream()` 在下游消费完一个块后再调用 `ack()` 归还额度；用完额度的慢请求仅从当步掩码视图中暂停，不阻塞同批正常请求，通过条件变量唤醒并优先处理取消。
4. **及时停止**。仅保留可能匹配停止字符串的文本后缀以及尚未拼完的 UTF-8 替换符尾部，无关文本立即流式输出。命中停止字符串时仅输出匹配位置之前的文本，触发匹配的 token 不确认、不计入 `completion_tokens`（`token_id=None`），后续在途结果丢弃；正常结束（EOS 或长度上限）时刷新剩余未匹配后缀。

```bash
pdm run serve --loader week3 --unified-pages --prefetch --stream-window 4 --prefill-step 128
```

## 实验

```bash
PYTHONPATH=src:. pdm run python -m benchmarks.batch_scheduling --tokens 16 --repeats 3
pdm run pytest tests/serving/test_scheduling_and_backpressure.py tests/test_cli.py
pdm run pytest tests/serving tests/integration tests/runtime
```

- [调度与背压基准](../../benchmarks/batch_scheduling.py)使用 Qwen3-0.6B-MLX-4bit（离线权重、Apple M1、`unified_pages=True`、`grouped_sampling=True`、`max_batch_size=4`）。每组交替轮换执行顺序，取 3 轮中位数，每次运行后校验输出一致性与页池统计（`active_pages == pending_pages == in_flight_refs == 0`）。
- **混批对照**：固定到达顺序为「短、长、短、长」4 个请求，每请求生成 16 个 token，对照 `prefill_step` 为 512、128、64 以及 `prefill_step=128` 启用 `--prefetch` 时的短请求 ITL P99、TTFT P50 和请求吞吐。相同 `prefill_step` 下的输出逐字符一致（改变分块大小本身会在 BF16 边界处引入单 token 舍入差异）。
- **背压对照**：4 路并发流式请求中，1 路慢客户端在收到首个块后阻塞 250 ms 并断开，其余 3 路正常消费 16 个 token。对照 `stream_window` 为关闭、1、2、4 时正常请求完成耗时以及慢客户端断开前额外计算的解码步数。
- [专项测试](../../tests/serving/test_scheduling_and_backpressure.py)覆盖 `max_seq_len` 精确边界、`A 取消 → B 申请页并接管槽位 → A 迟到完成` 时序、排队/预填充/解码阶段取消、重复取消、自然结束竞态、`OutOfPages` 清理、8 路流取消 1 路其余输出不变、50 并发慢读断连与重连，以及跨 token、重叠停止字符串和 UTF-8 多字节分片。

## 效果

### 混批分块预填充与提前提交

**缩小预填充分块可显著降低短请求输出间隔 P99（842.1 → 403.7 → 310.0 ms），代价是吞吐下降；在 `prefill_step=128` 下启用 `--prefetch` 进一步将短请求 ITL P99 降至 375.4 ms，且输出与同步路径完全一致。**

| 配置 | 请求吞吐（req/s） | 全部 TTFT P50（ms） | 短请求 TTFT P50（ms） | 全部 ITL P99（ms） | 短请求 ITL P99（ms） | 总耗时（ms） |
|---|---:|---:|---:|---:|---:|---:|
| `prefill_step=512`, 同步 | 1.185 | 1400.9 | 902.4 | 833.1 | 842.1 | 3376.6 |
| `prefill_step=128`, 同步 | 1.109 | 1631.3 | 1054.9 | 403.7 | 403.7 | 3607.3 |
| `prefill_step=64`, 同步 | 0.982 | 1855.2 | 1143.9 | 313.3 | 310.0 | 4075.2 |
| `prefill_step=128`, `--prefetch` | 1.116 | 1569.8 | 995.7 | 371.5 | 375.4 | 3584.1 |

- `prefill_step=128` 相对 `512` 将短请求 ITL P99 降低 52.1%，总吞吐下降 6.4%；`64` 将短请求 ITL P99 降低 63.2%，吞吐下降 17.1%。
- `prefill_step=128` 启用 `--prefetch` 后，3 轮测试的短请求 ITL P99 均低于同步对照（中位数 -7.0%），总耗时 2/3 轮更短。因总体吞吐提升有限，保留 `--prefetch` 为显式开关。

### 流式背压窗口与取消浪费

**慢客户端断开前额外计算的解码步数严格受 `W - 1` 约束（`W=1` 为 0 步、`W=2` 为 1 步、`W=4` 为 3 步）。**

| 配置 | 正常请求总耗时 P50（ms） | 正常请求总耗时 Max（ms） | 慢客户端断开前多算步数 |
|---|---:|---:|---:|
| 关闭窗口, 同步 | 1504.4 | 1590.6 | 3 |
| `W=1`, 同步 | 1770.8 | 1845.8 | 0 |
| `W=2`, `--prefetch` | 1817.2 | 2021.3 | 1 |
| `W=4`, `--prefetch` | 1541.2 | 1579.0 | 3 |

- `W=1` 和 `W=2` 将慢请求浪费步数分别压到 0 和 1，但会因正常线程逐块等待 `ack()` 降低批合并密度，使正常请求中位耗时增加约 18% 至 21%；`W=4` 在限制积压的同时保持了接近无窗口的正常请求延迟。保留 `--stream-window` 为按需配置项。
- 全部基准和 20 项专项测试中，每个请求均仅终止一次、停止字符串零泄漏，排空 GPU 后 `active_pages`、`pending_pages` 与 `in_flight_refs` 均归零，清空前缀缓存后所有物理页均可复用。
