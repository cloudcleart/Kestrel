# 推理网关与 GPU Worker 拆分

前置为 [批调度与异步取消](kv-cache-and-scheduling.md#scheduler)。网关处理 HTTP/SSE、模板、分词与增量反分词、Stop、背压和断连。Python Worker 持有 GPU stream、模型、KV 张量以及 Rust 控制面，负责批量执行、EOS 和长度上限。两进程只交换控制消息与 token。

## 协议与流量控制

新增 `protocol/`（`kestrel-proto`），定义 OpenAI 请求、响应、SSE 和错误结构，以及本机 UDS 帧。采用大端 `u32` 长度加 MessagePack，约定协议版本、最大帧长和异常帧处理。连接建立时核对模型、tokenizer 修订、特殊 token 和上下文上限。

| 方向 | 拟议消息 | 关键字段 |
|---|---|---|
| 网关 → Worker | `Submit`、`Ack`、`Cancel`、`Ping` | 请求身份、prompt token、采样参数、发送窗口、累计确认序号、取消原因 |
| Worker → 网关 | `Token`、`Finished`、`Error`、`Stats`、`Pong` | 请求身份、token 序号与 ID、结束原因、用量、队列及页分类统计 |

- 请求身份包含连接代次和请求 ID。序号按请求单调递增，重复确认或取消不得重复释放资源。每个请求最多一个终态，重连后丢弃旧代次事件。
- 采用按请求计数的滑动窗口。窗口为 W 时，未确认 token 与已预留但未发出的生成步合计不得超过 W，提前计算也占额度。网关完成 Stop 检查且有下游缓冲空间后才累计确认。慢客户端只暂停自己的新工作，取消消息优先于普通数据。
- 网关保留仍可能构成 Stop 的文本后缀，正确处理跨 token、重叠字符串与 UTF-8 分片。命中后仅发送匹配位置之前的文本，结束原因为 `stop`，不确认触发匹配的 token，发送 `Cancel` 并丢弃后续事件。正常结束时冲刷未匹配的后缀。
- 客户端可见的 Stop 泄漏必须为零。按上述窗口规则，匹配 token 后最多还有 W−1 个已获额度的生成步。分别记录实际额外计算、取消生效延迟与客户端用量，不能把丢弃的后续 token 计入响应。比较不同窗口下的吞吐与延迟，再选默认值。

**验收**：`cargo test -p kestrel-proto`，另做 Rust 与 Python 双向编解码、拆包粘包、超长帧、延迟确认、重复事件和重连测试。覆盖 W=1、W=2 和较大窗口，检查慢消费者场景下的额度守恒。

## GPU Worker 的批执行与资源回收

`src/tiny_llm/serving/worker.py` 非阻塞接收消息，执行 `StepPlan`。收到取消后停止新调度，按 [KV 缓存回收规则](kv-cache-and-scheduling.md#scheduler) 释放凭证和在途引用。连接关闭时取消该连接的请求。托管进程在网关退出或收到终止信号时停止接单、排空 GPU、清理缓存并退出。独立 Worker 可继续服务其他连接。

**验收**：UDS 集成测试至少覆盖 8 路流式请求。取消其中一路后，其余输出与对照一致，被取消请求的凭证在设备工作完成后释放。验证预填充中断、Worker 异常退出和网关重连，不自动重放已输出部分内容的请求。

## 推理网关的流式响应与背压

- `tokio` + `axum` 提供 `GET /health`、`GET /v1/models`、`GET /metrics` 和 `POST /v1/chat/completions`（JSON、SSE）。保留 `--spawn-worker` 与 `--worker-socket` 两种启动方式。
- 用 `minijinja`、`tokenizers` 实现模板与分词，逐字节对照 HF `apply_chat_template`，再核对 token ID。覆盖多轮、system、`enable_thinking`、Unicode 和特殊 token。用滑动窗口匹配 Stop。
- 校验采样参数和总长度。非法请求返回 400，队列或可用 KV 容量不足时按策略返回 429。SSE 断开触发取消，限制每个连接的缓冲区。

**验收**：对照旧服务的 JSON、SSE、Stop、用量、错误和采样行为。50 并发压测加入慢读、随机断连和重连。持续核对 [KV 页计数](kv-cache-and-scheduling.md#allocator)，全部请求结束且 GPU 排空后活跃页与待回收页归零，缓存页可以保留。清空缓存后空闲页应等于总页数。报告首 token 延迟、吞吐、取消延迟和 IPC 开销。

## 迁移与清理

| 现有依赖 | 切换前必须完成 |
|---|---|
| `serving/api.py`、`engine.py`、`batch.py`、`batch_kv_cache.py` | 将服务契约、连续批处理、分页释放与异常测试迁到网关和 Worker，保留行为对照 |
| `tests/integration/test_paged_attention_edges.py`、`tests/serving/`、`benches/bench.py` | 替换直接导入和跨目录测试依赖，复验无 dense gather、每层释放及相关基准入口 |
| `cli/serve.py`、`cli/batch.py`、`pyproject.toml` | 同时处理 `tiny-llm-serve`、`tiny-llm-batch`、`serve`、`batch-main`，验证批量请求顺序，给出替代用法或明确退役说明 |
| `harness/model_client.py`、`cli/agent.py` | 验证 HTTP 后端可完成原流程，再移除 `make_serving_generator` 和 `--backend tiny_llm` |

更新架构守卫、安装与启动说明。通过入口冒烟测试、`pdm run test` 和 `cargo test --workspace` 后再删除已替代模块，清理后复跑并检查残留导入。
