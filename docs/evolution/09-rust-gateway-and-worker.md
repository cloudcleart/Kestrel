# 09 · Kestrel Rust 重构与目标架构

Rust 代码已按原五层架构归入 Runtime、Serving 和 Harness。Kernels 与 Models 继续使用现有 Python、MLX 和 C++/Metal 实现。

[五层架构对比](#五层架构对比) · [当前实现](#当前实现) · [已知限制](#已知限制) · [目标架构](#目标架构) · [请求状态与资源回收](#请求状态与资源回收) · [迁移顺序与验收](#迁移顺序与验收) · [已有实验结果](#已有实验结果) · [启动与验证](#启动与验证)

## 五层架构对比

| 原架构层 | 原 Python 实现 | Rust 重构目标 |
|---|---|---|
| **Kernels · 算子层** | Python 调用 MLX 算子和自定义 C++/Metal 内核 | 沿用现有算子与原生扩展 |
| **Models · 模型层** | Python 负责模型注册、加载和 Qwen3 前向计算 | 在 Python Worker 内复用模型实现 |
| **Runtime · 运行时层** | Python 管理 KV 缓存、前缀索引、采样和生成 | Rust `kestrel-core` 通过 PyO3 接管页分配、租约和前缀索引。Python 保留 K/V 张量、采样和生成 |
| **Serving · 服务层** | Python HTTP 服务与 `ServingEngine` 同进程，负责文本处理、批调度和流控 | Rust `gateway` 处理 HTTP/SSE，`serving` 负责文本处理、取消和背压。Worker 可在进程内调用 Rust 批调度器 |
| **Harness · 智能体层** | Python 管理 Agent 循环、工具、回执和检查点，可内嵌引擎或调用 HTTP | 独立 Rust `agent` 管理会话和工具，通过 HTTP 调用推理服务 |

`protocol` 提供服务层与智能体层共享的消息定义，CLI 是各层的使用入口，两者均不单列为架构层。

## 当前实现

[`pdm run serve`](../../src/tiny_llm/serving/api.py) 直接运行 Python HTTP 服务。`kestrel-gateway` 通过 Unix Domain Socket（UDS）连接 [Python Worker](../../src/tiny_llm/serving/worker.py)。两条路径均由 [ServingEngine](../../src/tiny_llm/serving/engine.py) 驱动。每个实例可分别选择 `scheduler_backend` 和 `page_backend`，两者均默认为 `"python"`。只有 Rust 页管理需要统一页池。

**Week 3 Day 1–2 · 连续批处理与分块预填充**

[在线引擎](../../src/tiny_llm/serving/engine.py)和[离线批生成](../../src/tiny_llm/serving/batch.py)共用 [Python 基线](../../src/tiny_llm/serving/scheduler.py)与 [Rust 调度器](../../rust/runtime/src/scheduler.rs)。`batch-main`、`serve`、`worker` 都接受 `--scheduler-backend rust`。显式选择 Rust 时，缺少扩展或版本过旧会报错。

1. **准入与槽位**。调度器保存 FIFO 队列，支持取消排队请求。每轮最多准入一个新请求。即使解码槽已满，也可推进一个预填充请求。预填充完成后，尚需生成的请求等待第一个空槽。
2. **分块边界**。以已提交的偏移量为起点，计算 `end = min(offset + prefill_step, prompt_len)`。例如提示有 10 个 token，前缀已复用 4 个，步长为 4，则依次执行 `[4, 8)` 和 `[8, 10)`。只在最后一块输出首个 token。执行器等待 KV 写入成功再推进偏移。
3. **连续解码**。每次规划读取当前槽位的标量快照，按上下文长度、生成预算、终态和背压窗口筛选可运行行。返回槽位索引及定宽的 token 和位置数组。暂停行保持原槽号，输入补零，并由执行器屏蔽其采样和 KV 写入。
4. **提交与取消**。Python 持有活动请求、MLX 张量和 GPU 句柄，负责 ACK 记账、在途取消、代次检查和结果提交。调度器不复制活动请求状态。下一次规划直接看到最新的取消、释放或回滚结果。

[Cargo 工作区](../../Cargo.toml)按层组织，每个包的测试位于各自的 `tests/` 目录。

| 层 | 目录 | Cargo 包及职责 |
|---|---|---|
| Runtime | [rust/runtime](../../rust/runtime/src/lib.rs) | `kestrel-core` 提供批调度、页分配、前缀树和 PyO3 绑定，支持按实例启用 |
| Serving | [rust/serving/protocol](../../rust/serving/protocol/src/lib.rs) | `kestrel-proto` 定义 OpenAI 消息和 UDS 帧 |
| Serving | [rust/serving](../../rust/serving/src/lib.rs) | `kestrel-serving` 包含分词、[停止词匹配](../../rust/serving/src/stop.rs)、[统一输出处理](../../rust/serving/src/output.rs)、[连接管理器](../../rust/serving/src/connection_manager.rs)和 [Worker Client](../../rust/serving/src/worker_client.rs) |
| Serving | [rust/serving/gateway](../../rust/serving/gateway/src/lib.rs) | `kestrel-gateway` 提供 HTTP/SSE、准入、断连 503 门控、超时保护的 `/metrics` 与自动重连 |
| Harness | [rust/harness](../../rust/harness/src/lib.rs) | `kestrel-agent` 完整实现 Week 4（Day 1–9）：[协议](../../rust/harness/src/protocol/)、[工具与回执](../../rust/harness/src/tools/)、[会话/检查点/分支](../../rust/harness/src/session/)、[结果评测](../../rust/harness/src/eval/)、[上下文压缩](../../rust/harness/src/context/) 与 [模型客户端](../../rust/harness/src/model_client.rs) |

Rust 的 [`kestrel-cli`](../../rust/cli/Cargo.toml) 沿用 Python 的目录结构，每个命令对应一个入口文件。

| Python 入口 | Rust 入口 | 可执行文件 |
|---|---|---|
| [cli/agent.py](../../src/tiny_llm/cli/agent.py) | [cli/agent.rs](../../rust/cli/agent.rs) | `kestrel-agent` |
| [cli/serve.py](../../src/tiny_llm/cli/serve.py) | [cli/serve.rs](../../rust/cli/serve.rs) | `kestrel-gateway` |

会话循环通过 `protocol::ToolExecutor` 调用工具，已完整覆盖 Week 4 Day 1–9：支持与 Python `tiny_llm.harness` 双向读写回执与检查点、截断尾行即时落盘修复、损坏记录拒绝、崩溃恢复副作用去重、基于可观测事实的结果评测（`--eval-case`）以及基于 HTTP 网关前缀复用的多分支并发探索与择优（`--branch` / `--select-branch`）。

网关默认把对话交给 Worker 渲染和分词；`ServingEngine` 每实例懒构建一份不可变词表映射，避免逐请求重建 BPE/SPM 词表。指定 `--tokenizer-dir` 后，[Rust 分词器](../../rust/serving/src/tokenizer.rs)用 MiniJinja 和 Hugging Face Tokenizers 生成 `prompt_tokens` 并在网关侧增量反分词，Python Worker 在无本地停止词时直接跳过反分词（`text=""`），消除重复计算。

## 已知限制

| 场景 | 当前状态 | 后续考虑 |
|---|---|---|
| 托管模式 `--spawn-worker` 崩溃 | 外部 Worker 模式已由 `WorkerConnectionManager` 自动重连；托管模式子进程异常退出后 `/health` 返回 503，不自动拉起新子进程 | 如需自愈，可在 CLI 层叠加独立的子进程监管策略 |
| 批调度开销 | Python 默认，Rust 可选。Rust 每步需要通过 PyO3 传递槽位快照和执行计划 | 对比时固定页管理器，观察不同批宽下的跨语言开销 |
| SSE `usage` 与 `/metrics` 超时参数 | `OutputProcessor` 已统一产出用量、`/metrics` 默认 3s 超时返回 503 降级快照，但未暴露 `stream_options.include_usage` 和 `--metrics-timeout-ms` CLI 参数 | 按需一行扩展 `SseSink::on_finish` 与 CLI 参数 |
| 进程内 `KvPrefixGenerator` | Day 8 已在 Rust 侧重构为纯 HTTP 多分支编排（复用服务端 `PrefixTrie`），进程内冻结 MLX Dense KV 张量的教学演示保留在 Python | Rust Agent 保持零模型/张量依赖边界 |

## 目标架构

以 Agent 发出的流式对话请求为例。目标路径保留两个服务进程，Agent 和其他 API 客户端都通过 HTTP 接入。

| 顺序 | 进程与组件 | 接收与处理 | 交给下一层 |
|---|---|---|---|
| 1 | 网关进程 · Gateway | 校验 HTTP 请求、检查并发上限、监听客户端断连 | 结构化对话和生成参数 |
| 2 | 网关进程 · Serving | 渲染模板、分词、建立请求记录，保留停止词和交付状态 | 输入 token ID、采样参数、请求标识与窗口 |
| 3 | 网关进程 · Worker Client | 编码并通过 Unix Domain Socket（UDS）发送请求，按请求分发返回事件 | 有序的 `Submit`、`Ack`、`Cancel` |
| 4 | Worker 进程 · Engine | 调度分块预填充和批量解码，向 KV Manager 申请页并生成本步执行计划 | 批次、位置、页表和有效行 |
| 5 | Worker 进程 · Python / MLX | 持有各层 K/V 张量，调用 Metal，采样并报告 GPU 完成或失败 | 采样出的 token ID 和执行结果 |
| 6 | Worker → Serving → Gateway | 引擎提交有效结果，Serving 反分词、匹配停止词并统计用量 | Gateway 将同一输出序列写为 SSE 或聚合为 JSON |

**跨进程传请求与结果，逐步调度留在 Worker 内。** Worker 通过 PyO3 在进程内调用 Rust Core。每步页表变更、GPU 引用和提交决策留在同一进程，避免每生成一个 token 都往返网关申请下一步调度。

### 依赖边界

- **Gateway → Serving → Protocol**。网关直接使用协议类型，并通过 Serving 层的 [output.rs](../../rust/serving/src/output.rs) 与 [connection_manager.rs](../../rust/serving/src/connection_manager.rs) 统一处理 JSON/SSE 交付、停止词、握手、自动重连与超时。
- **Harness → Protocol**。Agent 只依赖共享协议包，通过 HTTP 调用服务，无需链接网关或分词器。
- **Python Worker → Runtime**。Worker 通过 PyO3 按实例调用 Rust 调度器或 KV Manager。Runtime 不依赖网络服务和 Agent。

## 请求状态与资源回收

以下规则是目标架构的验收依据，当前仍有[已知限制](#已知限制)。

### 谁可以改变状态

| 状态 | 负责组件 | 约束 |
|---|---|---|
| HTTP 连接、并发许可 | Gateway | 下游关闭后立即结束交付并释放许可，同时通知 Serving |
| 输出、停止词、已交付序号 | Serving | JSON 与 SSE 共用匹配和用量规则，客户端只看到一次结束结果 |
| 连接代次与请求映射 | Worker Client 和 Worker 各自维护本端映射 | 用 `(conn_gen, request_id)` 关联同一次请求，旧连接的消息不能影响新请求 |
| 排队、预填充、解码、执行终态 | Engine 的 Scheduler | 仅引擎决定哪些请求失败和哪些行可提交，Worker 通过公开接口取得事件 |
| 页租约、前缀读者、在途引用、淘汰 | KV Manager | 一个引擎实例只启用一种管理实现，页号和代次共同标识租约 |
| 张量与设备执行结果 | Python / MLX 后端 | 向引擎报告完成或失败，KV Manager 据此提交或回收 |

### 请求 A 在解码时断开

正常请求依次经过 `Submitted → Queued → Prefilling → Decoding → Finished`。首个 token 可在预填充结束时产生，短请求可以直接完成。任一非终态都可以转入 `Cancelled` 或 `Failed`。每个请求只能进入一个执行终态，资源释放另行跟踪。

1. **客户端断开**。Gateway 在等待首个 token 时也监听断连。Serving 撤销尚未发出的提交。若提交已发出，保证同一请求的 `Cancel` 排在 `Submit` 之后，取消可优先于其他请求的普通消息。
2. **引擎停止调度 A**。从队列或槽位移除 A，令在途行失效，重复取消不重复释放。若此时请求 B 复用槽位，按请求代次与槽位版本丢弃 A 的迟到结果。
3. **GPU 尚未完成**。假设 A 独占页 7，且本步仍在读取它。KV Manager 将页 7 计入 `pending_pages`，B 暂时不能分配这页。共享前缀页只撤销 A 的读者引用。
4. **GPU 完成**。释放在途引用。页 7 满足回收条件后才进入空闲列表，下次分配递增租约代次。引擎向本地观察者报告 `ResourceReleased`，无需让 HTTP 连接等待设备完成。

沿用[批调度与背压](08-batch-scheduling.md)的窗口约束。窗口为 `W` 时，每个请求满足 `unacked_tokens + reserved_steps <= W`。`Ack(seq)` 确认结果已交给有界下游队列或 JSON 聚合器，不能据此推断远端已经读完。重复确认不增加额度，超出已发送序号的确认应拒绝。停止词命中的触发 token 不确认、不计费，随后取消仍在执行的请求。

### 引擎与连接的失败处理

Worker 只通过 `submit`、`cancel`、`ack`、`step`、`stats` 等公开接口驱动引擎。目标 `step()` 返回带请求标识的 `Token`、`Finished`、`Cancelled`、`Failed` 等事件。执行终态与资源释放是引擎内部语义，跨进程只转发交付和清理所需的事件。

| 故障 | 目标行为 |
|---|---|
| Prefill 或 Decode 失败 | 引擎报告失败阶段与受影响的请求，清理对应槽位与页。无法安全隔离时停止该批提交，避免无限重试 |
| 单个 SSE 消费者过慢 | 只暂停该请求。共享 UDS 读取任务仍能分发其他请求、取消消息和统计响应 |
| UDS 读写失败或握手超时 | 将连接置为不可用，结束所有等待者，拒绝新提交，健康检查返回 503。已开始的 SSE 报错结束，避免伪造正常完成 |
| Worker 恢复 | 重新握手并更新连接代次，恢复准入。外部 Worker 只重连，托管 Worker 可按策略重启。中断的生成请求不自动重放 |

### Token 与 KV 的边界

**文本只处理一次。** 目标推理接口接收 `prompt_tokens` 和采样参数，返回 token ID、序号、结束原因及计数。Serving 负责文本停止词，Engine 负责 EOS 和长度上限。迁移期保留 `messages`、`prompt` 和 `prompt_tokens` 三种入口，每次提交只选一种。启用 Token ID 路径时，Worker 跳过反分词。双方应在握手时确认协议版本、模型及分词配置兼容。

**页元数据只由一个实现写入。** 先保留 [Python PageCoordinator](../../src/tiny_llm/runtime/paged_step.py) 和 [PrefixCache](../../src/tiny_llm/runtime/prefix_cache.py) 作为基线，再按引擎实例选择 Rust KV Manager。切换时重建实例，避免两套实现同时更新同一个页池。Rust 管理逻辑页、租约和容量计划，Python 按计划分配实际张量。跨层更新在设备完成后统一提交，失败或未填满的提示页不发布到前缀树。

## 迁移顺序与验收

| 顺序 | 改动 | 状态 | 验收结论 |
|---|---|---|---|
| P0 · 请求与连接 | 在服务层和 Python Engine 中落实取消顺序、失败归属、断连清理、外部 Worker 自动重连与 `/metrics` 超时保护 | ✅ 已完成 | 覆盖同批提交与取消、首 token 前断开、解码异常、Worker 断连重启风暴、15 类帧故障、`/metrics` 卡死超时与真进程 `SIGKILL` 恢复；排空后无活跃页、待回收页和在途引用泄漏 |
| P1 · 统一输出处理 | 合并 JSON/SSE 文本处理与流控，保留 Python 文本兼容路径并跳过 Token-ID 路径 Worker 重复反分词 | ✅ 已完成 | `OutputProcessor` 统一驱动 JSON/SSE；同一输入下提示 token ID、拼接文本、停止原因和用量完全一致，覆盖跨帧中文 UTF-8、跨 token/重叠停止词及慢客户端背压 |
| P1 · 接入 Core | 在 Worker 内按实例切换 Python / Rust `kestrel-core` 页管理实现 | ✅ 已完成 | `ServingEngine(page_backend="rust")` 与 CLI `--page-backend rust` 上线；相同请求轨迹下生成 ID、代次、取消、容量耗尽、父节点保护与前缀命中严格一致，满足 `total = active + pending + cached + free` |
| P2 · Agent 互操作 | 验证分包后的消息格式与恢复语义 | ✅ 已完成 | Python/Rust 双向读取回执与检查点通过 SHA-256 校验；截断尾行在 `open` 时即时截断 `fsync`，完整损坏/篡改/未知字段记录严格拒绝，崩溃恢复副作用去重生效 |
| P2 · 批调度迁移 | 固定页管理器，对比 Python 和 Rust 调度 | ✅ 已接入，默认 Python | 对照在线与离线执行、分块边界、背压、槽位复用、取消和失败恢复 |

回归用例放在独立测试文件，性能实验放在 `benchmarks/`。以下实验记录涵盖历史对照以及 M1–M4 的在线接入、反分词优化与调度画像结果。

## 已有实验结果

[gateway_vs_http.py](../../benchmarks/gateway_vs_http.py) 在 Apple M1 上使用 Qwen3-0.6B-MLX-4bit（`unified_pages=True`、`grouped_sampling=True`、`max_batch_size=4`），每轮交替对比 Python `ThreadingHTTPServer` 与 Rust `kestrel-gateway`（release、`--stream-window 4`）+ Python UDS Worker 的 4 并发 SSE 突发（每请求 16 token，共 3 轮），核对逐字符输出一致与零页泄漏。

**Rust 网关路径的首个 SSE 数据块延迟 P50 下降 18.5%，请求吞吐提升 9.4%。** 表中各项取 3 轮对应指标的中位数。

| 服务端架构 | 请求吞吐（req/s） | 首个 SSE 数据块 P50（ms） | 完整请求 P50（ms） | 完整请求 Max（ms） |
|---|---:|---:|---:|---:|
| Python `ThreadingHTTPServer` | 2.588 | 877.4 | 1507.9 | 1545.3 |
| Rust `kestrel-gateway` + UDS Worker | 2.830 | 715.3 | 1366.1 | 1412.2 |

- 脚本在首个非 `[DONE]` 数据块到达时记时，内容可能为空。两侧预热与背压窗口不同，实验未启用 `--tokenizer-dir` 或 Rust KV 管理。结果反映这两套配置的整体差异，无法单独归因于 GIL、分词或调度开销。
- 全部 24 次流式响应输出逐字符一致，结束后 `active_pages` 与 `pending_pages` 均归零。
- **跨语言一致性与三进程联调**（[test_rust_parity.py](../../tests/integration/test_rust_parity.py)、[tokenizer_golden.rs](../../rust/serving/tests/tokenizer_golden.rs)）：
  - 真实 Qwen3-0.6B-MLX-4bit 资产下，Rust `minijinja` + `tokenizers` 渲染与编码出的 `prompt_tokens` 与 Python HF `apply_chat_template` + `encode` 逐 ID 完全一致（覆盖英文、中文多轮 + system、`enable_thinking=False/True`），UDS 仅传 `prompt_tokens`，Rust 增量反分词输出与 Python `ServingEngine.generate_chat` 逐字符一致。
  - `kestrel-agent → kestrel-gateway → ServingWorker` 三进程闭环执行 `read_file → edit_file → run_command → final` 通过；Rust 写出的 `receipts.jsonl` 通过 Python `harness.ReceiptStore` 的 SHA-256 摘要校验，Python 生成的 `AgentCheckpoint` 在 Rust `kestrel-agent --resume` 中通过 SHA-256 校验并续跑成功。
  - PyO3 `kestrel_core.so` 在 Python 中通过页分配、在途延迟回收、前缀容量规划与 LRU 淘汰保护对照测试。
- **CLI 冷启动**（Apple M1，10 轮 `--help`）：Rust `kestrel-agent` release 二进制 **3.68 ms（P50）/ 4.48 ms（P95）**，Python `tiny_llm.cli.agent` **2488.85 ms（P50）/ 2608.45 ms（P95）**（约 676× 启动加速）。
- **页管理后端与反分词路径优化**（[rust_runtime_bench.py](../../benchmarks/rust_runtime_bench.py)，离线 Qwen3-0.6B-MLX-4bit，Apple M1 8 GiB，6 并发突发 / 4 decode 槽 / 6 缓存前缀页 / 8 输出 token，所有路径 token ID 与终止原因完全一致，前缀命中 66.7%，排空后严格满足 `10 = 0 + 0 + 6 + 4`）：
  - M3 定位到文本路径每请求在 `ServingEngine._make_detokenizer` 重复重建 BPE 词表耗时 **248.5–457.3 ms CPU**；M4 改为每引擎懒构建不可变词表、单请求仅复制轻量流式状态后，单请求初始化降至 **0.037–0.082 ms**，文本路径进程 CPU/req 下降 **63–83%**。

| 路径 | Init ms/req（优化前 → 后） | 吞吐 tok/s（优化前 → 后） | End P99 ms（优化前 → 后） | CPU ms/req（优化前 → 后） |
|---|---:|---:|---:|---:|
| `python`（直接调用） | `271.51 → 0.037` | `11.87 → 16.57` | `4448 → 3155` | `340 → 81` |
| `rust`（直接调用） | `236.80 → 0.082` | `7.50 → 13.49` | `10368 → 5116` | `508 → 90` |
| `uds-text`（Rust 页 + 文本） | `457.30 → 0.048` | `8.28 → 14.89` | `8974 → 4465` | `482 → 91` |
| `uds-ids`（Rust 页 + Token ID） | `0.000 → 0.000` | `14.14 → 16.30` | `4062 → 3072` | `97 → 82` |

- **调度器定量画像与迁移决策**（[scheduler_profile.py](../../benchmarks/scheduler_profile.py)，Qwen3-0.6B 192 steps 交替运行）：

| 阶段 | Qwen · Python 页（wall / CPU ms/step） | Qwen · Rust 页（wall / CPU ms/step） |
|---|---:|---:|
| 入队与准备（Admission） | 0.53 (0.19%) / 0.10 (0.38%) | 0.22 (0.09%) / 0.08 (0.33%) |
| 槽位与派发（Slots） | 1.87 (0.68%) / 0.46 (1.68%) | 0.85 (0.35%) / 0.39 (1.56%) |
| 页事务（Page transactions） | 3.49 (1.27%) / 0.72 (2.64%) | 1.30 (0.54%) / 0.61 (2.47%) |
| 收口与释放（Completion） | 1.11 (0.40%) / 0.38 (1.38%) | 0.61 (0.25%) / 0.32 (1.28%) |
| **全量调度合计** | **6.99 (2.55%) / 1.66 (6.08%)** | **2.99 (1.24%) / 1.40 (5.64%)** |
| 前向与采样 + `mx.eval` | 267.19 (97.45%) / 25.74 (93.92%) | 237.90 (98.76%) / 23.47 (94.36%) |

  - 上表两列均使用迁移前的 Python 调度器，仅切换页管理器。Rust 页管理下扣除页事务后，纯调度占 **0.70% 墙钟（1.69 ms/step）**。即使消除这部分全部耗时，理论加速也只有约 1.007×。

### 固定 Rust 页管理器，单独对照调度器与状态下沉优化

初版 Rust 调度器仅迁移了 FIFO 队列与无状态 `plan_decode`，活跃槽位仍留在 Python `_ActiveRequest` 中导致每步重复构造 `DecodeRow` 并跨越 PyO3；且 `cancel()` 使用 `VecDeque` 线性查找（$O(N)$）。同时，统一页路径在 `prefill_chunk` 后仍循环执行每层 `cache.materialize()`（96 步产生 1482 次 `mx.eval`），`prefetch=True` 下每步重建全层 `BatchingKvCache`，`_TailLayer` 跨 28 层重复执行 `is_used()` 校验。

完成以下 Rust 侧与控制面边界优化后（未改动任何 MLX/Metal 算子）：
- **`kestrel_core::Scheduler` 升级**（[scheduler.rs](../../rust/runtime/src/scheduler.rs)、[python_scheduler.rs](../../rust/runtime/src/python_scheduler.rs)）：等待队列改为 `VecDeque + HashMap` 惰性墓碑（$O(1)$ 入队/取消，支持 ID 复用与均摊压缩）；活跃槽位标量状态（`offset / token / completed / max_tokens / reserved / unacked / window / terminal`）下沉到 Rust，提供零分配 `has_runnable_decode()`、`plan_decode_slots()` 与 `admit_slot()`。
- **页管理与引擎控制面去冗余**（[python.rs](../../rust/runtime/src/python.rs)、[paged_step.py](../../src/tiny_llm/runtime/paged_step.py)、[engine.py](../../src/tiny_llm/serving/engine.py)）：`_Step._plan_tail` 通过 `PageAllocator::all_used()` 一次性校验尾页并缓存 `num_pages`（替代 28 层重复 `is_used()`）；统一页 `prefill_chunk` 跳过冗余逐层 `materialize()`（96 步 `mx.eval` 调用从 `1482` 降至 `138`）；`prefetch=True` 全槽可运行时复用 `self._kv_caches`。

微基准（20,000–30,000 次迭代）：

| 操作 | Python 调度 | Rust 调度（改造后） | 对比 |
|---|---:|---:|---|
| `plan_decode_slots`（`batch=4`） | 0.771 µs | **0.236 µs** | Rust 快 3.3×（较改造前 3.24 µs 快 13.7×） |
| `plan_decode_slots`（`batch=64`） | 7.824 µs | **0.982 µs** | Rust 快 8.0×（较改造前 55.1 µs 快 56×） |
| `has_runnable_decode`（`batch=4`） | 0.481 µs | **0.050 µs** | Rust 快 9.6×（零分配） |
| `release_slot + admit_slot`（`batch=4`） | 0.283 µs | **0.159 µs** | Rust 快 1.8× |
| `cancel + enqueue`（`qlen=1000`） | 0.327 µs | **0.334 µs** | 从 4.79 µs 恢复至 $O(1)$ |

真实模型配对对照（Apple M1，Qwen3-0.6B-MLX-4bit，固定 Rust 页管理，[scheduler_profile.py](../../benchmarks/scheduler_profile.py) `--mode model --paired --waves 12` 三引擎平衡全排列 `A=python / B=rust / C=python 对照`）：

| 引擎 | 单波均值（ms） | 中位数（ms） | 标准差（ms） | 平均 CPU（ms） | 吞吐（tok/s） |
|---|---:|---:|---:|---:|---:|
| `A`（Python 调度） | 1462.6 | 1463.9 | 12.1 | 474.9 | 32.82 |
| `B`（Rust 调度） | 1472.8 | 1474.7 | 14.1 | **473.7** | 32.59 |
| `C`（Python 对照） | 1466.2 | 1462.6 | 11.9 | 479.9 | 32.74 |

- 端到端吞吐与同构对照组完全在测量误差内持平（配对差 `B−A` 均值 `+10.3 ms`、标准差 `18.1 ms`，`C−A` 标准差 `12.5 ms`），此前 4 轮均值显示的 −4.7% 为小样本 M1 设备波动假象。
- 在分段画像中，96 步的 `decode_plan` 从 `24.73 µs` 降至 **`6.69 µs`**（低于 Python 的 `10.94 µs`），`slots_dispatch` 从 `850 µs` 降至 **`194 µs`**，`eval` 调用次数从 `1482` 降至 **`138`**；调度器仍保留 Python 为默认值，Rust 通过 `--scheduler-backend rust` 启用。

## 启动与验证

先完成[项目环境配置](../../README.md#requirements--setup)。以下两种方式任选一种。独立启动时，Worker 和网关分别在两个终端运行。请使用本次实例专用的空闲 socket 路径，现有启动逻辑会删除该路径上的已有文件。

```bash
cargo build --release --workspace
PYO3_PYTHON="$PWD/.venv/bin/python" cargo build --locked --release -p kestrel-core --features python
cp target/release/libkestrel_core.dylib target/release/kestrel_core.so
# 方式一：独立启动 Worker + Rust 网关（外部 Worker 断线后网关自动有界退避重连）
pdm run worker --socket /tmp/kestrel-worker.sock --model qwen3-0.6b --scheduler-backend rust --unified-pages --page-backend rust --prefix-cache-pages 16 --grouped-sampling
./target/release/kestrel-gateway --host 127.0.0.1 --port 8000 --worker-socket /tmp/kestrel-worker.sock --stream-window 4

# 方式二：由网关托管启动 Worker
worker_dir=$(mktemp -d /tmp/kestrel.XXXXXX) &&
./target/release/kestrel-gateway --spawn-worker --python-bin .venv/bin/python \
  --worker-socket "$worker_dir/worker.sock" \
  --worker-arg=--scheduler-backend=rust --worker-arg=--unified-pages --worker-arg=--page-backend --worker-arg=rust --worker-arg=--grouped-sampling --stream-window 4
```

网关的 `--max-in-flight` 限制并发请求数，`--stream-window` 限制每个请求的未确认 token 与预留步数；外部 Worker 模式还支持 `--reconnect-initial-ms`、`--reconnect-max-ms` 与 `--handshake-timeout-secs`。

### 测试与基准

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --locked --release --workspace
PYO3_PYTHON="$PWD/.venv/bin/python" cargo build --locked --release -p kestrel-core --features python
# macOS 上将本次构建的 PyO3 库放到互操作测试的加载路径
cp target/release/libkestrel_core.dylib target/release/kestrel_core.so
pdm run pytest tests/serving/test_worker_ipc.py tests/serving/test_page_backends.py tests/serving/test_page_backend_stress.py tests/serving/test_streaming_detokenizer.py tests/integration/test_rust_parity.py tests/integration/test_harness_interop.py tests/integration/test_gateway_worker_chaos.py tests/test_cli.py tests/test_architecture_layers.py -rs
PYTHONPATH=src:. pdm run python -m benchmarks.rust_runtime_bench --mode synthetic --waves 36
PYTHONPATH=src:. pdm run python -m benchmarks.scheduler_profile --mode synthetic --waves 36
pdm run pytest tests/serving/test_scheduler_backends.py -rs
HF_HUB_OFFLINE=1 PYTHONPATH=src:. pdm run python -m benchmarks.scheduler_profile --mode model --fixed-page-backend rust --warmup 2 --waves 6 --rounds 2
PYTHONPATH=src:. pdm run python -m benchmarks.gateway_vs_http --tokens 16 --repeats 3
```

[Worker IPC 测试](../../tests/serving/test_worker_ipc.py) 与 [Python 互操作测试](../../tests/integration/test_rust_parity.py) 均优先使用 release 二进制（回退 debug），并单独查找 `kestrel_core.so`。检查 `-rs` 的跳过原因，避免把缺少二进制、扩展或模型的用例计为通过。

- **Rust 测试（70 项）**：[kestrel-core](../../rust/runtime/tests/) 覆盖 FIFO 准入与取消、槽位选择、分块边界、背压预算、页分配、延迟回收与前缀树淘汰保护；[kestrel-proto](../../rust/serving/protocol/tests/) 覆盖 OpenAI 参数校验与拆包/粘包/超长/零长帧解码；[kestrel-serving](../../rust/serving/tests/) 覆盖 `WorkerConnectionManager` 自动重连与旧 `conn_gen` 隔离、`OutputProcessor` JSON/SSE 一致性、跨帧 UTF-8/重叠停止词及 15 类线协议故障注入；[kestrel-gateway](../../rust/serving/gateway/tests/) 覆盖 `/health` 503 门控、`/metrics` 超时防泄漏、慢客户端背压公平性、重启风暴与 64+ 并发稳定性；[kestrel-agent](../../rust/harness/tests/) 覆盖回执截断恢复、损坏拒绝、检查点校验、崩溃恢复副作用去重、结果评测与多分支并发择优；[kestrel-cli](../../rust/cli/serve.rs) 覆盖外部 Worker 重连接线、`--branch` 语法校验与参数校验。
- **跨语言与混沌端到端测试**：[test_scheduler_backends.py](../../tests/serving/test_scheduler_backends.py)、[test_worker_ipc.py](../../tests/serving/test_worker_ipc.py)、[test_page_backends.py](../../tests/serving/test_page_backends.py)、[test_page_backend_stress.py](../../tests/serving/test_page_backend_stress.py)、[test_harness_interop.py](../../tests/integration/test_harness_interop.py) 与 [test_gateway_worker_chaos.py](../../tests/integration/test_gateway_worker_chaos.py) 共同覆盖 Python/Rust 页管理在线等价与零泄漏压测、Token-ID 跳过 Worker 反分词、双向检查点/回执互操作及真进程 `kestrel-gateway ↔ ServingWorker` `SIGKILL` 重启零页泄漏闭环。
