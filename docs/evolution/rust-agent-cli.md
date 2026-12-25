# Agent CLI 迁移到 Rust

可用现有 OpenAI HTTP 接口独立开发。默认入口切换依赖 [推理网关与 GPU Worker 拆分](inference-gateway-and-worker.md) 联调。目标是用 `agent/` 中的 `kestrel-agent` 替代 Python CLI，并保持审批、证据、恢复与评测能力。启动开销和任务完成情况单独评估。

## 工具协议、模型客户端与执行预算

- `protocol/src/agent.rs` 定义 `list_files`、`read_file`、`write_file`、`edit_file`、`run_command` 与 `final`，严格拒绝未知字段。
- `agent/src/client.rs` 支持 OpenAI JSON 和 SSE，验证超时、断流、错误及部分输出。未完整解析的动作不得执行。
- `agent/src/loop_runner.rs` 保留 `max_steps`、`max_context_chars`、`max_invalid_actions`、`max_identical_actions` 四种预算。解析与工具错误沿用现有工具结果格式回传模型。

**验收**：用模拟服务对照正常完成、非法 JSON 纠错、未知字段、断流和四种预算耗尽。恢复后计数与原运行衔接。

## 工作区访问、操作审批与证据限制

- 路径自 `root_fd` 逐分量使用 `openat(O_NOFOLLOW | O_DIRECTORY)`，最终分量使用 `O_NOFOLLOW`。拒绝绝对路径、`..` 和符号链接。保护 `.git`、`.env`、`.env.*`、`.ssh`、`.aws`、`.netrc`、`.npmrc`、`credentials*`、`id_*` 及 `.pem/.key/.p12/.pfx` 等敏感文件。
- 写入前记录目标原始哈希或不存在状态，审批绑定路径、内容和原始状态。执行前复核，变化时停止。使用同目录临时文件、`sync_all` 与 `renameat`，保留写后摘要以供恢复核验。
- 命令不经 shell，精确匹配 `argv` 白名单，独立进程组并在超时时清理子进程。大输出进入工件存储，保留有界摘要和按字节范围取回的 `read_file` 引用。

**验收**：覆盖目录穿越、符号链接替换、审批期间外部修改、敏感路径、命令注入、超时残留、Unicode 边界及失效工件引用。

## 操作回执、检查点与崩溃恢复

Receipt 和 Checkpoint 使用规范 JSON（排序键、紧凑分隔符、明确编码）计算 SHA-256。以运行 ID、`tool_call_id` 和动作摘要关联操作，拒绝同一调用 ID 对应不同动作。日志先追加并持久化，再更新内存状态。文件修改或外部命令与 JSONL 写入之间存在崩溃窗口，按下表恢复。

| 已持久化的状态 | 恢复策略 |
|---|---|
| 尚未执行 | 校验参数和审批有效性，缺少批准时重新请求 |
| 已记录执行意图，缺少完成凭据 | 视为结果未知。先核对目标文件的原始与预期摘要、工件及其他可靠证据。无法确认时暂停该动作，禁止自动重跑有副作用的命令 |
| 已完成且 Receipt 匹配 | 复用已存结果，禁止重复执行。若 Checkpoint 落后，从日志补齐内存状态 |
| 日志尾部不完整或摘要冲突 | 保留现场，恢复到可验证的记录，未决动作按结果未知处理 |

CLI 保留 `--resume`、`--steer`。Compaction 只压缩有完成凭据的交互，保留未决操作和证据引用。用跨语言固定样例核对 `receipt_id`、`checkpoint_id`。旧格式无法兼容时先提供迁移说明和验证工具。

**验收**：分别在意图落盘后、工具产生副作用后、Receipt 落盘后和更新 Checkpoint 时注入中断。验证恢复不会重复写文件、重复执行命令或把未知结果判为成功。

## 分支评估与清理

[branching.py](../../src/tiny_llm/harness/branching.py#L214) 还负责从检查点按不同指令恢复、隔离工作区、运行评测和选择通过的分支。Worker 的 Prefix Cache 只能复用模型计算。计划将分支编排和离线评测放在调用 CLI 的外部工具，CLI 提供可恢复的状态、凭据和机器可读结果。

1. 用同一检查点派生两个分支，验证工作区与凭据隔离、独立评分、失败分支不可选、同名歧义被拒绝。禁用 Prefix Cache 后仍须通过。外部工具未通过等价性验证时保留原评测路径。
2. 对照 `tests/harness/`、`tests/integration/test_evidence_capstone.py` 和 `week4-capstone.py`，迁移行为覆盖。同步更新 `tiny-llm-agent`、`agent`、`week4-capstone`、安装说明、README 和架构守卫。
3. 通过 `kestrel-agent → kestrel-gateway → serving/worker.py` 读、改、测闭环。单独测量 release 二进制从进程启动到 CLI 就绪的时间，注明设备、缓存状态与样本数，报告中位数及 P95。原定冷启动低于 20 ms 为探索目标，模型加载和网络等待单列。
4. 完成对照并确认全部调用方已迁移后，清理 `src/tiny_llm/harness/`、`cli/agent.py` 和被替代的测试。清理前后运行 `pdm run test` 与 `cargo test --workspace`，复验安装后入口及按天选择仍适用的课程测试。
