# Kestrel 架构演进路线

先让基准跑到真实生成路径，确认输出可信，再优化解码和 KV 缓存。Rust 迁移分阶段进行，分别验证页管理、调度、服务与 Agent 的行为。本文描述计划，尚未实现的接口和构建命令在各阶段说明。

## 实施顺序

| 开发计划 | 主要工作 | 进入下一阶段前要回答的问题 |
|---|---|---|
| [生成性能基准校准](generation-benchmark-calibration.md) | Native 与 CLI 复用生成循环，保留独立的 Controlled 驱动 | 改动能被基准测到吗？两次报告可比吗？ |
| [推理数值回归基线](inference-numerical-regression.md) | 定位逐样本偏差，覆盖 128 至 4096 token | 哪一步开始分歧？哪些误差有参考实验支持？ |
| [Python 生成与采样优化](generation-and-sampling.md) | 异步生成、批采样、Top-k/Top-p | 贪心与随机采样分别改善了多少？ |
| [Metal 长上下文分页注意力优化](metal-paged-attention.md) | 测量瓶颈，对比 GQA 共享读取与 Split-KV | 哪些形状能稳定受益？长尾来自哪里？ |
| [KV 页分配与跨层提交](kv-cache-and-scheduling.md#allocator) | 全层共享页号，比较静态池和按需增长 | 跨层失败可以回滚吗？内存与拷贝如何权衡？ |
| [共享前缀缓存](kv-cache-and-scheduling.md#prefix) | 不可变共享前缀、可回退私有尾部 | 真实会话能复用多少？会不会污染其他请求？ |
| [批调度与异步取消](kv-cache-and-scheduling.md#scheduler) | 批调度、异步提交、取消和延迟回收 | 取消时仍被 GPU 使用的页何时能复用？ |
| [推理网关与 GPU Worker 拆分](inference-gateway-and-worker.md) | UDS 协议、HTTP/SSE、背压和 Stop | 慢客户端、断连和重启是否影响其他请求？ |
| [Agent CLI 迁移到 Rust](rust-agent-cli.md) | Rust CLI、审批、恢复、评测迁移 | 崩溃后能否安全恢复？旧能力是否有去向？ |

Rust Agent CLI 可以基于现有 HTTP 服务独立开发，切换默认入口前须通过与推理网关和 GPU Worker 的联调。Agent 启动时间单独报告，不计入推理吞吐。

## 验收与清理

- 每阶段只改变本阶段要验证的因素。用上一个通过验收的版本作对照，保留配置、环境、结果和已知限制。历史数字只用于提出假设，性能目标与正确性要求分开记录。
- 先跑相关模块，再跑集成和全量测试。模型缺失或设备不可用时列出未验证项。测试、计时与故障注入放在 `tests/`、`benchmarks/` 或外部工具中，生产代码只保留运行所需的逻辑与状态。
- 迁移期允许新旧实现短期并存。先对照输出、资源回收、异常行为及入口兼容性，再切换默认路径。确认没有遗留调用方后清理旧实现，用保留下来的行为测试复验。若未达标，沿用原路径并记录原因。
- 终态不要求与上游 Week 3/4 逐题对齐。现有课程选择器和仍适用的标记继续保留。迁移测试时核对按天收集结果，记录替代测试和明确退役的功能，避免删除旧测试后遗漏覆盖。

## 目标架构

```text
tiny-llm/
├── Cargo.toml                  # 按阶段加入下列 crate
├── protocol/                   # kestrel-proto，UDS、OpenAI 和 Agent 契约
├── gateway/                    # kestrel-gateway，HTTP/SSE、模板、分词、Stop
├── agent/                      # kestrel-agent，独立 CLI
└── src/
    ├── extensions/             # C++/Metal 算子，tiny_llm_ext
    ├── control_plane/          # kestrel-core，PyO3 导出 _kestrel_core
    └── tiny_llm/
        ├── kernels/            # 算子封装
        ├── models/             # Qwen3 / MoE 计算图
        ├── runtime/            # KV 张量、异步执行、采样
        ├── serving/worker.py   # GPU Worker
        └── cli/                # 本地单请求调试入口
```

Python/MLX 持有 GPU 张量，Rust 控制面仅交换 token ID、页号、长度和调度状态等元数据。Prefix Cache 由 Worker 内的控制面管理。`kernels/_ext.py` 和 `runtime/_control_plane.py` 分别是两种扩展的唯一加载点，由 `tests/test_architecture_layers.py` 检查。

保留现有模型和算子的实现语言。引入 Rust 的目标是明确资源所有权、验证调度不变量、支持独立网络进程。算法、内核、语言迁移和进程通信的性能影响分别测量。
