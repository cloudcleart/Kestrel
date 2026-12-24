# M2 Rust 控制面与 KV 生命周期

前置为 [M1](m1-metal-attention.md) 的归因结果与已验收版本。按页分配、前缀共享、调度三次独立切换。每次只替换一项职责，先在相同策略下比较 Python 与 Rust，再测算法变化。下面的 Rust 接口、crate 和新增 PDM 脚本均为拟议设计。

<a id="allocator"></a>

## M2.1 页分配器与全层提交

根目录建立 Cargo workspace，先加入 `src/control_plane/`（`kestrel-core`）。纯 Rust 核心独立可测，`python` feature 启用 PyO3，模块名 `_kestrel_core`。由 `runtime/_control_plane.py` 独占加载，扩展架构测试覆盖该边界。

计划在 `pyproject.toml` 增加两个 PDM 脚本。`build-control-plane` 执行 `maturin develop --release --manifest-path src/control_plane/Cargo.toml --features python`，`test-workspace` 执行 `cargo test --workspace`。

### 页的所有权

全模型共享一套逻辑页号，每层在 Python/MLX 持有独立 K/V 张量。当前 [模型](../../src/tiny_llm/models/qwen3/paged_model.py#L334) 逐层调用缓存，[单层追加](../../src/tiny_llm/runtime/paged_kv_cache.py#L293) 自行分配并回滚。迁移时由请求协调器统一预留和释放，各层 `update_and_fetch_paged` 使用同一计划写入自己的张量，不能每层重复扣减引用。

1. **预留**。为本次追加生成唯一 `step_id`，记录请求代次、原始 offset、页表增量与目标容量。分配返回带 `page_id`、`generation` 和唯一 `lease_id` 的持有凭证。页号重新分配时递增代次，同一物理页允许不同请求各持一份凭证。
2. **执行**。所有层使用相同页表与有效长度。新增范围仅对本步可见。提交 GPU 工作时登记在途使用，保护读写页及扩容前的旧缓冲区。
3. **提交或撤销**。所有层写入成功且相关设备工作完成后，按序一次提交逻辑长度和页表。部分失败只撤销本步及依赖它的后续计划，不能恢复全局快照覆盖其他请求。若设备错误使写入状态不明，隔离受影响的页，必要时重建池。
4. **释放**。释放同一凭证多次只生效一次，旧代次操作不得触及新持有者。取消只结束请求的逻辑所有权。请求引用和在途使用都归零后才能复用或淘汰。优先验证设备完成通知，若用同一 stream 顺序替代等待，须证明所有相关读写都受该顺序约束。

### 容量与指标

先用原 2× 增长验证等价性，再对照静态预分配、固定页步长及 1.25× 增长。静态池按所有层的 K/V 总预算分配，预留权重、中间张量和运行时空间。动态池记录扩容时新旧张量共存的峰值。容量耗尽时返回明确的 `OutOfPages`，不得提交半套页表。

按模型逻辑页计数，每页只计一次。优先归入有请求引用或预留的 `active`，其次为只剩 GPU 在途使用的 `pending`，再其次为可淘汰的 `cached`，其余为 `free`。在途引用总数另计，不与页数相加。

```text
total_pages = active_pages + pending_pages + cached_pages + free_pages
```

**验收**：用随机分配、重复释放、页号复用、并发请求与第 N 层失败验证守恒。运行 `cargo test -p kestrel-core`、`pdm run build-control-plane`、`pdm run pytest tests/test_architecture_layers.py tests/runtime`，再执行 `pdm run benchmark --category kv-cache --model qwen3-0.6b`。基准须标明实际使用的策略，同步适配原有单层统计，另做全模型验证。

静态池要求运行时扩容拷贝为零。动态池探索目标为 S=2048/4096 时未使用比例 `1 - used_bytes / allocated_bytes` 低于 15%。历史约 50% 来自包含追加步骤的增长测试，比较时固定追加长度、实际有效 token 数与池初态。同时报告拷贝、峰值内存、吞吐和 ITL，单独检查 M1 已定位的扩容尖峰。

<a id="prefix"></a>

## M2.2 不可变 Prefix Cache

先用真实 Agent 多轮会话测量相邻轮次的共同 token 前缀、可共享整页数和冷启动 TTFT。模板改写历史消息会影响命中率。若收益不足，保留关闭选项，模板调整需独立验证语义。

- **发布**。仅将全层已提交、内容已确认且不会再回退的满页加入索引。首版只发布稳定的 prompt 前缀。未验证的推测 token、提前执行的结果和私有尾页都不可共享。
- **命中**。按模型与权重版本、KV 配置及隔离域区分缓存。按前缀链逐块匹配，命中后校验 token 并取得独立凭证。对非空 prompt，最多共享 `floor((prompt_len - 1) / page_size)` 页，留出至少一个 token 产生首步 logits。页大小 128、输入 256 时只共享首 128 个 token。
- **回退**。记录 `shared_len`，只允许写入或回退私有尾部。目标 offset 小于 `shared_len` 时拒绝原地修改，按更短前缀重新匹配并重算余下部分。即使仅剩一个请求，已发布的页也保持只读。接入现有 [推测解码](../../src/tiny_llm/runtime/generate.py#L374) 前验证目标与草稿缓存各自的回退边界。
- **淘汰**。最后一个请求退出且 GPU 不再使用时，已发布页进入 LRU，私有页归还空闲池。按空闲页、淘汰可回收 LRU、增长、容量不足的顺序处理。淘汰先失效索引再复用页号，前缀中间缺页时不得跳过缺口命中后续页。

**验收**：两请求共享后分别追加、回退、取消、淘汰和重新分配，与禁用缓存时的 token 及 logits 对照。覆盖整页命中、哈希冲突、跨模型隔离和推测失败。按实际会话报告命中 token 比例、重算长度、冷暖 TTFT、额外占用与未命中开销。

<a id="scheduler"></a>

## M2.3 RustScheduler 与异步取消

- `submit` 校验请求身份、输入长度和采样参数。保留原有 `max_seq_len`、`max_tokens` 和 EOS 行为，明确 prompt 恰好达到上限时的处理，任何阶段不得越界预留或写入。
- `schedule_next` 返回带 `step_id`、请求代次、槽位版本、分块预填充范围、解码 token、offset、扁平页表和有效长度的 `StepPlan`。允许 M0 提前一步时，显式关联前驱，未确认结果留在私有状态。
- `commit_step` 校验步骤、请求和槽位身份，按序提交有效行并产生事件。`abort_step` 撤销失效部分，保留同批其他请求。M3 前由原服务负责字符串 Stop，切换后交给网关。
- `cancel` 覆盖排队、预填充和解码。取消后不再分配新工作、输出 token 或发布新前缀。丢弃迟到结果，待设备完成再解除在途保护。重复取消与自然完成竞态只能产生一次终态。

**验收**：用独立测试控制设备完成次序，模拟 A 取消、B 申请页、A 迟到完成，确认没有提前复用或串行输出错位。再测预填充与解码混批、部分失败、EOS、两种长度限制、Stop、断连和全局容量不足。运行 `cargo test -p kestrel-core`、`pdm run pytest tests/serving tests/integration` 与 B1。全部请求结束且 GPU 排空后 `active_pages = pending_pages = 0`，允许保留缓存页。

每一阶段对照通过后，只删除该阶段已替代的逻辑。先移除 Python 页号集合，最后切换 `ServingEngine` 的调度与 `BatchingKvCache` 的页表拼装，保留 GPU 张量写入和必要适配。
