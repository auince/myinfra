# myInfra 优化双入口独立验收套件 (`tests/optimizer_acceptance`)

本目录为 Orca 条目 23 交付的独立跨模块验收套件，严格依据 `myinfra-tool-contract-v1`、`myinfra-agents-and-source`、`exp-controls-v1` 与审查清单编写，**仅运行本地隔离验证与独立核对，不依赖 GPU、真实模型、线上密钥或外部代码复制**。

## 四层验证边界声明

1. **本地模拟与自测（`LOCAL_SIMULATED / SELF-TEST`）**：使用本目录 `stub_harness.py` 提供的隔离本地 Git 仓库与真实新子进程执行自测，用于证明双入口协议、权限拦截、版本回退、幂等去重与故障注入检测器工作正常；**不得冒充生产服务、原生 Codex 或 L40 GPU 实测**。
2. **真实集成 MCP 工具联调（`REAL_MCP_TOOL`）**：通过 `verify_optimizer.py --mcp-cmd "<command>"` 接入集成方交付的真实 MCP stdio 服务，对真实服务执行与自测完全一致的独立契约、边界与可选生命周期验收。
3. **真实 Agent 会话（`REAL_AGENT`）**：原生 Codex CLI 与真实 LLM API Agent 端到端优化会话，在本套件未接入真实会话前**一律标为 `UNTESTED`**。
4. **L40 GPU 实机框架验证（`REAL_L40_GPU`）**：完整 vLLM / TRL 编译与真实显卡工作负载计时，在本套件中**一律标为 `UNTESTED`**。

## 能力对照表（ResearchBoost 参照行为 -> myInfra 入口）

| 参考能力 | myInfra 共用工具入口 | 独立审查证据 |
| --- | --- | --- |
| 准备任务 | `task_status`, `source_status`, `source_list`, `source_read` | `baseline_revision_id` / `best_revision_id` / `candidate_revision_id` 可追溯且隔离不串台 |
| 定位瓶颈 (`profile`) | `profile_run` | 分阶段耗时；空记录/缺样本明确标 `unknown`，禁止宣称“无优化空间” |
| 修改与计时 (`time`) | `source_apply`, `env_build`, `env_verify`, `bench_run` | 真实 Git 提交 + 新子进程加载路径/编译产物证明 + 提速相对初始原版计算 |
| 检查与判定 (`check`) | `check_run`, `compare_runs` | 独立质量/工作量/精度/真实路径判定，明确区分 `INCORRECT`、`no_benefit` 与执行崩溃 |
| 最终验收 | `env_verify` + `bench_run` + `check_run` + `compare_runs` | 拒绝优化者自签 `PASS`、篡改裁判摘要、快筛冒充终审、缺 `REAL_PATH` 与模拟数据结论 |
| 多轮运行 | `source_rollback` + `state_dir` 恢复 + `request_id` 去重 | 中断重启不重提写请求；回退后新进程确认载入历史保留构建（如 `100->80->90` 回退至 `80`） |

> 注：文中所用 `100 / 80 / 90` 延迟数字仅作多轮最优保留与回退测试夹具示意（`ILLUSTRATIVE_FIXTURE_ONLY`），不构成产品默认阈值。

## 文件结构

- [expectations.py](expectations.py)：独立 ground-truth 期望、`minipkg` 补丁、缺陷错误码与 `exp-controls-v1` 解析/检验。
- [client.py](client.py)：可插拔 `OptimizerClient` 接口（`McpStdioClient`、`BackendCallClient`、`CallableToolClient`）。
- [validators.py](validators.py)：MCP 信封/schema、无宿主机路径或密钥泄露、新进程构建证明与独立对比门禁裁判 `evaluate_compare_gate`。
- [stub_harness.py](stub_harness.py)：明确标注 `SIMULATED / SELF-TEST` 的本地 Git + 新子进程替身及故障注入开关。
- [verify_optimizer.py](verify_optimizer.py)：独立验收命令行入口，按版本输出 `PASS / FAIL / UNTESTED` 结构化报告。
- [test_dual_entry_parity.py](test_dual_entry_parity.py)：双入口一致、空记录 `unknown`、`unavailable` 信封与权限边界及故障证明。
- [test_continuous_tree_contract.py](test_continuous_tree_contract.py) 用独立协议样例和负例检查同树根执行、空队列续批、逐请求预约与重放、末笔对账、领取绑定读、主体权限和停树状态。只校验公开事件及回执，不启动调度器或连接站点。
- [test_version_rollback_and_build_guard.py](test_version_rollback_and_build_guard.py)：6 态源码/构建/新进程回退生命周期、`100->80->90` 最优保留回退与过期产物阻断。
- [test_idempotency_and_isolation.py](test_idempotency_and_isolation.py)：`request_id` 幂等/冲突、并发安全、中断重启恢复、跨任务隔离、全部负面缺陷拦截及 `exp-controls-v1` 推理/训练夹具验证。

## 复跑命令

```sh
# 1. 运行 unittest 验收套件（Python 3.9+ / 3.11 均可，零第三方依赖）
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests/optimizer_acceptance -v

# 2. 若安装有 pytest，也可直接运行
PYTHONDONTWRITEBYTECODE=1 pytest tests/optimizer_acceptance -v

# 3. 运行本地模拟自测总报告（输出能力对照、PASS/FAIL/UNTESTED 与故障注入证明）
PYTHONDONTWRITEBYTECODE=1 python3 tests/optimizer_acceptance/verify_optimizer.py --self-test --version-label "local-dev"

# 4. 对接真实集成 MCP 服务，核对只读契约、双入口一致和权限边界
PYTHONDONTWRITEBYTECODE=1 python3 tests/optimizer_acceptance/verify_optimizer.py \
  --mcp-cmd "<real-mcp-stdio-cmd>" \
  --expectations-file path/to/infer_controls_v1.json \
  --version-label "branch@full-sha"
```

只读检查从 `source_list` 选首个文件，兼容字符串路径和带 `type`、`path` 的目录项。两个客户端都须成功读取相同的非空文本。可另用普通 JSON 覆盖文件指定 `repo_id` 和 `source_read_sha256`，摘要按独立预期的 UTF-8 回执正文计算，保留换行。未提供摘要时仅核对两端一致性。报告不输出正文。

基础 `--config` 不能授予可信运行策略。只读尝试不加 `--run-lifecycle`，修改、回退、构建和测量需要另行授权的专用宿主。客户端名称仅用于区分两条协议连接。

## 双会话五态 CPU 验收

`--stdio-five-script` 单独使用。仅传入已审查的测试宿主。它会在新建的临时尝试中执行两次修改、两次回退和五次构建验证。旧的 `--mcp-cmd` 和基础 `--config` 权限保持原样。

```sh
# 离线自测。进程号、模块文件、授权和输出均由 SIMULATED 夹具生成
python3 -B tests/optimizer_acceptance/verify_optimizer.py \
  --stdio-five-script tests/optimizer_acceptance/simulated_five.py

# 固定导出准备好后，用装有 MCP 依赖的解释器启动测试宿主
python3 -B tests/optimizer_acceptance/verify_optimizer.py \
  --stdio-five-script "$EXPORT/tests/stdio_five.py" \
  --stdio-five-python "$VENV/bin/python" --version-label "$HOST_SHA" \
  --json-out "$REPORT"
```

验收器使用 Python 3.9+ 标准库。宿主解释器默认为当前解释器。启动子进程时单独设置临时 `HOME` 和 `TMPDIR`，不继承凭证。先运行 `<python> -I -B <script> init`，标准输出只含一个 JSON 对象。以下 JSON 展示字段格式，补丁需替换为宿主提供的完整统一差异文本。

```json
{"root":"<新建尝试目录的绝对路径>","patches":["<补丁一>","<补丁二>"],"workload_id":"local","simulated":true}
```

- 必需字段为 `root` 和 `patches`。也接受 `ROOT` 和单列的 `patch1`、`patch2`。同一字段出现两种写法时必须一致。目录须在指定 `TMPDIR` 内，两个补丁必须是不同的非空字符串。可选 `workload_id` 默认为 `local`。模拟器必须声明 `simulated: true`。
- 先执行 `<python> -I -B <script> serve A <ROOT>`，完成 MCP 初始化后保留 A，再以同一目录启动 `serve B <ROOT>`。关闭时先 B 后 A，退出状态都必须为 0。两端须发现同一组 21 个工具，每次调用同时检查 JSON 文本与 `structuredContent`。两端交替修改、构建、验证，另一端用 `request_status` 取回同一验证回执。
- `source_apply` 只发送 `request_id`、`expected_revision_id`、`repo_id="micro"`、`patch`。`source_rollback` 只发送 `request_id`、`expected_revision_id`、`target_revision_id`。两个回退目标依次为第一次修改的版本和基线版本。五个版本、提交、构建、证明和子进程 PID 各自唯一，三棵源码树按原顺序回退。
- 在基线上发出格式合法但未批准的补丁，必须返回 `unavailable`，并保留当前版本、已验证构建和授权。另测跨尝试参数覆盖。每次源码变更后、构建前，旧版本必须返回 `stale_revision`，当前版本配旧构建必须返回 `unverified_build`。每个负例使用新的请求 ID，要求 `ok=false`。五次 `bench_run` 均须为 `unavailable`。

独立读取 `ROOT/events.jsonl`，每行一个对象。事件类别取 `event`、`kind` 或 `type`。验收器使用自己的五态输出序列 `[2,3] → [5,3] → [5,7] → [5,3] → [2,3]`，忽略宿主自报期望。

| 事件 | 核验内容 |
| --- | --- |
| `grant`、`revoke` | 用 `grant_id`、`revision_id` 绑定每次授权、运行和撤销。若含 `commit`、`tree`，须与源码回执相同 |
| `run` | 比对 `grant_id`、`revision_id`、`build_id`、`proof_id`、`request_id`、`receipt`、`pid`、`modules`、`actual`。请求 ID 对应本次 `env_verify`，`receipt` 为 `request_status` 返回的完整回执或其键排序、紧凑 JSON 的 SHA-256 |
| `reject` | `request_id`、`code` 对应实际拒绝。未审补丁必须留下拒绝记录且沿用原授权 |

`modules` 必须含 `micro` 和 `micro._value`。各自的 `path` 为相对 `ROOT` 的文件路径，`sha256` 为文件字节摘要。验收器拒绝越界、符号链接、源码目录、混用或复用构建目录，独立重算这十个文件的摘要。输出 JSON 仅记录公开标识、摘要、PID、运行结果和拒绝码。返回码 0 表示该 CPU 契约通过，1 表示失败。`passed` 不授予终审资格，`accepted` 与 `formal_measurement` 始终为 `false`。验收结束自动清理临时目录。

## `exp-controls-v1` 对齐说明

`--expectations-file` 原生支持 `schema_version == "exp-controls-v1"` 的控制夹具（`domain` 为 `"inference"` 或 `"training"`，需含完整 `source_commit`、`synthetic_control_fixture`、`not_performance_evidence` 及 `cases[]`）。验收器强制执行：
- 任意带有 `not_performance_evidence=true` / `synthetic_control_fixture=true` 的夹具均**不可签发正式 `keep` 结论**。
- 强制校验 `window_spread_pct <= 10.0`、提速比 `> max(1.02, 1 + 2 * baseline_spread)`、`env_verify` 与 GPU 世界规模一致、推理请求守恒与 N0/N1 精度要求，以及训练批大小/预算/有效 token 速率与 `score_centering`（N4）不可混比。
