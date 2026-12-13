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

## `exp-controls-v1` 对齐说明

`--expectations-file` 原生支持 `schema_version == "exp-controls-v1"` 的控制夹具（`domain` 为 `"inference"` 或 `"training"`，需含完整 `source_commit`、`synthetic_control_fixture`、`not_performance_evidence` 及 `cases[]`）。验收器强制执行：
- 任意带有 `not_performance_evidence=true` / `synthetic_control_fixture=true` 的夹具均**不可签发正式 `keep` 结论**。
- 强制校验 `window_spread_pct <= 10.0`、提速比 `> max(1.02, 1 + 2 * baseline_spread)`、`env_verify` 与 GPU 世界规模一致、推理请求守恒与 N0/N1 精度要求，以及训练批大小/预算/有效 token 速率与 `score_centering`（N4）不可混比。
