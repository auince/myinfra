# myInfra 监控契约、任务分组、断线回放与联调验收测试套件

本目录（`tests/monitoring_acceptance/`）为独立的只读监控验收测试套件，基于 `myInfra-monitor-dev-v0` 联调契约及已确认的首页按任务分组与 v0 边界裁决编写，仅使用 Python 标准库（兼容 Python 3.9+、`unittest` 与 `pytest`），不修改仓库其余目录或根配置。

## 严格隔离声明

1. **离线自测与真实数据严格分离**：
   - `fixtures/` 下所有内建样例均显式标注 `schema_version: "v0"`、`data_kind: "simulated"` 或 `"replay"` 及 `acceptance_eligible: false`，仅用于本地离线契约校验、故障回放、任务分组校验和回环 Mock 自测。
   - `validators.validate_formal_acceptance_eligibility` 强制拦截任何 `simulated`、`replay`、缺少 `data_kind`、`acceptance_eligible: false` 或 `trial_batch` 样本进入正式优化验收与权威台账，绝不冒充 L40 实测数据。
2. **外部本地回放文件与外部映射处理原则**：
   - 通过 `--replay-file <外部本地路径>` 与 `--task-map` / `--task-map-file` 传入的外部回放包与外部任务映射仅在内存中做输入适配与对账验证，绝不硬编码特定运行 ID、绝不复制原文件或真实站点/设备 UUID/`source_ref` 入库。
3. **只读与防泄露边界**：
   - 仅访问本地回环地址（`127.0.0.1` / `localhost` / `::1`）或内存只读请求器，不访问远程站点、不触发 GPU 作业、不调用外部付费接口。
   - 强制校验写方法拦截（`405`/`403`）、路径穿越拦截（`400`/`404`）、GPU 2/3 及 `sglang` 受保护服务隔离、密钥/原始 Prompt/跨任务优化开关零透出。

## 已定版 v0 契约边界与首页任务分组规则

1. **三层任务结构与分组铁律**：
   - 层次为 `任务 task_id`（可选 `task_name`）→ `各轮 run_id` → `重试 attempt_id`。
   - 只按同一来源明确给出的 `task_id` 分组，**禁止**按 `model`、时间戳或名称前缀猜测合并；缺失 `task_id` 的运行使用无冲突回退标识（如 `standalone:<run_id>`，避让已有显式 `task_id`）独立成行，并完整保留原始 `run_id`。
   - 同一 `run_id` 的多次 `attempt_id` 重试只计 **1 轮**（不增加 `run_count`，也不产生重复运行行）。
   - 分组仅影响展示，不合并、不改写原始运行、重试与测量记录，也不重新计算正式收益。
2. **接口矩阵**：
   - 兼容未分组：`GET /api/v1/runs` 保持每行一个 `run_id`。
   - 任务分组首页：`GET /api/v1/runs?group_by=task` 严格按 **筛选（`q`/`type`/`status`/`freshness`）→ 按 `task_id` 分组 → 排序（`updated_at DESC, run_id DESC`）→ 分页（`cursor`/`limit`）** 执行；每项返回最近匹配运行的摘要及 `task_id`、可选 `task_name`、`run_count`（整个任务的运行总数，非单页或筛选后数量，亦非尝试数），严禁逐页折叠。
   - 展开任务轮次：`GET /api/v1/runs?task_id=<id>` 按 `updated_at DESC, run_id DESC` 分页返回该任务全部轮次，继续下钻既有 `GET /api/v1/runs/{run_id}` 与 `GET /api/v1/runs/{run_id}/attempts/{attempt_id}/events`（支持切换 `A1`/`A2` 等历史重试）。
3. **总监定版 4 项 v0 边界规则**：
   - `final_result.raw_verdict` 为权威字段；兼容读取旧 `final_result.verdict`，若两者同时存在且语义冲突必须报错（`VerdictConflictError` / `FINAL_RESULT_VERDICT_CONFLICT`），禁止静默覆盖。
   - 执行态 `status="succeeded"` + 优化结果 `optimization_result="failed"` + 非空 `failure_reason` 为合法三态，仅用于解释优化拒绝原因，绝不混同为任务执行失败。
   - `HTTP 410` 游标过期响应体顶层必须包含 `first_available_seq` 与 `last_seq`，客户端据此从可用区间重建并显式标注缺口。
   - 任务分组保留原始 `run_id` 不变。
4. **可替换请求源与独立预期值架构**：
   - `verify_service.py` 定义最小 `MonitoringRequester` 协议（`request(method, path, *, query=None)`），由内存适配器 `MockStoreRequester`、`CallableRequester` 与回环 HTTP 客户端 `HttpJsonClient` 共享同一套 10 项只读验收函数 `run_acceptance_checks` 及分页辅助 `_paginate_runs_endpoint`，不重复断言逻辑。
   - `test_task_grouping.py` 使用独立显式编写的预期真值规格（`EXPECTED_POSITIVE_*` 与合成 `EXPECTED_SYNTHETIC_3RUN_SPEC`）核验，不从被测服务或适配器代码推导预期值，并包含“同源切换一致性”与“注入重复任务/跨任务串读/按模型误合并/残缺 410 故障请求器导致验收套件必败”的负向自证测试。

## 文件清单

| 文件 | 职责 |
| :--- | :--- |
| `validators.py` | v0 Envelope、17 个摘要必填项、三态不变式、`raw_verdict`/`verdict` 冲突校验、`410` 顶层区间校验、任务分组/跨页/轮次展开/防同模型误合并校验、正式准入闸门与防泄露校验器 |
| `replay.py` | JSONL 截断半行恢复、`H=10s` 新鲜度状态机、幂等去重与同键冲突报错、乱序/时钟回拨/缺口检测、`410` 严格双字段校验与游标重建、训练曲线构建 |
| `replay_adapter.py` | 外部回放输入适配、仅内存非硬编码外部任务映射解析（`--task-map`/`--task-map-file`）、`raw_verdict`/`verdict` 冲突拒绝与正式响应校验分层 |
| `mock_server.py` | `127.0.0.1` 只读 HTTP Mock 与共享路由器 `dispatch_store_request` / 内存请求源 `MockStoreRequester`（支持 `group_by=task`、`task_id=`、无冲突回退与 `400`/`404`/`410`/`405`） |
| `verify_service.py` | 最小 `MonitoringRequester` 接口、共享 10 项验收入口 `run_acceptance_checks` 及 `--self-test` / `--base-url` / `--replay-file`（配 `--task-map`/`--task-map-file`）CLI |
| `test_contract_and_isolation.py` | 正样例全覆盖、全量负样例（含任务分组、`raw_verdict` 冲突与残缺 `410`）捕获断言、适配与正式校验分层单元测试 |
| `test_fault_replay.py` | `R7` 续训/缺测断线、`TC-R01`–`TC-R08` 故障注入、半行恢复、去重/冲突与 `410` 恢复测试 |
| `test_task_grouping.py` | 条目 16 任务分组专项测试：独立真值对账、跨页与刷新、同模型不同任务、缺失 `task_id` 无冲突回退、先筛选后分组、轮次展开与重试切换、源切换一致性与故障请求器必败验证 |
| `test_service_acceptance.py` | 本地回环服务全量 10 项只读契约验收、磁盘零写入校验，以及 `MONITORING_BASE_URL` 联调钩子 |
| `fixtures/` | 合成正样例（`positive_runs.json` 及 19 个 `.jsonl`）与覆盖全缺陷类别的负样例（`negative_cases.json`） |

## v0 摘要的缺测约定

- 排队或启动前取消的尝试可以显式返回 `phase=null`、`started_at=null`。此时没有样本、心跳或已完成的工作。省略字段、将活动尝试的启动时间设为空，以及把采集中断误判成执行失败，仍视为异常。
- `current` 和 `total` 同时为 `null` 时要求 `current_missing_reason`、`total_missing_reason` 分别说明原因，`unit` 此时也可为 `null`。已上报数量必须有单位，不能同时标为缺测。总量为零仅允许当前量为零，总量为零或未知时禁止返回百分比。
- 指标事件仍须有明确的 `phase` 与计量单位，推理事件还须提供 `timing_scope`。不能依据运行摘要推断历史指标的阶段。

## 复现与运行命令

1. **运行全部离线单测（`unittest`）**：
   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests/monitoring_acceptance -v
   ```
   > 如环境已安装 `pytest`，同样可直接运行：`pytest tests/monitoring_acceptance -v`。

2. **运行离线自测验收 CLI（本地模拟 Mock 服务，10 项检查）**：
   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 tests/monitoring_acceptance/verify_service.py --self-test
   ```

3. **对外部本地回放文件执行“外部任务映射适配 + 正式响应校验 + 本地 HTTP 联调”（占位示例，勿提交外部文件或映射）**：
   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 tests/monitoring_acceptance/verify_service.py \
     --replay-file "/path/to/external-replay-bundle.json" \
     --task-map "run-v1=task-v,run-v2=task-v,run-t1=task-t"
   # 或通过本地 JSON 映射文件：
   PYTHONDONTWRITEBYTECODE=1 python3 tests/monitoring_acceptance/verify_service.py \
     --replay-file "/path/to/external-replay-bundle.json" \
     --task-map-file "/path/to/external-task-map.json"
   ```

4. **对本地监控后端服务执行只读验收（待 `monitor-api` 就绪后）**：
   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 tests/monitoring_acceptance/verify_service.py --base-url http://127.0.0.1:8000
   # 或通过单测钩子运行：
   MONITORING_BASE_URL=http://127.0.0.1:8000 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest tests/monitoring_acceptance/test_service_acceptance.py -v
   ```

将 #33 的后端与该套件置于同一源码快照后，在仓库根目录运行以下测试。它在临时 SQLite 库导入后端的模拟 JSONL，通过实际只读回环服务分别验证完整历史和过期历史。第二轮在服务启动前仅从该临时库移除两条模拟事件，要求 HTTP 410 携带可用区间并正确恢复。两轮分别比对读取前后的库文件摘要。未装入后端时该项明确跳过。

```sh
python3.11 -B -m unittest tests.monitoring_acceptance.test_service_acceptance.ServiceAcceptanceTests.test_in_tree_backend_and_retained_history_over_http
```

## 已验证范围 vs 待后续联调/实机项

- **已离线验证**：
  - 合成 16 运行 / 13 任务组（含 3 轮 4 次尝试视觉系列、同模型相邻时间戳不同任务、缺失 `task_id` 无冲突回退、先筛选后分组保持总轮数、跨页翻页与刷新、`task_id=` 轮次展开与 `A1`/`A2` 切换）及兼容未分组列表。
  - 总监 4 项定版 v0 边界规则（`raw_verdict` vs `verdict` 冲突必报错、`succeeded`+优化拒绝三态、`410` 顶层 `first_available_seq`/`last_seq` 强制检查与恢复、原始 `run_id` 保留）。
  - 可替换请求源同套件验证（内存 `MockStoreRequester` 与回环 HTTP `HttpJsonClient` 结果一致）及注入重复任务、跨任务串读、按模型误合并、残缺 `410` 故障请求器的必败拦截。
  - 通过 `--replay-file` + 外部 `--task-map` 完成外部三任务回放包内存分组适配与正式 v0 对账（`group_by=task` 2 行、`task_id` 展开与 21 条事件连续完整、`data_kind=replay` 与 `acceptance_eligible=false` 拦截）。
- **本地后端联调**。已验证模拟数据的分组和展开、断点重读、过期游标、只读方法与脱敏检查。尚未核对生产站点的 `live` 数据。
- **待前端（`monitor-ui`）浏览器页面集成后联调**：当前无浏览器渲染环境，尚待验证首页按任务单行展示（最近一轮概况 + 总轮数）、点击展开/收起各轮次、跨页翻页与筛选交互、`A1`/`A2` 重试切换、中文三列状态、`total=null` 不现 `0%`/`NaN%`、续训纵线与缺测断线。
- **待 L40 实机对账（`live`）**：仅当实验员交付真实 `data_kind: "live"` 工件后，与 `BenchmarkResult v2.0` / `jobs.sqlite3` 核对 Qwen3-4B、YOLO26n 与后续 GRPO 的指标、裁决与 GPU 2/3 零干扰。
