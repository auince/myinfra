# myInfra 监控契约、断线回放与联调验收测试套件

本目录（`tests/monitoring_acceptance/`）为独立的只读监控验收测试套件，基于 `myInfra-monitor-dev-v0` 联调契约编写，仅使用 Python 标准库（兼容 Python 3.9+、`unittest` 与 `pytest`），不修改仓库其余目录或根配置。

## 严格隔离声明

1. **离线自测与真实数据严格分离**：
   - `fixtures/` 下所有内建样例均显式标注 `schema_version: "v0"` 及 `data_kind: "simulated"` 或 `"replay"`，仅用于本地离线契约校验、故障回放和回环 Mock 自测。
   - `validators.validate_formal_acceptance_eligibility` 强制拦截任何 `simulated`、`replay`、缺少 `data_kind`、`acceptance_eligible: false` 或 `trial_batch` 样本进入正式优化验收与权威台账，绝不冒充 L40 实测数据。
2. **外部本地回放文件处理原则**：
   - 通过 `--replay-file <外部本地路径>` 传入外部回放 JSON 仅在内存做输入适配与对账验证，绝不复制原文件或真实站点/设备/归档引用入库。
3. **只读与防泄露边界**：
   - 仅访问本地回环地址（`127.0.0.1` / `localhost` / `::1`），不访问远程站点、不触发 GPU 作业、不调用外部付费接口。
   - 强制校验写方法拦截（`405`/`403`）、路径穿越拦截（`400`/`404`）、GPU 2/3 及 `sglang` 受保护服务隔离、密钥/原始 Prompt/跨任务优化开关零透出。

## 文件清单

| 文件 | 职责 |
| :--- | :--- |
| `validators.py` | v0 Envelope、17 个摘要必填项、三态不变式（含 `succeeded` + 优化拒绝 `failure_reason` 不混同）、单位/口径/`timing_scope`、请求守恒、非有限数拒绝、正式准入闸门与防泄露校验器 |
| `replay.py` | JSONL 截断半行恢复、`H=10s` 新鲜度状态机（心跳不更新 `last_sample_at`）、幂等去重与同键冲突报错、乱序/时钟回拨/缺口检测、`410` 游标重建、封存尾页停止条件、训练曲线分系列及缺测断线构建 |
| `replay_adapter.py` | 外部回放输入适配与正式响应校验分层模块：严格区分“输入需要适配”（列表默认排序重排、`selected` 从 `summary` 补全）与“正式 v0 响应校验”（缺测不补零、双计时边界隔离、三态解耦） |
| `mock_server.py` | 绑定 `127.0.0.1` 的纯标准库只读 HTTP Mock 服务（支持目录样例和适配后外部回放包，含分页、过滤、`400`/`404`/`410`/`405`） |
| `verify_service.py` | 独立 CLI 验收入口：支持 `--self-test`、外部服务 `--base-url` 与外部回放 `--replay-file` 三种模式 |
| `test_contract_and_isolation.py` | 正样例全覆盖、全部负样例缺陷捕获断言（40+ 类缺陷）、适配与正式校验分层单元测试 |
| `test_fault_replay.py` | `R7` 续训/缺测断线、`TC-R01`–`TC-R08` 故障注入、半行恢复、重连补缺、去重/冲突、`410` 恢复测试 |
| `test_service_acceptance.py` | 本地回环服务全量只读契约验收、磁盘零写入校验，以及 `MONITORING_BASE_URL` 联调钩子 |
| `fixtures/` | 合成正样例（`positive_runs.json` 及 12 个 `.jsonl`）与覆盖全部缺陷类别的负样例（`negative_cases.json`） |

## 复现与运行命令

1. **运行全部离线单测（`unittest`）**：
   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests/monitoring_acceptance -v
   ```
   > 如环境已安装 `pytest`，同样可直接运行：`pytest tests/monitoring_acceptance -v`。

2. **运行离线自测验收 CLI（本地模拟 Mock 服务）**：
   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 tests/monitoring_acceptance/verify_service.py --self-test
   ```

3. **对外部本地回放文件执行“输入适配 + 正式响应校验 + 本地 HTTP 联调”（勿把外部文件提交到仓库）**：
   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 tests/monitoring_acceptance/verify_service.py --replay-file "/path/to/external-replay-bundle.json"
   ```

4. **对本地监控后端服务执行只读验收（待后端服务分支就绪后）**：
   ```sh
   PYTHONDONTWRITEBYTECODE=1 python3 tests/monitoring_acceptance/verify_service.py --base-url http://127.0.0.1:8000
   # 或通过单测钩子运行：
   MONITORING_BASE_URL=http://127.0.0.1:8000 PYTHONDONTWRITEBYTECODE=1 python3 -m unittest tests/monitoring_acceptance/test_service_acceptance.py -v
   ```

## 已验证范围 vs 待后续联调/实机项

- **已离线验证**：v0 契约正负校验、`R7` 及伴随场景（文本批试跑非 vLLM 声明引擎与空 TTFT、文本在线请求含实测 `0` 超时与请求守恒、视觉 `gpu_forward`/`end_to_end` 双边界、重试/致命失败/取消、JSONL 截断半行、断采退化与 `410` 补缺）、以及通过 `--replay-file` 完成外部三任务回放包的本地适配与正式响应核验。
- **待后端（`monitor-api`）就绪后联调**：将真实本地服务启动在回环端口，使用 `--base-url` 执行真实接口分页、并发只读、`400`/`404`/`410`/`405` 及脱敏核验。
- **待前端（`monitor-ui`）就绪后联调**：核对中文三列渲染、`total=null` 不现 `0%`/`NaN%`、续训纵线标界、缺测断线与窄屏断线态。
- **待 L40 实机对账（`live`）**：仅当实验员交付真实 `data_kind: "live"` 工件后，与 `BenchmarkResult v2.0` / `jobs.sqlite3` 核对 Qwen3-4B、YOLO26n 与后续 GRPO 的指标、裁决与 GPU 2/3 零干扰。

## 汇总给总监的契约与边界问题

1. **`failure_reason` 与 `final_result` 的精确子键名约定**：
   - 当前后端与回放源存在 `verdict` 与 `raw_verdict` 两种字段名（且包含 `REJECT` / `PASS` / `no_benefit`），同时“执行 `succeeded` + 优化 `failed` + 解释拒绝原因的非空 `failure_reason`”是合法三态；建议在联调定版中明确 `final_result` 的标准字段子集与只读映射表，避免后续不同组件各自解析。
2. **`410` 游标过期响应体字段**：
   - 建议后端在返回 `HTTP 410` 时除状态码外直接附带 `first_available_seq` 与 `last_seq`，以便客户端在重载详情前后都能明确标记 `[prev_seq+1 .. first_available_seq-1]` 缺口区间。
3. **两条视觉试跑的列表展示分组规则**：
   - 两条同模型视觉试跑是否按运行/基线维度折叠或分组尚未最终确定，本测试套件不硬编码任何分组规则，待设计与总监确认后再补充前端断言。
4. **分支基线与集成说明**：
   - 当前 `main` 分支仅包含 `Initial commit`，仓库既有框架代码与基础单测位于 `feat/3-benchmark-contract`；本分支提交严格限定在 `tests/monitoring_acceptance/`，后续合入 `#3` 集成链时需合并执行全仓既有单测。
