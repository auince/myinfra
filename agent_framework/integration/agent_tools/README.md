# 两种 Agent 共用工具的离线预检

在项目根目录用 Python 3.11 复跑。第一条命令当前应退出 **2** 并向标准输出写一份 JSON。第二条应退出 **0**。

```sh
python3.11 -B -m agent_framework.integration.agent_tools
python3.11 -B -S -W error -m unittest discover -s tests -p 'test_integration_agent_tools.py' -v
```

CLI 只检查组合目录，未启用传输或执行。顶层 `ok=false` 和 `error.code=unavailable` 表示正式接入受阻。`modules` 区分版本未提供与文件未放入本目录，`blocked` 给出受阻步骤及依赖。各能力的 `backend_delivered` 专指可供共享服务组合的正式后端，`real_call` 表示真实调用，`selftest_mock_call` 仅标出单测覆盖的模拟消息。监控不参与计算。CLI 不读外部配置，不探测本机凭证、Codex 安装或运行站点。

## 当前版本和责任边界

| 组件 | 固定提交或缺口 | 对接要求 |
| --- | --- | --- |
| 登记 | `335c3c950b5f92c923050accd22797047a03a585` | 基点的 `core/registry.py`。登记比较本身不签发终审 |
| 推理 | `b2f78060ace165bfcdbfba270d521f82067e313f` | `pilots/vllm_baseline/*.py` |
| 训练 | `d14482db4fb81a6e438e95d3cb7bc2b91653f7ad` | `pilots/grpo_baseline/*.py` |
| 计时 | `7ab42b7675b8411aea51d5c0ac24e3fb62767aaa` | `bench/{gate0,timing,telemetry}.py`。试点接入和登记由另一条集成任务负责 |
| API 优化 Agent | `api_agent.pin=null` | 缺完整决策循环和实际 MCP 参数入口。A0 驱动仅请求 `run_a0` |
| 共享工具服务 | `mcp_service.pin=null` | 缺本地 stdio 启动与配置、唯一组合入口、工具发现与权限。基点服务仅暴露 A0 |
| Git 版本 | `source_revisions.pin=null` | 缺 `agent_framework.source_revisions.create_backend(context)`、快照与私有解析器 |
| 源码运行环境 | `source_runtime.pin=null` | 缺 `agent_framework.source_runtime.create_backend(context)`、构建及实际进程证据 |

最小复现为上述第一条命令。基点应只有登记 `match`，其余三个已定版组件为 `missing`。组合目录中每项按相对 `agent_framework/` 的文件名排序，依次串接 UTF-8 路径、零字节、文件 SHA-256 原始摘要，再算 SHA-256。只核对表中范围，不检查仓库历史、测试文件或运行结果。内容不符报 `mismatch`，链接或不可读文件无法确认时阻断。#18–21 的四份固定交付到齐后，再由本接线层依据各自实际入口补充校验。当前不通过推测包名、安装依赖或套用 A0 启动命令继续。

## 受信启动与核对顺序

1. 在专用临时组合目录按指定基点放入本包、配套测试与获准的模块增量。先核对组合清单和上表，再复跑预检。四个未定版入口需要各作者给出固定提交、运行依赖及离线用例。当前禁止执行真实 Agent。
2. 控制器为本次尝试独占一个可写绝对目录 `state_dir`，与源仓库、其他任务及正式账本分开。将非空字符串 `task_id/run_id/attempt_id`、`state_dir`、可信 `repos` 和可选 `runtime` 交给唯一服务组合层。由服务创建版本后端，私下将其 `resolve_revision` 传给运行环境，分别使用 `revisions/runtime/tools` 子目录。宿主路径、令牌和解析器不得进入模型参数。目录独占、隔离和服务授权由控制器与服务保障。
3. 由服务作者提供唯一的本地 stdio 启动定义和受信配置引用。API 优化 Agent 把定义中的 `command` 和按序的 `args` 交给其 MCP 连接入口。原生 Codex 独立配置 `mcp_servers.myinfra.command`、`mcp_servers.myinfra.args` 为同一组值，要求该服务可用。两个入口各自打开 stdio 会话，使用相同的受信配置、工作目录和隔离状态。Codex 自己决策，不经 API Agent。模型凭证留在控制端。不要把 A0 的单工具过滤、审批覆盖或远端命令带入。若环境、配置引用或启动定义无法确认相同，停止。
4. 初始化后各自读取全部 `tools/list`，以服务为准。核对完整描述、参数与返回 schema、权限声明、允许和拒绝的调用以及一致的错误。以相同冻结输入核对 `task_status` 与 `source_status`。每次切换版本重新核对，不能凭客户端名改变规则。审计和重放去重由服务负责。

### 注入边界

`preflight(context=..., source=..., build_id=..., compose=..., api=..., codex=...)` 是本包的离线核对入口。可执行样例见 `tests/test_integration_agent_tools.py` 的 `CaptureTests`。不用未交付的包，也不会按名称动态导入模块。

- `source` 为控制器独立持有的预期 `source_status.data`，含当前 `revision_id` 与完整 `repos`，不含私有路径。与初始仓库提交可以不同。出现构建标识时须给出受信的当前 `build_id`。
- `compose(context)` 是仅供核对的注入回调，接收一次可信上下文，返回服务侧的 `Capture`。它不规定上游的 Python 接口。单测使用内存替身。真实组合和各客户端的配置读取方式待交付后适配。
- `api` 和 `codex` 各自提供独立的 `Capture(stdio, tools_list, calls)`。只接受已核对的本地 `{command, args}`、已收齐分页的发现结果和依序的 `tools/call` 参数与结果对。禁止靠删除配置差异来归一化。每组记录只对应同一静止快照，包含各一次无参数的两项状态调用。样例中任务身份三字段与 `revision_id` 在 `data` 顶层，正式字段布局仍须作者确认。逐条比对 `structuredContent` 与 JSON 文本，以及三方请求和返回。未知格式、异常或不一致返回脱敏的 `unavailable`。
- `observations.ok=true` 仅表示所给记录一致。它不能证明客户端真正运行过、权限实际生效或调用方独立，不能消除任何正式阻断。工具名和权限从记录发现，不维护第二份注册表。
- `original`、`best`、`candidate` 分别接受控制器持有的不可变 `VersionRef(task_id, revision_id, evidence_id)`。原始引用只读，最佳版供后续分析，候选版待验。同值仍分槽保存，报告只给标识的摘要。缺失不补齐，跨任务引用拒收。原始标识及来源留在控制端，接线层不选最佳、不持久化、不发证。

## 对照与后续复跑

依据所给 ResearchBoost-Agent 固定版本 `f55512babed53dbe80f81c76eebcbf94b439b44a` 的行为清单核对。下表的三种英文简称只用于解释用途。缺记录时优化空间未知。

| 行为 | 本轮离线核对 | 仍缺的执行和验收证据 |
| --- | --- | --- |
| 计时 time → `bench_run` | 模拟不可用。错构建阻断，构建自测通过仍禁测 | 受信隔离、真实引擎和每个作业进程的源码与产物、冻结计时区间、有效样本和资源记录 |
| 内核分析 profile → `profile_run` | 模拟不可用，保留 unknown | 真实阶段、模块、算子和内核轨迹，短内核及利用率分析 |
| 技能卡 | 无调用，不猜工具名 | 服务发现的按需方法索引与任务资料隔离 |
| 数值 check → `check_run` | 模拟不可用或伪报通过，均无终审 | 独立核对冻结工作量、漏答、损失与梯度、精度和数值规则。错误、无收益、执行失败须区分 |
| 真实路径 | 无调用，待验 | 推理并发与缓存、训练存盘再恢复的真实工件 |

后续各阶段按前置条件开放，失败停在当前步骤。

1. 先用隔离小包，两端对同一快照做目录查询、读取及拒绝用例。保存协议、证据归属及审计。用旧构建、错误安装位置、错误任务和跨任务读取做反例。
2. 从原版 R0 连做两次 `source_apply` 得 R1、R2。以当前版本为预期，两次 `source_rollback` 依次指向 R1、R0。保留新恢复提交及原历史，用树与输出核对恢复结果。每步都重新取状态、`env_build`、`env_verify`，新启实际作业进程，逐个核实加载位置、版本、产物、构建和输出。不可复用旧进程或仅凭构建证明测量。
3. 在写入后回执前中断，恢复先读进度与版本，同一意图复用原请求号，核对原回执、无重复提交及模型费用。相同请求号换内容应拒绝。恢复动作和后续构建也分别复查。服务与客户端作者负责展示实际重放和停止记录。
4. 在执行条件完备后，通过发现的工具取得真实测量与核验证据，再比较已登记的两份结果。按清单的 100、80、90 示例，正式收益参照只读原版，能否替换最佳另看第一轮。回撤后新进程须载入第一轮构建。更快但错误、正确但未提速、空记录和裁判替换留给独立验收逐项实测。
5. 快速检查、一般检查、Agent 自报和登记比较均无终审权限。须独立进程按原版→候选→原版执行，逐段绑定同一任务、轮次、尝试与对应版本和构建，核实冻结输入、规则、裁判、数值和真实路径，再由独立验收方给出结论。当前 `measurement`、`comparison`、`final_review` 始终不可用，不接受调用方提交通过标志。
