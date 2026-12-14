# MyInfra 共用优化工具

一个 stdio MCP 连接对应一个服务进程。原生 Codex 和 API Agent 分别启动进程，使用同一可信配置和尝试目录。服务没有模型、站点启动器、终审入口或通用命令工具。[registry.py](registry.py) 定义唯一清单，客户端从 `tools/list` 获取工具名、输入和输出 schema、读写提示。调用前读取 `task_status().data.capabilities[工具名]` 的 `available` 和 `reason`。注解只帮助客户端展示，服务每次自行校验授权和执行条件。

需要并行探索多个优化点时，见[树形优化、宿主授权和原生会话示例](TREE.md)。受信宿主可为当前服务追加五项工具，默认命令行仍提供原 21 项。

## 本地复跑

在可信控制代码根目录使用 Python 3.11+、POSIX 本地文件系统和与 A0 相同的官方 SDK。以下命令只启动测试客户端和临时服务。

```sh
scratch=$(mktemp -d)
python3.11 -m venv "$scratch/venv"
py="$scratch/venv/bin/python"
"$py" -m pip install -r agent_framework/optimizer_tools/requirements.txt
"$py" -m unittest discover -s tests -p 'test_optimizer_tools*.py' -v
"$py" -m agent_framework.optimizer_tools.smoke
"$py" -m unittest discover -s tests -v
"$py" -c 'from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))'
```

- [smoke.py](smoke.py) 用临时 Git 仓库、真实命令行服务、官方 Python `ClientSession` 和独立 JSON-RPC 进程客户端完成握手、清单与权限对照。源码模块缺席时会明确报告跳过编辑。合入后加 `--require-source` 强制实测编辑、重启重放与回滚。可加 `--runtime /private/runtime.json` 验证两端均拒绝通过 JSON 获得构建权限。受信构建的正例见下文。
- [双客户端测试](../../tests/test_optimizer_tools_stdio.py) 另起仅测试用的进程，向同一传输层注入替身，验证并发写一次、重复恢复、负向用例、取消、脱敏、分析、评判和经验流转。测试数据没有正式效力。生产 CLI 没有替身选项。未安装指定 SDK 时协议测试会跳过，验收需检查实际运行数。
- [单元测试](../../tests/test_optimizer_tools.py) 直接验证注册、隔离、交错读写、构建与进程证据、崩溃重启等。上述客户端均未启动 Codex、Pi 或真实模型。

## 启动与授权

```sh
python -m agent_framework.optimizer_tools --config /srv/myinfra/private/attempt.json
```

由可信控制器准备 [attempt.json 样例](examples/attempt.json)，替换部署路径、仓库路径和完整 Git 提交。配置须为当前用户独有的普通文件（建议 0600），不可用链接。私有目录的父目录须已存在且受信。每次尝试独占一个绝对 `state_dir`（0700），与源码原仓库互不包含。服务仅维护 `tools/`，源码与构建分别使用 `revisions/`、`runtime/`。禁止把控制器、虚拟环境、服务配置、原仓库或状态目录放在优化方可改位置。不可在模型可写工作目录运行 Python 模块。

可信配置绑定 `task_id`、`run_id`、`attempt_id`、`repos`、`runtime` 和 `workload_ids`，复用同一目录时必须一致。可选 `caller` 只写审计。除已绑定任务的 `task_status` 外，一切操作须列入 `allow_tools`。权限按启动时快照生效，收回授权应结束旧进程再重连。路径不可信、配置错误或归属冲突时仍能发现清单，所有调用拒绝并返回固定原因。模型不能传模块名、命令、设备、站点、构建证明、权限、身份或结论。

### 受信 Python 宿主的本地构建授权

默认 CLI 不持有执行权限。即使安装了源码和构建模块，JSON 的 `runtime` 也只参与配置一致性检查，不能指定审批、命令、工厂或模块。两端共用同一份 stdio 清单。部署方如已有独立审批，可让两端的会话配置指向同一个受信宿主启动器，使用原有 `serve`。启动器、审批依据与解释器都应在 Agent 权限之外。

```python
from agent_framework.optimizer_tools.__main__ import serve
from agent_framework.optimizer_tools.host import RuntimeGrant
from agent_framework.source_runtime import TrustedLocal


async def serve_attempt(config_path, *, task_id, run_id, attempt_id, state_dir,
                        reviewed_policy: TrustedLocal):
    # 所有参数由受信宿主绑定，审批来自独立审查。
    grant = RuntimeGrant(task_id=task_id, run_id=run_id, attempt_id=attempt_id,
                         state_dir=state_dir, policy=reviewed_policy)
    await serve(config_path, runtime_grant=grant)
```

使用已有 `make_server` 接线时传入 `Service(config_path, adapters=adapters, runtime_grant=grant)` 即可。服务仍从配置核对任务、运行、尝试、私有目录和工具白名单，使用真实 `resolve_revision`。仅接受运行模块导出的精确 `TrustedLocal` 类型。不要把匹配结果、Agent 提供的版本号或模型改动直接转成审批。控制器须独立审查完整源码、构建脚本与依赖，固定 `reviewed` 的跨仓提交组合及 `exported_trees` 的完整提交和树。虚拟环境不提供执行隔离。

`task_status.data.capabilities.env_build` 与 `env_verify` 保留 `available` 和 `reason`，另有 `state`。以下仅 `authorized` 的 available 为 true。其余状态调用返回 `unavailable`。

| state | 当前含义 |
| --- | --- |
| disabled | 本次尝试未允许该工具。 |
| not_installed | 未安装运行模块或其依赖。 |
| missing_policy | 模块和解析器就绪，宿主未传授权。 |
| unsupported | 缺少受信解析器、source_status 权限或兼容的运行接口，或授权类型错误。 |
| denied | 授权与本次尝试或私有目录不符，或已撤回。 |
| unreviewed | 当前快照、提交组合、树或依赖策略未通过核对。 |
| authorized | 宿主允许当前快照尝试构建和验证。env_verify 还需当前实际构建，构建结果以调用回执为准。 |

`source_apply` 和 `source_rollback` 都会生成新提交。每次查询和调用重新检查当前版本。新提交须另行审查，恢复相同内容不会继承旧提交的权限。宿主可对持有的授权调用 `grant.revoke()` 停止后续使用，已启动的构建不能由此强杀。每个进程拥有独立授权，跨进程收回时须撤回各自授权或关闭所有旧服务，按新策略重连同一尝试。原配置的白名单不能由宿主授权放宽。重新构建和复验后再用新回执。旧构建的重放、状态恢复及测量入口均复核当前构建，检查失败不会自动重建。

在同时包含 #43、#44 及 `tests/test_source_runtime.py` 的隔离副本执行 `python -B -m unittest discover -s tests -p 'test_optimizer_tools_host.py' -v`，确认 [双协议构建用例](../../tests/test_optimizer_tools_host.py) 实际通过。两种客户端只使用 MCP。宿主私下用已核验的 proof_id 和固定角色启动独立微型包进程，依次检查 1、7、1。进程接口不注册为工具。该用例不启动真实 Agent、框架、GPU 或外部裁判。

### 单次会话

- **原生 Codex** 使用 [codex.toml](examples/codex.toml) 作为此次会话独立 `CODEX_HOME/config.toml`，指定受信、空白、只读的 `-C` 目录，保留项目既定的 Mac 工作目录约束。使用 `-s read-only -a never` 并关掉 `features.shell_tool`。样例仅对受信的 myinfra 服务器设置工具批准，实际写权限由本任务的 `allow_tools` 控制。不要添加写目录、旁路 MCP、插件、项目钩子或自动提权。参考 [Codex MCP](https://developers.openai.com/codex/mcp/)、[命令行参数](https://developers.openai.com/codex/cli/reference/)、[配置项](https://developers.openai.com/codex/config-reference/) 和 [独立配置目录](https://developers.openai.com/codex/config-advanced/)。
- **Pi SDK** 将 [pi-mcp.json](examples/pi-mcp.json) 用作空白、私有的会话 `agentDir/mcp.json`，进程级 `PI_CODING_AGENT_DIR` 指向同处。见 [pi-session.ts](examples/pi-session.ts)。SDK 显式加载 MCP 扩展、绑定会话，只开放 `mcp__myinfra__*`，直接展示工具，禁用自动 codemode。控制器检查可用工具后再发请求，发现额外工具或连接失败就停止。不要加载用户配置、项目扩展、原生编辑、Shell 或第二套 MCP 适配器。参考 [Pi MCP](https://docs.pi.dev/latest/mcp)、[SDK](https://docs.pi.dev/latest/sdk) 和 [官方接线示例](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/examples/sdk/14-codemode-mcp.ts)。示例仅说明工具接入，模型和优化循环由 API Agent 负责。
- 两份配置的启动命令、参数与 cwd 一致。按部署修改绝对路径并创建空白的 service-home。示例通过 `env -i` 隔离模型凭据，控制器也要限制子进程的环境。只读设置不能隔离所有主机读取或同 UID 的其他程序。生产部署仍须由系统权限或独立沙箱隔离 Agent 与服务的私有目录，禁止模型直接启动另一份可写服务。若 MCP 子进程继承的沙箱禁止受管写入，接入受信执行边界后再授权写，禁止放宽 Agent 的原生文件权限。

## 业务接口与恢复

`tools/call` 的 `structuredContent` 与首个文本项解析后的 JSON 相同。成功为 `{"ok":true,"data":{...}}`，失败为 `{"ok":false,"error":{"code":"unavailable","message":"...","retryable":false}}` 且 `isError=true`。协议格式错误交给 MCP SDK。业务错误码与消息见 [注册表](registry.py)，不会反射模型输入、异常、原始命令或后端日志。公开源码和技能内容仍由相应后端负责授权与内容安全。

| 用途 | 操作与限制 |
| --- | --- |
| 状态 | `task_status()` 给出绑定身份、当前快照、能力与进度。按负载分开记录原始 `baseline_id` 和 `best_id`。`request_status(request_id)` 仅恢复本尝试仍有权读取的写回执。 |
| 源码 | `source_status`、`source_list`、`source_read` 查询不可变版本。要求仓库相对路径，起始行从 1 开始。`source_search` 在指定文件行窗口做文本匹配，`source_diff` 用 `base_revision_id` 与 `revision_id` 比较同一窗口，默认 200 行，行号相对窗口。二者均需要 `source_read`。 |
| 写入 | `source_apply` 接收 Git unified diff，`source_rollback` 指定历史目标，均校验 `expected_revision_id` 和新快照。后端仍负责解析所有变更、Git 提交、历史归属、文件权限和链接安全。 |
| 构建与诊断 | `env_build` 和 `env_verify` 绑定当前各仓库 commit、tree 与构建 ID。每次构建或复验开启新一代证据。受管测试走 `check_run`，没有 pytest、Shell、任意脚本或进程入口。 |
| 分析与校验 | `bench_run` 对应 time，`profile_run` 对应 profile，`check_run` 对应 check。四个必填项均为 request_id、revision_id、build_id、workload_id。仅 check 允许 `mode=quick|normal`，缺省 normal。quick 用于筛查，不能支持保留结论。normal 须绑定同代最新计时。拒绝 final、命令选项或自报结论。 |
| 评判 | `compare_runs` 只接受本尝试原始基线和同负载、当前构建的最新计时证据。普通校验必须绑定该次计时。失败重测使旧结果失效。来自独立评判的 keep 更新最佳候选，revert 和 pending 不改最佳。均不代表终审。 |
| 技能与内核 | `skills_list()` 返回内建卡片摘要，`skills_read(skill_id)` 返回 `data.content`。`kernel_util_analyze(request_id,evidence_id)` 限当前已验证构建的 profile 证据，不接收 trace 路径。 |

同一写意图在本尝试内重用 `request_id`。服务先写申请再调用后端，重放返回仍有权读取的原回执，换内容或工具返回 `conflict`。新意图用新 ID。同一尝试共享进程间读写锁，只读可并发，写操作独占。锁等待最多 30 秒。取消通知触发协作式 `cancelled()`，后端需主动检查。已发生的写入以最终记录为准，断线后查回执。硬退出遗留未决申请时 `interrupted` 阻止后续写，需控制器核对副作用，保留原记录并在新尝试恢复。服务不负责强杀作业组。

审计保留请求摘要、工具、时间、状态、错误码和可信调用方标签，不保存补丁或读取正文。可选监控进程调用 `journal.read_events(state_dir, after=0, limit=100)`，按 seq 续读。未启用时无需任何操作，服务不调用监控。

## 后端组合

仅由部署代码提供 `create_backend(context: dict)`，返回对象实现 `call(tool_name: str, arguments: dict) -> dict`，沿用上述信封。共用 context 含 task_id、run_id、attempt_id、state_dir 与同步 `cancelled()`。模块名在服务内部固定，缺依赖只影响相关能力。

- `agent_framework.source_revisions` 额外接收 `repos`，例如 `{"torch":{"path":"/trusted/repo","commit":"完整提交"}}`。私有 `resolve_revision(revision_id)` 的本地检出路径只供构建后端使用。
- `agent_framework.source_runtime` 接收 `resolve_revision` 和宿主授权生成的 `runtime={"policy": reviewed_policy}`。构建返回 build_id、revision_id，验证返回 verified=true 和 proof_id。引擎作业必须另外验证所有实际加载的源码与编译产物。
- `agent_framework.experience` 需要可信 `experience` 配置对象和授权，额外接收 `context["experience"]`、`context["allow_tools"]` 与 `context["resolve_evidence"](evidence_id)`。最后一项只在当前同步调用中返回获准读取的独立试验或复核记录副本，其他场合返回 None。控制器在可信配置内绑定环境与经验库。未配置时基础工具独立工作。

### 历史经验与候选

| 工具 | 往返约定 |
| --- | --- |
| `recipe_match(query?,limit?)` | 限 1–20 项。后端 `data.items` 每项需有 skill_id、version、description、reason，只能返回有权使用的历史技能。服务对公开 ID 加 `recipe:` 前缀，避免与内建卡混用。 |
| `skills_read(skill_id)` | 使用索引原样返回的公开 ID。服务核对本尝试和配置范围的授权，去掉前缀后将 `{"skill_id":"原始ID"}` 传给经验后端。后端应复核当前授权和版本并给出 content、原始 skill_id 与 version。公开结果恢复前缀。其他 ID 仅送内建卡后端。 |
| `recipe_register(request_id,evidence_ids,lesson)` | 只提交待审候选。lesson 为单行、服务上限 1024 字符，演练库另限 240 字符的非可信文本，不能充当任何验收结果。 |
| `recipe_feedback(request_id,skill_id,version,evidence_ids)` | 只关联已经匹配的技能版本与本次复用证据。两种写入都限定 服务上限 32 个互异证据 ID，演练库仅接收 1–2 个，返回 submitted 和后端提供的 candidate_id 或 feedback_id。无证据、自报审核字段、跨任务或版本不符均拒绝。 |

后端负责在读取时复核权限、候选与正式库隔离及内容审核。服务不提供发布、覆盖、删除或执行技能脚本的能力。自动经验总结和复用决策由上层 Agent 负责。

### 具体经验与改后复测

部署方通过可信 `experience` 绑定演练目录和项目授权。参考 #37 的 `context` 夹具。普通开发要求 purpose=development、mode=rehearsal、history 和 learning 为真、blind 和 cold_start 为假。经验库只授权环境精确匹配且可分享的历史例子。提供代码还需 allow_code=true、profile、current 和有效期限。current 为读取时的 revision_id、build_id、workload_sha256。服务把它和已验证的当前源码、构建核对。任务内每个连接独立匹配，重新匹配、重启、撤回、换版或超时后不能沿用旧授权。

1. `skills_read.data.candidate` 可省略。若提供，含公开 skill_id、version、before、after、source_ref、candidate_id、profile_sha256、target_sha256、edit_sha256、retest_required=true、adoption_allowed=false。后端保留原始 ID。三项指纹分别对 profile、current、{after,before} 作规范 JSON 的 SHA-256。单行改法供复测试用，服务不执行正文。
2. 经 source_apply 从读取时的已验证构建修改后重新构建、验证，依次快检、计时、普通检查。两次检查应以 summary.passed 或 summary.correct 明确通过。调用 `recipe_feedback(request_id,skill_id,version,evidence_ids)`，证据按 [本轮计时 ID, 本轮普通检查 ID] 排序。重建、重新验证或重新计时后不得混入先前记录。
3. 独立 `inspector.inspect(id)` 在原进程记录上额外提供私有 `experience` 字典，按 #37 的 evidence.py 返回未经改写的 trial 或 review。trial.reuse 含原始 skill_id、version 与 candidate_id，另需改后 revision_id 和 build_id、相同 workload_sha256、edit_sha256 和 share_code=false。review 含 mode=normal、timing_id、trial_sha256 和对改后三元组计算的 retested_sha256，以及独立判定所需字段。服务重新核实任务、尝试、快照、构建代次、时效和证据配对。缺记录不得用公开摘要填补。
4. 经验库负责核验并判定，服务仅在核对通过后投影 `{submitted:true,candidate_id,adoption_allowed:true}`。这只允许进入独立比较。request_status 不返回缓存的采纳许可，重试原反馈会重新核验。普通记录提交不授予许可。未部署独立证据适配时，默认 CLI 无法给出许可。
5. 在同时包含 #37 的独立副本运行 `python -B -m unittest discover -s tests -p 'test_optimizer_tools_retest.py' -v`。含真实经验库的双客户端用例需要 #37 的 tests/test_experience_replay.py，缺失时明确跳过。两种协议客户端使用临时合成输入和测试专用源码、构建、测量与独立记录替身，不证明真实负载或外部验收通过。

### 实机阻断与后续适配

默认 CLI 不注入测量、评判、内建技能或内核后端。受信集成进程可使用 `Service(config_path, adapters=Adapters(...))` 和 `make_server(service)`。Adapters 的 measurement、judge、skills、kernel 使用同一 call 接口。对应外部职责如下。

1. 独立 inspector 的 `authorize(expected)` 必须在任何工作负载前确认受信隔离、引擎、设备租约、预算及独立验收均就绪。expected 含三项身份、原始调用字段、快照的 revision_id 和排序后的 repos、proof_id、operation、final=false、baseline_id、timing_id。基线只允许在可信原始提交上建立。代理不能传 expected。
2. `measurement.call` 返回 evidence_id 和有限数字摘要 summary。`inspector.inspect(evidence_id)` 必须从独立作业记录核验实际进程树的加载证据，返回完整匹配的 expected、evidence_id、registered=true 和 process_verified=true。服务复核快照并登记证据。测试返回值、本地构建自测和历史回放都不能作实机证明。
3. `judge.call("compare_runs", args)` 由外部独立判定方核对证据、规则和质量。结果除 decision 和简短 reason 代码外须确认 baseline_id、candidate_id、check_id、previous_best_id（首次为 null）。服务只做一致性检查。没有任何调用能设置或触发终审。
4. `skills.call` 使用 `skills_list` 的 `data.skills=[{skill_id,summary}]` 和 `skills_read` 的 `data.content`。内建 ID 不使用保留的 `recipe:` 前缀。`kernel.call` 接收已登记的证据 ID，返回有限数字摘要。未接入的 trace 解析、内核计算及数值算法由各自模块实现。

#### 分析记录和失败分类

受信宿主将测量器、独立记录读取器和可选的内核分析器分别传入
`Adapters(measurement=runner, inspector=reader, kernel=KernelBackend(resolve_profile), judge=judge)`。
`profile_run` 由 runner 采集、登记实际进程和分析输入。只安装 #29 的 `KernelBackend` 不能生成这些记录。
宿主的 `resolve_profile(evidence_id)` 仅为当前授权下可核验的轨迹提供私有解析参数。登记成功后才可调用
`kernel_util_analyze(request_id, evidence_id)`。服务不接收轨迹路径。

- 未接入测量器、缺少授权或当前操作不支持时返回 `unavailable`。缺独立记录、过期、撤销、完整性检查失败时，读取器应返回 `None`，服务报 `invalid_evidence`。读取器须从受信存储核实期限和内容，不能仅相信回执中的标记。
- 未处理的读取异常或后端故障仍报 `backend_error`。原失败保留在请求日志中。复测样例 `LocalInspector` 只写计时和校验记录，不能用来跑完整分析。
- 分析摘要至少要有一项可公开的有限数值。空摘要、只有布尔标记或脱敏后无数值均报 `invalid_evidence`。#31 只读取约定指标。若使用 #29 的有效诊断，宿主可将 `total_calls` 映射到 `count`，将 `total_kernel_us / 1000` 映射到 `duration_ms`（内核累计时长，可能重叠）。缺测时不得补零。合成轨迹仅供离线演练，不能登记为正式测量。
- 重放成功的分析请求、通过 `request_status` 恢复或请求内核分析时，服务复查构建代次和独立记录，不重跑负载。两端的读取器必须能查到同一份受信记录。旧版缺少分析绑定的成功回执不可恢复，需要重新核验后用新请求 ID 采集。

## 对照与证据边界

| 参考行为 | 已实现 | 待适配或阻断 |
| --- | --- | --- |
| [ResearchBoost 方法](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/docs/methodology.md) 与 [评判](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/docs/judge.md) | 三个操作、快速与普通模式、固定原始基线、独立最佳候选、版本与证据门禁 | 单窗有效性、统计门、skip-timing、n1、独立三进程终审和真实负载均未在此实现。 |
| [Goal](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/goal/README.md) 与 [技能](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/skills/README.md) | 尝试状态、回执恢复、受控索引与详情、内核分析入口 | 外部执行者管理隔离、终审标记、REAL_PATH、长作业与停止清理。 |
| Codex [路由](https://github.com/openai/codex/blob/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/core/src/tools/router.rs)、[授权](https://github.com/openai/codex/blob/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/core/src/tools/orchestrator.rs)、[并发](https://github.com/openai/codex/blob/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/core/src/tools/parallel.rs) 和 [技能选择](https://github.com/openai/codex/tree/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/skills/src) | 单清单、逐操作授权、只读并发、写互斥、失败与取消 | 原生决策保留在 Codex。双协议客户端测试不证明两种真实 Agent 的端到端表现。 |
| [Hermes 技能管理](https://github.com/NousResearch/hermes-agent/blob/778d3a03ad9d1ad9ddb6b18c9dbbaedb44e2c6dc/tools/skill_manager_tool.py) | 经验发现、证据引用、候选提交和反馈接口 | 需要经验后端。候选不会自动推广，不写系统技能。 |

以上仅参考公开行为，未复制或执行上游代码。项目方向见 [#19](https://github.com/auince/myinfra/issues/19) 和 [#20](https://github.com/auince/myinfra/issues/20)。本模块复用 A0 的锁、时间戳与项目规范摘要函数，保留冻结探针和真实账本原状。
