# 两种 Agent 共用工具的离线预检

在项目根目录用 Python 3.11 复跑。第一条命令当前应退出 **2** 并向标准输出写一份 JSON。第二条应退出 **0**。

```sh
python3.11 -B -m agent_framework.integration.agent_tools
python3.11 -B -S -W error -m unittest discover -s tests -p 'test_integration_agent_tools.py' -v
```

CLI 只检查组合目录，未启用传输或执行。顶层 `ok=false` 和 `error.code=unavailable` 表示正式接入受阻。`modules` 区分版本未提供与文件未放入本目录，`blocked` 给出受阻步骤及依赖。各能力的 `backend_delivered` 专指可供共享服务组合的正式后端，`real_call` 表示真实调用，`selftest_mock_call` 仅标出单测覆盖的模拟消息。监控不参与计算。CLI 不读外部配置，不探测本机凭证、Codex 安装或运行站点。

## 显式选择固定组合

默认 `legacy` 保留初版接线 `3967e094c5f997a9765bd1ee4c33930a0bcf3520` 的下表版本。需要完全相同的代码和输出时仍可归档该提交。新版共用下表其他模块，只替换以下项。每组需独立目录、控制端状态和依赖安装。未指定时不会根据文件内容切换版本。

| MYINFRA_AGENT_TOOLS_PROFILE | API #31 | 工具 #34 | 经验 #37 |
| --- | --- | --- | --- |
| `grant-count` | `91a2ed33dc001dce8931d1dfabd1b3b21aa072b4` | `43083a9da5613f6d097fda298c9da35b917eb251` | `549e298d224aee63f23b0eb4c0b7d97a24c0fe70` |
| `grant-select` | 同上 | 同上 | `36f44e828ee669437bc906fd5aa09020d5522583` |
| `profile-search` | `91a2ed33dc001dce8931d1dfabd1b3b21aa072b4` | `e692e967067c8bac3e9e65853064983779482ecb` | `549e298d224aee63f23b0eb4c0b7d97a24c0fe70` |
| `edit-rollback` | 同 profile-search | 同 profile-search | 同 profile-search |
| `edit-rollback-confirmed` | `accf9e4a057ecc1725f3ed81b52e9dccb37b0358` | 同 profile-search | 同 profile-search |
| `time-inspector` | 同 edit-rollback-confirmed | 同 profile-search | 同 profile-search |

在选定的组合根执行。第二组将环境值替换为 `grant-select`，并放入对应的 `tests/test_experience_selection.py`。分析到搜索选择 `profile-search`，从计数组只变更服务及其专测。各组还需下文列出的原作者测试样例。使用同一进程环境选择预检和测试，单次预检也可指定 `--profile`。禁用真实执行的退出码仍为 2，须另外确认每项 files 都是 match。缺少模块导致的跳过不能计为联调通过。

```sh
export MYINFRA_AGENT_TOOLS_PROFILE=grant-count
python3.11 -B -m agent_framework.integration.agent_tools || test $? = 2
python3.11 -B -m unittest discover -s tests -p 'test_integration_agent_tools*.py' -v
python3.11 -B -m tests.test_integration_agent_tools_mcp
python3.11 -B -m tests.test_integration_agent_tools_knowledge
python3.11 -B -m tests.test_integration_agent_tools_host
```

新版 API 客户端消费 18 项，增加内置方法索引。普通 JSON 的构建状态为 missing_policy。测量顺序测试在新版通过 Service 与宿主 RuntimeGrant 绑定真实版本和本地微型构建，测量和检查记录仍采用作者夹具。经验投影测试分别检查计数或最小值授权候选，改后记录由 #34 的 attach 模拟。下文中 17 项、缺 skills_list、旧服务只投影正文等历史描述仅适用于对应的旧版本。

### 新版受信宿主和方法索引

非 legacy 组合另需 #34 的 `tests/test_optimizer_tools_host.py` 与 #44 的 `tests/test_source_runtime.py`，须从固定对象核对测试文件来源。宿主专测只用这两份文件中的微型包、预审启动器和进程入口。API 的 Tools 和读取 Codex 配置的协议探针分别启动同一定义的 stdio 服务。先发端交替，另一端重放同一请求号。逐项比较工具清单、状态、回执和错误。每批关闭两个服务，避免把一个进程内的撤权当成跨进程操作。重连须由宿主重新授予权限。

- `Service` 与 `serve(..., runtime_grant=...)` 只接受宿主持有的 `RuntimeGrant`。普通配置和自报 JSON 均为 missing_policy。错尝试为 denied。改动或恢复产生新提交，原授权为 unreviewed，即使恢复后文件树与初版相同。宿主核对原始 Git 对象、父提交和预先确定的树后才换发许可。
- 三步真实构建输出为 1 → 7 → 1。每步核对独立活进程、任务身份、版本、构建和 proof_id，关闭后不能再次取证。报告只留进程记录的摘要。每个授权单独撤回，撤权或无授权重连均不得借用旧构建、验证或 request_status 回执。撤权不负责终止已启动的作业。
- 新版 `test_scoped_methods_over_stdio` 在核对两路协议后，通过控制器的 `refreshMethods` 和 `readSkill` 查询授权索引和唯一许可的详情。切换到无授权任务只尝试列举，不读旧内容。内置方法不会成为项目经验候选。
- 完整搜索的离线观察单列。API 作者的测量样例配合服务作者的测试源码与运行层，脚本模型只选一条授权摘要，核对后续调用号与正文摘要、撤权过滤和断点恢复。该观察依赖作者单独提供的样例，不包含在仓库专测中。受信宿主专测不注入测量，不据此推断真实优化、设备性能或终审。

### 错误候选的独立组合

设置 `MYINFRA_AGENT_TOOLS_PROFILE=edit-rollback`，沿用 #41 的 `5297571bd4146066ad0000355a9c0115aded82e8` 按 `profile-search` 导出的全部业务模块与专测。仅在独立副本叠加本分支的接线和同名前缀测试。两组核对相同的 12 项文件指纹并复用下述分析专测。场景名只选择演练，不能改变宿主授权或正式测量条件。

在含上述固定对象的项目根执行。将 `WIRE` 设为交付记录中的完整接线提交。导出器生成的原始快照保留不动，以下命令在新建的独立副本运行。提前在独立环境中准备下文所述的 Python、MCP 和 Node，`NPM_CLI` 指向已审核的 npm-cli.js，`CACHE` 指向经过核实的纯公开包缓存副本。仅使用匹配的固定锁文件和隔离空配置。

```sh
set -eu
ENTRY=5297571bd4146066ad0000355a9c0115aded82e8
test "${#WIRE}" = 40
test "$(git rev-parse --verify "$WIRE^{commit}")" = "$WIRE"
work=$(mktemp -d)
git cat-file blob "$ENTRY:integration/local_bundle/bundle.py" > "$work/bundle.py"
src=$(python3.11 -I -S -B "$work/bundle.py" --entry "$ENTRY" --variant profile-search)
test "$(git -C "$src" rev-parse HEAD)" = 10c4bab01f18bdbbcc895f8c01a6f67fa7ea8702
mkdir "$work/run" "$work/home"
git -C "$src" archive HEAD > "$work/source.tar"
tar xf "$work/source.tar" -C "$work/run"
git archive "$WIRE" agent_framework/integration/agent_tools 'tests/test_integration_agent_tools*.py' > "$work/wiring.tar"
tar xf "$work/wiring.tar" -C "$work/run"
cd "$work/run"
touch "$work/user" "$work/global"
(cd agents/api-optimizer && env -i HOME="$work/home" PATH="$PATH" NPM_CONFIG_USERCONFIG="$work/user" NPM_CONFIG_GLOBALCONFIG="$work/global" node "$NPM_CLI" ci --offline --cache="$CACHE" --ignore-scripts --no-audit --no-fund --no-update-notifier --logs-max=0)
export MYINFRA_AGENT_TOOLS_PROFILE=edit-rollback
python3.11 -B -m agent_framework.integration.agent_tools || test $? = 2
python3.11 -B -m unittest -v tests.test_integration_agent_tools_rollback
python3.11 -B -m tests.test_integration_agent_tools_rollback
```

最后一条仅在两种情形都完成时输出脱敏 JSON。缺少依赖、跳过或失败返回 unavailable 与退出码 2。预检仍须逐一核对 12 项指纹。各次尝试使用新状态目录，Git 初始提交与两种树是固定的，运行生成的提交和证据标识会不同。

1. 实际 #31 控制器和 Pi 会话通过真实 #34 stdio 服务做原版快检、计时、普通检查和分析。沿用下述合成分析输入。控制器的 send 测试入口只向本机回环脚本索取三个固定动作，依次读方法、读源码、提出候选。脚本只提供一次修改，没有回退或通过指令。
2. 宿主先检查旧许可已失效，撤销许可，再通过无构建权限的服务读取 #43 历史。逐项核对保留对象的原始提交字节、父链、预审树、只读导出和代码。只为当前已复核的提交重新创建 RuntimeGrant。独立期望始终为 [2,3]。候选实际运行得到 [5,3]，测试快检返回 passed=false。#31 记录 incorrect 并发起 source_rollback。新提交恢复原树，重新审批、构建、验证并得到 [2,3]。控制器本轮决定 revert，最佳仍为初版。会话因一次无收益预算用尽停在 no_gain。#31 的请求账本另把候选快检标为 invalid_receipt，协议返回成功且 passed=false。需分列请求、轮次和会话状态，不能据此推断速度。
3. 第二次尝试分别丢弃修改和回退落盘后的回复，在新进程以 resume 接续。另一次负例只在传输中把回退回执的快照替换为旧候选，预期 reconcile，不改账本。真实回执可继续。核对每次只有一个修改和一个回退，八次真实 CPU 子进程，终态再恢复没有新请求。完成后才从控制端复核旧版本、构建、证明和分析回执，不调用写源码工具清理。临时目录自动释放。
4. 读证与登记沿用内存夹具，独立期望只针对固定微型包。过期和篡改另由分析专测覆盖。没有调用正式比较或终审，未运行原生客户端、真实模型、生产作业或设备负载。

### 单独核对新版否定回执

保留 #41 `4bf196dedc0cb76df0cb4a918fdde6b8b1192728` 的 edit-rollback 原始组合，含接线 `38926cc996e579e3240b943cffa709a56894d132` 和 API `91a2ed33dc001dce8931d1dfabd1b3b21aa072b4`。原始快照和账本不变。在上述导出步骤另建空副本，将 ENTRY 改为本段的 #41，使用 `--variant edit-rollback --require-rollback-test`，原快照应为 `d3534e2d3c6573f73c139fa81fa48b862033fdc1`。按上述方式叠加本版 WIRE，并在切换到运行目录前执行以下两行。

```sh
git archive accf9e4a057ecc1725f3ed81b52e9dccb37b0358 agents/api-optimizer > "$work/api.tar"
tar xf "$work/api.tar" -C "$work/run"
```

依赖锁相同，仍使用新目录离线安装。改用以下环境选择，其余预检和回退专测命令不变。

```sh
export MYINFRA_AGENT_TOOLS_PROFILE=edit-rollback-confirmed
python3.11 -B -m agent_framework.integration.agent_tools || test $? = 2
python3.11 -B -m tests.test_integration_agent_tools_rollback
```

两组均从 #31 的 status 重读持久化记录，与返回值和实际进程逐项核对。两套 API 指纹各自唯一，错选时阻断。新版正常与两次丢失写回执的场景均应看到候选快检 confirmed、mode=quick、passed=false、timing_id=null，错误候选没有计时或比较。控制器选择 revert，原因 incorrect，恢复后 rounds_limit 停止，no_gain 计数为 0。旧版仍断言 invalid_receipt、no_gain 停止及计数 1。终态再恢复无新增请求。脚本应答、合成分析和内存登记边界沿用上节，均不能证明实机运行。

### 分析到搜索的可移植专测

在上述计数组的独立副本中，使用表中 `profile-search` 对应的整个 #34 服务及其四份专测。保留 #29 的 skills 目录与 `tests/test_kernel_util.py`。使用本模块的微型包，不需要作者的临时演练目录、站点配置或模型。

```sh
export MYINFRA_AGENT_TOOLS_PROFILE=profile-search
python3.11 -B -m agent_framework.integration.agent_tools || test $? = 2
python3.11 -B -m unittest -v tests.test_integration_agent_tools_search
python3.11 -B -m tests.test_integration_agent_tools_search
```

专测要求 12 项指纹全匹配。第二条有两个测试，第三条输出 JSON。缺少依赖时不能把跳过当成成功。真实 #31 控制器通过 stdio 调用 #34。原生配置用协议探针走同一启动定义和字段映射，另开隔离状态。两次核对同一预审的初版 commit/tree，各自经 #43 快照和 #44 独立构建。快检、计时、普通检查和分析各运行一次新的 CPU 子进程，核对 PID、绑定、加载的 Python 与 C 扩展和输出。测试内 evidence_id 是活进程记录的摘要。仅对 CPU 往返计时，不做速度比较。

内核输入另用 #29 合成的 abc 轨迹，由实际 KernelBackend 分析。它与 CPU 进程证据分开，未采集设备轨迹。复用 #34 的内存夹具模拟登记与读证，核对有效期和内容。仅当独立核对的合成输入有效，且总调用次数与累计内核时长符合样例时，宿主把 total_calls 映射到 count，把 total_kernel_us 除以 1000 映射到 duration_ms。后者为累计内核毫秒数，与墙钟口径不同。两端均得到 7 次、0.05 毫秒。原始字段单独返回时，#31 过滤后在 profile 停止。有效映射才进入 search，脚本模型选读一项，核对下一请求的调用号和内容摘要后自行停止。比较器仅作占位，调用即失败。无真实模型或终审。

未接测量器、拒绝授权或缺少内核分析均为 unavailable。缺记录和空摘要为 invalid_evidence，读取异常为 backend_error。轨迹被改或记录过期后，重放分析、内核分析及查询两份回执均需拒绝，不重新执行。另有两种旧样例的停点需分开记录。旧方法演示把 commit 填作 tree，授权未通过，初始 task_status 即停。服务自带 LocalInspector 演练只保存计时和检查，读分析文件失败，保留 profile_run 的 backend_error。

### 受信宿主读取活进程

在上述固定组合中运行 `python3.11 -B -m tests.test_integration_agent_tools_host`。它复用三步已核准的本地包，检查两端协议，宿主在独立的真实子进程执行固定入口。宿主在服务分发之外、`job.run()` 成功后且仍处于 `runtime.process(...)` 上下文时调用下列入口。不要在持有分发锁的回调里递归查询服务。

```python
from agent_framework.integration.agent_tools.local import read_local_process

observation = read_local_process(
    service, job, verify_request_id=verify_request_id,
    slot=slot, target=target, binding_sha256=binding_sha256,
)
```

- 只传同一受信宿主持有的 Service 与活句柄。验证请求号来自本次 env_verify。角色、目标与绑定摘要由宿主按冻结的执行计划给定，专测绑定微型包的函数、步骤和预定输出。调用前后通过 #34 的 request_status 核对当前授权、快照、构建和最新验证回执。#44 的 inspect 与后端自有的 _evidence 复查构建、proof 和 #43 的 resolve_revision，后者只在宿主内解析提交、树和路径。运行层重新挑战原进程，检查已执行状态、已载入包和映射文件。依赖固定 #44 的内部句柄接口，接口缺失或记录失效均返回 unavailable。
- 成功仅表示本次本地观察。仅传 revision_id、build_id、proof_id、身份三元组摘要、公开快照摘要、绑定摘要和整份活进程记录摘要，范围为 local_execution_only。PID、实例随机值、路径、目标、环境、原始输出和证据正文留在受信端。摘要不能重新导入作证。撤权阻断后续读取，已启动作业的终止由原宿主管理。
- #34 的独立测量路径仍经 evaluation.measure。服务用 authorize(expected) 预审三元组、请求、负载、操作、快照、构建、proof、baseline_id、timing_id、适用的 mode 和 final=false。测量后以返回的 evidence_id 从独立 inspector.inspect 取回同一组字段及 registered=true、process_verified=true。检查器必须自行核实进程树和加载证据。协议没有约定 evidence_id 等于本地进程摘要，也没有提供把本地观察导入独立账本的接口。环境自检、历史回执、单个 PID 或客户端自报无法填补这一缺口。
- 本地宿主专测没有接独立检查器、站点隔离与实际作业登记，bench_run 不可用。#44 仅覆盖其本地子进程，不能证明外部推理服务、训练和生成各角色的真实部署、执行和生命周期。需站点受信读端从实际任务与负载独立解析对应作业记录，并在 #34 原接口提供核验结果。试点消费映射由 #40 负责。此入口不授予执行权或生成通过结论。

### 缺批准时的计时拒绝专项

`time-inspector` 单独固定 #40 `f56672ac867d4df4e4ee522e6bd68e77d9bd7867`，按原规则核对六个 Python 文件的合并摘要 `2689dbef09ff4c23e6ade85277a1215840f6e0d814f78c8391e9b2386b0fcb2d`。另外 11 项与 edit-rollback-confirmed 相同。旧组合保持原测量版本 `6f5816051335bf081a65deae969121c5c983a04d`。早期在旧组合单独替换测量文件的专项得到 measurements=mismatch，旧配置现在仍应拒绝该输入。

在含固定对象的项目根执行，WIRE 使用本次 #42 完整提交。在 #41 尚未纳入本组合时，按以下方式从已发布的 edit-rollback-confirmed 快照新建副本。准备 Python 3.11、开发头文件、解释器自带的离线打包组件、Git 和 C 编译器即可。

```sh
set -eu
ENTRY=272c7f8ff1b6b39e9986f97005a6639582a383b1
MEASURE=f56672ac867d4df4e4ee522e6bd68e77d9bd7867
test "$(git rev-parse --verify "$WIRE^{commit}")" = "$WIRE"
work=$(mktemp -d)
mkdir "$work/run"
git cat-file blob "${ENTRY}:integration/local_bundle/bundle.py" > "$work/bundle.py"
src=$(python3.11 -I -B -S "$work/bundle.py" --entry "$ENTRY" --variant edit-rollback-confirmed --require-rollback-test)
test "$(git -C "$src" rev-parse HEAD)" = fbbb20a1494e135a5be076c420421cc159fbf00d
git -C "$src" archive HEAD | tar xf - -C "$work/run"
git archive "$MEASURE" agent_framework/integration/measurements tests/test_integration_measurements.py | tar xf - -C "$work/run"
git archive "$WIRE" agent_framework/integration/agent_tools 'tests/test_integration_agent_tools*.py' | tar xf - -C "$work/run"
cd "$work/run"
```

在匹配的组合根只运行下列两条。第一条预检应退出 2，正式测量仍不可用。第二条只运行已有的拒绝专测，匹配 12 项并核对拒绝结果后退出 0。来源不符、依赖缺失或断言失败均不能算通过。

```sh
export MYINFRA_AGENT_TOOLS_PROFILE=time-inspector
python3.11 -B -S -m agent_framework.integration.agent_tools || test $? = 2
python3.11 -B -S -m tests.test_integration_agent_tools_host
```

使用 #43 和 #44 的预审 CPU 微型包及导入自检，#34 的真实分发通过本宿主绑定 #40 两个核对函数。两个缺件探针只返回 None。审批只读一次，授权为 false，bench_run 返回 unavailable。重放、查询原回执、重开服务都维持拒绝。测量调用、按号读证、证据表行数均为零。审批缺失时服务在调用纯核对函数前停止，另将原 expected 和缺失原件直接交两函数，均须返回 False。没有实际站点审批、业务执行、正向读证或正式判定。此配置不运行回退、搜索、模型或客户端。

### 私有计时审批与独立回查

在上述新版组合中运行 `python3.11 -B -m unittest -v tests.test_integration_agent_tools_host.TimeHostTests`。仅覆盖缺件和拒绝。原有 `local.read_local_process` 仍只给出本机观察。以下是宿主内的组装接口，不能由工具参数或 JSON 指定读端。依赖未到时保留空值，原服务阻断计时。

```python
from agent_framework.integration import measurements
from agent_framework.integration.agent_tools.inspector import create_time_host
from agent_framework.optimizer_tools.__main__ import make_server

host = create_time_host(
    config, runtime_grant=runtime_grant, measurement=measurement,
    read_approval=read_approval, read_record=read_record,
    validate_launch=getattr(measurements, "validate_launch", None),
    validate_observation=getattr(measurements, "validate_observation", None),
)
server = make_server(host)
```

- 仅在受信宿主为单次尝试构造实例。复用 #34 的 Service、注册表、授权策略、分发锁及 evaluation.measure。本入口只对接 bench_run，其他测量能力仍关闭。受信端须提前冻结计划和访问范围。measurement 来自获准的宿主组合，不能把现场审批放入工具调用。
- #34 在启动前调用 `HostInspector.authorize(expected)`。time 的 expected 含 task_id、run_id、attempt_id、request_id、operation=time、workload_id、revision_id、排序后的 repos、build_id、proof_id、baseline_id、timing_id=null、final=false。没有 mode、slot 或 workload_sha256。宿主的 `read_approval(expected)` 必须回查该请求在执行前已经获得、当前仍有效的原始批准。站点负责实际权限、隔离、预算和可信来源。#40 的 `validate_launch(expected, approval)` 只核字段，须严格返回 True。服务仅向测量端传 request_id、revision_id、build_id、workload_id。读端缺失、拒绝、异常或核对不通过均不得启动。
- 测量完成后，#34 取有限摘要和 evidence_id。宿主的 `read_record(evidence_id)` 从独立登记方回查原件，不能使用调用方回执。#34 的 _attested 要求同一 expected、evidence_id、registered=true、process_verified=true。接线重新读取原授权，比对授权摘要，再交 #40 的 `validate_observation(expected, approval, record)` 核对负载、角色、槽位、进程、加载文件和窗口。两份原字典均不补字段。构建描述、源码、轮包、导入文件、原生映射分别核摘要。站点读端需独立保证记录真实、当前有效且可追溯。任一条件缺失时 inspect 返回 None。
- 固定 #34 的 _recovery_error 默认不重查成功计时。上述私有入口在原分发锁内扩展同一钩子。重放成功的 bench_run 或 request_status 时须为当前构建代次与负载的最新有效计时，按号复读登记和授权，核原请求、原记录与回执摘要。撤权、换绑、失效或缺少本进程持有的事前关联均拒绝。服务重启不能用结果倒推授权。失败记录仍按原服务幂等查询。不能将原服务的普通 serve 直接当作带此重查逻辑的接线。
- 当前 source-runtime-live/v1 仅 checks_only。没有批准原件、独立读端、工作负载到计划摘要的可信映射、完整进程记录或计时单位。推理需关联同一服务、全部 worker 及每个请求从计划到达到流结束的窗口。训练需独立 trainer 和 rollout、步骤、评估、保存及从任务启动到末次存盘的窗口。旧版 #40 未提供上述核对函数，独立的 time-inspector 组合另行锁定新版。未核实成功测量、重放成功证据、正式登记或终审。服务版本变化需重新核对内部钩子与字段。

## 原固定版本和责任边界

| 组件 | 固定提交或缺口 | 对接要求 |
| --- | --- | --- |
| 登记 | `335c3c950b5f92c923050accd22797047a03a585` | 基点的 `core/registry.py`。登记比较本身不签发终审 |
| 推理 | `f675c8f7261d65e78415652f4b11dde81cbe2775` | `pilots/vllm_baseline/*.py` |
| 训练 | `9087b44783f4892103d2f54206bee4063aec04ca` | `pilots/grpo_baseline/*.py` |
| 计时 | `464fb9cc2fe70f9bc1f9daa0b2ba70a2b4ff9f40` | `bench/{gate0,timing,telemetry}.py`。试点接入和登记由另一条集成任务负责 |
| API 优化 Agent | `9b95026a486bf46cccbebb0ba13890420d0c9d21` | `agents/api-optimizer` 下的 src/*.js、CLI、包定义与锁文件 |
| 共享工具服务 | `107c2a08d1892e54a4814f2780bb020a2f63bec3` | `optimizer_tools/*.py`、Codex 和 Pi MCP 示例 |
| 项目经验 | `549e298d224aee63f23b0eb4c0b7d97a24c0fe70` | `experience/*.py`。仅在授权的独立开发演练中启用 |
| 内建方法与内核分析 | `416f97d1e8745f79a2af8ff74ae05c539a2bcdff` | `skills_loader.py`、`skills/index.json`、`skills/kernel-utilization-analysis/scripts/kernel_util.py` |
| 计时适配 | `6f5816051335bf081a65deae969121c5c983a04d` | `integration/measurements/*.py`。仅核对源码指纹 |
| Git 版本 | `de13841e588669063b11e88c3c9d13e541e0463f` | `source_revisions/*.py`。已实测快照与私有解析器 |
| 源码运行环境 | `a0a557c54d9c4b172f7aadc3f0f4091e1a38396a` | `source_runtime/*.py`。已实测普通仓、单层与嵌套子模块构建和活进程 |

最小复现为上述第一条命令。基点应只有登记 `match`，其余已定版组件为 `missing`。组合目录中每项按相对 `agent_framework/` 的文件名排序（API、skills 索引和分析脚本使用项目根目录），依次串接 UTF-8 路径、零字节、文件 SHA-256 原始摘要，再算 SHA-256。只核对表中范围，不检查仓库历史、测试文件或运行结果。内容不符报 `mismatch`，链接或不可读文件无法确认时阻断。当前不通过推测包名、安装依赖或套用 A0 启动命令继续。

## 版本到进程的直接复跑

在含本包和专属测试、版本及运行模块的固定组合根目录执行。需要 CPython 3.11、随解释器提供的 pip wheel、Python.h、Git 和系统 cc。仅执行测试内预审的微型包，无外部源码、补丁或命令入口。

```sh
python3.11 -B -S -W error -m unittest discover -s tests -p 'test_integration_agent_tools*.py' -v
python3.11 -B -S -W error -m tests.test_integration_agent_tools_source
```

未组合固定模块时，发现模式跳过依赖项，第二条直接返回 unavailable 和退出码 2。组合后第二条输出普通仓的五步 JSON 及 `gitlink_exercises` 两组同样的轨迹。单次演练将受信源码预先写入独立样例库，用 Git 在启动后端前计算三种完整树。用版本服务保留引用里的原始提交对象重算完整 ID，核对父链、预期树及每个导出文件的内容。审核输入只限内置样例，禁止从模型或解析器自动批准新版本。

`local.bind_runtime` 用同一上下文重开版本层，核对公开快照、独立审批的 `TrustedLocal.reviewed` 和 `exported_trees`，检查只读目录、普通文件、路径及链接。运行层接收真实 `resolve_revision`，复算 Git 树并使用独立副本建设新环境。清单、进程路径和原始观察只在控制端使用。每步核对源码副本的内容及独立 inode、wheel、加载的 Python 和映射的 C 扩展、返回的子进程号及其活句柄。输出应为 `[2,3] → [5,3] → [5,7] → [5,3] → [2,3]`。恢复生成新提交，保留旧历史。另用一次性构建替换旧扩展，取证、重启及复核必须拒绝。

**子模块复验。** 在第一条命令后加 `-k gitlink`。早期组合把展开后的 160000 链接算作目录，导致 `dirty or incomplete snapshot`。现由 #43 私有 `resolve_revision` 提供相对顶仓的 path、commit、tree。测试单独从原始依赖仓库固定这些值，并核对父仓链接、展开内容、只读副本和原仓清洁度。#44 验证展开内容后按受信 gitlink 计算父树。普通、单层和嵌套三组各自做两改两退，修改限于顶仓的 Python 和 C 源文件。子模块表只供内部使用。缺表、漏嵌套、错误提交或树、篡改展开字节均须阻断，负例不执行未审查代码。

**条目 34 冷启动。** 本地演练首次使用 `check_cold_start` 核查全新、空白、私有的状态目录和仅含任务身份、目录与仓库的输入。盲测不注入项目经验配置、授权、匹配或缓存，不复用会话。内置方法与项目经验库分开。正式经验读写、晋升及客户端隔离仍需服务验收。

## 在固定组合内核对 MCP 和调用顺序

组合根需包含本包与专属测试、版本层、运行层、整个 `agents/api-optimizer`、`agent_framework/optimizer_tools`、`agent_framework/experience`、`agent_framework/skills_loader.py`、`skills`，以及作者的 `tests/test_optimizer_tools{,_stdio,_retest}.py`、`tests/test_experience_replay.py` 和 `tests/test_kernel_util.py`。保留两个模块随附的演练数据，不向正式服务加入测试开关。准备 Node 24、按固定锁文件离线安装的包和装有 mcp 2.3.0 的私有 Python 3.11。不要在源码项目中写入依赖。以下命令在独立组合目录运行，`python3.11` 指向该解释器，`node` 位于本次命令的 PATH。

```sh
python3.11 -B -m unittest discover -s tests -p 'test_integration_agent_tools*.py' -v
python3.11 -B -m tests.test_integration_agent_tools_mcp
python3.11 -B -m tests.test_integration_agent_tools_knowledge
```

第二条以 JSON 输出协议与顺序核对结果，第三条输出授权和复测演练。缺少固定交付或依赖时不能把单测跳过记为联调成功。

1. **协议与配置。** 读取实际服务的 Codex TOML 及 Pi 示例，核对两份启动定义。固定 API 的 `Tools.open` 将 cwd 设为根目录且只接受 command 与 args，样例中的 cwd 不会自动传入。测试在两端的 `env -i` 命令中共同使用 `-C` 指向受信控制代码目录，覆盖样例占位值。控制端、API 的 MCP 客户端以及按 Codex 配置启动的 Python SDK 各自连接真实 stdio 服务，核对 21 项完整描述、任务权限和快照。SDK 序列化只保留线上实际出现的字段。API 侧控制器消费 17 项。原生 Codex 只核对配置和对应服务连接，未运行会话。
2. **API 的两个停点。** 固定 Pi 会话用脚本响应通过真实客户端调用 `source_read`，随后 `stop_search`。这是独立读取核验。PR #31 的完整 `optimize` 在 `task_status` 确认测量等能力不可用后停于 initial，不进行写入。独立探测默认组合的 `env_build` 也返回 unavailable。服务传入的是 JSON 字典，运行层只接收类型为 `TrustedLocal` 的受信策略，须由服务与运行层作者提供控制端组合入口。测试另用工具作者的 `fixture_service`，在临时进程内注入仅许可自建包的策略，保留真实源码和构建工厂。此时实测 `env_build → env_verify → check_run(mode=quick)`，服务测试夹具没有提供明确的检查通过信号，API 报 `unverified_check`。两次完整循环均未到模型调用。
3. **普通检查的前置条件。** 在真实 Service、真实源码和真实构建上，使用服务作者提供的合成测量、检查器及评判夹具，只验证调度规则。原版和候选各自构建并验证后都先做 `bench_run`，再做默认普通 `check_run`，须与同一任务、负载、源码、构建和验证代的最新计时关联。新计时使旧普通检查不能支持比较。快检不关联计时，也不能支持保留。请求 final 被拒绝。改源码、重建和恢复后旧证据不能沿用。PR #31 的 `src/loop.js` 规定快检、计时、普通检查的顺序，本次完整控制循环只到快检。接线层不插入计时、不重排请求、不把快检转成普通或终审。

条目 34 使用新隔离目录，不提供 `experience`，服务策略不授予经验后端。完整 API 默认路径未调用经验工具。独立的拒绝测试向服务请求 `recipe_match`，返回 unavailable。允许单独配置内置技能，保留 `recipe:` 命名边界。尚未验证真实项目库的读写、晋升和原生会话冷启动。

### 开发经验和内建方法

- 默认服务在独立开发演练中加载真实经验后端。API 的 `recall` 按 `recipe_match` 获取带 `recipe:` 前缀的索引，Pi 用脚本响应触发 `readSkill`。没有已验证目标构建时，索引可以匹配，具体改法返回 `unavailable`。错版、撤权、跨会话未重匹配和缺证反馈均不得授权。旧服务只返回正文的问题已在 #34 变更。
- 单独使用 #34 的 `test_optimizer_tools_retest` 演练入口及 #37 的真实经验库。服务进程、API MCP 客户端、Pi 会话和库真实运行。源码、构建、进程记录、计时、检查、比较均为 #34 的测试夹具。Pi 读卡后由 API 的 `revalidate` 重新匹配、核对授权。接下来测试驱动通过同一连接执行服务作者的 `steps()`，所用补丁仅供协议演练，未实际采用或执行返回的建议。
- 改前目标绑定版本、构建和负载。改后重建验证，先快检，再计时、普通检查。按计时和普通检查的 ID 顺序提交反馈。只在本次读卡后由作者的 `attach` 注入私有 trial、review。核对去前缀的 reuse、修改摘要、改后版本和构建、相同负载、普通检查的 timing_id 及两项摘要。旧构建、错任务、读卡前取证、快检、缺证与复测失败均返回 `invalid_evidence`。仅有效样例返回相同 candidate_id、submitted 和 adoption_allowed 为真，随后调用比较，理由为 `fixture_only`。没有独立实测或终审。
- 另跑完整 `optimize`。在 #34 这套夹具中，基线按快检、计时、普通检查执行。其 LocalInspector 只保存计时和检查记录，`profile_run` 缺记录报 `backend_error`，控制循环停在 profile，未请求模型，也没有走到自主修改和比较。
- #29 的 SkillsBackend 按任务授权，经真实服务对两路 SDK 的列表、详情、越权和换任务结果逐项核对。旧版 #31 控制器没有消费 `skills_list`，旧版索引一致仅指底层 MCP 探针。实际 KernelBackend 使用 #34 合成的 profile 登记和 #29 离线数据，空轨迹必须返回 `invalid_evidence`。平台期与设备性能均待实测。

## 受信启动与核对顺序

1. 在专用临时组合目录按指定基点放入本包、配套测试与获准的模块增量。先核对组合清单和上表，再复跑预检。真实模型和原生 Codex 会话未运行。
2. 控制器为本次尝试独占一个可写绝对目录 `state_dir`，与源仓库、其他任务及正式账本分开。将非空字符串 `task_id/run_id/attempt_id`、`state_dir`、可信 `repos` 和可选 `runtime` 交给唯一服务组合层。由服务创建版本后端，私下将其 `resolve_revision` 传给运行环境，分别使用 `revisions/runtime/tools` 子目录。宿主路径、令牌和解析器不得进入模型参数。目录独占、隔离和服务授权由控制器与服务保障。
3. 由服务作者提供唯一的本地 stdio 启动定义和受信配置引用。API 优化 Agent 把定义中的 `command` 和按序的 `args` 交给其 MCP 连接入口。原生 Codex 独立配置 `mcp_servers.myinfra.command`、`mcp_servers.myinfra.args` 为同一组值，要求该服务可用。两个入口各自打开 stdio 会话，使用相同的受信配置、工作目录和隔离状态。Codex 自己决策，不经 API Agent。模型凭证留在控制端。不要把 A0 的单工具过滤、审批覆盖或远端命令带入。若环境、配置引用或启动定义无法确认相同，停止。
4. 初始化后各自读取全部 `tools/list`，以服务为准。核对完整描述、参数与返回 schema、权限声明、允许和拒绝的调用以及一致的错误。以相同冻结输入核对 `task_status` 与 `source_status`。每次切换版本重新核对，不能凭客户端名改变规则。审计和重放去重由服务负责。

### 注入边界

`preflight(context=..., source=..., build_id=..., compose=..., api=..., codex=...)` 是本包的离线核对入口。可执行样例见 `tests/test_integration_agent_tools.py` 的 `CaptureTests`。不用未交付的包，也不会按名称动态导入模块。

- `source` 为控制器独立持有的预期 `source_status.data`，含当前 `revision_id` 与完整 `repos`，不含私有路径。与初始仓库提交可以不同。出现构建标识时须给出受信的当前 `build_id`。
- `compose(context)` 是仅供核对的注入回调，接收一次可信上下文，返回服务侧的 `Capture`。它不规定上游的 Python 接口。单测使用内存替身。协议联测使用独立控制连接取得服务视图。
- `api` 和 `codex` 各自提供独立的 `Capture(stdio, tools_list, calls)`。只接受已核对的本地 `{command, args}`、已收齐分页的发现结果和依序的 `tools/call` 参数与结果对。禁止靠删除配置差异来归一化。每组记录只对应同一静止快照，包含各一次无参数的两项状态调用。样例中任务身份三字段与 `revision_id` 在 `data` 顶层，已在固定服务的真实响应中核对。逐条比对 `structuredContent` 与 JSON 文本，以及三方请求和返回。未知格式、异常或不一致返回脱敏的 `unavailable`。
- `observations.ok=true` 仅表示所给记录一致。它不能证明客户端真正运行过、权限实际生效或调用方独立，不能消除任何正式阻断。工具名和权限从记录发现，不维护第二份注册表。
- `original`、`best`、`candidate` 分别接受控制器持有的不可变 `VersionRef(task_id, revision_id, evidence_id)`。原始引用只读，最佳版供后续分析，候选版待验。同值仍分槽保存，报告只给标识的摘要。缺失不补齐，跨任务引用拒收。原始标识及来源留在控制端，接线层不选最佳、不持久化、不发证。

## 对照与后续复跑

依据所给 ResearchBoost-Agent 固定版本 `f55512babed53dbe80f81c76eebcbf94b439b44a` 的行为清单核对。下表的三种英文简称只用于解释用途。缺记录时优化空间未知。

| 行为 | 本轮离线核对 | 仍缺的执行和验收证据 |
| --- | --- | --- |
| 计时 time → `bench_run` | 模拟不可用。错构建阻断，构建自测通过仍禁测 | 受信隔离、真实引擎和每个作业进程的源码与产物、冻结计时区间、有效样本和资源记录 |
| 内核分析 profile → `profile_run` | 合成 profile 登记，离线内核分析，保留 unknown | 真实阶段、模块、算子和内核轨迹，短内核及利用率分析 |
| 技能卡 | 受权详情可读，越权与换任务拒绝 | API 控制器消费内置索引、真实会话隔离 |
| 数值 check → `check_run` | 模拟不可用或伪报通过，均无终审 | 独立核对冻结工作量、漏答、损失与梯度、精度和数值规则。错误、无收益、执行失败须区分 |
| 真实路径 | 无调用，待验 | 推理并发与缓存、训练存盘再恢复的真实工件 |

后续各阶段按前置条件开放，失败停在当前步骤。

1. 先用隔离小包，两端对同一快照做目录查询、读取及拒绝用例。保存协议、证据归属及审计。用旧构建、错误安装位置、错误任务和跨任务读取做反例。
2. 从原版 R0 连做两次 `source_apply` 得 R1、R2。以当前版本为预期，两次 `source_rollback` 依次指向 R1、R0。保留新恢复提交及原历史，用树与输出核对恢复结果。每步都重新取状态、`env_build`、`env_verify`，新启实际作业进程，逐个核实加载位置、版本、产物、构建和输出。不可复用旧进程或仅凭构建证明测量。
3. 在写入后回执前中断，恢复先读进度与版本，同一意图复用原请求号，核对原回执、无重复提交及模型费用。相同请求号换内容应拒绝。恢复动作和后续构建也分别复查。服务与客户端作者负责展示实际重放和停止记录。
4. 在执行条件完备后，通过发现的工具取得真实测量与核验证据，再比较已登记的两份结果。按清单的 100、80、90 示例，正式收益参照只读原版，能否替换最佳另看第一轮。回撤后新进程须载入第一轮构建。更快但错误、正确但未提速、空记录和裁判替换留给独立验收逐项实测。
5. 快速检查、一般检查、Agent 自报和登记比较均无终审权限。须独立进程按原版→候选→原版执行，逐段绑定同一任务、轮次、尝试与对应版本和构建，核实冻结输入、规则、裁判、数值和真实路径，再由独立验收方给出结论。当前 `measurement`、`comparison`、`final_review` 始终不可用，不接受调用方提交通过标志。

### 树形 CPU 宿主的独立检查

仅在固定 #43 `6dc5a9a68be09756e57ed53132d6c2cc3bedf500`、#44 `a0a557c54d9c4b172f7aadc3f0f4091e1a38396a` 与本接线导出的组合根运行。检查只需 Python 3.11、解释器内置 pip、Git 和本地文件锁。源码文件摘要与旧版分开，未匹配时明确跳过真实构建。仅此专测直接传入回调参数，不能用于证明提案、调度或分析。

```sh
python3.11 -B -S -m unittest tests.test_integration_agent_tools_tree -v
```

`_tree_cpu.TrialHost` 只接受宿主固定的微型包和整数 tile。所有候选字节和 Git 树在开始前生成，模型不能传代码。每个节点独占目录，保留 #43 锁定的父版本与子基线，逐仓核对 commit/tree，再独立查 Git 父提交、只读导出字节与 #44 新轮包的实际加载摘要。每个资源组由同一试跑下的 CPU 与临时存储两个逻辑槽组成，任一锁冲突即全部退还。未设置物理 CPU 亲和性。取消时在构建调用边界复核，工作子进程由独立看护线程按活句柄取消并由 #44 回收，回收后才退出租约。外层重试与停止归唯一调度核心，宿主对同一非空节点拒绝重复执行。

负载为 150000 次对 1 至 1024 的平方求和。逐块缓存与逐项计算共用独立闭式期望。只有真实新进程返回正确输出并经 #44 活通道复核后才保留本地证据。分数为工作段秒数的倒数，进程自身的单调时钟计算耗时，各进程分别在读墙钟前后取单调纳秒。对外仅给出绑定、版本、构建、证明、进程摘要与工作窗口。试跑仅供核对接线，缺少测量批准的正式入口仍拒绝。

### optimization-tree 单次本机试跑

单独选择本组，在同一只读来源导出根启动。沿用 time-inspector 的 #44、#40、#35 等锁，其余四处独立固定。#46 和 #31 按 main 的 `d9ab712725d5dc1f01f2356edf0af6b4baea1c4d` 做全量导出，#34、#43 和本接线按 #32 的 `335c3c950b5f92c923050accd22797047a03a585` 导出。没有旧版回退或自动学习摘要。

| 模块 | 固定提交 | 预检范围 |
| --- | --- | --- |
| #46 | `40d24df6ba99890a3faa06c261a3c8b8374ab7dc` | optimization_tree 六个 Python 文件，导出保留模块内契约和样例 |
| #31 | `f231fc3f679fe2c7a8d56796ef4b229fbf7fae2e` | API 运行文件与 test 下 fixture.js、tree-fixture.js、tree-loopback.js 共 19 项 |
| #34 | `359f3aa213a66575e13607c75d14c01331970511` | optimizer_tools Python 文件和两个原入口样例共 16 项 |
| #43 | `6dc5a9a68be09756e57ed53132d6c2cc3bedf500` | source_revisions Python 文件 |

沿用本说明的离线依赖准备，空配置和临时缓存，仅装按哈希验证的本地轮包与公开 npm 缓存。实测 Python 3.11、mcp 2.3.0、jsonschema 4.26.0、Node 24.22.3、npm 11.12.1 和 API 原锁。禁用安装脚本、审计、上报、联网和个人配置。工作目录须为新导出的完整组合，Node 在 PATH，解释器有内置 pip，文件系统支持 SQLite 和 POSIX 锁。

```sh
export MYINFRA_AGENT_TOOLS_PROFILE=optimization-tree
python3.11 -B -m agent_framework.integration.agent_tools || test $? = 2
python3.11 -B -m unittest tests.test_integration_agent_tools_tree tests.test_integration_agent_tools.PreflightTests.test_only_explicit_complete_profile_changes_the_pins -v
python3.11 -B -m agent_framework.integration.agent_tools.tree > trial.json
```

首行预检要求 13 项 match，正式入口仍返回 2。专测直接核查整组互斥、取消、失败和实际服务重连。它在独立任务中用运维身份停树，不给控制器授 control，保留未决对账项。末行才是完整试跑。返回 0 表示本次轨迹通过接线核对，2 表示来源、依赖、控制器或证据受阻，不能从部分回执补齐。原 time-inspector 在其独立旧导出根复跑。

单次启动由 #31 真实控制器、Pi 和 MCP SDK 使用原作者本机脚本应答。受信 stdio 子进程创建独占根、一个 Tree 与 Runtime，analyze=None。#34 Service 和 make_server 走真实 SDK，仅授权 task_status 及四项非控制树工具。首请求批提 16 和 32，#31 脚本读取本次成功状态、tile 和证据后决定续提，控制器从领取上下文绑定父节点和版本。没有预置分析、代领或按 A1 进度控制 B。重复运行命令会创建全新任务。入口末尾自动在同一已完成账本上另起 Node 进程 resume，要求报告相等、无新脚本请求、宿主记录不变。未覆盖任意崩溃后的自动接管。

- `status` 是只读绑定从零游标读取的未筛选首份节点与截至其 snapshot_cursor 的事件。只传该脱敏字段给监控。无同源运行登记时不生成链接。其余字段只用于本地核查。
- `calls` 保存 SDK 线上的请求号、实际权限和回执。request_sha256 取 [name,arguments]，reply_sha256 取 reply。与 #34 仅关联 actor 和 request_id 的摘要分开。领取摘要取 [{version,task_id,tree_id},node_id,attempt_id,context.result]。上述托管摘要和 evidence ID 使用 Python 的 json.dumps(sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))，UTF-8 后 SHA256。resume.wire_sha256 覆盖 _tree_review.verify 中明确列出的服务记录。
- `model` 和 `report.tree.contexts` 按 request_id 关联。#31 在实际 send 时用 JSON.stringify 重算请求与输入摘要，对照发送前选择记录。保留属性顺序可用同一算法重算 [input,output] 投影、result_ref 和 test/fixture.js 的完整脚本响应。脱敏材料没有完整模型请求，不能从投影复原。相邻两次脚本时间允许落在同一 Unix 毫秒，保留各自 monotonic_ns 十进制字符串。
- `timeline` 记录宿主事件，active 为当次真实 Popen 存活观测，用含独立启动实例的摘要关联。跨进程只比较同机 Unix 时间，Python 用墙钟前后两次单调纳秒夹取，Node 计入毫秒分辨率。要求 B 工作段覆盖 A 退出、释放、核心封存、领取、脚本应答与提交入队。A1 实际执行另查 evidence。若调度抖动导致未覆盖，此次不可验。
- `evidence` 按本次记录摘要索引，含父节点与版本、子基线、Git 父提交和树、独立构建、proof、加载、子进程窗口和输出。根的运行与尝试由宿主分配，核心根摘要保持原空值。各分支均求相同 153600000 个逻辑元素的平方和。B 每次逐项平方，其他实现缓存平方值。没有额外延时轮次。仅以工作段纳秒之差取每秒完成整份负载数，构建、核验和进程启动不计入。试跑比例仅为调度输入，不是站点测量或正式收益。

## 持续运行宿主

仅供原项目私有启动器。旧组合不接入真实优化。本版独立组合
`MYINFRA_AGENT_TOOLS_PROFILE=continuous-pause` 需要经核准的 #31、#34 和 #46。
固定导出、依赖和授权不完整时拒绝运行。单独执行
`python3.11 -B -m agent_framework.integration.agent_tools.loop run` 缺私有部署，
会返回 unavailable。不从 CLI、任务或用户插件取得批准。分支边界检查可用
`python3.11 -B -m unittest tests.test_integration_agent_tools_loop -v`。

原控制端用 `loop.Deployment(work=..., actor=..., task=..., limits=..., executor=...,
api_config=..., authorize=..., source=...)` 创建受信绑定，调用
`loop.main(["run"], deployment=deployment)`。启动前专责必须确认没有旧进程、旧租约
或未决费用，限定唯一任务、原始 20 步计划与双卡分工。全程使用独立固定部署、
最小进程环境和持久 0700 目录。私有配置仅交原 Node 控制器按引用读取。站点和
工具不得继承控制器环境。宿主核权读端 `authorize(mode, binding)` 必须独立复核
task_id、tree_id、actor_id、task_sha256、root_revision_id 和实际权限，
只有 True 放行。该函数和站点适配均由受信启动器提供。

- 任务保留 #31 的目标、工作量、预算和 continuous=true 的树边界。宿主独占 MCP
  连接，不接受模型指定路由、提案或回执。受信 limits 对应 #46 rules、policy_version、
  Budget、resources、run_seconds、analysis_seconds 和可选 target_score。
- 受信 executor 提供 identity、root_binding、lease(job)、execute(job,cancelled)。
  根绑定含 task_id、tree_id、node_id、run_id、attempt_id 和 revision_id。
  单组逻辑租约串行派发。站点负责隔离准备、核准源码和构建，实际执行窗口内双卡
  同取同还，独立核验、按号登记和取消回收。准备、分析和构建不占用设备。
  未取得真实作业或计费结果须交核心对账，禁止伪造失败或盲重试。
- 可选 source 为授权仓和白名单文件二元组。executor.repos 提供 #34 私有仓配置，
  source_at(parent_node_id) 提供 #43 backend 和独立审查的
  repo_id、revision_id、commit、tree、module_sha256。每次读前和返回前复查领取。
- 主机退出信号先停树再撤服务资格。原启动器只在核清旧尝试和计费后用同一绑定调用
  `loop.main(["resume"], deployment=deployment)`，不会自动解除显式停止。
  监控仅消费 `public/tree.json` 的原子快照及独立来源绑定，无权访问工作区。
  每个游标保留一次未筛选整树，事件页按实际边界输出。控制记录和正文不公开。

原站点和真实控制器的批准、实际运行及正式验收须由对应负责人独立记录。

原 7a3a5d7 的 continuous-loop 单选锁以 #46 9c4bc90c、#34 e2a871bb、#31 55d88c9c、#43 6dc5a9a6 为准，
该组合只在原部署使用。本版运行锁仅把 #46 换为 c6ebc708，
完整 SHA 见本包 `_pins("continuous-pause")`。正式 API 只核 17 项生产文件，
隔离单测另核含脚本的 20 项。不要从测试目录启动真实工作。专责适配器还需
`attach(tree)` 与 `lookup(attempt_id=..., evidence_id=...)`。前者在派发前绑定，
后者按根原号或子节点首个登记号重查一致回执。缺号或失联交未决，禁止重派。

在隔离测试导出中，单条命令为一次冷启动及终态重开。两条之间不共享状态。

```sh
export MYINFRA_AGENT_TOOLS_PROFILE=continuous-pause
python3.11 -B -m tests.test_integration_agent_tools_loop
python3.11 -B -m tests.test_integration_agent_tools_loop --read
```

只有测试模块提供离线应答传输、无业务含义的 marker 包和 CPU 租约。
A 的独立校验故意不符。B 自主运行额外的循环，用于观测并发。各点记录实际
循环次数与墙钟，试跑分值按每秒循环数归一，不能据此推断提速、站点计费或验收。

### 授权、停机和重开

当前专责边界只接受仅 repos 的 TRL 任务。控制端按原 mode 提供独立
`authorize(mode, binding)`，站点另验 `executor.authorized(binding)`。任务摘要取注入
mcp 前的原字典，按 Python json.dumps 的 sort_keys=True、ensure_ascii=False、
allow_nan=False、separators=(",", ":") 生成 UTF-8 后取 SHA-256。缺省 configs
不加入原任务。丢执行回执时仅查 `lookup_attempt(attempt_id=...)`，仅 sealed
和原始双号完整回查一致时可结算。源读取与服务均按原 API 资格复验。

- 尚未进入首次派发的绑定中断只允许原 run 及一致锁重入。出现 started.json 后
  使用原 work 和 resume。树中有未决执行时先按原尝试核对，无法确认则不续。
  根已封存且从未生成控制器启动意图时，同树首次启动 #31 仍用 run。
  已有控制器启动意图只能用原 checkpoint 执行 resume。缺账本、未知传输和
  pending 拒绝在 Host 启动前重派，不据核心尚未过期推导费用已确认。
- 显式停止和撤权写入树的停止状态。普通断联关闭控制通道并停止新作业进入执行器，
  保留已在执行的工作直到释放与封存。9c4bc90c 只能在逻辑租约前关闸，
  不能保证调度内部不发生额外 started/requeued。本版调用 c6ebc708 的
  `pause_dispatch()`，每 0.1 秒内由 `wait_drained` 返回并重查站点和控制资格。
  只在退出原实例且已核权和查账后同树重开，不把排空当作已清账。
  `--interrupt` 独立验证在途时显式停止和撤权，两者都保留未知尝试。
- 测试 `--boundaries` 覆盖预启动重入、丢失站点回执、显式停止、进行中根排空和根失败。
  `--reconnect` 与 `--rejected` 经 main 和 Deployment，测试边界只用本地标记文件、
  内存站点、离线 #31 应答和隔离 Git。前者丢失续订回执后同树重开。后者用本地
  403 应答核对未决、兄弟进程封存和阻断重发。`--lost` 为四标记读取续订丢回执。
  这些检查不触及真实站点或模型。

### 诊断版的独立副本

`continuous-diagnostic` 只替换 `continuous-pause` 的 API 为 #31
`d08f08d9113c70fd327a06420d3f2706bbb30fd7`。#46 仍为
`c6ebc708bee22b5b6dd6a2ce4795314723003231`。控制端取 17 个文件，隔离
入口另核 20 项指纹。每份副本使用自己的私有父目录，源码根为其下的
`src`，与按原锁离线安装的 `node_modules` 同级。禁止在源码树安装依赖。
在核对来源后，由 Node 24 从实际导入目录解析六个入口，不执行包代码。
仅允许该父目录下的对应文件与版本。拒绝近层覆盖、跳转、环境注入和
任意上级查找。旧暂停副本仍用包内布局。不得在已启动任务中更换版本。

隔离测试包从源码根复跑以下命令。

```sh
export MYINFRA_AGENT_TOOLS_PROFILE=continuous-diagnostic
python3.11 -B -m unittest tests.test_integration_agent_tools_loop.LoopBoundaryTests -v
python3.11 -B -m tests.test_integration_agent_tools_loop --rejected
python3.11 -B -m tests.test_integration_agent_tools_loop --reconnect
```

`--rejected` 以测试进程内的 fetch 应答驱动原 CLI。仅使用标记文件和临时
站点，拒绝场景中再从隔离检查点副本重开 CLI。旧版 pending 退出 0，诊断版
reconciliation_required 退出 1。宿主均保留原号并拒绝续派。重开时在启动
Runtime 前检查私有 jobs 中末次预约、对应 responses、上下文和失败标记，
覆盖已删 model 但还未公布 unsettled 的中间态。诊断只在测试副本按请求号
读回，不从 HTTP 推断费用。429 的 rate_limited 仍交原控制器处理临时回执。
`--reconnect` 检查已确认请求的续订回执丢失后同号重放及同树新派发。

### 2026-12-14 固定组合

`continuous-20261214` 沿用诊断版的隔离导入、授权和恢复检查。以下四项一起切换。
其他来源沿用诊断版。已有任务仍使用启动时锁定的副本。

| 模块 | 提交 | 变动 |
| --- | --- | --- |
| API 控制器 | `b3238e1c` | 私有提案记录、读取被拒后的处理和已接收请求的结算核对 |
| 经验库 | `b5cfdbef` | 经验选择和分阶段复测 |
| MCP | `2c10bdcc` | 控制器与租约联调，合成证据编号与私有尝试编号分离，运行源码未变 |
| 调度树 | `07b68486` | 增加重新启动时保留截止时间的回归，运行源码未变 |

用同名的 `entry` 演练副本，按诊断版步骤安装依赖并设置
`MYINFRA_AGENT_TOOLS_PROFILE=continuous-20261214`。运行上节边界、拒绝和断联测试。
运行和演练副本各自使用新的私有父目录，分别核对清单。服务启动仍要求独立的站点授权。
版本同步不授予真实模型调用、计费结算、设备执行或正式终审权限。
