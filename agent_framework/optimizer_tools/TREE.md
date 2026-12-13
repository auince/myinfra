# 树形优化的共用 MCP 入口

`optimization-tree-v1` 使用原来的 stdio 协议、错误信封和任务身份。API Agent 和原生 Codex 都从 `tools/list` 发现参数。所有变更通过同一个 `agent_framework.optimization_tree` 实例或重开同一持久化树的绑定执行。服务不创建队列、不执行变更、不调用模型。

## 持续模式 continuous-v1

正式持续模式只由项目指定的受信控制端通过内部 API Agent 启动。工具服务不启动任务、不分配设备、不加载凭据。开发与复验使用独立目录和无业务含义的离线合成输入，勿连接运行中的树或覆盖其代码。下方的旧版会话和示例不能用来启动持续模式。

宿主先核验专用通道对端确为当前任务的内部 API 控制器。用调度核心的 `Continuous(api_actor_id=api_id)` 创建树，同参重开。根任务由宿主执行器经同一树封存，不预填分数。宿主与控制器分别保留原账本，不将 MCP 管理通道透传给模型。

```python
from agent_framework.optimizer_tools.__main__ import serve
from agent_framework.optimizer_tools.tree import TreeGrant

async def serve_controller(path, identity, tree, api_id, reader=None):
    bound = tree.bind(actor_id=api_id, scopes={"read", "propose", "analyze"})
    grant = TreeGrant(**identity, tree_id=bound.tree_id, bound=bound,
                      api_actor_id=api_id, source_reader=reader)
    try:
        await serve(path, tree_grant=grant)
    finally:
        grant.revoke()
```

这里的 identity 只有 task_id、run_id、attempt_id 和独占的绝对 state_dir。Python 宿主也可直接传给 `Service(path, tree_grant=grant)`。首次启动用新目录，后续沿用，禁止与旧式服务或执行器复用。树 ID 和持续模式写入尝试绑定。降级重开、换树、跨尝试均拒绝。运营撤权先通过独立控制绑定停树，再撤销各会话授权，核对已发请求。撤销单个通道不会撤销已经提交的事务。

- 五项工具名和外层版本保留。授权时共发现 26 项。以 `task_status` 的 capabilities 判断权限，`tree_status.loop.version` 必须为 continuous-v1。持续树不装载普通后端，即使配置列出，也无法直接写源码、运行构建、测量、比较或恢复旧回执。
- API 配置列出 task_status、tree_status、tree_propose、tree_claim_analysis、tree_submit_analysis。三项写入须同时列出，且 bound.continuous、bound.api_authorized 均为真，宿主 api_actor_id 与绑定主体相同，启动和实时均具备 propose 和 analyze。没有任何客户端参数、caller 标签、配置标记或 SDK 名称能获得这些权限。
- 原生客户端和监控用另一主体和 read，仅授 task_status、tree_status，不传 api_actor_id。仅可轮询公开状态、原因、余量、未决计数和事件，不能取领取上下文。运维另授 control，API 不授 tree_control。对账由宿主处理。
- 控制器使用 tree_claim_analysis 领取 planning 或 analysis。空领看 loop.phase、retry_at 和 snapshot_cursor，下一次使用新 request_id。规划按获准父版回传 planning_id、context_digest、outcome 和 proposals。分析保留 analysis_id、node_id、result_digest 与 analysis。两者的已知空响应、格式错误和暂时失败分别用 empty、invalid、temporary 及空 proposals，失败分析省略 analysis。未确认传输保留原领取供对账。
- 首次非空领取仅预留一次传输。确认前次已返回且确需再传时，控制器用新 request_id、原 continue_id（planning_id 或 analysis_id）和从 2 连续递增的 call_index 调 tree_claim_analysis。核对原树、主体、父版、期限和序号，只有 claim 为 null 且 continuation.granted 为 true 才可发送。额度拒绝后不得发送或结算。最终提交回填末次有效序号，单次省略。重放使用原工具、原请求号和原参数，由调度核心检查幂等、过期、冲突和停止。重放不提供新的传输权。控制器持久关联每次模型请求和 MCP 请求。
- 可选 source_read、source_list 还须列入白名单、配置 repos，且显式注入同任务 reader。控制器在原参数中添加 continue_id 与 revision_id，模型不填写这两个字段。宿主的 `reader.call(name, args)` 须在读取前后核验本地授权及 `tree.authorize_source(task_id=..., tree_id=..., actor_id=..., continue_id=..., revision_id=..., repo_id=...)`，限定父版与安全文件。仅在转交指定源码后端前移除 continue_id。返回 v1 信封，成功 data 要附 continue_id、repo_id、revision_id 及 content 或 entries。服务逐项复核，撤权、同父不同领取、缺失或错配均不返回正文。没有此映射时禁止读取。

在受信控制进程内，先核对 `service.problem is None`、`service.tree` 已绑定且其 continuous 为真。每项操作可用 `service.reason(name) is None` 检查。通过 task_status 核对三项身份和授权，通过 tree_status 核对树 ID、loop、未决计数和快照游标。只有已授权控制程序可以据此执行下一步。监控使用宿主输出的脱敏快照。不要为了诊断而另启进程访问运行中的目录。

### 离线复验

在隔离副本的根目录、安装本模块依赖后执行。真实宿主和运行副本均不加载测试入口。

```sh
python -B -m unittest discover -s tests -p 'test_optimizer_tools_loop*.py' -v
```

- 独立模块用固定向量验证官方 MCP 客户端和独立 JSON-RPC 客户端。两者都使用真实 stdio。
- 另组合持续版 optimization_tree 和 source_revisions 时，LoopCore 使用真实调度、重开、Git 和同一临时数据库。合成根和两个失败兄弟只用测试回调。检查额度不足、并发领取、原号重放、同父各自核权和读取中停树。缺模块时跳过。
- 若同一隔离副本还含 agents/api-optimizer 和按锁安装的离线依赖，可为上述测试命令单独设置 `MYINFRA_LOOP_TEST_NODE` 为已核验的 Node 24 绝对路径，启用 ControllerLoopback。它只运行 test/loop-loopback.js 和脚本传输。核对两次队列耗尽后的补充、同一领取中读取后续调以及三种丢回执恢复。合成目标与脚本回答使用独立字符串，避免把原始任务目标回显给控制器。

这些测试未调用真实模型、设备、站点执行器或终审，不代表正式结果或上线许可。

## 旧版独立会话的受信宿主

宿主负责创建或重开唯一的树，单独管理 `Runtime(tree, execute=..., lease=..., analyze=None)` 和资源。外部 Agent 领取分析时关闭核心内置分析回调。Agent 无权设置执行器、资源、租约、状态目录、工作量、角色、预算、分数或证据。使用已安装的调度核心和本模块 [requirements.txt](requirements.txt)，让可信启动器调用下列函数。启动器、服务解释器、私有配置与树数据库均放在会话文件权限之外。

```python
from agent_framework.optimizer_tools.__main__ import serve
from agent_framework.optimizer_tools.tree import TreeGrant

async def run_session(config_path, identity, tree, actor_id):
    # identity 由宿主锁定，含 task_id、run_id、attempt_id 和绝对 state_dir。
    bound = tree.bind(actor_id=actor_id, scopes={"read", "propose", "analyze"})
    grant = TreeGrant(**identity, tree_id=bound.tree_id, bound=bound)
    try:
        await serve(config_path, tree_grant=grant)
    finally:
        grant.revoke()
```

- 也可使用 `make_server(Service(config_path, tree_grant=grant))`。若需要其他原有能力，仍须分别授权 `runtime_grant` 和 `adapters`。不会继承节点执行权限。不要给分析者共享可写源码树。
- 可信配置的 `allow_tools` 可仅列 `task_status`、`tree_status`、`tree_propose`、`tree_claim_analysis`、`tree_submit_analysis`。运维需要停止或恢复时，另在独立会话中列 `tree_control` 并授 `control`。只读监控只授 `read` 与 `tree_status`。不要把主体或授权放入 JSON。每次尝试固定树 ID，每个授权主体使用稳定、独立的 actor_id，重连沿用，切换任务或主体须重新绑定。
- 缺核心、缺有效宿主授权或配置未列出任何获准树操作时，仍发现原 21 项。仅提供 JSON、直接运行原命令行均无法开启扩展。有有效授权时发现 26 项。以 `task_status.data.capabilities[name].available` 核实各项，服务取白名单、启动及当前授权的交集。撤销宿主授权后拒绝继续访问，已在核心提交的工作交由宿主核对，不能假定取消请求等于撤销执行。
- 两端均将原 [Codex](examples/codex.toml) 或 [Pi](examples/pi-mcp.json) 会话样例中的 `-m agent_framework.optimizer_tools --config ...` 换成宿主提供的**固定入口**。例如两端同用 `["-EsB", "-m", "operator_session"]` 作为已安装的受信 Python 解释器参数，`operator_session` 由部署方实现上述绑定。不要把示例模块名当作本库随附启动器。其余环境白名单、只读沙箱、禁用 shell、空会话目录等限制照旧，禁止修改全局配置。

## 旧版独立原生会话

可将以下任务说明放入一次性会话。使用服务发现的工具名，原生客户端可能添加服务器前缀。

> 先读 task_status 和 tree_status。针对当前目标，从获准父版本一次提出多个可分别验证的优化点，说明假设、改动、预期、风险和验证计划。按事件游标查询进展。一次领取一个已封存结果，立即分析，无需等所有兄弟点。仅引用本点的证据，区别已验证事实、风险与下一步建议。将分析和后续提案一起提交，下一批使用领取上下文指定的父版。无可行方向时只提交分析。缺权限、证据不符或领取失效时停止该操作并重新核对，不伪造通过或绕过入口。

[会话样例](examples/tree-session.json) 给出五个请求体，均为非正式演练占位值，不应直接重放为真实凭据。按下面的时序使用。

| 操作 | 作用域 | 调用与核对 |
| --- | --- | --- |
| tree_status | read | 无 request_id。首次传空对象，后续传上次返回的 cursor 和 0 到 5000 的 wait_ms。可按 node_id 筛选。每页最多 100 条事件。snapshot_cursor 标记本页节点快照边界，has_more 表示尚有后页。跨页只拼事件，保留同一次的节点。核对版本、task_id 和 tree_id。 |
| tree_propose | propose | 由状态取父 node_id 和 revision_id，提交 1 至 16 项。change 仅允许仓库相对路径的 Git 补丁或宿主枚举配置。逐项看 queued、duplicate、rejected 和原因，不能把整批成功当作全部入队。 |
| tree_claim_analysis | analyze | 返回 claim 或 null。空领后继续观察事件，下次领取用新 ID。非空时按 tree_id、node_id、analysis_id 隔离会话。只使用 context 中的目标、规则、结果、版本、路径摘要与引用，勿附其他分支的原始对话。 |
| tree_submit_analysis | analyze | 原样带回 analysis_id、node_id、result_digest。只引用 context.result.evidence_ids 的子集。有证据时至少引用一个。后续提案还需 propose 和 tree_propose，每一项使用 context.parent_node_id、context.parent_revision_id，失败时可能回到可用祖先。decision 仅建议，stop 要求空 proposals，不触发全树停机或终审。 |
| tree_control | control | 仅经独立授权传 stop 或 resume。恢复不重置预算。执行或费用未知时由宿主对账。 |

树请求的重试始终向原工具传同一 request_id 和完全相同参数，交给核心按 actor 复查幂等与有效期。不要用旧 request_status 恢复树回执。服务只把调用名、时间、请求标识摘要和错误码写入尝试审计，不存分支上下文或领取内容。运行进展和领取状态均以核心为准。收到 stale_lease、stale_revision、stopped 或 invalid_evidence 后不得沿用原领取继续写。未授权返回 unavailable。未知异常只返回 backend_error。

独立复验可运行 `python -B -m unittest discover -s tests -p 'test_optimizer_tools_tree*.py' -v`。协议边界测试使用测试目录内的固定合成回执、官方 Python MCP 客户端和独立 JSON-RPC 客户端。不能据此判定真实调度、模型、设备或终审通过。
