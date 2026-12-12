# 树形优化的共用 MCP 入口

`optimization-tree-v1` 使用原来的 stdio 协议、错误信封和任务身份。API Agent 和原生 Codex 都从 `tools/list` 发现参数。所有变更通过同一个 `agent_framework.optimization_tree` 实例或重开同一持久化树的绑定执行。服务不创建队列、不执行变更、不调用模型。

## 受信宿主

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

## 原生会话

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
