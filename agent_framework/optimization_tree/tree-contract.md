# optimization-tree-v1

所有工具传普通 JSON 对象，以下为 MCP 外层回执的 data。见 tree-examples.json。Python 从 agent_framework.optimization_tree 导入 Tree, Budget, Runtime, TreeError。唯一入口为 bound.call(tool_name, arguments) -> dict，异常 TreeError.code。宿主用 tree.bind(actor_id="session1", scopes={"read","propose","analyze","control"}) 构造 bound，属性 task_id, tree_id, actor_id, scopes。只授需要的子集，每次请求重新核对宿主授权。任务/树由该实例固定。外层不要缓存树请求、持尝试锁等待或传额外字段。禁止模型指定任务、角色、设备、路径、命令、预算、成绩或创建证据。读权限对应全树公开摘要，分析另有本点内容。

每个返回均含 version="optimization-tree-v1", task_id, tree_id。ID 同 #34，^[a-zA-Z0-9][a-zA-Z0-9._:@-]{0,159}$，时间为 Unix 秒数，游标为非负整数。除了 status，均需 request_id，每个新意图（含每次空领后重试）用新 ID。同 actor 同 ID 同参数重放，跨操作或改参 conflict，过期领取不重发。错误码 invalid_arguments, unavailable, conflict, stale_revision, invalid_evidence, not_found, stale_lease, stopped, busy。未说明的键禁止。

* tree_status(read) 输入可选 node_id, cursor（默认 0，独占下界）, wait_ms（0..5000，默认 0）。返回 root_node_id, best_node_id, state, budget, nodes, events, cursor。nodes 为当前完整摘要（可筛 node_id），events 最多 100 条，cursor 为已读末位。等待到变化或超时，不复用旧回执。
* tree_propose(propose) 输入 request_id, parent_node_id, parent_revision_id, proposals（1..16）。输出 items，每项 {proposal_id,node_id,status,reason}，status=queued|duplicate|rejected，拒绝时 node_id=null，reason 为原因码，正常为 null。每项提案必填 proposal_id, hypothesis, change, expected, risk, validation, priority；文本均非空且至多 2048 字符，priority 整数 0..100（大者先）。change 两式 {"kind":"patch","repo_id":ID,"patch":"Git unified diff"}（至多 262144 字符，沿用 source_apply 的相对路径策略），或 {"kind":"config","key":ID,"value":标量}（字符串/整数/布尔，宿主枚举授权）。模型无执行授权。提案 ID 全树唯一，同父版同改动去重。
* tree_claim_analysis(analyze) 仅 request_id。返回 claim=null 或 claim={analysis_id,node_id,result_digest,expires_at,context}。result_digest 为 SHA256 小写十六进制。context={goal,rules,workload,acceptance,policy_version,budget,root,best,path,node,proposal,result,parent_node_id,parent_revision_id}。前三个及 acceptance 为宿主公开字符串，policy_version 为 ID，path 是根到当前（含）摘要数组，root/best/node 为摘要，proposal 为本点原提案，result={status,revision_id,score,evidence_ids,summary} 为宿主已核验公开汇总。parent_* 是允许继续的起点（成功为当前，失败为最近可用祖先）。分支会话按 tree_id/node_id/analysis_id 隔离，宿主/客户端按需另取授权回执。不可把现有全局对话传给模型。
* tree_submit_analysis(analyze，有后续另需 propose) 输入 request_id, analysis_id, node_id, result_digest, analysis={findings,evidence_ids,decision,next_steps}, proposals（0..16）。findings/next_steps 为非空文本 ≤2048，decision=explore|stop|diagnose，只有建议含义，stop 时 proposals 必须为空。evidence_ids 为本结果 ID 子集，至多 32 个互异，有证据时至少引用一个。每个新提案除上列七键再必填 parent_node_id,parent_revision_id，必须匹配 context.parent_*。输出 analysis_id,node_id,items，同 propose。提交与入队原子。
* tree_control(control) 输入 request_id, action=stop|resume，返回 state。停止冻结队列、撤销在途写权，未决费用或外部执行须由宿主对账，恢复不重置预算。state=running|stopped|completed|exhausted。只有 running 允许继续写。completed 与 exhausted 终态。

节点摘要字段 node_id,parent_node_id,parent_revision_id,source_node_id,revision_id,proposal_id,hypothesis,depth,priority,run_id,attempt_id,execution_state,analysis_state,adoption,score,gain_vs_root,gain_vs_parent,analysis,created_at,updated_at。无值用 null。execution_state=queued|running|unknown|succeeded|failed|cancelled，analysis_state=none|pending|claimed|unknown|submitted|skipped。adoption=baseline|trial，无正式采纳。analysis 为提交对象或 null。事件 {cursor,kind,at,task_id,tree_id,node_id,parent_node_id,run_id,attempt_id}。主要 kind 为 created,queued,started,sealed,claimed,submitted,stopped,resumed,unknown,completed,exhausted。budget 是余额 {nodes,depth,parallel,analyses,wall_seconds,gpu_seconds,model_calls}，depth 是深度上限，parallel 和 analyses 是空闲并发槽。score 为宿主可比的正值，越大越好，gain 为比值减一。

宿主创建或同参重开单任务私有 SQLite 文件
```python
tree = Tree(db_path, task_id="task", tree_id="tree", root_revision_id="r0",
            baseline_score=100, goal="...", rules="...", workload="...", acceptance="...",
            policy_version="p1", repos=("torch",), configs={"tile":[16,32,64]},
            budget=Budget(nodes=8, depth=3, parallel=2, analyses=2, wall_seconds=600,
                          gpu_seconds=300, model_calls=8),
            resources=(("slot1",),("slot2",)), run_seconds=30, analysis_seconds=60)
bound = tree.bind(actor_id="session1", scopes={"read","propose","analyze","control"})
runtime = Runtime(tree, execute=execute, lease=lease, analyze=None)
runtime.start()
# 用 bound.call 调用五工具。analyze=None 时外部 API/MCP 自行领取。
runtime.stop()  # 停本宿主派发、通知回调取消并等待退出；业务停树另调 tree_control
```
资源每组为一份完整可独占设备 ID 元组，真实环境必须来自受信授权站点。lease(job) 必须返回上下文管理器，非阻塞取得整组真实共享租约时 yield True，忙则 False。execute(job,cancelled) 和可选 analyze(claim,cancelled) 为阻塞函数，分别在独立工作线程执行，cancelled() 可轮询，须遵守 expires_at，结束前确认子作业已退出。job 字典含 task_id,tree_id,node_id,parent_node_id,parent_revision_id,run_id,attempt_id,proposal,resources,expires_at。宿主按 parent_revision_id 派生隔离版本，负责权限、构建、全组测量、验证和 evidence 归属，返回 {status:"succeeded"|"failed",revision_id:ID|null,score:正数|null,evidence_ids:[ID],summary:公开非空字符串,gpu_seconds:非负数}。失败时 revision_id 和 score 为 null。成功须有证据。analyze 返回 {analysis,proposals}，自动补齐领取标识并提交。独立外部分析与内置回调二选一。一次领取预留一次模型调用，外部客户端另行约束模型 token 与初次规划。无法确认执行或计费结果时冻结该项，宿主 tree.unresolved() 列出，tree.reconcile(attempt_or_analysis_id, outcome) 提交核对后的上述返回，确认未执行/未计费才传 None。不要把对账暴露为模型工具。
