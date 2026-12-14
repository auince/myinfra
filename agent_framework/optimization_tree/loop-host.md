# continuous-v1 兼容增量 · 树内基线、宿主授权与监控

以下仅新持续模式适用，优先于初稿。旧树不变。保留五工具与原版号。宿主构造演示只示意绑定，不运行任何真实任务。

```python
from agent_framework.optimization_tree import Tree, Continuous, Budget, Runtime, ROOT_NODE_ID
# 宿主先为 #43 根工作区分配可信 ID，锁定源码并取得 root_revision_id，尚未测量。
tree = Tree(db_path, task_id=task_id, tree_id=tree_id, root_revision_id=root_revision_id,
            root_run_id=root_run_id, root_attempt_id=root_attempt_id,  # 两个均可省略让核心生成
            goal=goal, rules=rules, workload=workload, acceptance=acceptance, policy_version=policy_version,
            budget=Budget(nodes=4,depth=3,parallel=2,analyses=2,wall_seconds=120,gpu_seconds=300,model_calls=16),
            resources=(("cpu1",),("cpu2",)), run_seconds=30, analysis_seconds=30,
            continuous=Continuous(api_actor_id=api_id), repos=repos, configs=configs)
runtime = Runtime(tree, execute=execute, lease=lease, analyze=None)
runtime.start()
# 仅在受信身份下启动 API 控制器。可在根已 succeeded 后启动，根完成前的领取均为空。
```

- Tree 新关键字 baseline_score=None（持续树省略或 None，拒绝任何预置分数，旧树仍必须有原分数），root_run_id=None、root_attempt_id=None（各为可选 ID，用于首次根派发，重开原参）。先在同树建真实根 node_id="root"，revision_id 为锁定根版，初始 execution_state=queued、score=null、analysis_state=none、adoption=baseline。根尚未合格时 best_node_id 仅指根身份，不可用作已测分数。root 也有 queued、started、sealed，使用同一 Runtime 真实整组租约，扣总墙钟、并发和卡时，不扣子节点数、深度或模型预算，不产生分析。
- execute(job,cancelled) 以 job["node_id"] == ROOT_NODE_ID 判根。根 job 有同样的 version、task_id、tree_id、node_id、run_id、attempt_id、resources、expires_at，parent_node_id、parent_revision_id、proposal、origin 均为 None，另有 revision_id 和 evidence_id 作为执行前锁定版本和该次证据关联号。须先核实站点隔离和租约，独立验证真实输出并将证据与此号绑定。成功返回原 {status:"succeeded",revision_id:job["revision_id"],score:受信正值,evidence_ids:[job["evidence_id"]],summary:公开摘要,gpu_seconds:实际总卡秒}，可含额外真实证据号。失败交原 failed 格式，revision_id、score 为 null，根保留锁定源码版本。根明确失败则 exhausted / baseline_failed，拒绝规划；失联、错证、异常仅 reconcile，不得偷跑。重启不补挂、不重复执行。仅确认未启动才可 reconcile(id,None)，重试换 attempt_id 和 evidence_id，保留 run_id。根若等待、执行或已到终态，loop.round 最低 1 供兼容，首次 planning_pending 才表示真有机会。
- 非根 job 新增 origin={kind,actor_id,continue_id,claim_request_id,submit_request_id,call_index,continuation_request_ids}，kind=planning|analysis。tree.node_origin(node_id) 供受信宿主重开查询同一持久关联，根返回 None。continue_id 即 planning_id 或 analysis_id，claim_request_id 与 submit_request_id 为 MCP 号，continuation_request_ids 为逐次增订 MCP 号，API 自有记录一一对应实际模型请求。宿主对账补记且无提交 MCP 回执时 submit_request_id 为 None。此关联不进 tree_status。
- 仅宿主可读 tree.authorize_source(*, task_id, tree_id, actor_id, continue_id, revision_id, repo_id, parent_node_id=None) -> {task_id,tree_id,actor_id,continue_id,kind,expires_at,call_index,parent_node_id,parent_revision_id,repo_id}。核对绑定、白名单、领取仍有效且未撤销和可用父版；不传 parent_node_id 时按该领取范围内 revision_id 唯一匹配，多义拒绝。reader.call(name,args) 按 mcp-loop.md 取 args 的 continue_id、revision_id、repo_id，其他身份只从宿主获取。宿主读前、交回前都核实本地授权与此接口，转交源码前剔除 continue_id。成功回执显式给 continue_id、revision_id、repo_id 及原 content 或 entries。错主体/任务/仓库 unavailable，过期或待对账 stale_lease，错父版 stale_revision，已停 stopped。撤权先停树再撤服务授权，宿主独立检查连接是否已撤，不能仅凭同版放行。

## 状态增量

持续树的 tree_status.loop 在原五字段基础上总有两个非负整数 unresolved_runs 和 unresolved_model_calls。前者计未知执行尝试（含根），后者计仍未决的模型请求（每份规划或分析最多末次一笔）。普通在途不算 unknown。已停且两类未决示例为 {"state":"stopped","loop":{"version":"continuous-v1","phase":"reconcile","reason":"unknown","round":1,"retry_at":null,"unresolved_runs":1,"unresolved_model_calls":1}}。停树且未决清零仍为 stopped，phase 与 reason 恢复 stopped。新 reason 仅 baseline_failed。根等待及执行用 working，退避只约束相应工作，其他可运行兄弟继续。已知暂时失败后重领分析可出现 analysis_backoff 和 pending，续订可出现 continued 或 continuation_denied。规划事件的四个节点/运行关联仍为 null。

状态与事件在同一 SQLite 事务读写。预留、增订、结算、退款、停止、核对和退避唤醒改变任何公开状态（含余额）均推进 snapshot_cursor；原幂等重放不推进。同一游标仅 wall_seconds 可衰减。验证可在每步取未筛选 tree_status，先记 snapshot_cursor，随后比较新值，另在冻结账本上多读两次去掉 wall_seconds 和分页差异比对。新字段不含任何私有 ID 或内容。
