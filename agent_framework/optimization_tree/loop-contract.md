# optimization-tree-v1 的持续模式扩展 continuous-v1

基础工具与 ID、时间、错误、提案和摘要格式见上级 tree-contract.md。version 仍为 optimization-tree-v1。旧树不改输入输出、数据库指纹和收束逻辑。五工具复用 bound.call(tool_name, arguments)，不加工具。loop-examples.json 为无业务含义的传输向量，所有 ID 和摘要均须按实际回执替换。

## Python 宿主

Tree 原签名末尾加两个可选关键字 continuous=None, target_score=None。显式开通时导入 from agent_framework.optimization_tree import Continuous，传 continuous=Continuous(api_actor_id="api1", backoff_seconds=1.0)，backoff_seconds 默认为 1.0，正数。target_score 可选，正数，与原宿主可信可比分数同尺度。原 Budget.model_calls 现在包括首次规划、补充规划、分析，每次领取预留一次，API 须按此约束实际请求，还需独立执行 token/工具/其他预算。重开必须同文件同参数。Runtime(tree, execute=..., lease=..., analyze=None) 只负责执行，持续模式禁止非空 analyze，禁止直接提交。

宿主只给指定 API 主体 tree.bind(actor_id="api1", scopes={"read","propose","analyze"})，由宿主核验 API 身份与资格，不从客户端读授权。bound.continuous 和 bound.api_authorized 为只读 bool，前者表示此树使用新模式，后者表示持续树且 actor 精确匹配固定 API。其他主体可授 read 或单独运维 control。持续模式领取、规划和分析写回都须指定 API 且同时具备 analyze、propose。工具层还须核实宿主真实 API 授权，模型只能产出提案内容或分析，不能提供 ID、主体、权限、租约或结算类型。tree_control 的 stop/resume 仍供运维，撤权时先 stop 并撤销服务授权。禁止实际优化，测试只用隔离替身。

## 接口差异

1. tree_status 原入参。持续模式多一个 loop={version:"continuous-v1",phase,reason,round,retry_at}。round 从 1 开始，对应规划机会序号。phase 是 planning_pending、planning_claimed、backoff、working、reconcile、stopped、completed、exhausted 之一。retry_at 为 Unix 秒或 null。reason 为 null 或 initial、drained、empty、invalid、temporary、rejected、duplicate、unknown、stopped、target、node_limit、model_limit、gpu_limit、wall_limit。state 仍是原枚举。事件增加 planning_pending、planning_claimed、planning_submitted、planning_backoff、planning_unknown，规划事件 node_id/parent_node_id/run_id/attempt_id 均 null。无新工作按 snapshot_cursor 有界等，退避至少等到 retry_at；reconcile 切勿重调旧请求的模型。
2. tree_claim_analysis 仍只收 {request_id}，持续模式先领已封存分析，否则只在空树或整树耗尽时原子领规划。data.claim 为 null、原分析结构加 kind:"analysis"、或 {kind:"planning",planning_id,round,context_digest,expires_at,context}。初次也必须领取。规划 context={goal,rules,workload,acceptance,policy_version,budget,root,best,parents,history,feedback}，root/best 同旧节点摘要，parents 为允许父节点摘要数组（有深度余额的成功节点，含根）。history 为最近至多 32 个公开尝试的 {node_id,parent_node_id,parent_revision_id,proposal_id,change_digest,execution_state}，feedback 为最近至多 32 项 {proposal_id,status,reason,change_digest}，无逐项信息时用 []。change_digest 是变更对象的规范 SHA256，禁止提供配置或补丁原文。context_digest 是 [identity,planning_id,round,context] 规范 SHA256，identity={version,task_id,tree_id}，算法同原 result_digest。由客户端原样回传，注意跨语言数字精度。
3. tree_propose 持续模式必须传 {request_id,planning_id,context_digest,parent_node_id,parent_revision_id,outcome,proposals}，父版由 API 从 claim.context.parents 中选同一组的一个，默认可选根。outcome="proposed" 时 proposals 是原七键列表 1..16。已知空响应、格式错误、可确认的暂时不可用分别用 "empty"、"invalid"、"temporary"，必须传 proposals=[] 和有效父版。返回 {planning_id,round,items}，items 同旧。新机会需要新 ID。每次已知响应或错误核销一次，全拒绝、全重复、空批或已归因失败指数退避后继续，不可手动发起无领取提案。计费未知时禁止提交已知结果，保留领取并交宿主对账。
4. tree_submit_analysis 正常输入输出不变，仍校验原 result_digest。分析 decision=stop 只结束该分支。有确定的空响应/错误时允许替代形式 {request_id,analysis_id,node_id,result_digest,outcome,proposals:[]}，outcome 为 empty|invalid|temporary，省略 analysis；返回同原，核销一次并退避后重领分析。未决计费同上。tree_control 不改。以上 data 均含原 version/task_id/tree_id。API 需持久关联 planning_id 或 analysis_id 与对应模型请求号及 MCP 请求号，服务不可代写。
5. 空领无副作用，新意图新 request_id。同 actor 同意图重放，不重付不重复入队，过期领取 stale_lease，变更参数 conflict，未授权或直接绕过 unavailable。停树后不接受晚到回填。未决 tree.unresolved() 增加 kind="planning"，payload 为 claim。宿主 tree.reconcile(id, None) 仅限确认未请求且未计费。已计费无结果传 {"charged":true}。已核对的规划结果传 {parent_node_id,parent_revision_id,outcome,proposals}。不向模型暴露对账。规划与分析使用同一 analysis_seconds 租期。停止、未知、目标或限额不得重新建树刷新预算。

冷启动与最后一个有效回执在同一事务内持久化唯一规划机会。无占卡、无伪节点。到达可信目标时收束，已在途的未知工作仍须对账。耗尽模型/墙钟/节点/资源时按实际状态收束，当前已获授权的组不因一次分支失败提前停树。宿主需给足预算覆盖规划和分析。
