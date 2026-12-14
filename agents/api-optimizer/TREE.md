# API 树模式

## 分支分析并发

持续模式和单批模式都可设置 `tree.analysis_concurrency`，取 1 至 200 的整数，省略时默认为 2。该值限制一个控制器在同一棵树上同时处理的模型会话数。设置为 200 时，如果宿主仅提供 2 个分析槽，即使已有 20 个待分析节点，最多也只能同时分析 2 个。

控制器逐个领取可用节点，共享全树模型调用、工具调用、令牌和墙钟预算。持续模式下，每次追加模型调用仍需宿主确认。GPU 实验并发由宿主的 `parallel`、资源组和租约决定。多个控制器共享同一 API 配额时，各自的上限独立生效，需另行分配总配额。

## 持续模式 continuous-v1

由受信宿主在同一持久树上启动一次，使用 `node cli.js run --continuous --state STATE --task TASK --api-config PROVIDER`。重开把 run 换成 resume，沿用相同的任务、授权、路由、版本和状态目录。仅使用项目显式 Responses 路由，关闭存储，禁止隐式回退、覆盖模型或降级到单批。任务在下文旧格式的 tree 中增加 `"continuous": true`，授权仓库或配置枚举由宿主限定。旧入口独立保留。测试脚本不能用来启动实际任务。

1. 服务负责核验 API 主体与权限。在同一树内等待根封存，失败或未决时不发模型请求。控制器只在服务给出规划或分析机会时调用 `tree_claim_analysis`。初次和后续规划均需取得唯一有效领取。空领不调模型。控制器不会把分支 stop、无收益或拒绝当作整树结束。已知空回答、无效输出、限流分别按 empty、invalid、temporary 核销，按宿主退避。只有目标、硬限、停止或无法安全继续时才退出。
2. 每个领取独立开 Pi 会话。规划仅提供授权父版、去重摘要和公开拒因。多父版时由模型以 `parent_index` 选择本次授权数组的零起下标，首次读取后不可切换。分析取领取指定的父版和证据。模型不能填写提案号、主体、领取号、租约或结算状态。控制器为源码读取附加领取号及固定版本，校验仓库、版本、领取号和重新读取的摘要。补丁只能涉及已读文件。
3. 首次领取只预留第一笔。已知上笔返回后若需再调模型，控制器在同一领取上用 `continue_id` 和连续的 `call_index` 增订，只有明确获准并重新核权才传输。最终结算回传原摘要和末次序号。工具与模型分别计量，跨分支共享上限。持续模式下 rounds 和 no_gain 仅保留输入兼容。请按总墙钟、轮询、读权检查和增订安排工具预算，宿主租期需覆盖整份领取。
4. `tree.loop` 为服务阶段、退避和未决数。`rounds` 区分规划与分析，关联领取、各次预留、实际模型请求、提交及逐项结果。规划不占实验节点。控制器不对未知传输重付，宿主须独立对账。无运维授权时 stop 只停止本地，宿主需另行冻结树。请勿覆盖运行中的版本和账本。

专项使用 `node --test test/loop-tree.test.js` 和 `node --test --test-name-pattern="continuous CLI" test/cli.test.js`。后者使用真实 CLI、Pi 和回环 HTTPS 脚本端点，核验实际请求与非根父版绑定。测试 stdio 服务只模拟协议回执。合成宿主联调用 `node test/loop-loopback.js < input.json`，输入含 task、stateDir、mode，选填 read（单一合成文件的 repo_id 和 path）。顶层 drop 可指定 continuation、tree_propose 或 tree_submit_analysis 模拟丢失第一次成功回执，恢复时去掉 drop。输出包含脱敏报告及脚本模型的时间和摘要。该脚本只供四种合成标记的测试环境使用。

### 受限读取与已结首轮的恢复

在持续模式，`source_read` 的同版正文无法通过安全检查时，只向下一次模型请求提供固定错误 `{"ok":false,"error":{"code":"unsafe_source"}}`。它保留调用配对，不含正文、命中细节或可用于修改的读取凭据。读取动作先落盘，授权回执、父节点、修订、仓库、相对路径、调用及内容摘要另行绑定。重开时拒读仍为拒读，旧证据必须重新核对；同路径其他修订不能授权补丁。已拒读的文件只有另一次同版授权读取成功后才能修改。每次模型续调仍须取得新预约。

旧控制器在首次规划收到响应后遇到受限正文，可能在 `pending/unsafe_source` 留下一次已消耗且尚未结算的领取。仅在原宿主独占、已授权、领取过期、原号确认已耗且无可用结果、核心已完成该号单次核销、无其他在途或候选的情况下，才允许可信宿主使用原任务、签名和树运行兼容恢复。该逻辑不核销模型账、不触发退款、不复用旧传输。未过期、存在可恢复意图、未知写、无凭据或不一致均不得放行。

授权域的只读检查使用 `node src/received-recovery.js STATE`，标准输入严格三键 `version=api-received-recovery-v1`、`disposition=charged`、`checkpoint_sha256`（原检查点完整字节含换行的 SHA-256）。输出仅 `eligible` 布尔值。真实恢复由受信宿主在第一次空参 `task_status` 成功回包内一次性注入 `data.received_recovery`，仅当审批、原始字节、原签名、任务身份和同树状态均匹配时，控制器才原子归档。校验前不改检查点，不先重置停止信号。普通任务、模型输入或自行填写三键不能提供权限。

若归档后中断，使用 `node src/received-recovery.js STATE --archived`，输入 `version=api-received-archive-v1`、`planning_id`、`checkpoint_sha256`、`signature`（原任务签名）。输出 `archived` 和 `before_claim`。两项均为真且宿主重新确认原账、原权限及没有新领取时，才可在这一窗口重入原 `resume`，不再颁发凭据。新领取意图落盘后须核对新的在途记录。任何异常按不具备资格处理。不得将私有绑定和检查点公开。专项测试用 `node --test --test-name-pattern=unsafe_source test/loop-tree.test.js`。

### 私有提案计划

持续模式可在同一次模型回复的每条提案内附 `plan`。模型独立选择 `stage`、`change`、`purpose` 三项精确展示词，分别表示环节、拟改动和目的。词表见 [proposal-plan.js](src/proposal-plan.js)。仅用于描述计划，不限制实际提案。三项必须来自同条提案，不拼接、不提取其他正文。词表放不下时省略说明接口，避免挤掉分支上下文。缺失、越界或含额外字段时不留说明。模型响应中的说明先从参数剥离，不进入 Pi 执行动作、MCP、普通报告或后续模型输入，不另发模型请求。

仅获授权的本地宿主可运行 `node cli.js proposal-plan --state STATE < binding.json` 或调用 `readProposalPlan(stateDir, binding)`。读取不写状态。绑定精确包含以下字段。

- 原任务的 `task_id`、`task_run_id`、`task_attempt_id` 和 `tree_id`。后两个任务编号取 API 任务的 run_id 和 attempt_id，不能用节点的执行编号代替。
- 同一树的真实节点 `node_id`、`proposal_id`、`parent_node_id`、`parent_revision_id`。
- 该节点原始领取的 `kind`、`continue_id`、`claim_request_id`、`submit_request_id`、`call_index`、`continuation_request_ids`。首调索引 1，续订数组为空。原主体、读权和当前快照由宿主独立核实。

校验回执逐项位置与提案号后，只登记 `queued`。丢回执先用原号和原参数重开核实。缺失、错绑、旧记录或非唯一节点返回 JSON null。有效返回仅有 `version=api-proposal-plan-v1`、`phase=planned`、`binding_sha256`、`plan`。摘要取绑定按键排序、紧凑 UTF-8 JSON 的 SHA-256。说明保留在本次尝试的私有检查点，丢弃意图时清除未提交说明。换任务或失权立即停读并清除派生缓存。该接口不提供公开权限、实装证明、测量成绩或验收结论，公开筛选须另行独立批准。

专项复跑用 `node --test --test-name-pattern="proposal plan" test/cli.test.js test/loop-tree.test.js`，只用合成回环。

## 旧单批入口

沿用 [#20 的任务与显式路由](README.md)，在原任务顶层增加以下字段。每次尝试独占一个状态目录，不能与单线或其他任务混用。

```json
{
  "tree": {
    "tree_id": "tree1",
    "acceptance": ["Check and time"],
    "analysis_concurrency": 200,
    "configs": { "tile": [16, 32, 64] }
  }
}
```

- 宿主将任务、树、尝试和稳定调用主体绑定到 `optimization-tree-v1`，选择外部分析。服务通过 `bound.call(name, arguments)` 调用唯一调度核心。客户端通过 MCP stdio 发现 `task_status` 和五个 `tree_*`。需授予状态、提案、领取、回填四项。未授 `tree_control` 时不会调用，停止只影响本地，宿主须另行停止队列。
- `acceptance` 只填一项，与每次领取的 `context.acceptance` 公开字符串逐字一致。配置枚举只收窄宿主权限。需要源码补丁时可加 `repos` 仓库编号数组，并授权锁定父版的 `source_read`，按需提供 `source_list`。只允许已读文件的受控补丁。未授权历史方法、其他任务与同级原文不入会话。
- 初次调用 `tree_propose` 可提出 1 至 16 个点。逐项保留排队、重复和拒因。若全部被拒，下一轮带上拒因，最多尝试 `budget.rounds` 批。后续由调度核心执行、封存与计量。客户端按游标有界等待，有空槽即领取，无须等整批结束。非空领取单独开启 Pi 会话。分析只能引用本点证据，续提自动绑定领取指定的父节点与版本，通过 `tree_submit_analysis` 同时提交，也可空列表结束。失败点从可用祖先继续。
- 一份领取可包含多次受限模型调用，模型费用应以客户端台账及提供方对账为准。单线的无收益停止逻辑不用于树。试跑、分析建议和任务结束都不代表终审。
- 每个真实请求重新组装 `api-tree-context-v1`。保留最新纠偏、规则、授权、预算、原版、最佳版、可用父版、本点结果、证据与本分支源码调用对。超窗先裁同级摘要，再裁远端祖先、旧调用对与大补丁，保留近亲、摘要引用与省略原因。必要事实放不下时停止。报告的 `tree.contexts` 记录请求号、选材、版本、摘要与字节预算。摘要按 Node 的 `JSON.stringify` 紧凑 UTF-8 计算 SHA-256，核心结果摘要由服务复核，原值随领取传回。
- 仍用 `run`、`status`、`steer`、`stop`、`resume`。新纠偏使未发送的旧提案失效。重开时重新核验授权、同一领取、有效期、版本与证据，重读本点源码。树写入只用同请求号和原参数重放。无法确定的模型请求冻结等待人工对账，不能保证外部恰好一次。树被外部停止时不得自动解锁。恢复、撤权和来源不明时以宿主记录为准，不修改检查点绕过限制。

## 离线演练

在本包安装锁定依赖后运行以下命令。测试仅使用回环和临时目录。

```sh
node --test test/tree.test.js
node --test --test-name-pattern="tree CLI" test/cli.test.js
```

CLI 专项走真实 CLI、Pi、回环 HTTPS Responses 和标准 MCP SDK。模型由脚本应答，stdio 进程提供固定协议回执，仅验证并行分析、隔离和提交流程。没有启动真实任务、设备、付费模型或裁判。

集成方可在合成 CPU 宿主使用 `node test/tree-loopback.js < input.json`。输入为 `{task,stateDir,mode}`，其中 task 为完整的可信任务，mode 缺省为 run。仅限上例配置演练，禁用源码工具。此入口直接替换 Responses 传输，仍由 Pi 发出实际请求并通过 MCP 与指定宿主通信。输出 `{report,model}`。每个模型条目按 request_id 关联请求，分别记录接收和返回的 Unix 毫秒及单调纳秒字符串。时间不参与请求、回答或投影摘要。请勿给演练入口传入真实配置或生产数据。
