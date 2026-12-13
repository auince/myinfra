# API 源码优化 Agent

负责 [#20](https://github.com/auince/myinfra/issues/20) 的 API 入口。原生 Codex 直接接同一台 myInfra MCP 服务。两端的权限、Git 版本管理、实际进程证明和裁判都由服务端控制。

以下为默认单线模式。需要一次提出多个优化点、在不同分支并行分析时，使用[树模式](TREE.md)。同一个 CLI 根据可信任务中的 `tree` 字段选择流程。

## 离线复跑

使用 Node 24、npm、OpenSSL。在本目录安装私有依赖。测试只用合成凭证、回环地址和临时目录。

```sh
npm ci --ignore-scripts --no-audit --no-fund
npm test
node --test test/cli.test.js
node --test test/methods.test.js
node --test test/skills.test.js
```

`test/fixture.js` 定义脚本响应和小型演练数据。CLI 测试实际启动本地 HTTPS Responses 端点、Pi 会话和独立 stdio MCP 子进程。首轮撤回重验，次轮保留。另一次限窗后强退进程并恢复。协议替身只返回模拟版本、构建、剖析、计时、检查和经验回执。没有执行框架、GPU 或外部验收。

## 接入

可信控制器准备下列任务 JSON。指令按仓库根、子模块、具体任务排列。只传已授权的短文本。省略 `instructions`、`plan`、`skills`、`context_bytes` 和 `tool_output_bytes` 时使用默认值。服务启动参数只来自可信部署配置，使用绝对路径，服务预先绑定同一任务、运行和尝试。

```json
{
  "task_id": "t20", "run_id": "run1", "attempt_id": "try1", "workload_id": "pilot-infer",
  "goal": "保持确定性输出，降低解码延迟",
  "instructions": ["保持精度和数据顺序", "优先复用已有快速路径"],
  "plan": ["按热点查找代码", "设计最小改动并验证"],
  "experience": { "purpose": "development" },
  "skills": ["recipe:allocation-reuse"],
  "context_bytes": 96000, "tool_output_bytes": 12000,
  "budget": {
    "rounds": 4, "no_gain": 2, "model_calls": 28, "tool_calls": 100,
    "tokens": 300000, "wall_ms": 3600000, "timeout_ms": 300000, "output_tokens": 4096
  },
  "mcp": { "command": "/trusted/bin/myinfra-mcp", "args": ["--config", "/trusted/attempt.json"] }
}
```

沿用 #2 的显式路由。仅指定 `--model` 时只取 `OPENAI_API_KEY`，走 OpenAI Responses。使用 `--api-config FILE` 或 `--api-config -` 时只取 `MYINFRA_API_KEY`。模型可用 `--model` 覆盖。禁止重定向、凭证明文、隐式账户回退和 SDK 自动重试。

```toml
model_provider = "custom"
model = "approved-model"
service_tier = "fast"
[model_providers.custom]
wire_api = "responses"
base_url = "https://example.invalid/v1"
```

同一次尝试始终使用同一本地独占状态目录、任务文件和路由。命令中的文件名供部署替换。查询和停止无需提供凭证。

```sh
node cli.js run --state .state --task task.local.json --api-config provider.local.toml --events
node cli.js status --state .state
node cli.js status --state .state --request-id "$LOCAL_REQUEST_ID"
node cli.js steer --state .state --change change.local.json
node cli.js stop --state .state
node cli.js resume --state .state --task task.local.json --api-config provider.local.toml
```

- `steer` 接收 JSON，例如 `{"goal":"优先降低延迟","plan":["保留精度","调查访存"],"note":"不要改采样顺序"}`。新指令在下次模型请求或提交前生效，旧提案失效。已经发出的写操作先对账或校验。需要改变负载、权限或预算时另开尝试。
- `--events` 将阶段事件写入标准错误。标准输出、`status`、`FINAL.json` 和 `WORK_LOG.md` 只给出筛选后的记录。程序接口见 `src/index.js`，可注入 `emit`、`signal`、`session`、`send` 和 `tools`。进程退出码 0 仅表示可以读取结果，须检查状态与原因。
- 控制器在状态目录的 `api-optimizer` 子目录加 SQLite 写锁并原子更新检查点。并发启动返回 `busy`，重复 `run` 只重读。显式 `resume` 支持取消、进程中断和退避后的可重试失败。未知模型提交停在 `reconciliation_required`。未知写操作按 `request_status(request_id)` 对账，校验工具、成功回执和现场快照。旧服务可用 `progress.receipts[request_id]`，无法确认时停止。不保证外部请求恰好一次。
- 私有检查点和纠正队列可能含受限源码片段、相对文件名、待提交补丁、选择的经验正文和纠正文本。严禁发布。无需持久化完整提示或原始会话。控制端过滤常见敏感内容，服务端仍须限定可读源码、阻断训练数据和秘密，并隔离构建及真实执行。
- 每轮最多 30 分钟。可选顶层 `allocation` 形如 `{"cards":2,"card_seconds":3600}`，按整段占用折算为更短的墙钟上限。令牌按输入字节与输出上限预留，收到用量后校正。外部作业的实际卡时、终止与计费依赖站点。取消、超时或失联可能留下待核实版本，检查 `current`、`best`、`pending` 和每轮起点后再处置。

### Responses 请求诊断

`status(stateDir, requestId)` 和 CLI 单笔查询只读本地记录，返回 `request_id`、`http_status` 和 `http_kind`。请求号取自 `requests` 中 `name=responses` 的本地记录。旧记录或自定义传输缺少可信诊断时返回 `unavailable`。未找到该模型请求返回 `not_found`。

默认传输仅从 fetch 取得状态码，写入该笔 `diagnostic`。独立调用 `post` 时，第七个可选同步回调可接收这两个诊断字段。2xx 为 `success`，3xx 为 `redirect` 且禁止跟随。400、401、403、404、408、429 分别为 `bad_request`、`unauthorized`、`forbidden`、`not_found`、`request_timeout`、`rate_limited`。其余 4xx 为 `client_error`，5xx 为 `server_error`。无响应记 `null` 和 `no_response`。收到响应后断流保留实际状态，2xx 也可能需要对账。

持续模式的 `provider_rejected` 保留原原因，未结领取进入 `reconciliation_required`，退出码 1。宿主使用 `tree.unsettled[].reservation.model_request_id` 关联该笔请求，按领取号、预留号和 `call_index` 核对。断联或用量未知保留预留，禁止据此推断零用量、退款或重发。429 仍由核心依据临时失败回执和独立额度决定后续调度。历史 `pending` 须先核对原记录，无法补推状态码。

## 候选与验收

1. `task_status` 校验身份，`source_status` 固定跨仓库快照。原始版本先构建、核验、检查和计时。此后每轮剖析当前最佳或它的已验证恢复版本，始终用原始计时证据作比较基准。
2. 模型按剖析和源码选择下一步。一个假设对应一份已读文件的 Git diff。控制器补入预期版本和请求号，再通过 `source_apply` 修改。版本必须更新且只有目标仓库发生变化。
3. 基线、每次修改和恢复版本都依次执行 `env_build`、`env_verify`、`check_run(mode=quick)`、`bench_run`、`check_run(mode=normal)`。若服务未声明 mode 则跳过快速筛查，仍要求普通检查绑定最新计时。检查必须有证据号和明确通过信号，例如 `summary.passed=true`。候选再调用 `compare_runs`，核对原始计时、候选计时、普通检查和先前最佳四个标识。快速检查不能替代普通检查。指标摘要支持 `latency_ms`、`throughput`、`speedup` 等。拒绝或结论待定时回到本轮起点，核对树、重建并重验。失败和无收益均入记录。
4. `keep` 只保留候选。共用 v1 未提供外部终审和真实流程验收回执，所以 `accepted=false`，`final_review` 与 `real_path` 均为 `pending`。不得据此发布实测增益。

检查请求的 `outcome=confirmed` 表示回执有效。若 `passed=false`，候选保留检查证据和否定结论，轮次记 `incorrect`，回退后重新验证。快检失败跳过候选计时，普通检查失败保留已有计时，两者都不进入比较。结论缺失、互相矛盾或与计时不符时，回执记 `invalid_receipt`，撤回候选并待核验。

只有计时和普通检查通过、独立比较后判定 `no_benefit` 且回退重验成功，才累计 `no_gain`。保留新最佳时清零。会话因该计数达到预算停止时记 `no_gain`，因总轮数耗尽停止时记 `rounds_limit`。失败轮次也占总轮数。

## 内置优化方法

普通任务在剖析后调用共用服务的 `skills_list({})`，仅向模型提供 `methods` 中最多 8 条授权编号与摘要。模型根据目标和实测问题决定是否调用 `skills_read({skill_id})`，每轮最多选一项。任务 `skills` 中的内置编号只影响排序。控制器不传站点、路径或授权信息，不执行卡片脚本。下一次请求将选中正文作为不可信工具结果与调用号配对，超长正文截断并保留引用。窗口不足先裁减索引。

授权由服务按任务绑定。后续模型请求、恢复和提交前复查仍在用的索引。失权或摘要变动后清除旧方法和相关计划，撤销未提交的提案。功能未配置、没有匹配或预算紧张时可直接从源码开始。变更目标和显式盲测停用内置方法。专项测试使用真实 Pi 会话、脚本响应与独立的 stdio 协议替身。

## 历史经验

- 缺省及 `experience.purpose="blind"` 的任务禁用历史检索、历史正文读取、登记和反馈。正式盲测服务端还应撤销相应授权。只有可信配置指定 `development` 且服务授权，才按环境匹配索引与正文。模型不能切换用途或放宽条件。历史项必须带 `recipe:` 前缀并来自 `recipe_match`，内置编号不能用于历史复用或反馈。
- 普通开发可在 `experience` 内另设 `allow_code=true`、`profile_sha256` 和 `workload_sha256`。控制器核对授权版本、条件指纹、当前版本和构建绑定的负载摘要、改动摘要与原始证据标识。仅展示受信服务给出的单行 `before` 和 `after` 建议。源文件须在本轮读过，模型根据当前内容生成差异并引用经验，提交前再查授权。变更目标使旧授权失效。
- 具体建议经当前环境重建、快检、计时和普通校验后，用本轮计时与普通检查证据请求 `recipe_feedback`。仅当回执确认同一 `candidate_id`、`submitted=true` 和 `adoption_allowed=true` 才进入独立比较。未复测、无许可或比较拒绝时不得采纳。
- 上述建议依赖 `skills_read.data.candidate` 和复测回执扩展。仅转发技能正文和提交标识的服务只能复用方法。具体改法测试在独立协议替身上完成，生产服务、历史改法授权和真实框架均待联调。

更多接入约束、经验工具和实现依据见[能力对照](CAPABILITIES.md)。
