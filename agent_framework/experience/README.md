# 本地经验 Skill 演练

本模块为 #22 提供隔离的经验后端。只依赖标准库和现有 `agent_framework.schemas`。
默认关闭，只有受信服务明确指定演练库、身份、范围和授权才会打开。没有正式配方写入、
站点覆盖标签、外部共享、生产学习或实机通过的出口。

## 复跑

在仓库根目录使用 Python 3.11。

```sh
python3.11 -B -m unittest discover -s tests -p 'test_experience*.py' -v
python3.11 -B -m unittest discover -s tests -p test_experience_selection.py -v
PYTHONPATH=. python3.11 -B tests/test_experience_replay.py --demo
PYTHONPATH=. python3.11 -B tests/test_experience_staging.py --demo
python3.11 -B -m unittest discover -s tests -v
python3.11 -B -c 'from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))'
```

`--demo` 成功时输出 JSON。每个阶段用新的 Python 进程和尝试目录，失败时进程返回非零。
A 在合成整数序列上分别尝试去重和分组，记录错误与正确结果。B 在另一份输入上读索引和卡片，
按失败信号跳过去重，再实测并反馈。C 只在库的副本上更换框架版本。禁用组与 B 使用相同输入、
顺序和两轮预算，独立目录中没有历史。随后注入错误输出，验证冻结，再独立复测、修订两次、
归档、恢复并回退到第 2 版。原第 1 版保持冻结。

本地 CPU 样例以排序分组为独立正确性对照，基线和候选分别计三次取中位数。
样例合格条件为正确且计算耗时低于原始基线。总耗时包括索引、工具、校验和记账。
这是固定搜索顺序的合成演练，不能外推实际模型学习、正式 B0 增益或 GPU 性能。
`model_usage`、`gpu_usage`、`framework_performance` 为 `null`，表示未测。
单元测试还会注入固定耗时和反例来验证拒绝路径。

## 从运行记录到下一任务的建议

`test_experience_staging.py` 演练固定长度推理输入暂存。每次从空库开始，A 和 B 运行在
独立 CPU 进程。各自用 #32 的 `ArtifactRegistry.register_workload_spec` 固定软件、计时、
主指标及有序输入摘要，`put_artifact` 保存本次原版、候选、恢复原版的窗口和两条公开投影。
测试中的受信记录器按本次运行、类型和摘要校验工件，只向 `resolve_evidence` 开放已登记
的 trial 和 review。进程退出即销毁私有工件，下一进程只接项目演练库。实际接入仍需服务
核验来源和独立裁判。没有读取旧任务记录、执行卡片或生成正式 BenchmarkResult。

| 信息 | 来源与用途 |
| --- | --- |
| 适用条件 | 受信配置给出 Python 版本、单 CPU、热身后暂存窗口、65 行各 128 字节和重复分配假设。输入摘要绑定各自的 WorkloadSpec。匹配形状与环境，允许输入内容不同 |
| 操作与检查步骤 | 本地程序提供两种操作、错误注入和搜索顺序。实测每行一次申请的基线，按调用与分配模式识别单区复用或相邻请求合批。覆盖旧字节、检查尾批和还原原版是模板提示，未定位真实根因 |
| 结论与反例 | 每版热身后测三个窗口，计时为三次之和。独立检查函数逐条核对输出摘要和顺序，验证前后原版。错误输出即记反例。正确且单窗口显式暂存申请字节总量下降才记支持。该量不含结果、解释器或其他分配，不表示峰值内存或提速 |
| 检索与试用 | B 无指定 ID 检索并读卡，按证据标签排除失败方向。用本地另写的视图实现和新输入重跑。卡片仅含方法提示，不含候选改法。反馈可记录尝试和反证，无代码采纳许可 |

正常历史中合批遗漏尾部，复用正确。关闭学习的独立对照使用同一 B 输入、实现和尝试顺序。
交换 A 的错误注入，改为复用漏写末字节，B 随新历史改试合批。B 自己的尾批缺陷触发
拒绝和冻结。这只检验受控历史对选择的影响，不能推出最佳方案、模型学习效果或真实推理收益。

若在隔离测试副本中另有 #35 的 `agent_framework/bench/{timing,gate0}.py` 和
#36 的 `agent_framework/pilots/vllm_baseline/metrics.py`，可给暂存命令追加 `--pilots`，
用 `measure_windows` 计时并用 `compare_outputs` 核对每个窗口的差异序号。缺文件时该模式失败。

## 与共用服务接线

服务保留唯一的发现与分发表。下面是受信服务侧示例。两个目录由调用服务在临时根下
预先创建，权限仅给服务账户。跨任务复用同一项目目录，每次尝试换独占的状态目录。
服务负责从本尝试的记录返回公开证据，不能提供其他任务的记录或可任意查文件的函数。

```python
from agent_framework.experience import create_backend

def attach(project, state, resolve_evidence, cancelled, expires_at):
    return create_backend({
        "task_id": "task-B", "run_id": "run-B", "attempt_id": "try-B",
        "state_dir": str(state), "cancelled": cancelled,
        "resolve_evidence": resolve_evidence,
        "allow_tools": ["recipe_match", "skills_read", "recipe_register", "recipe_feedback"],
        "experience": {
            "mode": "rehearsal", "purpose": "development",
            "project_dir": str(project), "project_id": "local",
            "scope": "group1", "policy_revision": "r1", "expires_at": expires_at,
            "history": True, "learning": True, "blind": False, "cold_start": False,
            "methods": ["group", "deduplicate", "batch", "reuse"],
            "profile": {
                "task": "count", "goal": "lower_latency", "site_ref": "local@1",
                "engine_refs": {"execution": "toy@1"}, "dependencies": "stdlib-v1",
                "hardware": "cpu", "topology": "single", "precision": "int",
                "shape": [8192], "cache_state": "warm", "timing_boundary": "compute_only",
                "bottleneck": "repeated_scans",
            },
        },
    })

def read_selected(backend, skill_id):
    result = backend.call("recipe_match", {"query": skill_id, "limit": 1})
    if result["ok"] and result["data"]["items"]:
        return backend.call("skills_read", {"skill_id": skill_id})
    return result
```

| 工具 | 仅允许的参数 | 成功时 data |
| --- | --- | --- |
| `recipe_match` | 可选 `query` 和整数 `limit`，1 到 20 | `items` 含 `skill_id, version, description, reason, source, method, label, status` |
| `skills_read` | `skill_id` | 同一身份和版本的虚拟 `SKILL.md` 正文 `content`，可选 `candidate` |
| `recipe_register` | `request_id, evidence_ids, lesson` | 方法 ID、版本、证据摘要、演练标签和冻结状态 |
| `recipe_feedback` | `request_id, skill_id, version, evidence_ids` | 同上，具体改法另附本次采纳判定 |

返回 `{"ok":true,"data":{...}}` 或 `{"ok":false,"error":{"code":"...","message":"...","retryable":false}}`。
`unavailable` 表示授权、证据或业务不可用。`invalid_arguments` 表示参数不符合约定。
`conflict` 表示请求或修订冲突。`cancelled` 会中止事务。`rematch` 要求重新检索。
`allow_tools` 也可放在 `experience` 下，两处同时存在时取交集。服务若只转交
`experience`，必须在其中提供该授权列表。缺授权或未指定开发用途时不开放。
`expires_at` 是 Unix 秒，`grant_ttl_s` 是单次索引的有效秒数，默认 300。

服务在规划和出现新瓶颈时发起匹配。所有条件精确匹配，不能用 query 改条件。
显式点名使用完整 `exp-` ID，也支持前置美元符号。服务对外添加 `recipe:` 前缀，
分发前移除一次，内部索引、`candidate` 和证据内统一用原 ID。描述匹配只缩小候选集。
模拟及待核实项标为 `status=pending`，供服务在返回给 Agent 前过滤。
内置方法另走既有索引、授权和目录。共用服务对同名项须展示来源并按唯一 ID 分发，
不能用名字猜测来源，也不能在经验读取拒绝后换来源重试。没有新增工具注册表。
最近一次成功匹配替换本实例的索引。重启、撤权、更换条件或版本、过期和归档后恢复都需重查。
服务须为新身份或政策创建新实例并递增 `policy_revision`，不得向盲测挂载库、历史会话、
旧源码、工具缓存或其他作业的状态目录。盲测、冷启动或禁用历史、学习时四个调用和维护都关闭。

## 证据适配与本轮标签

协议未指定 `resolve_evidence` 的公共字典结构。这里定义只供演练的最小投影，例子见
`tests/test_experience_replay.py` 的 `evidence`、`_trial`。上游没有此投影时拒绝，不能靠模型补字段。
ID 使用短 ASCII 标识。每次提交一个实际尝试 ID，可再给一条独立判定 ID，顺序无关。
每条都必须属于当前任务、运行和尝试。未提供独立判定时仅保留待验证假设。
所有摘要由项目的 `canonical_digest` 产生，站点和引擎标识沿用 `validate_ref`。

- 共同字段为 `task_id, run_id, attempt_id, evidence_id, kind, authorized, observed_at, expires_at, simulated`。
  时间为 Unix 秒。授权必须为真，过期、未来、字段缺失、多出或类型错误均拒绝。
- `kind="trial"` 还需 `profile_sha256, workload_sha256, revision_id, build_id, baseline_run_id,
  candidate_run_id, baseline_ns, candidate_ns, method, attempted, reuse`。条件摘要覆盖完整 profile，
  工作量摘要绑定本次输入。原版和候选运行 ID 必须不同。方法属于获准操作集合。
  登记时 `reuse=None`。反馈时填读到的 `skill_id, version` 字典，记录时间不早于本会话阅读。
- `kind="review"` 还需 `trial_sha256, independent, correct, comparable, decision`。摘要覆盖完整 trial，
  判定只能是 `keep, revert, pending` 之一。独立判定和实测主指标必须一致。
- `supported` 仅代表演练中有独立正确性、可比且主指标改善的证据。默认主指标为耗时。
  `no_gain` 表示正确但无收益，
  `incorrect` 表示错误，即使更快也不采用。`pending` 和 `simulated` 不能作为支持或反证。
- `lesson` 仅作短草稿，最长 240 字符。拒绝明显指令和路径，只留摘要。方法、标题、
  失败提示和步骤来自有限的受信结构化词表，不插入草稿、外部日志、提示词或任意可执行文本。
  证据、使用记录和条件保留可核对的摘要，不能由本接口回查原始记录。

暂存演练仅在 `task=fixed_input_staging`、`goal=lower_scratch_bytes` 使用独立指标空间。
要求 `timing_boundary=stage_window`、`shape=[行数, 每行字节数]`。trial 另需下列
结构，按每窗累计，三个窗口的统计须相同。后端复核方法与统计是否一致。禁用改法字段，
其他任务不接受该结构。下例为实测摘要片段，不能单独用于登记。

```json
{"method":"reuse","staging":{"baseline":{"allocations":65,"calls":65,"bytes":33280},
                             "candidate":{"allocations":1,"calls":65,"bytes":512}}}
```

## 具体改法与复测

普通摘要默认不带代码。具体改法由受信配置中的操作序列生成，只用于隔离演练。
来源 trial 需包含 `share_code=True` 和对应 `edit_sha256`，由独立复核覆盖。
接收方须有明确的 `allow_code=True`、`purpose="development"` 及受信
`current={"revision_id": ..., "build_id": ..., "workload_sha256": ...}`。
这些字段都在 `experience` 配置内。条件、软件版本、方法版本和来源须全部匹配。
候选包含变更前后的表达式、脱敏环境、来源摘要和绑定本次身份与目标的 `candidate_id`。
`skills_read` 的候选总是 `adoption_allowed=False`。服务不得直接应用候选。

受信服务通过 `experience.approved_edits` 提供已审定的表示。下例适用于非空整数序列求最小值。
配置中的 `methods` 须包含 `select`，`profile` 是当前任务的完整条件，包含软件版本。

```python
experience["approved_edits"] = [{
    "profile_sha256": canonical_digest(experience["profile"]),
    "method": "select",
    "before": ["sort", "first"],
    "after": ["min"],
}]
```

每侧从固定输入符号 `xs` 开始，按顺序组合 1 到 4 个操作。可用操作为 `sort`、
`first`、`last`、`min`、`max`、`sum`、`length`、`unique`、`list`、`tuple`。
原计数例的 `scan_counts` 和 `group_counts` 各自只能单独用。为兼容原演练，省略列表时
只保留旧计数条件下的原授权方式。显式空列表撤销所有改法，包含旧例。
操作、输入名和语法均来自模块内固定词表。服务不能通过此字段传入源代码、字面值、文件、
命令或任意函数名。模块只生成文本，从不执行这些表达式。

示例生成 `sorted(xs)[0]` 和 `min(xs)`。只有方法、完整条件及生成的改法摘要与已获授权的
独立历史证据一致时，才会展示这一对表达式。新环境的私有软件标签仅展示指纹。
另一个同样在列表中的改法也不能替代本轮已读改法。
`test_experience_selection.py` 用不同输入和分离的尝试记录，实际计时预置函数，用独立遍历核对结果。
注入错误输出会冻结原推荐。通过仅表示可以提交下一步独立比较。

在本轮应用前重新匹配并读取。授权期间 `current` 固定为读卡时的目标，目标变化须重建授权。
`target_sha256` 是该字典的标准摘要，`edit_sha256` 是 `{"after": ..., "before": ...}` 的标准摘要。
仅在本任务的隔离副本中复测。服务负责核验本轮真实来源、构建、快检、计时和普通检查，
并把两条公开证据投影给后端。不得由工具参数提供证明。最小字段增量如下。

```python
# trial 和 review 已有上节列出的共同字段。计时 ID 对应 trial，普通检查 ID 对应 review。
trial.update(reuse={"skill_id": skill_id, "version": version, "candidate_id": candidate_id},
             edit_sha256=measured_edit_sha256, share_code=False,
             revision_id="r1", build_id="build-r1", workload_sha256=workload_sha256)
review.update(trial_sha256=canonical_digest(trial), mode="normal", timing_id=trial["evidence_id"],
              retested_sha256=canonical_digest({"revision_id": "r1", "build_id": "build-r1",
                                                "workload_sha256": workload_sha256}))
```

新版本、新构建都必须区别于读卡目标，负载保持一致。反馈时 `evidence_ids` 为本轮计时和
普通检查 ID。只有独立复测支持才会同时返回 `submitted=True`、相同的 `candidate_id` 和
`adoption_allowed=True`，另附新构建的 `retested_sha256`。上游仍须独立比较，决定是否保留。
缺失该字段、失败、未复测或错绑都不得采纳。复用成功回执时重查授权、有效索引与当前证据。
服务应在实际使用时重查，不得缓存此布尔值作为后续任务的凭据。
本模块不应用补丁，不签发正式结果。真实构建证明、隔离执行和独立裁判仍由上游提供。

## 持久化与撤回

项目 SQLite 只存演练版本、脱敏事实与事件。尝试私有的 `experience/receipts.sqlite3`
存请求与意图摘要和回执。两库用同一 SQLite 回滚日志事务提交。要求本地受信目录、
支持原子提交的文件系统，禁止其他写入者或别名目录。重放相同意图不会重复记账，
同一请求号的不同意图冲突。同一方法的不同证据归并，允许稍后补充同一 trial 的复核。
`viewed`、`attempted`、`independent_review` 分开记录，互不替代。

受信维护进程另设 `curate=True`，并授予查询、读取和登记权限。
仅在本地 Python 中使用 `agent_framework.experience.curation.audit(context, skill_id)`
读取脱敏修订和事件。用其 `epoch` 调用
`maintain(context, skill_id, expected_epoch, action, **options)`，旧 epoch 冲突。
`revise` 需 `evidence_ids` 和新的独立复测。条件变化不能沿用旧结论。
`archive` 和 `restore` 只切换归档状态。`rollback` 需指定旧版字符串 `target`，
拒绝冻结、过期、不匹配及未复核的目标。反证保留并冻结相同条件下的冲突版本。
恢复不解冻，维护操作均不注册为工具。撤掉演练配置即可停止服务，保留库供审计。

## #22 和 B0 边界

本起点只有 `docs/02_MULTI_AGENT_COLLAB_GUIDE.md` 第 2.5 节的配方字段要求，
没有可调用的正式 OptimizationRecipe 登记器或 B0 实机账本。

| 项目契约 | 本模块与待接内容 |
| --- | --- |
| `recipe_id/revision`、正反证据 | 演练 `skill_id/version`、证据摘要和修订事件，待正式登记器映射 |
| SiteProfile、WorkloadSpec、引擎和计时 | 精确条件与工作量摘要。硬件标签仅供筛选，未经站点实测不打覆盖标签 |
| BenchmarkResult v2.0、比较、回滚 | 仅消费公开投影。上游应沿用 `ArtifactRegistry` 严格登记和 `compare_runs` 核验，不从工具自报重建结果 |
| 消融、真实开关和补丁、波动、能耗、卡时、N0–N5、真实执行与回滚证明 | 本轮未验，不能用合成计数样例填补 |
| 正式 `report.render`、防泄题审计、共用服务、真实 Agent 与 CI | 由对应模块接线，当前只测试注入的替身 |
