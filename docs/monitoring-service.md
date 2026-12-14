# myInfra 单站点监控服务 v0

服务使用 Python 3.9+ 标准库和独立 SQLite 文件。HTTP 只监听 `127.0.0.1`，只支持 GET。运行以下命令时请处于项目根目录。

## 模拟数据与启动

```sh
monitor_tmp=$(mktemp -d)
export MONITOR_DB="$monitor_tmp/simulated.sqlite"
python3 -B -m agent_framework.monitoring import-events \
  --db "$MONITOR_DB" --data-kind simulated --stream demo-v0 \
  --input agent_framework/monitoring/examples/simulated-v0.jsonl
python3 -B -m agent_framework.monitoring serve \
  --db "$MONITOR_DB" --port 8765 --as-of 2026-12-12T08:05:12Z
```

首导新增 13 个事件，重复执行相同导入新增 0 个。`--as-of` 固定模拟遥测时钟，方便重现新鲜度。它仅适用于模拟库。默认端口为 8765，测试可用 `--port 0` 由操作系统选端口，监听成功后命令打印实际地址。

另一终端可运行以下三个 GET。

```sh
curl -fsS 'http://127.0.0.1:8765/api/v1/runs?q=GRPO&limit=1'
curl -fsS 'http://127.0.0.1:8765/api/v1/runs/R7?attempt_id=A1'
curl -fsS 'http://127.0.0.1:8765/api/v1/runs/R7/attempts/A2/events?after_seq=1&limit=2'
```

- 列表的 R7 当前尝试为 A2，状态 `running`，遥测 `fresh`，进度为 42 步，总量为 `null`，最后一次有效样本为 `08:05:11Z`。
- 历史详情的 `summary.attempt_id` 为 A2，`selected.attempt_id` 为 A1，执行失败说明为「进程退出」，事件流封存于 seq 2。省略 `attempt_id` 时选中 A2，续训来源为 A1 的第 40 步，`final_result` 为 `null`。
- A2 首条事件为续训。从 seq 1 补读得到 seq 2、3，分别是 step 42 的 train loss 0.62、eval loss 0.71，`next_after_seq=3`、`has_more=true`。从 3 补读得到 seq 4，step 43 的 train loss 为 `null`、原因是「未采集」，`sealed=false`。
- B1 离线批耗时为 120 ms，执行成功，独立模拟优化结论未通过。O1 的在线超时次数为 0、TTFT 为 42 ms，连接记录为 `disconnected`。V1 分别提供 `gpu_forward` 和 `end_to_end`，此时遥测 `stale`。Q1 排队且 `no_telemetry`，C1 已取消并封存。

### 样例中的缺测和零值

- Q1 排队中，C1 在启动前取消。两者都保留 `started_at=null` 和 `phase=null`。取消时间仅写入 `finished_at`。
- V1 已经运行且有两条图像吞吐观测。两条指标都带 `phase="forward"`，分别记录 `gpu_forward` 和 `end_to_end`。样本数不能用来推算任务进度。V1、Q1 和 C1 都缺少计数，`progress` 的 `current`、`total`、`unit` 均为 `null`，两个计数字段分别携带缺测原因。
- O1 的进度明确记录为 0/0，当前值与总量都保留为零。总量未知或为零时不计算百分比。两条在线指标带 `phase="serve"`，随后发生采集中断，执行状态仍是运行中。

如果先前已导入缺少指标阶段的旧样例，使用新的临时数据库重放新版样例。原事件流的已提交前缀不能改写。

## 同源构建目录

停止上面的服务后，在持有相同 `MONITOR_DB` 的终端指定构建产物目录。

```sh
python3 -B -m agent_framework.monitoring serve \
  --db "$MONITOR_DB" --port 8765 --as-of 2026-12-12T08:05:12Z \
  --static-dir web/monitor/dist
```

同一端口的 `/` 提供构建目录下的 `index.html`，资源沿其构建路径访问。静态文件按公开扩展名提供，目录、隐藏文件、链接和上层路径不可访问。API 路由始终返回独立的 JSON 响应。省略 `--static-dir` 或缺少所请求文件时，三个 API 仍可查询，缺失的页面或资源返回 404。退出服务后可删除上述临时目录。

## 查询任务、尝试和事件

- 无参数的 `GET /api/v1/runs` 每轮一个 `run_id`，默认按 `updated_at`、`run_id` 双降序。支持 `q` 匹配运行 ID 或模型，以及 `type`、`status`、`freshness`、`sort`、`limit`。列表游标固定筛选条件、分组、来源库和快照，15 分钟后返回 410。刷新时省略游标。
- `GET /api/v1/runs?group_by=task&limit=1` 每任务一行。先筛选运行，再挑选任务内最近匹配轮，`run_count` 仍是任务的全部运行数。重试只增加尝试。点开用 `GET /api/v1/runs?task_id=<返回的 task_id>&limit=1`，沿 `next_cursor` 查完所有轮次；每轮详情仍通过原 `run_id` 查询。可选 `task_name` 来自导入记录。
- 普通列表、按任务展开、任务代表轮和详情的当前 `summary` 共用两个可选顶层字段。`speedup` 保留该轮当前尝试已存的有效正数倍率及精度。`timing_scope` 仅在有同一判定的主计时范围证据时出现。缺值省略相应字段。选择历史尝试时，`summary` 仍指当前轮次的当前尝试，原有 `final_result` 仍指所选尝试。
- 一库可接同一数据种类的不同来源。首个明确映射任务的来源保留原始任务 ID。其他来源使用带命名空间的查询 ID，原值在 `source_task_id`。无明确任务 ID 时每轮使用自己的 `~run.<run_id>`，原 `run_id` 保留。前端直接使用 API 返回的任务 ID，无需拆解。JSONL 默认按流代次区分来源，跨代分组时明确给出稳定的 `--task-source` 或记录内的 `task_source`。一个回放库默认将无来源字段的包视为同一导出来源，额外独立来源使用 `--task-source` 或包顶层的 `task_source`。
- 事件按尝试独立排 seq。每次在已连续接收的 `next_after_seq` 之后取下一页。已到暂时尾部时返回 200、空 `events` 和原游标，只有 `sealed=true` 且读完尾页才停止轮询。未知运行或尝试返回 404，非法参数和超出末尾的 seq 返回 400。
- 所需历史不可见时，事件接口返回 410，顶层包含 `first_available_seq`、`last_seq`，并带 `error.code="cursor_expired"` 及标准元数据。从 `first_available_seq - 1` 重取可见区间，页面负责显示此前缺口。列表游标过期时重新查询第一页。
- 执行状态和失败原因分别在 `summary.status`、`summary.failure_reason` 或对应的 `selected`、`attempts[]`。优化字段只来自所选尝试的明确判定，可查 `final_result.optimization_result`、`final_result.raw_verdict` 和可选 `final_result.reason`。执行成功而未达加速门槛时，执行失败原因仍为空。训练按 `global_step` 和 `phase` 分组，同一步多条按 seq 保留。续训和缺测用明确事件标记，吞吐使用各自的单位和统计范围。

## 导入与外部回放

`import-events` 读取已脱敏的追加式 JSONL。每个文件有独立、稳定的 `--stream`，同一个代次可以追加后重跑。按每轮递增的 `ordinal` 声明尝试，支持 `event`、`seal` 和显式 `authoritative:true` 的 `result`。新尝试使用新的 `attempt_id`。仅提交完整行，尾部半行留到下次。事务同步提交摘要、事件和读取位置。轮转时换流代次，跨代去重请携带同一 `source_event_id`；缺 ID 时以流代次和行起始字节位置为键。已提交前缀被改写或同键记录的规范字段冲突时，导入报错并回滚。

`import-replay` 使用包内 `runs_list.items`、`run_details[run_id]`、`attempt_events[run_id/attempt_id]`，一个事件流可提供单页或按序排列的页数组。可重导完整前缀，也可用带同一运行、尝试和事件序号的后续页增量追加。续页需要库中已经提交此前事件。只有封存尾页已导入的尝试才停止追加。只在同一运行和尝试 ID 匹配时用摘要补齐选中尝试；选中尝试的显式字段优先。旧回放的 `final_result.verdict` 归一到 `raw_verdict`，双键非空冲突时回滚。

新版回放导入只在列表行与所选判定的运行及尝试相同，且列表来源的倍率和原判定码均与权威结果相符时，提取白名单主计时范围。事件、留出测量和其他扩展字段各自保留原有用途。旧 SQLite 库可直接用新版服务读取已存倍率，先前裁剪掉的范围保持未知。持有同一脱敏包时，可用新版导入为相同判定补齐已验证的范围；重复导入不会增加事件。同一权威结果已有的已验证范围与新证据冲突时，导入报错并保留原记录。

```sh
replay_input='/path/to/sanitized-replay-v0.json'
replay_tmp=$(mktemp -d)
replay_db="$replay_tmp/replay.sqlite"
python3 -B -m agent_framework.monitoring import-replay --db "$replay_db" --input "$replay_input"
python3 -B -m agent_framework.monitoring import-replay --db "$replay_db" --input "$replay_input"
python3 -B -m agent_framework.monitoring serve --db "$replay_db" --port 8765
```

外部联调映射通过临时副本传入。将下方的占位运行 ID、任务 ID 替换为获准映射，另起新库验证普通列表与任务列表。

```sh
export MONITOR_TASK_MAP='{"<run-a>":"<task-a>","<run-b>":"<task-b>","<run-c>":"<task-b>"}'
replay_copy="$replay_tmp/mapped.json"
python3 -B -c '
import json, os, sys
from pathlib import Path
source, destination = map(Path, sys.argv[1:])
mapping = json.loads(os.environ["MONITOR_TASK_MAP"])
bundle = json.loads(source.read_text(encoding="utf-8"))
for item in bundle["runs_list"]["items"]:
    if item["run_id"] in mapping:
        item["task_id"] = mapping[item["run_id"]]
for run_id, detail in bundle["run_details"].items():
    if run_id in mapping:
        detail["summary"]["task_id"] = mapping[run_id]
destination.write_text(json.dumps(bundle), encoding="utf-8")
' "$replay_input" "$replay_copy"
python3 -B -m agent_framework.monitoring import-replay \
  --db "$replay_tmp/grouped-replay.sqlite" --input "$replay_copy"
python3 -B -m agent_framework.monitoring serve \
  --db "$replay_tmp/grouped-replay.sqlite" --port 8765
```

浏览列表与展开页时可用以下命令。下一页使用响应中的 `next_cursor`，直到其为 `null`。

```sh
curl -fsS 'http://127.0.0.1:8765/api/v1/runs'
curl -fsS 'http://127.0.0.1:8765/api/v1/runs?group_by=task&limit=1'
curl -fsS --get 'http://127.0.0.1:8765/api/v1/runs' \
  --data-urlencode 'task_id=<返回的 task_id>' --data-urlencode 'limit=1'
```

每个 SQLite 文件固定一种 `data_kind`，模拟、回放和 live 使用不同文件。所有响应标明 `schema_version="v0"`、`data_kind` 和 `acceptance_eligible=false`。回放裁剪设备标识、来源私有引用、任意嵌套扩展和未授权自由文本，不推定引擎。停服后可删除本节创建的临时副本及 SQLite 文件。

## 任务发现

`GET /api/v1/tasks` 同源、只读，默认合并现有可见运行的任务和已绑定公开树的任务。同一个公共任务 ID 只出现一次。树先于运行到达时可列出该任务，`run_count=0`、`latest_run=null`，原运行列表和运行总数仍只计已导入的真实运行。按返回的公共 `task_id` 查询单任务树。

集合响应中每项含 `task_id`、`task_name`、`data_kind`、`has_tree`、`run_count`、`latest_run`、`updated_at`。名称缺失为 `null`。实际运行总数不受筛选影响，`latest_run` 为最新匹配运行摘要。更新时间来自该运行和公开树节点的时间，均缺失时为 `null`。

沿用 `type`、`status`、`freshness`、`task_id`、`sort`、`limit` 和 `cursor`。现有运行搜索 `q` 另匹配公共任务 ID 或可见名称。运行属性筛选要求具备该属性的匹配运行。可传 `has_tree=true` 或 `has_tree=false`。相同更新时间按公共任务 ID 稳定排序，未知时间置末。分页在任务筛选和去重后进行，新导入的数据可通过刷新第一页看到。

```sh
curl -fsS 'http://127.0.0.1:8765/api/v1/tasks?has_tree=true&limit=50'
```

## 优化树的只读视图

`GET /api/v1/tasks/{task_id}/optimization-tree` 接受运行分组返回的公共任务 ID，无查询参数。已知任务没有树时返回 HTTP 200、`has_tree=false` 和 `tree=null`，未知任务返回 HTTP 404。旧运行列表、详情和事件接口保持原契约。前端可轮询同一地址，按 `(data_kind, task_id, tree.version, tree.tree_id)` 隔离，再比较 `tree.snapshot_cursor` 更新树状态。监控验证的运行链接也可能随之后导入的尝试而更新。

从受信宿主的 `tree_status(read)` 导出同一次响应的完整 `nodes`，不按节点筛选，不跨事件页拼接节点。浏览器只读监控服务。任务来源要与运行导入时的来源一致，`--tree-id` 由宿主绑定。例中使用已按任务来源登记的模拟任务。

```sh
python3.11 -B -m agent_framework.monitoring import-tree --db "$MONITOR_DB" \
  --input "$MONITOR_TREE_STATUS" --data-kind simulated \
  --task-id '<任务列表返回的 task_id>' --task-source '<绑定来源>' --tree-id '<宿主绑定树 ID>'
python3.11 -B -m agent_framework.monitoring serve --db "$MONITOR_DB" --port 8765
```

对还没有运行的受信任务，可显式提供 `--register-task`，按同一来源命名规则登记树任务。登记不产生运行记录，可直接按登记的任务 ID 查询，旧的按运行发现列表仍只含已有运行。用于回放时使用独立回放库及 `--data-kind replay`。适配器只取公开状态。旧的 `--reviewed-text` 参数仍能传入，建议与分析正文等字段继续留空。分支结束可保留显式 `analysis.decision=stop`，其他建议不进入响应。配置、领取上下文、证据与提案不进入响应。

新版只按 `snapshot_cursor` 接纳整树版本；事件页的 `cursor` 和 `has_more` 不决定树版本。缺整树版本拒绝写入，乱序旧版忽略，相同版本的同内容重放幂等，冲突或换树拒绝。输出保留原版、最佳、父子与提案来源，执行、分析和采用分别列出。原分值没有固定物理单位，增益保留原始比例值。回退仅显示已提供证据、可验证的祖先及修订；节点的两项运行链接只在同源任务的精确绑定可查询时返回。

持续树的整树版本仍为 `optimization-tree-v1`。新版快照可带 `loop.version=continuous-v1`、规划阶段、机会编号、理由、退避时刻及两类未决计数。根处于等待或执行时，编号 1 不代表已开始规划；尚未测得的节点不会出现在 `best_node_id`。树状态、分支结束、分析和执行分别呈现。全树已停可同时待对账，计数清零后仍按输入状态显示停止。旧树缺少连续字段时按原结构读取。

预算仅发布源端白名单，保留 0 和缺项。模型额度按源端实际传输预约账本展示，机会号和运行轮数各自显示。以 `snapshot_cursor` 更新整树；同版固定第一次墙钟观测，其余公开字段冲突拒绝。节点链接由同源实际运行补齐，可在同一个树版本更新。事件页位置不会改变整树版本。

## 节点的独立公开明细

树 GET 在节点下增加可空的 `detail`。已有树字段照旧，旧数据库读取时无需迁移。先导入原整树，再从经独立审定的脱敏副本导入。公开资格由宿主通过独立信任渠道核实，导入命令中的来源参数只做绑定校验。普通树导入和旧 `--reviewed-text` 不授予权限。

```sh
python3.11 -B -m agent_framework.monitoring import-tree-details \
  --db "$MONITOR_DB" --input "$PUBLIC_DETAIL_JSON" --data-kind simulated \
  --task-id "$PUBLIC_TASK_ID" --task-source "$TREE_SOURCE" --tree-id "$TREE_ID" \
  --detail-source "$INDEPENDENT_PUBLIC_SOURCE"
```

输入顶层包含 `version="monitor-tree-detail-v1"`、`tree_version="optimization-tree-v1"`、原始 `task_id`、`tree_id`、`snapshot_cursor`、`detail_source` 和 `nodes`。命令使用任务集合返回的公共 ID；文件使用源树原始任务 ID。节点包含 `node_id`、`revision_id`、`parent_revision_id`、`run_id`、`attempt_id` 和 `detail`。绑定字段必须提供，空值也需与同版源树一致，节点版或父版至少一个有值。运行及尝试跳转仍依赖监控库中已有同任务同源登记。输入只接收以下明细字段。

| 字段 | 内容 |
| --- | --- |
| `optimization_point`、`change_summary` | 独立批准的简短单行公开文案。遮蔽占位符留空。 |
| `conclusion` | `unevaluated`、`passed`、`failed` 或 `inconclusive`，只代表该次评估，响应仍为 `acceptance_eligible=false`。 |
| `score` | 可选的 `{value,unit}`。数值须等于源树分值，单位须有独立依据。 |
| `measurement`、`change_vs_parent`、`change_vs_root` | 对应源测量及相对父版、原版的源端变化，均为 `{value,unit}`。保留符号和零；不换算、不反推。 |
| `failure_reason` | 仅失败节点接受 `进程退出`、`process_exit`、`timeout`、`out_of_memory`、`preempted`、`node_failure`、`invalid_input`。 |
| `rollback` | `{node_id,revision_id}` 需等于源树已核实的回退目标。 |

数量单位可为 `%`、`1`、`MiB`、`W`、`bytes`、`examples/s`、`images`、`images/s`、`ms`、`ratio`、`requests`、`s`、`samples`、`samples/s`、`steps/s`、`token/s` 或 `°C`。相对变化的 `ratio` 是源端给出的比例量，例如 0.1 表示 +10%。其余单位按源给出的数值显示，例如 `-2 ms`。源未给数值或单位时，该数量留空。旧树的分值和比例保留原义。

同一整树版本可晚到一份明细，内容相同重放幂等，签名相异或绑定不符时报错。新整树到达后，之前版本的明细立即不可见。轮询时使用同一公共任务的整份新响应，以便同游标补全明细和精确运行链接；切换任务或已有更新游标时丢弃迟到请求。输入不接收内部证据、原日志、分析正文、提案、补丁、配置、路径或凭据。

受信宿主可在独立的开发适配中使用 `detail_approval.TrialScoreApproval(frame, *, source, detail_source, read_registration)`。独立验收或发布方提供只读 `read_registration(binding_sha256)`。宿主分别调用 `read_approval(binding)`、`verify_approval(binding, record, approval)`。首版核对十键身份、整树当次成功、同轮完整 `site-verified-v1` 事实摘要、试跑标志和源分值。仅严格通过后，宿主可提取 `approval["detail"]` 的 `score`（`token/s`）。该分值只代表固定试跑的整组有效训练吞吐。没有独立登记时留空。监控服务不调用此适配，不连接站点或读取事实登记。

同一游标的计划与试跑分值可分别抵达。计划文件每个节点只带 `detail.plan`，且来源须与树和原明细来源各异。当前公开计划结构是 `{phase:"planned",stage,change,purpose}`，三项分别校验 #31 固定词表（环节 13、拟改动 11、目的 7，机读 SHA-256 为 `af554f8750619544d6c54184bd42e8f65daa08b539a8a2de594147d5ab332b2d`）。只有同一已入队提案明确给出的完整组合才可登记；宿主核对完整的原提案事实和独立批准，不拼接词值。根无计划，其他节点的计划不代表执行或实装。受信宿主可用 `detail_approval.ProposalPlanApproval` 的 `read_plan_approval(binding, plan_binding)` 和 `verify_plan_approval(binding, plan_binding, record, approval)`，配合由独立发布方按两个绑定摘要读取的登记核对原提案事实。独立验证后仅导出 `approval["detail"]`。旧版、未登记或无词表时不发布计划。两种文件分别检查同游标签名。新整树游标同时淘汰旧计划与旧分值。支持下述本地同游标撤回。

已发布内容可由同一本地受信权限执行 `withdraw-tree-details`，使用与导入相同的命令参数。输入版本为 `monitor-tree-detail-withdrawal-v1`，其余顶层与原导入相同，另加 `channel=plan|score`。每个节点只带原 `node_id`、`revision_id`、`parent_revision_id`、`run_id`、`attempt_id`，值为 null 也须精确匹配。明确撤权须交撤回包。即使该明细尚在途中，命令也会原子记下拒绝记录，之后整份包含已撤项的包都会被拒绝。收据分别报告 `blocked_count`（新增拦截）和 `withdrawn_count`（已删除的可见内容）。重复撤回无操作，单纯缺首次材料不提交撤回。另一来源、同路兄弟及已核实的跳转保持原值。发生撤回后，同路还未到的合法节点可单独首次导入，既有节点的不同值继续拒绝。未发生撤回时保持同版整包规则。根节点不能发布或撤回计划。先导入当前可信树、发送撤回并核对收据，再允许当前权限下的其余明细入库。

整树 GET 在首次公开明细变化后提供可选单调 `tree.detail_revision`，缺失按 0 处理。前端按 `(snapshot_cursor,detail_revision)` 丢弃迟到响应，用最新完整回包替换显示。撤回提交后的下一次 GET 即可生效，客户端感知需等下一次成功刷新。发布端断联期间监控无法从旧公开数据知道撤权；生产若需自动失效，需另定授权租约或可信心跳，不应把无新回包当作仍获准。现有 HTTP 路由只读。

## 验证

```sh
python3 -B -m unittest discover -s tests/monitoring -p 'test_importer.py' -v
python3 -B -m unittest discover -s tests/monitoring -p 'test_http.py' -v
python3 -B -m unittest discover -s tests -v
```

`schema.py` 统一规范化两种输入的事件，`importer.py` 负责输入适配和更新摘要，`store.py` 持久化运行、尝试和事件，`query.py` 统一组装筛选、分组、游标和分页，`server.py` 负责 HTTP 和可选静态资源。测试使用合成数据、临时 SQLite 和真实回环端口，也直接比较两种导入的存储和查询结果。受控 410 测试只在测试库里移除一个历史前缀。此版本保留全部已提交历史，提供 v0 导入边界供后续接线。正式账本、直接接入生产采集和页面联调属于后续验证。
