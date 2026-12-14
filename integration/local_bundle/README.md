# 从固定提交复跑本地组合

只供受信任的本地操作者使用。输入是本仓库中已批准、已存在的完整 Git 提交。入口只组合文件和运行本地回归，不向模型开放，不注册工具，不签发正式验收结论。临时目录隔离文件和状态，无法隔离恶意代码。只对已审查可离线运行的版本使用 `--check`。

## 从项目根运行

从交付记录取入口提交的 40 位小写 SHA，赋给 `ENTRY`。这一外部锁避免在提交里引用自身。当前目录已有该版本入口时运行一条命令即可。

```sh
TMPDIR=/tmp python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --check
```

验收工作区只有 Git 对象时，在其项目根执行以下命令，无需切换分支或读取其他工作区。入口校对自身文件与指定提交的字节，从该提交读取 [versions.json](versions.json)。不使用当前分支、用户暂存内容或本地修改选版本。

```sh
(
  set -eu
  test "${#ENTRY}" -eq 40
  case "$ENTRY" in *[!0-9a-f]*) exit 2 ;; esac
  tmp=$(mktemp -d /tmp/myinfra-entry.XXXXXXXX)
  GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL='' GIT_NO_REPLACE_OBJECTS=1 \
    git cat-file blob "${ENTRY}:integration/local_bundle/bundle.py" > "$tmp/bundle.py"
  TMPDIR="$tmp" python3.11 -I -S -B "$tmp/bundle.py" --entry "$ENTRY" --check
)
```

使用已装的 Python 3.11、Git 和系统编译器。入口不下载或安装依赖。标准输出只给组合根 `src/` 的绝对路径。先检查退出码，回归失败也会保留路径和日志。去掉 `--check` 可仅导出。每次都新建私有目录，拒绝输出到来源仓库内。调用方保留需要的证据后可自行清理本次临时目录。

### 独立复验前核对完整清单

从同一份已核准的交付记录取得 `ENTRY`、`VARIANT` 和 `MANIFEST_SHA256`。最后一项是原导出目录中 `shasum -a 256 manifest.json` 的 64 位小写结果，覆盖入口、组合名、全部基点和模块提交、文件归属和模式、内容摘要及隔离快照。仅用文件清单的 `inventory_sha256` 会漏掉内容相同但提交不同的情况。不要用待验副本自己生成的摘要为自己作证。

```sh
python3.11 -IBS integration/local_bundle/bundle.py --entry "${ENTRY:?}" \
  --variant "${VARIANT:?}" --expect-manifest-sha256 "${MANIFEST_SHA256:?}"
```

启用此项后，缺值、格式错误或整份清单不符均在输出组合根及执行任何 `--check` 之前报错退出。不得去掉锁重试、改用默认组或把单批树演练当作持续模式。清单匹配只证明固定来源与导出一致。

### 在独立目录保存只读源码

对同一固定版本，在来源仓库外准备一个新的绝对路径 `EMPTY_PARENT`，权限为 0700。该目录由当前用户独占，须为空，不得是符号链接。不要指向运行目录或以前的导出。只取成功退出时输出的路径，失败时隔离该次暂存内容。

```sh
python3.11 -IBS integration/local_bundle/bundle.py --entry "${ENTRY:?}" \
  --variant "${VARIANT:?}" --expect-manifest-sha256 "${MANIFEST_SHA256:?}" \
  --read-only-parent "${EMPTY_PARENT:?}"
```

只读导出强制核对完整清单，不能同时运行 `--check`。新子目录只含 `manifest.json` 和 `src/`，包括独立 Git 元数据。导出后移除写位，保留可执行位。清单记录 Git 原模式。这只能防止误写，所有者仍可修改权限。解释器与依赖在代码外单独固定，不在只读树中安装依赖。开发复验另建可写目录和账本。

实际任务只由获权的宿主控制器在同一持久树内启动。独立保存私有运行状态、树与调用账本，恢复沿用原版本和原状态。若已有工作，保持运行，不以新版覆盖。更新需由运行方确认无在途且兼容。本命令不授予启动权限，也不验证执行器或站点。持续模式须另有完整的获批版本及实测记录。

### 默认可写导出的内容

| 组合根的同级文件或目录 | 用途 |
| --- | --- |
| `manifest.json` | `versions` 锁定入口、基点、模块和缺项。`files` 逐路径列出归属、Git 模式、blob 和 SHA-256。`inventory_sha256` 对排序后的文件清单取摘要。`local_snapshot` 记录独立快照提交及 tree |
| `state/` | 本次回归专用的 HOME 和 TMPDIR，子进程使用最小环境，不继承用户凭证或外部 Python 搜索路径 |
| `unittest.log`、`a0.log` | 除 time-inspector、optimization-tree 和 continuous-loop 外，`--check` 分别执行 Python 3.11 的 `-B -m unittest discover -s tests -v` 和 `agent_framework.site.verify(PACKAGE)`。任一失败、快照提交变化或工作树变脏均返回非零。另查日志中的跳过项，退出 0 不能证明所有依赖都已实测 |
| `preflight.json`、`time-inspector.log` | time-inspector 专项的来源预检和缺批准时的拒绝记录 |

在入口所在项目根可单独验证导出器，再对比两次导出的完整清单。自检只用临时 Git 数据，不依赖试点提交已在 CI 内。

```sh
(
  set -eu
  python3.11 -B -m unittest discover -s tests -p test_local_bundle.py -v
  a=$(python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY")
  b=$(python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY")
  test "$a" != "$b"
  cmp "$a/../manifest.json" "$b/../manifest.json"
)
```

## 已批准的组合

以 [versions.json](versions.json) 的完整提交为准。在有相应本地对象的项目根启动，不自动获取远端内容。需要保留完整祖先链，浅检出缺对象时会中止。下表所列 PR 用于追溯来源，不随 PR 最新提交自动移动。

| 来源 | 对应范围 | 文件数 |
| --- | --- | ---: |
| #32 登记基点 | 登记、契约及原项目树 | 38 |
| #25 数值 | 数值包、样例和三份测试 | 13 |
| #27 任务隔离 | 三个隔离脚本、四个 harness 文件、站点描述与两份测试 | 10 |
| #29 性能分析与方法库 | 加载器、八张方法卡、索引、说明、分析脚本与两份测试 | 14 |
| #31 API 优化入口 | 独立模块的代码、文档、锁文件和模块测试 | 23 |
| #34 共用工具 | 服务包、复测逻辑及三份测试 | 20 |
| #37 经验候选 | 经验包及三份测试 | 10 |
| #35 公共计时 | 计时、遥测、有效性检查、说明与两份测试 | 6 |
| #36 推理 | vLLM 基线及其测试 | 10 |
| #38 外部核验 | 外部候选核验包、合成样例及专测 | 11 |
| #39 训练 | GRPO 基线及其测试 | 11 |
| #40 离线测量 | 测量适配及其测试 | 7 |
| #42 Agent 接线 | 隔离预检与四份专项测试 | 9 |
| #43 源码版本 | 本地 Git 版本后端及专测 | 7 |
| #44 源码运行环境 | 构建、进程与来源核验及四份专测 | 13 |

本组共 202 个文件。清单中的 `null` 必须与 `pending` 逐项一致。缺项会输出到标准错误，不能从其他版本补齐。更新时先核准完整提交和累计差异，在新入口提交中同步更新锁和缺项，再从空目录复跑。两个适配参数只核对已锁定的版本，不能代替审批。测量适配要求推理、训练和公共计时同时有固定版本。构建联测要求源码版本、推理和训练同时锁定。

#25、#27、#29、#31 和新增的 #46 的 `independent_base` 必须是各自与登记提交的唯一共同祖先。其他模块须从登记提交分出。逐模块对照固定起点和完整树，拒绝改写、删除、越界、链接与路径争用。新建的临时 Git 仓库逐项核对模式和 blob，生成无父提交的本地快照。来源以清单为准，入口和自检留在控制端。仅在两个试点均获批准时，为消费者保留这两个提交及其树，不带父历史。

## 独立版本对照

默认 `--variant primary` 保留上表的首次配套版本（legacy）。对照只使用同一份清单中明确锁定的增量，输出的 `versions.variant` 标识所选组，`versions.modules` 只记录实际使用的版本。以下命令各生成一个新目录。

```sh
python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --variant grant-count
python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --variant grant-select
python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --variant profile-search --check
```

| 选择 | 相对主组合的变化 | 文件 |
| --- | --- | ---: |
| `grant-count` | `comparisons.host` 的 #31、#34 和 `comparisons.wiring` 的 #42，沿用主版本经验 | 205 |
| `grant-select` | 在 grant-count 基础上应用 `comparisons.selection` 的 #37 选读增量，结果单列 | 206 |
| `profile-search` | 在 grant-count 基础上仅用 `comparisons.search` 替换 #34 和 #42，保留计数版 #37 和 #31 方法选读版 | 207 |
| `edit-rollback` | 在 profile-search 基础上仅用 `comparisons.rollback` 替换 #42，包含错误候选与丢回执回退专测 | 208 |
| `edit-rollback-confirmed` | 仅在 edit-rollback 上应用 `comparisons.confirmed` 锁定的 #31 和 #42，核对有效否定回执和轮数上限 | 208 |
| `time-inspector` | 仅在 edit-rollback-confirmed 上应用 `comparisons.inspector` 锁定的 #40 和 #42，增加 validation.py 和 inspector.py | 210 |
| `optimization-tree` | 沿用 time-inspector，只升级 #31、#34、#42、#43 并加入独立的 #46 调度核心 | 237 |
| `host` | 使用 `comparisons.host` 的 #31 方法选读和 #34 宿主授权版本，经验仍为主版本 | 205 |
| `host-selection` | 在 host 基础上应用 `comparisons.selection` 的 #37 选读增量，单列且不计入主结果 | 206 |

`host` 和 `host-selection` 保留旧接线负例。预检应报告 API 和共用工具来源不符，后者另有经验来源不符。主组合不用对照版本的 Git 对象。不得跳过来源校验、替换期望摘要或将单独的宿主测试当成接线通过。

`--check` 只为两个 grant 组合、profile-search、两个回退组合、time-inspector、optimization-tree 和 continuous-loop 的独立子进程设置相应的 `MYINFRA_AGENT_TOOLS_PROFILE`。从导出根另行执行时，用命令级变量选择**同一个**组合。主组合和两个旧接线负例不传该变量。

```sh
MYINFRA_AGENT_TOOLS_PROFILE=profile-search python3.11 -B -m agent_framework.integration.agent_tools
```

在 profile-search 根执行上面的预检，预期退出 2。`--check` 在组合根旁保存 `preflight.json`。它要求预检明确返回 `unavailable`，且 12 个来源的完整提交与当前清单一致、文件全部为 `match`。任一来源缺失或不符都会使检查失败。缺少受信宿主、实际测量与独立核验仍会阻断正式运行。

### edit-rollback 的版本要求

在项目根使用严格导出。要求 #42 同时提供搜索与回退专测。兼容版缺少 `tests/test_integration_agent_tools_rollback.py` 时退出 2。预检要求组名为 `edit-rollback` 且 12 项完整提交和文件指纹均匹配。

```sh
python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --variant edit-rollback --require-rollback-test
```

只复核回退时，在下述装齐离线依赖的独立副本根，沿用隔离环境执行以下命令。它只跑正常和丢回执两个场景，跳过或失败时退出非零。

```sh
MYINFRA_AGENT_TOOLS_PROFILE=edit-rollback "$PY" -B -m tests.test_integration_agent_tools_rollback
```

核对 `runs` 中的脚本应答与工具调用、`history` 中的提交和父链、`jobs` 中的构建与进程输出、`stale` 中的旧证据拒绝。脚本仅请求读卡、读源码和修改。按实际调用核对控制器是否发起一次回退。预期输出固定为 [2,3]，候选输出 [5,3]。恢复必须形成新提交并重建、重验，重启查账不应重复写入。分开记录请求结果 `invalid_receipt`、轮次拒绝 `incorrect` 和会话预算停点 `no_gain`。未比较性能。脚本应答、合成内核轨迹和微型 CPU 进程均不能签发正式结论。

### edit-rollback-confirmed 的两例复验

此组要求 API 的循环和请求结算代码、接线的指纹与回退断言同时更新。原 `edit-rollback` 的锁、证据和停止原因保留。两组使用独立目录，不复用账本。在项目根严格导出，然后在装有离线依赖的副本根执行第二条命令。也可设 `VARIANT=edit-rollback-confirmed` 直接运行下方客户端脚本，自动完成这两步。

```sh
python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --variant edit-rollback-confirmed --require-rollback-test
MYINFRA_AGENT_TOOLS_PROFILE=edit-rollback-confirmed "$PY" -B -m tests.test_integration_agent_tools_rollback
```

核对正常与两次写回执丢失后的恢复。两例中请求按候选子进程的证据号结算为 `confirmed`，快检记录 `mode=quick`、`passed=false`、`timing_id=null`。错误候选不计时、不比较，控制器以 `revert / incorrect` 回退。恢复原树后新提交重建、复验，`no_gain=0`，会话停在 `rounds_limit`。重复恢复时工具和脚本模型都不能新增调用。该演练只使用回环应答、合成轨迹及本地微型 CPU 包。

### time-inspector 的缺批准拒绝专项

需 Python 3.11 及开发头文件、自带离线打包组件、Git 和 C 编译器。使用含批准对象的本地项目和同版入口。此组的 `--check` 只运行 12 项来源预检和一个宿主拒绝用例，无需 Node 或 MCP 客户端依赖，不运行控制器、完整套件或正式作业。

```sh
(
  set -eu
  root=$(python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" \
    --variant time-inspector --check)
  cat "$root/../preflight.json" "$root/../time-inspector.log"
)
```

来源预检应退出 2 并返回 `unavailable`，入口同时要求全部提交和文件指纹匹配。随后以隔离环境执行 `MYINFRA_AGENT_TOOLS_PROFILE=time-inspector python3.11 -B -S -m tests.test_integration_agent_tools_host`，跳过或失败均返回非零。

专项仅构建并验证已审查的微型 CPU 包。审批读取一次，原件缺失使授权在两项核对函数之前返回 false。计时调用、按号读证和登记行数均为零。重放、查询原回执及重开服务仍拒绝。另将缺失原件直接交两项核对函数，均应返回 false。正向授权、实际测量、成功证据复查与正式终审均未验证。

### optimization-tree 单次 CPU 演练

从交付记录指定 `ENTRY`。先核对五个累计变更集与 13 项运行时指纹。#31 与 #46 各从独立基点 main 导出，其余三项从 #32 导出。五份 `tree_files_sha256` 按仓库根相对路径的 Python `sorted(Path)` 顺序向同一 SHA-256 累加路径 UTF-8、NUL 和文件 SHA-256 原始 32 字节。覆盖 #31、#34、#42、#43、#46 各 32、27、17、7、10 份文件。运行时仅取各自声明的范围，#31 计入 fixture.js、tree-fixture.js 和 tree-loopback.js，#46 保留模块内的契约及示例。

```sh
python3.11 -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --variant optimization-tree --check
```

该命令只做导出、预检与 A0。预检须有 13 个匹配项且正式授权仍为 unavailable。**要启动一次**，按下文设置离线依赖及 `VARIANT=optimization-tree`，运行“带离线客户端依赖的复验”代码块。它会重新导出，在独立副本中运行四项专测与一次宿主。使用已核验的 Node 24、MCP 2.3.0、jsonschema 4.26.0 和 npm 11，锁文件 SHA-256 为 `4f302b5405e2b50b7080a336dea10ccc0f7be0dd44fe152d5231fb2a22ae06e0`。缺包、指纹不符、测试跳过或缺证均应停止。

`trial.json` 包含同一次运行的真实 Pi 控制器、MCP stdio、调度、临时 Git、构建加载与四个 CPU 进程的记录。模型用本地脚本响应，工作负载是小型合成包。按首次 snapshot_cursor 截取节点和事件。用 B 子进程 start、finish 夹住 A 的退出、释放、封存、领取、脚本起止、提交及 A1 自动入队。跨进程用 Unix 时间并计入夹取与毫秒舍入误差。保留脚本纳秒原值。分别报告核心 started、资源 acquired 与工作子进程 start 相对 B 退出的位置。

复核每次调用的工具、实参、回执和核心事件。依据 request_id 关联上下文，按领取的尝试、结果摘要和父版本核对每个后续提案。投影与脚本响应可重算，完整请求只有同次摘要。resume.wire_sha256 对 controller、actor、scopes、status、calls、timeline、evidence、baseline、errors、outstanding、held 组成的对象取排序紧凑 JSON 摘要。调用次数随运行而变。核对重开无新工具和脚本请求，完整报告不变。仅本机演练，不能证明实机授权、任意崩溃恢复、真实收益或终审通过。

## 验证与缺口

普通用户核验期间临时移除组合根、Python 包与测试目录的写权限，退出时恢复，防止子进程缓存污染源码。仍检查忽略文件。除 time-inspector、optimization-tree 和 continuous-loop 专项外，`--check` 还会调用方法库自身的严格完整性检查，见 `skills.log`。在组合根复跑专项检查可用以下命令。

```sh
python3.11 -B -m agent_framework.integration.measurements
python3.11 -B -m agent_framework.integration.agent_tools
PYTHONPATH="$PWD" python3.11 -B -S -P -m unittest discover -s tests -p 'test_numerics*.py' -v
python3.11 -B -S -m unittest discover -s tests -p test_external_review.py -v
python3.11 -B -S -m unittest discover -s tests -p test_kernel_util.py -v
python3.11 -B -S -m unittest discover -s tests -p test_skills_loader.py -v
python3.11 -B -S -m unittest discover -s tests -p 'test_task_*.py' -v
python3.11 -B -S -m unittest discover -s tests -p 'test_experience*.py' -v
```

在同一组合根单独严格核对两项源码版本联测和一项推理、训练消费端联测。需要本地编译器、Python 头文件和带 ensurepip 的 Python 3.11。缺项、跳过、失败或错误均退出非零。这三项也包含在完整回归中，不能重复计数。

```sh
python3.11 -B -c '
import unittest
loader = unittest.TestLoader()
loader.testNamePatterns = [
    "*SubmoduleTest.test_pinned_resolver_plain_and_single_gitlink",
    "*SubmoduleTest.test_pinned_resolver_build_edit_rollback",
    "*AdapterTest.test_projections_from_live_processes",
]
suite = loader.discover("tests", pattern="test_source_runtime*.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or result.testsRun != 3 or result.skipped:
    raise SystemExit("All three runtime integration tests must execute and pass")
'
```

- 运行环境自测仅用本地微型包。正式构建仍需受信宿主注入获批策略，不能从客户端 JSON 或组合清单获得执行权限。
- 外部核验要求同时锁定数值、计时和共用工具。合成正例仅能得到 `offline_verified`，生产状态仍为 `blocked`。
- 接线预检检查 12 项来源，树组增加调度核心，合计 13 项。逐项比对 `modules` 中的 `pin` 与清单并检查 `files`。全部匹配时，预检仍会因缺少受信宿主策略等条件返回 `unavailable`，退出 2。检查 `blocked` 与各项 `missing`，不能把来源匹配当成授权。
- 离线测量只使用合成输入及临时账本。退出 0 表示完成采集、登记和回读，须另外检查每项状态与 `formal`。
- 九组数值命令见数值包说明。退出 3 时按 JSON 区分缺证、未定与错误，均不能算通过。
- 用已核实 `mcp==2.3.0` 和 `ClientSession` 的隔离环境解释器启动入口，避免协议测试因依赖缺失而跳过。可用核对过的离线 wheel 和哈希清单在专用环境中执行 `pip install --no-index --require-hashes`。入口不向调用方提供任意命令。
- Node 测试单独统计。使用 Node 24，在独立临时副本的 `agents/api-optimizer` 下，以空用户及全局配置、独占的公开缓存副本运行 `npm ci --offline --ignore-scripts --no-audit --no-fund --no-update-notifier`，再运行 `node --test test/*.test.js`。不得在组合根安装依赖。
- 本地回环、CPU 合成数据和配置预览只核查对应模块。共用服务与经验候选的复测授权回执、两端实际调用顺序、真实框架与 GPU 效果、独立终审都需另行验证。

## 带离线客户端依赖的复验

`--check` 使用最小 PATH 和无安装产物的快照，客户端用例会跳过。要核对完整组合，请在项目根设置 `PY` 为装好 MCP 2.3.0 的独立 Python 3.11 绝对路径，`NODE` 和 `NPM_CLI` 分别指向核实过的 Node 24 可执行文件和 npm 11 的 npm-cli.js，`CACHE` 指向核过当前锁文件地址和完整性的公开 npm 离线缓存。所有安装均在独立副本中进行。

```sh
(
  set -eu
  variant=${VARIANT:-primary}
  if [ "$variant" = time-inspector ]; then
    echo "请使用上方 time-inspector 的独立命令" >&2
    exit 2
  fi
  set --
  case "$variant" in
    edit-rollback|edit-rollback-confirmed) set -- --require-rollback-test ;;
  esac
  if [ "$variant" = optimization-tree ]; then
    set -- --check
  fi
  root=$("$PY" -I -S -B integration/local_bundle/bundle.py --entry "$ENTRY" --variant "$variant" "$@")
  set --
  case "$variant" in
    grant-count|grant-select|profile-search|edit-rollback|edit-rollback-confirmed|optimization-tree) set -- "MYINFRA_AGENT_TOOLS_PROFILE=$variant" ;;
  esac
  work=$(mktemp -d /tmp/myinfra-clients.XXXXXXXX)
  cp -R "$root" "$work/src"
  cp -R "$CACHE" "$work/cache"
  mkdir "$work/home" "$work/tmp" "$work/bin"
  ln -s "$NODE" "$work/bin/node"
  touch "$work/user-empty" "$work/global-empty"
  cd "$work/src/agents/api-optimizer"
  env -i PATH="$work/bin:/usr/bin:/bin" HOME="$work/home" TMPDIR="$work/tmp" \
    NPM_CONFIG_USERCONFIG="$work/user-empty" NPM_CONFIG_GLOBALCONFIG="$work/global-empty" \
    "$NODE" "$NPM_CLI" ci --offline --cache="$work/cache" --ignore-scripts \
    --no-audit --no-fund --no-update-notifier --logs-max=0
  cd "$work/src"
  if [ "$variant" = optimization-tree ]; then
    run_tree_python() {
      env -i PATH="$work/bin:/usr/bin:/bin" HOME="$work/home" TMPDIR="$work/tmp" \
        GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL='' \
        MYINFRA_AGENT_TOOLS_PROFILE=optimization-tree "$PY" -EsB "$@"
    }
    run_tree_python -c '
import unittest
suite = unittest.defaultTestLoader.loadTestsFromNames([
    "tests.test_integration_agent_tools_tree",
    "tests.test_integration_agent_tools.PreflightTests.test_only_explicit_complete_profile_changes_the_pins",
])
r = unittest.TextTestRunner(verbosity=2).run(suite)
if not r.wasSuccessful() or r.testsRun != 4 or r.skipped:
    raise SystemExit("Incomplete tree checks")
'
    run_tree_python -m agent_framework.integration.agent_tools.tree > "$work/trial.json"
    git diff --exit-code HEAD
    echo "本次轨迹在 $work/trial.json，版本和预检在 $root/.."
    exit 0
  fi
  if [ "$variant" = edit-rollback-confirmed ]; then
    env -i PATH="$work/bin:/usr/bin:/bin" HOME="$work/home" TMPDIR="$work/tmp" \
      GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL='' \
      PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "$@" "$PY" -B \
      -m tests.test_integration_agent_tools_rollback > "$work/rollback.json"
    git diff --exit-code HEAD
    echo "回退两例记录保存在 $work/rollback.json"
    exit 0
  fi
  if [ "$variant" = profile-search ] || [ "$variant" = edit-rollback ]; then
    env -i PATH="$work/bin:/usr/bin:/bin" HOME="$work/home" TMPDIR="$work/tmp" \
      GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL='' \
      PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "$@" "$PY" -B \
      -m tests.test_integration_agent_tools_search > "$work/search.json"
    echo "搜索专测记录保存在 $work/search.json"
  fi
  env -i PATH="$work/bin:/usr/bin:/bin" HOME="$work/home" TMPDIR="$work/tmp" \
    GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL='' \
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 "$@" "$PY" -B -c '
import unittest
suite = unittest.defaultTestLoader.discover("tests")
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or not result.testsRun or result.skipped:
    raise SystemExit("Incomplete client regression")
'
  git diff --exit-code HEAD
)
```

选择 `VARIANT=grant-count`、`VARIANT=grant-select` 或 `VARIANT=profile-search` 各执行一次以上命令。接线专项用 `"$PY" -B -m unittest discover -s tests -p "test_integration_agent_tools*.py" -v` 在上述副本与相同环境执行。核对主组合 27 项、两种 grant 组合各 28 项、profile-search 31 项是否实际运行。profile-search 需要 #42 的宿主和搜索专测、#34 的四份专测、#44 的 `tests/test_source_runtime.py` 和 #29 的 `skills`、`tests/test_kernel_util.py` 同树存在。

在完整依赖的 profile-search 副本中单独复查两项搜索测试，第二条命令在跳过或失败时返回非零。

```sh
MYINFRA_AGENT_TOOLS_PROFILE=profile-search "$PY" -B -m unittest -v tests.test_integration_agent_tools_search
MYINFRA_AGENT_TOOLS_PROFILE=profile-search "$PY" -B -m tests.test_integration_agent_tools_search
```

八个场景中只有 valid 进入搜索。测试宿主把合成轨迹的 7 次调用、50 微秒累计内核时长投影为 `count=7`、`duration_ms=0.05`。该时长与微型 CPU 进程的往返耗时分别记录。原始字段被过滤、无授权、缺记录、读失败等场景各自保留停点。脚本模型和原生配置协议探针只验证离线流程，不能证明真实模型、设备性能或正式验收。

设置 `VARIANT=host` 或 `VARIANT=host-selection` 复跑来源不符的对照。完整依赖命令遇到跳过会退出非零。可在对应副本的同一环境单独运行 `"$PY" -B -m unittest discover -s tests -p test_optimizer_tools_host.py -v` 以及 `(cd agents/api-optimizer && "$NODE" --test test/*.test.js)`，分别核对授权与 API 包。不要把这些分项重复加入完整回归总数。

## continuous-loop 集成候选

本组只交源码与隔离 CPU 复验。**禁止将本候选用于实际任务。** 仅专责运行方可决定部署。断联排空时，固定核心尚无暂停派发接口。API 版对部分拒绝仍返回 pending，未决保留原号，不能重发、推定退款或判作恢复成功。

首版入口固定在 `034ed9ac1aee46653ecb233fc8d06dc8c2d46847`，对应 #42 `6a3d422860f28d164185e80554e0c78d5b755f51`。该版运行投影仍导入旧演练模块，只有 repos 时在读取 configs 处阻断。重现首版须从该提交提取入口和清单。本版仅更新 #42 为 `7a3a5d777620c61b7c09d913f66b6fea9218ef21`。保持此前十组及其他来源不变。不得在已运行的目录中切换。

先核两个基点的 255 份累计文件，再核明确选择的投影。摘要覆盖路径、模块、模式、blob 和内容，固定在 versions.json。两组均排除其他测试和旧控制器脚本，保留 A0 冻结核验所需文件。筛选后的独立快照不额外载入试点提交。

| --projection | 总数 | #31 | #42 | 用途 |
| --- | ---: | ---: | ---: | --- |
| runtime | 158 | 17 | 8 | 直接调用同版 preflight()，不含宿主演练模块与测试入口 |
| entry | 167 | 20 | 14 | 另加三份 API 测试脚本、宿主持续模式专测与五份离线辅助文件 |

在有批准对象的项目根，使用本次外部固定的 ENTRY、对应 projection 和各自的 MANIFEST_SHA256。下面仅做独立预检与 A0。预检须有 13 份匹配来源，缺真实部署仍拒绝。只读版本另按前文的只读导出命令增加相同的 --projection，不带 --check。

```sh
ROOT=$(python3.11 -IBS integration/local_bundle/bundle.py --entry "${ENTRY:?}" \
  --variant continuous-loop --projection "${PROJECTION:?}" \
  --expect-manifest-sha256 "${MANIFEST_SHA256:?}" --check) || exit 1
```

下列命令只在全新可写 entry 副本执行。使用前文离线流程在独立 venv 安装已核的 Python 3.11、MCP 2.3.0 和 jsonschema，使用 Node 24、npm 11 和 #31 原锁。每次使用新的空 HOME、临时目录、空配置和已核公开包缓存副本。PY、NODE、NPM_CLI 为绝对路径，BIN 只含固定 Node 可执行文件或其链接。禁止继承控制端环境。不要在只读版本、实际站点或运行状态中安装或复验。

```sh
(
  set -eu
  test "$PROJECTION" = entry
  cd "$ROOT/agents/api-optimizer"
  env -i HOME="$WORK/home" TMPDIR="$WORK/tmp" PATH="$BIN:/usr/bin:/bin" \
    NPM_CONFIG_USERCONFIG="$WORK/empty-user" NPM_CONFIG_GLOBALCONFIG="$WORK/empty-global" \
    "$NODE" "$NPM_CLI" ci --cache="$WORK/cache" --offline --ignore-scripts \
    --no-audit --no-fund --no-update-notifier --logs-max=0
  cd "$ROOT"
  run_loop_check() {
    env -i HOME="$WORK/home" TMPDIR="$WORK/tmp" PATH="$BIN:/usr/bin:/bin" \
      GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL='' \
      MYINFRA_AGENT_TOOLS_PROFILE=continuous-loop "$PY" -EsB "$@"
  }
  run_loop_check -m unittest -v tests.test_integration_agent_tools_loop
  for mode in boundaries reconnect rejected; do
    run_loop_check -m tests.test_integration_agent_tools_loop "--$mode" > "$WORK/$mode.json"
  done
  run_loop_check -m tests.test_integration_agent_tools_loop > "$WORK/basic.json"
  run_loop_check -m tests.test_integration_agent_tools_loop --read > "$WORK/read.json"
)
```

边界检查分列站点授权、根未封存与执行回执查账。断联和拒绝两项经同版 main 与 Deployment，替换传输和站点边界，使用原控制器、MCP 服务及合成仓库。核对同树恢复是否实际新增派发、原预约是否只结算一次。拒绝专项须核原账本、未决领取、兄弟释放和零重发。测试命令退出 0 只说明相应断言成立，合成拒绝不能解释实际 HTTP 状态或费用。

基础与读专项各自单次启动并重开终态。分别核根封存、首批两个同父节点、分支失败与兄弟进程的时间窗、两次耗尽后补充、真实派发和开算、按号读回以及模型请求与预约。读专项须同时核准父版本和领取号。保留各自的首次快照上界和原始分页，不固定抽样帧数。两项使用测试 Session、脚本应答、合成工作量和真实本机 CPU 进程，不证明由 Deployment 处理断联重派、实际项目授权、正式取证或站点加载。

## continuous-pause 隔离复核

此组在 continuous-loop 上仅更新 #46 和 #42，不改原组。用本次固定 ENTRY 与相应清单的外部摘要，按前节命令将 --variant 和 MYINFRA_AGENT_TOOLS_PROFILE 同时设为 continuous-pause。投影数量不变，完整摘要独立。只在 entry 临时副本离线安装依赖，按前文定义隔离函数并修改其中的选择名后逐次执行。

```sh
for mode in rejected reconnect interrupt read; do
  run_loop_check -m tests.test_integration_agent_tools_loop "--$mode" > "$WORK/pause-$mode.json"
done
```

拒绝及恢复经同版 main、Deployment、优化控制器和 MCP，发送与站点使用测试边界。核对暂停后在途封存、新派发与重新排队、原号请求和树内预算。排空后还要核对控制器原账本。保留未决，禁止重发、补号或推定退款。中断与读取使用隔离 Session，前者检查停止及撤权，后者核对两次补充及父版本读权。这里未验证实际站点、费用或正式终审。需复现部署包时另核同版 runtime 的只读导出、固定解释器与依赖，禁止使用测试包或覆盖正在运行的状态。

## continuous-diagnostic 的独立目录和复验

仅在 continuous-pause 上更新 #31 与 #42。先校验 255 个累计文件，再按各自摘要导出 158 个 runtime 文件和 167 个 entry 文件。两份包各用独立私有父目录，目录内 src 和 node_modules 并列。源码中不允许有遮蔽依赖的 node_modules。此布局只用于本选择。不要修改旧包、原账本或已封存目录。

按本版外部锁分别设置 ENTRY、RUNTIME_SHA256 和 ENTRY_SHA256。下列命令在项目根运行，要求具备已批准的全部本地对象。WORK 为项目外新建的私有临时目录，含前文的空配置、空 home、tmp、已核公开缓存副本 cache 和仅供本次使用的空目录 frozen。解释器、工具和依赖版本沿用上文，Node 固定 24。运行版仅导出只读源码，部署方在另一个全新目录按锁验证 209 个包后再合并封存，另存依赖清单。模型会话、工作目录、站点和授权均由独立部署方管理。

```sh
set -eu
umask 077
R=$(python3.11 -IBS integration/local_bundle/bundle.py --entry "${ENTRY:?}" \
  --variant continuous-diagnostic --projection runtime \
  --expect-manifest-sha256 "${RUNTIME_SHA256:?}" --read-only-parent "$WORK/frozen")
E=$(TMPDIR="$WORK/tmp" python3.11 -IBS integration/local_bundle/bundle.py --entry "$ENTRY" \
  --variant continuous-diagnostic --projection entry \
  --expect-manifest-sha256 "${ENTRY_SHA256:?}" --check)
(
  cd "$E/agents/api-optimizer"
  test ! -e "$E/../node_modules"
  env -i HOME="$WORK/home" TMPDIR="$WORK/tmp" PATH="$BIN:/usr/bin:/bin" \
    NPM_CONFIG_USERCONFIG="$WORK/empty-user" NPM_CONFIG_GLOBALCONFIG="$WORK/empty-global" \
    "$NODE" "$NPM_CLI" ci --cache="$WORK/cache" --offline --ignore-scripts \
    --no-audit --no-fund --no-update-notifier --logs-max=0
  mv node_modules "$E/../node_modules"
  cd "$E"
  for mode in rejected reconnect; do
    mkdir -m 700 "$WORK/$mode"
    env -i HOME="$WORK/$mode" TMPDIR="$WORK/$mode" PATH="$BIN:/usr/bin:/bin" \
      GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_ALLOW_PROTOCOL='' \
      MYINFRA_AGENT_TOOLS_PROFILE=continuous-diagnostic \
      "$PY" -EsB -m tests.test_integration_agent_tools_loop "--$mode" > "$WORK/$mode.json"
  done
)
```

核对两份包的 13 项来源和宿主依赖。拒绝专项使用真实控制器 CLI、合成传输与测试站点，核对末笔预约在汇总前后均阻断，保留未决，按原号查询。控制器 reconciliation_required 退出 1 和宿主拒绝重开退出 2 分列。断联专项核对原库原号、同意图重放、结清后才新增子节点派发。两项均不推断真实费用、站点或正式取证结果。

## 2026-12-14 的持续优化组合

使用显式选择 `continuous-20261214`。旧选择与在途任务的绑定保持不变。
相对 `continuous-diagnostic`，一次更新 #31、#34、#37、#42 和 #46，固定提交见
[versions.json](versions.json) 的 `comparisons.sync`。#34 和 #46 此次仅更新测试与文档，
因此只比较运行源码不能确认完整版本。导出器先核对 260 个累计文件，再检查
160 个运行文件或 169 个演练文件。控制器私有提案读取和已接收请求的恢复逻辑
均在运行投影内，站点和模型替身只供演练。

如合并后分支已清理，完整克隆内可从 GitHub 的 PR 引用补齐缺失提交。仅在导出前
获取对象。执行阶段保持离线，以交付记录中已批准的入口提交和清单摘要为准。

```sh
for id in 25 27 29 31 32 34 35 36 37 38 39 40 41 42 43 44 46; do
  git fetch --no-tags origin "refs/pull/$id/head:refs/myinfra/pr/$id" || exit 1
done
```

在前一节的独立目录流程中把两处 `--variant` 和环境变量
`MYINFRA_AGENT_TOOLS_PROFILE` 一并设为 `continuous-20261214`，并使用该入口自己的
`RUNTIME_SHA256` 和 `ENTRY_SHA256`。保留 `--check` 和原有依赖隔离。
先确认两份 `preflight.json` 各 13 项来源全部匹配且缺少真实授权时仍拒绝启动。
在演练目录用同一隔离命令执行 `--rejected`、`--reconnect`、`--boundaries`、
`--interrupt`、`--read` 和 `--lost`，每次新建独立状态目录。结算、站点执行和正式
终审权限必须另行验证。回退时从原入口和原清单重新导出，禁止更换在途任务的锁。
