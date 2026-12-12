# 框架源码版本

`agent_framework.source_revisions` 在每次尝试的私有目录保存 Git 对象、只读源码副本和跨仓库版本清单。API 优化 Agent 和原生 Codex 通过同一个工具服务使用它。工具发现、调用方审计、构建证明和性能裁决由上层负责。

## 本地复跑

在项目根目录用 Python 3.11 和系统 Git 运行。需要支持 `flock`、原子重命名和文件权限的本地文件系统。模块只依赖标准库。

```sh
python3.11 -B -m unittest discover -s tests -p 'test_source_revisions*.py' -k RevisionTreeTest -v
python3.11 -m unittest discover -s tests -p 'test_source_revisions*.py' -k legacy_git -k sha256 -k overlapping -v
python3.11 -m unittest discover -s tests -p 'test_source_revisions*.py' -k submodule -k gitlink -v
python3.11 -m unittest discover -s tests -p 'test_source_revisions*.py' -v
python3.11 -m unittest discover -s tests -v
python3.11 -c 'from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))'
```

`tests/test_source_revisions.py` 自动创建临时 Git 仓库。两个示例包各含一个输出数字的 Python 文件。下表是 `test_multirepo_history_checkout_and_new_process_reads` 在独立 Python 进程中检查的值。

| 步骤 | 操作 | 示例 vllm | 示例 torch |
| --- | --- | ---: | ---: |
| 0 | 记录两个指定提交 | 0 | 0 |
| 1 | 修改 vllm | 1 | 0 |
| 2 | 修改 torch | 1 | 2 |
| 3 | 恢复步骤 1 | 1 | 0 |
| 4 | 恢复步骤 0 | 0 | 0 |
| 5 | 恢复步骤 2 | 1 | 2 |

测试逐步核对父提交、树、保留引用、旧目录和原仓库指纹。另有并发读写、子模块、越界、钩子、脏目录、部分写入、提交后进程退出和跨仓库发布中断用例。示例没有安装或编译真实框架，没有运行模型、GPU 负载或正式裁判。

## 系统 Git 兼容性

SHA-1 仓库使用普通 `git init`。SHA-256 仓库显式请求 `--object-format=sha256`。两种格式都用 `git hash-object --stdin` 计算空 blob 的完整 ID，核对私有仓库、来源仓库和各子模块的实际对象格式。系统 Git 无法初始化 SHA-256 或对象格式不符时返回 `unavailable`，不会降级或截断提交 ID。

路径查询省略较新版本的 `--path-format`。服务以对应仓库目录解析相对路径，拒绝空值、多行和回显的选项，再核对工作树根、Git 管理目录、公共目录和对象目录的归属。测试使用临时普通仓库、独立 Git 管理目录、关联工作树和嵌套子模块。旧参数回显、退出码 129 和静默返回 SHA-1 的用例使用模拟。运行 `test_sha256_repository_or_explicit_rejection` 时，系统 Git 支持 SHA-256 则实测修改和检出，否则检查明确拒绝。并发读取用例独立使用 SHA-1。

## 服务接入

只允许可信服务构造上下文。传入尝试独占的绝对路径和本地非裸 Git 仓库根目录。每个仓库都需要系统 Git 支持的完整小写提交 ID。可配置 `source_roots` 收窄到指定源码目录，建议生产站点明确列出允许目录。

```python
from agent_framework.source_revisions import create_backend

def bind(task_id, run_id, attempt_id, state_dir, local_repo, pinned_commit):
    context = {
        "task_id": task_id, "run_id": run_id, "attempt_id": attempt_id,
        "state_dir": state_dir,
        "repos": {"torch": {"path": local_repo, "commit": pinned_commit,
                            "source_roots": ["torch", "aten", "c10"]}},
    }
    source = create_backend(context)
    return source.call, {**context, "resolve_revision": source.resolve_revision}
```

首次调用在锁内初始化，随后可在原仓库离线时重开同一配置。任务、轮次、尝试、基点或源码范围有变化时应另开状态目录。顶层原仓库可有脏文件、已暂存修改或移动中的分支。模块从固定提交对象建立私有浅仓库。缺失对象、未初始化的子模块、越界或悬空的符号链接会阻断导入。不会拉取远程内容、执行钩子、调用过滤器或展开 Git LFS 指针。

`call(tool_name: str, arguments: dict) -> dict` 返回 `{"ok": true, "data": {...}}` 或 `{"ok": false, "error": {"code": "...", "message": "...", "retryable": false}}`。配置无效时工厂抛出脱敏的 `SourceError`。上层应将未配置的能力报告为 `unavailable`。

| 操作 | 参数与返回 |
| --- | --- |
| `source_status` | 无参数。返回当前 `revision_id`、`repos`、操作、请求、父版本及回退目标。每个仓库只含 `repo_id`、`commit`、`tree`。 |
| `source_list` | `repo_id, revision_id, path?`。从固定树列出允许的 `entries`，每项含 `name, path, type`。省略目录表示根目录，最多 2048 项。 |
| `source_read` | `repo_id, revision_id, path, start_line?, max_lines?`。从第 1 行开始，默认 200 行，最多 1000 行和 64 KiB。返回 `content`、起止行、总行数和 `next_line`。 |
| `source_apply` | `request_id, repo_id, expected_revision_id, patch`。接受带 `a/`、`b/` 前缀的 Git unified diff，新增和删除可用 `/dev/null`。一次操作在指定仓库产生一个提交。 |
| `source_rollback` | `request_id, expected_revision_id, target_revision_id`。目标必须是本次尝试的历史快照。所有仓库都基于当前提交新增一个恢复提交，指向目标树，保留之前的提交。 |

两个写操作都返回发布后的版本信息。同一尝试中请求号在两个写操作间共享，限 1 至 128 个 ASCII 字符，须以字母或数字开头，可含 `_.:-`。同号同意图返回首次成功的快照，即使当前版本已推进。冲突返回 `request_conflict`。旧版本竞争失败返回 `revision_conflict`。需要新意图时先读取当前版本并使用新请求号。

读写只允许 `policy.py` 中列出的 UTF-8 源码类型和安全相对路径。默认在仓库内按扩展名和保护规则筛选。隐藏文件、Git 元数据、裁判、基准、测试、数据、符号链接和子模块内容不向 Agent 开放。每个文件最多 2 MiB，补丁最多 256 KiB 和 32 个文件。先用私有临时索引应用补丁，再比较实际树变化与声明的路径。模式变化、二进制内容、改名和复制指令会被拒绝。可信仓库和目录范围必须由站点审核，文件名规则无法识别任意嵌在源码中的敏感内容。

## 从已锁定的节点派生

单线任务继续按原方式调用 `create_backend`。使用 `optimization-tree-v1` 时，宿主给根的上下文增加 `tree_id` 和 `node_id`，为根与每个节点分配同一棵树专用目录下的同级绝对目录，末级名须与节点 ID 相同，例如 `nodes/root`、`nodes/A`、`nodes/B`、`nodes/A1`。每个目录由对应节点的运行与尝试独占。不要使用符号链接，禁止从客户端接受路径或父快照。

宿主保存根的 `source_status` 成功结果中的 `data`，将其中的 `revision_id` 作为调度基线。后续保存每次成功修改的 `data`。提案和分析通过调度核心的 `bound.call` 进行。领取到非空 `claim` 时，以 `claim["context"]` 中允许继续的 `parent_node_id` 和 `parent_revision_id` 生成后续提案。失败节点的后续提案可以指向可用祖先。实际派生使用宿主收到的执行作业和已封存的父节点回执。

```python
from agent_framework.source_revisions import derive_backend

def prepare_patch(job, node_dir, parent, receipt, edit_id):
    # 宿主已核验作业权限、租约和取消状态，并按树、节点和版本查到 parent 与 receipt。
    context = {k: job[k] for k in ("task_id", "tree_id", "node_id", "run_id", "attempt_id")}
    context["state_dir"] = str(node_dir)
    child = derive_backend(
        context, parent=parent, parent_node_id=job["parent_node_id"],
        parent_revision_id=job["parent_revision_id"], parent_snapshot=receipt,
    )
    change = job["proposal"]["change"]
    if change["kind"] != "patch":
        raise ValueError("Expected an authorized source patch")
    result = child.call("source_apply", {
        "request_id": edit_id, "expected_revision_id": child.baseline_revision_id,
        "repo_id": change["repo_id"], "patch": change["patch"],
    })
    if not result["ok"]:
        raise RuntimeError(result["error"]["code"])
    runtime_context = {**context, "resolve_revision": child.resolve_revision}
    return child, result["data"], runtime_context
```

仅宿主可调用 `derive_backend`。子节点继承父节点的仓库范围及目录限制。宿主须将 `parent_snapshot` 中的 `revision_id` 和完整 `repos` 与调度授权一起保留。派生时从父解析器核验固定版本，检查回执、任务、树及父节点身份。在父节点推进后仍可使用已授权的历史快照。子节点在独立目录中建立浅 Git 仓库和只读检出，复制固定的提交、树、子模块对象，不共享可写目录。发布子基线时保留父绑定，首条记录的 `parent_revision_id` 指向父节点的锁定版本。子基线的提交和树与父快照逐仓相同，`baseline_revision_id` 属于本节点。

构建和验证时使用返回的节点上下文及修改后的 `revision_id`。只有配置变化时可由宿主按白名单处理并直接使用节点基线。运行证据归属和成绩由执行器与调度核心核验。源码模块不认定证据或启动实验。若 B 失败，仅对 B 调用 `source_rollback`，传入当前版本和 B 的 `baseline_revision_id`。A1 可以同时从 A 的已锁定版本派生。

重启时从根按原绑定逐级调用，使用原始编辑请求号重放可获得原提交。若需读取最新状态，再查询对应节点的 `source_status`。同一目录不能改绑其他父版本或尝试。错绑、陈旧版本、证据不一致会被拒绝。每个节点持有独立对象和完整检出，宿主须预留磁盘容量。

## 只读子模块

首次导入按父树中的 `160000` gitlink 枚举子模块，最多嵌套 12 层。每个子模块都须已在本地初始化，支持内嵌 Git 目录和指向仓库内部或公共 Git 目录下 `modules/` 的 gitfile。子模块 HEAD 必须等于父树指定的提交。索引、工作文件、执行位和符号链接须与锁定树一致。额外文件（含已忽略文件）、缺失内容或需要工作区转换的内容会阻断导入。服务不替用户切换 HEAD 或清理原目录。

每次 `resolve_revision(revision_id)` 都从私有 Git 对象重新检查提交、根树和各级 gitlink，核对展开的只读内容。复用可信接口的 `repos[].submodules`，按相对顶层仓库的 POSIX 路径排序并扁平列出，无子模块返回空列表。以下为省略哈希和本地路径的单仓库示意。

```json
{
  "repo_id": "torch", "commit": "<顶层提交>", "tree": "<顶层根树>", "path": "<只读目录>",
  "submodules": [
    {"path": "vendor/lib", "commit": "<子提交>", "tree": "<子根树>"},
    {"path": "vendor/lib/deps/core", "commit": "<孙提交>", "tree": "<孙根树>"}
  ]
}
```

每项 `commit` 和 `tree` 均为完整对象 ID。构建端可用 `tree` 复核相应子树，按 `160000` 和 `commit` 核对父树。绑定来源仅限可信解析器。客户端参数、仓库配置里的同名字段和 `.gitmodules` 声明无法增加或修改绑定。公开工具不返回绑定或检出路径。子模块内文件不可经工具读写。

`test_nested_submodules_reverified_in_fresh_process_after_changes_and_recovery` 在双仓库六步演练中加入两级子模块，移走原仓库后用六个新进程分别解析快照。另有测试移走私有子模块对象包，确认即使导出内容完整，解析也会被阻断。测试范围止于源码版本接口，构建端须另行联调。

## 构建与恢复

仅向可信构建端注入 `resolve_revision(revision_id: str) -> dict`。它逐文件核对内容、模式和目录清单，返回该版本的状态，并在每个仓库项附加绝对路径 `path`。异常时抛出 `SourceError`，构建端应停止使用该版本。禁止将此方法注册为客户端工具或向客户端返回路径。

每个新提交有独立的只读目录，保留可执行位，无 `.git`、共享硬链接和移动 HEAD。历史版本一直可解析。构建层应将已验证目录只读挂载到隔离层或复制到独立构建目录，所有缓存、安装和编译输出写到其他位置。文件权限无法阻止同一系统用户主动改权限，源码服务的私有状态须与不可信进程隔离。重复解析会发现篡改，已运行的进程仍须由运行层重新加载和验证。

`state_dir/revisions/store/manifest.json` 保存绑定摘要、尝试身份、请求摘要和版本历史。每个版本的 SHA-256 覆盖尝试绑定、随机命名空间、父版本、操作和所有仓库的固定标识。清单校验用于发现损坏，写权限由可信服务独占。保留的 Git 提交可在私有 `git/<repo_id>` 仓库的 `refs/myinfra/<commit>` 下检查。完整检出按新提交占用磁盘空间，容量和保留期由站点管理。

1. 在尝试锁内登记请求摘要和提交时间，核对预期版本以及所有当前目录。新文件先写到私有 `stage`，生成提交后按 Git 树复核。
2. 在 `pending` 写入前中断，公开版本保持原值。下一次调用清理未发布目录。以同一请求和补丁重试可重建相同提交。新版本已经推进时需重新确认意图。
3. 在 `pending` 写入后中断，下一次调用先继续未完成的目录移动和 Git 引用登记，再通过原子替换清单一次发布整组版本。恢复无法完成时阻断访问。排除存储故障后以同一配置和请求重试，避免重复提交。
4. 若遇到 `dirty_workspace` 或清单损坏，应停止该尝试并从可信备份恢复受影响的状态。不要清除历史、手工推进版本或将临时目录交给构建层。测试覆盖进程中断和注入的 I/O 失败，未验证掉电后的磁盘持久性。

构建、数值或性能失败后，控制端保留失败记录并显式调用 `source_rollback`。源码服务不替裁判选择目标，也不会删除失败候选。
