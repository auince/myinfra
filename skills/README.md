# 按任务查询优化方法

## 训推循环选卡

`agent_framework.task_skills.SkillCatalog` 在每次运行开始时读取通用卡和 `tasks/` 下的任务卡。角色指令固定，适配器声明实际负载、质量约束和计分依据。卡片只提供可验证的方法，不能扩展任务权限或更改裁判。

总控可以在首波规划前请求正文。

```json
{"action":"load_skills","director_skills":["tiered-profiling"],"reason":"先核对测量窗口"}
```

- `director_skills` 用于总控。`optimizer_skills` 是分支的默认选择。分支的 `skills` 可以替换默认值，显式 `[]` 清空选择。
- `roles` 规定卡片适用的角色。未知名称、角色不匹配和超出预算的卡片会产生反馈。每次选择默认最多 6 张，共 24,000 字符，超长卡片不截断投递。
- 每次运行使用同一份目录快照并记录所选正文摘要。新建、改写或撤回任务卡后，请在下一次运行核对变更。
- 显式 `targets` 限制模型可查阅的源文件和可提交的修改。运行依赖仍需由执行环境加载。省略该参数才允许在包范围内探索。站点敏感文件应存放在挂载目录之外。

## 内核工具索引

`index.json` 是内核工具的固定索引。六张通用卡覆盖四层剖析、内核分析、行动阶梯、测量、数值验证和融合模式。两张站点卡分别服务 vLLM 推理和 TRL GRPO 训练。版本 2.0 的索引由 `agent_framework.skills_loader.INDEX_SHA256` 固定，正文和声明脚本以文件 SHA-256 标识修订。每次变更先复核内容和作用域，再同步更新索引中的文件摘要与加载器中的索引摘要。不要从运行时可写目录重新生成信任值。

## 接入 #19

受信启动器为每次尝试绑定 `SkillContext`，从同一个授权来源实时查询 `SkillGrant`。四个上下文字段必须与当前授权完全一致。允许名单为空、授权撤回、上下文失效时停用。切换尝试后让旧回调立即返回 `None`，新建绑定新上下文的后端。任务阶段和名单由受信端确定，均不接受客户端传入。

- 通用卡仍需显式授权。站点卡还要求 `l40-frp` 或 `l40-frp@r1` 和对应的 `pilot-vllm-infer` 或 `pilot-trl-grpo`。本版保守限定在 S4–S6，待项目方确认。站点版本依据 `docs/00` 的 Torch、vLLM、TRL 基线，仅核对项目记录。调用方需复核现场环境后授权。
- `skills_list({})` 只读经核验的索引，返回 `data.skills` 中的 `skill_id` 和 `summary`。列表不证明正文已部署。`skills_read({"skill_id": ...})` 再次筛选，校验指定卡片及其声明脚本，返回 `data.content`。没有权限或索引损坏时返回 `unavailable`。有效授权下，越权和未知 ID 都返回 `not_found`。额外授权参数返回 `invalid_arguments`。服务把 `recipe:` 请求单独路由给经验后端，内建卡不读取经验库。
- 内核适配器只接收 `request_id` 和 `evidence_id`。#19 核对本次已验证构建及 profile 证据，由受信 `resolve_profile(evidence_id)` 再核对当前尝试、工件归属、内容摘要和测量窗口，返回 `analyze_trace` 的关键字参数字典，至少包含不可变离线文件的 `trace_path` 与整数 `device`，未授权返回 `None`。不得将客户端路径或任意选项转发给解析器。成功只公开有限数字和布尔值 `data.summary`，包括 `plateau_unverified=True`。无效证据返回 `invalid_evidence`。#19 会过滤具体原因，详细原因留在本地诊断中。
- #19 集成方将下例的 `skills` 和 `kernel` 注入同一 `Adapters(skills=skills, kernel=kernel, ...)`。原生 Codex 和 API 共用同一服务。此分支只做 Python 接口自测，没有启动服务或客户端。

在仓库根运行以下示例。固定授权仅供临时自测，生产由受信回调替换。

```sh
python3.11 -B -S - <<'PY'
from importlib import import_module
from agent_framework.skills_loader import SkillContext, SkillGrant, SkillsBackend
context = SkillContext("demo", "l40-frp@r1", "pilot-vllm-infer", "S4")
grant = SkillGrant(context, frozenset({"action-ladder", "l40-vllm-fast-paths"}))
skills = SkillsBackend("skills", context, lambda: grant)
print(skills.call("skills_list", {}))
print(skills.call("skills_read", {"skill_id": "action-ladder"})["ok"])
print(skills.call("skills_read", {"skill_id": "l40-trl-grpo-fast-paths"}))
grant = None
print(skills.call("skills_read", {"skill_id": "action-ladder"}))
analysis = import_module("skills.kernel-utilization-analysis.scripts.kernel_util")
kernel = analysis.KernelBackend(lambda evidence_id: None)
print(kernel.call("kernel_util_analyze", {"request_id": "r", "evidence_id": "absent"}))
PY
```

## 投递与撤销

在可信进程内从只读项目根调用 `skills.install(private_home / "skills")`。可传 `names` 进一步缩小名单。目标必须是调用方独占的真实空目录、尚不存在的目录或此函数管理的专用目录。每次刷新先撤去旧目录，再从授权集合重建卡片、声明脚本及过滤索引。旧版无标记的目录会被拒绝，请为此类任务分配新的独立 HOME。遇到任何错误均不得挂载旧 HOME 或继续启动。过滤索引供文件消费者使用，不能替代受信源索引。

#14 负责停止旧消费者、重装每个目标、只读挂载和销毁旧任务环境。撤权时在消费停止后重新调用 `install`，回调返回 `None` 会移除已管理目录。文件投递无法撤销进程已读入的副本。勿向客户端暴露原始卡库或本地加载器的参数。底层 `list_skills`、`read_skill` 和 `install_skills_to_home` 仅供受信 Python 调用方传入同一时刻的 `context` 与 `grant`。单独的旧 `site_id` 不授予访问权。

## 离线复跑

```sh
python3.11 -B -S -m unittest discover -s tests -p test_skills_loader.py -v
python3.11 -B -S -m unittest discover -s tests -p test_kernel_util.py -v
python3.11 -B -S -c 'from agent_framework.skills_loader import audit_skills_no_leakage as check; print(check("skills", strict=True))'
```

维护者审计会读取正文。它只检查已列模式、元数据和版本一致性，仍需人工审查答案泄漏。内核字段和窗口约定见 [内核分析卡](kernel-utilization-analysis/SKILL.md)。空、缺失、损坏或筛选后无效的记录返回 `unverified`，CLI 退出 2。有效记录只提供诊断，平台期和正式验收需另行核对。
