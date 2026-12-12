# myInfra 场景能力对照

API 控制器只负责受限源码优化。原生 Codex 的会话、决策和实际工具服务独立部署。

| 能力 | API 入口行为 | 依赖或边界 |
| --- | --- | --- |
| 会话与模型 | Pi 1.10.0 的 `createAgentSession`、内存 `SessionManager`、内存凭证和自定义 Responses 提供方。每轮搜索有独立 Pi 会话，跨轮由控制器带入记录 | 使用非流式 Responses 和单次函数选择，要求返回有效 `call_id`。不加载登录、本机配置、上下文文件、模板或扩展 |
| 工具路由 | 标准 MCP SDK 1.32.2 通过 stdio 初始化、分页发现、按服务 schema 验参。只展示列目录、读源码、提议修改、更新计划、停止搜索和有权限的技能读取 | SDK 不依赖 Pi CLI 默认 MCP 扩展。屏蔽 shell、任意写、其他作业、裁判和证据写入。模型每次只能选一个动作 |
| 分层指令、计划和纠正 | 按显式的根目录到模块顺序组装项目指令。模型 `update_plan` 只更新自身计划。`steer` 独立排队，持久保存新的目标、用户计划和约束 | 仓库指令由宿主先选择和脱敏，不自动遍历工作树或全局配置。会话不读系统技能 |
| 压缩与配对 | 付费前按窗口和剩余预算压缩。固定保留目标、指令、纠正、计划、阶段、原始和最佳、当前构建与证明、最近失败、待办和预算。成对淘汰较旧的调用和结果，保留近期摘要与哈希 | 证据号可在服务核实。截断片段的哈希只用于关联，可指定起始行重新读。固定信息单独超限则停止，不截掉纠正 |
| 进程恢复 | 已确认读结果按调用号和有界片段恢复。持久化未决请求，先核实身份和源版本。计划、授权、模型请求与工具回执分开处理 | 同机私有目录互斥。无法推断远方是否收费。服务无可验证回执就停下，模型未知请求不重发 |
| 内置方法 | 普通任务按 `skills_list()` 当前授权展示编号与摘要。模型按剖析选择一项后才调用 `skills_read(skill_id)`，后续请求和恢复前复核授权 | 服务负责站点范围。只传编号，不预取正文或执行脚本。内置项不能提供历史改法或用于经验反馈 |
| 经验发现 | 开发任务按授权在启动和切换热点时使用 `recipe_match(query?,limit?)`。任务 `skills` 明确点名 `recipe:` 项后按授权索引读正文，其他匹配由模型决定是否读 | `skills_read(skill_id)` 只传编号。具体改法还要求受信条件和构建指纹一致、本轮复测、授权反馈及独立比较。失权、变版、无功能可从零搜索。盲测和未指定用途的任务禁用历史经验 |
| 每轮复盘 | 用模型选择的方法、瓶颈、失败原因、验证流程生成短候选，经 `recipe_register(request_id,evidence_ids,lesson)` 登记。明确采用的条目再通过 `recipe_feedback(request_id,skill_id,version,evidence_ids)` 反馈本轮证据 | 只给出候选，纠正、推广和持久化由独立服务审核。无通用技能脚本执行、全局修改、跨域检索或自动推广。四个接口直接使用约定名 |
| 监督与验收 | 按当前最佳剖析，一次处理一个瓶颈。回退、无收益、候选、计时和检查均入逐轮记录。基准不随轮次变化 | 实际安装、进程证明、独立比较、外部终审和 REAL_PATH 验证依赖其他组件。未执行真实 Codex、模型、框架或 GPU |
| 部署范围 | CLI、JS 接口、事件输出，脚本化离线回归 | 未实现完整 Codex 交互终端、通用多智能体调度、跨主机锁、后台 SSH 作业、外部修复循环和其他 CLI 驱动。未宣称完成整个 #20 |

## 参考实现

独立实现行为，未复制或运行下列项目代码。

- [Pi SDK](https://docs.pi.dev/latest/sdk) 和 [Pi MCP](https://docs.pi.dev/latest/mcp) 说明会话和内置扩展的接入方式。实际接口以锁定版本和离线集成为准。
- Codex 的[项目指令](https://github.com/openai/codex/blob/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/core/src/agents_md.rs)、[压缩](https://github.com/openai/codex/blob/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/core/src/compact.rs)、[历史管理](https://github.com/openai/codex/blob/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/core/src/context_manager/history.rs)、[工具路由](https://github.com/openai/codex/blob/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/core/src/tools/router.rs)和[技能选择](https://github.com/openai/codex/tree/640a5d9e2442628656617620ff45059c2c2aacc2/codex-rs/skills/src)用于核对会话边界。
- [Hermes 技能管理](https://github.com/NousResearch/hermes-agent/blob/778d3a03ad9d1ad9ddb6b18c9dbbaedb44e2c6dc/tools/skill_manager_tool.py)用于核对复用、修改与隔离。此入口将修正提交给服务审核。
- ResearchBoost-Agent 的[优化方法](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/docs/methodology.md)、[裁判](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/docs/judge.md)、[目标](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/goal/README.md)和[技能](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/f55512babed53dbe80f81c76eebcbf94b439b44a/skills/README.md)用于核对原始参照、单轮记录和外部终审边界。
