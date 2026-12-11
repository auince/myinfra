# MyInfra

面向高校课题组的推理与训练优化框架，以 L40-FRP 上的 vLLM 推理和 TRL GRPO 为首批试点。

A0 已在 L40-FRP 验证 Codex 经 MyInfra MCP 触发 GPU 0 的冻结 BF16 探针。站点执行器隔离源码工作树和设备，并将证据写入 SQLite。API 驱动已用测试响应验证到同一实机，真实 Responses API 验收和 B0 双试点基线在 GitHub Issues 中跟踪。

- [A0 安装、部署和验证](agent_framework/README.md)
- [试点设计与验收口径](docs/README.md)
- [开发流程与分支规则](CONTRIBUTING.md)
- [里程碑和任务依赖](https://github.com/auince/myinfra/milestones)
