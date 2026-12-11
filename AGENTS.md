# MyInfra 开发约定

开发前阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 和对应的 GitHub Issue。按 Issue 先后依赖选择任务，从最新 `origin/main` 创建 `<type>/<issue>-<slug>` 分支。所有实现、文档和修复经对应 PR 集成到 `main`。提交前运行相关测试，PR 引用 Issue 并记录验证结果。涉及 GPU、数值验收或站点执行时，附实机日志的引用和冻结裁判摘要。使用 squash merge，合并后清理已完成的任务分支。
