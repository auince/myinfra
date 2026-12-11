# MyInfra 开发约定

开发前阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 和对应的 GitHub Issue。先在 Orca 的 infra 工作树从 `origin/main` 创建 `<type>/<issue>-<slug>` 分支。将提交推送到 L40 对应的 `incoming/` 引用，由 L40 在同一提交上测试并向 GitHub 发布任务分支。所有实现、文档和修复经对应 PR 集成到 `main`。PR 关联 Issue 并记录 L40 测试结果。涉及 GPU、数值验收或站点执行时，附实机工件引用和裁判摘要。使用 squash merge。
