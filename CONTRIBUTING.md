# 开发流程

每个变更从 GitHub Issue 开始。Issue 记录交付范围、依赖关系和验收标准。先完成依赖，再从最新的 `origin/main` 为当前 Issue 开分支。

```sh
git fetch origin
git switch -c feat/3-vllm-baseline origin/main
git config --local core.hooksPath .githooks
git config --local pull.ff only
```

## 分支和提交

- `main` 是唯一长期集成分支，保持可运行。变更通过 PR 进入 `main`。
- 短期分支使用 `<type>/<issue>-<slug>`，其中 `type` 为 `feat`、`fix`、`docs`、`test`、`ci` 或 `chore`。一个分支和一个 PR 聚焦同一项 Issue。
- 独立任务可各用一个 Git worktree。若一项工作需要前置 PR，先等前置 PR 合并，再把分支同步到 `origin/main`。共享分支的更新应保留其他贡献者的提交。
- 提交和 PR 标题使用 Conventional Commits，例如 `feat(bench): record vLLM baseline`。每个提交聚焦一项可验证的变更。合并使用 squash，合并后删除任务分支。正式里程碑从 `main` 打版本标签。

## PR 和验收

- PR 指向 `main`，正文用 `Closes #<issue>` 关联对应分支的 Issue，写明改动、测试和必要的回滚方式。
- 合并前确认 GitHub Actions 中的 `PR policy` 和 `A0 tests` 均通过。安排独立审阅者时，先处理评审意见。涉及 GPU、数值契约或站点执行的改动，在 PR 中附 L40-FRP 工件引用和实机结果。
- 本地运行 `python3.11 -m unittest discover -s tests -v`。上述 `.githooks` 配置对每个新克隆执行一次，使本地 Git 拦截直接向远端 `main` 推送。GitHub 的保护状态以仓库规则页面为准。
- 凭证、运行日志、模型、数据集和生成工件留在各自的环境或工件存储。提交稳定引用、摘要和可重放配置。
- 回滚已合入的变更时，从 `origin/main` 创建修复分支并提交 revert PR。发布版本与基线证据保留可追溯的提交和工件 ID。
