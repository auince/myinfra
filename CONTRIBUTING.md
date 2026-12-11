# 开发流程

开发在 Orca 的 `infra` 工作树进行。L40-FRP 的 `/data/lch/Projects/MyInfra` 接收任务提交、验证并推送 GitHub。每个变更从 GitHub Issue 开始，Issue 记录交付范围、依赖和验收标准。

## 在 Orca 开发

先按 Issue 依赖从最新 `origin/main` 为当前任务开分支。短期分支使用 `<type>/<issue>-<slug>`，其中 `type` 为 `feat`、`fix`、`docs`、`test`、`ci` 或 `chore`。提交和 PR 标题使用 Conventional Commits，例如 `feat(bench): record vLLM baseline`。

```sh
git fetch origin
git switch -c feat/4-vllm-baseline origin/main
python3.11 -m unittest discover -s tests -v

# 提交后将当前分支交给 L40
branch=$(git branch --show-current)
git push l40 "HEAD:refs/heads/incoming/$branch"
```

一个分支和一个 PR 聚焦一项 Issue。并行任务可以各用一个 Git worktree。前置 PR 合并后，将当前任务分支同步到最新 `origin/main` 并重新交给 L40。共享分支更新保留其他贡献者的提交。

新增 Orca 工作树时，在该工作树内配置 `origin`、`l40` 和 `myinfra.role=orca`，并设置 `core.hooksPath=.githooks`、`pull.ff=only` 与 `push.default=nothing`。当前 Orca 工作树已配置。

## 在 L40 验证并发布

```sh
cd /data/lch/Projects/MyInfra
git pull --ff-only origin main
scripts/publish-l40 feat/4-vllm-baseline
```

发布脚本从 `incoming/<issue-branch>` 取出准确的提交，在临时工作树中准备 GitHub 推送。L40 的 Git hook 先检查测试工作树和待发布 SHA，再运行单元测试与冻结清单校验。涉及 GPU、数值契约或站点行为的 PR 另附 L40 实机工件和裁判摘要。失败后在 Orca 修复并重新提交。

L40 的 GitHub 推送使用该仓库专用的部署密钥。控制器在 GitHub 上创建 PR 和更新 Issue。凭证、运行日志、模型、数据集和生成工件留在各自的环境或工件存储。

## PR、合并与回滚

- PR 指向 `main`。正文用 `Closes #<issue>` 关联分支的 Issue，并记录 L40 测试结果和必要的回滚方式。
- 合并前检查 GitHub Actions 的 `PR policy` 和 `A0 tests` 均通过，并处理评审意见。GitHub 使用 squash merge，并自动清理已合并的 GitHub 任务分支。
- `main` 是唯一长期集成分支。当前私有仓库的 GitHub 套餐暂不支持服务端分支保护，当前通过 Orca 和 L40 的 Git hook、CI 检查和 PR 流程执行约定。
- 回滚已合入的变更时，从 `origin/main` 创建修复分支并提交 revert PR。版本标签与基线证据保留可追溯的提交和工件 ID。
