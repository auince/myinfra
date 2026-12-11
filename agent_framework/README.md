# MyInfra A0

A0 通过同一个 MyInfra MCP 工具调用 L40-FRP 的冻结探针。探针在无网络的 `bwrap` 中加载固定提交的 vLLM 和 TRL 临时 Git 工作树，从基线只读挂载 vLLM 的 `.abi3.so`，在唯一可见的 L40 上执行固定种子的 BF16 前向、梯度和一次权重更新，逐比特对照 CPU 参考。站点执行器在沙箱外复核裁判摘要，并将结果写入 SQLite。API 和 Codex 驱动只接收工具回执，控制器从站点账本读取最终证据。

控制器使用 Python 3.11+。站点使用现有 `myinfra` 环境与 `mcp==2.3.0`。Codex CLI 使用控制器本机认证，Responses API 从控制器的 `OPENAI_API_KEY` 读取凭证。只有冻结探针进入 GPU 沙箱，模型调用和 SSH 均在控制器侧。

## 启动和查询

从仓库根目录运行。部署路径指向站点上包含 `agent_framework/` 的目录。该站点的 SSH 主机密钥需已登记。

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r agent_framework/requirements.txt

# 通过新的独立目录部署，不覆盖共享仓库或环境
export MYINFRA_A0_SSH=user@47.108.74.84
export MYINFRA_A0_DEPLOYMENT=$(ssh -p 6012 -o BatchMode=yes -o StrictHostKeyChecking=yes "$MYINFRA_A0_SSH" \
  'mktemp -d /data/lch/Projects/MyInfra/.a0-release.XXXXXXXX')
rsync -a --exclude='__pycache__' -e 'ssh -p 6012 -o BatchMode=yes -o StrictHostKeyChecking=yes' \
  agent_framework "$MYINFRA_A0_SSH:$MYINFRA_A0_DEPLOYMENT/"
```

```sh
# 通过 Responses API 触发
.venv/bin/python -m agent_framework.a0 api --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" --model '<Responses API 模型 ID>'

# 通过 Codex 触发，--codex 可指定本机 CLI 的路径
.venv/bin/python -m agent_framework.a0 codex --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" \
  --cwd /Users/auince/Documents/ChatGPT/antigravity-use

# 查询或取消。将 status 替换为 cancel 发出取消请求
.venv/bin/python -m agent_framework.a0 status --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" --job-id '<attempt UUID>'
```

Codex 续跑使用原来的 `--job-id` 和 `--resume '<session_ref>'`。同一尝试 ID 重复调用会返回已落账结果。需要再次执行 GPU 探针时使用新的尝试 ID。Codex 的诊断日志位于本机 `.a0/`，证据和站点日志位于 L40-FRP 的 `/data/lch/Projects/MyInfra/artifacts/a0/`。

取消和探针超时均由站点执行器回收进程组。进程意外中断后，以同一尝试 ID 重连会将原尝试记为可重试故障，确认状态后可以用新的尝试 ID 重跑。回显的 `audit_ref` 指向站点上的日志目录。

本地回归测试命令为 `.venv/bin/python -m unittest discover -s tests -v`。
