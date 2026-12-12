# MyInfra A0

A0 通过同一个 MyInfra MCP 工具调用 L40-FRP 的冻结探针。探针在无网络的 `bwrap` 中加载固定提交的 vLLM 和 TRL 临时 Git 工作树，从基线只读挂载 vLLM 的 `.abi3.so`，在唯一可见的 L40 上执行固定种子的 BF16 前向、梯度和一次权重更新，逐比特对照 CPU 参考。站点执行器在沙箱外复核裁判摘要，并将结果写入 SQLite。API 和 Codex 驱动只接收工具回执，控制器从站点账本读取最终证据。

控制器使用 Python 3.11+。站点使用现有 `myinfra` 环境与 `mcp==2.3.0`。Codex CLI 使用控制器本机认证。默认 Responses API 使用控制器的 `OPENAI_API_KEY`。显式指定服务商配置时只使用 `MYINFRA_API_KEY`，两者互不回退。只有冻结探针进入 GPU 沙箱，模型调用和 SSH 均在控制器侧。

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

Codex 续跑使用原来的 `--job-id` 和 `--resume '<session_ref>'`。使用 API 查询已完成的同名尝试时直接返回站点结果，`session_ref` 为空，不会产生新的模型调用。要运行新探针，请使用新的尝试 ID。Codex 的诊断日志位于本机 `.a0/`，证据和站点日志位于 L40-FRP 的 `/data/lch/Projects/MyInfra/artifacts/a0/`。

### 选用其他 Responses 服务

先通过控制器的环境注入 `MYINFRA_API_KEY`。用 `--api-config <path>` 读取受信任的本地 TOML，或用 `--api-config -` 从标准输入读取。私有配置和密钥均留在仓库外，勿把密钥写进 TOML、命令行或日志。使用标准输入时只传入服务商配置。

```sh
cat "$MYINFRA_PROVIDER_FILE" | .venv/bin/python -m agent_framework.a0 api \
  --ssh "$MYINFRA_A0_SSH" --deployment "$MYINFRA_A0_DEPLOYMENT" --api-config -
```

控制器根据 `model_provider` 选择 `model_providers` 下的同名表。该表须指定 HTTPS 的 `base_url` 和 `wire_api = "responses"`。请求会追加 `/responses`，使用顶层 `model` 和可选的 `service_tier`。`--model` 可以覆盖模型名。控制器不会跟随重定向，也不会向模型发送 SSH 参数或本地配置文件。无密钥时停止在模型请求和站点领取之前。模型请求失败或工具请求无效时，已领取的会话不会执行探针。显式取消仍通过 `cancel --job-id` 请求。

控制器与站点需使用同一版本。控制器在发模型请求前，通过同一条 MCP 连接原子领取尝试 ID。站点先写入账本并持有对应锁，再允许一次模型请求和该会话内的一次探针。匹配的在途重放返回账本的 `running`，`session_ref` 为空。其他驱动无法接管该 ID。对端不支持领取、身份不匹配或状态不可确认时，控制器会中止请求。

取消和探针超时均由站点执行器回收进程组。进程中断且站点锁已释放时，下次查询状态会把遗留的 `running` 记录结算为 `failed_retryable`，已请求取消的记录结算为 `cancelled`。领取后模型请求超时或断连，也保留该 ID 的账本记录。同一 ID 再次运行只读取记录。若本次计费状态不明，请先核对账本和服务商，再决定是否使用新 ID。回显的 `audit_ref` 指向站点上的日志目录。

本地回归测试命令为 `.venv/bin/python -m unittest discover -s tests -v`。
