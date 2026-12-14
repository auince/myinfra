# L40 上的 Qwen3-4B 图策略试点

对应 #8。目标为单卡 BF16、TP1、最大并发 4、最大上下文 2048 的 vLLM 流式解码。模型从三档并发的预填充、解码、排队和吞吐记录中选择图策略。可编辑的位置限于 vLLM 0.32 的 `VllmConfig.__post_init__`。候选写在私有实验目录，原始源码保持只读。

## 运行一次

站点需提前准备两份服务剖析、只读 vLLM 源码、独立 GPU 执行器和 API 个人配置。以下命令会调用一次配置的 Responses 模型并分配站点资源。工作目录必须是新路径。请求发送后若遇拒绝、超时或中断，先根据本地请求记录核对计费和进程状态。

```sh
python -B -m agent_framework.pilots.qwen3_loop.controller \
  --controller "$PRIVATE_CONFIG" --source "$VLLM_CHECKOUT" \
  --eager "$EAGER_PROFILE" --graph "$GRAPH_PROFILE" \
  --adapter "$TRUSTED_SITE_ADAPTER" --work "$NEW_PRIVATE_RUN"
```

- 配置目录内 `config.toml`、`api.key`、`allowed_endpoint.sha256` 仅属主可读写。最后一个文件存放已经核准的完整 Responses 端点的 SHA-256。模型收到计时摘要及插入点附近代码，工作负载的原始文本、生成 token 与设备信息留在站点。
- 控制器先独占写入 `request.json`，随后发出一次 `stream=true`、`store=false` 的请求。流式传输须收到 `response.completed`，也兼容完整 JSON 响应。仅当模型一致、状态为 `completed` 且输出为助手正文时，才保存 `proposal.json`。传输失败时只记录脱敏分类到 `transport.json`，不自动重试。
- 每个剖析目录含 `measure1.json`、`measure2.json` 和 `measure4.json`。每档 64 次成功请求，每次生成 24 个 token。参考 `profile.py` 的字段与校验。探索性数据可用于提案，验收另外启动三个进程。
- 模型返回的单个 Python 代码块经语法树检查、限定赋值与条件检查后编译。只有站点适配器能安排实机执行。语法检查无法证明任意代码安全，执行仍需独立沙箱。
- `--adapter` 指向操作者配置的可信 Python 入口，属于站点私有部署。它的唯一参数是工作目录绝对路径。宿主核对源码与原生构建，隔离 GPU、网络和配置目录，在独立副本应用 `candidate.py`，依次执行原版、候选、原版。不得让候选写入裁判、控制器或前一轮结果。宿主还要核对实际被加载的文件、独占租约、请求守恒、并发峰值、模型输出和清理状态。目录中保存 `plan.json` 和 `b1.json`、`c.json`、`b2.json`。字段示例见 `tests/test_qwen3_loop.py` 中的 `record` 与 `simulate`。运行包只接受三轮各 8 条、每条 24 个 token 的留出集。
- 移除候选只读挂载后重启同一版本的原始服务即可回滚。控制器不推送候选、不修改在用环境，拒绝用旧目录重发。

## 离线自测

在仓库根目录执行 `python -B -m unittest discover -s tests -p 'test_qwen3*.py' -v`。这些测试通过模拟响应覆盖传输、源码约束、测量和判定，无需访问外部服务或显卡。

## 独立复判

```sh
python -I -B -S agent_framework/pilots/qwen3_loop/judge.py \
  "$RUN/plan.json" "$RUN/b1.json" "$RUN/c.json" "$RUN/b2.json"
```

三个服务各 5 个计时窗口，每窗并发 4、64 条请求，每条 24 个输出 token。从单调时钟和逐请求 token 数重算吞吐，以两次原版均值为基准。要求生成序列与独立留出输出一致。任一轮离散率或原版漂移超过 10% 记为无效。吞吐增益须严格超过 2% 和两倍基线噪声，首 token 与后续每 token 的 P95 分别不得超过 260 和 65 毫秒，也不得超过各自基准的 110%。退出码 0、1、2 分别对应通过、拒绝、无效。

这些判决仅用于站点试验。原始快照由受信宿主生成。尚待 #6 和 #7 的正式裁判认证、logprob 校验及完整剖析。所有结果均保留 `formal=false` 和 `acceptance_eligible=false`。

## 已知范围

实际负载的两个固定长度为 40 和 1024。独立进程重新载入 Python 源码，复用已有原生扩展。这里只更改执行策略。需用同 GPU 的原版手动图模式作额外对照，避免将手动可实现的配置收益归因于新内核。无收益候选、启动失败与回滚证据均保留在站点。
