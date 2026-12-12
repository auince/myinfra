# vLLM 单卡流式回放 · #4

从仓库根目录使用 Python 3.11 和 Git。入口只连接已受控启动的原生 vLLM 服务，或在进程内生成演示事件。它不会启动模型、申请设备、下载文件、调用外部 API 或写站点账本。本地只验证了 CPU 夹具和回环协议，**L40 服务性能、SLO、数值与正式裁判均未验证**。

## 本地重放

```sh
work=$(mktemp -d)
PRIVATE="$work/private.json"
FROZEN="$work/frozen.json"
NEW="$work/demo"
python3.11 -B -m agent_framework.pilots.vllm_baseline example --output "$PRIVATE"
python3.11 -B -m agent_framework.pilots.vllm_baseline prepare --input "$PRIVATE" --output "$FROZEN"
python3.11 -B -m agent_framework.pilots.vllm_baseline run --input "$PRIVATE" --prepared "$FROZEN" --output "$NEW"
python3.11 -B -S -W error -m unittest discover -s tests -p test_vllm_baseline.py -v
```

`example` 生成合成私有输入。演示模式拒绝服务参数，使用独立的 demo 站点、工作负载和运行 ID，结果的 GPU UUID 列表为空。演示延迟只反映本机事件循环。每次运行须使用新的输出目录，准备文件也拒绝覆盖。退出码 0 表示两录的全部请求均完成且输出 ID 序列摘要相同，1 表示双录不完整或不一致，2 表示输入或启动条件出错。裁判一律保持 `pending`，没有收益或验收结论。

## 冻结输入和站点前提

根据 [SOP §3](../../../docs/01_TOP_TO_BOTTOM_OPTIMIZATION_PLAN.md) 与 [交接手册](../../../docs/03_AGENT_HANDOFF_PACK.md)，首轮先做低并发单卡 greedy 双录。每档并发、到达率、缓存条件或轨迹均单独准备。用 `example` 查看字段结构，站点必须独立提供真实输入，不能复用演示摘要。

- `mode=service`。模型与分词器固定为 Qwen3-4B。**vLLM 和 PyTorch 均须从本地源码构建安装**，对应 `sites/l40-frp.json` 的 vLLM 完整提交、0.32.0 和 torch 2.13.0+cu129。服务输入在演示字段之外增加 `deployment.torch_commit`（40 位小写十六进制）、`vllm_source_sha256`、`torch_source_sha256`、`torch_build_sha256`。原 `build_sha256` 对应 vLLM 实载构建。以上值及环境和约束文件摘要均由站点提供。
- 权重、主路径与 KV 均为 BF16，禁量化，TP/PP/DP 均为 1。设备仅限站点文件中授权的物理 GPU 0，`deployment.device` 须提供 `index`、`uuid`、`protected=false`、`pci_bus_id`、`numa_node`、`memory_mib`。先按 UUID 复核 PCI 与 NUMA。站点快照仅描述本次授权范围。
- 通过下方 `snapshot` 从只读模型目录计算权重和分词器的内容版本。按文件名到 SHA-256 的映射取 #3 `canonical_digest`。权重含配置、可选生成配置、safetensors 与分片索引，分词器含 tokenizer.json、tokenizer_config.json 及存在的词表和特殊词元文件。运行前重算。分词在准备输入前完成，使用同一分词器且不再插入特殊 token。
- `target_batch_size` 是批准的单卡目标负载，独立于客户端在途上限 `concurrency`。每条请求包含按序的 `arrival_ms`（首条为 0）、私有 `prompt_ids`、`input_tokens`、`output_tokens` 与 `seed`。重复输入按序号区分，前缀复用由实际 ID 序列冻结。输入加输出不得超过 `max_model_len`。固定 greedy、单序列、忽略 EOS、严格输出长度。服务操作者应核对这些条件与代表性请求的差异。
- 只采已预热的编译缓存。前缀缓存 `disabled` 需要服务关闭缓存。`isolated` 要求站点确认支持并启用 `cache_salt`，一录共用一个随机运行 ID 作为盐，保留录内复用、隔离两录。独立冷启动、跨版本失效和正式 REAL_PATH 留给站点流程。

### 已授权站点上的服务模式

以下命令仅供后续获准的站点运行。站点负责在独占租约和 bwrap 内用真实 Python 入口及 `VLLM_WORKER_MULTIPROC_METHOD=spawn` 启动、预热和回收作业。客户端与服务共享作业私有回环，显式传入 `TARGET=http://127.0.0.1:端口`，端口范围 1024–65535，不接受代理、重定向或 URL 凭证。站点工件和缓存落在 `/data/lch/` 下。将 `MODEL_DIR`、`PRIVATE`、`FROZEN`、`NEW` 和 `SITE_RECORD` 分别指向只读权重目录、私有输入、新准备文件、新实验目录和受信站点记录。

```sh
python3.11 -B -m agent_framework.pilots.vllm_baseline snapshot --model-dir "$MODEL_DIR"
# 把实测摘要填入私有输入后准备
python3.11 -B -m agent_framework.pilots.vllm_baseline prepare --input "$PRIVATE" --output "$FROZEN"
# SiteRunner 核准部署并提供独立记录后执行
python3.11 -B -m agent_framework.pilots.vllm_baseline run --input "$PRIVATE" --prepared "$FROZEN" \
  --output "$NEW" --target "$TARGET" --attestation "$SITE_RECORD" --model-dir "$MODEL_DIR" \
  --task-id "$TASK_ID" --source-proof "$SOURCE_PROOF"
```

### 同任务、同服务进程的源码证明

`binding.py` 只接收两份受信 JSON。源码安装、实际导入路径、扩展和进程归属由公共源码环境模块及 SiteRunner 验证。两份文件均需只读挂载，进程退出或端口转移时由站点撤销。离线回放和重算不导入 vLLM、torch 或 GPU 库。

1. 站点记录 `SITE_RECORD` 含四个身份字段 `task_id`（须匹配本次站点任务 `TASK_ID`）、`target`（目标 URL）、`workload_sha256`（准备命令输出）、`service_process_sha256`（站点绑定启动实例的摘要，须区别 PID 复用）。其余字段是实测 `deployment`、`exclusive=true`、`bwrap=true`、`worker_start="spawn"` 及对下项投影取 #3 `canonical_digest` 的 `source_proof_sha256`。
2. `SOURCE_PROOF` 由公共模块从实际服务进程的证据导出，顶层仅含原始证据引用 `evidence_sha256` 和 `packages`。后者的 `vllm`、`torch` 两项各含相同四个身份字段，以及 `install_mode="local_source"`、`loaded=true`、`version`、`commit`、`source_sha256`、`build_sha256`。逐项匹配冻结输入。原始证据留存站点，工件记录任务摘要、实例和两份记录摘要、原始证据引用、两库提交与构建。

客户端在运行前、每录预检和完成后复核绑定。缺证、跨任务、来自另一进程或内容改变都会阻断采集或标记阻塞。每录还用 `/version` 和 `/v1/models` 核对版本、唯一模型别名及上下文上限，再向 `/v1/completions` 提交 token ID。HTTP 无法证明进程归属、BF16、GPU 隔离或租约，证据真实性与有效期由站点负责。当前未对接自动签发，手填 JSON 不能证明实机环境。服务不支持 `return_token_ids`、最终 usage 或流式完成标记时应保留失败记录并复查版本。

## 时间与计数

- 客户端用 `time.monotonic_ns`，墙钟 UTC 仅作关联。每录一个窗口，从首条计划到达至全部终止，包括排队、到达间隔、网络与最终 usage / `[DONE]`。预检及首尾缓存快照在窗口外。超时从计划到达算起。记录计划到达、取得并发位后发起、每个 token ID 增量事件的解析完成时间与终止时间。流结束会关闭连接。
- TTFT 从计划到达到首 token，包含客户端排队。TPOT 仅对至少两个输出的请求计算 `(末 token 时间 - 首 token 时间) / (输出数 - 1)`。ITL 聚合相邻 token 间隔。按最近秩报告 P50/P95/P99 和样本数。只使用成功且每个非空增量恰好一个 ID 的请求。多 ID 事件保留宽度，整条请求退出延迟统计。HTTP 块、文本、空事件与批次均不提供单 token 边界。
- 最终 usage 必须与输入长度及逐增量输出数一致。成功输出总数除以整窗秒数得到原始 `output_tok_s`，没有成功样本时留空。错误率为失败加超时除以已提供请求数。确认 0 token 的完成单列并计入失败，空流缺计数另记 `empty_stream_requests` 和 `unknown_token_requests`。SIGINT/SIGTERM 会停止后续录制，取消的已提供请求归入失败并单列，尚未提供的请求不进分母。#3 严格登记复核请求守恒。
- 从独占服务的 `/metrics` 读取 KV 使用比例、前缀命中与查询总数及抢占总数。KV 为窗内约 200 ms 间隔采样的最大值。前缀命中率按首尾增量相除，抢占取增量。无采样、计数器回退、多序列歧义或分母为零时相应值留空。缺少监控可继续回放。没有正式预算或质量评测时，SLO 与 logprob 字段保持空值。

## 证据与复用

`index.json` 给出摘要、重放命令模板和工件引用。新目录内的 #3 `ArtifactRegistry` 以 `require_site=True`、`require_refs=True` 登记两份 BenchmarkResult v2.0。清单记录 Git SHA、实际采集代码摘要、构建、负载、两录引用及差异序号。每个窗口保留顺序、请求/输出 SHA-256、事件计数和时间、终态与缓存样本。输出摘要是 `canonical_digest({"token_ids": 有序输出ID列表})`。只有两录请求身份一致且全部成功时才比较输出。无原文、ID 列表或服务错误正文，摘要仍可能关联低熵输入，私有输入和记录均应留在本地受控存储。

`service.py` 的两种来源实现 `check()`、`metrics()` 和 `stream(payload)`，共享 `replay.py` 的事件处理与调度。`metrics.py` 只对脱敏窗口做推理统计，`archive.py` 调用现有契约和登记器。后续 #16 读取窗口中的 `timing_input` 获取时钟、起止、请求计数和输出量，结合原始请求复核。监控可按运行 ID、UTC 及单调时间对齐。当前未连接 #16 或监控系统，多窗口门槛、B-C-B、NVML、签名与裁判由公共组件负责。

可在本地演示后复核完整性和统计，命令中的 `NEW` 指向已有演示目录。

```sh
python3.11 -B - "$NEW" <<'PY'
import json, sys
from pathlib import Path
from agent_framework.core import ArtifactRegistry
from agent_framework.pilots.vllm_baseline.metrics import summarize
from agent_framework.schemas import canonical_digest

db = ArtifactRegistry(sys.argv[1])
for run in db.list_benchmark_results():
    for ref in run["evidence_refs"]:
        key = ref["artifact_id"]
        assert db.verify_artifact(key)
        data = json.loads(Path(db.get_artifact(key)["path"]).read_bytes())
        assert canonical_digest(data) == ref["sha256"]
        if ref["kind"] == "vllm-window":
            assert all(run["inference"][k] == v for k, v in summarize(data).items())
            print(data["run_id"], data["timing_input"]["counts"])
PY
```
