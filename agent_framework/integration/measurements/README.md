# 推理和训练的离线测量接线

仅运行两个试点自带的模拟样例，使用 Python 3.11 标准库。关闭监控，不启动框架、GPU、网络或服务。**退出码 0 仅表示完成采集、计时送检、登记和回读。正式判断保持 blocked。**

## 复跑

在包含固定版本的临时组合根运行。仅登记基点加本目录时缺少试点和计时模块，CLI 退出 2，自测在未组合的基点跳过。

```sh
python3.11 -B -m agent_framework.integration.measurements
out=$(mktemp -d)
python3.11 -B -m agent_framework.integration.measurements --output "$out/demo" > "$out/result.json"
python3.11 -B -m unittest discover -s tests -p test_integration_measurements.py -v
```

登记基点为 #32 的干净提交。推理、训练和计时的三个固定版本仅供已有这些对象的本地副本离线核对。本分支不包含这三项依赖，单独检出时不能运行组合演示。待各模块在干净基线上交付后，仍需重新核对版本和源码摘要。

在本次集成提交所在项目根手工复现时，先执行以下命令。只导出基点和各自新增文件，不需要临时 Git 仓库。

```sh
set -euo pipefail
base=335c3c950b5f92c923050accd22797047a03a585
inf=b2f78060ace165bfcdbfba270d521f82067e313f
train=d14482db4fb81a6e438e95d3cb7bc2b91653f7ad
bench=7ab42b7675b8411aea51d5c0ac24e3fb62767aaa
own=$(git rev-parse HEAD)
root=$(mktemp -d)
git archive "$base" | tar -xf - -C "$root"
git archive "$inf" agent_framework/pilots/vllm_baseline tests/test_vllm_baseline.py | tar -xf - -C "$root"
git archive "$train" agent_framework/pilots/grpo_baseline tests/test_grpo_baseline.py | tar -xf - -C "$root"
git archive "$bench" agent_framework/bench/{gate0.py,timing.py,telemetry.py,README.md} tests/test_bench_{timing,telemetry}.py | tar -xf - -C "$root"
git archive "$own" agent_framework/integration/measurements tests/test_integration_measurements.py | tar -xf - -C "$root"
cd "$root"
```

默认在临时库重开核对后清理，返回 `retained=false`。保留时指定一个不存在的目录，已有目录拒绝覆盖。每次新建独立 `task_id` 和账本，GRPO 样例本身会重复使用固定的逻辑运行名。JSON 的 `runs[]` 按推理两录、sync、async、centered 排列。每项含 B0 的 `run_id`、结果摘要 `digest`、工件 `evidence_id` 与 `sha256`，以及输入、窗口、单位和判定。回读示例沿用上面的 `out`。

```sh
python3.11 -B - "$out/demo" <<'PY'
import json, sys
from pathlib import Path
from agent_framework.core import ArtifactRegistry
from agent_framework.schemas import canonical_digest
root = Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_bytes())
db = ArtifactRegistry(root / "registry")
for row in summary["runs"]:
    doc = db.get_benchmark_result(row["run_id"])
    assert doc["task_id"] == summary["task_id"] and canonical_digest(doc) == row["digest"]
    key = row["evidence_id"]
    assert doc["evidence_refs"][0]["artifact_id"] == key and db.verify_artifact(key)
    payload = json.loads(Path(db.get_artifact(key)["path"]).read_bytes())
    assert canonical_digest(payload) == row["sha256"]
    print(key, row["kind"], row["arm"], payload["fragment"]["judge"]["verdict"])
PY
```

## 数据流与边界

- 推理调用 `freeze.prepare`、`replay.replay` + `service.Demo`、`metrics.summarize/timing_input/compare_outputs`。由 `archive._result` 产生试点草稿。裸导出调用 `archive.record_pair` 会在 `collector()` 的 Git HEAD 探测失败。适配器直接核实固定交付中该包全部 Python 文件的文件名到 SHA-256 映射的规范摘要，以 `origin=pinned_archive` 标注来源。记录的提交仅指采集器输入版本，未声明工作树状态、服务构建或实际进程版本。
- 每录从计划到达至终止，时戳 ns、耗时 s、延迟 ms，主指标来自 `output_tok_s`。已知长度逐条送 `gate0.request_counts` 核对，零输出还计入对应结局。遇到未知长度，保留各请求和试点原计数，额外的 `request_counts` 核对值为空。独立的两录不能拼成同一运行的连续两窗。双录一致性只针对模拟输出 ID。
- 训练调用 `example.fixture/example_rows`、`config.preflight/same_objective_pair`、`source.read_jsonl`、`capture.analyze` 和 `archive._updates/_result`。sync 与 async 同目标，centered 单独冻结。每个更新取采集器含保存边界的实测字段 `start_ns,end_ns,wall_s,loss_completion_tokens,effective_completion_tok_s`。整次指标直接取 `Capture.training`。示例每窗 4 个有效 token，分别耗时 2 和 4 秒，整次为 8/6 token/s。窗口均值 1.5 与整次业务指标分别保留。
- `offline.register` 将两类输入送给同一 `timing.assess(plan, run)` 和 `timing.benchmark_fragment`。模型、权重、输入、构建与配置按声明保留。身份、原始窗口、结局、单位和内存随观测传入，扩展字段供审计，公共函数仅检查其契约覆盖的字段。保留 `execution_status`、`pilot_status` 和公共判定，推理无进程退出状态时保留 null。B0 通过 `validate_benchmark_result`、`register_workload_spec(require_site=True)`、`record_benchmark_result(require_refs=True)` 严格登记，工件同时包含试点原始输出、草稿、计时输入与片段。重复同一封存输入复用工件和登记回执，冲突或损坏拒绝。原始样例与路径只留在专属临时目录。
- 两个上游的草稿构造器和训练更新序列化函数目前为私有接口。这里仅适配给定版本。升级时须重新核对这些接口及推理源码摘要。

## 阻断与责任

| 位置 | 此版本的实际观测和缺口 |
| --- | --- |
| 推理 `replay.replay → metrics.timing_input` | 每个 run 只有一个窗口，`window_stats` 要求至少两个。无进程 status、真实 GPU、逻辑步数、attempt_id 或冻结 SLO，`summarize.slo_passed` 为空。服务模式还需 `binding.bind_source` 的同任务站点记录和两个包的同进程证明。 |
| 训练 `capture.analyze → archive._updates` | 样例两窗 2、1 token/s，公共离散率 66.67%，命中 `window_spread`。样例无 `source_lock` 与 `start.source_receipts`。真实路径由源码运行环境验证各进程，再交 `provenance.bind_processes`。仅更换为另一唯一进程 ID 仍可通过字段校验，该函数不能核实进程归属。 |
| 两侧运行器 → `gate0.check_run` | 缺 `plan.entry_sha256`、`plan.ranks` 和观测 `entry_sha256,ranks,counters,gpu_uuids,per_rank_batch,compile_cache_state,quantized,dtypes` 等。逐项见 `timing.runs.single.invalid/missing`。配置值和采集器摘要不能充当真实探针。 |
| 数值、剖析、真实路径 | 已有双录、请求计数、训练掩码去重、loss 和保存边界。未接独立数值/梯度、真实资源与内核剖析、技能卡、实际载入验证、独立原版→候选→原版、服务并发缓存和训练恢复验收。 |

## 行为自检与工具接入

按业主提供的 ResearchBoost-Agent `f55512babed53dbe80f81c76eebcbf94b439b44a` 行为清单核对。仅测试用例使用合成的完整 Gate 输入、时钟、采样器及证明形状。用上面的测试命令追加 `-k SyntheticScreenTests` 可复跑时间对照，追加 `-k SyntheticBoundaryTests` 可复跑证明缺失、错配和终审隔离。

`screen.screen_timing` 保留原版、当前最佳、候选三份独立输入和资源字段，使用公共 `assess` 和 `development_time` 分别筛选。合成 100/80/90 对照相对原版为 benefit，相对最佳为 no_benefit。合成更快但输出 ID 不一致时，单看计时有益，试点仍判 invalid。双录相符但等时为 no_benefit。缺计数器为 blocked。这里只读计时，不选最佳、不签发终审。上述合成对照不进入演示账本。

`create_backend(context).call(tool_name, arguments)` 保留受信服务注入边界。time 对应 `bench_run`。未配置可信运行器、源码证明和独立验收，`bench_run/profile_run/check_run/compare_runs` 均返回 `unavailable`，不访问状态或启动工作。没有注册 MCP 工具，未从参数接收宿主路径或判定，未连接真实 Agent。监控不参与计算。
