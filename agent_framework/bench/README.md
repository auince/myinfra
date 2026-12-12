# 共用计时、Gate 0 与设备遥测（#16）

Python 3.11。运行器负责读取真实入口、回放样本、同步设备和生成探针证据。共用层只消费显式输入。三个模块不导入引擎、模型或监控端，也不读写账本。

| 公开入口 | 输入 | 输出 |
| --- | --- | --- |
| `gate0.entry_fingerprint`、`loader_probe`、`request_counts` | 入口源码及函数名、各 rank 实际消费记录、逐请求状态和输出长度 | 完整模块 AST 与入口名摘要、单 rank 指纹、v2 请求计数 |
| `gate0.scan_signatures`、`check_run` | 计数器及窗口日志、冻结计划与观测 | `GateReport` 的 `invalid`、`missing`、`ranks` 和 `passed` |
| `timing.measure_windows`、`window_stats` | 同步回调、秒时钟、已完成步号，或原始窗口 | 连续窗口秒数，或均值和离散率 |
| `timing.assess(plan, run)` | 下表中的计划和单次观测 | `Measurement` 的 `gate`、`stats` 及 JSON 可用的 `summary()` |
| `timing.development_time`、`run_bcb` | 冻结均值与离散率，或两条受信命令 | 分角色测量、判定、门槛和可用加速比 |
| `telemetry.TelemetryAdapter` | 授权 UUID、可替换时钟和采样函数 | 轨迹、逐卡统计、能耗、四项显存和对照差值 |
| `timing.benchmark_fragment` | 单次 `Measurement` 或比较结果，可选 `collect()` 的输出 | 可合入 BenchmarkResult v2.0 的 `judge`、`status`、`memory_by_gpu_mib`、`resource_usage` |

## 两种任务走同一入口

以下代码可在仓库根目录运行。数据、计数、SLO 布尔值和设备名均为 CPU 夹具。真实接入时应由外部 Harness 分别准备冻结计划与实测记录，不能复制计划作为实测证据。

```python
from copy import deepcopy
from agent_framework.bench.gate0 import SIGNATURES, entry_fingerprint, loader_probe, request_counts
from agent_framework.bench.timing import assess, benchmark_fragment

rank = loader_probe(0, batches=[[1, 2], [3, 4]], cursor_start=0, cursor_end=4,
                    step_ids=[0, 1], metadata={"seed": 7}, rng="fixture")
expected = dict(entry_sha256=entry_fingerprint("def main(): pass", "main"),
                workload_sha256="a" * 64, gpu_uuids=["GPU-fixture"],
                compile_cache_state="warm", per_rank_batch=2, steps=2, ranks=[rank])
for kind in ("inference", "training"):
    plan = dict(expected, kind=kind, window_count=2, higher_is_better=True)
    observed = dict(deepcopy(expected), status="succeeded", quantized=False,
                    dtypes=dict(weights="bf16", kv="bf16", ops=["bf16"]),
                    counters=dict.fromkeys(SIGNATURES, 0))
    if kind == "inference":
        plan["offered_requests"] = 4
        counts = request_counts([dict(status="successful", output_tokens=n) for n in (0, 8, 1, 7)])
        observed.update(windows=[8, 8], inference=dict(counts, slo_passed=True, window_s=2))
    else:
        observed.update(windows=[10, 10], training=dict(loss_completion_tokens=20, wall_s=2))
    measured = assess(plan, observed)
    assert measured.gate.passed
    patch = benchmark_fragment(measured)
    assert patch["judge"]["verdict"] == "pending"
```

[测试中的两个完整调用](../../tests/test_bench_timing.py) 使用 `validate_workload_spec` 和 `canonical_digest` 固定计划，注入时钟和采样器，再以 `validate_benchmark_result` 检查合成结果。`B0IntegrationTests` 在独立临时目录调用现有 `ArtifactRegistry.put_artifact`、`record_benchmark_result(require_refs=True)` 并重新打开登记库回读。运行器负责提供 `provenance`、`workload`、真实业务指标和证据引用。已有 `resource_usage` 等字段须逐项合并。共用层不授予数值等级、`PASS` 或 `final_mode=true`。

```sh
python3.11 -B -m unittest discover -s tests -p 'test_bench_timing.py' -k B0IntegrationTests -v
python3.11 -B -m unittest discover -s tests -p 'test_bench_*.py' -v
```

## 观测契约

| 字段 | 责任和单位 |
| --- | --- |
| `plan.kind`、`higher_is_better` | 冻结 `inference` 或 `training` 及主指标方向。计时、吞吐分别用 `False`、`True`。 |
| `entry_sha256`、`workload_sha256`、`gpu_uuids`、`compile_cache_state` | 计划和观测逐项匹配。固定 Python 版本，比较受保护入口模块 AST 和指定顶层函数名。负载摘要来自已登记的 WorkloadSpec，UUID 按实际授权顺序传入。 |
| `per_rank_batch`、`steps`、`ranks` | 从冻结的目标单卡负载和本地执行计划取得。按连续本地 rank 编号匹配。`loader_probe` 读取等长批次中的有序 ID、样本游标半开区间、连续已完成步号、非张量元数据和 RNG 指纹。计数按实测完成事件填入，逻辑批与引擎内部调度批分开。 |
| `run.status`、`quantized`、`dtypes` | 执行成功须为 `succeeded`，量化开关须为 `False`，权重、KV 和算子清单均为 BF16。可另报 `skipped_steps`，非零拒绝。 |
| `run.counters`、`window_log` | 必须提供 `SIGNATURES` 中每项的实测非负整数计数。覆盖编译退化 eager、窗口内重编译、达到编译限制、图未命中、TorchDispatchMode/SAC 毒化、注意力回退。仅扫描可选的测量期日志，预热日志不混入。已有 `invalid_run_signatures_hit` 也会触发拒绝。计划若固定 `execution_mode` 或 `attention_backend`，观测须提供对应的真实 trace 路径，静默切换也会被拦截。 |
| `plan.offered_requests`、`run.inference` | 推理侧核对 offered 和三种结局之和。`zero_token_requests` 单列，按实测输出为零的请求统计，不把未知长度填成 0，不重复计入结局。要求上游在同一冻结 SLO 下提供 `slo_passed=true`。无有效输出或已超预算不能声称收益。 |
| `run.windows` | 按冻结边界给出的正有限主指标序列。`window_count >= 2`，每窗一个值或 `samples_per_window` 个同单位样本。提供 `training.wall_s` 或 `inference.window_s` 时也必须为正。训练主指标由上游以去重有效 completion token 总数除以含存盘墙钟计算，不能用未加权的短窗速率均值替代整次业务指标。 |

结构签名缺证据列在 `missing`，有矛盾列在 `invalid`。无日志不等于零计数。上游须从已核验的运行路径提取观测，不能信任候选自行申报。空窗口、无效时间、NaN、无穷值、跳步、非零退出或超时均不能给出收益。

## Gate 1 与冻结边界

`measure_windows(step, window_count=3, steps_per_window=4, clock=..., synchronize=...)` 在起止边界同步，`step(i)` 完成后返回真实的连续步号（从 0 开始）。默认秒时钟为 `time.monotonic`。GPU 运行器需传入实际同步函数。若主指标是吞吐，先用各窗真实工作量和秒数换算。

- 开发期用 `development_time(plan, run, baseline_mean=..., baseline_spread=...)`。传入同负载有效基线的冻结均值和比例，例如 2% 写作 `0.02`。
- 外部运行器用 `run_bcb(plan, baseline_argv, candidate_argv, timeout_s=..., cwd=..., env=...)`。POSIX 下顺序新建三组进程，两次基线使用相同命令。传绝对路径参数列表和明确的受控环境，默认空环境。每条命令标准输出仅一个 `run` JSON 对象，日志写到其他位置。失败即停止，超时按进程组清理。沙箱、终审标记、工件核验、数值门禁和 REAL_PATH 仍由外部 Harness 负责。
- 各窗内部和各窗均值间分别计算 `(max-min)/median`，保留原始窗口和最大离散百分数。[#16](https://github.com/auince/myinfra/issues/16) 的验收清单将 10% 写成无效，正文允许等于 10%。按 [SOP §2.4/§3.2](../../docs/02_MULTI_AGENT_COLLAB_GUIDE.md) 和 [登记器](../core/registry.py)，恰好 10% 允许，超过即 `INVALID`。Gate 1 严格要求 `speedup > max(1.02, 1 + 2 × baseline_spread)`，等于门槛归 `no_benefit`。输入比例与导出 `window_spread_pct` 的百分数单位不同。
- **待冻结**。SOP 未给出跨进程漂移容差和噪声合并方式。当前以两次基线均值的中点为对照，绝对差除以中点得到漂移，取两次内部离散和漂移的最大值作为 `baseline_spread`。只有预先显式传入 `plan.max_baseline_drift`（比例）才比较，超过该值拒绝。测试用的 0.10 仅为夹具。正式 SLO、漂移容差、噪声合并口径及功耗/时钟容差须由负责人预登记。

结果 `verdict` 为 `benefit`、`no_benefit`、`blocked`、`INVALID` 或 `ERROR`。仅 `benefit` 返回 `speedup`，只表示计时门槛通过。

## 遥测与权限

`TelemetryAdapter(granted_uuids, clock=..., sampler=..., interval_s=0.2)` 按 UUID 逐卡调用 `sampler(uuid)`。不传采样器时在后台按需加载 `pynvml`，只取授权 UUID 的句柄并复核，不枚举其他设备。注入函数返回 `power_w`（W）、`temperature_c`（°C）、`sm_clock_mhz`（MHz）、`throttle_reasons`（位掩码）、`device_used_mib`（MiB）。时钟与阶段标记用同一单调秒时间轴。

1. `discover()` 读取驱动参数。非 root 且 `RmProfilingAdminOnly=1`，或权限未知时，不启用 ncu，列出 Kineto / `nsys profile --cuda-graph-trace=node`、CUDA Event 与 NVML 备选。该探测不执行剖析器。
2. 用 `with adapter:` 包围实测区间，在边界调用 `adapter.mark("decode")`。也可显式 `start()` 后在 `finally` 调用 `stop()`。启动或退出阻塞会限时抛出 `TimeoutError`，线程仍存活时拒绝 `collect()`。外部回调恢复后再次 `stop()` 可完成回收。永久阻塞的驱动调用须由外部进程超时回收。
3. `adapter.collect(sample_count=..., tokens=..., peaks=..., reference=...)` 返回四项峰值与 `resource_usage.telemetry`。`device_peak` 取采样的整卡已用显存最大值。`peaks` 按相同 UUID 提供运行器实测的 `torch_allocated_peak`、`torch_reserved_peak`、`activation_peak`（MiB），激活必须附 `activation_source`。不从预留或已分配显存推算激活。`reference` 是基线的 `collect()` 返回值，对照输出逐卡平均功率和 SM 时钟差，不擅定合格阈值。
4. 按实际时间戳梯形积分，每卡至少两个有效点，功率缺样或采集失败不跨缺口插值。所有授权卡能耗齐备后才求和，按提供的正分母计算 J/sample 或 J/1k-tokens。缺设备、无驱动或未提供指标时保留错误或 `null`。CPU 夹具不能证明 L40 的采样精度、峰值、权限或收益。
