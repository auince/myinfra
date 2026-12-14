# TRL GRPO 本地基线采集（#5）

实现范围为离线预检、配置配对、单次尝试的采集与回放。依据 [SOP §4](../../../docs/01_TOP_TO_BOTTOM_OPTIMIZATION_PLAN.md)、[训练契约](../../../docs/02_MULTI_AGENT_COLLAB_GUIDE.md) 和 [站点交接](../../../docs/03_AGENT_HANDOFF_PACK.md)。只用 Python 3.11 标准库和已有 B0 接口。模拟值、回放值均不签发优化结论。

## 在仓库根目录验算

```sh
tmp=$(mktemp -d)
m=agent_framework.pilots.grpo_baseline
python3.11 -B -m "$m" demo "$tmp/fixture"
python3.11 -B -m "$m" preflight sync --config "$tmp/fixture/fixture.json"
python3.11 -B -m "$m" record "$tmp/store" sync "$tmp/fixture/fixture.json" \
  "$tmp/fixture/sync.jsonl" > "$tmp/result.json"
id=$(python3.11 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$tmp/result.json")
python3.11 -B -m "$m" replay "$tmp/store" "$id" --events "$tmp/events.json" > "$tmp/checked.json"
cmp "$tmp/result.json" "$tmp/checked.json"
python3.11 -B -m "$m" r7 > "$tmp/r7.json"
python3.11 -B -m unittest discover -s tests -p test_grpo_baseline.py -v
```

`demo` 创建专属新目录，生成三臂的两步 CPU 夹具并各自经 SQLite 重开复算。两步各有 2 个 completion，每个有 2 个实际入 loss 的位置。两份 TP 报告只算一次。最终存盘完成在 6 秒，进程在 7 秒退出，故示例为 `8 / 6` token/s。夹具内的设备、文件、奖励、时间及超参均为合成值。不得将其改标为真实来源。

## 配对和构建

| arm | TRL 类型 | score_centering | WorkloadSpec |
| --- | --- | --- | --- |
| sync | GRPOTrainer | False，同步 clipped-GRPO 语义 | pilot-trl-grpo |
| async | AsyncGRPOTrainer | False，显式关闭 | 与同步共用 |
| centered | AsyncGRPOTrainer | True，独立 N4 实验臂 | pilot-trl-grpo-centered |

`config.preflight(config, arm)` 输出冻结计划。相同的工作负载用规范化摘要派生修订号。运行臂和 Trainer 名称进入尝试绑定摘要，禁止换臂复用日志。`same_objective_pair(sync, candidate)` 只核对配对条件，计时有效性和正式收益由公共裁判处理。上表是目标配置，站点需按固定版本 API 映射同步与异步参数，并验证实际 loss。不要把语义字段整包传给 TRL。同步构造器无需强塞异步专用参数。

输入 JSON 的完整形状见 `example.fixture` 生成的 `fixture.json`。站点回放需要重新提供以下实值。

- `data_kind=replay`、`compile_cache_state` 和完整 B0 SiteProfile `site`。两张授权设备按 0、1 的 UUID 顺序绑定，禁止保护设备。目标部署按 B0 的 `global_batch_size = 2 × per_rank_batch` 填写。实际训练 DP 数由 `trainer_dp_size` 单独声明，不能把仅用于 rollout 的卡当成训练贡献者。
- `paths` 中每项均为本机绝对路径。`train_file` 固定为站点 `readonly_paths[0]` 下的 `data/train_mixed.jsonl`。SOP 交接表的简写漏了 `data/`，此处遵照 #5 本轮要求和既有 B0 训练测试。四个评测键为 `eval_countdown_500`、`eval_gsm8k_test`、`eval_math500`、`eval_scienceqa_500`，需逐项指定只读 GRPO 目录下的同名 JSONL。
- `model_dir` 指向站点 `readonly_paths[1]` 下的 `Qwen3-4B`。预检计算配置、tokenizer、全部 safetensors 分片及索引摘要。另需 `scorer`、`data_order`、`env_manifest`、`constraints_file`、`rollout_build`（固定 vLLM 构建清单或实际二进制）、`frozen_rollout`。每项按文件字节计算 SHA-256。站点仍须核对实际加载的扩展、构建清单和数据顺序。
- `params` 显式给出步数、保存间隔、有效 token 预算、每卡批量、训练 DP 数、训练与数据种子、G、采样参数、最大 completion 长度、采样 logprob 数、裁剪范围、KL 系数、优化器、学习率及调度、注意力和更新模式。固定纯 BF16、无量化、`device_map=None`、`loss_type=grpo`、最终保存。True 臂要求 `num_sampler_logprobs >= 1`。20 步冒烟、120 步每臂、3 步每 2 步保存的恢复演练分别登记。
- 冻结 rollout 每行包含 `prompt_id, group_id, completion_id, policy_version, completion_ids, behavior_logprobs, candidates, mask, reward, advantage`。按位置给出采中 token 与行为 logprob、候选 `[{id, logprob}]` 和 0/1 掩码。每组 G 条、同 prompt 和版本。原始 prompt 由站点在冻结数据中按 ID 解析。此数值对照批单独归档，不参与在线训练计数。

## 本地源码证明接点

站点要求使用本地源码安装的 TRL、PyTorch 和适用的 vLLM。包版本与 Git HEAD 仅作静态预检。由共用源码环境模块核实各进程实际加载的源码、扩展和构建，GRPO 接收其归一化结果。以下是本模块边界，不约束共用模块的内部格式。

1. 站点配置提供 `source_lock.frameworks`，按 `trl,torch,vllm` 分列 `source_root` 绝对路径、`commit` 完整提交和 `build_sha256`。vLLM 与 `paths.rollout_build` 内容摘要一致。`source_lock.processes` 把每个 `trainer:<槽位>`、`rollout:<槽位>` 映射到其框架名列表。各槽位均登记 TRL、PyTorch，生成子进程及使用 vLLM 的训练进程另登记 vLLM。此清单进入冻结负载。
2. 站点在真实进程启动后、放行训练前收齐各槽位的 `receipts`。每项含 `verified=true, proof_sha256, process_id, run_id, attempt_id, binding_sha256, frameworks`，最后一项是实际进程使用的框架身份映射。由共用模块保证覆盖真实进程树及证明真实性。GRPO 核对期望槽位、唯一进程 ID、当前尝试、计划摘要和逐框架身份。缺证、不符、跨尝试复用都会阻止显式类型加载及开始记录。未确认环境时保持阻塞。
3. 归档的 start 保留回执，B0 provenance 绑定回执摘要。回放只复核封存数据，不要求加载框架。未带站点回执的历史日志可单独交给 `read_jsonl` 和 `analyze` 解析，不提升为已验证基线。模拟路径不得携带站点回执。正式裁判仍独立于此接点。

## 记录与复用接口

`source.AttemptWriter` 写入新建二进制 JSONL。每行含 UTC Z 时间及本尝试单调纳秒。站点可直接调用下面的钩子，或按相同协议提供封存日志。训练器需要每更新一步提供原始训练 loss 和学习率，评估单独送入。多步均值、累计 `num_tokens`、生成长度和 GPU 活跃时间都无法替代实际 token 归属或完整墙钟。

```python
from agent_framework.pilots.grpo_baseline.source import AttemptWriter

# 站点在作业开始时构造，传入预检输出中的 plan 和新开的二进制流。
writer = AttemptWriter(stream, plan, run_id, attempt_id, resumed_from=resume_or_none, receipts=receipts)
# 每步由站点聚合各训练 rank 的原始掩码并传入。同一步的评估另记。
writer.on_log(step, train_logs, phase="train", completions=records,
              policy_version=version_at_consumption, drop_counts_by_reason=drops,
              memory_by_gpu_mib=peaks)
writer.on_log(step, eval_logs, phase="eval")
# 在保存前取 time.monotonic_ns()，原子提交完成后立即调用。
writer.committed(step, save_start_ns, checkpoint_manifest_sha256, published_version)
# 在整个尝试结束时调用一次。失败时保留失败子类和原因码。
writer.finish("succeeded")
```

- `source.trl_log` 和 `read_jsonl` 保留嵌套 `trl_log`，读取 `loss, learning_rate, eval_loss`。同名投影冲突报错。也可将已规范化的字典迭代器传给 `capture.analyze(plan, records, parent=None)`，无需导入训练框架、B0 数据库或监控。
- 一次尝试从 `start` 开始，以 `end` 结束。中间为连续 `step`、可选 `eval`、已提交的 `save`。`step.completions` 每项须有全作业唯一的 `completion_id`、`dp_rank,tp_rank,pp_rank`、对齐的 `completion_mask,attention_mask,loss_mask`，以及可空的 `rollout_version`。三种 mask 相交计数，允许同 DP 不同 TP/PP 的一致完整副本。分片须先还原完整向量。同副本重复、冲突归属、重消费、丢 rank 或版本回退均拒绝。
- 滞后按消费时 `policy_version - rollout_version` 逐 completion 统计。每步 `drop_counts_by_reason` 是按 completion 计的完整增量直方图，空对象代表明确无丢弃。陈旧丢弃率分母为接纳数加全部丢弃数。缺报时保留 null。各 GPU 按 UUID 提供 `device_peak, torch_allocated_peak, torch_reserved_peak, activation_peak`，单位 MiB，缺步不外推峰值。
- `job_start_to_final_save` 包含排队、生成、打分、同步、更新、期间评估和存盘，截止到最后原子存盘完成。不累加重叠阶段。每步墙钟从上一步边界到本步更新或存盘完成。未保存、漏保存、预算不符或续训片段不输出整次有效吞吐。预算暂按精确相等核对，不引入容差。原始分步数据和缺测原因保留在 `updates` 工件，供 #16 读取 `start_ns,end_ns,wall_s,loss_completion_tokens` 和保存边界，公共窗口、功耗与有效性门槛由 #16 负责。
- 重试使用同一逻辑 `run_id` 和新的 `attempt_id`。续训额外传 `resumed_from={attempt_id,global_step,checkpoint_sha256}`。父尝试须先登记，校验已提交断点、边界前已消费 ID、下一步及版本。只核对采集证据，checkpoint 内的优化器、调度器、RNG、游标及组队列恢复仍由站点验证。
- `archive.record` 通过原有 ArtifactRegistry 严格登记，B0 的主键是逻辑运行和尝试 ID 的组合摘要。原始日志、计划、冻结 rollout、分步记录各有 SHA-256。相同字节重复提交幂等，冲突拒绝。`replay` 只需专属暂存库，核对引用、内容和续训链并复算。临时库首次使用新目录。数据留在站点，严禁传入凭证。过程状态由原日志保留，缺少主指标的已结束尝试可记为 invalid，裁判始终 pending。

## 条目 7 的可选显示输出

默认关闭。只在 `record/replay --events 新文件` 时加载 `events.project`，导出单次尝试详情和封存事件页。独立的 `r7` 命令给出首版 R7 联调样例，A1 失败，A2 从 40 恢复，total 为 null。下表截取 `pages.A2` 的 simulated 数据，共用 `schema_version=v0`、`source=trl`、`run_id=R7`、`attempt_id=A2`。

| seq | kind | global_step | phase | metric | value | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | resume | 40 | | | | 源 A1 |
| 2 | metric | 42 | train | loss | 0.62 | 单位 1 |
| 3 | metric | 42 | eval | loss | 0.71 | 单位 1 |
| 4 | metric | 43 | train | loss | null | missing_reason=sample_gap |

显示事件按尝试连续编号，无插值。展示吞吐事件附 `loss_completion_tokens,wall_s`，单位 token/s。原始掩码、日志与模型输入不进入显示投影。样例只验证接口，未连接监控服务。

## L40 待执行

仅在获准 GPU 0/1 的离线 bwrap 作业内执行。使用 `myinfra`、同一提交、固定 TRL 和 vLLM 检出与已核验的本地构建、可离线加载的异步 kernels 和注意力实现，同作业共享 IPC。隔离 2/3，旧环境、权重与数据只读，所有新文件及缓存仅落在本次授权的作业目录。先准备独立 SiteProfile、冻结 rollout 与版控的参数、数据顺序和评分器清单。以下变量由站点提供，`JOB` 为新作业目录，`CFG` 为该次冻结配置，`LOG` 为对应尝试的站点封存日志。

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export NCCL_CUMEM_HOST_ENABLE=0 NCCL_CUMEM_ENABLE=0 NCCL_IB_DISABLE=1
py="${MYINFRA_ENV:?请指定站点核验的 myinfra 环境}/bin/python"
m=agent_framework.pilots.grpo_baseline
for arm in sync async centered; do
  "$py" -B -m "$m" preflight "$arm" --config "$CFG" > "$JOB/$arm.plan.json" || exit 2
done
# 仅取得实际日志后，逐臂运行，ARM 取 sync、async、centered。
"$py" -B -m "$m" record "$JOB/staging" "$ARM" "$CFG" "$LOG" > "$JOB/$ARM.result.json"
"$py" -B -m "$m" replay "$JOB/staging" "$B0_RUN_ID" --events "$JOB/$ARM.events.json"
```

`preflight async --train-file "$TRAIN_FILE"`（由站点提供训练文件路径） 可单独诊断错误路径和缺包。无配置时保持 blocked，返回码 2。预检仅检查本地静态条件。站点真实入口需在受控的 Python 主程序中显式调用 `config.load_trainer_types(plan, run_id=run_id, attempt_id=attempt_id, receipts=receipts)` 或由站点自行载入固定 TRL，核对实际类及目标、生成行为与采集钩子。当前没有启动器、模型下载或站点调度动作。尚待实机 20/120 步、双录、四项非劣、存盘恢复和公共裁判验证。
