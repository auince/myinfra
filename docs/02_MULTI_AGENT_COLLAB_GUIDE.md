# 02 · 角色协作、数据契约与阶段验收

本文沿用 [标准优化 SOP](./01_TOP_TO_BOTTOM_OPTIMIZATION_PLAN.md) 的 S1–S8。沙箱与控制面接口详见 [框架设计](./04_HYBRID_AGENT_FRAMEWORK_DESIGN.md)。

## 1. 角色分离、Worktree `.abi3.so` 隔离与权限边界

在多 Agent 协同中明确划分三类互斥权责：**Formulator / 裁判认证者**（负责冻结环境、基线双录与 `judge.sha256`）、**Optimizer**（在 `bwrap` 沙箱内工作的实现角色，仅对只读裁判提交候选，无权改动评判逻辑）、**Supervisor**（规则监督者，写 `SUPERVISOR.md` 并在违背规则或环境故障时用 `steer` 提醒，绝不泄露他组答案或干预优化方向）。

| 角色 | 职责边界 | L40 双试点分工与目录所有权 |
| :--- | :--- | :--- |
| Agent-0（集成 / Formulator / Harness） | 维护控制面、`bwrap` 沙箱、构建脚本、预算与契约；制定阶段冻结裁判与 `judge.sha256`；执行集成与回滚 | 维护控制面、`docs/`、两库根构建文件；持有 `bench/ numerics/ task/` 制定期写权限（交付后置只读） |
| Agent-1（算子与构建） | 四层剖析、`kernel_util.py` 热点定位、编译与前后向精度验证、L4 定制算子候选 | `vllm/csrc/`（排除量化与通信文件）、`vllm/vllm/lora/ops/`、`trl/trl/kernels/`；构建改动由 Agent-0 审查合入 |
| Agent-2（推理与策略服务） | 请求回放、批调度、CUDA Graph、前缀缓存隔离、采样 logprob 契约 | 试点 A 服务端与试点 B rollout 引擎接口：`vllm/vllm/lora/`（排除 `ops/`）、`vllm/vllm/v1/{sample,attention,engine}/` |
| Agent-3（系统与通信） | NUMA 绑核、P2P/IPC/SHM/NCCL 带宽实测、版本化策略发布协议 | `vllm/vllm/distributed/`、`vllm/csrc/custom_all_reduce*`、`trl/trl/generation/` |
| Agent-4（训练与数据流） | 同目标对齐（`score_centering` 控制组）、varlen packing、显存/重计算、checkpoint 原子恢复 | `trl/trl/{trainer,models,scripts,cli,rewards}/` |
| Agent-5（基准、认证与验收） | 联合 Agent-0 认证冻结裁判（负向自测/`traj-loo`）、维护基线账本、审核 `N0–N5` 与 `check --final`、`REAL_PATH` 及 `OptimizationRecipe` | 持有 `benchmarks/` 只读基线与评测集归档权；承担独立复核与规则级 `SUPERVISOR.md` 审计 |

> **Worktree 与 `VLLM_USE_PRECOMPILED=1` `.abi3.so` 隔离硬规则**：
> 1. 远端基础仓 `/data/lch/Projects/MyInfra/vllm`（`l40/base-v0.32.0`，`5df63a7203`）使用 `VLLM_USE_PRECOMPILED=1` 在 `vllm/vllm/` 内解压约 850 MB 被 `.gitignore` 忽略的 `*.abi3.so`（主扩展 `_C_stable_libtorch.abi3.so`）。新建 `git worktree` 时，Git **不会**自动携带这些二进制 `.so`，且严禁多个并发 worktree 共写 `/home/user/miniforge3/envs/myinfra` 的单一 `.egg-link` / editable 入口。
> 2. **纯 Python 修改 worktree**：工作区创建钩子自动将主基线 `vllm/vllm/*.abi3.so` 符号链接到该 worktree 对应目录，并通过单任务 `PYTHONPATH="<worktree_vllm>:<worktree_trl>:${PYTHONPATH}"` 覆盖导入，确保 `import vllm.__file__` 严格指向当前 worktree 且互不踩踏。
> 3. **C++/CUDA 修改 worktree**：在独立 build 目录（`/data/lch/worktrees/<task>/build`）配合共享只读/写安全的 `CCACHE_DIR` 与受控 `MAX_JOBS`（避开无隔离抢核）完成编译加载，并在结果中记录实际导入的 `.so` SHA-256。

## 2. 通用数据契约

### 2.1 `SiteProfile` 与 `WorkloadSpec`

| 记录 | 必填字段 | 可选扩展 |
| :--- | :--- | :--- |
| `SiteProfile` | `site_id/revision`（本站固定 `l40-frp@r1`）、节点/设备 UUID、内存/互连/存储配额、驱动/编译链（含 `myinfra` 与 `RmProfilingAdminOnly` 标志）、沙箱后端（`bwrap`）、受保护服务、能力表与预算 | 调度队列、多节点网络、离线制品镜像（Aliyun/SJTU/TUNA/`hf-mirror`）、站点数据留存政策 |
| `WorkloadSpec` | `workload_id/revision`、`kind`（`inference \| training`）、`engine_refs`、模型/数据/分词器摘要、精度政策（本试点纯 BF16 禁量化）、**目标 `global_batch_size` / `target_world_size` 与本地 `per_rank_batch`**、可重放输入、计时边界、主指标、质量与稳定性门禁 | 推理到达/长度分布及 TTFT/TPOT SLO；训练更新数、token 预算、`score_centering`、`num_sampler_logprobs`、保存策略及种子 |

记录间统一采用 `id@revision` 或 SHA-256 引用；任务输出和配置建议只能**请求**资源，实际物理设备列表与挂载边界由可信 `SiteRunner` 租约与 `bwrap` 注入。

### 2.2 `ExperimentPlan` · 一次可判定的实验

- 包含 `experiment_id`、`sop_step`、负责人、`site_ref`、`workload_ref`、`baseline_run_id`（必须引用原始未改基线而非上轮候选）、单项开关假设、预计影响路径与回滚点。
- **预登记裁决门槛**：在看到候选跑分前冻结主指标加速门槛（如 `max(1.02, 1 + 2 × baseline_spread)`）、最大允许窗口离散率（`10%`）、`δ`/`envelope`、非劣幅度 `delta_pp` 与停止条件。
- 阶段结论严格枚举为 `adopt`、`reject` 或 `inconclusive`（附差值、`N0–N5` 实测分级、波动率与原因）。

### 2.3 `AgentTaskPacket`、`AgentTaskResult` 与 `FINAL.json` / `WORK_LOG.md`

用于 API 控制面结构化输出（`--output-schema`）及 Codex/CLI 驱动的同构交接信封：

| 对象 | 核心字段与强类型约束 |
| :--- | :--- |
| `AgentTaskPacket` | `task_id`、`attempt_id`、`experiment_id`、`sop_step`、`site_ref`、`role`（`agent-0..5`）、`worktree_ref`、`target_commits`、`allowed_paths`、`readonly_paths`、`device_grant_ref`、`budget`（`wall_s`、`gpu_hours`、`token_limit`）、`input_refs`、`acceptance_ref`、`output_schema_ref` |
| `AgentTaskResult` | `task_id`、`attempt_id`、`job_id`、`driver`（`api \| codex \| claude \| agy`）、`session_ref`、**`status`**（枚举：`succeeded \| failed_retryable \| failed_fatal \| cancelled \| blocked`）、**`error_code`**（枚举：`null \| env_mismatch \| oom \| hang_timeout \| judge_rejected \| invalid_run \| sandbox_violation \| rate_limited \| quota_exhausted \| infra_error`）、`started_at`、`finished_at`、`git_commits_actual`、`changed_files`、`import_paths_actual`、`loaded_extensions_sha256`、`benchmark_result_ref`、`audit_ref`、`next_action` |
| `FINAL.json` | 位于沙箱工作区根 `$WORK/<task>/ws/FINAL.json`，由 Optimizer 每轮后持续刷新为当前已获证据最佳版本：`{"tree": "<worktree_or_branch>", "config": "<switch_json_or_null>", "latest_check_ref": "<path>", "updated_at": "<iso8601>"}`；任意时刻停机即凭此送入外部终审 |
| `WORK_LOG.md` | Optimizer 每轮必填：`round_id`、剖析关键表（`kernel_util.py` / 阶段占比）、单项改动与开关名、`time` 筛选及 `check` 结果（含完整 `runs/` 路径）；失败与无收益轮次须如实保留（禁止删改历史轮次） |

**重试幂等策略**：仅当 `status == "failed_retryable"`（如 `rate_limited`、`quota_exhausted`、`infra_error`）时沿用原 `task_id` 与会话 `thread_id` 自动退避续跑；构建、提交、作业启动与权重发布携带幂等键先对账已落地副作用；一旦 `failed_fatal`（如 `sandbox_violation`、`judge_rejected`）立即终止并等待 Formulator/Supervisor 核查。

### 2.4 `BenchmarkResult v2.0` · 双试点统一实测结构

推理与训练共用以下强类型结构（不适用分支可保留 `null`，`l40-frp` 试点 A 须完整填充 `inference` 与 `judge`）：

```json
{
  "schema_version": "2.0",
  "sop_step": "S3",
  "site_ref": "l40-frp@r1",
  "workload_ref": "pilot-vllm-infer@r1",
  "experiment_id": "vllm-l40-baseline",
  "run_id": "b0-vllm-native",
  "engine_refs": {
    "trainer": "trl@3dc70fba",
    "rollout": "vllm@5df63a7203"
  },
  "comparison_run_id": null,
  "provenance": {
    "git_commits": {"vllm": "5df63a7203", "trl": "3dc70fba"},
    "import_paths": {"vllm": null, "trl": null},
    "loaded_extensions": [],
    "env_manifest": "/data/lch/Projects/MyInfra/artifacts/myinfra_env_manifest.txt",
    "constraints_file": "/data/lch/Projects/MyInfra/artifacts/constraints_cu129.txt",
    "workload_snapshot": null,
    "dataset_hash": null,
    "seeds": [],
    "gpu_uuids": [],
    "writable_mounts": [],
    "build_ids": [],
    "compile_cache_state": "cold",
    "collector_versions": {}
  },
  "workload": {
    "steps": 120,
    "target_world_size": 2,
    "global_batch_size": null,
    "per_rank_batch": null,
    "train_token_budget": null,
    "timing_boundary": "job_start_to_final_save",
    "cache_state": null
  },
  "training": {
    "loss_completion_tokens": null,
    "wall_s": null,
    "effective_completion_tok_s": null,
    "rollouts_per_s": null,
    "step_mean_s": null,
    "step_p90_s": null,
    "is_ratio_p05_p50_p95": null,
    "is_ratio_mean": null,
    "clip_fraction": null,
    "policy_lag_histogram": null,
    "stale_drop_fraction": null,
    "drop_counts_by_reason": {},
    "gpu_active_concurrency_frac": null,
    "phase_times_ref": null
  },
  "inference": {
    "window_s": null,
    "offered_requests": null,
    "successful_requests": null,
    "failed_requests": null,
    "timed_out_requests": null,
    "zero_token_requests": null,
    "error_rate": null,
    "output_tok_s": null,
    "ttft_p50_ms": null,
    "ttft_p95_ms": null,
    "ttft_p99_ms": null,
    "tpot_p50_ms": null,
    "tpot_p95_ms": null,
    "tpot_p99_ms": null,
    "itl_p95_ms": null,
    "kv_cache_peak_util": null,
    "prefix_cache_hit_rate": null,
    "preemption_count": null,
    "slo_passed": null,
    "greedy_exact_match_rate": null,
    "logprob_cos_sim_min": null,
    "logprob_max_abs_diff": null
  },
  "memory_by_gpu_mib": {},
  "weight_sync": {
    "unique_payload_bytes": null,
    "transfer_ms": null,
    "exposed_sync_ms": null,
    "publish_to_ready_ms": null,
    "replica_acks_ref": null
  },
  "quality": {
    "evaluation_plan": null,
    "paired_scores_ref": null,
    "noninferiority_by_task": {},
    "frozen_rollout_ref": null
  },
  "stability": {
    "repeat_run_index": null,
    "oom_hang_nan": null
  },
  "judge": {
    "verdict": "pending",
    "tier_measured": null,
    "evaluator_sha256": null,
    "final_mode": false,
    "window_spread_pct": null,
    "invalid_run_signatures_hit": [],
    "real_path_passed": null,
    "power_clock_summary_ref": null
  },
  "evidence_refs": [],
  "resource_usage": {},
  "rollback_ref": null,
  "status": "pending"
}
```

- **推理口径补充**：`offered_requests == successful_requests + failed_requests + timed_out_requests`；**`zero_token_requests` 必须单独计数**以识别空输出退化，不与正常 1-token 完成混算；`TPOT` 仅在输出 `>= 2` tokens 时按 `(last_tok - first_tok) / (out_tokens - 1)` 统计；同时报 `logprob_cos_sim_min` 与确定性 `greedy_exact_match_rate`。
- **窗口有效性、B-C-B 与能耗Parity**：单次计时由多个连续窗口构成，若自身内部 `(max - min) / median > 10%` 或命中任一 `invalid_run_signatures_hit`（如 `TorchDispatchMode`/SAC 退化、窗口内重编译、Attention 回退），`judge.verdict` 置为 `INVALID` 并重测；外部 `check --final` 强制按 Baseline → Candidate → Baseline 三进程互验；同时通过 NVML（约 200 ms 采样）核对功耗墙引起的 SM 时钟漂移并报告 `J/sample`。
- **训练与显存口径**：`effective_completion_tok_s = loss_completion_tokens / wall_s`（跨 TP/PP 去重）；四卡与双卡按实际纳入训练位置统计；四项评测记录 `delta_pp` 与配对单侧 95% 置信下界；`memory_by_gpu_mib` 分列 `device_peak`、`torch_allocated_peak`、`torch_reserved_peak`、`activation_peak`。

### 2.5 `OptimizationRecipe`

每条配方必须记录 `recipe_id/revision`、`site_ref`、`engine_refs`、适用硬件/拓扑/精度标签（仅在实测站点后打标）、触发症状、排除其他瓶颈的消融证据、单项开关/补丁、对照基线/候选 run ID、实测增益与波动、投入卡时/能耗变化、`N0–N5` 等级、已知退化边界与回滚命令；无收益或证伪方向同样入库防重踩。

## 3. GRPO 同步契约、四门冻结裁判与实测 `N0–N5` 数值分级

### 3.1 `WeightSyncProtocol`

```yaml
transport: enum                  # upstream_adapter_file | cuda_ipc_adapter | full_bucket | inproc
run_id: str
policy_version: int
payload_hash: str
parent_version: int
target_replicas: list[str]
tensors: list                    # name, dtype, shape, storage_span, offset, ipc_handle
producer_event: str              # CUDA event recorded on trainer stream
replica_ready: list              # replica_id, version, hash, consumer_event, ack_ts
prefix_cache_policy: enum        # per_policy_version | drain_and_invalidate
```

- `prepare` 阶段写入非活动缓冲；全部目标副本返回匹配 `(policy_version, payload_hash)` 及消费端 CUDA 事件完成后控制面方切换接单版本；在途请求与旧缓冲/旧 KV 按引用计数持有到消费完毕，同 `(run_id, policy_version, payload_hash)` 幂等重放，同版本异摘要直接拒绝。
- **沙箱 IPC 约束**：启用 `cuda_ipc_adapter` 时，同一物理作业内的 Trainer 与 Rollout 进程**必须共享同一 Linux IPC namespace**；按跨作业 `bwrap` 隔离，不可在同一作业内部强拆 IPC namespace 导致 `cudaIpcOpenMemHandle` 失败。

### 3.2 四门冻结裁判、`N0–N5` 实测分级与裁判认证

借鉴 `ResearchBoost-Agent` 建立冻结裁判体系（代码置于沙箱只读 `bench/`、`numerics/`、`task/`）：

| 裁判门禁 | 检查内容与适用边界 | 失败判定 |
| :--- | :--- | :--- |
| **Gate 0（结构与有效运行）** | 入口 AST 未改动、纯 BF16 禁量化、`per_rank_batch` 与样本计数器未漂移、请求守恒、非张量元信息/RNG 指纹匹配、零 `invalid_run_signatures_hit` | `ERROR` / `INCORRECT` / `INVALID` |
| **Gate 1（B-C-B 收益门禁）** | 开发期 `time` 对照冻结基线均值；外部 `check --final` 在三独立进程跑 **Baseline → Candidate → Baseline**，逐窗口离散 `<= 10%`，加速比 `> max(1.02, 1 + 2 × baseline_spread)` | `no_benefit` / `INVALID`（不进入精度评价） |
| **Gate 2（逐比特等价 · N0）** | 固定种子与同一编译缓存下，1–2 步短用例张量（loss/grad/delta/optim/greedy output）逐比特一致（大张量用 pinned 异步 SHA-256 校验） | 非逐比特时转入 Gate 3（若某精确元信息失败直接 `INCORRECT`） |
| **Gate 3（统计与数值门禁 · N1–N2）** | 训练按冻结多随机种子短轨迹各终点偏差 `<= 3σ`（或 3→6 种子扩展判 `<= δ`）；单步对照参考变体 `gate = max(k × envelope, floor)`（前向 `k=2`，反向 `k=3`），超界但精确项全过时**先升级 FP64 仲裁**；纯推理要求确定性 greedy 一致 + 采样 logprob `cos_sim >= 0.9995` 与评测集配对非劣 | `INCORRECT`（超出 `3σ`/`δ`、FP64 仲裁失败或退化超过 `delta_pp`） |

#### 实测数值分级（`N0–N5`，审计反推而非自报）

| 等级 | 实测判定定义 | L40 纯 BF16 试点放行条件 |
| :--- | :--- | :--- |
| `N0` 逐比特等价 | 固定种子/缓存下前向、梯度与更新逐比特一致，且确认命中目标内核 | 自动放行（`check` PASS） |
| `N1` 数学重排等价 | dtype 与归约精度不变，仅改变计算/通信顺序或后端 | 自动阈值校验 + **Agent-5 只读审核代码确认无隐式降精度** |
| `N2` 累积精度变化 | 同实值函数但变更内部算子或状态累积精度（禁止用于全量量化） | **需课题组/负责人明确签字**，先过等舍入参考核验再过统计门 |
| `N3` 函数近似 | 近似激活、稀疏/截断近似（如改变标准计算函数） | 需严格质量非劣审查（一般不作为首轮 BF16 试点默认路径） |
| `N4` 训练动力学变更 | 修改 `score_centering`、超参、样本调度或跨更新复用中间态 | **必须单建 `WorkloadSpec` 对照组**（如 `score_centering=False` vs `True`），禁止与 `N0/N1` 混比 |
| `N5` 工作负载或评测违规 | 改变单卡有效负载、改短评测集、删步数或篡改计时边界 | **一律拒绝并立即回滚** |

> **上线前裁判认证（Pre-Handover Judge Certification）**：每次 Formulation 交付给 Optimizer 前必须完成：① **确定性基线双录**（两次独立录制逐比特一致）；② 冻结 `σ`、`δ` 与涵盖待改模块的合法变体 `envelope`；③ 运行**负向自测**（如故意删掉梯度、破坏随机流、切错配置）确保必挂，并加跑**微扰控制臂**（如 `lr × 1.02`）；④ 运行 **`traj-loo` 留一校准**（合法等效变体在所有留一子集上均通过 3σ，控制臂在所有留一子集上均被拒）；⑤ 计算裁判目录哈希写入外部 `judge.sha256`。**修订原则**：只有连原始基线自己都无法满足的项目才允许在业主批准下放松门禁，并同步记入 `task/judge_changes.md` 回放老候选；**绝不允许因为候选过不了门而放宽裁判**。

> **Deterministic Stand-In（确定性替身）**：当一个复杂迭代（如含单个重排 Attention/通信核的组合）仅有一个非 `N0` 模块时，须保留与参考一致的接口开关作确定性替身：先在替身配置下证明所有其余工程优化组合过 Gate 2 (`N0`)，彻底消除交互 bug 掩蔽后再切换真核走一次 Gate 3。

### 3.3 原子 Checkpoint 训练恢复边界

暂停接新 GRPO 组 → 排空/撤销在途组 → 同提交点持久化权重/adapter、optimizer、scheduler、RNG 状态、数据游标、已消费与未消费组清单及已发布 `policy_version` → 校验完整性后原子重命名标记 checkpoint 可用。恢复时先按未消费组清单和种子重建采样队列，并用紧邻恢复点小批次核对更新步号、样本 ID 与梯度无漏步无重复消费后再开放 rollout。

## 4. 并发策略与里程碑验收门（`A0`、`B0–B3`）

只读分析与各自 worktree 的编码可并发；占用实机的计时、profiling 与 `check --final` 严禁同机混跑干扰窗口（包括后台编译峰值与同机他卡启动）。

| 验收点 | 强校验签字证据 |
| :--- | :--- |
| **`A0`（控制面 + `bwrap` + 裁判框架）** | API 与 Codex 双驱动均通过 `bwrap` 沙箱仅见物理 GPU 0 完成同一冻结 BF16 探针；验证 `RO_PATHS` / `/data/lch/Projects/GRPO` 只读、环境变量/SSH 凭证清刷、`judge.sha256` & `harness-unchanged` 检查、超时/取消回收及 Codex 会话 `resume` |
| **`B0`（双试点基线与冻结裁判认证）** | 试点 A（推理）与试点 B（训练同步/异步及 `score_centering=False` 控制组）均完成基线双录、负向自测、控制臂、`traj-loo` 校验、`judge.sha256` 锁死，及基于 `kernel_util.py` 的首批热点清单 |
| **`B1`（单项 A/B 迭代）** | 每个入选候选均具备独立默认关闭开关、`WORK_LOG.md` 与 `FINAL.json` 追溯、零无效运行签名、`N0–N5` 实测评级、质量/数值对比及同口径相对原始基线差值 |
| **`B2 / B3`（外部终审、`REAL_PATH` 与扩展）** | `B2` 通过外部 `check --final`（独立三进程 B-C-B + 逐窗口扩展率）与 `accept.py`，随后通过 **`REAL_PATH`**（`max_steps=3, save_steps=2` 真实存盘恢复或服务端全生命周期并发测试）、四项评测非劣与三次完整稳定性运行（1/2 卡先签）；`B3` 仅在用户释放四卡独占窗口后实测扩展比、全副本版本同步与服务恢复 |
| **`S8`（移交与 SOP v1.0）** | 两试点均沉淀 `OptimizationRecipe`、更新通用 `skills/` 经验卡、完成第二位独立操作者盲重放与上游回滚演练后签署 SOP v1.0 |
