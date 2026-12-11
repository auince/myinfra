# 01 · 固定算力调优 SOP 与 L40 双试点实施方案

## 1. 标准流程 v0.2（Formulation → Sandbox Opt → Final & REAL_PATH）

一次调优用 `experiment_id` 串联站点、负载、基线、候选和决策。全流程由 **Formulator**（Agent-0/5 冻结环境与裁判）、**Optimizer**（`bwrap` 沙箱内工作的 Agent-1..4）与 **Supervisor**（规则监督者）分段协同。

| 步骤 | 输入与负责人 | 操作及工具 | 交付与放行依据 |
| :--- | :--- | :--- | :--- |
| S1 任务受理 | 负责人提供任务、样本、目标部署单卡负载（`B/N`）及成功条件；Agent-0 登记 | 明确推理到达率/尾延迟预算，或训练更新数/token 预算与质量门槛；列出允许改动的层级、精度政策、GPU 时预算与被保护服务 | 冻结 `WorkloadSpec`（显式隔离目标部署与本地卡数配置），无跨任务答案泄露 |
| S2 沙箱与环境构建 | 管理员提供站点入口；Agent-0 核验 | 盘点物理拓扑、NUMA、`RmProfilingAdminOnly` 等限制与软件栈；在 `bwrap` 无根沙箱内验证仅见分配的 `/dev/nvidiaN`、只读挂载、冷编译缓存路径、取消回收及 GPU 0 最小导入/计算探针 | `SiteProfile`、能力降级策略、`myinfra_env_manifest.txt`、空转与隔离探针通过 |
| S3 建立基线与冻结裁判 | 已验环境、固定负载；Agent-0/5 认证，Optimizer 只读接入 | 1) 锁定上游提交、`per_rank_batch`、数据顺序与冷/热编译缓存条件；2) **双录确定性基线**确认逐比特一致；3) 运行**负向自测**（删梯度/改随机流/切坏配置）与**控制臂**（如 `lr × 1.02`）并通过 **`traj-loo`** 留一校准；4) 生成 `judge.sha256` 并将 `bench/ numerics/ task/` 置为沙箱只读；5) 初始化 **`Fast-Path Inventory`**（记录现有融合核入口、trace 名与回退条件） | `baseline_run_id`、冻结 `δ/σ` 与合法变体 `envelope`、`judge.sha256`、可重放清单与负向测试报告 |
| S4 四层剖析与瓶颈定位 | 基线时间线与 trace；Agent-5 联合引擎负责人 | 按 **Stage → Module → Op → Kernel** 逐层对齐主机、设备、通信与 I/O；核级运行 `kernel_util.py`（Kineto 或 `nsys --cuda-graph-trace=node`）结合 142 SM 网格覆盖度与字节模型带宽下界，将每个热点标为三类之一：①**已存在但未命中的快路径**；②**配置或后端错配**；③**真实的新优化机会** | 附字节模型与阶段占比的假设清单（含反证方法与 `INVALID` 签名排查结果）；不凭 `nvidia-smi` 利用率猜瓶颈 |
| S5 设计实验（`L0–L4` 阶梯） | 排序后的假设；Agent-0 与实现者 | 遵循 **`L0` 配置开关 → `L1` 库/后端切换 → `L2` 小范围参数扫描（2–6 项） → `L3` 图/Python 改写 → `L4` 定制算子** 阶梯；同瓶颈类别先在 `Fast-Path Inventory` 查重，禁止跳过 L0/L1 直接手写 L4；写清单项开关（默认关闭）、冻结对比变量、质量护栏、回滚点与 ≤30 分钟/轮节奏 | `ExperimentPlan`（引向原始基线，而非上次接受的候选，避免误差逐轮累积） |
| S6 单项 A/B 与每轮自检 | 计划与隔离 worktree；实现者执行 | 每轮严格遵循“剖→改一处→`time`/`check` 筛选→记账”：先做微基准、无效运行签名扫描与 `N0–N5` 数值对照；所有比较均与**原始基线**对比；无收益或失败实验同样如实记录；每轮更新 `WORK_LOG.md` 与 `FINAL.json`（指向当前最优已验证树与开关配置）。**在 `short`（<5 µs）、`under-filled`（<50% SM）或重复短核链未尝试前，禁止宣布优化进入平台期** | 同原基线的成对差值、`BenchmarkResult`、最新 `WORK_LOG.md` 与 `FINAL.json` |
| S7 外部终审、`REAL_PATH` 与扩展 | 候选 `FINAL.json`；外部 Harness 与 Agent-5 验收 | 外部 Harness 在沙箱外校验 `harness-unchanged` 与 `judge.sha256`，注入 `task/final-evaluation` 标记运行独立三进程 **Baseline → Candidate → Baseline（`check --final`）** 及 **`accept.py`**（含逐窗口离散率 `(max-min)/median <= 10%`）；通过后执行 **`REAL_PATH`** 短真实运行（覆盖真实数据、完整存盘与断点恢复，或服务端并发+缓存切换+优雅退出）；组合改动另建对照并分项签署 1/2/4 卡矩阵 | `check --final` PASS、`accept.py` 签字、`REAL_PATH` 报告、三次长稳与回滚演练记录 |
| S8 交付与经验回流 | 集成证据；Agent-0/5 与站点负责人 | 交付精确提交、开关集合、重放脚本、NVML 功耗/频率报告、监控口径与上一可用版本；将验证有效或明确证伪的新快路径/经验回写 `OptimizationRecipe` 与通用 `skills/` 卡片 | 定版 `OptimizationRecipe`、`skills/` 更新与 SOP 修订项 |

## 2. 从四层观测与确认消融选择优化层级

绝不把 `nvidia-smi` 表面利用率直接当作计算饱和。发现可疑现象后，先做表中的低成本**确认消融（Confirming Ablation）**再投入开发：

| 现象 | 确认消融与先查清单 | 对应层级与改动方向 |
| :--- | :--- | :--- |
| 推理或训练尾延迟 / 空闲间隙高 | 用 Kineto / `kernel_util.py` 对齐 GPU 内核投影耗时与墙钟；统计 `short`（<5 µs）核占比、`.item()` 主机同步点与 `graph miss` | `L0–L1` 消除隐式 sync、修复 CUDA Graph / `reduce-overhead` 捕获条件；若图内仍被大量短核连锁主导，进入 `L4` 链融合 |
| 快路径疑似“装了但没走” | 检查 trace 中是否出现预期融合核而非拆散小算子；检查 `TorchDispatchMode` / SAC 是否永久毒化 `torch.compile` 回退 eager，或触发 `recompile_limit=8` 静默回退 | 先修 dtype / stride / 对齐守卫、隔离 dispatch mode 或用 `TORCH_LOGS=recompiles` 去重动态形状，避免重复造轮子 |
| 算子耗时占主导 | 用 `kernel_util.py` 建立字节模型计算真实达成带宽与 SM 覆盖率（对比 142 SM）；区分带宽受限（Norm/Elementwise/Layout）与计算受限（GEMM/Attention） | 带宽类先看 `L1` 融合后端与消除冗余 `.contiguous()`/拷贝，再到 **`L4` 先融合 GEMM 之间的访存链**（如残差+Norm、QK-Norm+RoPE），不急于强融进 GEMM 主循环 |
| 疑似通信阻塞 / 多卡扩展差 | **硬规则：疑似通信瓶颈先查 straggler 与异步 GC/GIL**——对比同 `per_rank_batch` 单卡耗时、统一关闭自动 GC 改为步界手动回收、核对 NUMA 绑核 | 排除慢 rank 后，再对照通信-计算重叠比例、DDP bucket、版本化 LoRA/全参分桶发布与 IPC 直传 |
| 显存临界或 OOM | 固定 `per_rank_batch` 与有效 token，拆解参数、优化器、激活峰值与分配器预留；先证激活下降再评估放松重计算 | `L0–L3` varlen packing、分块 logprob/loss、选择性重计算与卸载策略 |
| 数据读取或保存停顿 | 缓存一份真实 batch 复用以剥离 `next(it)` 耗时；对比冷热 Page Cache 与跨 Socket 写盘阻塞 | `L0/L3` `pin_memory`、异步 prefetch、Socket 1 数据/reward/存盘卸载及异步 checkpoint |

每次估算单项加速比上限前，严格按当前时间线中真实暴露的时长计算；正式计时与剖析开销分账，禁止混入稳态窗口。

## 3. 试点 A · vLLM 推理（`l40-frp`）

**问题。** 在 `l40-frp` 既定卡数与原生 **BF16 禁量化**约束下，`Qwen3-4B` 在给定首 token 与后续 token 尾延迟（TTFT/TPOT P95）预算内，能够稳定服务多少有效输出 `tok/s`？历史 GRPO 中的 `433.4 tok/s` 仅作活跃生成窗口选点参考。

| 环节 | 本试点的操作与交付 |
| :--- | :--- |
| S1–S3 | 固化真实可重放请求轨迹（到达时间序列、输入/输出长度分布、采样种子、前缀复用模式）；在线流式服务与离线吞吐建独立冻结裁判。在已验证 `myinfra`（`vLLM v0.32.0 @ 5df63a7203`）上先完成低并发正确性基线并双录确定性 greedy 样本，再扫并发至饱和，生成 `judge.sha256` |
| S4–S6 | 使用真实 `.py` 脚本 + `VLLM_WORKER_MULTIPROC_METHOD=spawn` 启动服务（严禁 stdin `<script>` 启动）；采集队列、prefill/decode、KV 水位、抢占、host launch gap 与 `kernel_util.py` decode 阶段短核链统计。每次只启用一个可开关候选，对照原生冻结基线重放；主指标为满足 TTFT/TPOT P95 与错误率 SLO 内的 `output_tok_s`，并单列 `zero_token_requests` |
| S7–S8 | 外部 Harness 运行独立三进程 B-C-B `check --final` 与 `accept.py`；随后执行 **`REAL_PATH`** 验证（完整服务端拉起 → 并发流式请求 → 前缀缓存切换/失效 → 优雅停止释放显存）。覆盖单卡、DP=2（以及获准独占窗口后的 DP=4），完成上游配置回滚重放后输出推理配方 |

### 试点 A 的四门裁判、BF16 数值非劣门禁与候选方向

- **Gate 0（结构与有效运行检查）**：验证非量化 BF16 约束（权重/KV/算子 dtype 清单无 FP8/INT8 偷偷回退）、请求总数守恒（`successful + failed + timed_out == offered`）、无 `compile` 失效/attention 静默回退/异常重编译签名，且单独记录 `zero_token_requests`。
- **Gate 1（B-C-B 收益门禁）**：逐窗口内部离散率 `<= 10%`；SLO 合格前提下，候选吞吐相对同 SLO 原生基线加速比超 `max(1.02, 1 + 2 × baseline_spread)`，同时归档 NVML 功耗、SM 时钟与 `J/sample`。
- **Gate 2 & Gate 3（数值与质量门禁）**：确定性 greedy 子集要求逐 token 精确匹配（`N0`）；对于 CUDA Graph 分桶、算子重排或调度改变（`N1`），固定 prefix + token 历史核对采样 logprob 须满足 `cos_sim >= 0.9995` 且误差不超合法参考变体 `2 × envelope`，同时完成代表性评测集非劣检验。
- **候选切入点（均以实测热点为准）**：
  1. **Runner、CUDA Graph 与采样路径**：先核对 `vLLM V1` 默认图捕获、`LBNHC` KV 布局与 `FlashInfer` 采样是否已全部激活；仅当瓶颈落在 Python launch gap 或多阶段分段时试验定制 `Runner`，按实际请求并发分桶（如 32/64/128）捕获图；采样路径对应本地源码 `/data/lch/Projects/MyInfra/vllm/vllm/v1/sample/sampler.py` 与 `/data/lch/Projects/MyInfra/vllm/vllm/v1/sample/ops/logprobs.py`。
  2. **Decode 短核链与 KV / 批处理**：利用 `kernel_util.py` 识别 `Qwen3-4B` decode 阶段未填满 142 SM 的短核链；按固定轨迹与 SLO 扫批预算，并验证同版本前缀缓存命中与跨版本缓存隔离。
  3. **原生投机解码候选**：仅在重复/模板化提示词占比高时评估原生 n-gram / suffix 解码并保留开关与接受率对比。

## 4. 试点 B · TRL GRPO 训练（`l40-frp`）

**问题。** 在相同更新数、有效 token 预算、采样分布和四项评测质量非劣要求下，双卡完成一次 GRPO 实验能加速多少？本试点中 `vLLM` 为锁定依赖引擎（绑定明确构建 ID）；若要叠加试点 A 的推理加速版本，须另建独立组合实验组，保留仅改 TRL 侧的单因素对照组。

- **S1–S3（双对照组与 Amdahl 前置策略）**：20 步冒烟后，在锁定栈 `/data/lch/Projects/MyInfra/{trl,vllm}`（`trl@3dc70fba` + `vllm@5df63a7203`）上分别运行原生同步与原生异步各 120 步（冻结数据顺序、随机种子、G、token 预算、更新数与保存策略）。
  - **同目标同步 vs 异步对齐**：本地配置 `/data/lch/Projects/MyInfra/trl/trl/trainer/async_grpo_config.py#L336` 显示异步 GRPO 默认启用 `score_centering=True`（要求每位置返回采中 + top-K 候选 logprobs，且第 438 行强依赖 `num_sampler_logprobs >= 1`）。为避免把奖励函数差异（`N4`）混作系统加速，**B0 必须预先单独建组运行 `score_centering=False` 的 clipped-GRPO 异步对照组**，与同步 clipped-GRPO 基线严格同目标对齐。
  - **Amdahl 瓶颈协同推进**：如第 00 章实测，$T_{\text{train}} \approx 2.25 \times T_{\text{gen}}$ 使纯异步重叠上限受制于 `1.44×`；因此 B0→B1 须将**训练侧前反向/显存/分块热点**与**异步队列/版本化发布**并行提上优先级。
- **S4–S6（剖析、确定性替身与局部对比）**：对齐 rollout、打分、队列等待、权重发布、前反向与 checkpoint 耗时；用 `kernel_util.py` 与 `ChunkedLogProbFunction.backward`（`/data/lch/Projects/MyInfra/trl/trl/kernels/chunked_logprob.py#L635`）实际内存快照锁定真瓶颈。当组合中仅有一个已知非逐比特算子时，启用 **Deterministic Stand-In（确定性替身）**：先以参考算子替身让其余工程优化全部过 Gate 2（`N0`），消除叠加掩蔽 bug，最后再切回目标算子走一次 Gate 3（`N1`）统计验收。
- **S7–S8（终审、`REAL_PATH` 与恢复验收）**：外部 B-C-B `check --final` + `accept.py` 后，强制运行 **`REAL_PATH`（真实混合数据 `max_steps=3, save_steps=2` 触发原子存盘、停机并由下一边界精确恢复核对无漏步/重消费）**；完成 4 项配对评测单侧 95% 置信下界非劣检验与 3 次完整长稳运行。1/2 卡结果先签字，4 卡扩展在独占窗口单验后另签。

> **本地源码核对锚点**（均指向 `L40-FRP:/data/lch/Projects/MyInfra/`，避免直连 GitHub 超时）：
> - 异步 GRPO 与 adapter 机制文档：`/data/lch/Projects/MyInfra/trl/docs/source/async_grpo_trainer.md`
> - DP>1 回退 merged sync 的上游限制：`/data/lch/Projects/MyInfra/trl/trl/trainer/async_grpo_trainer.py#L2972-L2980`
> - `score_centering` 默认与采样 logprob 校验：`/data/lch/Projects/MyInfra/trl/trl/trainer/async_grpo_config.py#L336`
> - 分块 logprob 反向实现：`/data/lch/Projects/MyInfra/trl/trl/kernels/chunked_logprob.py#L635`

### B 的策略发布与缓存一致性

首版以不可变 BF16 基座 + 版本化 LoRA adapter（先测磁盘热发布基线，再对比 CUDA IPC 零拷贝直传）为主线。入口位于 `/data/lch/Projects/MyInfra/trl/trl/generation/weight_transfer.py` 与 `/data/lch/Projects/MyInfra/vllm/vllm/distributed/weight_transfer/`。

1. **准备与原子版本切换**：Trainer 为每次更新分配 `(run_id, policy_version, payload_hash)`。各 rollout 副本在非活动缓冲接收载荷并等待 CUDA 完成事件确认，控制面收齐目标副本 ACK 后切换接单路由版本；在途 GRPO 组与旧缓冲按引用计数释放；失败回退旧版，同摘要重放幂等。4 卡扩展需显式修补/绕过上述 `async_grpo_trainer.py#L2972` 对 `data_parallel_size > 1` 强制回退全参 merged sync 的限制，验证逐副本 ACK。
2. **缓存一致性与幽灵梯度防护**：KV 缓存键必须同时纳入模型、adapter 身份与 `policy_version`。若存在 `no_grad` 原地覆写有梯度张量切片的 KV 复用路径，需按“假梯度/幽灵梯度”核查是否保留上游精确语义（不擅自静默改写，先过 Gate 2/3）。在生成中途切换版本时，须对照各自独立加载参考模型验证逐 token logprob 对齐。
3. **BF16 数值与时间度量**：连续 BF16 原地差分易累积舍入漂移；若 LoRA 推理成为瓶颈，可测试从不可变基座与新 adapter 单次合并后按同协议发布，并在连续切换多轮后复检权重/输出。每次发布记录 `unique_payload_bytes`、`transfer_ms`、`exposed_sync_ms` 与 `publish_to_ready_ms`（LoRA P95 挑战 `< 15 ms`；全参 8.04 GB 单路 Gen4 x16 物理传输下限 ~255 ms，`< 250 ms` 仅考核分桶重叠后的暴露阻塞）。

### B 的训练目标、Packing 与显存

1. **训练与采样开关明确化**：`WorkloadSpec` 锁定 `loss_type`、`score_centering`、`num_sampler_logprobs`、温度、top-p/top-k 与 `dtype="bfloat16"` / `device_map=None`，并冻结一批完整 rollout（含 prompt/group/版本、行为 logprob、候选集、mask、reward、advantage）作快速数值对照。
2. **Varlen packing 与分块反向**：先量化原生 padding 比例再做 `cu_seqlens` varlen packing 对照，严格隔离样本间 attention、position、label shift 与 loss mask；对照 `ChunkedLogProbFunction.backward` 决定是否融合 LMHead logits + logprob + entropy + GRPO loss，先测真实激活峰值下降，再单独评估调整 selective activation checkpointing（SAC）策略，同时警惕 **SAC 引发的 `TorchDispatchMode` 永久毒化 `torch.compile`** 陷阱。
3. **静态图与功耗边界**：按真实长度分桶比较 eager 与区域 `torch.compile`（零重编译与零回退验证），记录冷编译、NVML 功耗墙对 SM 时钟的拉低效应及最终 `J/sample`。

## 5. `l40-frp` 深入调优候选（已校准 `v0.32.0` 实机路径）

本地优化涵盖 NUMA 绑核（Socket 0 对应 GPU 0–3，Socket 1 承载数据/reward/存盘卸载）、PCIe Gen4 P2P/SHM/NCCL 通信调优、Page Cache 预热及基于 `sm_89`（CUDA 12.9 + conda GCC/G++ 12.4.0）的算子定制。涉及 L2 持久访问提示（96 MiB L2）时按硬件支持的 set-aside 窗口做单因素消融。

| 候选方向 | 实机本地源码入口（`L40-FRP:/data/lch/Projects/MyInfra/`） | 启用条件与 L4 工程守卫重点 |
| :--- | :--- | :--- |
| QK-Norm + RoPE + KV Cache 融合 | `vllm/csrc/fused_qknorm_rope_kernel.cu`、`vllm/csrc/cache_kernels.cu`、`vllm/csrc/cache_kernels_fused.cu` | 先确认 trace 中 Qwen3 `Q=32, KV=8, head_dim=128` 路径未命中现有融合核或存在长串短核链，严禁假设不存在的合并文件 |
| Residual + RMSNorm | `vllm/csrc/layernorm_kernels.cu` | 先核对上游 `fused_add_rms_norm` 与 `H=2560` FP32 归约误差，有余量再做 L4 |
| 分块 LMHead + LogProb / Entropy + GRPO Loss | `trl/trl/kernels/{chunked_logprob,logprob_entropy,chunked_divergence}.py` | 同冻结 rollout 验前/反向误差（`k=2/3 × envelope`）与显存峰值，覆盖多种 loss 与 mask 边界 |
| SwiGLU 激活 | `vllm/csrc/activation_kernels.cu` | 仅当 `FFN=9728` 相关短核链占比显著时评估访存带宽收益 |
| GEMM / Attention 分发 | `vllm/csrc/attention/`、`vllm/vllm/v1/attention/backends/` | 核对实际 M/N/K 与后端选择，防止小 shape/单一长度退化或选错调优表 |
| LoRA 应用与基座重合并 | `vllm/vllm/lora/ops/` | 先比版本化 adapter 与从基座合并的切换延迟，再评估 L2 持久化提示 |
| PCIe 集合通信 | `vllm/csrc/custom_all_reduce.cu`、`vllm/vllm/distributed/` | 确认 trace 命中目标通信路径且已排除 straggler 后再评估消息分桶与自定义规约 |

> **L4 定制算子强制工程规则**：新增核函数必须注册 PyTorch custom op（含 fake/meta 与训练态 autograd 分支以免打断 `torch.compile`）；记录守卫回退计数；若某实现声称 `N0` 逐比特等价，首次调用可执行一次性实时比对并在失配时安全回退；所有新快路径须追加至任务的 `Fast-Path Inventory` 并按 NVML 实测端到端加速比与 `J/sample` 判定去留。

## 6. 从双试点定版 SOP v1.0

Agent-5 按 S1–S8 并排汇总 `pilot-vllm-infer` 与 `pilot-trl-grpo` 的全量证据，抽提通用冻结裁判模板、引擎特有适配器检查与 `l40-frp` 硬件前提，同步回收被证伪方向与无收益记录至 `OptimizationRecipe` 及 `skills/`。待第二位独立操作者完成双试点回放、回滚演练与 `REAL_PATH` 复现且确认缺口修订后，正式签署 SOP v1.0。[交接与定版清单](./03_AGENT_HANDOFF_PACK.md)
