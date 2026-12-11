# 00 · 框架章程、课题组接入条件与 L40 试点档案

## 1. 项目边界与核心治理原则

学校或课题组可以在自己的控制端部署 MyInfra。一次调优针对一份固定的站点配置（`SiteProfile`）、特定引擎版本和明确的工作负载（`WorkloadSpec`）。同一组对照固定机器、软件基线、工作量和质量目标；更换驱动、GPU 拓扑或请求分布时创建新配置版本并重测。

借鉴 `ResearchBoost-Agent` 的实证工程经验，所有站点统一遵守以下四项治理原则：

1. **制定者—优化者—监督者分离与冻结裁判（Frozen Judge）。** 由 Formulator（人或独立制定者角色）在优化者接入前构建、认证并哈希锁定 `bench/`、`numerics/`、`task/`，并在沙箱中置为只读。优化者不得修改评判逻辑或自建计时/验收口径，最终裁决由外部 Harness 运行独立 B-C-B（Baseline → Candidate → Baseline）流程得出。
2. **实测数值分级（Measured `N0–N5`）。** 数值影响等级由工具清单检查、字节级核对与统计闸门实测反推，**绝不信任优化者自报等级**；触发语义改写、改变随机流、调整工作量或隐含降低精度的候选一律按对应等级拦截或拒绝。
3. **单卡负载遵循目标部署口径。** 训练与推理的单卡负载按目标部署 `per_rank_batch = global_batch_size / target_world_size` 冻结，禁止为了吃满本地显存或改善通信比而擅自放大单卡 batch（改变算子 shape 与瓶颈分布）。
4. **无答案泄露与规则级监督。** Formulator 不向优化者任务描述泄露其他任务的有效开关、已知加速比或优化路线；Supervisor 仅在规则违背、事实偏差或平台异常时做规则提醒（`steer`），不直接干预具体优化技术路线。

| 使用者 | 提供的输入 | 最终获得的交付 |
| :--- | :--- | :--- |
| 课题负责人 / 工作负载负责人 | 代表性模型和任务、目标部署单卡负载、允许的精度与质量门槛、可用加速卡时 | 经冻结裁判与 `REAL_PATH` 验证的加速版本、质量证据与适用边界 |
| 集群管理员 | 节点、加速器与互连拓扑、资源窗口、隔离方式、存储配额与被保护服务 | 可审计的沙箱租约与回收记录、监控项、回滚步骤 |
| 引擎开发者 / Formulator | 可构建提交、固定入口、确定性基线双录与负向自测、参考输出 | 经对照的参数或补丁、可重放清单、失败归因与 `OptimizationRecipe` |

### 1.1 每个站点的接入记录

| 对象 | 需要填写或实测的内容 |
| :--- | :--- |
| `SiteProfile` | 唯一站点 ID 与修订号（如 `l40-frp@r1`）、节点/设备稳定 UUID、显存与互连拓扑、NUMA、CPU/RAM、存储与配额、驱动/编译链、可用 profiler、沙箱后端（`bwrap`/调度队列）、受保护服务、数据与日志留存边界 |
| `WorkloadSpec` | 推理/训练类型、主引擎与依赖引擎及锁定提交、模型/tokenizer/数据版本、精度政策（本试点纯 BF16 禁量化）、目标 `global_batch_size/target_world_size` 与本地 `per_rank_batch`、可重放输入、计时边界、主指标、质量与稳定性门禁 |
| `ExperimentPlan` | 不可变参考配置、单项开关假设、设备租约、可比条件、预登记 `δ`/`envelope` 与非劣幅度、B-C-B 窗口波动率上限、异常停机与回滚入口。详见 [协作与验收](./02_MULTI_AGENT_COLLAB_GUIDE.md) |

### 1.2 实施里程碑

1. **A0（控制面与冻结裁判最小闭环）。** API 与 Codex/CLI 双驱动分别在无根 `bwrap` 硬件沙箱内调用同一受控后端，完成冻结的 GPU 0 BF16 单步/冒烟探针，验证 `judge.sha256`、`harness-unchanged` 与超时/取消回收。
2. **B0–B3（双试点端到端验证）。** 分别完成 `pilot-vllm-infer` 与 `pilot-trl-grpo` 的冻结裁判认证（Formulation）、S1–S8 调优、`check --final`（B-C-B）及 `REAL_PATH` 验收与回滚演练；先交接 1/2 卡结论，四卡在独占窗口实测后另签。
3. **SOP v1.0 定版与跨组复用。** 汇总两试点共同流程、引擎适配器缺口与跨站点复用 `skills/`，完成独立重放后定版 SOP v1.0。

## 2. 首个站点 · L40-FRP（`site_id: l40-frp`）

本节记录 `l40-frp` 实机参数与已验证的专用软件环境。`pilot-vllm-infer` 与 `pilot-trl-grpo` 均使用 `Qwen3-4B` 原生 BF16（权重、激活主路径与 KV cache 均不量化，归约与优化器状态核对为 FP32）。日常通过 `bwrap` 按物理卡仅暴露 GPU 0 或 GPU 0/1；四卡独占窗口单列审批。

### 2.1 控制端与试点仓库 / 环境

| 资源 | 实机记录与约定 |
| :--- | :--- |
| 控制端 | Mac，Python `/Users/auince/.local/bin/python3.11`。文档与控制面 `agent_framework/` 维护于 `/Users/auince/orca/workspaces/infra/L40优化/` |
| 本地 Codex CLI | `/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex`（记录版本 `0.176.0-alpha.10`）。试点调用固定 `-C "/Users/auince/Documents/ChatGPT/antigravity-use"`，按需 `--add-dir`，只读诊断角色强制 `-s read-only` 并清空 `SSH_AUTH_SOCK` |
| 远端源码（基线分支） | `/data/lch/Projects/MyInfra/vllm`（基线分支 `l40/base-v0.32.0`，commit `5df63a7203`）与 `/data/lch/Projects/MyInfra/trl`（基线分支 `l40/base-3dc70fba`，commit `3dc70fba`）；`main` 分支保持纯净不直接修改。多 Agent 在 `worktrees/` 隔离开发，严禁多 worktree 争抢写同一 `site-packages` editable 入口 |
| 专用 Conda 环境（已验证） | `/home/user/miniforge3/envs/myinfra`（占用 `11G`；使用 `-p` 显式路径创建以绕开 `~/.condarc` 优先列表 `/data/lzq/Program/Ship/envs`）。环境钩子位于 `etc/conda/{activate.d,deactivate.d}/zz_myinfra_env.sh`；版本约束与清单归档在 `/data/lch/Projects/MyInfra/artifacts/{constraints_cu129.txt,myinfra_env_manifest.txt}` |
| 只读历史与模型资产 | 历史 `/home/user/miniforge3/envs/trl_lzq`（`torch 2.11.0+cu128 / trl 1.13.0.dev0 / vllm 0.21.0`）与数据集目录 `/data/lch/Projects/GRPO/` 严格只读；试点模型权重位于 `/data/ycj/projects/ckpts/Qwen3-4B` |

### 2.2 L40-FRP 算力端硬件、隔离与实测软件栈

以下均在 `L40-FRP` 上实测核验；每次启动正式计时前由 `SiteRunner` 重新采集驱动、GPU UUID、占用与磁盘余量。

| 维度 | 实测配置与特征 | 实验与安全约束 |
| :--- | :--- | :--- |
| CPU 与 NUMA | 双路 AMD EPYC 7513，128 逻辑 CPU，8 个 NUMA 节点。Socket 0 的 GPU 0/1/2/3 分别对应 Node 3/2/1/0（逻辑核 `24–31,88–95`、`16–23,80–87`、`8–15,72–79`、`0–7,64–71`）；Socket 1 为 Node 4–7（`32–63,96–127`） | 绑核前按 PCI 地址复核；可对照测试将 reward、tokenization 与异步保存卸载到 Socket 1 |
| 内存与存储 | 251 GiB RAM（可用约 225 GiB）。系统 NVMe 根盘 `/` 清理后当前余量 **`307G`**（使用率 `82%`）；`/data` 为 29.1 TB RAID，余量 **`3.2T`**（`89%`） | 所有新环境缓存（`TMPDIR`、`PIP`、`UV`、`HF_HOME`、`CCACHE`、`TRITON`、`INDUCTOR`、`TORCH_EXTENSIONS`）、worktree 与构建输出全部写 `/data/lch/` |
| GPU 与互连 | 4× NVIDIA L40（Ada `sm_89`，142 SM，96 MiB L2，~864 GB/s GDDR6，PCIe Gen4 x16）。`topo -m` 为 `SYS`，peer probe=1 | GPU 0↔1 实测单向带宽、延迟与通信计算重叠；4 卡实验仅在用户清退共享窗口后申请 |
| 编译与剖析工具链 | 驱动 `575.57.08`（CUDA 最高支持 `12.9`）；宿主机 `/usr/bin/g++ 10.5.0`。`myinfra` 内已配齐 `Python 3.11.15`、`conda-forge gcc/g++ 12.4.0-2`（含无前缀 `gcc/g++` 包装与 `CUDAHOSTCXX`）、`CUDA 12.9`（`nvcc V12.9.86`）、`cmake 4.5.1`、`ninja 1.13.2`、`ccache 4.14.4`、`rustc 1.95.0`、`uv 0.13.14`；宿主机带 `nsys 2024.6.2`、`ncu 2025.2.1` | 宿主机内核设置 `RmProfilingAdminOnly=1`，非 root 无法读取 `ncu` 硬件性能计数器；常态剖析统一采用 PyTorch Profiler (Kineto)、`nsys --cuda-graph-trace=node` + `kernel_util.py`、CUDA Event 阶段计时与 NVML 200ms 功耗/频率采样 |
| 沙箱与共存服务 | 宿主机 `/usr/bin/bwrap` 与 `/usr/bin/unshare` 已实测非 root 可直接创建 `/dev` 隔离；`/var/lib/docker` 位于 `/` 且已有 24 个运行中容器。GPU 2/3 上运行 `sglang` TP2 服务（PID `2437541/2438082/2438083`，各占约 39 GiB） | 采用 **`bwrap` 无根硬件沙箱**替代 Docker：按授权 GPU 的 UUID 解析并绑定对应字符设备（L40-FRP 实测 GPU 0 对应 `/dev/nvidia3`），使用 `--proc /proc` 新挂载 procfs，保留宿主 PID namespace，同作业 Rollout↔Trainer 共享 Linux IPC namespace（保障 `cudaIpcOpenMemHandle`） |
| `myinfra` 核心软件与通信环境变量 | `torch==2.13.0+cu129`、`torchvision==0.28.0+cu129`、`torchaudio==2.11.0+cu129`、`torchcodec==0.16.0+cu129`、`cuda-toolkit==12.9.1`、`nccl (2, 29, 7)`、`triton==3.7.1`、`flashinfer==0.7.0.post1`、`nvidia-cutlass-dsl==4.8.0`、`xgrammar`、`llguidance==1.7.6`、`vllm 0.32.0`、`trl 1.21.0.dev0`、`transformers 5.19.0`、`peft 0.22.0`、`accelerate 1.16.0`、`deepspeed 0.20.3`、`math_verify`、`mcp`、`pydantic 2.14.4`、`openai 3.66.0`、`anthropic 2.20.0`、`httpx 0.29.0`（`pip check` 零冲突） | `zz_myinfra_env.sh` 固定 `NCCL_CUMEM_HOST_ENABLE=0`、`NCCL_CUMEM_ENABLE=0`、`NCCL_IB_DISABLE=1`、`TORCH_CUDA_ARCH_LIST=8.9`、`HF_ENDPOINT=https://hf-mirror.com`；国内包源优先 Aliyun / SJTU `cu129` 与 TUNA PyPI；离线评测加设 `HF_HUB_OFFLINE=1` |

### 2.3 上游提交选择、踩坑修正与已验探针结果

- **已验证主基线：`vllm v0.32.0`（提交 `5df63a7203`，分支 `l40/base-v0.32.0`）+ `trl@3dc70fba`（分支 `l40/base-3dc70fba`）+ `torch==2.13.0+cu129`。**
  本地离线依据：`/data/lch/Projects/MyInfra/vllm/pyproject.toml#L34`（`requires-python = ">=3.11,<3.15"`）、`/data/lch/Projects/MyInfra/vllm/CMakeLists.txt#L16,L24-L26`（强制 C++20 与 `GCC >= 11.3`）、`/data/lch/Projects/MyInfra/vllm/requirements/cuda.txt#L7`（`torch==2.13.0`）。该版本完整满足 `TRL@3dc70fba` 依赖的 `0.26–0.32` 特性门控（仅 `enable_extensible_kv_cache` 需 `0.34.0`，非本试点所需）。
- **为何否决原方案中的 `vllm@566215bbbb`**：实查该提交的 `requirements/cuda.txt` 强制锁定 `torch==2.14.0` 与 `[cu13]` 依赖包，而 `L40-FRP` 驱动 `575.57.08` 最高仅支持 CUDA `12.9`，无法在原生环境加载 `cu13` 运行时。
- **安装与多 Worktree 关键工程约束**：
  1. **`cu13` 隐式污染拦截**：PyPI 默认索引的 `torchcodec==1.0.0` 链接 `libnvrtc.so.13`，会在 `from vllm import LLM` 或 `from trl import GRPOTrainer` 时直接报 `OSError` 崩溃；必须由 `/data/lch/Projects/MyInfra/artifacts/constraints_cu129.txt` 锁定 `torchcodec==0.16.0+cu129`（来自 SJTU `cu129` 源）与 `nvidia-cutlass-dsl==4.8.0`，并卸载 `nvidia-cutlass-dsl-libs-cu13`。
  2. **无前缀 `gcc`/`g++` 覆盖与工作树 `.abi3.so` 隔离开销**：`conda-forge` 必须安装 `gcc=12.4.0 gxx=12.4.0` 才能覆盖宿主机 `g++ 10.5.0`。`VLLM_USE_PRECOMPILED=1` 会在 `vllm/vllm/` 下解压约 850 MB 被 `.gitignore` 忽略的 `*.abi3.so`（主扩展为 `_C_stable_libtorch.abi3.so`）；新建 `git worktree` 时不会自动复制这些 `.so`，因此纯 Python 修改 worktree 须自动软链基础 `.abi3.so` 并用作业独立 `PYTHONPATH` 覆盖导入，C++/CUDA 改动 worktree 须在独立构建目录以 `CCACHE_DIR` 与受限 `MAX_JOBS` 重编。
  3. **多进程启动方式**：vLLM V1 必须使用 `VLLM_WORKER_MULTIPROC_METHOD=spawn` 且从包含 `if __name__ == "__main__":` 的真实 `.py` 文件启动（stdin heredoc 会因 `_fixup_main_from_path('/home/user/<stdin>')` 失败）。
- **已通过的 GPU 0 实测验证（2026-12-11）**：
  - `CUDA_VISIBLE_DEVICES=0` 下导入 `vllm 0.32.0`、`vllm._C_stable_libtorch`、`vllm._custom_ops`、`trl 1.21.0.dev0`（含 `GRPOConfig/GRPOTrainer` 初始化）及 MCP/Agent 控制面依赖全量通过；
  - `sm_89 + C++20 + CUDA 12.9` `torch.utils.cpp_extension.load_inline` BF16 核函数编译运行误差 `max_diff=0.0`；
  - `Qwen3-4B` 原生 BF16 权重在 GPU 0 上以 `vllm.LLM` 贪婪生成 `"The capital of France is"` 成功输出并干净退出回收显存。

## 3. 试点模型与数据

`Qwen3-4B` 配置为原生 BF16、约 4.02B 参数（共约 8.04 GB / 7.49 GiB）。36 层、隐藏宽 2560、Q/KV 头数 32/8、`head_dim` 128、FFN 宽 9728、词表 151936、最大位置 40960。Q/K 使用 per-head RMSNorm（`epsilon=1e-6`），`RoPE theta=1,000,000`，Q 投影宽 4096。输入 embedding 与 `lm_head` 共享存储，按范围去重可避免重复传输约 742 MiB。

| BF16 投影 | 形状 `(N, K)` |
| :--- | :--- |
| `qkv_proj` | `(6144, 2560)`，Q/K/V 输出宽分别为 `4096`、`1024`、`1024` |
| `o_proj` | `(2560, 4096)` |
| `gate_up_proj` | `(19456, 2560)` |
| `down_proj` | `(2560, 9728)` |
| `lm_head` | `(151936, 2560)` |

单 token 的 BF16 KV 占用为 `36 × 2 × 8 × 128 × 2 = 147,456` 字节，30 GiB 理论约容纳 218k 个 token，实际容量取决于运行时预留、工作区、图与并发开销。

试点数据集统一存放在只读目录 `/data/lch/Projects/GRPO/`：训练集含 `train_countdown.jsonl`、`train_gsm8k.jsonl`、`train_mixed.jsonl`；四项评测集为 `eval_countdown_500.jsonl`（500 题）、`eval_gsm8k_test.jsonl`（1319 题）、`eval_math500.jsonl`（500 题）和 `eval_scienceqa_500.jsonl`（500 题）。每次基线均冻结 checkpoint、tokenizer、数据文件 SHA-256 与评分器版本。

## 4. 试点的参考值与冻结裁判检验口径

### 历史 `Qwen3-4B` GRPO 基线（仅供参考，独立于新 `myinfra` 基线）

`qwen3_4b_grpo_v1`（基于旧栈 `trl_lzq`）BF16 LoRA 运行共 120 步，墙钟 `3749.99 s`（`31.25 s/step`，步内均值 `30.43 s` / 中位 `34.09 s` / P90 `35.36 s`），`399.5 eff. tok/s`、`1.024 rollouts/s`、`IS Ratio Mean = 0.901`。1451 次采样活跃生成吞吐均值 `433.4 tok/s`、峰值 `1561.8 tok/s`，KV 峰值 `8.0%`、前缀命中 `85.5%`。GPU 0/1 平均利用率 `32.82%` / `68.80%`（空闲 `66.71%` / `29.84%`），整卡峰值 `44,926 MiB` / `45,234 MiB`；两卡同时活跃仅 `4.03%`，单卡活跃 `95.35%`。

| 评测集 | Strict，Base → GRPO | Flex，Base → GRPO |
| :--- | :--- | :--- |
| Countdown | 38.00% → 42.40% | 40.40% → 42.40% |
| GSM8K | 81.80% → 89.92% | 90.67% → 89.92% |
| MATH500 | 32.40% → 73.20% | 79.00% → 77.20% |
| ScienceQA | 91.00% → 91.60% | 91.00% → 91.80% |

> **Amdahl 瓶颈启示**：历史运行中训练端（GPU 1，占比约 `66.0%`）显著长于生成端（GPU 0，占比约 `29.3%`，即 $T_{\text{train}} \approx 2.25 \times T_{\text{gen}}$）。因此纯粹靠生成-训练异步重叠，理论上限仅为 $(T_{\text{gen}} + T_{\text{train}})/\max(T_{\text{gen}}, T_{\text{train}}) \approx 1.44\times$。新试点 `B0→B1` 必须从起点就将训练侧显存/算子/分块优化与异步化协同推进。

### 试点基线、冻结裁判与验收口径

| 维度 | 衡量方法与硬性判定 |
| :--- | :--- |
| A0（框架闭环） | API 与 Codex 驱动在 `bwrap` 沙箱内用同一冻结输入/种子完成 GPU 0 BF16 最小单步并核对设备白名单（`CUDA` 仅见卡 0）、可写挂载、双库 SHA 与导入路径、扩展加载、取消恢复及 `judge.sha256` 校验 |
| 计时与无效运行门禁（通用） | 非终审 `time` 对照冻结基线均速；外部终审 `check --final` 强制在三个独立进程间按 **Baseline → Candidate → Baseline（B-C-B）** 测量，单次内部分多窗口并执行**逐窗口离散率检查**（`(max-min)/median > 10%` 整次判 `INVALID` 防止对称污染）。加速比须超过 `max(1.02, 1 + 2 × baseline_spread)`。命中最坏回退签名（compile 退化 eager、窗口内重编译、graph miss、`TorchDispatchMode`/SAC 永久毒化等）直接作废，并记录 NVML 功耗、SM 频率与 `J/sample` |
| 双卡 GRPO | 主指标 `effective_completion_tok_s = loss_completion_tokens / wall_s`（各训练 DP rank 实际入 loss 的非 padding/mask completion token 总和，按 TP/PP 去重）。先完成 20 步冒烟与原生同步/异步各 120 步（须单列 `score_centering=False` clipped-GRPO 异步对照组与默认 `score_centering=True` 对照组，`N4` 语义严格分开归因）。`1,200–1,800+ eff. tok/s`、`3–4.5×`、`8–10 s/step`、`75%` 同时活跃率为挑战参考 |
| 权重发布 | 记录唯一载荷字节、完整传输耗时、训练可见阻塞与发起到全部 rollout 副本可用 P50/P95。LoRA `publish_to_ready_ms` P95 `< 15 ms` 为挑战目标；全参 ~8.04 GB 单条 PCIe Gen4 x16 下限 ~255 ms，`< 250 ms` 仅考核分桶重叠后的 `exposed_sync_ms` |
| 显存 | 固定 `per_rank_batch`、token 数与重计算配置，分列整卡峰值、`torch_allocated_peak`、`torch_reserved_peak` 与激活峰值及其测法；先验证有效激活节省，再单独对照降低/关闭重计算的净收益 |
| 推理与扩展 | 纯 BF16 推理建独立冻结裁判，固定请求分布与 TTFT/TPOT P95 预算，报告有效输出 `tok/s`、错误/超时率与单列 `zero_token_requests` 空输出数。推理数值门禁：确定性 greedy 子集精确匹配（`N0`）+ 重排类变更固定前缀历史采样 logprob `cos_sim >= 0.9995` 与评测集非劣。单卡目标 `1.35–1.80×`，DP=2/4 分别验 `1.92×` / `3.85×`；四卡 GRPO 相对双卡目标 `>= 1.80×`（`1.95×` 挑战） |
| 数值分级、`REAL_PATH` 与长稳 | 采用实测 **`N0–N5`** 分级（详情见 [02](./02_MULTI_AGENT_COLLAB_GUIDE.md)）。Formulation 期冻结 `σ`/`δ` 与 `envelope` 并通过**负向自测**与 **控制臂（如 `lr × 1.02`）** 校验（`traj-loo` 全通过）。训练非劣通过四项评测集单侧 95% 配对置信下界判定，完成 3 次完整稳定性运行并强制通过 **`REAL_PATH`** 短真实训练存盘/恢复（`max_steps 3 + save_steps 2`）或服务端全生命周期并发测试 |

## 附录 · 本实验室其他可选模型资产

以下资产在 `/data` 上只读留存；首轮聚焦 `Qwen3-4B` BF16 成熟后再扩展，新增模型须单独建 `WorkloadSpec` 与冻结裁判：

- **Qwen3 Dense 其余型号**：`Qwen3-0.6B` (`/data/ycj/projects/ckpts/Qwen3-0.6B`)、`Qwen3-1.7B` (`/data/ycj/projects/ckpts/Qwen3_1.7B`)、`Qwen3-8B` (`/data/lzq/Model/Qwen3_8B`)、`Qwen3-32B` (`/data/lzq/Model/Qwen3`)
- **Qwen2 / 2.5 Dense**：`Qwen2-7B` (`/data/lzq/Model/Qwen2_7B`)、`Qwen2.5-14B-Instruct` (`/data/lzq/model_compression_0614/Qwen2.5-14B-instruct`)
- **Qwen3.5 / Qwen3-Next Hybrid**：`Qwen3.5-9B` (`/data/lzq/Model/Qwen3.5_9B`)、`Qwen3.5-A35B` (`/data/lzq/Model/Qwen3.5_A35B`)、`Qwen3-Next` (`/data/lzq/Model/Qwen_next`)
- **多模态 VLM & 其他**：`Qwen2.5-VL-{3B,7B,32B}` (`/data/ycj/projects/ckpts/Qwen2_5_VL_*`)、`Qwen3-VL-8B` (`/data/lzq/Model/Qwen3-VL-8B-Instruct`)、`Qwen3-VL-MoE` (`/data/lzq/Model/Qwen3_vl_{instruct,think}`)、`InternVL3-2B` (`/data/ycj/projects/ckpts/InternVL3-2B`)、`Gemma-4-31B` (`/data/Kaggle/models/gemma-4-31b-it-qat-w4a16-ct`)、Embedding/Reranker 系列。
