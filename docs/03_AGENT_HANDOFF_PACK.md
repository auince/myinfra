# 03 · 课题组接入、试点执行与 SOP 交接手册

## 1. 新课题组如何开题

课题负责人提供一份 `SiteProfile` 和一个按目标部署单卡负载（`per_rank_batch = B/N`）定义的 `WorkloadSpec`。尖括号内容在接入时填写，后端通过 [框架设计](./04_HYBRID_AGENT_FRAMEWORK_DESIGN.md) 接入控制面。

```yaml
site:
  site_id: "<课题组站点，如 l40-frp>"
  revision: "<盘点版本，如 r1>"
  runner: "<bwrap_local | ssh_bwrap | slurm>"
  devices: []                   # 实测稳定 UUID、显存、PCI/NVLink 拓扑及允许组合
  protected_resources: []       # 例：GPU 2/3 sglang TP2 线上服务
  writable_mounts: []           # 例：/data/lch/worktrees, /data/lch/tmp
  ro_mounts: []                 # 例：/data/lch/Projects/GRPO, /data/ycj/projects/ckpts
  capabilities: []              # 探针实测能力；记录 RmProfilingAdminOnly 等降级项
  resource_window: "<窗口及卡时预算>"
  inventory_ref: "<加速器/互连/内存/存储/驱动与已验环境清单路径>"
  lease_policy_ref: "<作业身份、设备隔离与 IPC 规则>"
workload:
  workload_id: "<任务，如 pilot-vllm-infer | pilot-trl-grpo>"
  revision: "<负载与质量要求的版本>"
  kind: "<inference | training>"
  engine_refs: {}               # 主引擎、依赖引擎及锁定提交
  model_ref: "<模型和分词器摘要>"
  replay_ref: "<冻结数据/请求序列及 SHA-256>"
  precision_policy: "<精度约束，如 pure_bf16_no_quant>"
  target_batch_spec: "<target_world_size, global_batch_size, per_rank_batch>"
  primary_metric: "<主指标、单位和计时边界>"
  stability_plan_ref: "<长稳/恢复及 REAL_PATH 检查要求>"
  quality_plan_ref: "<参考输出、N0-N5 门禁、非劣幅度 delta_pp 与负责人>"
  site_ref: "<site_id@revision>"
```

1. **Formulator 先行建裁判**：管理员核实 `bwrap` 隔离、挂载权限与计数器受限项（若非 root 禁用 `ncu` 硬件计数器，则登记 Kineto / `nsys --cuda-graph-trace=node` + CUDA Event + NVML 替代方案）；Formulator 初始化冻结裁判（基线双录、负向自测、控制臂、`judge.sha256`）并编写不含任何优化线索的 `GOAL.md` 与 `GOAL_LINE.txt`。
2. **沙箱内单变量迭代**：Optimizer 在 `bwrap` 沙箱中依托 `skills/` 执行 `Stage → Module → Op → Kernel` 剖析与 `L0–L4` 阶梯迭代，每轮刷新 `WORK_LOG.md` 与 `FINAL.json`。
3. **外部终审与跨站重测**：外部 Harness 执行 `check --final`（B-C-B）+ `accept.py` + `REAL_PATH`；更换硬件或互连的第二课题组须重走盘点、重建冻结裁判和基线后再复验配方。

## 2. L40-FRP（`site_id: l40-frp`）试点启动条件与实机基线

| 条件 | 已实测就绪基线与操作硬约束 |
| :--- | :--- |
| 已验证环境与提交 | 主栈固定为 **`vllm@5df63a7203`（`l40/base-v0.32.0`，`v0.32.0`）+ `trl@3dc70fba`（`l40/base-3dc70fba`）+ `torch==2.13.0+cu129`**，运行在 **`/home/user/miniforge3/envs/myinfra`**（`11G`，`Python 3.11.15` + `conda-forge gcc/g++ 12.4.0` + `CUDA 12.9`）。版本锁定与快照位于 `/data/lch/Projects/MyInfra/artifacts/{constraints_cu129.txt,myinfra_env_manifest.txt}`（已解决 `torchcodec 1.0.0` `libnvrtc.so.13` 与 `cu13` 冲突，GPU 0 实测 `sm_89 C++20` `max_diff=0.0` 与 `Qwen3-4B` 冒烟通过）。（注：`vllm@566215bbbb` 强制 `torch==2.14.0` 与 `[cu13]`，与驱动 `575.57.08` 不兼容，已明确废弃） |
| 沙箱与安全隔离 | 采用 **`bwrap` 无根硬件沙箱**（替代在 `/` 上已有 24 容器的 Docker）：按授权 GPU 的 UUID 解析设备节点后使用 `--dev-bind`（L40-FRP 实测 GPU 0 对应 `/dev/nvidia3`），掩蔽真实 `$HOME` 与 `/var/tmp`，只读挂载 `bench/`、`numerics/`、`task/`、`harness/` 及 `/data/lch/Projects/GRPO/`、`/home/user/miniforge3/envs/trl_lzq`、`/data/ycj/projects/ckpts`；使用 `--proc /proc` 新挂载 procfs 并保留宿主 PID namespace（直绑宿主 `/proc` 实测报 CUDA error 304），同作业内 Rollout↔Trainer 共享 Linux IPC namespace |
| 控制面与双驱动 | 保留 API（`MyInfra-MCP`）与 Codex/CLI 双驱动。Mac 本地 Codex 固定传 `-C "/Users/auince/Documents/ChatGPT/antigravity-use"`，按需 `--add-dir`，只读审计/诊断角色强制 `-s read-only` 并清空 `SSH_AUTH_SOCK`；远端作业凭证由执行器持有且不泄露进工作区日志 |
| 历史只读保护 | 历史 `/home/user/miniforge3/envs/trl_lzq`（`torch 2.11.0+cu128`）与 `/data/lch/Projects/GRPO/` 只读；GPU 2/3 上 `sglang` TP2（PID `2437541/2438082/2438083`）不可受任何本地探针与编译干扰 |

### 试点 SSH 连接、环境变量钩子与 Worktree 叠加

- **SSH 执行器**：仅由控制端/执行服务读取已核验非默认端口主机的 `known_hosts`（禁止把密钥/Agent socket 带入优化沙箱）：
  ```bash
  : "${MYINFRA_KNOWN_HOSTS:?missing verified host key file}"
  : "${MYINFRA_SSH_TARGET:?missing site SSH target}" "${MYINFRA_SSH_PORT:?missing site SSH port}"
  ssh -o BatchMode=yes -o StrictHostKeyChecking=yes \
    -o UserKnownHostsFile="$MYINFRA_KNOWN_HOSTS" -p "$MYINFRA_SSH_PORT" "$MYINFRA_SSH_TARGET"
  ```
- **激活已验 `myinfra` 并注入单作业 / Worktree 覆盖层（`sandbox.env`）**：`/home/user/miniforge3/envs/myinfra/etc/conda/activate.d/zz_myinfra_env.sh` 已自动导出 `CUDA_HOME=/usr/local/cuda-12.9`、`TORCH_CUDA_ARCH_LIST=8.9`、`CC`/`CXX`/`CUDAHOSTCXX`（12.4.0）、`NCCL_CUMEM_*=0`、`NCCL_IB_DISABLE=1` 及 `/data/lch/` 全局缓存路径；单作业 `sandbox.env` 按需叠加上级任务隔离路径与 worktree `PYTHONPATH`：
  ```bash
  # 1. 激活已验基础环境（切勿再安装 cu13 或 PyPI 默认 torchcodec）
  source /home/user/miniforge3/etc/profile.d/conda.sh
  conda activate myinfra

  # 2. 按作业与 worktree 隔离临时/编译输出（/ 余量 307G，新产物严禁写 /home 或 /tmp）
  : "${MYINFRA_JOB_BUILD:?missing validated job build mount under /data/lch}"
  export TMPDIR="$MYINFRA_JOB_BUILD/tmp"
  export TORCH_EXTENSIONS_DIR="$MYINFRA_JOB_BUILD/torch_extensions"
  export TRITON_CACHE_DIR="$MYINFRA_JOB_BUILD/triton"
  export TORCHINDUCTOR_CACHE_DIR="$MYINFRA_JOB_BUILD/inductor"
  export CCACHE_DIR="${MYINFRA_SHARED_CCACHE:-/data/lch/cache/ccache}"

  # 3. Worktree 隔离导入（不改共享 myinfra site-packages；纯 Python worktree 需提前软链基础 vllm/*.abi3.so）
  [ -n "${WORKTREE_VLLM:-}" ] && export PYTHONPATH="$WORKTREE_VLLM:${PYTHONPATH:-}"
  [ -n "${WORKTREE_TRL:-}" ] && export PYTHONPATH="$WORKTREE_TRL:${PYTHONPATH:-}"

  # 4. 站点实测通信、多进程与国内镜像/离线护栏
  export NCCL_CUMEM_HOST_ENABLE=0 NCCL_CUMEM_ENABLE=0 NCCL_IB_DISABLE=1
  export VLLM_WORKER_MULTIPROC_METHOD=spawn
  export TOKENIZERS_PARALLELISM=false
  export MYINFRA_MODEL=qwen3_4b MYINFRA_NO_QUANT=1
  # 正式计时与评判期强制开启离线开关；需联网拉包时使用 Aliyun/SJTU cu129 + TUNA + hf-mirror
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  # export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  ```

### L40-FRP 实测运行时规则（必查清单）

1. **真实 `.py` 入口（禁止 stdin heredoc 启动 vLLM）**：`VLLM_WORKER_MULTIPROC_METHOD=spawn` 模式下使用 `python - <<'PY'` 会因 `_fixup_main_from_path('/home/user/<stdin>')` 崩溃；所有评测与冒烟命令必须落盘带 `if __name__ == "__main__":` 的真实 `.py` 脚本。
2. **NUMA 与设备映射**：GPU 0 对应 Socket 0 Node 3（CPU `24–31,88–95`），GPU 1 对应 Node 2（`16–23,80–87`），Socket 1（`32–63,96–127`）可用于异步 reward、tokenization 与存盘卸载对照组。
3. **Profiling 权限替代路径（`RmProfilingAdminOnly=1`）**：宿主机内核对非 root 关闭了 `ncu` 硬件性能计数器。日常核级与热点剖析统一使用 `nsys profile --cuda-graph-trace=node` / PyTorch Kineto trace + `kernel_util.py` + CUDA Event 阶段计时 + NVML 200ms 功耗/SM 频率采集，并显式标出硬件计数器受限。
4. **只读数据与模型边界**：所有 GRPO 训练/评测数据位于只读目录 `/data/lch/Projects/GRPO/`，权重位于 `/data/ycj/projects/ckpts/Qwen3-4B`。四卡窗口测试前必须先由用户撤离/确认 GPU 2/3 状态。

### 上线前裁判认证清单（Formulation Pre-Launch Checklist）

在启动任一试点的 Optimizer 会话前，Agent-0 与 Agent-5 须逐项勾选完成并签字：
- [ ] **基线双录一致性**：确定性模式下两次完整运行原生基线，逐张量/输出 SHA-256 逐比特一致。
- [ ] **冻结阈值与合法变体包络**：记录 `σ`、`δ`（如 `2σ`）、`envelope` 并写死至 `task/formulation.json`。
- [ ] **负向自测 + 控制臂 + `traj-loo`**：至少 1 组结构/梯度/随机流负向破坏测试必挂，1 组微扰控制臂（如 `lr × 1.02`）被统计门判定 `INCORRECT`，`numerics traj-loo` 全通过。
- [ ] **`judge.sha256` 与 `harness-unchanged`**：生成外部只读摘要覆盖 `bench/`、`numerics/`、`task/` 及 `judge.sh/accept.py/sandbox.sh/real_path.sh`。
- [ ] **`bwrap` 隔离实测**：沙箱内运行 `ls /dev/nvidia*` 仅见授权物理卡、`$HOME` 被遮蔽、`bench/ task/` 只读、`SSH_AUTH_SOCK` 已清除。
- [ ] **无答案泄露与可自证目标**：核查 `GOAL.md` 与 `GOAL_LINE.txt` 未泄露已知加速比或具体开关名，且完成判据仅依赖沙箱内可观察的 `check.json` / `FINAL.json`（防止外部死锁）。

## 3. 两份独立的试点任务单

| 项目 | `pilot-vllm-infer` | `pilot-trl-grpo` |
| :--- | :--- | :--- |
| 输入 | `Qwen3-4B` BF16、固定到达/长度分布轨迹、前缀复用与采样配置、TTFT/TPOT P95 SLO、目标并发 | 同模型、固定 rollout 构建 ID（`vllm@5df63a7203`）、`/data/lch/Projects/GRPO/train_mixed.jsonl`、四项评测、锁定 `per_rank_batch` |
| 冻结基线与对照组 | 原生单卡低并发正确性（greedy 双录） → 按到达率扫饱和 → 独立稳态与冷启动 → 双卡 DP | 双卡原生 20 步冒烟 → 原生同步 120 步 → 原生异步 120 步（**单列 `score_centering=False` clipped-GRPO 异步对照组与默认 `score_centering=True` 组**，禁止混比） |
| 第一项改动准则 | 按 `Stage → Module → Op → Kernel` 定位最暴露瓶颈；先查 `Fast-Path Inventory` 与配置/后端错配，从 `L0→L4` 逐级递进 | 依据 **Amdahl 定律（历史 `T_train ≈ 2.25×T_gen`）**，将训练侧显存/分块/算子热点与异步权重同步联合优先，每次只改一项并可开关 |
| 主指标与护栏 | SLO 内有效 `output_tok_s`、TTFT/TPOT P50/P95/P99、错误率、**单列 `zero_token_requests`**、greedy 一致率与 logprob `cos_sim >= 0.9995` | `effective_completion_tok_s`、四项配对非劣、`is_ratio` 分位数、`clip_fraction`、滞后/丢弃率、整卡/激活峰值、NVML `J/sample` |
| 终审与 `REAL_PATH` | 外部 B-C-B `check --final` + `accept.py`；**`REAL_PATH`**：真实服务拉起→流式并发→prefix cache 切换/失效→优雅退卡；再做上游回滚重放 | 外部 B-C-B `check --final` + `accept.py`；**`REAL_PATH`**：真实数据 `max_steps=3, save_steps=2` 触发原子存盘、停机并由恢复点核对样本与梯度再继续 |

## 4. 试点角色全套 Kickoff 任务卡（`Agent-0 .. Agent-5` + `Supervisor`）

Agent-0 与 Agent-5 首先完成 A0 与裁判认证；取得 B0 时间线和 `judge.sha256` 后，按路径所有权向各执行角色下发带冻结 `baseline_run_id` 的任务。

### Agent-0 制定者、控制面与沙箱引导（`A0` + 裁判认证）

```text
你是 Agent-0（Formulator / 控制面与沙箱负责人），工作在 L40-FRP 主仓与调度层，不直接参与优化刷榜。
1. 基于已验证环境 /home/user/miniforge3/envs/myinfra（vllm@5df63a7203, trl@3dc70fba, torch==2.13.0+cu129, torchcodec==0.16.0+cu129）完成 bwrap 沙箱配置：仅 --dev-bind 授权 GPU 0 或 0/1，遮蔽真实 $HOME，将 /data/lch/Projects/GRPO、trl_lzq 与冻结裁判置为只读，清理环境变量与 SSH_AUTH_SOCK，保持同作业内 IPC 共享且禁 --unshare-pid。
2. 构建双驱动最小受控闭环（A0）：分别用 API 驱动与 Codex 驱动（固定 -C "/Users/auince/Documents/ChatGPT/antigravity-use"，非编辑探针加 -s read-only）执行同一真实 .py 入口（VLLM_WORKER_MULTIPROC_METHOD=spawn）完成 GPU 0 BF16 探针，核对设备 UUID、worktree PYTHONPATH 与 .abi3.so 隔离链接、超时/取消回收与 resume。
3. 联合 Agent-5 完成两试点的 Formulation 认证：确定性基线双录逐比特对齐、冻结 δ/σ/envelope、负向自测 + lr×1.02 控制臂 + traj-loo 校准、初始化 Fast-Path Inventory、写入外部只读 judge.sha256，编写无答案泄露的 GOAL.md 与 GOAL_LINE.txt。
4. 在 B2 阶段负责触发外部 harness：校验 harness-unchanged 与 judge.sha256，执行 check --final（B-C-B）、accept.py 与 REAL_PATH，管理最终集成合入与回滚验证。
```

### Supervisor 规则级监督操作卡（独立于 Optimizer 会话）

```text
你是独立规则监督者，状态持续维护在 $WORK/<task>/SUPERVISOR.md，通过后台 watch.sh（捕获 EVENT）与 steer.sh 监督优化会话。
硬性约束：
1. 只在规则违背、基础设施故障或事实偏差时介入（如轮次超 30 分钟未记账、未先剖析即改代码、误用 check --quick 当终审依据、声明平台期前仍有大块 short/under-filled 核链未试、越权修改只读目录或改变单卡负载）。
2. 严禁给出具体优化方向（例如禁止提示用哪个算子/参数），严禁跨任务泄露加速比或有效开关。
3. 所有数字以磁盘 check.json 与 WORK_LOG.md 为准；发现异常空闲或端点限流时核实后仅提醒规则与已记录工件路径。
```

### Agent-1 算子与构建（Optimizer · 算子层）

```text
你负责 bwrap 沙箱内经 B0/kernel_util.py 证实的算子与短核链热点，遵守 01 第 5 节与 02 第 3 节实测 N0-N5 规范。
1. 从 Kineto / nsys --cuda-graph-trace=node 与 kernel_util.py（142 SM 覆盖度、short<5us、under-filled<50% SM、重复核链与字节模型带宽下界）定位热点；先核查 Fast-Path Inventory 确认并非已有融合路径被守卫/TorchDispatchMode/SAC 拦截。
2. 本地实机源码锚点（vllm@5df63a7203 & trl@3dc70fba）：vllm/csrc/{fused_qknorm_rope_kernel.cu,cache_kernels.cu,cache_kernels_fused.cu,layernorm_kernels.cu,activation_kernels.cu,custom_all_reduce.cu}、vllm/vllm/lora/ops/ 与 trl/trl/kernels/{chunked_logprob,logprob_entropy,chunked_divergence}.py。构建改动提交至 Agent-0 合入，worktree 内独立编译并开启 CCACHE_DIR。
3. L4 策略优先融合 GEMM 之间的访存链；新增内核须注册 fake/meta 与 autograd custom op，并记录守卫回退计数。多组件组合中如有单非 N0 算子，须保留参考开关作 Deterministic Stand-In。
4. 每轮控制在 30 分钟内：用冻结裁判做微基准 + 逐张量/梯度比较（N0 过 Gate 2，N1 过 k×envelope + fp64 仲裁 + Gate 3），与原始基线对比并更新 WORK_LOG.md 与 FINAL.json。
```

### Agent-2 推理与策略服务（Optimizer · 推理与采样层）

```text
负责 pilot-vllm-infer 与 pilot-trl-grpo rollout 端，所有服务脚本须以真实 .py（if __name__ == "__main__" + VLLM_WORKER_MULTIPROC_METHOD=spawn）运行于 bwrap 沙箱内。
1. 基于 vllm@5df63a7203 建立固定轨迹 BF16 原生推理基线，记录 SLO 内 output_tok_s、TTFT/TPOT P50/P95/P99、错误率及单独计数的 zero_token_requests。
2. 对照本地源码 vllm/vllm/v1/sample/{sampler.py,ops/logprobs.py} 与 vllm/v1/{attention,engine}/、vllm/lora/ 实现可开关优化：依据 profile 返回采中及 top-K 候选 ID/logprob（异步 score_centering=True 默认 K=8）；固定 group 与 policy_version 前缀隔离，验证在途请求跨版本切换时逐 token logprob cos_sim >= 0.9995 且确定性 greedy 精确匹配。
3. 遵循 L0→L4 阶梯（批预算、CUDA Graph 分桶、采样/前缀/解码短核链）单因素 A/B，每轮相对原始基线对比，更新 WORK_LOG.md 与 FINAL.json。四卡 DP 须在独占窗口逐副本验收。
```

### Agent-3 系统与通信（Optimizer · 通信与权重发布层）

```text
负责 L40-FRP NUMA、PCIe Gen4 x16 P2P/IPC/SHM/NCCL 与 WeightSyncProtocol。遵守 NCCL_CUMEM_HOST_ENABLE=0、NCCL_CUMEM_ENABLE=0、NCCL_IB_DISABLE=1，并注意同作业内 Trainer↔Rollout 共享 IPC namespace 以支撑 cudaIpcOpenMemHandle。
1. 按 PCI 拓扑验证 GPU 0/1 实际单向带宽、延迟与通信计算重叠（若疑通信瓶颈先排查 straggler 与每 rank 自动 GC/GIL）。
2. 先测试上游权重/adapter 同步基线（参考 trl/trl/generation/weight_transfer.py、vllm/vllm/distributed/weight_transfer/ 及 trl/trainer/async_grpo_trainer.py#L2972-L2980 对 DP>1 的 fallback 限制）。
3. 实现版本化 LoRA IPC 与全参分桶重叠候选，按 (run_id, policy_version, payload_hash) 幂等校验、CUDA 完成事件与全部目标副本 ACK；LoRA publish_to_ready_ms P95 <15 ms 为挑战，全参 8.04 GB 单卡链路物理下限约 255 ms（<250 ms 只卡 exposed_sync_ms）。每轮记入 WORK_LOG.md 与 FINAL.json。
```

### Agent-4 GRPO 训练（Optimizer · 训练与数据流层）

```text
负责 pilot-trl-grpo 训练端，牢记历史基线 T_train ≈ 2.25×T_gen（纯异步重叠 Amdahl 上限仅 ~1.44×），因此必须将训练侧前反向/显存/分块与异步改造联合作为核心瓶颈攻关。
1. 建立严格同目标对照基线：对照本地 trl/trainer/async_grpo_config.py#L336，单独固定一组 score_centering=False 的 clipped-GRPO 异步对照组，避免与默认 score_centering=True 混淆 N4 语义；保持目标部署单卡 per_rank_batch 不变。
2. 优先检查 Fast-Path Inventory 与 ChunkedLogProbFunction.backward（trl/kernels/chunked_logprob.py#L635）真实显存占比；依次通过 L0–L3（varlen packing、分块融合、Socket 1 数据/异步保存卸载、torch.compile 区域编译与防 TorchDispatchMode/SAC 永久毒化、排除 no_grad KV 覆写幽灵梯度）做单因素对照，保留 Deterministic Stand-In 开关。
3. 使用冻结 rollout 验证逐 token logprob/loss/梯度误差与 N0–N5 实测等级；确保优化后的代码完整支持 REAL_PATH 真实数据存盘与原子恢复核对；每轮更新 WORK_LOG.md 与 FINAL.json。
```

### Agent-5 基准、质量、裁判审计与验收（Formulator 联合 / 独立验收）

```text
仅在基准/裁判层只读权限内独立工作，依据 02 第 2.4 与 3.2 节守护冻结裁判真实性，不向 Optimizer 泄露技术解法。
1. 协同 Agent-0 在上线前完成两试点的冻结裁判认证（双录逐比特对齐、δ/σ/envelope 冻结、负向自测、lr×1.02 控制臂、traj-loo、judge.sha256）。
2. 审核 Optimizer 每一候选的无效运行签名、per-window 离散率（<= 10%）、NVML 功耗/SM 频率 parity，以及按代码实查的 N0–N5 实测评级（重点审计 N1 改动有无隐式降精度）。
3. 监督或复核外部 Harness 执行 check --final（独立三进程 B-C-B）、accept.py、四项评测（Countdown/GSM8K/MATH500/ScienceQA 配对单侧 95% 下界）与 REAL_PATH，完成三次稳定性与第二操作者盲重放/回滚验收，沉淀 OptimizationRecipe 与通用 skills/。
```

## 5. 重放、回滚与 SOP 定版

接手人须依次核对 `site_ref/workload_ref`、模型与数据 SHA-256、两库真实 commit、`myinfra` 清单与实际加载 `.so` 摘要，在 `bwrap` 沙箱内使用外部 `judge.sh --final` 重放参考与候选，确认 `harness-unchanged`、`judge.sha256`、`accept.py` 与 `REAL_PATH` 全绿。试运行期间如 SLO、数值门禁或稳定性越界，立即按任务单切换至已存档的 `rollback_ref` 并复跑小样本确认健康。

| 定版检查 | 推理试点回填项 | 训练试点回填项 |
| :--- | :--- | :--- |
| 基线与候选可查 | 冻结轨迹、原生与候选 `run_id`、B-C-B 差值、TTFT/TPOT 与 `zero_token_requests` | 同步/异步（含 `score_centering=False` 对照）与候选 `run_id`、有效 token 与含存盘墙钟 |
| 裁判、数值与适用范围 | `judge.sha256`、`N0/N1` 实测级、logprob `cos_sim`、负载上限、拓扑与负收益区间 | `judge.sha256`、冻结 rollout 误差、`N0–N5` 评级、四项配对非劣、`REAL_PATH` 存盘恢复报告、1/2/4 卡边界 |
| 交接可重放 | 第二位独立操作者盲重放与服务端上游回滚记录 | 第二位独立操作者盲重放与原子 checkpoint 恢复验证 |
| 经验可复用 | `OptimizationRecipe`、S1–S8 证据链、`skills/` 更新与 L40 特例 | `OptimizationRecipe`、S1–S8 证据链、`skills/` 更新与 L40 特例 |

Agent-5 将两列证据逐行并排比对：跨试点与跨站点共性进入通用 SOP v1.0，引擎专属门禁沉淀至 `VllmAdapter`/`TrlAdapter`，硬件与拓扑约束留存 `l40-frp` `SiteProfile` 与配方覆盖标签；Agent-0 签署版本记录后正式发布 SOP v1.0。
