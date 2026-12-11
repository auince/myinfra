# MyInfra · 高校课题组推理与训练引擎调优 Agent 框架

MyInfra 服务于算力配置相对固定、工作负载各异的高校课题组。实验室提供机器拓扑、可用资源、目标引擎和代表性任务，框架通过**制定者（Formulator）— 冻结裁判（Frozen Judge）— 沙箱内优化者（Optimizer）— 规则监督者（Supervisor）**分离机制组织 Agent 定位瓶颈、按受控阶梯修改配置或源码，并交付该机器上可复现的优化版本、数值/性能/质量证据及回滚方法。

**当前交付为设计与 SOP v0.2。** L40-FRP 试点专用环境 `myinfra`（`vLLM v0.32.0` + `TRL@3dc70fba` + `torch==2.13.0+cu129`）与 GPU 0 端到端编译/推理冒烟已实测通过。本版参考 [`DAGroup-PKU/ResearchBoost-Agent`](https://github.com/DAGroup-PKU/ResearchBoost-Agent) 引入**四门冻结裁判**、`judge.sha256` 完整性锁定、`check --final` 独立三进程（Baseline → Candidate → Baseline）与 `accept.py` 外部终审、`REAL_PATH` 真实路径验收、实测 `N0–N5` 数值分级、`bwrap` 无根硬件沙箱、按需加载 `skills/` 以及 `FINAL.json` / `WORK_LOG.md` / `SUPERVISOR.md` 闭环，同时完整保留 MyInfra 的 **API + Codex/CLI 双驱动控制面** 与推理/训练双工作负载能力。控制面代码实现、双试点实测增益与跨课题组复验将在后续阶段执行。

## 课题组如何使用

1. **登记负载与构建冻结裁判（Formulator）。** 录入 `SiteProfile` 与按目标部署单卡负载（`per_rank_batch = B/N`）定义的 `WorkloadSpec`。在优化 Agent 接入前，Formulator 须完成确定性基线双录（验证逐比特一致）、负向自测与控制臂校准、初始化 `Fast-Path Inventory` 并生成 `judge.sha256`，将裁判代码与参考记录置为沙箱只读。
2. **沙箱迭代优化（Optimizer）。** 优化 Agent 运行于无根 `bwrap` 硬件隔离沙箱中（仅见授权 `/dev/nvidiaN` 与任务工作区），依托 `skills/` 卡片执行四层剖析（`stage → module → op → kernel`）与 `L0–L4` 行动阶梯；每次仅开启一个带默认关闭开关的改动，通过冻结 `bench` 的 `time` / `check` 检验，并在每轮更新 `WORK_LOG.md` 与 `FINAL.json`。
3. **外部终审与真实路径验收（Harness & REAL_PATH）。** 外部 Harness 在沙箱外注入 `task/final-evaluation` 标记，校验 `harness-unchanged` 与 `judge.sha256`，执行独立三进程 B-C-B 计时 `check --final` 与 `accept.py`，再运行 `REAL_PATH` 短真实任务验证（含完整 checkpoint 存盘/恢复或服务启动→流式并发→缓存失效→优雅退出）以及 BF16 数值非劣性与回滚演练。
4. **沉淀配方与跨组复用。** 通过验收后归档 `OptimizationRecipe`、更新通用 `skills/` 经验卡与 SOP v1.0。其他课题组结合自身 `SiteProfile` 重建冻结裁判和本地基线后复验，原始 prompt、训练数据与逐样本日志默认留存本地。

## 六份文档的分工

| 文档 | 读者可以据此完成的工作 |
| :--- | :--- |
| [00 章程、接入条件与试点环境](./00_PROJECT_CHARTER_AND_ENV.md) | 确定治理边界、录入站点/负载、`l40-frp` 已验 `myinfra` 环境与历史基准 |
| [01 标准调优 SOP 与两个试点](./01_TOP_TO_BOTTOM_OPTIMIZATION_PLAN.md) | 按 S1–S8 执行四层剖析、利用率平台期规则、`L0–L4` 阶梯与双试点实施 |
| [02 角色、契约与验收](./02_MULTI_AGENT_COLLAB_GUIDE.md) | 划分 Formulator/Optimizer/Supervisor 权限、四门裁判、`N0–N5` 与数据契约 |
| [03 操作与交接手册](./03_AGENT_HANDOFF_PACK.md) | 课题组接入清单、启动前裁判认证、完整 Agent-0..5 任务卡、重放与定版 |
| [04 框架、工具链与监控](./04_HYBRID_AGENT_FRAMEWORK_DESIGN.md) | 实现控制面、双驱动、`bwrap` 沙箱、外部终审流、`skills/` 与 `watch/steer` |
| 本页 | 查找入口、全流程角色边界与试点约束 |

## 两个试点如何共同验证框架

| 试点 | 主要问题 | 成功时应看到的证据 |
| :--- | :--- | :--- |
| `pilot-vllm-infer` | 在固定请求负载与 TTFT/TPOT 尾延迟预算下，Qwen3-4B BF16 在 L40 哪里损失吞吐与内核效率？ | 冻结 BF16 推理裁判、`kernel-utilization-analysis` 报告、SLO 内有效输出 `tok/s` 与 B-C-B `check --final`、`zero_token_requests` 与 logprob/评测非劣门禁、`REAL_PATH` 服务流式+缓存失效验证及回滚演练 |
| `pilot-trl-grpo` | 同等更新数、有效 token 预算与质量下，生成、打分、同步、前反向与存盘各占多少时间，如何突破训练侧瓶颈？ | 冻结训练裁判与同目标同步/异步对照（含 `score_centering=False` 控制组）、`effective_completion_tok_s`、梯度与 `N0–N5` 实测校验、四项配对非劣评测、三次长稳、原子 checkpoint `REAL_PATH` 存盘恢复验收 |

优先交付最小 `bwrap` 受控执行、冻结裁判认证与 `A0` 双驱动单步闭环，再建立两项原生 `B0` 基线。两试点独立推进，`pilot-trl-grpo` 固定 rollout 引擎构建 ID，组合优化另建对比组。1/2 卡结果可独立签署与交付，四卡扩展仅在获准独占窗口实测后另签；`OptimizationRecipe` 仅标注已实测环境的覆盖标签。

## 本实验室的边界

Canonical 站点标识为 `l40-frp`（显示名 `L40-FRP`）。首轮试点仅使用 `Qwen3-4B` 原生 **BF16**，模型与 KV 均禁用量化。系统根盘 `/` 清理后当前余量 **`307G`**（使用率 `82%`），但仍强制所有工作树、缓存（`HF_HOME`、`PIP`、`UV`、`CCACHE`、`TRITON`、`INDUCTOR`、`TORCH_EXTENSIONS`）、构建与临时目录全部落盘 `/data/lch/`。日常通过 `bwrap` 沙箱在 `/dev` 层仅暴露物理 **GPU 0** 或 **GPU 0/1**（对应 CUDA 内部逻辑编号），GPU 2/3 上约 39 GiB/卡的线上 `sglang` 服务（PID `2437541/2438082/2438083`）在沙箱 `/dev` 内完全不可见；四卡测试仅限用户明确释放的独占窗口。专用环境 `/home/user/miniforge3/envs/myinfra` 已验证就绪，历史 `trl_lzq` 环境与 `/data/lch/Projects/GRPO/` 数据集严格只读。

本地 `docs/` 为唯一文档维护源，修订后同步至服务器 `L40-FRP:/data/lch/Projects/MyInfra/docs/` 并逐文件校验 SHA-256。控制面源码拟建于 `agent_framework/`。
