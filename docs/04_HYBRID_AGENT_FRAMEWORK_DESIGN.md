# 04 · 通用 Agent 框架、沙箱隔离与监控设计

## 1. 控制面、沙箱内外边界与工作区布局

框架采用**“沙箱外编排/监督/终审”**与**“沙箱内等价执行”**分离部署：无论任务由 API（`ApiWorkerDriver` + `MyInfra-MCP`）还是外部 CLI（`CliWorkerDriver`：`Codex` / `Claude Code` / `Antigravity`）驱动，均在同一个由 `SiteRunner` 拉起的无根 `bwrap` 硬件沙箱内运行，受同一份只读冻结裁判约束，并将每轮结论写入 `WORK_LOG.md` 与 `FINAL.json`。

```mermaid
flowchart TD
    subgraph Outside["沙箱外 · 可信控制面、外部终审与监督"]
        Owner["Formulator / 资源管理员"] --> Control["控制面 · TaskDAG、租约、预算与状态机"]
        Control --> Driver["WorkerDriver · ApiDriver / CliDriver"]
        Control --> Harness["外部终审 · harness-unchanged → judge.sh → accept.py → real_path.sh"]
        Watch["Supervisor · watch.sh（事件）/ steer.sh（规则提醒）"] --> Control
        Store["ArtifactStore · Manifest / CheckJSON / OptimizationRecipe"] --> Control
    end

    subgraph Inside["沙箱内 · bwrap 无根硬件隔离（仅授权 GPU & 只读裁判）"]
        Driver --> AgentEnv["Optimizer 会话 + 按需 skills/ + 沙箱内 WORK_LOG / FINAL.json"]
        AgentEnv -->|"MyInfra-MCP 或受控 CLI"| Engine["EngineAdapter · VllmAdapter / TrlAdapter"]
        Engine --> Worktrees["隔离 worktrees + .abi3.so 覆盖层"]
        Worktrees --> Jobs["真实 .py + spawn 推理/训练作业（同作业共享 IPC）"]
        Jobs --> Obs["TelemetryAdapter · Kineto / nsys / kernel_util / NVML"]
    end

    Obs --> Store
    Harness -->|"读取只读 FINAL.json 与外部 marker"| Engine
    Harness --> Store
```

### 标准任务目录布局（参照 `ResearchBoost-Agent` 隔离原则）

```text
/data/lch/worktrees/<task>/
  ws/                         # 沙箱内工作根（信任项目目录）
    GOAL.md                   # 任务边界与约束（零答案泄露）
    GOAL_LINE.txt             # 自动目标结束判据（仅依赖沙箱内可验证 check.json）
    WORK_LOG.md               # 每轮剖析、改动开关、time/check 结果与失败记账
    FINAL.json                # 持续指向当前最佳 candidate 与开关文件路径
    <repo>/                   # 源码 worktree（opt 分支），与基础 .abi3.so 隔离链接
    bench/ numerics/ task/    # 冻结裁判（bwrap --ro-bind 只读！）
    runs/                     # 输出结果；runs/final/ 为外部终审写入
  home/                       # 沙箱内隔离 HOME（覆盖宿主机 ~/.ssh 与个人配置）
  harness/                    # 外部只读挂入（judge.sha256, contract.json, real-path.sh）
  logs/                       # watch.sh / 作业脱离日志
  sandbox.env                 # 沙箱启动前置注入（激活 myinfra、PYTHONPATH、离线/镜像变量）
/data/lch/assets/<task>/      # 只读数据集、模型权重与参考环境（$ASSETS）
/data/lch/tmp/<task>/tmp      # 任务私有 /tmp（$LOCAL/tmp）
/data/lch/formulation/<task>/ # 仅制定者可见的验收脚本与自测产物（Optimizer 完全不可见）
```

## 2. 核心扩展接口与外部终审流水线

| 接口 | 最小职责 | 约束与降级行为 |
| :--- | :--- | :--- |
| `WorkerDriver.execute(packet) → result` | 校验任务、限制超时/费用/轮次预算、返回符合 `AgentTaskResult` Schema 的结构化结果 | `ApiWorkerDriver` 直接调模型 API + `MyInfra-MCP` 工具；`CliWorkerDriver` 驱动无头 CLI（如 Codex `-C ... -s read-only/workspace-write`、流式 JSON 解析与按 `thread_id` `resume`） |
| `SiteRunner.inventory / lease / submit / status / cancel / release` | 盘点物理拓扑、按 UUID 互斥加锁、通过 `bwrap` 执行挂载/设备/凭证隔离、脱离长作业保护与整组进程回收 | `l40-frp` 强制启用 `bwrap`；在不支持 namespace 的受控节点可降级为受限调度队列，但共享生产宿主机禁止无隔离裸跑 |
| `EngineAdapter.capabilities / resolve / build / launch / replay / validate / restore` | 解析锁定提交与构建 ID、生成 worktree `.abi3.so` 覆盖、以真实 `.py` + `spawn` 拉起服务或训练、映射到 `BenchmarkResult v2.0` 与回滚 | 推理注册 `serve` 与流式回放；训练注册 `train`、rollout 依赖构建 ID 与可选 `weight_publish` 能力 |
| `TelemetryAdapter.discover / start / mark / stop / collect` | 统一对齐时钟域、记录剖析扰动、`kernel_util.py` 核利用表、NVML 200ms 功耗/SM 频率与原始证据位置 | `RmProfilingAdminOnly=1` 时自动关闭需特权的 `ncu` 硬件计数器收集并显式标注，降级使用 Kineto / `nsys --cuda-graph-trace=node` + CUDA Event + NVML |
| `ArtifactStore.put / get / compare / register_recipe` | 归档 `BenchmarkResult v2.0`、环境清单、SHA-256 摘要与 `OptimizationRecipe` | `v0.1` 采用 SQLite 索引 + 本地目录 `/data/lch/Projects/MyInfra/artifacts/` |

### 外部终审与防自评流水线（External Final Verdict）

借鉴 `goal/clawo` 的硬隔离机制，Optimizer 永远不能由自己“宣判”最终胜利：
1. **轮内自检**：Optimizer 可在沙箱内运行 `bench time`（对比冻结基线均值）、`bench check --quick`（Gate 0）或 `bench check`。
2. **外部终审链（仅由沙箱外 Harness 触发）**：
   - **Step A (`harness-unchanged`)**：校验外部 `judge.sh`、`accept.py`、`sandbox.sh`、`real_path.sh` 与 `judge.sha256` 字节摘要未被运行期篡改。
   - **Step B (`judge.sh` + `check --final`)**：由沙箱外脚本短暂写入并立即在退出时删除标记文件 `ws/task/final-evaluation`（沙箱内 `ws/task` 为只读，Agent 无法伪造），针对 `ws/FINAL.json` 指向的候选在独立三进程跑 **Baseline → Candidate → Baseline**（Gate 0..3 全门检验）。
   - **Step C (`accept.py`)**：校验 `final == true`、`status == PASS`、加速比 `>= min_speedup`，且 `bench/`、`numerics/`、`task/` 逐文件 SHA-256 与启动前一致。
   - **Step D (`real_path.sh`)**：若配置了 `REAL_PATH`（默认启用），在终审通过后继续跑短真实路径（如 GRPO `max_steps=3, save_steps=2` 真实存盘恢复或 vLLM 实机并发+缓存失效），若失败可将错误上下文（设置 `MAX_REPAIRS=1`）退回同一会话修复一次，仍失败则判拒。

## 3. `MyInfra-MCP` 工具链与按需披露 `skills/`

| SOP 环节 | `MyInfra-MCP` 工具族 | 输出与决策依据 |
| :--- | :--- | :--- |
| S1–S2 接入与盘点 | `site.inventory`、`site.capabilities`、`repo.resolve`、`data.describe`、`env.lock` | 设备 UUID、NUMA、`RmProfilingAdminOnly` 标志、`myinfra_env_manifest.txt`、缺失能力 |
| S2–S3 安装与基线 | `repo.read/search`、`worktree.init`、`build.engine`、`job.submit/status/cancel`、`bench.replay` | 独立 worktree（含 `.abi3.so` 软链/独立编译）、冻结基线与认证后 `judge.sha256` |
| S3–S4 剖析 | `telemetry.start/mark/stop`、`profile.capture`、`kernel_util.analyze` | 四层耗时分解、`kernel_util.py` 表格（SM 覆盖/`short`/`under-filled`/核链）与字节模型下界 |
| S5–S6 实验与校验 | `repo.patch`、`repo.commit`、`bench.time`、`bench.check`、`quality.compare` | 带默认关开关的单项改动、`WORK_LOG.md`/`FINAL.json` 更新、`N0–N5` 与无收益记录 |
| S7 集成与终审 | `repo.integrate`、`harness.final_check`、`harness.real_path`、`job.restore` | 外部 B-C-B 终审、`REAL_PATH` 验证、4 卡窗口矩阵与回滚就绪确认 |
| S8 交付与回访 | `artifact.compare`、`report.render`、`recipe.register/match`、`skills.update` | 基线对比报告、`OptimizationRecipe` 覆盖标签与 `skills/` 经验卡片更新 |

### 按需披露 Skill Cards（`skills/`）

借鉴 `ResearchBoost-Agent` 的渐进式披露设计，Agent 启动时只索引 1 行摘要，命中场景时再读取完整方法卡片（CLI 驱动挂入沙箱 `$HOME` 技能目录，API 驱动通过只读工具按需加载）：

- `tiered-profiling`：Stage → Module → Op → Kernel 归因规则、防同步插桩失真与三类热点分类；
- `kernel-utilization-analysis`（配 `scripts/kernel_util.py`）：142 SM 网格覆盖度、`short <5µs` / `under-filled` 分类、重复短核链挖掘与平台期否决条件；
- `action-ladder`：`L0–L4` 行动阶梯、确认消融、先排查 straggler/GC 及 `TorchDispatchMode`/SAC 毒化防御；
- `measurement-and-fingerprints`：目标 `per_rank_batch` 口径、逐窗口 `<= 10%` 离散率、`INVALID` 签名检测与 `NVML J/sample`；
- `numerics-validation`：实测 `N0–N5`、合法变体 `k×envelope` + FP64 仲裁、Deterministic Stand-In 与幽灵梯度核对；
- `l40-vllm-fast-paths` / `l40-trl-grpo-fast-paths`：站点专属 `Fast-Path Inventory` 卡片，仅在 `l40-frp` 启动后随任务注入，避免向他站或测试前泄露具体优化开关。

### L40-FRP 与跨站点可替换实现点

| 层级 | `l40-frp` 首选实现 | 扩展他站时替换组件 |
| :--- | :--- | :--- |
| 隔离与执行 | `bwrap` 无根隔离 + `flock` 物理卡租约 + `setsid` 长作业父进程护航（`background.sh`） | 替换为站点 `bwrap` 参数集或 Slurm/K8s `SiteRunner` |
| 环境与构建 | `/home/user/miniforge3/envs/myinfra` + per-worktree `PYTHONPATH`/`.abi3.so` + 共享 `CCACHE_DIR` | 替换站点只读基环境镜像、驱动与编译约束 |
| 剖析与遥测 | PyTorch Kineto + `nsys --cuda-graph-trace=node` + `kernel_util.py` + CUDA Event + NVML 200ms | 无计数器限制站点可追加 `ncu`；多机可接入导出器 |

## 4. 后台监督（`watch.sh` / `steer.sh`）、长作业脱离与告警

- **脱离长作业守护（`background.sh`）**：通过非交互 SSH 或有限超时会话发起长达数十分钟的基线双录、`check --final` 或 120 步稳态跑批时，若仅用普通 `nohup` 在退出 shell 后可能发生子进程组静默丢失；统一经父等待包装器 `background.sh <log> ...` + 写盘日志标记运行，并在监督端用阻塞等待事件取代高频轮询。
- **事件看门狗（`watch.sh`）**：后台巡检并在出现以下任一 `EVENT` 时单行唤醒 Supervisor 复核 `check.json` 与 `WORK_LOG.md`：
  1. `run-stopped` / `goal-resumed`（API 退避续跑次数攀升预警）；
  2. `new-work-log-round`（新完成一轮优化）；
  3. `gpus-idle-25min`（已分配卡持续 25 分钟显存 `< 2000 MiB` 疑似卡死）；
  4. `full-check-PASS`（沙箱内正式 `check` 达标，触发人工/外部终审准备）；
  5. `low-disk`（根盘或 `/data/lch` 可用低于阈值如 `< 100G`）。
- **规则级纠正（`steer.sh`）**：Supervisor 仅向运行中会话注入规则提醒（例如“当前轮已超 30 分钟请先总结记账”、“仍有大块 short 核链未试不得宣称平台期”），严禁下发技术实现暗示。
- **功耗/时钟与异常回滚**：每次计时 Window 通过 NVML 采集功耗、温度与 SM 时钟，防止功耗封顶降频制造假差值；遇 OOM/NaN、失配 `INVALID` 签名或 SLO 越界时阻断晋级并执行 `rollback_ref` 恢复与健康样本重放。

## 5. `bwrap` 沙箱规格、IPC 约束与凭证隔离（`l40-frp`）

実查 `L40-FRP` 的 `DockerRootDir=/var/lib/docker` 位于系统盘 `/` 上且宿主机已有 24 个在役容器，因此 **`l40-frp` 明确不采用 Docker 作为每个任务的执行隔离容器**，而采用宿主机原生已验证可用、零磁盘膨胀的 **`bwrap` 无根硬件沙箱**（`SANDBOX_MODE=bwrap` fail-closed）：

1. **硬件设备白名单**：先构建最小 `--dev /dev`，从租约的 GPU UUID 通过 `nvidia-smi -q -x` 解析 `minor_number`，再用 `--dev-bind` 挂载相应字符设备和任务需要的控制设备。L40-FRP 实测 GPU 0 对应 `/dev/nvidia3`，GPU 2/3 对应 `/dev/nvidia1` 和 `/dev/nvidia0`。A0 仅需 `nvidiactl` 和 `nvidia-uvm` 两个控制节点。
2. **文件系统与只读护栏**：
   - `--tmpfs "$HOME"` 与 `--tmpfs /var/tmp` 遮蔽宿主机家目录（包括 `~/.ssh`、个人认证文件与他人的进程缓存）；
   - `--bind "$LOCAL/tmp" /tmp` 将 `/tmp` 重定向至 `/data/lch/tmp/<task>/tmp`；
   - `RO_PATHS` 优先置只读（含 `/data/lch/Projects/GRPO`、`/home/user/miniforge3/envs/trl_lzq`、`/data/ycj/projects/ckpts`、`myinfra` 环境与基础源码仓），随后放开仅当前任务 `ws/` 可写，最后显式将 **`ws/bench`、`ws/numerics`、`ws/task` 与 `harness/` 置为 `--ro-bind` 不可写**（仅 `PREP=1` 阶段对 Formulator 开放）。
3. **进程与 IPC 命名空间关键约束（不可妥协）**：
   - **A0 使用 `--proc /proc` 新挂载 procfs，保留宿主 PID namespace**。只读绑定宿主 `/proc` 实测使 `cuInit` 返回 304。此配置仍共享宿主 PID 视图，A0 仅在其中执行冻结探针。
   - **同作业内共享 Linux IPC namespace**：`pilot-trl-grpo` 启用 `cudaIpcOpenMemHandle` 时，Rollout 与 Trainer 必须在同一个作业与共享 `/dev/shm` / IPC 域内，严禁在二者之间再拆孤立 IPC namespace。
4. **网络开关与全量凭证洗刷**：
   - Agent 思考轮保持 `SANDBOX_NET=host` 访问推理端点；Formulation 自测与正式 `judge.sh`/`bench` 子阶段可设 `SANDBOX_NET=none`（`--unshare-net` 配合 `torchrun --master-addr 127.0.0.1` 与 `HF_HUB_OFFLINE=1`）。
   - 启动沙箱前强制 **`unset` 宿主代理与凭证变量**：`CLAUDE*`、`CODEX_*`、`ANTHROPIC_*`、`OPENAI_*`、`GEMINI_*`、`GOOGLE_*`、`AGY_*` 以及 **`SSH_AUTH_SOCK`**（防止沙箱内 CLI 盗用宿主机 SSH Agent 跳转他机）；API Key 仅从 600 权限且 `.gitignore` 忽略的 `env` 文件按环境变量注入（绝不写在命令行参数中）。Mac 本地 Codex 驱动非修改角色加 `-s read-only` 并固定 `-C "/Users/auince/Documents/ChatGPT/antigravity-use"`。

## 6. `v0.1` 最小实现范围与 `v0.2+` 演进边界

为防止 `A0` 阶段过度工程化，架构实施严格切分如下：

| 阶段 | 明确纳入（In-Scope） | 明确推迟至 `v0.2+`（Out-of-Scope） | 验收标准 |
| :--- | :--- | :--- | :--- |
| **`v0.1`（`A0` + 单机 `l40-frp` 双试点）** | 本地 `Task`/`BenchmarkResult` JSON+SQLite 存储、`MyInfra-MCP` 核心工具、`ApiWorkerDriver` 与 `Codex` `CliWorkerDriver`、`bwrap` `SiteRunner`、`VllmAdapter` + `TrlAdapter`、`harness/` 外部终审（`judge.sh`/`accept.py`/`real_path.sh`/`watch.sh`/`steer.sh`）、Kineto/`nsys`/`kernel_util.py`/NVML 文件采集 | 多节点 Slurm/K8s `SiteRunner`、分布式通信对时、Prometheus/DCGM 常驻服务采集端、全自动跨课题组 `OptimizationRecipe` 语义推荐检索库 | `A0` 双驱动通过 `bwrap` GPU 0 闭环、超时/取消与 `resume` 验证；两试点各自跑通 `S1–S8`、`check --final` 与 `REAL_PATH` 并完成盲重放定版 SOP v1.0 |
| **`v0.2+`（多站点与多引擎推广）** | 接入第二课题组 `SiteProfile`（如 Slurm 多节点或昇腾/另一 GPU 型号）、Prometheus/DCGM exporter 对接、跨组检索配方库 | 各站点按自身硬件与业务继续扩展 | 第二站点独立完成基线、至少一项可回滚实验、回填适配器缺口并扩充支持矩阵 |

拟议实现目录分布（于控制面落地阶段在 `agent_framework/` 下建立）：
`core/`（任务状态机与账本）、`drivers/`（API & Codex/CLI）、`sites/`（`bwrap` & `l40-frp`）、`engines/`（`VllmAdapter` & `TrlAdapter`）、`harness/`（`sandbox.sh`, `background.sh`, `judge.sh`, `accept.py`, `real_path.sh`, `watch.sh`, `steer.sh`）、`numerics/`、`skills/`、`telemetry/`、`tools/`（MCP 接口）、`schemas/`、`recipes/`。双试点执行命令与各角色 Prompt 详见 [操作与交接手册](./03_AGENT_HANDOFF_PACK.md)。
