<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
    <img alt="MyInfra — Autonomous Inference &amp; Training Optimization Framework" src="assets/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <strong>面向高校课题组的自主推理与训练引擎优化框架</strong>
</p>

<p align="center">
  <a href="README.md"><strong>简体中文</strong></a> &nbsp;|&nbsp; <a href="README_EN.md">English</a>
</p>

<p align="center">
  <img src="assets/badges/python.svg" alt="Python 3.11+">&nbsp;
  <img src="assets/badges/node.svg" alt="Node.js >=22">&nbsp;
  <img src="assets/badges/mcp.svg" alt="MCP 2.3.0">&nbsp;
  <img src="assets/badges/sandbox.svg" alt="Rootless bwrap Sandbox">&nbsp;
  <img src="assets/badges/tests.svg" alt="136+ Unit Test Suites">
</p>

<p align="center">
  <a href="#核心特性">核心特性</a> &nbsp;·&nbsp;
  <a href="#系统架构">系统架构</a> &nbsp;·&nbsp;
  <a href="#试点工作负载">试点工作负载</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#领域技能库">领域技能库</a> &nbsp;·&nbsp;
  <a href="#文档导航">文档导航</a> &nbsp;·&nbsp;
  <a href="#参与贡献">参与贡献</a>
</p>

---

**MyInfra** 服务于算力配置相对固定、工作负载各异的高校课题组与系统研究团队。给定目标机器拓扑（`SiteProfile`）、代表性推理/训练任务（`WorkloadSpec`）及目标引擎（如 **vLLM**、**TRL GRPO**），MyInfra 通过 **制定者（Formulator）— 冻结裁判（Frozen Judge）— 沙箱内优化者（Optimizer）— 规则监督者（Supervisor）** 四角色分离机制，驱动 Agent 在无根硬件隔离沙箱中定位瓶颈、沿优化树迭代修改配置或源码，并交付带数值/性能/质量证据与一键回滚方案的可复现优化版本。

> [!NOTE]
> **当前进展**：A0 已在 `L40-FRP` 实机验证 Codex CLI 与 Responses API 经同一 MyInfra MCP 工具触发 GPU 0 冻结 BF16 探针并将证据写入 SQLite 账本；已完成 `vllm_baseline`、`qwen3_loop`、`grpo_baseline`、`grpo_loop`、`kernel_loop`、`vision_pilot` 模块及只读 Web 优化树监控台（`web/monitor`）。阶段里程碑与任务依赖见 [GitHub Milestones](https://github.com/auince/myinfra/milestones)。

---

## 核心特性

<table>
  <tr>
    <td width="50%">
      <strong>四角色分离与冻结裁判</strong><br>
      A0 探针校验固定的 <code>judge.sha256</code>。训推试点在宿主端检查驱动源码摘要，分别记录前基线、候选与后基线的实际工作量和测量结果。
    </td>
    <td width="50%">
      <strong>GPU 工作进程隔离</strong><br>
      内置 GPU 驱动默认使用断外网的 <code>bwrap</code>，只读挂载运行库、源码和输入，只映射所选 GPU 与必要控制设备。自定义回调由部署方负责隔离。
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Codex + Responses API 双驱动控制面</strong><br>
      通过统一 MCP（<code>mcp==2.3.0</code>）服务与站点执行器协同工作，支持 Codex CLI、OpenAI Responses API 及自定义 HTTPS Responses 服务商，原子领取尝试 ID 并持久化至 SQLite 账本。
    </td>
    <td width="50%">
      <strong>优化树、经验库与源码回滚</strong><br>
      内置持续优化树（<code>optimization_tree</code>）、可复用经验卡筛选（<code>experience</code>）、<code>N0–N5</code> 数值分级校验（<code>numerics</code>）以及 <code>source_revisions</code> / <code>source_runtime</code> 构建守卫与回滚机制。
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>可审计的领域技能库（<code>skills/</code>）</strong><br>
      总控在首波规划前读取任务卡，可为自己和各优化分支选择不同技能。独立的内核工具索引由 <code>INDEX_SHA256</code> 固定。
    </td>
    <td width="50%">
      <strong>零依赖 Web 优化树监控台</strong><br>
      <code>web/monitor</code> 提供中文只读任务工作台，支持多轮运行对比、优化树分支展开、增量事件流与离线回放（<code>demo</code> / <code>replay</code>），无需第三方前端构建依赖。
    </td>
  </tr>
</table>

---

## 系统架构

```mermaid
flowchart LR
    subgraph Controller["控制面 (Controller)"]
        CODEX["Codex CLI Driver"]
        API["Responses API Driver"]
        CLI["@myinfra/api-optimizer"]
    end

    subgraph Site["可信站点执行器 (Trusted Site Runner)"]
        MCP["MyInfra MCP Server"]
        LEDGER[("SQLite 账本 & 审计工件")]
        JUDGE["Frozen Judge 校验 (judge.sha256)"]
        SKILLS["Skills & Experience 授权后端"]
    end

    subgraph Sandbox["无根硬件隔离沙箱 (Rootless bwrap / No Network)"]
        WT["隔离 Git 工作树 (vLLM / TRL)"]
        OPT["Sandboxed Optimizer Loop"]
        GPU["授权 GPU (/dev/nvidiaN)"]
    end

    subgraph Observability["可观测与验收"]
        TREE["Optimization Tree & Numerics"]
        WEB["Web Monitor (web/monitor)"]
    end

    CODEX --> MCP
    API --> MCP
    CLI --> MCP
    MCP --> JUDGE
    MCP --> SKILLS
    MCP --> LEDGER
    JUDGE --> Sandbox
    OPT --> WT
    WT --> GPU
    Sandbox -->|"A0_PROBE / 测量证据"| JUDGE
    LEDGER --> TREE
    TREE --> WEB
```

---

## 试点工作负载

| 试点模块 | 目标方向 | 核心能力与验收要点 |
| :--- | :--- | :--- |
| **`vllm_baseline` / `qwen3_loop`** | vLLM 推理优化（Qwen3-4B BF16） | 冻结 BF16 推理裁判、TTFT/TPOT 尾延迟约束、Qwen3 图策略补丁、逐层调度与独立复判 |
| **`grpo_baseline` / `grpo_loop`** | TRL GRPO 强化学习后训练 | 端到端阶段剖析、稳态门禁、多文件/Kernel 辅助补丁、梯度与显存守卫、多卡启动与监控 |
| **`kernel_loop`** | 自主 Kernel 级优化闭环 | 滚动前沿（Rolling Frontier）搜索、快速淘汰机制、Holdout Token 精确度校验 |
| **`vision_pilot`** | 视觉负载试点 | 扩展至视觉推理与训练工作负载的框架适配验证 |

---

## 快速开始

### 1. 环境准备与本地回归测试

内置 GPU 试点默认需要 Linux、可用的 `bwrap` 和宿主机 `nvidia-smi`。隔离失败时该次测量会停止。只有在可信主机执行已审查代码时，才可显式设置 `MYINFRA_EXECUTION_MODE=trusted`。详见[执行边界和证据限制](SECURITY.md)。

控制器需要 **Python 3.11+**；Web 监控台需要 **Node.js 22+**；`@myinfra/api-optimizer` CLI 需要 **Node.js 24+**。

```bash
git clone https://github.com/auince/myinfra.git
cd myinfra

python3.11 -m venv .venv
.venv/bin/python -m pip install -r agent_framework/requirements.txt

# 运行全量单元测试
.venv/bin/python -m unittest discover -s tests -v

# 校验 A0 冻结裁判清单完整性
.venv/bin/python -c 'from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))'
```

### 2. 触发 A0 冻结探针（Responses API / Codex）

完整部署步骤（含 SSH 独立发布目录、自定义 Responses 服务商 TOML 配置与 `status` / `cancel` 操作）请见 [`agent_framework/README.md`](agent_framework/README.md)。

```bash
# 通过 Responses API 触发（使用控制器侧 OPENAI_API_KEY）
.venv/bin/python -m agent_framework.a0 api \
  --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" \
  --model "<Responses API Model ID>"

# 通过 Codex CLI 触发
.venv/bin/python -m agent_framework.a0 codex \
  --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" \
  --cwd /path/to/workspace

# 查询或取消尝试（将 status 替换为 cancel）
.venv/bin/python -m agent_framework.a0 status \
  --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" \
  --job-id "<attempt UUID>"
```

### 3. 启动 Web 优化树监控台

```bash
# 启动本地静态监控服务（默认监听 127.0.0.1:8765）
node web/monitor/serve.mjs 8765

# 或启用内置模拟 API 联调
node web/monitor/serve.mjs 8766 --fixture-api
```

打开浏览器访问 `http://127.0.0.1:8765/?source=demo` 即可体验交互式优化树与运行详情面板（完整说明见 [`web/monitor/README.md`](web/monitor/README.md)）。

---

## 统一优化循环

所有注册任务共用 [`run_unified_loop`](agent_framework/pilots/unified_loop.py)，由它处理选卡、分支、设备租约、复验、晋升和停机。接入新任务时，在适配器中描述输入、可修改范围、单次执行和裁判，在 Skill 中写优化策略。[`yolo_loop.py`](agent_framework/pilots/vision_pilot/yolo_loop.py) 保留原有命令行和工作进程入口。详见[调度和接入说明](docs/multi-task-scheduler.md#adding-a-workload)。

## 领域技能库

训推循环为总控和优化者各使用一份固定角色指令。适配器提供工作量、指标和质量限制。总控可以先读取技能再决定分支，分支能独立换卡或显式不选卡。每次运行固定一份[任务卡目录](skills/README.md)，记录实际投递的内容摘要。

下表列出独立内核工具使用的固定索引。

| 类型 | 技能 ID | 作用说明 |
| :--- | :--- | :--- |
| 通用 | `tiered-profiling` | 四层剖析方法论（`stage → module → op → kernel`） |
| 通用 | `kernel-utilization-analysis` | GPU Kernel 利用率剖析与离线 Trace 分析脚本 |
| 通用 | `action-ladder` | `L0–L4` 受控优化行动阶梯与开关规范 |
| 通用 | `fusion-patterns` | 常见算子融合与图优化模式 |
| 通用 | `measurement-and-fingerprints` | 测量口径、计时协议与硬件指纹记录 |
| 通用 | `numerics-validation` | `N0–N5` 数值分级与 BF16 非劣性验证 |
| 站点专属 | `l40-vllm-fast-paths` | L40 平台 vLLM 推理快速路径指南 |
| 站点专属 | `l40-trl-grpo-fast-paths` | L40 平台 TRL GRPO 训推一体快速路径指南 |

---

## 目录结构

<details>
<summary>点击展开完整目录树</summary>

```text
myinfra/
├── agent_framework/         # 核心框架（Python 3.11+）
│   ├── bench/               # 基准测试、Gate0、计时与遥测
│   ├── core/                # 核心注册与公共抽象
│   ├── drivers/             # Codex CLI 与 Responses API 双驱动
│   ├── experience/          # 经验库、候选筛选与回放
│   ├── harness/             # bwrap 沙箱、工作树与 judge.sha256 完整性校验
│   ├── monitoring/          # 监控后端服务、数据导入与树查询
│   ├── numerics/            # N0–N5 数值验证与轨迹记录
│   ├── optimization_tree/   # 持续优化树、账本与运行时契约
│   ├── optimizer_tools/     # 优化者工具宿主、回执、复测与知识接口
│   ├── pilots/              # vLLM / Qwen3 / GRPO / Kernel / Vision 试点
│   ├── schemas/             # JSON Schema 契约定义
│   ├── sites/               # 站点配置（l40-frp）
│   ├── source_revisions/    # 源码版本检出与策略
│   ├── source_runtime/      # 构建守卫、快照与受控子进程运行时
│   ├── a0.py                # A0 控制面 CLI 入口
│   ├── mcp_server.py        # MyInfra MCP 服务
│   └── site.py              # 可信站点执行器
├── agents/
│   └── api-optimizer/       # Node.js API Optimizer CLI (@myinfra/api-optimizer)
├── assets/                  # 仓库视觉横幅与徽章资源
├── docs/                    # 架构设计、SOP 与交接文档 (00–04)
├── integration/             # 本地集成包与版本清单
├── scripts/                 # L40 发布、沙箱与持续运行脚本
├── skills/                  # 运行时任务卡和独立的固定内核索引
├── tests/                   # 136+ 单元测试与端到端验收套件
└── web/
    └── monitor/             # 零依赖 ES Module 优化树 Web 监控台
```

</details>

---

## 文档导航

| 文档 | 内容概览 |
| :--- | :--- |
| [`docs/README.md`](docs/README.md) | 课题组接入总览、角色边界与双试点验收口径 |
| [`docs/00_PROJECT_CHARTER_AND_ENV.md`](docs/00_PROJECT_CHARTER_AND_ENV.md) | 项目章程、治理边界与 `l40-frp` 试点环境基准 |
| [`docs/01_TOP_TO_BOTTOM_OPTIMIZATION_PLAN.md`](docs/01_TOP_TO_BOTTOM_OPTIMIZATION_PLAN.md) | 标准调优 SOP（S1–S8）、四层剖析与 `L0–L4` 阶梯 |
| [`docs/02_MULTI_AGENT_COLLAB_GUIDE.md`](docs/02_MULTI_AGENT_COLLAB_GUIDE.md) | 多 Agent 角色权限、四门冻结裁判、`N0–N5` 与数据契约 |
| [`docs/03_AGENT_HANDOFF_PACK.md`](docs/03_AGENT_HANDOFF_PACK.md) | 接入清单、裁判认证、Agent-0..5 任务卡与重放定版 |
| [`docs/04_HYBRID_AGENT_FRAMEWORK_DESIGN.md`](docs/04_HYBRID_AGENT_FRAMEWORK_DESIGN.md) | 控制面、双驱动、`bwrap` 沙箱、外部终审流与监控设计 |
| [`agent_framework/README.md`](agent_framework/README.md) | A0 安装、部署、MCP 触发与服务商配置指南 |
| [`skills/README.md`](skills/README.md) | 技能卡索引校验、动态授权投递与无泄漏审计 |
| [`docs/monitoring-service.md`](docs/monitoring-service.md) | 监控服务接口与数据契约说明 |

---

## 参与贡献

欢迎提交 Issue 或 Pull Request！开发与发布遵循 Issue 驱动、Conventional Commits、L40 实机校验与 Squash Merge 流程：

- 贡献流程与分支规则：[`CONTRIBUTING.md`](CONTRIBUTING.md)
- Agent 协作开发约定：[`AGENTS.md`](AGENTS.md)
- 安全策略与漏洞披露：[`SECURITY.md`](SECURITY.md)
- 社区行为准则：[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)

## 致谢与引用

MyInfra 的四门冻结裁判、`judge.sha256` 完整性锁定与 `REAL_PATH` 验收设计参考了 [`DAGroup-PKU/ResearchBoost-Agent`](https://github.com/DAGroup-PKU/ResearchBoost-Agent)，首批试点基于 **vLLM**、**TRL** 与 **Model Context Protocol (MCP)** 构建。

如果本框架对你的研究或课题组基础设施有帮助，欢迎引用：

```bibtex
@software{myinfra2026,
  title  = {MyInfra: Autonomous Inference and Training Optimization Framework},
  author = {MyInfra Contributors},
  year   = {2026},
  url    = {https://github.com/auince/myinfra}
}
```
