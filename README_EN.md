<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
    <img alt="MyInfra — Autonomous Inference &amp; Training Optimization Framework" src="assets/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <strong>An Autonomous Inference &amp; Training Optimization Framework for Research Labs</strong>
</p>

<p align="center">
  <a href="README.md">简体中文</a> &nbsp;|&nbsp; <a href="README_EN.md"><strong>English</strong></a>
</p>

<p align="center">
  <img src="assets/badges/python.svg" alt="Python 3.11+">&nbsp;
  <img src="assets/badges/node.svg" alt="Node.js >=22">&nbsp;
  <img src="assets/badges/mcp.svg" alt="MCP 2.3.0">&nbsp;
  <img src="assets/badges/sandbox.svg" alt="Rootless bwrap Sandbox">&nbsp;
  <img src="assets/badges/tests.svg" alt="136+ Unit Test Suites">
</p>

<p align="center">
  <a href="#key-features">Key Features</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#pilots--workloads">Pilots</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#domain-skills">Domain Skills</a> &nbsp;·&nbsp;
  <a href="#documentation">Documentation</a> &nbsp;·&nbsp;
  <a href="#contributing">Contributing</a>
</p>

---

**MyInfra** is built for university research groups and AI systems teams operating fixed GPU clusters across diverse workloads. Given a hardware topology (`SiteProfile`), a representative inference or training target (`WorkloadSpec`), and an engine such as **vLLM** or **TRL GRPO**, MyInfra coordinates autonomous optimization through a strict **Formulator — Frozen Judge — Sandboxed Optimizer — Supervisor** separation of duties. Agents profile bottlenecks inside a rootless hardware-isolated sandbox, iterate along a tracked optimization tree, and deliver reproducible patches backed by numerical, performance, and rollback evidence.

> [!NOTE]
> **Status**: Milestone A0 is verified on `L40-FRP`, where both Codex CLI and the Responses API invoke the frozen BF16 probe on GPU 0 via the same MyInfra MCP server and persist audited evidence to SQLite. Pilot modules (`vllm_baseline`, `qwen3_loop`, `grpo_baseline`, `grpo_loop`, `kernel_loop`, `vision_pilot`) and the read-only Web Monitor (`web/monitor`) are live in the repository. Track active milestones at [GitHub Milestones](https://github.com/auince/myinfra/milestones).

---

## Key Features

<table>
  <tr>
    <td width="50%">
      <strong>Four-Role Separation &amp; Frozen Judge</strong><br>
      A0 checks the pinned <code>judge.sha256</code> manifest. Pilot runs verify a host-side digest and compare workload evidence from two baselines and the candidate.
    </td>
    <td width="50%">
      <strong>GPU worker isolation</strong><br>
      Built-in GPU drivers default to <code>bwrap</code> with private networking, read-only runtime and inputs, and the leased GPUs and control nodes. Operators control isolation for custom callbacks.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Dual-Driver MCP Control Plane</strong><br>
      Unified MCP (<code>mcp==2.3.0</code>) server supporting both Codex CLI and OpenAI/custom HTTPS Responses API drivers, with atomic attempt claiming and SQLite ledger persistence.
    </td>
    <td width="50%">
      <strong>Optimization Tree, Experience &amp; Rollback</strong><br>
      Continuous optimization tree (<code>optimization_tree</code>), curated experience replay (<code>experience</code>), <code>N0–N5</code> numerical validation (<code>numerics</code>), and <code>source_revisions</code> / <code>source_runtime</code> build guards.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Auditable Domain Skills (<code>skills/</code>)</strong><br>
      The director selects cards for its own planning and each optimizer branch. The kernel tools use a separate index pinned by <code>INDEX_SHA256</code>.
    </td>
    <td width="50%">
      <strong>Zero-Dependency Web Monitor</strong><br>
      <code>web/monitor</code> provides a browser-native optimization tree workbench with multi-round comparison, incremental event streaming, and offline <code>demo</code> / <code>replay</code> modes.
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart LR
    subgraph Controller["Control Plane (Controller)"]
        CODEX["Codex CLI Driver"]
        API["Responses API Driver"]
        CLI["@myinfra/api-optimizer"]
    end

    subgraph Site["Trusted Site Runner"]
        MCP["MyInfra MCP Server"]
        LEDGER[("SQLite Ledger &amp; Audit Artifacts")]
        JUDGE["Frozen Judge Verifier (judge.sha256)"]
        SKILLS["Scoped Skills &amp; Experience Backend"]
    end

    subgraph Sandbox["Rootless Hardware Sandbox (bwrap / Offline)"]
        WT["Isolated Git Worktree (vLLM / TRL)"]
        OPT["Sandboxed Optimizer Loop"]
        GPU["Authorized GPU (/dev/nvidiaN)"]
    end

    subgraph Observability["Observability &amp; Acceptance"]
        TREE["Optimization Tree &amp; Numerics"]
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
    Sandbox -->|"A0_PROBE &amp; Telemetry"| JUDGE
    LEDGER --> TREE
    TREE --> WEB
```

---

## Pilots & Workloads

| Pilot Module | Target Workload | Highlights & Verification Gates |
| :--- | :--- | :--- |
| **`vllm_baseline` / `qwen3_loop`** | vLLM Inference (Qwen3-4B BF16) | Frozen BF16 inference judge, TTFT/TPOT tail-latency SLOs, Qwen3 graph-strategy patches, layer-wise parallel optimization |
| **`grpo_baseline` / `grpo_loop`** | TRL GRPO Post-Training | End-to-end phase profiling, steady-state gate, multi-file & kernel-helper overlays, grad/VRAM guards, multi-rank launch |
| **`kernel_loop`** | Autonomous Kernel Optimization | Rolling-frontier search, fast-rejection pruning, holdout token-exactness validation |
| **`vision_pilot`** | Vision Workload Pilot | Framework adaptation for vision inference and training workloads |

---

## Quick Start

### 1. Setup & Local Verification

Built-in GPU pilots require Linux, working `bwrap` namespaces and host `nvidia-smi` by default. Isolation failures stop the arm. Set `MYINFRA_EXECUTION_MODE=trusted` only for reviewed code on trusted hosts. See [execution boundaries and evidence limits](SECURITY.md).

Requires **Python 3.11+** for the controller, **Node.js 22+** for `web/monitor`, and **Node.js 24+** for `@myinfra/api-optimizer`.

```bash
git clone https://github.com/auince/myinfra.git
cd myinfra

python3.11 -m venv .venv
.venv/bin/python -m pip install -r agent_framework/requirements.txt

# Run the unit test suite
.venv/bin/python -m unittest discover -s tests -v

# Verify the frozen A0 manifest digest
.venv/bin/python -c 'from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))'
```

### 2. Run the A0 Frozen Probe

See [`agent_framework/README.md`](agent_framework/README.md) for SSH release staging, custom Responses API TOML configuration, and session resume details.

```bash
# Trigger via Responses API (uses controller-side OPENAI_API_KEY)
.venv/bin/python -m agent_framework.a0 api \
  --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" \
  --model "<Responses API Model ID>"

# Trigger via Codex CLI
.venv/bin/python -m agent_framework.a0 codex \
  --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" \
  --cwd /path/to/workspace

# Check status or cancel an attempt (replace status with cancel)
.venv/bin/python -m agent_framework.a0 status \
  --ssh "$MYINFRA_A0_SSH" \
  --deployment "$MYINFRA_A0_DEPLOYMENT" \
  --job-id "<attempt UUID>"
```

### 3. Launch the Web Monitor

```bash
# Serve the zero-dependency monitor UI on 127.0.0.1:8765
node web/monitor/serve.mjs 8765

# Or run with the built-in simulated fixture API
node web/monitor/serve.mjs 8766 --fixture-api
```

Open `http://127.0.0.1:8765/?source=demo` to explore the interactive optimization tree and run views (details in [`web/monitor/README.md`](web/monitor/README.md)).

---

## Shared optimization loop

All registered tasks use [`run_unified_loop`](agent_framework/pilots/unified_loop.py) for skill selection, branching, device leases, confirmation, promotion and stopping. A new task provides its inputs, editable scope, worker and judge through an adapter. Skills describe optimization strategies. [`yolo_loop.py`](agent_framework/pilots/vision_pilot/yolo_loop.py) preserves the original CLI and worker launcher. See [adding a workload](docs/multi-task-scheduler.md#adding-a-workload).

## Domain Skills

The director and optimizer each use one stable role prompt. Adapters supply workload, metric and quality requirements. The director can read cards before the first plan and select a different or empty set for each branch. Runs snapshot the [task catalog](skills/README.md) and record digests of the cards delivered.

The kernel tools use the following separate pinned index.

| Scope | Skill ID | Purpose |
| :--- | :--- | :--- |
| General | `tiered-profiling` | Four-tier bottleneck profiling (`stage → module → op → kernel`) |
| General | `kernel-utilization-analysis` | GPU kernel utilization diagnostics & offline trace analyzer |
| General | `action-ladder` | Controlled `L0–L4` optimization ladder and feature-flag discipline |
| General | `fusion-patterns` | Operator fusion and graph-level optimization patterns |
| General | `measurement-and-fingerprints` | Benchmarking contracts, timing telemetry, and hardware fingerprints |
| General | `numerics-validation` | `N0–N5` numerical tiers and BF16 non-inferiority checks |
| Site-Specific | `l40-vllm-fast-paths` | Verified vLLM inference fast paths for L40 GPUs |
| Site-Specific | `l40-trl-grpo-fast-paths` | Verified TRL GRPO rollout + training fast paths for L40 GPUs |

---

## Repository Structure

<details>
<summary>Expand directory layout</summary>

```text
myinfra/
├── agent_framework/         # Core Python 3.11+ framework
│   ├── bench/               # Benchmarking, Gate0, timing & telemetry
│   ├── core/                # Core registries & abstractions
│   ├── drivers/             # Codex CLI & Responses API drivers
│   ├── experience/          # Experience library, curation & replay
│   ├── harness/             # Rootless bwrap sandbox & judge.sha256 verifier
│   ├── monitoring/          # Monitoring backend, importer & tree queries
│   ├── numerics/            # N0–N5 numerical validation & trajectory logs
│   ├── optimization_tree/   # Continuous optimization tree & ledger contracts
│   ├── optimizer_tools/     # Optimizer tool host, receipts, retest & knowledge
│   ├── pilots/              # vLLM / Qwen3 / GRPO / Kernel / Vision pilots
│   ├── schemas/             # JSON Schema contracts
│   ├── sites/               # Site profiles (l40-frp)
│   ├── source_revisions/    # Source revision checkout & policies
│   ├── source_runtime/      # Build guards, snapshots & child runtime
│   ├── a0.py                # A0 control plane CLI
│   ├── mcp_server.py        # MyInfra MCP server
│   └── site.py              # Trusted site runner
├── agents/
│   └── api-optimizer/       # Node.js API Optimizer CLI (@myinfra/api-optimizer)
├── assets/                  # Hero banners & SVG badges
├── docs/                    # Architecture, SOP & handoff docs (00–04)
├── integration/             # Local integration bundle & version pins
├── scripts/                 # L40 publishing, sandbox & loop scripts
├── skills/                  # Runtime task cards and a separate pinned kernel index
├── tests/                   # 136+ unit & acceptance test suites
└── web/
    └── monitor/             # Zero-dependency ES Module Web Monitor UI
```

</details>

---

## Documentation

| Document | Description |
| :--- | :--- |
| [`docs/README.md`](docs/README.md) | Framework overview, role boundaries, and dual-pilot acceptance criteria |
| [`docs/00_PROJECT_CHARTER_AND_ENV.md`](docs/00_PROJECT_CHARTER_AND_ENV.md) | Project charter, governance boundaries, and `l40-frp` baseline environment |
| [`docs/01_TOP_TO_BOTTOM_OPTIMIZATION_PLAN.md`](docs/01_TOP_TO_BOTTOM_OPTIMIZATION_PLAN.md) | Standard optimization SOP (`S1–S8`), four-tier profiling, and `L0–L4` ladder |
| [`docs/02_MULTI_AGENT_COLLAB_GUIDE.md`](docs/02_MULTI_AGENT_COLLAB_GUIDE.md) | Multi-agent permissions, four-gate frozen judge, `N0–N5`, and contracts |
| [`docs/03_AGENT_HANDOFF_PACK.md`](docs/03_AGENT_HANDOFF_PACK.md) | Onboarding checklist, judge certification, Agent-0..5 cards, and replay |
| [`docs/04_HYBRID_AGENT_FRAMEWORK_DESIGN.md`](docs/04_HYBRID_AGENT_FRAMEWORK_DESIGN.md) | Control plane, dual drivers, `bwrap` sandbox, final evaluation & monitor |
| [`agent_framework/README.md`](agent_framework/README.md) | A0 setup, deployment, MCP invocation, and provider configuration |
| [`skills/README.md`](skills/README.md) | Skill index verification, scoped delivery, and leakage auditing |
| [`docs/monitoring-service.md`](docs/monitoring-service.md) | Monitoring service API and data contract reference |

---

## Contributing

Contributions are welcome via GitHub Issues and Pull Requests using Conventional Commits, L40 hardware verification (when applicable), and squash merges:

- Workflow & branching rules: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Agent development conventions: [`AGENTS.md`](AGENTS.md)
- Security & vulnerability reporting: [`SECURITY.md`](SECURITY.md)
- Community guidelines: [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)

## Acknowledgements & Citation

MyInfra's four-gate frozen judge, `judge.sha256` integrity lock, and `REAL_PATH` acceptance design draw inspiration from [`DAGroup-PKU/ResearchBoost-Agent`](https://github.com/DAGroup-PKU/ResearchBoost-Agent), and its initial pilots are built on **vLLM**, **TRL**, and the **Model Context Protocol (MCP)**.

```bibtex
@software{myinfra2026,
  title  = {MyInfra: Autonomous Inference and Training Optimization Framework},
  author = {MyInfra Contributors},
  year   = {2026},
  url    = {https://github.com/auince/myinfra}
}
```
