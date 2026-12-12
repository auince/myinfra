# Progressive-Disclosure Skills (`skills/`)

Agents load only the 1-line summary metadata from `index.json` (via `agent_framework.skills_loader.list_skills`) at startup, and read full `SKILL.md` cards on demand via `read_skill`. Site-scoped cards (`site:<site_id>`) are withheld unless the active `site_id` matches, preventing cross-site answer or inventory leakage.

## Skill Cards

| Skill | Scope | Summary | Card & Scripts |
| :--- | :--- | :--- | :--- |
| `tiered-profiling` | `generic` | Four-tier Stage->Module->Op->Kernel attribution, anti-sync hygiene, hotspot classification, and RmProfilingAdminOnly=1 fallback. | [`tiered-profiling/SKILL.md`](tiered-profiling/SKILL.md) |
| `kernel-utilization-analysis` | `generic` | Analyze Kineto and nsys SQLite GPU traces for SM coverage, short/under-filled/tail/bw-poor flags, short-kernel chains, and plateau veto. | [`kernel-utilization-analysis/SKILL.md`](kernel-utilization-analysis/SKILL.md), [`scripts/kernel_util.py`](kernel-utilization-analysis/scripts/kernel_util.py) |
| `action-ladder` | `generic` | L0->L4 optimization ladder, confirming ablations, straggler/GC/NUMA comm checks, and torch.compile poisoning defense. | [`action-ladder/SKILL.md`](action-ladder/SKILL.md) |
| `measurement-and-fingerprints` | `generic` | Target per_rank_batch freeze, 10% multi-window spread veto, B-C-B interleave, INVALID signatures, zero_token_requests, and NVML parity. | [`measurement-and-fingerprints/SKILL.md`](measurement-and-fingerprints/SKILL.md) |
| `numerics-validation` | `generic` | Measured N0-N5 tiers, k*envelope with FP64 arbitration, traj-loo calibration, Deterministic Stand-In, and no_grad KV ghost-gradient check. | [`numerics-validation/SKILL.md`](numerics-validation/SKILL.md) |
| `fusion-patterns` | `generic` | Fuse memory-bound chains between GEMMs first, register fake/meta and autograd custom ops, and enforce FP32-safe reductions. | [`fusion-patterns/SKILL.md`](fusion-patterns/SKILL.md) |
| `l40-vllm-fast-paths` | `site:l40-frp` | Site-scoped Fast-Path Inventory verification checklist for vllm@5df63a7203 on l40-frp (pure BF16, spawn + real .py rule). | [`l40-vllm-fast-paths/SKILL.md`](l40-vllm-fast-paths/SKILL.md) |
| `l40-trl-grpo-fast-paths` | `site:l40-frp` | Site-scoped Fast-Path Inventory checklist for trl@3dc70fba + vllm@5df63a7203 GRPO on l40-frp (N4 isolation, kernels, IPC, NUMA). | [`l40-trl-grpo-fast-paths/SKILL.md`](l40-trl-grpo-fast-paths/SKILL.md) |

## Programmatic Usage

```python
from agent_framework.skills_loader import (
    audit_skills_no_leakage,
    install_skills_to_home,
    list_skills,
    read_skill,
)

# Startup: 1-line metadata filtered by site_id
available = list_skills("skills", site_id="l40-frp")

# On demand: load a specific skill card
body = read_skill("skills", "kernel-utilization-analysis", site_id="l40-frp")

# Sandbox staging: copy authorized skills & scripts to $HOME/skills/<name>/
install_skills_to_home("skills", "/tmp/sandbox_home/skills", site_id="l40-frp")

# Hygiene & anti-leakage audit
violations = audit_skills_no_leakage("skills")
```
