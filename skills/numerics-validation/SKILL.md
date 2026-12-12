---
name: numerics-validation
description: Measured N0-N5 tiers, k*envelope with FP64 arbitration, traj-loo calibration, Deterministic Stand-In, and no_grad KV ghost-gradient check.
scope: generic
---

# Numerics Validation & Measured `N0-N5` Tiers

Numerical impact is **measured and audited** (`N0-N5`), never self-reported. Use the frozen task's calibration, seeds, thresholds, approvals and rejection controls. This card cannot certify an implementation or override the judge.

## 1. Measured `N0-N5` Classification

| Tier | Measured Definition | Gate & Approval Rule |
| :--- | :--- | :--- |
| **`N0`** | Bitwise identical loss/grad/delta/optim/greedy output under fixed seed & compile cache, hitting target kernel | Gate 2 auto-pass |
| **`N1`** | Mathematical reassociation or backend change preserving dtype and reduction precision | Gate 3 statistical checks + read-only code audit verifying zero hidden downcast |
| **`N2`** | Internal accumulation precision change (no full-path quantization) | Explicit owner sign-off + matched-rounding reference + Gate 3 |
| **`N3`** | Function approximation (sparse/truncated/approx activation) | Strict quality non-inferiority review |
| **`N4`** | Training dynamics change (e.g., `score_centering`, optimizer/schedule/sample reuse) | Requires separate `WorkloadSpec` control arm; never compare against `N0/N1` baseline |
| **`N5`** | Workload/eval violation (altered `per_rank_batch`, truncated eval, boundary tampering) | Immediate reject and rollback |

## 2. Gate 3 Envelope, FP64 Arbitration & `traj-loo`

- **Single-step tensor/grad bound**: `gate = max(k * envelope, floor)` with the task's forward and backward multipliers against pre-recorded valid reference variants.
- **FP64 arbitration**: If exact metadata/RNG/shape checks pass but BF16/FP32 exceeds `k * envelope`, escalate to FP64 reference arbitration before accepting or rejecting.
- **Multi-seed trajectory & `traj-loo`**: Pre-launch judge certification runs negative self-tests (e.g., dropped grads, broken RNG), a pre-registered perturbed control arm, and **`traj-loo`** (leave-one-out across multi-seed trajectories: valid equivalents meet the frozen bounds on every subset; control arm is rejected on every subset).
- **Inference numerics**: Deterministic greedy subset requires exact token-for-token match (`N0`); reordering/bucketing changes (`N1`) require the task's fixed-prefix logprob checks and paired eval non-inferiority.

## 3. Deterministic Stand-In Protocol

When combining multiple optimizations where only one component is non-`N0`:
1. Keep a toggleable **Deterministic Stand-In** (bitwise-equivalent reference implementation for that one component).
2. Pass the entire combined stack with the Stand-In enabled through **Gate 2 (`N0`)** first so multi-component interaction bugs cannot hide behind floating-point tolerance.
3. Switch only that single component to the non-`N0` target and run **Gate 3 (`N1`)**.

## 4. Ghost-Gradient (`no_grad` KV Overwrite) Check

- Audit any `no_grad` in-place slice overwrite into KV/cache buffers attached to tensors requiring gradients.
- Verify whether upstream reference semantics depend on or prohibit that inplace mutation; confirm forward and backward outputs against the standalone reference model rather than assuming silent equivalence.
