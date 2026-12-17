# Running optimization pilots on shared hardware

Run from the repository root with Python 3.11. Use one manifest to share a round-robin queue and a session journal. Separate scheduler processes have independent queues and coordinate GPU access with host locks.

```sh
python3.11 -m agent_framework.multi_task_scheduler \
  --manifest /runs/tasks.json --session-dir /runs/session-01 --duration 2h
```

Each task needs a unique directory-safe ID. Use a fresh session directory outside the source checkouts. The optional duration overrides each task's wall-clock budget, including time spent waiting in the queue. An admitted trial finishes before the lease is released.

Example `tasks.json` using local paths and one GPU:

```json
{
  "tasks": [
    {
      "task_id": "TRL-GRPO",
      "pilot": "grpo",
      "kwargs": {
        "config_dir": "/private/astra",
        "python_bin": "/envs/train/bin/python",
        "trl_repo": "/src/trl",
        "mode": "grpo-trainer",
        "model_dir": "/models/qwen",
        "train_file": "/datasets/prompts.jsonl",
        "devices": ["0"],
        "chain_best": true,
        "branches_per_wave": 3
      }
    },
    {
      "task_id": "YOLO",
      "pilot": "yolo",
      "kwargs": {
        "config_dir": "/private/astra",
        "python_bin": "/envs/vision/bin/python",
        "ultralytics_repo": "/src/ultralytics",
        "weights": "/models/detect.pt",
        "images_dir": "/datasets/validation",
        "devices": ["0"]
      }
    },
    {
      "task_id": "Transformers",
      "pilot": "transformers",
      "kwargs": {
        "config_dir": "/private/astra",
        "python_bin": "/envs/decode/bin/python",
        "transformers_repo": "/src/transformers",
        "model_dir": "/models/qwen",
        "train_file": "/datasets/prompts.jsonl",
        "devices": ["0"],
        "chain_best": true
      }
    }
  ]
}
```

Use the existing private Responses configuration directory containing `config.toml`, `api.key` and `allowed_endpoint.sha256`. Keep credentials out of manifests. Each target Python environment needs the dependencies for its checkout. Run generated code on an isolated worker. Built-in GPU workers require isolation by default. See [execution modes](../SECURITY.md) for trusted callbacks and local development.

The task threads plan independently. A lease spans the complete baseline, candidate and rollback sequence. Workers holding disjoint leases can run concurrently. The scheduler rotates between ready tasks and checks that every GPU involved in a task switch has less than 500 MiB in use. Missing or busy readings block that switch and time out after 60 seconds. See `scheduler_journal.jsonl` for dispatch order and `scheduler_summary.json` for counts. Each task keeps its own environment snapshot, source overlays, prompts, lineage and results in its task directory.

Each controller locks the selected physical GPU UUIDs for an entire three-arm measurement. The advisory locks coordinate cooperating MyInfra processes sharing the host filesystem and /tmp. A process can use a different free device from its authorized pool. Multi-device requests acquire the full set or release it before waiting. The default cross-process wait is 300 seconds. Set `MYINFRA_GPU_LEASE_TIMEOUT_S` to a finite nonnegative number of seconds to change it. Locks do not prevent unrelated CUDA applications from running. Check the lease scope, wait and timeout events in the scheduler journal.

Each task starts at `base`. Branches from that checkout receive `A1`, `A2`, etc. Children of any A-generation parent share the B counter. With `chain_best` enabled, each job inherits the current best verified source at dispatch. Its gain must clear the stage threshold against the corresponding result of that parent. For example, with `min_speedup=1.02`, a confirmed 1.21× candidate cannot replace a 1.20× parent because their ratio is 1.0083×. If a sibling wins during measurement, promotion also checks the latest incumbent. With chaining off, the director can choose the base, a verified branch or two compatible parents. `max_rounds` counts individual proposals.

## Adding a workload

All [registered adapters](../agent_framework/pilots/adapters/__init__.py) and the generic adapter enter [`run_unified_loop`](../agent_framework/pilots/unified_loop.py). The controller plans waves, delivers skills, records ancestry, obtains leases, schedules confirmation and decides which results qualify for promotion. The older YOLO, Transformers and GRPO entry points preserve their calling conventions. The standalone vision demo, fixed kernel experiments and A0 harness are separate tools.

1. Use [`GenericWorkloadSpec`](../agent_framework/task_registry.py) with trusted callbacks for an in-process experiment. For a reusable driver, supply a spec and adapter with source scope, read-only inputs, assessment criteria and confirmation settings. Register the class in the host process. [`DriverAdapter`](../agent_framework/pilots/adapters/base.py) supports isolated external workers.
2. Implement `run_arm` for one execution and `judge_bcb` for independent baseline, candidate and rollback measurements. Report normalized speedup, correctness, coverage and control drift. Where metrics have several valid bases, `comparable_speedups` can project both results onto the reference basis or raise `IncomparableMetrics`.
3. Put domain strategies into [skills](../skills/README.md). Express mandatory measurement constraints in the workload contract and judge. Keep task names out of the shared decision logic and role prompts.
4. Check the [routing test](../tests/test_one_controller.py), an unchanged control, a wrong fast candidate and a known valid candidate. Record screen and confirmation counts separately.

## Screening and confirmation

The Director must cite explicit `evidence_ids` for a stop. A `converged` decision needs a completed confirmation. Use `screened` for a rejected screen or a screen-only run and `blocked` for a recorded failure. Queuing, planning and baseline profiling alone do not establish convergence.

When confirmation is enabled, the Stage-1 speed threshold defaults to the smaller of `1.005` and `min_speedup`. Set `screen_min_speedup` in task options or use `--screen-min-speedup` on the CLI. A proposal can override this value within `[0.99, min_speedup]`. Setting `escalate_to_stage2` to `true` requests confirmation even below the screen threshold if speedup is at least `0.99` and all other checks pass. The shared controller also reads both fields from the director plan.

Only Stage-2 results that meet the original `min_speedup` and pass the correctness and drift checks qualify for promotion. A passing screen with confirmation explicitly disabled is recorded as `SCREEN_ONLY` and cannot become a parent. A long generation cap never disables confirmation. Confirmation covers the specified number of prompts or completed training updates. When the midpoint clears the threshold but the gain against the faster control falls short, the built-in paired judge reports `inconclusive_speedup` and the result needs a new measurement. Check `screen_threshold_used` and `escalated_reason` in the journal or the round's `verdict.json`.

## YOLO compatibility CLI

```sh
python3.11 -m agent_framework.pilots.vision_pilot.yolo_loop \
  --run /runs/detection-01 --config /private/astra \
  --python /envs/vision/bin/python --ultralytics-repo /src/ultralytics \
  --weights /models/detect.pt --images-dir /datasets/validation \
  --num-images 8 --branches-per-wave 3 --max-rounds 6
```

Use representative images with known detections. Without an image directory the driver generates seeded synthetic inputs, which may yield empty detections. Each arm records per-batch latency and per-image normalized XYXY, confidence and class rows in `metrics.json`.

The default screen uses 15 single-image batches. Each passing candidate gets a fresh confirmation with up to 60 batches of four images. Confirmation can end early when the coefficient of variation over the latest six batch latencies is at most 0.08. Only confirmed candidates can become parents. Setting `--confirm-repeats 0` records screening results without promoting them.
