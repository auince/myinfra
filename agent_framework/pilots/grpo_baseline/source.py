"""TRL log adapter. No torch, TRL, GPU probes, monitor or storage imports."""

from datetime import datetime, timezone
import json
import time

from agent_framework.schemas import canonical_digest

from .config import integer, label, parse_json, require
from .provenance import bind_processes


def encode(doc):
    return json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def read_jsonl(raw):
    for line in raw.splitlines():
        row = parse_json(line)
        if "trl_log" in row:
            logs = row["trl_log"]
            require(isinstance(logs, dict), "expected TRL log object")
            require(row["kind"] in ("step", "eval"), "expected TRL update or evaluation")
            phase = "train" if row["kind"] == "step" else "eval"
            projected = trl_log(row["global_step"], logs, phase=phase)
            for key, value in projected.items():
                require(key not in row or (type(row[key]) is type(value) and row[key] == value),
                        f"conflicting TRL {key}")
            row.update(projected)
        yield row


def trl_log(global_step, logs, *, phase, **measurements):
    """Combine one unaveraged Trainer log with explicit instrumentation.

    Upstream cumulative num_tokens includes prompts and must never be used for
    the completion numerator. The capture keeps the original log as evidence.
    """
    integer(global_step, "global_step", 1)
    require(isinstance(logs, dict), "expected logs object")
    require(integer(logs.get("step", global_step), "step", 1) == global_step, "TRL step mismatch")
    require(phase in ("train", "eval"), "expected train or eval")
    fields = ("loss", "learning_rate") if phase == "train" else ("eval_loss",)
    require(not {"kind", "global_step", "trl_log", *fields} & measurements.keys(),
            "conflicting TRL measurement")
    return {"kind": "step" if phase == "train" else "eval", "global_step": global_step,
            "trl_log": logs, **{k: logs[k] for k in fields if k in logs}, **measurements}


class AttemptWriter:
    """Attach to a site trainer at job start, each update, eval and durable save."""

    def __init__(self, stream, plan, run_id, attempt_id, *, resumed_from=None, receipts=None):
        bind_processes(plan, run_id, attempt_id, receipts)
        self.stream = stream
        self._emit(kind="start", run_id=label(run_id, "run_id"),
                   attempt_id=label(attempt_id, "attempt_id"),
                   binding_sha256=canonical_digest(plan), resumed_from=resumed_from,
                   source_receipts=receipts)

    def _emit(self, **row):
        row["monotonic_ns"] = time.monotonic_ns()
        row["timestamp_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self.stream.write(encode(row) + b"\n")
        self.stream.flush()

    def on_log(self, global_step, logs, *, phase, **measurements):
        self._emit(**trl_log(global_step, logs, phase=phase, **measurements))

    def committed(self, global_step, start_ns, checkpoint_sha256, policy_version):
        self._emit(kind="save", global_step=global_step, start_ns=start_ns,
                   checkpoint_sha256=checkpoint_sha256, policy_version=policy_version)

    def finish(self, status, failure_reason=None):
        self._emit(kind="end", status=status, failure_reason=failure_reason)
