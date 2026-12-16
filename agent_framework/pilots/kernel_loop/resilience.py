"""Bounded retries and atomic progress snapshots for the director."""

import json
import math
import os
import tempfile
import time
from pathlib import Path


SEALED_TERMINATIONS = ("budget", "director", "stagnation", "time_budget")


def call_limit(budget, layer_count, director_attempts=1):
    """Four optimizer calls per node, plus director consultations and layer transitions."""
    if type(director_attempts) is not int or director_attempts < 1:
        raise ValueError("invalid director attempt limit")
    return 4 * budget + director_attempts * (budget + layer_count)


def opening_epoch(summary, events):
    """Reconcile the summary with the original previous_epoch-only resume event."""
    starts = [summary["start_epoch"]] if "start_epoch" in summary else []
    requested = resumed = False
    for row in events:
        if row["event"] == "director.request":
            requested = True
        if row["event"] != "director.resumed":
            continue
        if requested or resumed:
            raise ValueError("unexpected resume event")
        resumed = True
        if "previous_epoch" in row:
            previous = row["previous_epoch"]
            if type(previous) is not int or previous < 0:
                raise ValueError("invalid previous_epoch")
            starts.append(previous + 1)
        if "start_epoch" in row or "previous_epoch" not in row:
            starts.append(row.get("start_epoch"))
    if not starts:
        return 1
    if not all(type(n) is int and n > 0 and n == starts[0] for n in starts):
        raise ValueError("inconsistent start_epoch")
    return starts[0]


def consult_with_retry(
    fn,
    *,
    retries=0,
    backoff_s=2.0,
    max_backoff_s=30.0,
    sleep=time.sleep,
    on_retry=None,
    transient_errors=(),
):
    """Retry only explicitly supplied transient exceptions, starting at attempt zero."""
    attempt = 0
    while True:
        try:
            return fn()
        except transient_errors as exc:
            if attempt >= retries:
                raise
            delay_s = min(max_backoff_s, backoff_s * (2 ** attempt))
            if on_retry is not None:
                on_retry(attempt, exc, delay_s)
            sleep(delay_s)
            attempt += 1


class StagnationTracker:
    """Count consecutive epochs without a new PASS."""

    def __init__(self, max_stagnant_epochs: int = 0, *, initial=0):
        self._limit = max_stagnant_epochs
        self._stagnant_epochs = initial

    @property
    def stagnant_epochs(self) -> int:
        return self._stagnant_epochs

    @property
    def should_stop(self) -> bool:
        return self._limit > 0 and self._stagnant_epochs >= self._limit

    def record_epoch(self, passed_count: int) -> bool:
        if self._limit <= 0:
            return False
        if passed_count > 0:
            self._stagnant_epochs = 0
        else:
            self._stagnant_epochs += 1
        return self.should_stop


def _validate(data):
    fields = {
        "version", "updated_at_ns", "epoch", "stage", "used", "budget",
        "parent_ids", "termination",
    }
    if isinstance(data, dict) and data.get("version") == 2:
        fields.update(("time_budget", "stagnant_epochs"))
        streak = data.get("stagnant_epochs")
        if type(streak) is not int or streak < 0:
            raise ValueError("invalid checkpoint stagnation")
        timer = data.get("time_budget")
        if timer is not None and not (
            type(timer) is dict
            and timer.keys() == {"target_s", "grace_s", "elapsed_s", "avg_trial_s"}
            and type(timer["target_s"]) is int and timer["target_s"] > 0
            and type(timer["grace_s"]) is int and timer["grace_s"] >= 0
            and all(type(timer[k]) in (int, float) and math.isfinite(timer[k])
                    for k in ("elapsed_s", "avg_trial_s"))
            and timer["elapsed_s"] >= 0 and timer["avg_trial_s"] > 0
        ):
            raise ValueError("invalid checkpoint time budget")
    if not isinstance(data, dict) or data.keys() != fields:
        raise ValueError("invalid checkpoint fields")
    for key in ("version", "updated_at_ns", "epoch", "used", "budget"):
        if type(data[key]) is not int or data[key] < 0:
            raise ValueError(f"invalid checkpoint {key}")
    if data["version"] not in (1, 2):
        raise ValueError("unsupported checkpoint version")
    if data["used"] > data["budget"]:
        raise ValueError("checkpoint exceeds budget")
    if data["stage"] is not None and not isinstance(data["stage"], str):
        raise ValueError("invalid checkpoint stage")
    ids = data["parent_ids"]
    if (
        not isinstance(ids, list)
        or not all(isinstance(key, str) for key in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError("invalid checkpoint parent_ids")
    if data["termination"] not in (None, "director_failed", "operator", *SEALED_TERMINATIONS):
        raise ValueError("invalid checkpoint termination")
    return data


def save_checkpoint(dest, *, epoch, stage, used, budget, parents, termination=None,
                    time_budget=None, stagnant_epochs=0):
    """Publish a complete snapshot, leaving the previous one intact on failure."""
    progress = {}
    if time_budget is not None or stagnant_epochs:
        progress = dict(time_budget=time_budget, stagnant_epochs=stagnant_epochs)
    data = _validate(
        dict(
            version=2 if progress else 1,
            **progress,
            updated_at_ns=time.time_ns(),
            epoch=epoch,
            stage=stage,
            used=used,
            budget=budget,
            parent_ids=sorted(parents.keys()),
            termination=termination,
        )
    )
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=dest, prefix=".checkpoint-", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, sort_keys=True)
            stream.close()
            os.replace(temp, Path(dest) / "checkpoint.json")
        finally:
            temp.unlink(missing_ok=True)


def load_checkpoint(dest):
    """Return a validated checkpoint, or None before the first save."""
    try:
        with (Path(dest) / "checkpoint.json").open(encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError:
        return None
    return _validate(data)


def resume_plan(dest) -> dict | None:
    """Return the next epoch and available budget for an interrupted run."""
    ckpt = load_checkpoint(dest)
    if ckpt is None:
        return None
    if ckpt["termination"] not in (None, "director_failed", "operator"):
        raise ValueError("checkpoint already completed")
    if ckpt["used"] >= ckpt["budget"]:
        raise ValueError("checkpoint budget exhausted")
    return {
        "start_epoch": ckpt["epoch"] + 1,
        "remaining_budget": ckpt["budget"] - ckpt["used"],
        "stage": ckpt["stage"],
        "parent_ids": ckpt["parent_ids"],
        "previous_used": ckpt["used"],
        **{k: ckpt[k] for k in ("time_budget", "stagnant_epochs") if k in ckpt},
    }
