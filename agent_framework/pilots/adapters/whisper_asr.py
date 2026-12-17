"""Frozen corpus-level error counts computed outside the editable package."""

import re
from dataclasses import dataclass, replace
from itertools import islice

from ..eval_drivers.common import percentile, records
from .base import DriverAdapter, Workload, mean, number


@dataclass(frozen=True)
class WhisperWorkloadSpec(Workload):
    num_clips: int = 1
    confirm_num_clips: int | None = None
    max_wer_delta: float = 0.0
    max_cer_delta: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        number(self.max_wer_delta)
        number(self.max_cer_delta)
        if (
            type(self.num_clips) != int
            or self.num_clips < 1
            or (
                self.confirm_num_clips is not None
                and (type(self.confirm_num_clips) != int or self.confirm_num_clips < self.num_clips)
            )
        ):
            raise ValueError("invalid clip counts")

    def confirmation(self):
        limit = self.confirm_num_clips
        if limit is None:
            limit = sum(1 for _ in records(self.data))
        if limit < self.num_clips:
            raise ValueError("incomplete clip manifest")
        return replace(self, stage=2, num_clips=limit, confirm_num_clips=limit)


def words(text):
    return re.findall(r"\w+", text.casefold())


def distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        row = [i]
        for j, y in enumerate(hyp, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def _clips(spec):
    refs = {}
    paths = {}
    for item in islice(records(spec.data), spec.num_clips):
        path = spec.resource_file(item["path"])
        ref = words(item["text"])
        if not ref or not item["id"]:
            raise ValueError("invalid clip")
        stat = path.stat()
        paths[stat.st_dev, stat.st_ino] = path
        refs[item["id"]] = ref
    if len(paths) != spec.num_clips or len(refs) != spec.num_clips:
        raise ValueError("incomplete unique clips")
    return refs, tuple(paths.values())


def references(spec):
    return _clips(spec)[0]


class WhisperAdapter(DriverAdapter):
    name = "whisper"
    driver = "whisper_driver"
    spec_type = WhisperWorkloadSpec
    default_targets = ("whisper/transcribe.py",)

    rate = "rtf"
    unit = "s/audio s"
    direction = "lower_is_better"
    execution = dict(language="en", decoding="greedy", timing="transcription per clip",
                     long_clip_group="upper duration decile including ties")

    def coverage(self, spec):
        return dict(unique_clips=spec.num_clips)

    def quality_limits(self, spec):
        return dict(max_wer_delta=spec.max_wer_delta, max_cer_delta=spec.max_cer_delta,
                    max_p95_ratio=spec.max_p95_ratio, applies_to=["all", "long"])

    def summary_fields(self, spec):
        return dict(super().summary_fields(spec), primary_metric=self.rate)

    def validate(self, spec, targets):
        super().validate(spec, targets)
        self.readonly_inputs(spec.confirmation())

    def readonly_inputs(self, spec):
        if not spec.model.is_file() or not spec.data.is_file():
            raise ValueError("expected a checkpoint file and clip manifest file")
        _, files = _clips(spec)
        return (*super().readonly_inputs(spec), *files)

    def extra_args(self, spec):
        return ["--num-clips", str(spec.num_clips)]

    def metrics(self, spec, row):
        refs = references(spec)
        durations = {}
        times = {}
        we = ce = nw = nc = 0
        for clip in row["clips"]:
            key = clip["id"]
            if key not in refs:
                raise ValueError("unexpected or duplicate clip")
            ref = refs.pop(key)
            hyp = words(clip["text"])
            we += distance(ref, hyp)
            ce += distance("".join(ref), "".join(hyp))
            nw += len(ref)
            nc += len("".join(ref))
            durations[key] = number(clip["audio_duration_s"], True)
            times[key] = number(clip["processing_time_s"], True)
        if refs:
            raise ValueError("incomplete clip coverage")
        # Keep at least the longest clip, even in a small smoke test.
        cutoff = percentile(durations.values(), 90)
        longest = max(durations.values())
        long_times = [v for k, v in times.items() if durations[k] > cutoff or durations[k] == longest]
        return {
            "inputs": row["inputs"],
            "durations": durations,
            "unique_clips_verified": len(times),
            "rtf": sum(times.values()) / sum(durations.values()),
            "p95_s": percentile(times.values()),
            "long_p95_s": percentile(long_times),
            "long_clips": len(long_times),
            "wer": we / nw,
            "cer": ce / nc,
        }

    def compare(self, spec, a, c, b):
        result = {k: v for k, v in c.items() if k != "durations"}
        reasons, unstable = [], []
        for key in ("inputs", "durations"):
            if a[key] != b[key]:
                unstable.append(key)
            elif c[key] != a[key]:
                reasons.append(key + "_mismatch")
        for key in ("rtf", "p95_s", "long_p95_s", "wer", "cer"):
            control = result["control_mean_" + key] = mean(a[key], b[key])
            if key in ("wer", "cer"):
                bound = getattr(spec, "max_" + key + "_delta")
                delta = result[key + "_delta"] = c[key] - control
                if abs(a[key] - b[key]) > 2 * bound:
                    unstable.append(key)
                if delta > bound:
                    reasons.append(key + "_regression")
            elif key != "rtf":
                if abs(a[key] - b[key]) > control * spec.max_baseline_drift:
                    unstable.append(key)
                if c[key] > control * spec.max_p95_ratio and "p95_regression" not in reasons:
                    reasons.append("p95_regression")
        result["unstable_fields"] = unstable
        result["speedup"] = result["control_mean_rtf"] / c["rtf"]
        return result, reasons
