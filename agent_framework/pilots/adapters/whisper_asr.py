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
        return replace(self, stage=2, num_clips=self.confirm_num_clips or self.num_clips)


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


def references(spec):
    refs = {}
    paths = set()
    for item in islice(records(spec.data), spec.num_clips):
        path = (spec.data.parent / item["path"]).resolve()
        ref = words(item["text"])
        if not path.is_file() or not ref or not item["id"]:
            raise ValueError("invalid clip")
        paths.add(path)
        refs[item["id"]] = ref
    if len(paths) != spec.num_clips or len(refs) != spec.num_clips:
        raise ValueError("incomplete unique clips")
    return refs


class WhisperAdapter(DriverAdapter):
    name = "whisper"
    driver = "whisper_driver"
    spec_type = WhisperWorkloadSpec
    default_targets = ("whisper/transcribe.py",)

    def summary_fields(self, spec):
        return dict(super().summary_fields(spec), skill="asr-whisper", primary_metric="rtf")

    def validate(self, spec, targets):
        super().validate(spec, targets)
        references(spec.confirmation())

    def extra_args(self, spec):
        return ["--num-clips", str(spec.num_clips)]

    def metrics(self, spec, row):
        refs = references(spec)
        durations = {}
        times = []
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
            times.append(number(clip["processing_time_s"], True))
        if refs:
            raise ValueError("incomplete clip coverage")
        return {
            "durations": durations,
            "unique_clips_verified": len(times),
            "rtf": sum(times) / sum(durations.values()),
            "p95_s": percentile(times),
            "wer": we / nw,
            "cer": ce / nc,
        }

    def compare(self, spec, a, c, b):
        if not a["durations"] == c["durations"] == b["durations"]:
            raise ValueError("audio changed")
        result = {k: v for k, v in c.items() if k != "durations"}
        reasons = []
        for key in ("rtf", "p95_s", "wer", "cer"):
            control = result["control_mean_" + key] = mean(a[key], b[key])
            if key in ("wer", "cer"):
                delta = result[key + "_delta"] = c[key] - control
                if delta > getattr(spec, "max_" + key + "_delta"):
                    reasons.append(key + "_regression")
        if c["p95_s"] > result["control_mean_p95_s"] * spec.max_p95_ratio:
            reasons.append("p95_regression")
        result["speedup"] = result["control_mean_rtf"] / c["rtf"]
        return result, reasons
