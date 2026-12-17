"""Wall-clock pacing and round limits for the council and optimization pilots."""

import math
import re
import time
from collections import deque
from statistics import fmean

_NUMBER = r"[0-9]+(?:\.[0-9]+)?"
_DURATION = re.compile(rf"(?:({_NUMBER})h)?(?:({_NUMBER})m)?(?:({_NUMBER})s)?")


def parse_duration_s(spec: str | int | float) -> int | None:
    """Parse seconds or ordered h/m/s components, rounding once to whole seconds."""
    if isinstance(spec, str):
        value = spec.strip()
        if value.lower() == "unlimited":
            return None
        if re.fullmatch(_NUMBER, value):
            seconds = float(value)
        elif match := _DURATION.fullmatch(value):
            hours, minutes, seconds = (float(n or 0) for n in match.groups())
            seconds += hours * 3600 + minutes * 60
        else:
            raise ValueError("expected seconds or a duration such as 1h30m")
    elif type(spec) in (int, float):
        seconds = spec
    else:
        raise ValueError("invalid duration")
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("duration must be positive and finite")
    return max(1, round(seconds))


def parse_round_limit(value):
    """Keep an explicit unlimited CLI choice distinct from an omitted argument."""
    if value.strip().lower() == "unlimited":
        return "unlimited"
    rounds = int(value)
    if rounds < 1:
        raise ValueError("expected positive max_rounds")
    return rounds


def loop_budget(duration_s=None, max_rounds=None, unlimited=False):
    """Resolve each cap independently. Only an omitted budget defaults to six rounds."""
    if type(unlimited) is not bool:
        raise ValueError("expected a boolean unlimited option")
    if unlimited:
        return None, None, True
    if duration_s is None and max_rounds is None:
        return None, 6, False
    if duration_s is not None:
        duration_s = parse_duration_s(duration_s)
    if isinstance(max_rounds, str) and max_rounds.strip().lower() == "unlimited":
        max_rounds = None
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 1):
        raise ValueError("expected positive max_rounds")
    return duration_s, max_rounds, duration_s is None and max_rounds is None


class TimeBudgetController:
    """Stop admitting work at the target. Grace never cancels an in-flight trial."""

    def __init__(
        self, target_s: int, *, grace_s: int | None = None, devices: int = 1,
        initial_trial_s: float = 120.0, clock=time.monotonic, elapsed_s: float = 0.0,
    ):
        if type(target_s) is not int or target_s <= 0:
            raise ValueError("invalid target duration")
        if type(devices) is not int or devices <= 0:
            raise ValueError("invalid device count")
        if grace_s is None:
            grace_s = min(600, max(60, int(target_s * 0.10)))
        if type(grace_s) is not int:
            raise ValueError("invalid grace duration")
        if not math.isfinite(initial_trial_s) or initial_trial_s <= 0:
            raise ValueError("invalid initial trial duration")
        self.target_s = target_s
        self.grace_s = max(0, grace_s)
        self.devices = devices
        self._initial = float(initial_trial_s)
        self._trials = deque(maxlen=16)
        self._clock = clock
        if not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("invalid elapsed duration")
        self._start = clock() - elapsed_s
        self._paused_s = 0.0

    def add_paused_time(self, seconds: float):
        if type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0:
            self._start += seconds
            self._paused_s += seconds

    def record_trial(self, duration_s: float):
        if type(duration_s) in (int, float) and duration_s > 0 and math.isfinite(duration_s):
            self._trials.append(duration_s)

    def elapsed_s(self) -> float:
        return max(0.0, self._clock() - self._start)

    def remaining_s(self) -> float:
        return max(0.0, self.target_s - self.elapsed_s())

    def overtime_s(self) -> float:
        return max(0.0, self.elapsed_s() - self.target_s)

    def avg_trial_s(self) -> float:
        return fmean(self._trials) if self._trials else self._initial

    def _phase(self, elapsed):
        if elapsed >= self.target_s * 0.90 or self.target_s - elapsed < 1.25 * self.avg_trial_s():
            return "wrap_up"
        return "exploit" if elapsed >= self.target_s * 0.65 else "explore"

    def phase(self) -> str:
        return self._phase(self.elapsed_s())

    def _estimate(self, remaining):
        return int(remaining * self.devices / self.avg_trial_s())

    def estimated_remaining_trials(self) -> int:
        return self._estimate(self.remaining_s())

    def recommended_wave_slots(self, max_slots: int, hard_remaining: int) -> int:
        """Keep a final trial possible before expiry, with no queue in wrap-up."""
        elapsed = self.elapsed_s()
        if elapsed >= self.target_s:
            return 0
        estimate = self._estimate(self.target_s - elapsed)
        if self._phase(elapsed) == "wrap_up":
            max_slots = min(max_slots, self.devices)
        return max(0, min(max_slots, hard_remaining, max(1, estimate)))

    def should_stop_before_epoch(self) -> bool:
        return self.elapsed_s() >= self.target_s

    def should_stop_refill(self) -> bool:
        return self.remaining_s() <= max(0.0, self.avg_trial_s() * 0.5)

    def snapshot_dict(self) -> dict:
        # Use a single clock reading so a snapshot cannot straddle the deadline.
        elapsed = self.elapsed_s()
        remaining = max(0.0, self.target_s - elapsed)
        return dict(
            mode="persistent", target_s=self.target_s, elapsed_s=round(elapsed),
            remaining_s=round(remaining), progress_pct=min(100.0, 100 * elapsed / self.target_s),
            phase=self._phase(elapsed), avg_trial_s=self.avg_trial_s(),
            estimated_remaining_trials=self._estimate(remaining), grace_s=self.grace_s,
            **({"paused_s": round(self._paused_s, 1)} if self._paused_s else {}),
        )

    def scheduling(self) -> dict:
        return dict(duration_s=self.target_s, grace_s=self.grace_s, elapsed_s=round(self.elapsed_s()))
