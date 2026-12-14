"""Pure-Python statistical tests (incomplete beta, Student-t, TOST, non-inferiority)."""

import math
from typing import Iterable

from .validation import number, require


_FPMIN = 1e-300
_EPS = 3e-14
_MAXIT = 500


def _validate_positive(name: str, value: float) -> float:
    val = number(value, name)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def _validate_diffs(diffs: Iterable[float]) -> list[float]:
    require(not isinstance(diffs, (str, bytes, dict)), "Expected paired differences")
    xs = [number(x, "diff") for x in diffs]
    if len(xs) < 2:
        raise ValueError(f"Expected at least 2 paired differences, got {len(xs)}")
    if any(not math.isfinite(x) for x in xs):
        raise ValueError("Paired differences must all be finite")
    return xs


def _sample_stats(xs: list[float]) -> tuple[int, float, float, float]:
    n = len(xs)
    if min(xs) == max(xs):
        # Even fsum([0.1] * 3) / 3 can differ by one ulp from every observation.
        return n, xs[0], 0.0, 0.0
    mean = math.fsum(xs) / n
    ss = math.fsum((x - mean) ** 2 for x in xs)
    sd = math.sqrt(ss / (n - 1))
    se = sd / math.sqrt(n)
    require(all(math.isfinite(x) for x in (mean, sd, se)), "Sample statistics overflow")
    require(se > 0, "Sample variance underflow")
    return n, mean, sd, se


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction for regularized incomplete beta I_x(a, b)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            return h
    return h


def _betainc_pair(a: float, b: float, x: float, one_minus_x: float) -> float:
    """Compute regularized incomplete beta I_x(a, b) with explicit (1 - x) for precision."""
    if x <= 0.0:
        return 0.0
    if one_minus_x <= 0.0 or x >= 1.0:
        return 1.0
    log_x = math.log1p(-one_minus_x) if x > 0.5 else math.log(x)
    log_1mx = math.log1p(-x) if one_minus_x > 0.5 else math.log(one_minus_x)
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * log_x
        + b * log_1mx
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, one_minus_x) / b


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for a, b > 0 and 0 <= x <= 1."""
    a = _validate_positive("a", a)
    b = _validate_positive("b", b)
    xf = float(x)
    if math.isnan(xf) or xf < 0.0 or xf > 1.0:
        raise ValueError(f"x must be in [0, 1], got {x!r}")
    return _betainc_pair(a, b, xf, 1.0 - xf)


def t_cdf(t: float, df: float) -> float:
    """Student-t cumulative distribution function P(T <= t) for degrees of freedom df."""
    nu = _validate_positive("df", df)
    tf = float(t)
    if math.isnan(tf):
        return math.nan
    if tf == 0.0:
        return 0.5
    if math.isinf(tf):
        return 1.0 if tf > 0.0 else 0.0

    t2 = tf * tf
    if math.isinf(t2):
        return 1.0 if tf > 0.0 else 0.0
    denom = nu + t2
    x = nu / denom
    one_minus_x = t2 / denom
    ib = _betainc_pair(0.5 * nu, 0.5, x, one_minus_x)
    tail = max(0.0, min(0.5, 0.5 * ib))
    return 1.0 - tail if tf > 0.0 else tail


def t_ppf(p: float, df: float) -> float:
    """Inverse Student-t CDF (quantile function) for 0 < p < 1 and df > 0."""
    nu = _validate_positive("df", df)
    pf = float(p)
    if math.isnan(pf) or pf < 0.0 or pf > 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    if pf == 0.0:
        return -math.inf
    if pf == 1.0:
        return math.inf
    if pf == 0.5:
        return 0.0
    if pf < 0.5:
        return -t_ppf(1.0 - pf, nu)

    lo = 0.0
    hi = 1.0
    while t_cdf(hi, nu) < pf:
        lo = hi
        hi *= 2.0
        if hi > 1e150:
            break

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        cdf_mid = t_cdf(mid, nu)
        if cdf_mid == pf:
            return mid
        if cdf_mid < pf:
            lo = mid
        else:
            hi = mid
        if abs(hi - lo) <= 1e-15 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def paired_ttest(diffs: Iterable[float]) -> dict[str, float | int | str | None]:
    """Two-sided paired t-test on paired differences (cand - ref)."""
    xs = _validate_diffs(diffs)
    n, mean, sd, se = _sample_stats(xs)
    df = n - 1
    reason = None
    if se == 0.0:
        # The t ratio is undefined. Preserve the existing limiting p-value convention.
        t_stat = None
        reason = "zero_variance"
        p_val = 1.0 if mean == 0.0 else 0.0
    else:
        t_stat = mean / se
        p_val = max(0.0, min(1.0, 2.0 * (1.0 - t_cdf(abs(t_stat), df))))
        if not math.isfinite(t_stat):
            t_stat = None
            reason = "ratio_overflow"
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "t": t_stat,
        "t_reason": reason,
        "p_value": p_val,
    }


def tost(
    diffs: Iterable[float],
    delta: float,
    alpha: float = 0.05,
    higher_is_better: bool | None = None,
) -> dict[str, float | str]:
    """Two one-sided tests (TOST) for equivalence within (-delta, +delta)."""
    xs = _validate_diffs(diffs)
    delta_f = _validate_positive("delta", delta)
    require(higher_is_better is None or type(higher_is_better) is bool, "Invalid direction")
    alpha_f = number(alpha, "alpha")
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha!r}")

    n, mean, sd, se = _sample_stats(xs)
    df = n - 1
    if se == 0.0:
        p_lower = 0.0 if mean > -delta_f else 1.0
        p_upper = 0.0 if mean < delta_f else 1.0
        ci_low = mean
        ci_high = mean
    else:
        t_lower = (mean + delta_f) / se
        t_upper = (mean - delta_f) / se
        p_lower = max(0.0, min(1.0, 1.0 - t_cdf(t_lower, df)))
        p_upper = max(0.0, min(1.0, t_cdf(t_upper, df)))
        t_crit = t_ppf(1.0 - alpha_f, df)
        ci_low = mean - t_crit * se
        ci_high = mean + t_crit * se

    require(math.isfinite(ci_low) and math.isfinite(ci_high), "TOST interval overflow")
    if p_lower < alpha_f and p_upper < alpha_f:
        verdict = "equivalent"
    else:
        ttest = paired_ttest(xs)
        if ttest["p_value"] < alpha_f:
            if (higher_is_better is True and mean > 0.0) or (
                higher_is_better is False and mean < 0.0
            ):
                verdict = "suspicious"
            else:
                verdict = "different"
        else:
            verdict = "inconclusive"

    return {
        "verdict": verdict,
        "mean": mean,
        "sd": sd,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "delta": delta_f,
    }


def paired_noninferiority_ci95(
    diffs: Iterable[float],
    delta_pp: float,
    higher_is_better: bool = True,
) -> dict[str, float | int | bool | str]:
    """One-sided 95% paired CI non-inferiority test against degradation margin delta_pp."""
    xs = _validate_diffs(diffs)
    require(type(higher_is_better) is bool, "Invalid direction")
    margin = number(delta_pp, "delta_pp")
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(f"delta_pp must be finite and >= 0, got {delta_pp!r}")

    n, mean, sd, se = _sample_stats(xs)
    df = n - 1
    t_crit = t_ppf(0.95, df)

    if higher_is_better:
        ci_bound = mean - t_crit * se
        passed = ci_bound >= -margin
        if se == 0.0:
            p_value = 0.0 if mean >= -margin else 1.0
        else:
            p_value = max(0.0, min(1.0, 1.0 - t_cdf((mean + margin) / se, df)))
        bound_type = "lower"
    else:
        ci_bound = mean + t_crit * se
        passed = ci_bound <= margin
        if se == 0.0:
            p_value = 0.0 if mean <= margin else 1.0
        else:
            p_value = max(0.0, min(1.0, t_cdf((mean - margin) / se, df)))
        bound_type = "upper"

    require(math.isfinite(ci_bound), "Confidence bound overflow")
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "delta_pp": margin,
        "higher_is_better": bool(higher_is_better),
        "bound_type": bound_type,
        "ci_bound": ci_bound,
        "p_value": p_value,
        "passed": bool(passed),
    }
