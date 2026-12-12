"""Pure-Python numerical equivalence and statistical verification package."""

from .adapter import Adapter, Objects
from .recording import record
from .steps import calibrate, compare, loo, selftest
from .stats import paired_noninferiority_ci95, paired_ttest, t_cdf, t_ppf, tost
from .trajectory import traj_compare, traj_freeze, traj_loo

__all__ = [
    "Adapter",
    "Objects",
    "record",
    "calibrate",
    "loo",
    "compare",
    "selftest",
    "paired_noninferiority_ci95",
    "paired_ttest",
    "t_cdf",
    "t_ppf",
    "tost",
    "traj_compare",
    "traj_freeze",
    "traj_loo",
]
