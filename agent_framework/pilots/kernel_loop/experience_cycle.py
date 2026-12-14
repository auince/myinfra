"""Bounded, isolated MyInfra councils to evaluate role memory under one deployment.

This supervisor never chooses a model change or a parent. Seal the complete
cohort plan before the first request and report every tree, including failures.
"""

import argparse
import json
import os
import re
import threading
from contextlib import contextmanager
from pathlib import Path

from ..qwen3_loop.api_trace import enabled
from . import council, experience_report, learning, trace_archive
from .device_sampling import recording
from .dispatch import MAX_API, Site
from .layers import LAYERS
from .observe import event, save, sha
from .verifier import _load

# Two independent trees per exposure. A replay must have a preceding sealed source.
_ORDER = ("cold", "replayed", "disabled", "disabled", "replayed", "cold")


def schedule(prefix, budget, width, reserve):
    """One predeclared total quota. Unused credits are never transferred."""
    if not (
        type(prefix) is str
        and re.fullmatch("[A-Z][0-9]{1,3}", prefix)
        and type(budget) is int
        and 6 <= budget <= 60000
        and budget % len(_ORDER) == 0
        and type(width) is int
        and type(reserve) is int
        and 1 <= width < width + reserve <= MAX_API
    ):
        raise ValueError("invalid cohort limits")
    each = budget // len(_ORDER)
    return dict(
        version=1,
        budget=budget,
        max_api_calls=5 * budget + len(_ORDER) * len(LAYERS),
        width=width,
        reserve=reserve,
        trees=[
            dict(run=prefix + str(i), mode=mode, budget=each) for i, mode in enumerate(_ORDER, 1)
        ],
    )


@contextmanager
def _stop_bridge(root, dest):
    """Honor a supervisor STOP even if a council is already running."""
    done = threading.Event()

    def watch():
        while not done.is_set():
            if (root / "STOP").exists() and dest.is_dir() and not dest.is_symlink():
                try:
                    (dest / "STOP").touch(mode=0o600, exist_ok=False)
                except FileExistsError:
                    pass
                return
            done.wait(0.2)

    worker = threading.Thread(target=watch, daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()


def _validate_start(root, sites, config, vault, tasks):
    if (
        root.resolve() != root
        or vault.resolve() != vault
        or root.is_relative_to(vault)
        or vault.is_relative_to(root)
        or not enabled(config)
        or not sites
        or len({s.root for s in sites}) != len(sites)
        or len({s.device for s in sites}) != len(sites)
    ):
        raise ValueError("unsafe or untraced experience cycle")
    for site in sites:
        if (
            site.root.resolve(strict=True) != site.root
            or root.is_relative_to(site.root)
            or site.root.is_relative_to(root)
            or (site.root / "PAUSED.json").exists()
            or not re.fullmatch("[A-Z][0-9]{1,8}", site.observation)
        ):
            raise ValueError("unavailable site")
        # Labels are global to the site, even when the parent archive changes.
        prefixes = tuple("UC" + t["run"] for t in tasks)
        for entry in (site.root / "scratch").iterdir():
            if entry.name.startswith(prefixes) and any(
                re.fullmatch(p + "[0-9]{5}R1", entry.name) for p in prefixes
            ):
                raise ValueError("site already contains cohort trial IDs")
        for entry in site.root.iterdir():
            if entry.name.startswith(("build-", "checkout-")) and any(
                re.fullmatch("(?:build|checkout)-" + t["run"].lower() + "[0-9]{5}r1", entry.name)
                for t in tasks
            ):
                raise ValueError("site already contains cohort build IDs")
    if (vault / "requests" / root.name).exists():
        raise ValueError("cohort archive name already in use")


def run(root, sites, config, vault, *, prefix, budget, width=16, reserve=8, nsys=None, max_files=1):
    spec = schedule(prefix, budget, width, reserve)
    _validate_start(root, sites, config, vault, spec["trees"])
    root.mkdir(mode=0o700)
    spec.update(max_files=max_files, nsys=nsys)
    save(root / "cohort-plan.json", spec)
    seal = sha(root / "cohort-plan.json")
    completed = []
    termination = "complete"
    for task in spec["trees"]:
        if (root / "STOP").exists() or any((s.root / "PAUSED.json").exists() for s in sites):
            termination = "operator_or_site_stop"
            break
        if not enabled(config) or sha(root / "cohort-plan.json") != seal:
            raise ValueError("changed cohort configuration")
        mode = task["mode"]
        dest = root / task["run"]
        fresh = [Site(s.root, s.device, s.observation, "") for s in sites]
        event(root, "cohort.start", run=dest.name, mode=mode)
        try:
            with (
                _stop_bridge(root, dest),
                recording(fresh, root / (dest.name + "-gpu.csv")) as monitor,
            ):
                reason = council.run(
                    dest,
                    fresh,
                    config,
                    [],
                    width,
                    task["budget"],
                    memory=mode != "disabled",
                    cold_memory=mode == "cold",
                    reserve=reserve,
                    lookahead=min(width, MAX_API - width),
                    adaptive=True,
                    nsys=nsys,
                    low_water=True,
                    prefetch=True,
                    max_files=max_files,
                    attest=True,
                )
        finally:
            if dest.is_dir():
                trace_archive.archive(vault, [root], only_run=dest.name)
        receipt = dict(**task, reason=reason, hardware=monitor.summary())
        completed.append(receipt)
        event(root, "cohort.finished", **receipt)
        if reason not in ("budget", "director"):
            termination = reason
            break
        policy = _load(dest / "memory-policy.json")
        actual = (
            "disabled" if not policy["enabled"] else "replayed" if policy["recalled"] else "cold"
        )
        if actual != mode:
            termination = "missing_verified_history"
            break
    if sha(root / "cohort-plan.json") != seal:
        raise ValueError("changed cohort plan")
    archive = learning.report(root, sites)
    save(root / "learning.json", archive)
    result = experience_report.report(archive)
    if termination != "complete" or {w["run"] for w in archive["waves"]} != {
        t["run"] for t in spec["trees"]
    }:
        result = {"observed_comparisons": 0, "withheld": "incomplete_cohort"}
    save(root / "experience.json", result)
    summary = dict(
        termination=termination,
        plan_sha256=seal,
        completed=completed,
        observed_comparisons=result["observed_comparisons"],
        formal=False,
    )
    save(root / "cohort-summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trace-archive", type=Path, required=True)
    parser.add_argument("--site", nargs=3, action="append", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument(
        "--budget", type=int, required=True, help="total proposal limit across all six trees"
    )
    parser.add_argument("--nsys")
    parser.add_argument("--max-files", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    sites = [Site(Path(p).resolve(), d, n, "") for p, d, n in args.site]
    result = run(
        args.dest.absolute(),
        sites,
        args.config,
        args.trace_archive.absolute(),
        prefix=args.prefix,
        budget=args.budget,
        nsys=args.nsys,
        max_files=args.max_files,
    )
    print(json.dumps(result, sort_keys=True))
    if result["termination"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
