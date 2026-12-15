"""Inspect GRPO trial history and recommend actions for unhealthy runs."""

import argparse
import json
from collections import Counter
from pathlib import Path


def _rounds(work_dir):
    """Join the two artifacts by round, allowing either to be absent."""
    rows = {}
    journal = work_dir / "journal.jsonl"
    if journal.is_file():
        for idx, line in enumerate(journal.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                row = json.loads(line)
                rows[int(row.get("round", idx))] = row

    for path in (work_dir / "trajectories").glob("round_*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        idx = int(record.get("round", path.stem.removeprefix("round_")))
        verdict = record.get("verdict") or {}
        proposal = record.get("proposal") or {}
        row = rows.setdefault(idx, {})
        row.setdefault("status", record.get("status") or verdict.get("status"))
        row.setdefault("speedup", verdict.get("speedup", 0.0))
        if "promoted" in record:
            row.setdefault("promoted", record["promoted"])
        row["reasons"] = set(row.get("reasons", [])) | set(verdict.get("reasons", []))
        row["reasons"].update(record.get("reasons", []))
        row.update(proposal)
    return [rows[idx] for idx in sorted(rows)]


def inspect_grpo_run(work_dir: Path) -> dict:
    rows = _rounds(work_dir)
    counts = Counter(row["status"] for row in rows)
    total, invalids = len(rows), counts["INVALID"]
    best_speedup = promoted_speedup = 0.0
    stagnant_rounds = 0
    has_promotion_data = False
    for row in rows:
        # Older chained journals recorded a missed promotion only in the reasons.
        missed_parent = "no_gain_over_parent" in row.get("reasons", [])
        has_promotion_data |= "promoted" in row or "parent_best_speedup" in row or missed_parent
        stagnant_rounds += 1
        if row["status"] == "PASS":
            speedup = row.get("speedup", 0.0)
            best_speedup = max(best_speedup, speedup)
            if row.get("promoted", not missed_parent and speedup > promoted_speedup):
                promoted_speedup = speedup
                stagnant_rounds = 0
    names = Counter(row["name"] for row in rows if row.get("name"))
    edits = Counter(
        (row["target_file"], json.dumps(row["edits"], sort_keys=True))
        for row in rows if row.get("target_file") and row.get("edits") is not None
    )
    alerts = []
    actions = []

    def flag(code, severity, detail, action):
        alerts.append(dict(code=code, severity=severity, detail=detail))
        actions.append(action)

    if any(n >= 2 for n in names.values()) or any(n >= 2 for n in edits.values()):
        flag("REPEATED_PROPOSAL", "WARN", "A proposal name or edit was repeated.",
             "Compare previous proposals and try a different optimization.")
    if stagnant_rounds >= 3:
        flag("STAGNATION", "WARN", f"No promotion in the last {stagnant_rounds} rounds.",
             "Review recent verdicts and gains over the current best.")
    if invalids >= 2 and invalids * 2 >= total:
        flag("HIGH_INVALID_RATE", "ALERT", f"{invalids} of {total} rounds were invalid.",
             "Check trial errors and baseline stability before continuing.")

    for reason, code, action in (
        ("grad_mismatch", "GRAD_DRIFT", "Compare candidate and baseline gradients."),
        ("memory_regression", "MEMORY_REGRESSION", "Profile peak allocations in the edited code."),
        ("loss_mismatch", "LOSS_DRIFT", "Check loss calculations and numerical precision."),
    ):
        affected = sum(reason in row.get("reasons", []) for row in rows)
        if affected:
            flag(code, "WARN", f"{affected} rounds reported {reason}.", action)

    critical = any(alert["severity"] == "ALERT" for alert in alerts)
    status = "ALERT" if critical else "WARN" if alerts else "HEALTHY"
    report = dict(run=work_dir.name, status=status, rounds=total, passes=counts["PASS"],
                  rejects=counts["REJECT"], invalids=invalids, best_speedup=best_speedup,
                  alerts=alerts, recommended_actions=actions)
    # Preserve the original report shape for runs without promotion metadata.
    if has_promotion_data:
        report.update(promoted_speedup=promoted_speedup, observed_best_speedup=best_speedup,
                      stagnant_rounds=stagnant_rounds)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = inspect_grpo_run(args.work_dir)
    if args.json:
        print(json.dumps(report, allow_nan=False))
        return
    print(f"{report['run']}: {report['status']} ({report['passes']}/{report['rounds']} passed)")
    for alert, action in zip(report["alerts"], report["recommended_actions"]):
        print(f"[{alert['severity']}] {alert['code']}: {alert['detail']} {action}")


if __name__ == "__main__":
    main()
