"""CPU-only checks of multi-file projections using pinned subprocess doubles."""

import json
import os
import py_compile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_kernel_loop_verifier import DEVICE, PRIVATE, TASKS, put, sha, write_trial

from agent_framework.pilots.kernel_loop import bundle_judge, verifier
from agent_framework.pilots.kernel_loop.materialize import bundle_sha256

COMMON = """
import hashlib, json, os, subprocess, sys
from pathlib import Path
assert sys.flags.isolated and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert "PILOT_PARENT_MARKER" not in os.environ
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
mode = read(Path("bin/requests.json")).get("mode")
roles = ("b1", "c", "b2")
"""

# The first double checks projection layout, including the unchanged source root.
# It deliberately accepts differing loaded hashes so the adapter must check them.
EXTRACT = (
    COMMON
    + """
label, *tasks, device = sys.argv[1:]
base = Path("build-" + label)
proof = Path("proof-" + label)
meta = read(base / "build.json")
name = meta["file"]
assert "files" not in meta
assert digest(Path("../../vllm") / name) == meta["base_sha256"]
assert digest(base / "edited.py") == meta["source_sha256"]
assert digest(base / "module.pyc") == meta["compiled_sha256"]
assert digest(base / "candidate.patch") == meta["patch_sha256"]
assert digest(Path(label + ".json")) == meta["response_sha256"]
assert not (base / "edited.py").stat().st_mode & 0o222
assert not Path("unrelated").exists()
plan = dict(base_sha256=meta["base_sha256"], candidate_sha256=meta["source_sha256"],
            gpu_uuid=device, judge_sha256=digest(Path("judge.py")), workload_sha256="d" * 64)
(proof / "plan.json").write_text(json.dumps(plan))
for role, task in zip(roles, tasks):
    path = Path("scratch") / task
    assert (path / "lease").is_file() and Path(task + ".control").is_file()
    loaded = read(path / "modules-fixture.json")[name]
    record = dict(source_sha256=meta["source_sha256" if role=="c" else "base_sha256"],
                  loaded_sha256=loaded, run_id="run-" + task, gpu_uuid=device,
                  workload_sha256=plan["workload_sha256"], pid=tasks.index(task) + 100,
                  commit=meta["commit" if role=="c" else "base"],
                  raw_sha256={p.name:digest(p) for p in path.glob("*.json")})
    if mode == "changed_process" and name.endswith("b.py"):
        record["pid"] += 1
    (proof / (role + ".json")).write_text(json.dumps(record))
paths = [proof / (key + ".json") for key in ("plan", *roles)]
check = subprocess.run([sys.executable, "-I", "-B", "-S", "judge.py", *paths],
                       stdout=subprocess.PIPE)
(proof / "verdict.json").write_bytes(check.stdout)
sys.exit(check.returncode)
"""
)

JUDGE = (
    COMMON
    + """
paths = {Path(arg).stem: Path(arg) for arg in sys.argv[1:]}
plan = read(paths["plan"])
runs = {r:dict(tps=18 if r=="c" else 9, spread=2/3, ttft_p95_ms=40,
               tpot_p95_ms=5, requests=4, tokens=12,
               loaded_sha256=read(paths[r])["loaded_sha256"]) for r in roles}
reject = mode == "reject"
result = dict(status="REJECT" if reject else "PASS", formal=False, acceptance_eligible=False,
              judge_sha256=digest(Path("judge.py")), holdout_match=True, mismatched_requests=0,
              speedup=2, threshold=1.02, baseline_tps=9, candidate_tps=18,
              baseline_drift=0, baseline_spread=2/3, runs=runs,
              reasons=["noise-adjusted threshold"] if reject else [],
              evidence_sha256={k:digest(p) for k,p in paths.items()})
if "bundle" in plan:
    if mode == "changed_score":
        result["speedup"] = 3
    if mode == "changed_loaded":
        runs["b2"]["loaded_sha256"] = "0"*64
print(json.dumps(result))
sys.exit(int(reject))
"""
)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha(path.read_bytes())


class BundleJudgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Path(tmp.name).resolve()
        self.source = project / "vllm"
        self.root = project / "artifacts" / "site"
        self.build = self.root / "build-test"
        self.proof = self.root / "proof-test"
        self.build.mkdir(parents=True)
        (self.root / "bin").mkdir()
        (self.root / "unrelated").write_text(PRIVATE)
        (self.root / "extract.py").write_text(EXTRACT)
        (self.root / "judge.py").write_text(JUDGE)
        pins = patch.multiple(
            verifier, EXTRACT_SHA256=sha(EXTRACT.encode()), JUDGE_SHA256=sha(JUDGE.encode())
        )
        pins.start()
        self.addCleanup(pins.stop)
        for name in ("requests", "reference", "queue-plan", "holdout"):
            put(self.root / "bin" / (name + ".json"), {})
        for index, (role, task) in enumerate(TASKS.items(), 1):
            start = index * 10_000_000_000
            directory = write_trial(self.root, task, start, 2 if role == "c" else 1)
            put(
                directory / "clean",
                {"code": 0, "start": 14, "post": 14, "time_ns": start + 9_000_000_000},
            )
            (directory / "lease").write_text(str(start - 1))
            (self.root / (task + ".control")).write_text(
                f"{DEVICE[:12]} acquired MiB 14\n{DEVICE[:12]} released\n"
            )

    def prepare(self, *, count=2, mode=None):
        rows, changes = [], []
        put(self.root / "bin/requests.json", {"mode": mode})
        for index, suffix in enumerate("abc"[:count]):
            name = f"vllm/v1/worker/{suffix}.py"
            original = self.source / name
            edited = self.build / "edited" / name
            pyc = self.build / "compiled" / (name + "c")
            for path in (original, edited, pyc):
                path.parent.mkdir(parents=True, exist_ok=True)
            old, new = f"return {index}", f"return {index + 1}"
            original.write_text(f"def {suffix}():\n    {old}\n")
            edited.write_text(original.read_text().replace(old, new))
            py_compile.compile(
                str(edited),
                cfile=str(pyc),
                doraise=True,
                invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
            )
            rows.append(
                {
                    "file": name,
                    "base_sha256": digest(original),
                    "source_sha256": digest(edited),
                    "compiled_sha256": digest(pyc),
                }
            )
            changes.append({"file": name, "edits": [{"old": old, "new": new}]})
        decision = {
            "action": "edit",
            "diagnosis": "example",
            "rationale": "fixture",
            "changes": changes,
        }
        put(self.root / "test.json", {"text": json.dumps(decision)})
        (self.build / "candidate.patch").write_text("entire synthetic diff")
        meta = {
            "base": "a" * 40,
            "commit": "b" * 40,
            "files": rows,
            "patch_sha256": digest(self.build / "candidate.patch"),
            "response_sha256": digest(self.root / "test.json"),
        }
        for key in ("base_sha256", "source_sha256", "compiled_sha256"):
            meta[key] = bundle_sha256(rows, key)
        put(self.build / "build.json", meta)
        for role, task in TASKS.items():
            key = "source_sha256" if role == "c" else "base_sha256"
            put(
                self.root / "scratch" / task / "modules-fixture.json",
                {r["file"]: r[key] for r in rows},
            )
        return meta

    def verify(self, expected):
        with patch.dict(os.environ, PILOT_PARENT_MARKER=PRIVATE):
            report = verifier.verify(self.root, "test", *TASKS.values(), DEVICE)
        self.assertFalse(list(self.root.parent.glob(".bundle-*")))
        self.assertNotIn(PRIVATE, json.dumps(report))
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertFalse(report["formal"] or report["acceptance_eligible"])
        self.assertEqual(report["status"], expected, report)
        self.assertEqual(report["passed"], expected == "PASS")
        if expected == "INVALID":
            self.assertNotIn("runs", report)
        return report

    def test_every_member_is_bound_and_aggregate_replays(self):
        meta = self.prepare(count=3)
        self.assertEqual(self.verify("PASS")["candidate_tps"], 18)
        plan = read(self.proof / "plan.json")
        self.assertEqual(plan["bundle"]["tasks"], list(TASKS.values()))
        self.assertEqual(plan["candidate_sha256"], meta["source_sha256"])
        for role in TASKS:
            key = "source_sha256" if role == "c" else "base_sha256"
            record = read(self.proof / (role + ".json"))
            self.assertEqual(record["loaded_sha256"], meta[key])
            self.assertEqual(record["source_sha256"], meta[key])
            for i, row in enumerate(meta["files"]):
                directory = self.proof / "members" / str(i)
                self.assertEqual(read(directory / (role + ".json"))["loaded_sha256"], row[key])
                self.assertEqual(
                    plan["bundle"]["members"][i],
                    dict(row, verdict_sha256=digest(directory / "verdict.json")),
                )
        self.assertIsNone(bundle_judge.check_saved(self.root, "test"))
        self.assertEqual(self.verify("INVALID")["reasons"], ["proof_already_exists"])

    def test_consistent_rejection_is_not_lost(self):
        self.prepare(mode="reject")
        report = self.verify("REJECT")
        self.assertEqual(report["reasons"], ["insufficient_speedup"])
        self.assertEqual(report["candidate_tps"], 18)
        bundle_judge.check_saved(self.root, "test")

    def test_missing_second_module(self):
        meta = self.prepare()
        path = self.root / "scratch/Candidate/modules-fixture.json"
        table = read(path)
        del table[meta["files"][1]["file"]]
        put(path, table)
        self.verify("INVALID")

    def test_rollback_loaded_the_candidate(self):
        row = self.prepare()["files"][1]
        path = self.root / "scratch/Last/modules-fixture.json"
        table = read(path)
        table[row["file"]] = row["source_sha256"]
        put(path, table)
        self.verify("INVALID")

    def test_matched_metrics_do_not_excuse_different_processes(self):
        self.prepare(mode="changed_process")
        self.verify("INVALID")

    def test_aggregate_judge_must_reproduce_member_scores(self):
        self.prepare(mode="changed_score")
        self.verify("INVALID")

    def test_aggregate_judge_must_reproduce_all_loaded_hashes(self):
        self.prepare(mode="changed_loaded")
        self.verify("INVALID")

    def test_response_must_reproduce_both_edits_even_when_hashes_match(self):
        meta = self.prepare()
        response = self.root / "test.json"
        decision = json.loads(read(response)["text"])
        decision["changes"][1]["edits"][0]["new"] = "return 404"
        put(response, {"text": json.dumps(decision)})
        meta["response_sha256"] = digest(response)
        put(self.build / "build.json", meta)
        self.verify("INVALID")

    def test_duplicate_module_fields(self):
        self.prepare()
        (self.root / "scratch/First/modules-fixture.json").write_text('{"bad":0,"bad":1}')
        self.assertEqual(self.verify("INVALID")["reasons"], ["duplicate_fields"])

    def test_lease_must_be_released_in_order(self):
        self.prepare()
        (self.root / "First.control").write_text(
            f"{DEVICE[:12]} released\n{DEVICE[:12]} acquired MiB 14\n"
        )
        self.verify("INVALID")

    def test_archived_proof_requires_members_raw_trial_and_untouched_build(self):
        meta = self.prepare()
        self.verify("PASS")
        for path in (
            self.proof / "verdict.json",
            self.proof / "members/1/verdict.json",
            self.proof / "members/1/c.json",
            self.proof / "b1.json",
            self.root / "scratch/First/modules-fixture.json",
            self.root / "scratch/Last/lease",
            self.root / "bin/queue-plan.json",
            self.build / "compiled" / (meta["files"][1]["file"] + "c"),
        ):
            with self.subTest(name=path.name):
                hidden = path.rename(path.with_suffix(".hidden"))
                try:
                    path.write_bytes(hidden.read_bytes() + b" ")
                    if path.name == "verdict.json" and path.parent == self.proof:
                        changed = read(path)
                        changed["runs"]["c"]["loaded_sha256"] = "0" * 64
                        put(path, changed)
                    with self.assertRaises(ValueError):
                        bundle_judge.check_saved(self.root, "test")
                finally:
                    hidden.replace(path)
        bundle_judge.check_saved(self.root, "test")


if __name__ == "__main__":
    unittest.main()
