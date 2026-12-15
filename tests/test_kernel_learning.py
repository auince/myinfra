"""Offline learning reports over synthetic, already-rejudged trees."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures

from agent_framework.pilots.kernel_loop import council, learning, memory
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.library import digest, scope_key
from agent_framework.pilots.kernel_loop.memory import deliveries
from agent_framework.pilots.kernel_loop.observe import save, sha


class DirectorRetryLearning(unittest.TestCase):
    def test_recovered_council_counts_every_paid_attempt(self):
        fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        attempts = iter(("invalid", "transport", "success"))

        def complete(config, prompt, out):
            digest = sha256(prompt.encode()).hexdigest()
            save(out / "request.json", {"model": "test", "prompt_sha256": digest})
            if out.name == "director1":
                attempt = next(attempts)
                if attempt == "invalid":
                    save(out / "proposal.json", {"text": "[]"})
                    return "[]"
                if attempt == "transport":
                    save(out / "transport.json", {"billing": "unconfirmed"})
                    raise council.TransportError()
            return fixture.complete(config, prompt, out)

        self.enterContext(patch.object(learning, "catalog", return_value=fixture.index))
        with patch.object(council, "complete", side_effect=complete), redirect_stdout(StringIO()):
            result = council.run(
                fixture.path, [fixture.site], fixture.root / "cfg", [], 1, 1,
                director_validation_retries=1, director_retries=1, _sleep=lambda _: None,
            )
        self.assertEqual(result, "budget")
        report = learning.report(fixture.root, [fixture.site])
        self.assertEqual(report["excluded"], {})
        (wave,) = report["waves"]
        self.assertEqual(
            wave["api"], {"director_calls": 3, "optimizer_calls": 2, "unconfirmed_calls": 1}
        )
        (batch,) = report["strata"]
        self.assertEqual(batch["groups"]["cold"]["calls"], 5)
        self.assertEqual(batch["groups"]["cold"]["assigned"], 1)

        # The successful director's receipt cannot stand in for the failed validation.
        archived = fixture.path / "failed-director1-val1" / "role.json"
        role = json.loads(archived.read_bytes())
        archived.write_text(json.dumps(dict(role, request="director1-attempt3")))
        report = learning.report(fixture.root, [fixture.site])
        self.assertEqual(report["excluded"], {fixture.path.name: "unverified_exposure"})
        self.assertFalse(report["waves"])


class Learning(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.parent = root / "councils"
        self.parent.mkdir()
        self.site = Site(root / "artifacts" / "site", "PRIVATE_DEVICE", "F1", "UBF1")
        obs = self.site.root / "F1"
        obs.mkdir(parents=True)
        self.inputs = {"judge.py": "b" * 64}
        save(obs / "observation.json", {"inputs": self.inputs})
        self.file = "vllm/v1/worker/example.py"
        self.index = {self.file: "a" * 64}
        self.states = {}
        # The independent verifier and source catalog have their own fixture suites.
        self.enterContext(patch.object(learning, "catalog", return_value=self.index))
        self.read = self.enterContext(
            patch.object(
                learning,
                "read_council",
                side_effect=lambda folder, sites, index: self.states[folder.name],
            )
        )

    def tree(
        self,
        name,
        statuses=("REJECT",),
        *,
        enabled=True,
        refs=(),
        layer="logic",
        model="PRIVATE_MODEL",
    ):
        directory = self.parent / name
        directory.mkdir()
        (directory / "tree.db").write_bytes(b"mock verified database")
        scope = scope_key([self.site], self.inputs, self.index, layer != "flat")
        policy = {"enabled": enabled, "scope": scope if enabled else None, "recalled": list(refs)}
        save(
            directory / "sites.json",
            [{"observation": "F1", "baseline": "UBF1", "device": self.site.device}],
        )
        save(directory / "memory-policy.json", policy)
        save(
            directory / "summary.json",
            dict(
                termination="budget",
                memory=policy,
                scheduling={"width": 3},
                nodes=[],
                **({"current_layer": layer} if layer != "flat" else {}),
            ),
        )
        stage = {"key": layer, "eligible_files": [self.file]} if layer != "flat" else None
        rows = [{"event": "memory.replayed", "run": r} for r in refs]
        rows.append({"event": "director.request", "epoch": 1})
        initial = {"run_id": name, "decisions": [], "nodes": []}
        packets = {}
        if enabled:
            packages = deliveries(initial, {}, [self.states[r] for r in refs], stage, self.index)
            packets = dict(zip(("director", "optimizer"), packages, strict=True))
            rows.append(
                {
                    "event": "memory.selected",
                    "epoch": 1,
                    **{r: p.receipt() for r, p in packets.items()},
                }
            )

        def request(role, key):
            location = directory / key
            location.mkdir(parents=True)
            if role == "director":
                save(location / "snapshot.json", {"stage": stage})
            meta = {"role": role, "skill_sha256": digest(role), "prompt_sha256": digest(key)}
            if enabled:
                save(location / "memory.json", packets[role].read(role))
                meta["memory"] = packets[role].receipt()
            save(location / "role.json", meta)
            save(location / "request.json", {"model": model, "prompt_sha256": digest(key)})
            save(location / "proposal.json", {"text": "PRIVATE_RESPONSE"})
            for phase in ("api.start", "api.end"):
                rows.append({"event": phase, "role": role, "request": key})

        request("director", "director1")
        nodes, patches = [], {}
        for i, status in enumerate(statuses, 1):
            job = name + str(i).zfill(5)
            key = job.lower() + "r1"
            request("optimizer", job + "/round1-call1")
            node = {
                "node_id": key,
                "layer": layer,
                "decision_id": "d1-1",
                "status": status,
                "parents": ["root"],
                "files": [self.file],
                "metrics": {},
                "reasons": [],
                "review": None,
                "outcome_seq": i,
            }
            if status in ("PASS", "REJECT"):
                node["review"] = {"status": status, "replayed": True, "verdict_sha256": digest(key)}
                node["metrics"] = {"speedup": 1.04 if status == "PASS" else 1.01, "threshold": 1.02}
                patches[key] = {
                    "file": self.file,
                    "source_sha256": digest(i),
                    "sha256": digest(["patch", i]),
                    "technique": {
                        "base": self.index[self.file],
                        "edits": 1,
                        "removed": {},
                        "added": {},
                        "hypothesis": "PRIVATE_HYPOTHESIS",
                        "change": "PRIVATE_EDIT",
                    },
                }
            nodes.append(node)
            rows.append({"event": "node.finished", "node": key, "status": status})
        rows.append({"event": "director.finished"})
        state = {
            "run_id": name,
            "nodes": nodes,
            "decisions": [{"decision_id": "d1-1", "action": "continue", "layer": layer}],
            "used": len(nodes),
            "costs": {"calls": len(nodes) + 1},
        }
        self.states[name] = (state, patches)
        hour = 3600 * 10**9
        start = len(self.states) * 2 * hour
        with (directory / "journal.jsonl").open("w") as f:
            for i, row in enumerate(rows):
                print(
                    json.dumps(dict(row, ts_ns=start + (hour if i == len(rows) - 1 else i))), file=f
                )
        return directory

    def report(self):
        return learning.report(self.parent, [self.site])

    def test_control_cold_replayed_and_distinct_implementations(self):
        self.tree("C1", ("REJECT", "BUILD_REJECT"), enabled=False)
        self.tree("C2")
        self.tree("C3", ("PASS", "INVALID"), refs=["C2"])
        files = lambda: {p: sha(p) for p in self.parent.rglob("*") if p.is_file()}
        before = files()
        report = self.report()
        self.assertEqual(files(), before)
        self.assertEqual(self.read.call_count, 3)
        self.assertFalse(report["excluded"])
        self.assertNotIn("PRIVATE", json.dumps(report))
        self.assertNotIn(self.file, json.dumps(report))
        self.assertFalse(report["causal"])
        (layer,) = report["strata"]
        cold, disabled, replay, all_on = (
            layer["groups"][k] for k in ("cold", "disabled", "replayed", "enabled")
        )
        self.assertEqual(disabled["build_reject_pct"], 50)
        self.assertEqual(replay["valid_pct"], 50)
        self.assertEqual(replay["pass_pct"], 100)
        self.assertEqual(cold["valid_per_hour"], 1)
        self.assertEqual(replay["calls_per_valid"], 3)
        self.assertEqual(replay["director_history_calls"], 1)
        self.assertEqual(replay["optimizer_history_calls"], 2)
        self.assertEqual(replay["repeated_examples"], 1)
        self.assertEqual(all_on["distinct_verdicts"], 2)
        self.assertEqual(all_on["distinct_implementations"], 1)
        self.assertEqual(all_on["pass_pct"], 50)
        self.assertEqual(layer["replayed_minus_cold"]["difference"]["pass_pct"], 100)
        self.assertIn("single_run", layer["replayed_minus_cold"]["limitations"])

    @patch.object(memory, "select_methods", return_value=[])
    def test_fast_reject_preserves_source_tree_and_replayed_examples(self, _methods):
        self.tree("C1", ("PASS", "REJECT"))
        state, patches = self.states["C1"]
        fast = state["nodes"][1]
        fast["review"] = dict(status="REJECT", replayed=False, fast_rejected=True)
        fast["metrics"] = dict(speedup=0.98)
        del patches[fast["node_id"]]
        self.tree("C2", refs=["C1"])
        report = self.report()
        self.assertEqual(report["excluded"], {})
        cold, replayed = report["waves"]
        self.assertEqual(
            cold["samples"][1], dict(node=fast["node_id"], status="REJECT", fast_rejected=True)
        )
        self.assertTrue(replayed["samples"][0]["repeated_example"])
        group = report["strata"][0]["groups"]["cold"]
        self.assertEqual((group["assigned"], group["valid"], group["valid_per_hour"]), (2, 1, 1))

    def test_no_pooling_scopes_or_layers(self):
        self.tree("C1", enabled=False)
        self.tree("C2", layer="hardware")
        self.tree("C3", layer="flat")
        sections = self.report()["strata"]
        self.assertEqual(len(sections), 3)
        self.assertEqual(len({r["scope"] for r in sections}), 2)
        for entry in sections:
            self.assertIsNone(entry["enabled_minus_disabled"]["difference"]["valid_pct"])
            self.assertIn("missing_group", entry["enabled_minus_disabled"]["limitations"])

    def test_unverified_inputs_cannot_authorize_dependent_groups(self):
        tree = self.tree("C1")
        self.tree("C2", refs=["C1"])
        (self.parent / "C3").mkdir()
        (tree / "director1" / "memory.json").write_text("{}")
        report = self.report()
        self.assertEqual(
            report["excluded"],
            {"C1": "unverified_exposure", "C2": "unverified_exposure", "C3": "not_sealed"},
        )
        self.assertFalse(report["strata"])

    def test_reused_proof_excludes_both_sides(self):
        self.tree("C1")
        self.tree("C2", enabled=False)
        self.states["C2"][0]["nodes"][0]["review"] = self.states["C1"][0]["nodes"][0]["review"]
        report = self.report()
        self.assertEqual(report["excluded"], {"C1": "reused_verdict", "C2": "reused_verdict"})
        self.assertFalse(report["waves"])

    def test_missing_control_failed_provider_and_no_valid_denominator(self):
        folder = self.tree("C1", ("INVALID",))
        req = folder / "C100001" / "round1-call1"
        (req / "proposal.json").unlink()
        save(req / "transport.json", {"billing": "unconfirmed"})
        (layer,) = self.report()["strata"]
        group = layer["groups"]["cold"]
        self.assertEqual(group["unconfirmed_calls"], 1)
        self.assertIsNone(group["calls_per_valid"])
        self.assertIsNone(group["pass_pct"])
        self.assertEqual(layer["options"]["missing_groups"], ["disabled", "replayed"])
        self.assertTrue(layer["options"]["advisory_only"])

    def test_prompt_mismatch_and_legacy_request_are_different(self):
        folder = self.tree("C1")
        path = folder / "director1" / "role.json"
        record = json.loads(path.read_bytes())
        record["prompt_sha256"] = "0" * 64
        path.write_text(json.dumps(record))
        self.assertEqual(self.report()["excluded"], {"C1": "unverified_exposure"})
        del record["prompt_sha256"]
        path.write_text(json.dumps(record))
        self.assertIn(
            "legacy_receipts", self.report()["strata"][0]["enabled_minus_disabled"]["limitations"]
        )

    def test_foreign_model_is_never_silently_matched(self):
        self.tree("C1")
        self.tree("C2", refs=["C1"], model="PRIVATE_OTHER")
        (layer,) = self.report()["strata"]
        self.assertIn("different_run_context", layer["replayed_minus_cold"]["limitations"])
