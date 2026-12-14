import copy
import http.client
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from agent_framework.monitoring import detail_approval as approval
from agent_framework.monitoring import details, importer, schema, store, tree
from agent_framework.monitoring.server import MonitoringHTTPServer


def node(key, parent=None, **overrides):
    return dict({
        "node_id": key, "parent_node_id": parent, "depth": int(parent is not None),
        "hypothesis": "Check this direction", "parent_revision_id": "r0" if parent else None,
        "revision_id": "r0" if parent is None else None,
        "execution_state": "succeeded" if parent is None else "queued",
        "analysis_state": "none", "adoption": "baseline" if parent is None else "trial",
        "created_at": 1700000000, "updated_at": 1700000001,
    }, **overrides)


def status(**overrides):
    return dict({
        "version": "optimization-tree-v1", "task_id": "task-demo", "tree_id": "tree-demo",
        "root_node_id": "root", "best_node_id": "root", "state": "running",
        "nodes": [node("root", score=100), node("node-a", "root"), node("node-b", "root")],
        "cursor": 2, "snapshot_cursor": 3, "has_more": True,
        "events": [{"cursor": 2, "task_id": "task-demo", "tree_id": "tree-demo", "kind": "queued"}],
        "budget": {"wall_seconds": 50},
    }, **overrides)


class TreeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = self.folder / "monitor.sqlite"
        self.export = self.folder / "status.json"
        self.seed("first", "main-source", "task-demo", attempts=2)
        self.seed("other", "secondary-source", "task-demo")
        self.seed("other-attempt", "main-source", "elsewhere")
        self.seed("unbound", "main-source", None)

    def seed(self, run, origin, task_id, attempts=1):
        source = self.folder / (run + ".jsonl")
        records = [
            {"record": "attempt", "run_id": run, "attempt_id": f"A{i}", "ordinal": i, "type": "training",
             "task_id": task_id, "updated_at": "2026-12-13T01:00:00Z"}
            for i in range(1, attempts + 1)
        ]
        source.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        importer.import_jsonl(self.db, source, "simulated", run, origin)

    def ingest(self, value, task="task-demo", origin="main-source", identity="tree-demo", reviewed=False,
               kind="simulated"):
        self.export.write_text(json.dumps(value), encoding="utf-8")
        return tree.import_snapshot(self.db, self.export, kind, task, origin, identity, reviewed_text=reviewed)

    def current(self, task="task-demo"):
        with store.database(self.db) as (db, _):
            return tree.public_tree(db, task)

    def http(self, port, path, method="GET"):
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)) as conn:
            conn.request(method, path)
            reply = conn.getresponse()
            body = reply.read()
            return reply.status, json.loads(body) if "application/json" in reply.headers["Content-Type"] else body

    def start(self, static_dir=None):
        server = MonitoringHTTPServer(self.db, port=0, static_dir=static_dir)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        return server.server_port


    def import_details(self, packet, task="task-demo", task_source="main-source", tree_id="tree-demo",
                       detail_source="public-review", kind="simulated"):
        path = self.folder / "details.json"
        path.write_text(json.dumps(packet), encoding="utf-8")
        return details.import_details(self.db, path, kind, task, task_source, tree_id, detail_source)

    def detail_packet(self, **fields):
        return {
            "version": details.VERSION, "tree_version": tree.VERSION, "task_id": "task-demo",
            "tree_id": "tree-demo", "snapshot_cursor": 3, "detail_source": "public-review",
            "nodes": [{
                "node_id": "node-a", "revision_id": "rA", "parent_revision_id": "r0",
                "run_id": "late-run", "attempt_id": "A1", "detail": fields,
            }],
        }

    def detail_status(self, **kwargs):
        value = status(**kwargs)
        value["nodes"][1].update(execution_state="succeeded", revision_id="rA", score=110,
                                 run_id="late-run", attempt_id="A1", gain_vs_parent=0)
        return value

    def test_same_cursor_detail_and_exact_link_arrive_independently(self):
        ordinary = self.detail_status()
        ordinary["nodes"][1]["detail"] = {"change_summary": "Untrusted ordinary status field"}
        self.ingest(ordinary, reviewed=True)
        port = self.start()
        route = "/api/v1/tasks/task-demo/optimization-tree"
        initial = self.http(port, route)[1]["tree"]
        self.assertIsNone(initial["nodes"][1]["detail"])
        self.assertEqual((initial["nodes"][1]["run_id"], initial["nodes"][1]["attempt_id"]), (None, None))

        packet = self.detail_packet(
            optimization_point="合成检查", change_summary="Reviewed CPU example", conclusion="inconclusive",
            score={"value": 110, "unit": "1"}, measurement={"value": 0, "unit": "ms"},
            change_vs_parent={"value": 0, "unit": "ratio"}, change_vs_root={"value": -2, "unit": "ms"},
        )
        self.assertTrue(self.import_details(packet)["accepted"])
        self.assertFalse(self.import_details(copy.deepcopy(packet))["accepted"])
        self.assertFalse(self.ingest(ordinary)["accepted"])
        with_detail = self.http(port, route)[1]["tree"]
        shown = with_detail["nodes"][1]
        self.assertEqual(with_detail["snapshot_cursor"], initial["snapshot_cursor"])
        self.assertEqual(shown["detail"]["score"], {"value": 110, "unit": "1"})
        self.assertEqual(shown["detail"]["measurement"], {"value": 0, "unit": "ms"})
        self.assertEqual(shown["detail"]["change_vs_parent"], {"value": 0, "unit": "ratio"})
        self.assertEqual(shown["detail"]["change_vs_root"], {"value": -2, "unit": "ms"})
        self.assertEqual(shown["detail"]["conclusion"], "inconclusive")
        self.assertIsNone(shown["change_summary"])
        self.assertIsNone(shown["run_id"])
        self.assertEqual(self.http(port, route, method="POST")[0], 405)
        self.assertNotIn("public-review", json.dumps(with_detail))
        self.seed("late-run", "main-source", "task-demo", attempts=2)
        with_link = self.http(port, route)[1]["tree"]
        self.assertEqual(with_link["snapshot_cursor"], initial["snapshot_cursor"])
        self.assertEqual((with_link["nodes"][1]["run_id"], with_link["nodes"][1]["attempt_id"]), ("late-run", "A1"))
        self.assertEqual(with_link["nodes"][1]["detail"], shown["detail"])
        self.assertEqual(self.http(port, "/api/v1/runs/late-run?attempt_id=A1")[1]["selected_attempt_id"], "A1")

        packet["nodes"][0]["detail"]["change_summary"] = "Conflicting note"
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_conflict"):
            self.import_details(packet)
        self.assertEqual(self.http(port, route)[1]["tree"], with_link)
        self.ingest(self.detail_status(snapshot_cursor=4))
        self.assertIsNone(self.http(port, route)[1]["tree"]["nodes"][1]["detail"])
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_snapshot_mismatch"):
            self.import_details(packet)
        packet["snapshot_cursor"] = 4
        self.assertTrue(self.import_details(packet)["accepted"])

    def test_tree_detail_rejects_wrong_binding_and_version_transactionally(self):
        self.ingest(self.detail_status())
        with store.database(self.db) as (db, _):
            secondary = store.task_fields(db, "other")["task_id"]
        self.ingest(self.detail_status(), task=secondary, origin="secondary-source")
        original = self.detail_packet(conclusion="passed")
        invalid = [
            ("packet", {"tree_version": "other"}, {}, "unsupported_tree_detail_version"),
            ("packet", {"version": "other"}, {}, "unsupported_tree_detail_version"),
            ("packet", {"task_id": "forged"}, {}, "tree_detail_task_mismatch"),
            ("packet", {"tree_id": "wrong-tree"}, {}, "tree_detail_identity_mismatch"),
            ("packet", {"tree_id": "wrong-tree"}, {"tree_id": "wrong-tree"}, "tree_detail_identity_mismatch"),
            ("packet", {"snapshot_cursor": 4}, {}, "tree_detail_snapshot_mismatch"),
            ("packet", {"detail_source": "main-source"}, {"detail_source": "main-source"}, "tree_detail_source_mismatch"),
            ("packet", {"detail_source": "untrusted"}, {}, "tree_detail_source_mismatch"),
            ("packet", {}, {"task": secondary}, "tree_detail_task_mismatch"),
            ("packet", {}, {"task": "elsewhere"}, "tree_detail_tree_missing"),
            ("packet", {}, {"kind": "replay"}, "data_kind_mismatch"),
            ("node", {"node_id": "unknown"}, {}, "tree_detail_node_mismatch"),
            ("node", {"revision_id": "rB"}, {}, "tree_detail_binding_mismatch"),
            ("node", {"parent_revision_id": None}, {}, "tree_detail_binding_mismatch"),
            ("node", {"run_id": "other-attempt"}, {}, "tree_detail_binding_mismatch"),
            ("node", {"attempt_id": "A2"}, {}, "tree_detail_binding_mismatch"),
            ("node", {"attempt_id": None}, {}, "tree_detail_binding_mismatch"),
        ]
        for scope, changes, args, code in invalid:
            with self.subTest(scope=scope, changes=changes, args=args):
                packet = copy.deepcopy(original)
                target = packet if scope == "packet" else packet["nodes"][0]
                target.update(changes)
                with self.assertRaisesRegex(schema.MonitorError, code):
                    self.import_details(packet, **args)
        duplicate = copy.deepcopy(original)
        duplicate["nodes"].extend(original["nodes"])
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_node_mismatch"):
            self.import_details(duplicate)
        self.assertIsNone(self.current()["tree"]["nodes"][1]["detail"])
        self.assertIsNone(self.current(secondary)["tree"]["nodes"][1]["detail"])
        self.assertTrue(self.import_details(original)["accepted"])
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_source_mismatch"):
            self.import_details(dict(original, detail_source="other-review"), detail_source="other-review")
        self.assertIsNone(self.current(secondary)["tree"]["nodes"][1]["detail"])

    def test_public_detail_reasons_rollback_and_field_whitelist(self):
        snapshot = self.detail_status()
        snapshot["nodes"][2].update(execution_state="failed", rollback_node_id="root",
                                    rollback_revision_id="r0", rollback_evidence_ids=["private-evidence-key"],
                                    failure_reason="Private unreviewed failure text")
        self.ingest(snapshot)
        for extras, code in (
            ({"patch": "private patch"}, "invalid_tree_detail_fields"),
            ({"measurement": {"value": 2, "unit": "ms", "evidence": "hidden"}}, "invalid_tree_detail_fields"),
            ({"change_summary": "/private/input"}, "invalid_tree_detail_text"),
            ({"optimization_point": "Check evidence_sensitive"}, "invalid_tree_detail_text"),
            ({"change_summary": "Token sk-previewvalue"}, "invalid_tree_detail_text"),
            ({"change_summary": "config=private"}, "invalid_tree_detail_text"),
            ({"failure_reason": "timeout"}, "tree_detail_failure_mismatch"),
            ({"failure_reason": "below_speedup_threshold"}, "invalid_input"),
            ({"measurement": {"value": True, "unit": "ms"}}, "invalid_input"),
            ({"measurement": {"value": 0, "unit": "made-up"}}, "invalid_input"),
            ({"score": {"value": 109, "unit": "1"}}, "tree_detail_score_mismatch"),
            ({"conclusion": "verified-formal-pass"}, "invalid_input"),
        ):
            with self.subTest(extras=extras), self.assertRaisesRegex(schema.MonitorError, code):
                self.import_details(self.detail_packet(**extras))

        packet = self.detail_packet(optimization_point="Withheld", score={"value": 110},
                                    change_vs_parent={"value": 0, "unit": None})
        packet["nodes"].append({
            "node_id": "node-b", "revision_id": None, "parent_revision_id": "r0", "run_id": None, "attempt_id": None,
            "detail": {"failure_reason": "timeout", "rollback": {"node_id": "root", "revision_id": "rA"}},
        })
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_rollback_mismatch"):
            self.import_details(packet)
        packet["nodes"][1]["detail"]["rollback"]["revision_id"] = "r0"
        self.assertTrue(self.import_details(packet)["accepted"])
        self.assertFalse(self.import_details(dict(packet, nodes=list(reversed(packet["nodes"]))))["accepted"])
        _, success, failure = self.current()["tree"]["nodes"]
        self.assertEqual((success["score"], success["score_unit"], success["gain_vs_parent"]), (110, None, 0))
        self.assertIsNone(success["detail"])
        self.assertIsNone(failure["failure_reason"])
        self.assertEqual(failure["detail"]["failure_reason"], "timeout")
        self.assertEqual(failure["detail"]["rollback"], {"node_id": "root", "revision_id": "r0"})
        with store.database(self.db) as (db, _):
            saved = db.execute("SELECT payload FROM monitor_tree_details").fetchone()[0]
        for marker in ("private-evidence-key", "Private unreviewed failure text", "Withheld",
                       "private patch", "sk-previewvalue", "public-review"):
            self.assertNotIn(marker, saved)
            self.assertNotIn(marker, json.dumps(failure))
        self.assertNotIn("run_id", saved)

    def test_old_tree_database_reads_without_detail_table_or_writes(self):
        self.ingest(self.detail_status())
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("DROP TABLE monitor_tree_details")
            db.commit()
        before = self.db.read_bytes()
        older = self.current()["tree"]
        self.assertEqual(older["nodes"][1]["score"], 110)
        self.assertEqual(older["nodes"][1]["gain_vs_parent"], 0)
        self.assertEqual(older["nodes"][1]["score_unit"], None)
        self.assertIsNone(older["nodes"][1]["detail"])
        self.assertEqual(self.db.read_bytes(), before)
        self.assertTrue(self.import_details(self.detail_packet(conclusion="failed"))["accepted"])
        self.assertEqual(self.current()["tree"]["nodes"][1]["detail"]["conclusion"], "failed")


    def test_independent_trial_approval_only_emits_score_for_an_exact_same_snapshot(self):
        fixture = self.detail_status()
        packet = self.detail_packet()
        self.ingest(fixture)
        binding, record, registration = self.trial_documents()
        registry = {registration["binding_sha256"]: registration}
        policy = approval.TrialScoreApproval(fixture, source="main-source", detail_source="public-review",
                                             read_registration=registry.get)
        approved = policy.read_approval(binding)
        self.assertTrue(policy.verify_approval(binding, record, approved))
        self.assertEqual(approved["detail"], {"score": {"value": 110, "unit": "token/s"}})
        packet["nodes"][0]["detail"] = approved["detail"]
        self.import_details(packet)
        visible = self.current()
        node = visible["tree"]["nodes"][1]
        self.assertEqual(node["detail"]["score"], approved["detail"]["score"])
        self.assertIsNone(node["detail"]["conclusion"])
        self.assertIsNone(node["run_id"])
        for private in ("site_record_sha256", "binding_sha256", "private_internal_identifier", "trl_single_module"):
            self.assertNotIn(private, json.dumps(visible))
        registry.clear()
        self.assertIsNone(policy.read_approval(binding))
        self.assertFalse(policy.verify_approval(binding, record, approved))

    def trial_documents(self, **fact_changes):
        binding = {
            "source": "main-source", "detail_source": "public-review", "task_id": "task-demo", "tree_id": "tree-demo",
            "snapshot_cursor": 3, "node_id": "node-a", "revision_id": "rA", "parent_revision_id": "r0",
            "run_id": "late-run", "attempt_id": "A1",
        }
        key = approval.canonical_sha256(binding)
        facts = dict({
            "status": "succeeded", "trial_only": True, "formal": False, "score": {"value": 110, "unit": "token/s"},
            "scope": "trl_single_module", "build_verified": True, "load_verified": True, "failure_stage": None,
        }, **fact_changes)
        record = {"version": "site-verified-v1", "binding_sha256": key, "facts": facts,
                  "private_internal_identifier": "synthetic fixture"}
        registration = {"version": approval.VERSION, "binding_sha256": key,
                        "site_record_sha256": approval.canonical_sha256(record),
                        "detail": {"score": {"value": 110, "unit": "token/s"}}}
        return binding, record, registration

    def test_trial_approval_refuses_mismatched_bindings_and_forged_registration(self):
        binding, record, registration = self.trial_documents()
        policy = approval.TrialScoreApproval(self.detail_status(), source="main-source", detail_source="public-review",
                                             read_registration=lambda _: registration)
        for field, wrong in (
            ("source", "secondary-source"), ("detail_source", "self-approved"), ("task_id", "other"),
            ("tree_id", "other"), ("snapshot_cursor", 2), ("node_id", "node-b"), ("run_id", "other"),
            ("attempt_id", "A2"), ("revision_id", "rB"), ("parent_revision_id", "unknown"),
        ):
            with self.subTest(field=field):
                wrong_binding = dict(binding, **{field: wrong})
                self.assertIsNone(policy.read_approval(wrong_binding))
                self.assertFalse(policy.verify_approval(wrong_binding, record, registration))
        saved = policy.read_approval(binding)
        self.assertIsNotNone(saved)
        self.assertFalse(policy.verify_approval(binding, dict(record, private_internal_identifier="changed"), saved))
        self.assertFalse(policy.verify_approval(binding, record, dict(saved, detail={"conclusion": "passed"})))
        registration["detail"]["measurement"] = {"value": 110, "unit": "token/s"}
        self.assertIsNone(policy.read_approval(binding))
        no_registration = approval.TrialScoreApproval(
            self.detail_status(), source="main-source", detail_source="public-review",
            read_registration=lambda _: None,
        )
        self.assertFalse(no_registration.verify_approval(binding, record, saved))

    def test_trial_approval_requires_completed_trial_facts_and_matching_source_score(self):
        for facts in (
            {"status": "unknown"}, {"status": "failed"}, {"trial_only": 1}, {"trial_only": False}, {"formal": True},
            {"failure_stage": "synthetic"}, {"load_verified": False}, {"build_verified": None}, {"scope": "original"},
            {"score": {"value": 111, "unit": "token/s"}}, {"score": {"value": 110, "unit": "ms"}},
        ):
            with self.subTest(facts=facts):
                binding, record, registration = self.trial_documents(**facts)
                policy = approval.TrialScoreApproval(
                    self.detail_status(), source="main-source", detail_source="public-review",
                    read_registration=lambda _: registration,
                )
                self.assertFalse(policy.verify_approval(binding, record, policy.read_approval(binding)))
        fixture = self.detail_status()
        fixture["nodes"][1]["execution_state"] = "running"
        binding, record, registration = self.trial_documents()
        policy = approval.TrialScoreApproval(fixture, source="main-source", detail_source="public-review",
                                             read_registration=lambda _: registration)
        self.assertIsNone(policy.read_approval(binding))
        self.assertFalse(policy.verify_approval(binding, record, registration))


    def plan_documents(self):
        binding, _, _ = self.trial_documents()
        binding["detail_source"] = "plan-review"
        key = approval.canonical_sha256(binding)
        private = {
            "task_id": "task-demo", "tree_id": "tree-demo", "task_run_id": "task-execution",
            "task_attempt_id": "task-attempt", "kind": "planning", "continue_id": "continue",
            "claim_request_id": "claim", "submit_request_id": "submit", "call_index": 1,
            "continuation_request_ids": [], "parent_node_id": "root", "parent_revision_id": "r0",
            "proposal_id": "private-proposal", "node_id": "node-a",
        }
        plan_key = approval.canonical_sha256(private)
        terms = {"stage": "输入整理", "change": "调整顺序", "purpose": "减少等待"}
        record = {"version": approval.API_PLAN_VERSION, "binding_sha256": plan_key, "phase": "planned", "plan": terms}
        registered = {"version": approval.PLAN_VERSION, "binding_sha256": key, "plan_binding_sha256": plan_key,
                      "api_record_sha256": approval.canonical_sha256(record),
                      "detail": {"plan": dict(terms, phase="planned")}}
        return binding, private, record, registered

    def test_declared_plan_approval_is_independent_and_never_means_applied(self):
        binding, private, record, registered = self.plan_documents()
        fixture = self.detail_status()
        node_a = fixture["nodes"][1]
        node_a["proposal_id"] = "private-proposal"
        registry = {(registered["binding_sha256"], registered["plan_binding_sha256"]): registered}
        for status in ("queued", "failed", "succeeded"):
            with self.subTest(status=status):
                node_a["execution_state"] = status
                policy = approval.ProposalPlanApproval(
                    fixture, source="main-source", detail_source="plan-review",
                    read_registration=lambda *keys: registry.get(keys),
                )
                allowed = policy.read_plan_approval(binding, private)
                self.assertEqual(allowed["detail"], registered["detail"])
                self.assertTrue(policy.verify_plan_approval(binding, private, record, allowed))
        for wrong in (
            dict(private, proposal_id="other"), dict(private, task_attempt_id="other"),
            dict(private, call_index=0), dict(private, continuation_request_ids=["not-first"]),
            dict(private, claim_request_id="other"),
        ):
            self.assertIsNone(policy.read_plan_approval(binding, wrong))
            self.assertFalse(policy.verify_plan_approval(binding, wrong, record, allowed))
        self.assertIsNone(policy.read_plan_approval(dict(binding, snapshot_cursor=4), private))
        self.assertFalse(policy.verify_plan_approval(binding, private, dict(record, phase="applied"), allowed))
        self.assertFalse(policy.verify_plan_approval(binding, private, record, dict(allowed, detail={"score": 110})))
        # A permitted word from another proposal cannot replace the original approved combination.
        private_record = copy.deepcopy(record)
        private_record["plan"]["stage"] = "输出整理"
        registry[(registered["binding_sha256"], registered["plan_binding_sha256"])] = dict(
            registered, api_record_sha256=approval.canonical_sha256(private_record)
        )
        self.assertIsNotNone(policy.read_plan_approval(binding, private))
        self.assertFalse(policy.verify_plan_approval(binding, private, private_record,
                                                     policy.read_plan_approval(binding, private)))
        registry.clear()
        self.assertFalse(policy.verify_plan_approval(binding, private, record, allowed))


    def test_same_parent_proposals_keep_two_approved_combinations_in_their_original_slots(self):
        fixture = self.detail_status()
        _, left, right = fixture["nodes"]
        left["proposal_id"] = "proposal-left"
        right["proposal_id"] = "proposal-right"
        self.ingest(fixture)
        registry = {}
        policy = approval.ProposalPlanApproval(
            fixture, source="main-source", detail_source="plan-review",
            read_registration=lambda *keys: registry.get(keys),
        )
        binding, private, record, _ = self.plan_documents()
        proposals = []
        selections = [
            record["plan"],
            {"stage": "结果汇总", "change": "拆分操作", "purpose": "降低调度开销"},
        ]
        for node, terms in zip((left, right), selections):
            scope = dict(binding, node_id=node["node_id"], revision_id=node["revision_id"],
                         run_id=node.get("run_id"), attempt_id=node.get("attempt_id"))
            association = dict(private, node_id=node["node_id"], proposal_id=node["proposal_id"])
            key, origin_key = map(approval.canonical_sha256, (scope, association))
            original = dict(record, binding_sha256=origin_key, plan=terms)
            registry[(key, origin_key)] = {
                "version": approval.PLAN_VERSION, "binding_sha256": key, "plan_binding_sha256": origin_key,
                "api_record_sha256": approval.canonical_sha256(original),
                "detail": {"plan": dict(terms, phase="planned")},
            }
            proposals.append((scope, association, original))
        packet = dict(self.detail_packet(), detail_source="plan-review", nodes=[])
        for scope, association, original in proposals:
            allowed = policy.read_plan_approval(scope, association)
            self.assertTrue(policy.verify_plan_approval(scope, association, original, allowed))
            bindings = {key: scope[key] for key in ("node_id", *details.NODE_BINDING)}
            packet["nodes"].append(dict(bindings, detail=allowed["detail"]))
        self.assertTrue(self.import_details(packet, detail_source="plan-review")["accepted"])
        left_view, right_view = self.current()["tree"]["nodes"][1:]
        self.assertEqual(left_view["detail"]["plan"]["stage"], "输入整理")
        self.assertEqual(right_view["detail"]["plan"]["stage"], "结果汇总")
        self.assertEqual(left_view["parent_node_id"], right_view["parent_node_id"])
        left_scope, left_origin, left_result = proposals[0]
        right_scope, right_origin, _ = proposals[1]
        self.assertIsNone(policy.read_plan_approval(right_scope, dict(left_origin, node_id=right["node_id"])))
        right_allowed = policy.read_plan_approval(right_scope, right_origin)
        self.assertFalse(policy.verify_plan_approval(right_scope, right_origin, left_result, right_allowed))
        self.assertFalse(policy.verify_plan_approval(left_scope, left_origin, None,
                                                     policy.read_plan_approval(left_scope, left_origin)))

    def test_plan_score_import_order_and_refresh_preserve_both_approvals(self):
        plan = self.plan_documents()[-1]["detail"]["plan"]
        score = self.detail_packet(score={"value": 110, "unit": "token/s"})
        packet = self.detail_packet(plan=plan)
        packet["detail_source"] = "plan-review"
        for plan_first in (False, True):
            with self.subTest(plan_first=plan_first):
                self.db = self.folder / f"plan-order-{plan_first}.sqlite"
                self.seed("first", "main-source", "task-demo")
                self.ingest(self.detail_status())
                steps = [(packet, {"detail_source": "plan-review"}, "plan"), (score, {}, "score")]
                if not plan_first:
                    steps.reverse()
                first, second = steps
                self.assertTrue(self.import_details(first[0], **first[1])["accepted"])
                first_view = self.current()["tree"]["nodes"][1]["detail"]
                self.assertIn(first[2], first_view)
                self.assertIsNone(first_view.get(second[2]))
                self.assertTrue(self.import_details(second[0], **second[1])["accepted"])
                self.assertFalse(self.import_details(first[0], **first[1])["accepted"])
                self.assertFalse(self.import_details(second[0], **second[1])["accepted"])
                tree_view = self.current()["tree"]
                joined = tree_view["nodes"][1]["detail"]
                self.assertEqual(tree_view["snapshot_cursor"], 3)
                self.assertEqual(joined["plan"], plan)
                self.assertEqual(joined["score"], {"value": 110, "unit": "token/s"})
                conflict = copy.deepcopy(score)
                conflict["nodes"][0]["detail"]["score"]["unit"] = "1"
                with self.assertRaisesRegex(schema.MonitorError, "tree_detail_conflict"):
                    self.import_details(conflict)
                with self.assertRaisesRegex(schema.MonitorError, "tree_detail_source_mismatch"):
                    self.import_details(dict(packet, detail_source="public-review"))
                self.assertEqual(self.current()["tree"], tree_view)
                self.assertTrue(self.ingest(self.detail_status(snapshot_cursor=4))["accepted"])
                self.assertIsNone(self.current()["tree"]["nodes"][1]["detail"])
                for record, args, _field in steps:
                    with self.assertRaisesRegex(schema.MonitorError, "tree_detail_snapshot_mismatch"):
                        self.import_details(record, **args)

    def test_plan_import_rejects_root_arbitrary_terms_and_combining_approval_sources(self):
        self.ingest(self.detail_status())
        plan = self.plan_documents()[-1]["detail"]["plan"]
        self.assertEqual({key: len(values) for key, values in details.PLAN_TERMS.items()},
                         {"stage": 13, "change": 11, "purpose": 7})
        alternate = dict(plan, stage="结果汇总", change="拆分操作", purpose="降低调度开销")
        self.assertEqual(details.public_plan(alternate), alternate)
        for plan_change, code in (({"stage": "Withheld"}, "invalid_public_plan"),
                                  ({"phase": "applied"}, "invalid_public_plan"),
                                  ({"text": "Unapproved prose"}, "invalid_tree_detail_fields")):
            packet = self.detail_packet(plan=dict(plan, **plan_change))
            with self.assertRaisesRegex(schema.MonitorError, code):
                self.import_details(packet)
        with self.assertRaisesRegex(schema.MonitorError, "invalid_tree_detail_fields"):
            self.import_details(self.detail_packet(plan=plan, score={"value": 110, "unit": "token/s"}))
        root = self.detail_packet(plan=plan)
        root["nodes"][0].update(node_id="root", revision_id="r0", parent_revision_id=None,
                                run_id=None, attempt_id=None)
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_plan_mismatch"):
            self.import_details(root)
        packet = self.detail_packet(plan=plan)
        self.assertTrue(self.import_details(packet)["accepted"])
        conflict = copy.deepcopy(packet)
        conflict["nodes"].append({"node_id": "node-b", "revision_id": None, "parent_revision_id": "r0",
                                  "run_id": None, "attempt_id": None, "detail": {"plan": plan}})
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_conflict"):
            self.import_details(conflict)
        self.assertIsNone(self.current()["tree"]["nodes"][2]["detail"])


    def detail_withdrawal(self, packet, channel, indexes=(0,)):
        return dict(packet, version=details.WITHDRAWAL_VERSION, channel=channel, nodes=[
            {key: value for key, value in packet["nodes"][index].items() if key != "detail"}
            for index in indexes
        ])

    def withdraw(self, packet, source):
        path = self.folder / "withdrawal.json"
        path.write_text(json.dumps(packet), encoding="utf-8")
        return details.withdraw_details(self.db, path, "simulated", "task-demo", "main-source", "tree-demo", source)

    def test_same_cursor_withdrawal_survives_reopen_and_keeps_other_source_sibling_and_exact_link(self):
        self.seed("late-run", "main-source", "task-demo")
        self.ingest(self.detail_status())
        plan = self.plan_documents()[-1]["detail"]["plan"]
        plans = self.detail_packet(plan=plan)
        plans["detail_source"] = "plan-review"
        plans["nodes"].append({"node_id": "node-b", "revision_id": None, "parent_revision_id": "r0",
                               "run_id": None, "attempt_id": None, "detail": {"plan": plan}})
        score = self.detail_packet(score={"value": 110, "unit": "token/s"})
        remove_plan = self.detail_withdrawal(plans, "plan")
        remove_score = self.detail_withdrawal(score, "score")
        path = "/api/v1/tasks/task-demo/optimization-tree"
        first_port = self.start()
        initial = self.http(first_port, path)[1]["tree"]
        self.assertNotIn("detail_revision", initial)
        self.assertTrue(self.import_details(plans, detail_source="plan-review")["accepted"])
        self.assertTrue(self.import_details(score)["accepted"])
        self.assertFalse(self.import_details(score)["accepted"])
        before = self.http(first_port, path)[1]["tree"]
        self.assertEqual(before["detail_revision"], 2)
        self.assertEqual(before["nodes"][1]["detail"]["plan"], plan)
        self.assertEqual(before["nodes"][1]["detail"]["score"]["value"], 110)

        bad_source = dict(remove_plan, detail_source="wrong-review")
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_source_mismatch"):
            self.withdraw(bad_source, "wrong-review")
        crossed = dict(remove_plan, channel="score")
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_source_mismatch"):
            self.withdraw(crossed, "plan-review")
        for field, incorrect in (("attempt_id", "wrong-a"), ("run_id", "wrong"), ("parent_revision_id", "rX")):
            packet = copy.deepcopy(remove_plan)
            packet["nodes"][0][field] = incorrect
            with self.assertRaisesRegex(schema.MonitorError, "tree_detail_binding_mismatch"):
                self.withdraw(packet, "plan-review")
        self.assertEqual(self.http(first_port, path)[1]["tree"], before)
        receipt = self.withdraw(remove_plan, "plan-review")
        self.assertEqual((receipt["accepted"], receipt["withdrawn_count"], receipt["blocked_count"],
                          receipt["detail_revision"]), (True, 1, 1, 3))
        self.assertFalse(self.withdraw(remove_plan, "plan-review")["accepted"])

        second_port = self.start()
        after = self.http(second_port, path)[1]["tree"]
        self.assertEqual(after["detail_revision"], 3)
        self.assertEqual(after["snapshot_cursor"], before["snapshot_cursor"])
        self.assertEqual(after["state"], before["state"])
        self.assertEqual(after["nodes"][1]["run_id"], "late-run")
        self.assertEqual(after["nodes"][1]["attempt_id"], "A1")
        self.assertNotIn("plan", after["nodes"][1]["detail"])
        self.assertEqual(after["nodes"][1]["detail"]["score"]["value"], 110)
        self.assertEqual(after["nodes"][2], before["nodes"][2])
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_withdrawn"):
            self.import_details(plans, detail_source="plan-review")
        self.assertEqual(self.http(first_port, path)[1]["tree"], after)
        self.assertEqual(self.http(first_port, path, method="POST")[0], 405)

        self.assertEqual(self.withdraw(remove_score, "public-review")["detail_revision"], 4)
        closed = self.http(second_port, path)[1]["tree"]
        self.assertIsNone(closed["nodes"][1]["detail"])
        self.assertEqual(closed["nodes"][2]["detail"]["plan"], plan)
        self.assertEqual(closed["nodes"][1]["attempt_id"], "A1")
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_withdrawn"):
            self.import_details(score)
        self.ingest(self.detail_status(snapshot_cursor=4))
        advanced = self.http(first_port, path)[1]["tree"]
        self.assertEqual((advanced["snapshot_cursor"], advanced["detail_revision"]), (4, 4))
        self.assertTrue(all(node["detail"] is None for node in advanced["nodes"]))
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_snapshot_mismatch"):
            self.withdraw(remove_plan, "plan-review")
        self.assertTrue(self.import_details(dict(plans, snapshot_cursor=4), detail_source="plan-review")["accepted"])
        recovered = self.http(first_port, path)[1]["tree"]
        self.assertEqual(recovered["detail_revision"], 5)
        self.assertEqual(recovered["nodes"][1]["detail"]["plan"], plan)


    def test_explicit_withdrawal_before_first_delivery_blocks_inflight_package_only_for_that_scope(self):
        self.ingest(self.detail_status())
        plan = self.plan_documents()[-1]["detail"]["plan"]
        inflight = self.detail_packet(plan=plan)
        inflight["detail_source"] = "plan-review"
        inflight["nodes"].append({"node_id": "node-b", "revision_id": None, "parent_revision_id": "r0",
                                  "run_id": None, "attempt_id": None, "detail": {"plan": plan}})
        withdrawal = self.detail_withdrawal(inflight, "plan")
        self.assertNotIn("detail_revision", self.current()["tree"])
        receipt = self.withdraw(withdrawal, "plan-review")
        self.assertEqual((receipt["accepted"], receipt["withdrawn_count"], receipt["blocked_count"],
                          receipt["detail_revision"]), (True, 0, 1, 1))
        self.assertFalse(self.withdraw(withdrawal, "plan-review")["accepted"])
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_withdrawn"):
            self.import_details(inflight, detail_source="plan-review")
        self.assertTrue(all(node["detail"] is None for node in self.current()["tree"]["nodes"]))
        source_alias = dict(inflight, detail_source="another-publisher")
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_source_mismatch"):
            self.import_details(source_alias, detail_source="another-publisher")
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_source_mismatch"):
            self.import_details(dict(self.detail_packet(score={"value": 110, "unit": "1"}),
                                     detail_source="plan-review"), detail_source="plan-review")

        sibling = dict(inflight, nodes=inflight["nodes"][1:])
        self.assertTrue(self.import_details(sibling, detail_source="plan-review")["accepted"])
        self.assertTrue(self.import_details(self.detail_packet(score={"value": 110, "unit": "1"}))["accepted"])
        updated = self.current()["tree"]
        self.assertEqual(updated["detail_revision"], 3)
        self.assertNotIn("plan", updated["nodes"][1]["detail"])
        self.assertEqual(updated["nodes"][1]["detail"]["score"]["value"], 110)
        self.assertEqual(updated["nodes"][2]["detail"]["plan"], plan)
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_withdrawn"):
            self.import_details(inflight, detail_source="plan-review")
        self.assertEqual(self.current()["tree"], updated)


    def test_first_valid_sibling_can_arrive_after_withdrawal_without_rewriting_committed_items(self):
        frame = self.detail_status()
        frame["nodes"].append(node("node-c", "root"))
        self.ingest(frame)
        plan = self.plan_documents()[-1]["detail"]["plan"]
        a = self.detail_packet(plan=plan)
        a["detail_source"] = "plan-review"
        approved = lambda node_id: dict(a, nodes=[{
            "node_id": node_id, "revision_id": None, "parent_revision_id": "r0", "run_id": None, "attempt_id": None,
            "detail": {"plan": plan},
        }])
        b = approved("node-b")
        c = approved("node-c")
        self.assertTrue(self.import_details(a, detail_source="plan-review")["accepted"])
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_conflict"):
            self.import_details(b, detail_source="plan-review")
        self.assertTrue(self.withdraw(self.detail_withdrawal(a, "plan"), "plan-review")["accepted"])
        self.assertTrue(self.import_details(b, detail_source="plan-review")["accepted"])
        self.assertTrue(self.import_details(c, detail_source="plan-review")["accepted"])
        self.assertFalse(self.import_details(b, detail_source="plan-review")["accepted"])
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_withdrawn"):
            self.import_details(a, detail_source="plan-review")
        changed = copy.deepcopy(b)
        changed["nodes"][0]["detail"]["plan"]["stage"] = "数据加载"
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_conflict"):
            self.import_details(changed, detail_source="plan-review")
        tree_view = self.current()["tree"]
        self.assertEqual(tree_view["detail_revision"], 4)
        _, a_node, b_node, c_node = tree_view["nodes"]
        self.assertIsNone(a_node["detail"])
        self.assertEqual(b_node["detail"], c_node["detail"])
        self.assertEqual(b_node["detail"]["plan"], plan)

    def test_invalid_root_plan_withdrawal_does_not_reserve_source_or_detail_version(self):
        self.ingest(self.detail_status())
        plan = self.plan_documents()[-1]["detail"]["plan"]
        legitimate = self.detail_packet(plan=plan)
        wrong = dict(self.detail_withdrawal(legitimate, "plan"), detail_source="wrong-review")
        wrong["nodes"][0].update(node_id="root", revision_id="r0", parent_revision_id=None,
                                 run_id=None, attempt_id=None)
        with self.assertRaisesRegex(schema.MonitorError, "tree_detail_plan_mismatch"):
            self.withdraw(wrong, "wrong-review")
        self.assertNotIn("detail_revision", self.current()["tree"])
        self.assertTrue(self.import_details(legitimate)["accepted"])
        self.assertEqual(self.current()["tree"]["nodes"][1]["detail"]["plan"], plan)

    def test_origin_shape_matches_core_before_independent_lookup(self):
        frame = self.detail_status()
        frame["nodes"][1]["proposal_id"] = "private-proposal"
        binding, original, _, approved = self.plan_documents()
        lookups = []
        policy = approval.ProposalPlanApproval(
            frame, source="main-source", detail_source="plan-review",
            read_registration=lambda *keys: lookups.append(keys) or approved,
        )
        for invalid in (
            {"kind": "run"}, {"call_index": 0}, {"call_index": 2**53}, {"call_index": True},
            {"call_index": 1, "continuation_request_ids": ["unexpected"]},
            {"call_index": 2}, {"call_index": 2, "continuation_request_ids": ["extra", "also-extra"]},
            {"call_index": 3, "continuation_request_ids": ["only-one"]},
        ):
            with self.subTest(invalid=invalid):
                self.assertIsNone(policy.read_plan_approval(binding, dict(original, **invalid)))
        self.assertEqual(lookups, [])
        # Valid analysis uses the last granted index and the exact order, checked again by digest.
        exact = dict(original, kind="analysis", call_index=3, continuation_request_ids=["second", "third"])
        exact_key = approval.canonical_sha256(exact)
        approved["plan_binding_sha256"] = exact_key
        self.assertIsNotNone(policy.read_plan_approval(binding, exact))
        reverse = dict(exact, continuation_request_ids=["third", "second"])
        self.assertIsNone(policy.read_plan_approval(binding, reverse))

    def test_version_uses_whole_tree_not_event_page_or_budget(self):
        first = status()
        self.assertTrue(self.ingest(first)["accepted"])
        replay = status(events=[], cursor=3, has_more=False, budget={"wall_seconds": 3})
        replay["nodes"].reverse()
        self.assertFalse(self.ingest(replay)["accepted"])
        self.assertFalse(self.ingest(status(snapshot_cursor=2, has_more=False))["accepted"])
        conflict = status(state="stopped")
        with self.assertRaisesRegex(schema.MonitorError, "tree_snapshot_conflict"):
            self.ingest(conflict)
        no_version = status()
        no_version.pop("snapshot_cursor")
        with self.assertRaisesRegex(schema.MonitorError, "tree_snapshot_version_missing"):
            self.ingest(no_version)
        with self.assertRaisesRegex(schema.MonitorError, "unsupported_tree_version"):
            self.ingest(status(version="optimization-tree-v2"))
        self.assertTrue(self.ingest(status(snapshot_cursor=4, state="stopped"))["accepted"])
        self.assertFalse(self.ingest(first)["accepted"])
        saved = self.current()["tree"]
        self.assertEqual((saved["snapshot_cursor"], saved["state"]), (4, "stopped"))
        for internal in ("cursor", "has_more", "events", "budget"):
            self.assertNotIn(internal, saved)

    def test_source_task_and_tree_are_bound_before_public_projection(self):
        with store.database(self.db) as (db, _):
            secondary = store.task_fields(db, "other")["task_id"]
        primary = status()
        primary["nodes"][1].update(run_id="first", attempt_id="A1")
        primary["nodes"][2].update(run_id="other", attempt_id="A1")
        self.ingest(primary)
        with self.assertRaisesRegex(schema.MonitorError, "tree_task_mismatch"):
            self.ingest(primary, task=secondary)
        with self.assertRaisesRegex(schema.MonitorError, "tree_task_mismatch"):
            self.ingest(status(task_id="forged-task", events=[]))
        with self.assertRaisesRegex(schema.MonitorError, "tree_identity_mismatch"):
            self.ingest(primary, identity="another-tree")
        with self.assertRaisesRegex(schema.MonitorError, "tree_identity_conflict"):
            self.ingest(status(tree_id="another-tree", events=[]), identity="another-tree")
        with self.assertRaisesRegex(schema.MonitorError, "data_kind_mismatch"):
            self.ingest(primary, kind="replay")

        secondary_value = status()
        secondary_value["nodes"][1].update(run_id="other", attempt_id="A1")
        secondary_value["nodes"][2].update(run_id="other", attempt_id="unrecorded")
        self.ingest(secondary_value, task=secondary, origin="secondary-source")
        p = self.current()
        s = self.current(secondary)
        self.assertEqual(p["source_task_id"], s["source_task_id"])
        self.assertNotEqual(p["task_id"], s["task_id"])
        self.assertEqual([(n["run_id"], n["attempt_id"]) for n in p["tree"]["nodes"]],
                         [(None, None), ("first", "A1"), (None, None)])
        self.assertEqual([(n["run_id"], n["attempt_id"]) for n in s["tree"]["nodes"]],
                         [(None, None), ("other", "A1"), (None, None)])

    def test_view_preserves_authority_and_privacy_for_model_text_and_rollback(self):
        value = status(best_node_id="node-a")
        value["nodes"][1].update(
            execution_state="succeeded", revision_id="rA", score=110, gain_vs_root=0.100000001, gain_vs_parent=0,
            change_summary="Verified safe change", failure_reason="Discard this failure text",
            analysis_state="submitted", analysis={"decision": "explore", "findings": "A safe finding",
                                                   "next_steps": "Look at /private/arbitrary",
                                                   "evidence_ids": ["private-evidence-key"], "context": "private-context"},
        )
        value["nodes"][2].update(execution_state="failed", source_node_id="node-a",
                                 rollback_node_id="root", rollback_revision_id="r0", failure_reason="Validation failed",
                                 rollback_evidence_ids=["private-rollback-key"], hypothesis="password=example-secret",
                                 patch="private-patch")
        self.ingest(value)
        self.assertIsNone(self.current()["tree"]["nodes"][1]["analysis"]["findings"])
        value["snapshot_cursor"] = 4
        self.ingest(value, reviewed=True)
        saved = self.current()["tree"]
        winner, failed = saved["nodes"][1:]
        self.assertEqual((winner["gain_vs_root"], winner["gain_vs_parent"], winner["score"], winner["adoption"]),
                         (0.100000001, 0, 110, "trial"))
        self.assertEqual((winner["score_unit"], winner["gain_unit"]), (None, "ratio"))
        self.assertEqual(winner["analysis"], {"decision": None, "findings": None, "next_steps": None})
        self.assertIsNone(winner["change_summary"])
        self.assertIsNone(winner["failure_reason"])
        self.assertIsNone(failed["hypothesis"])
        self.assertEqual(failed["source_node_id"], "node-a")
        self.assertEqual(failed["rollback"], {"node_id": "root", "revision_id": "r0"})
        self.assertIsNone(failed["failure_reason"])
        with store.database(self.db) as (db, _):
            stored = db.execute("SELECT payload FROM monitor_trees").fetchone()[0]
        for marker in ("private-rollback-key", "private-context", "private-patch", "private-evidence-key",
                       "example-secret", "/private/arbitrary", "A safe finding", "Verified safe change"):
            self.assertNotIn(marker, json.dumps(saved) + stored)

    def test_loop_projection_keeps_branch_status_separate_and_filters_private_fields(self):
        value = status(
            loop={"version": "continuous-v1", "phase": "working", "reason": None, "round": 2,
                  "retry_at": None, "history": "hidden-history", "feedback": "hidden-feedback"},
            budget={"nodes": 0, "depth": 3, "parallel": 1, "analyses": 1, "wall_seconds": 59.5,
                    "gpu_seconds": 0, "model_calls": 2, "credentials": "hidden-creds"},
        )
        value["nodes"][1].update(execution_state="succeeded", analysis_state="submitted",
                                 analysis={"decision": "stop", "findings": "hidden-finding"})
        value["nodes"][2].update(execution_state="running", analysis_state="pending")
        self.ingest(value, reviewed=True)
        port = self.start()
        _, response = self.http(port, "/api/v1/tasks/task-demo/optimization-tree")
        saved = response["tree"]
        self.assertEqual((saved["state"], saved["nodes"][1]["analysis"]["decision"]), ("running", "stop"))
        self.assertEqual((saved["nodes"][2]["execution_state"], saved["nodes"][2]["analysis_state"]),
                         ("running", "pending"))
        self.assertEqual(saved["loop"], {"version": "continuous-v1", "phase": "working", "reason": None,
                                         "round": 2, "retry_at": None, "unresolved_runs": None,
                                         "unresolved_model_calls": None})
        self.assertEqual(saved["budget"]["nodes"], 0)
        self.assertEqual(saved["budget"]["gpu_seconds"], 0)
        self.assertNotIn("hidden-", json.dumps(saved))

    def test_loop_version_pins_wall_clock_and_conflicts_on_other_balances(self):
        first = status(loop={"version": "continuous-v1", "phase": "backoff", "reason": "temporary",
                             "round": 2, "retry_at": 1700000010.25},
                       budget={"model_calls": 2, "wall_seconds": 59.5})
        self.assertTrue(self.ingest(first)["accepted"])
        replay = copy.deepcopy(first)
        replay["budget"]["wall_seconds"] = 40
        self.assertFalse(self.ingest(replay)["accepted"])
        self.assertEqual(self.current()["tree"]["budget"]["wall_seconds"], 59.5)
        changed = copy.deepcopy(replay)
        changed["budget"]["model_calls"] = 1
        with self.assertRaisesRegex(schema.MonitorError, "tree_snapshot_conflict"):
            self.ingest(changed)
        changed["snapshot_cursor"] = 4
        self.assertTrue(self.ingest(changed)["accepted"])
        self.assertFalse(self.ingest(first)["accepted"])
        self.assertEqual(self.current()["tree"]["budget"]["model_calls"], 1)
        self.assertIsNone(self.current()["tree"]["budget"]["nodes"])

    def test_loop_planning_and_stopped_reconciliation_are_explicit(self):
        first = status(loop={"version": "continuous-v1", "phase": "planning_pending", "reason": "initial",
                             "round": 1, "retry_at": None})
        first["events"][0]["kind"] = "planning_pending"
        invalid = copy.deepcopy(first)
        invalid["events"][0]["run_id"] = "forged-run"
        with self.assertRaisesRegex(schema.MonitorError, "invalid_tree_events"):
            self.ingest(invalid)
        bad_version = copy.deepcopy(first)
        bad_version["loop"]["version"] = "other"
        with self.assertRaisesRegex(schema.MonitorError, "unsupported_tree_loop_version"):
            self.ingest(bad_version)
        self.assertTrue(self.ingest(first)["accepted"])
        stopped = copy.deepcopy(first)
        stopped.update(snapshot_cursor=4, state="stopped", budget=None)
        stopped["loop"].update(phase="reconcile", reason="unknown", unresolved_runs=1, unresolved_model_calls=0, pending_count=4, billing="unknown")
        self.assertTrue(self.ingest(stopped)["accepted"])
        saved = self.current()["tree"]
        self.assertEqual((saved["state"], saved["loop"]["phase"], saved["loop"]["reason"]),
                         ("stopped", "reconcile", "unknown"))
        self.assertEqual((saved["loop"]["unresolved_runs"], saved["loop"]["unresolved_model_calls"]), (1, 0))
        self.assertNotIn("pending_count", saved["loop"])
        self.assertNotIn("billing", saved["loop"])
        self.assertIsNone(saved["budget"])

    def test_unmeasured_root_is_not_projected_as_best(self):
        waiting = status(nodes=[node("root", score=None, execution_state="queued")],
                         loop={"version": "continuous-v1", "phase": "working", "reason": None,
                               "round": 1, "retry_at": None, "unresolved_runs": 0,
                               "unresolved_model_calls": 0})
        self.ingest(waiting)
        initial = self.current()["tree"]
        self.assertEqual(initial["root_node_id"], "root")
        self.assertIsNone(initial["best_node_id"])
        self.assertEqual(initial["loop"]["phase"], "working")
        waiting.update(state="exhausted", snapshot_cursor=4)
        waiting["loop"].update(phase="exhausted", reason="baseline_failed")
        waiting["nodes"][0]["execution_state"] = "failed"
        self.ingest(waiting)
        failed = self.current()["tree"]
        self.assertIsNone(failed["best_node_id"])
        self.assertEqual(failed["loop"]["reason"], "baseline_failed")

    def test_legacy_stored_reviewed_text_is_redacted_without_rewriting_snapshot(self):
        value = status()
        value["nodes"][1]["analysis"] = {"decision": "explore", "findings": "Public at the older version"}
        self.ingest(value)
        stored = self.current()["tree"]
        stored["nodes"][1].update(hypothesis="Old hypothesis", proposal_id="prior-proposal",
                                  analysis={"decision": "explore", "findings": "Older finding", "next_steps": "Old advice"})
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("UPDATE monitor_trees SET payload=?", (json.dumps(stored),))
            db.commit()
        before = self.db.read_bytes()
        visible = self.current()["tree"]
        self.assertNotIn("loop", visible)
        self.assertNotIn("budget", visible)
        self.assertIsNone(visible["nodes"][1]["analysis"]["findings"])
        self.assertIsNone(visible["nodes"][1]["proposal_id"])
        self.assertFalse(self.ingest(value)["accepted"])
        self.assertEqual(self.db.read_bytes(), before)

    def test_rejects_mixed_pages_invalid_tree_and_unproved_rollback(self):
        wrong = status()
        wrong["events"][0]["task_id"] = "another"
        orphan = status()
        orphan["nodes"][1]["parent_node_id"] = "missing"
        forged = status()
        forged["nodes"][2].update(rollback_node_id="node-a", rollback_revision_id="r0", rollback_evidence_ids=["ev"])
        empty = copy.deepcopy(forged)
        empty["nodes"][2].update(rollback_node_id="root", rollback_evidence_ids=[])
        invalid = ((wrong, "invalid_tree_events"), (orphan, "invalid_tree_parent"),
                   (forged, "invalid_tree_rollback"), (empty, "invalid_tree_rollback"))
        for value, code in invalid:
            with self.subTest(code=code), self.assertRaisesRegex(schema.MonitorError, code):
                self.ingest(value)
        self.assertFalse(self.current()["has_tree"])

    def test_register_tree_before_runs_without_aliasing_another_task(self):
        value = status(task_id="tree-only", events=[])
        value["nodes"][1].update(run_id="late-run", attempt_id="A1")
        self.export.write_text(json.dumps(value), encoding="utf-8")
        args = (self.db, self.export, "simulated", "tree-only", "main-source", "tree-demo")
        with self.assertRaisesRegex(schema.MonitorError, "task_not_found"):
            tree.import_snapshot(*args)
        with self.assertRaisesRegex(schema.MonitorError, "tree_task_mismatch"):
            tree.import_snapshot(self.db, self.export, "simulated", "task-demo", "main-source", "tree-demo",
                                 register_task=True)
        self.assertTrue(tree.import_snapshot(*args, register_task=True)["accepted"])
        self.assertFalse(tree.import_snapshot(*args)["accepted"])
        before = self.current("tree-only")["tree"]
        self.assertIsNone(before["nodes"][1]["run_id"])
        self.assertFalse(self.current("task-demo")["has_tree"])
        self.seed("late-run", "main-source", "tree-only")
        after = self.current("tree-only")["tree"]
        self.assertEqual(after["snapshot_cursor"], before["snapshot_cursor"])
        self.assertEqual((after["nodes"][1]["run_id"], after["nodes"][1]["attempt_id"]), ("late-run", "A1"))

    def test_same_origin_api_and_legacy_database_without_tree_table(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("DROP TABLE monitor_trees")
            db.commit()
        assets = self.folder / "static"
        assets.mkdir()
        (assets / "index.html").write_text("<title>Demo</title>", encoding="utf-8")
        port = self.start(assets)
        prefix = "/api/v1/tasks/"
        route = prefix + "task-demo/optimization-tree"
        status_code, old = self.http(port, route)
        self.assertEqual((status_code, old["has_tree"], old["tree"]), (200, False, None))
        fallback = prefix + quote("~run.unbound", safe="") + "/optimization-tree"
        self.assertFalse(self.http(port, fallback)[1]["has_tree"])
        self.assertEqual(self.http(port, prefix + "unknown/optimization-tree")[0], 404)
        self.assertEqual(self.http(port, route + "?cursor=1")[0], 400)
        self.assertEqual(self.http(port, route, method="POST")[0], 405)
        value = status()
        value["nodes"][1].update(run_id="first", attempt_id="A1")
        self.ingest(value)
        status_code, current = self.http(port, route)
        self.assertEqual((status_code, current["has_tree"], current["data_kind"]), (200, True, "simulated"))
        self.assertFalse(current["acceptance_eligible"])
        self.assertEqual(self.http(port, "/")[1], b"<title>Demo</title>")
        self.assertEqual(self.http(port, "/api/v1/runs?group_by=task")[0], 200)
        detail = self.http(port, "/api/v1/runs/first?attempt_id=A1")[1]
        self.assertEqual((detail["summary"]["attempt_id"], detail["selected"]["attempt_id"]), ("A2", "A1"))
        self.assertEqual(self.http(port, "/api/v1/runs/first/attempts/A1/events")[0], 200)


if __name__ == "__main__":
    unittest.main()
