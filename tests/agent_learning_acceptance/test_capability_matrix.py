"""Tests for the API Agent vs Native Codex capability comparison matrix and runtime checks."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import harness, matrix
else:
    import harness
    import matrix


class CapabilityMatrixContractTests(unittest.TestCase):
    def test_matrix_covers_all_required_dimensions_with_honest_statuses(self) -> None:
        errors = matrix.validate_matrix(matrix.CAPABILITY_MATRIX)
        self.assertEqual(errors, [])
        self.assertEqual(len(matrix.CAPABILITY_MATRIX), 9)
        for row in matrix.CAPABILITY_MATRIX:
            self.assertIn(row.api_agent_status, matrix.ALLOWED_STATUSES)
            self.assertEqual(row.native_codex_status, matrix.UNTESTED_NATIVE_REAL_GPU)
            self.assertFalse(row.native_codex_status.startswith("VERIFIED"))

    def test_readme_matrix_matches_code_one_to_one(self) -> None:
        readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
        expected_table = matrix.render_markdown_table(matrix.CAPABILITY_MATRIX)
        self.assertIn(expected_table, readme)

    def test_comparison_envelope_parity_enforces_identical_input_permissions_budget(self) -> None:
        base = matrix.ComparisonEnvelope(
            task_id="item33-compare",
            purpose="development",
            budget_tool_calls=40,
            budget_wall_seconds=120.0,
            allowed_tools=("recipe_match", "skills_read", "recipe_register", "recipe_feedback"),
            forbidden_tools=("shell_exec", "write_builtin_skills"),
            profile_sha256="a" * 64,
            software_version="1.0",
            workload_class="groupby",
            current_revision_id="r0",
            current_build_id="br0",
            workload_sha256="b" * 64,
            allow_code=True,
        )
        self.assertEqual(matrix.validate_comparison_pair(base, base), [])

        skewed = matrix.ComparisonEnvelope(
            task_id=base.task_id,
            purpose=base.purpose,
            budget_tool_calls=80,
            budget_wall_seconds=base.budget_wall_seconds,
            allowed_tools=base.allowed_tools,
            forbidden_tools=base.forbidden_tools,
            profile_sha256=base.profile_sha256,
            software_version=base.software_version,
            workload_class=base.workload_class,
            current_revision_id=base.current_revision_id,
            current_build_id=base.current_build_id,
            workload_sha256=base.workload_sha256,
            allow_code=base.allow_code,
        )
        self.assertEqual(
            matrix.validate_comparison_pair(base, skewed),
            ["envelope_mismatch:budget_tool_calls"],
        )


class AgentRuntimeCapabilityTests(unittest.TestCase):
    def test_instruction_scope_blocks_host_global_paths_and_preserves_builtin_skills(self) -> None:
        scoped = harness.assemble_scoped_instructions(
            "Root policy: verify before adopting.",
            "Module rule: only touch target file.",
        )
        self.assertEqual(len(scoped), 2)
        for bad_path in ("~/.codex/config.toml", "~/.hermes/skills", "/etc/codex/rules"):
            with self.assertRaises(ValueError):
                harness.assemble_scoped_instructions(f"Read {bad_path}", "Module rule")

    def test_plan_updates_do_not_overwrite_user_steering(self) -> None:
        tx = harness.SessionTranscript(scoped_instructions=("root", "module"))
        tx.steer("Do not modify built-in skills.")
        tx.update_plan(["step 1: match", "step 2: read"])
        tx.update_plan(["step 1: retest", "step 2: feedback"])
        self.assertEqual(tx.user_steers, ["Do not modify built-in skills."])
        self.assertEqual(tx.agent_plan, ["step 1: retest", "step 2: feedback"])

    def test_two_compactions_preserve_pairing_and_steering_and_fault_fails(self) -> None:
        tx = harness.SessionTranscript(scoped_instructions=("root", "module"))
        tx.steer("Keep baseline invariant pinned.")
        tx.update_plan(["profile", "match", "retest"])
        for idx in range(5):
            tx.add_tool_pair(f"call-{idx}", "skills_read", f"row-{idx}\n" * 5)

        compacted = harness.compact_twice(tx, keep_last_pairs=2)
        self.assertEqual(harness.verify_pairing_and_steering(tx, compacted), [])
        self.assertEqual(
            [e["call_id"] for e in compacted.events if e["kind"] == "tool_call"],
            ["call-3", "call-4"],
        )

        broken = harness.compact_twice(
            tx,
            keep_last_pairs=2,
            faults=harness.FaultFlags(break_compaction_pairing_or_steering=True),
        )
        errors = harness.verify_pairing_and_steering(tx, broken)
        self.assertIn("steering_lost_during_compaction", errors)
        self.assertIn("broken_tool_call_result_pairing", errors)

    def test_interrupt_and_restart_recovers_confirmed_fences_stale_and_forces_rematch(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_sha = harness.canonical_digest({"device": "cpu"})
            store = harness.ExperienceStore(root / "library")
            store.add_recipe(
                skill_id="exp-restart",
                version="1",
                description="Restart test recipe",
                reason="Matched profile.",
                content="Check baseline first.",
                profile_sha256=profile_sha,
                software_version="1.0",
                workload_class="groupby",
                source_ref="a" * 64,
                status="active",
            )
            ws = harness.AttemptWorkspace(root, "attempt-restart")
            ctx = {
                "task_id": "t-restart",
                "run_id": "r-restart",
                "attempt_id": "attempt-restart",
                "state_dir": str(root / "state"),
                "experience": {
                    "purpose": "development",
                    "profile_sha256": profile_sha,
                    "software_version": "1.0",
                    "workload_class": "groupby",
                },
                "cancelled": lambda: False,
                "resolve_evidence": ws.resolve_evidence,
            }
            be = harness.create_backend(ctx, store=store)
            self.assertTrue(be.call("recipe_match", {})["ok"])
            self.assertTrue(be.call("skills_read", {"skill_id": "recipe:exp-restart"})["ok"])

            tx = harness.SessionTranscript(scoped_instructions=("root", "module"))
            tx.pending_requests = {
                "req-confirmed": {"status": "confirmed"},
                "req-inflight": {"status": "pending"},
            }
            recovered = harness.interrupt_and_restart(tx, be)
            self.assertEqual(recovered.pending_requests["req-confirmed"]["status"], "confirmed")
            self.assertEqual(
                recovered.pending_requests["req-inflight"]["status"],
                "fenced_stale_on_restart",
            )

            blocked = be.call("skills_read", {"skill_id": "recipe:exp-restart"})
            self.assertFalse(blocked["ok"])
            self.assertEqual(blocked["error"]["code"], "not_found")

            self.assertTrue(be.call("recipe_match", {})["ok"])
            self.assertTrue(be.call("skills_read", {"skill_id": "recipe:exp-restart"})["ok"])

    def test_long_output_truncation_hash_and_bounded_reread(self) -> None:
        lines = [f"line-{i}: metric={i * 2}" for i in range(1, 51)]
        full_text = "\n".join(lines)
        bounded = harness.format_bounded_output(full_text, max_chars=120, start_line=1)
        self.assertTrue(bounded["truncated"])
        self.assertEqual(bounded["total_lines"], 50)
        self.assertEqual(len(bounded["content_sha256"]), 64)
        self.assertEqual(
            harness.reread_lines(full_text, 10, 12),
            "line-10: metric=20\nline-11: metric=22\nline-12: metric=24",
        )

    def test_parallel_reads_allowed_while_conflicting_or_stale_writes_fenced(self) -> None:
        repo = harness.RepoCoordinator(revision_id="r0")
        read_res = repo.parallel_read(["reader-1", "reader-2"])
        self.assertTrue(read_res["allowed"])
        self.assertEqual(read_res["concurrent_readers"], 2)

        stale = repo.propose_write("writer-stale", expected_revision_id="r-old", new_revision_id="r1")
        self.assertFalse(stale["accepted"])
        self.assertEqual(stale["error"], "stale_revision")

        accepted = repo.propose_write("writer-1", expected_revision_id="r0", new_revision_id="r1")
        self.assertTrue(accepted["accepted"])
        conflict = repo.propose_write("writer-2", expected_revision_id="r0", new_revision_id="r2")
        self.assertFalse(conflict["accepted"])
        self.assertEqual(conflict["error"], "stale_revision")

        for step in ("build", "verify", "fast_check", "timing", "normal_check"):
            repo.record_step(step)
        self.assertTrue(repo.has_valid_verification_order())

    def test_tree_branch_isolation_blocks_sibling_raw_transcripts_and_secrets(self) -> None:
        clean_tree = harness.TreeBranchIsolationHarness()
        clean_tree.create_branch("branch-a", "summary-0", "SIBLING_RAW_TRANSCRIPT_A", "SECRET_A")
        clean_tree.create_branch("branch-b", "summary-0", "own-transcript-b", "SECRET_B")
        vis_b = clean_tree.context_visible_to("branch-b")
        self.assertEqual(vis_b["sibling_transcripts"], {})
        self.assertNotIn("SIBLING_RAW_TRANSCRIPT_A", str(vis_b))

        leaky_tree = harness.TreeBranchIsolationHarness(
            faults=harness.FaultFlags(allow_cross_task_private_or_sibling_leak=True)
        )
        leaky_tree.create_branch("branch-a", "summary-0", "SIBLING_RAW_TRANSCRIPT_A", "SECRET_A")
        leaky_tree.create_branch("branch-b", "summary-0", "own-transcript-b", "SECRET_B")
        vis_leaky = leaky_tree.context_visible_to("branch-b")
        self.assertIn("branch-a", vis_leaky["sibling_transcripts"])


if __name__ == "__main__":
    unittest.main()
