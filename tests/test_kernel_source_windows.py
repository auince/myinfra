"""Adaptive, attested source previews. No network, compilation, or device work."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import observe, planner
from agent_framework.pilots.kernel_loop import source_windows as windows

A, B, C = (f"vllm/v1/worker/{name}.py" for name in "abc")
PAD = "# retained source\n" * 75
LEFT = "def left():\n    return 17\n"
RIGHT = "def right():\n    return 28\n"
TEXT = LEFT + PAD + "# HIDDEN_CANARY\n" + PAD + RIGHT


def read(files, **kwargs):
    return {
        "action": "read",
        "diagnosis": "check",
        "rationale": "inspect",
        "files": files,
        **kwargs,
    }


def change(name=A, old="return 17", new="return 19"):
    return {"file": name, "edits": [{"old": old, "new": new}]}


def edit(*changes):
    fields = changes[0] if len(changes) == 1 else {"changes": list(changes)}
    return {"action": "edit", "diagnosis": "check", "rationale": "edit", **fields}


class Windows(unittest.TestCase):
    def test_literal_lookup_preserves_complete_original_lines_and_offsets(self):
        lines = [f"# line {i} 中文\r\n" for i in range(150)]
        lines[60] = "# literal .* [a+b] (?:)\r\n"
        lines[120] = "# literal .* [a+b] (?:)\r\n"
        lines[145] = "# literal .* [a+b] (?:)\r\n"
        row = windows.project({A: "".join(lines)}, {A: [".* [a+b]", "(?:)", "not_here"]})[A]
        self.assertEqual(row["line_count"], len(lines))
        self.assertTrue(row["truncated"])
        self.assertTrue(row["more_matching_lines"])
        self.assertEqual(row["unmatched_literals"], 1)
        self.assertEqual(len(row["windows"]), 2)
        for wanted, span in zip((60, 120), row["windows"], strict=True):
            first, last = span["start_line"] - 1, span["end_line"]
            self.assertLessEqual(first, wanted)
            self.assertLess(wanted, last)
            self.assertLessEqual(last - first, windows.RADIUS * 2 + 1)
            self.assertEqual(span["text"], "".join(lines[first:last]))
        with self.assertRaisesRegex(ValueError, windows.NO_MATCH):
            windows.project({A: "plain source"}, {A: [".*"]})

    def test_small_whole_file_is_not_truncated(self):
        text = "a = 3\nb = 4"
        row = windows.project({A: text}, {A: ["a", "b"]})[A]
        self.assertFalse(row["truncated"])
        self.assertEqual(row["windows"], [{"start_line": 1, "end_line": 2, "text": text}])

    def test_window_and_combined_limits(self):
        padding = ("#" + "x" * 97 + "\n") * 60
        text = padding + (("# tag1\n" + padding + "# tag2\n" + padding) * 2)
        view = windows.project(
            {path: text for path in (A, B, C)}, {path: ["tag1", "tag2"] for path in (A, B, C)}
        )
        stats = windows.stats(view)
        self.assertEqual(stats["windows"], windows.MAX_HITS * windows.MAX_LITERALS)
        self.assertLessEqual(stats["visible_chars"], windows.MAX_CHARS)
        for row in view.values():
            for span in row["windows"]:
                self.assertLessEqual(len(span["text"]), windows.MAX_WINDOW_CHARS)
        for files in (
            {A: "x" * windows.MAX_WINDOW_CHARS + "!"},
            {A: "!", B: "x" * windows.MAX_CHARS},
        ):
            with self.assertRaisesRegex(ValueError, windows.TOO_LARGE):
                windows.project(files, {A: ["!"]})

    def test_bad_focus_never_fetches_a_file(self):
        bad = [
            ([A], None),
            ([A], {}),
            ([A], {B: ["f"]}),
            ([A], {A: "f"}),
            ([A], {A: []}),
            ([A], {A: ["f", "f"]}),
            ([A, B, C], {A: ["a", "b", "c"], B: ["d", "e", "f"], C: ["g"]}),
            ([A], {A: ["a", "b", "c", "d"]}),
            ([A, A], {A: ["x"]}),
            ([A, B, C, "other"], {A: ["x"]}),
            (True, {A: ["x"]}),
            ([{}], {A: ["x"]}),
            ([A], {A: [["x"]]}),
        ]
        bad.extend(([A], {A: [t]}) for t in (True, None, "", " ", "x" * 97, "a\n", "\x00"))
        with patch.object(planner, "fetch", side_effect=AssertionError):
            for paths, focus in bad:
                with self.subTest(focus=focus), self.assertRaisesRegex(ValueError, windows.INVALID):
                    planner._read_sources(None, {}, read(paths, focus=focus), True)


class Adaptive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.index = {}
        self.write(A, TEXT)
        self.prompts = []
        self.focus_left = read([A], focus={A: ["def left"]})
        self.focus_right = read([A], focus={A: ["def right"]})
        self.enterContext(redirect_stdout(StringIO()))

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(text.encode())
        self.index[name] = observe.sha(path)

    def request(self, *answers, adaptive=True, max_files=1):
        def ask(prompt, dest):
            response = json.dumps(answers[len(self.prompts)])
            self.prompts.append(prompt)
            observe.save(dest / "proposal.json", {"text": response})
            return response

        return planner.propose(
            self.root,
            self.root,
            self.index,
            {},
            {"kernels": []},
            [],
            1,
            ask,
            adaptive=adaptive,
            staged=True,
            max_files=max_files,
        )

    def state(self, i):
        return json.loads(self.prompts[i].splitlines()[-1])

    def test_latest_window_only_full_preflight_and_private_stats(self):
        target = edit(change(A, "return 28", "return 29"))
        with patch.object(planner, "_preflight", wraps=planner._preflight) as check:
            result, req = self.request(self.focus_left, self.focus_right, edit(change()), target)
        self.assertEqual(result, target)
        self.assertEqual(req.name, "round1-call4")
        check.assert_called_once_with(TEXT, target["edits"])
        self.assertIn('"focus"', self.prompts[0])
        self.assertNotIn('"focus"', self.prompts[-1])
        self.assertNotIn("return 28", self.prompts[1])
        self.assertNotIn("return 17", self.prompts[2])
        self.assertEqual(self.state(-1)["error"], windows.OUTSIDE)
        self.assertNotIn("HIDDEN_CANARY", "".join(self.prompts))
        journal = (self.root / "journal.jsonl").read_text()
        rows = [
            r for r in map(json.loads, journal.splitlines()) if r["event"] == "agent.source_windows"
        ]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["source_chars"], len(TEXT))
            self.assertEqual(row["windows"], 1)
            self.assertLess(row["visible_chars"], len(TEXT))
        for private in (A, "left", "right", "HIDDEN_CANARY"):
            self.assertNotIn(private, journal)

    def test_unknown_hidden_anchor_and_cross_window_anchor_are_rejected(self):
        both = read([A], focus={A: ["def left", "def right"]})
        hidden = edit(change(A, "HIDDEN_CANARY", "CHANGED"))
        spans = edit(change(A, TEXT, LEFT))
        expected = edit(change())
        result, _ = self.request(both, hidden, spans, expected)
        self.assertEqual(result, expected)
        self.assertEqual([self.state(i)["error"] for i in (2, 3)], [windows.OUTSIDE] * 2)
        self.assertNotIn("HIDDEN_CANARY", "".join(self.prompts))

    def test_exact_anchor_must_be_unique_across_hidden_text(self):
        self.write(A, TEXT.replace("return 28", "return 17"))
        target = edit(change(A, LEFT, LEFT.replace("17", "20")))
        result, _ = self.request(self.focus_left, edit(change()), target)
        self.assertEqual(result, target)
        self.assertEqual(self.state(-1)["error"], "anchor must occur exactly once")

    def test_switch_to_full_read_restores_visibility(self):
        target = edit(change())
        result, _ = self.request(self.focus_right, read([A]), target)
        self.assertEqual(result, target)
        self.assertEqual(self.state(-1)["source"][A], TEXT)

    def test_failed_reselection_revokes_all_old_context(self):
        missing = read([A], focus={A: ["MISSING_CANARY"]})
        with self.assertRaises(planner.PreflightError):
            self.request(self.focus_left, missing, edit(change()))
        self.assertEqual(len(self.prompts), 3)
        self.assertNotIn("source", self.state(-1))
        self.assertNotIn("plan", self.state(-1))
        self.assertEqual(self.state(-1)["error"], windows.NO_MATCH)
        self.assertNotIn("MISSING_CANARY", "".join(self.prompts))

    def test_joint_edit_across_large_attested_sources(self):
        originals = {path: TEXT + PAD * 60 for path in (A, B, C)}
        for name, text in originals.items():
            self.write(name, text)
        with self.assertRaisesRegex(ValueError, "source request too large"):
            planner.fetch(self.root, self.index, list(originals))
        focus = read([A, B, C], focus={A: ["def left"], B: ["def right"], C: ["def left"]})
        hidden = edit(change(), change(B), change(C))
        joint = edit(change(), change(B, "return 28", "return 42"), change(C))
        with patch.object(planner, "_preflight", wraps=planner._preflight) as check:
            result, _ = self.request(focus, hidden, joint, max_files=3)
        self.assertEqual(result, joint)
        self.assertEqual(self.state(-1)["error"], windows.OUTSIDE)
        self.assertLess(len(self.prompts[-1]), windows.MAX_CHARS)
        for call in check.call_args_list:
            self.assertEqual(call.args[0], originals[A])

    def test_mixed_focused_and_full_joint_edit(self):
        self.write(B, RIGHT)
        mixed = read([A, B], focus={A: ["left"]})
        target = edit(change(), change(B, "return 28", "return 22"))
        result, _ = self.request(mixed, target, max_files=2)
        self.assertEqual(result, target)
        self.assertEqual(self.state(1)["source"][B], RIGHT)
        self.assertTrue(self.state(1)["source"][A]["truncated"])

    def test_repeated_read_cannot_extend_four_call_budget(self):
        with (
            patch.object(planner, "fetch", wraps=planner.fetch) as check,
            self.assertRaises(planner.PreflightError),
        ):
            self.request(*[self.focus_left] * 4)
        self.assertEqual(check.call_count, 3)
        self.assertIn("Final call", self.prompts[-1])

    def test_whole_file_scanned_before_any_slice_is_sent(self):
        self.write(A, TEXT + 'password="SECRET_CANARY"\n')
        with self.assertRaisesRegex(PermissionError, "^sensitive prompt content$"):
            self.request(self.focus_left)
        self.assertEqual(len(self.prompts), 1)
        self.assertNotIn("SECRET_CANARY", (self.root / "journal.jsonl").read_text())

    def test_whole_file_digest_checked_even_on_hidden_changes(self):
        (self.root / A).write_text(TEXT + "# changed only at end\n")
        with self.assertRaises(planner.PreflightError):
            self.request(*[self.focus_left] * 3)
        self.assertEqual(self.state(1)["error"], "source drift")
        self.assertNotIn("source", self.state(1))

    def test_unattested_path_rejected_without_expanding_catalog(self):
        other = read([B], focus={B: ["left"]})
        result, _ = self.request(other, self.focus_left, edit(change()))
        self.assertEqual(result, edit(change()))
        self.assertEqual(self.state(1)["error"], "unattested source")
        self.assertEqual(self.state(1)["catalog"], [A])

    def test_legacy_prompt_and_full_source_unchanged(self):
        target = edit(change())
        result, _ = self.request(read([A]), target, adaptive=False)
        self.assertEqual(result, target)
        self.assertNotIn('"focus"', self.prompts[0])
        self.assertEqual(self.state(1)["source"], {A: TEXT})
