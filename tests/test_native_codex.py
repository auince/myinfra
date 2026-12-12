"""Offline invariants only. No binary, model, service or package installation in discovery."""

from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest

from integration.native_codex import isolation, launch, run as runner

MODULE = Path(__file__).resolve().parents[1] / "integration/native_codex"


class PolicyTests(unittest.TestCase):
    def test_requires_explicit_selection(self):
        p = subprocess.run([sys.executable, "-IBS", MODULE / "run.py"], capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn(b"--native", p.stderr)

    def test_published_dependency_lock(self):
        path = MODULE / "requirements.lock"
        isolation.checked(path, isolation.LOCK)
        self.assertEqual(len(path.read_text().splitlines()), 28)

    def test_unverified_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "requirements.txt").write_bytes(b"wrong lock")
            with self.assertRaises(ValueError):
                isolation.wheels_copy(root, root / "stage")
            self.assertFalse((root / "stage").exists())
            with self.assertRaises(ValueError):
                isolation.checked(root / "requirements.txt", isolation.BINARY)

    def test_config(self):
        with tempfile.TemporaryDirectory() as temp:
            scope = Path(temp)
            (scope / "codex").mkdir()
            launch.configure(scope, Path("/test/runtime/bin/python3.11"), 50001)
            cfg = tomllib.loads((scope / "codex/config.toml").read_text())
            self.assertEqual(cfg["sandbox_mode"], "read-only")
            self.assertEqual(cfg["web_search"], "disabled")
            self.assertFalse(any(cfg["features"].values()))
            self.assertFalse(cfg["analytics"]["enabled"])
            model = cfg["model_providers"][cfg["model_provider"]]
            self.assertEqual(model["base_url"], "http://127.0.0.1:50001/v1")
            self.assertFalse(model["requires_openai_auth"])
            self.assertNotIn("env_key", model)
            self.assertEqual(list(cfg["mcp_servers"]), ["myinfra"])
            service = cfg["mcp_servers"]["myinfra"]
            self.assertEqual(service["enabled_tools"], ["skills_list", "skills_read"])
            self.assertEqual(service["args"], ["-IBS", "service.py"])

    def test_environment_and_seatbelt(self):
        scope = Path("/test/scope")
        self.assertEqual(set(isolation.environment(scope)),
                         {"LANG", "PATH", "HOME", "TMPDIR", "CODEX_HOME", "CFFIXED_USER_HOME"})
        py = Path("/test/runtime/bin/python3.11")
        profile = isolation.profile(Path("/app/codex"), py, scope, 50001)
        self.assertIn("(deny default)", profile)
        self.assertNotIn("mach-lookup", profile)
        self.assertEqual(profile.count("network-"), 1)
        self.assertIn('(remote tcp "localhost:50001")', profile)
        self.assertNotIn('(subpath "/test/scope/work")', profile)
        for cli, port in [(Path('/app/"'), 1), (Path("/app/codex"), 0)]:
            with self.assertRaises(ValueError):
                isolation.profile(cli, py, scope, port)

    def test_read_only_exec(self):
        args = runner.command(["client"])
        self.assertEqual(args[:4], ["client", "exec", "--sandbox", "read-only"])
        self.assertIn("--strict-config", args)
        self.assertIn("--ignore-rules", args)
        self.assertNotIn("--trust", args)
        self.assertNotIn("resume", args)

    def test_stop_requires_matching_exit_and_diagnostic(self):
        message = b"Failed to synchronize managed preferences"
        self.assertEqual(runner.classify(1, message), "managed_preferences")
        self.assertEqual(runner.classify(0, message), "different_stop")
        self.assertEqual(runner.classify(1, b"different"), "different_stop")

    def test_preflight_does_not_count_as_model_request(self):
        with tempfile.TemporaryDirectory() as temp:
            scope = Path(temp)
            self.assertEqual(runner.counters(scope, runner.Listener),
                             dict(connections=0, responses_requests=0,
                                  service_children=0, stdio_starts=0, tool_calls=0))
            (scope / "state").mkdir()
            (scope / "state/observer").write_text("child\nstdio\ntool\n")
            report = runner.counters(scope, runner.Listener)
            self.assertEqual((report["service_children"], report["stdio_starts"], report["tool_calls"]),
                             (1, 1, 1))
