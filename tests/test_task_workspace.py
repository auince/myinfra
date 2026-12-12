"""CPU-only regression tests for the controller and the non-executable preview."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from agent_framework.harness import task_sandbox as sandbox
from agent_framework.harness import workspace as workspace


def preview(receipt, **options):
    args = dict(task_root=receipt["task_root"], profile=None, devices=(), command=["simulate"],
                job_id=receipt["job_id"], dry_run=True)
    return sandbox.build_task_sandbox_command(**{**args, **options})


def cli(args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = sandbox.main(args)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("unexpected process")))
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.other = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.tmp = Path(self.enterContext(TemporaryDirectory())).resolve()

    def create(self, name="sample", run="first", attempt="one", base=None, **options):
        return workspace.init_task(base or self.base, name, run_id=run, attempt_id=attempt,
                                   local_tmp_root=self.tmp, **options)

    def configure(self, receipt, engine="codex", **options):
        return workspace.setup_home(receipt["task_root"], engine, job_id=receipt["job_id"], **options)

    def test_no_shared_files_across_work_roots_tasks_runs_or_attempts(self):
        jobs = [self.create(), self.create(base=self.other), self.create(name="other"),
                self.create(run="second"), self.create(attempt="two")]
        self.assertEqual(len({j["job_id"] for j in jobs}), len(jobs))
        for key in ("local_tmp", "build", "home", "ipc", "logs", "output", "formulation_dir"):
            for job in jobs:
                directory = Path(job[key])
                self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
                self.assertFalse((directory / "previous").exists())
                (directory / "previous").write_text(job["job_id"])
        for job in jobs:
            self.assertEqual(job["owner_uid"], os.geteuid())
            self.assertEqual(job["site_ref"], workspace.load_profile()["site_ref"])
            self.assertEqual(Path(job["task_root"] + "_formulation"), Path(job["formulation_dir"]))
            self.assertIsNone(json.loads((Path(job["ws"]) / "FINAL.json").read_text())["latest_check_ref"])

    def test_single_environment_and_readonly_coverage(self):
        job = self.create(max_jobs=2)
        self.configure(job)
        spec = preview(job, gpus="0,1")
        self.assertFalse(spec["executable"])
        self.assertIsNone(spec["lease"])
        argv = spec["argv"]
        env = {argv[i+1]: argv[i+2] for i, token in enumerate(argv) if token == "--setenv"}
        exports = [shlex.split(line)[1].split("=", 1)
                   for line in Path(job["sandbox_env"]).read_text().splitlines()]
        self.assertEqual(dict(exports), env)
        self.assertEqual(env["MAX_JOBS"], "2")
        self.assertEqual(env["CCACHE_DIR"], env["MYINFRA_JOB_BUILD"] + "/ccache")
        self.assertTrue((Path(job["build"]) / "ccache").is_dir())
        mounts = {argv[i+1]: (token, argv[i+2]) for i, token in enumerate(argv)
                  if token in ("--bind", "--ro-bind")}
        self.assertEqual(mounts[job["local_tmp"]], ("--bind", env["TMPDIR"]))
        self.assertEqual(mounts[job["home"]], ("--bind", env["HOME"]))
        self.assertEqual(mounts[job["output"]], ("--bind", env["MYINFRA_JOB_OUTPUT"]))
        self.assertEqual(mounts[job["build"]], ("--bind", env["MYINFRA_JOB_BUILD"]))
        for name in ("inputs", "baseline", "bench", "numerics", "task", "targets/reference", "runs/final"):
            self.assertEqual(mounts[str(Path(job["ws"]) / name)][0], "--ro-bind")
        for name in (job["ws"], job["harness"], job["sandbox_env"], *workspace.load_profile()["readonly_paths"]):
            self.assertEqual(mounts[name][0], "--ro-bind")
        self.assertNotIn(job["formulation_dir"], json.dumps(spec))
        self.assertNotIn(job["task_root"], mounts)
        self.assertNotIn("/dev/shm", mounts)
        self.assertEqual(argv[argv.index("/dev/shm")-1], "--tmpfs")
        for option in ("--unshare-net", "--unshare-ipc", "--unshare-pid", "--clearenv"):
            self.assertIn(option, argv)
        self.assertNotIn("--dev-bind", argv)

    def test_wrong_receipt_site_version_and_dirty_reuse(self):
        job, other = self.create(), self.create(base=self.other)
        with self.assertRaises(PermissionError):
            workspace.setup_home(job["task_root"], "api", job_id=other["job_id"])
        self.configure(job)
        dirty = Path(job["ws"]) / "vllm" / "keep"
        dirty.write_text("previous")
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(dirty.read_text(), "previous")
        profile = workspace.load_profile()
        profile["repos"]["vllm"]["commit"] = "0" * 40
        with self.assertRaises(PermissionError):
            preview(job, profile=profile)
        receipt = Path(job["task_root"]) / "job.json"
        receipt.write_text(json.dumps({**json.loads(receipt.read_text()), "site_ref": "other@rev"}))
        with self.assertRaises(PermissionError):
            preview(job)

    def test_invalid_names_quotas_and_path_substitution(self):
        for name in ("../escape", "x/y", "hidden_formulation", "x\n", ""):
            with self.assertRaises(ValueError):
                self.create(name)
        for i, limit in enumerate((0, -2, True, "3", workspace.load_profile()["max_jobs_default"] + 1)):
            with self.assertRaises(ValueError):
                self.create(attempt=str(i), max_jobs=limit)
        job = self.create()
        self.configure(job)
        bench = Path(job["ws"]) / "bench"
        bench.rename(bench.with_name("before"))
        bench.symlink_to(job["formulation_dir"])
        with self.assertRaises(PermissionError):
            preview(job)

    def test_concurrent_claim_and_interrupted_setup(self):
        def attempt(_):
            try:
                return self.create()
            except FileExistsError:
                return None
        with ThreadPoolExecutor(4) as pool:
            successes = list(filter(None, pool.map(attempt, range(4))))
        self.assertEqual(len(successes), 1)
        job = successes[0]
        with patch.object(workspace, "_engine_config", side_effect=OSError):
            with self.assertRaises(OSError):
                self.configure(job)
        with self.assertRaises(OSError):
            self.configure(job)
        with self.assertRaises(OSError):
            preview(job)
        retry = self.create(attempt="retry")
        self.configure(retry)
        self.assertTrue(preview(retry)["dry_run"])

    def test_no_payload_or_ambient_secret_in_preview_and_cli_errors(self):
        job = self.create()
        self.configure(job)
        marker = "SYNTHETIC_" + uuid4().hex
        base = [job["task_root"], "--job-id", job["job_id"]]
        payload = ["--", "sample", marker]
        with patch.dict(os.environ, {"OPENAI_API_KEY": marker, "SSH_AUTH_SOCK": marker,
                                     "PREP": "1", "SANDBOX_NET": "host"}):
            for args in (["--dry-run", *base, *payload], [*base, "--dry-run", *payload]):
                code, out, err = cli(args)
                self.assertEqual(code, 0)
                self.assertNotIn(marker, out + err)
                self.assertIn("--unshare-net", json.loads(out)["argv"])
            for args in (base + payload, base + ["--dry-run", marker], base + ["--", "--dry-run"],
                         base + ["--dry-run", "--env", "KEY=" + marker, *payload],
                         base + ["--dry-run", "--env-file", marker, *payload],
                         base + ["--dry-run", "--profile", marker, *payload]):
                code, out, err = cli(args)
                self.assertEqual(code, 2)
                self.assertNotIn(marker, out + err)

    def test_overrides_never_grant_access(self):
        job = self.create()
        self.configure(job)
        for option in (dict(dry_run=False), dict(ipc_mode="shared"), dict(net_mode="host"),
                       dict(prep=True), dict(devices=[{"index": 0}]), dict(gpus="0,2"),
                       dict(local_tmp=self.tmp), dict(env_file=self.tmp / ".env"),
                       dict(extra_env={"MAX_JOBS": "99"})):
            with self.subTest(option=option), self.assertRaises(PermissionError):
                preview(job, **option)

    def test_engine_home_empty_and_one_shot(self):
        jobs = [self.create(engine) for engine in ("codex", "api")]
        for job in jobs:
            with self.assertRaises(PermissionError):
                self.configure(job, skills_src=self.other, skill_names=["sample"])
            self.configure(job, job["task_id"])
            for name in workspace.skill_roots(job["task_id"]):
                self.assertFalse(list((Path(job["home"]) / name).iterdir()))
            with self.assertRaises(FileExistsError):
                self.configure(job)
            self.assertTrue(preview(job)["dry_run"])
        (Path(jobs[0]["home"]) / "skills/old").write_text("previous")
        with self.assertRaises(PermissionError):
            preview(jobs[0])
        self.assertTrue(preview(jobs[1])["dry_run"])

    def test_mount_swap_and_environment_drift_are_rejected(self):
        a, b = self.create(), self.create(base=self.other)
        self.configure(a)
        self.configure(b)
        backup = self.base / "backup"
        Path(a["build"]).rename(backup)
        Path(b["build"]).rename(a["build"])
        with self.assertRaises(PermissionError):
            preview(a)
        Path(a["build"]).rename(b["build"])
        backup.rename(a["build"])
        Path(a["sandbox_env"]).write_text("export MAX_JOBS=99\n")
        with self.assertRaises(PermissionError):
            preview(a)
        self.assertTrue(preview(b)["dry_run"])

    def test_scoped_bundle_duplicated_exactly_then_revoked_on_new_attempt(self):
        first = self.create()
        second = self.create(attempt="two")
        files = {"index.json": b"[]", "example/SKILL.md": b"synthetic",
                 "example/scripts/sample.py": b"# no execution"}
        def provider(scope):
            self.assertEqual(scope["site_ref"], first["site_ref"])
            self.assertEqual(scope["job_id"], first["job_id"])
            return dict(scope=scope, files=files)
        self.configure(first, skill_provider=provider)
        self.configure(second)
        for folder in workspace.skill_roots("codex"):
            dest = Path(first["home"]) / folder
            observed = {str(p.relative_to(dest)): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
            self.assertEqual(observed, files)
            self.assertEqual(list((Path(second["home"]) / folder).iterdir()), [])
        self.assertTrue(preview(first)["dry_run"])
        self.assertNotIn(first["home"], json.dumps(preview(second)))

    def test_skill_bundle_rejects_wrong_scope_bad_paths_and_missing_index(self):
        for i, (scope_change, files) in enumerate((
            ({"task_id": "other"}, {"index.json": b"[]"}),
            ({"site_ref": "unknown@rev"}, {"index.json": b"[]"}),
            ({"engine": "api"}, {"index.json": b"[]"}),
            ({}, {"index.json": b"[]", "../escape": b"bad"}),
            ({}, {"unindexed/SKILL.md": b"bad"}),
        )):
            job = self.create(attempt=str(i))
            def provider(scope):
                return dict(scope={**scope, **scope_change}, files=files)
            with self.assertRaises((PermissionError, ValueError)):
                self.configure(job, skill_provider=provider)
            self.assertFalse(list(Path(job["home"]).iterdir()))
            with self.assertRaises(OSError):
                preview(job)

    def test_mock_checkout_requires_sha_branch_and_clean_state(self):
        sha = "a" * 40
        spec = dict(path=str(self.base / "source"), commit=sha)
        for i, (head, branch, status) in enumerate((
            ("f" * 40, "opt", ""), (sha, "wrong", ""), (sha, "opt", " M changed"),
            (sha, "opt", "?? untracked"), (sha, "opt", ""),
        )):
            ref = self.base / f"ref{i}"
            candidate = self.base / f"candidate{i}"
            answers = ["", "", sha, "HEAD", "", "", "", head, branch, status]
            with patch.object(workspace, "host_cmd", side_effect=answers):
                if i == 4:
                    record = workspace._clone_task_repo("example", spec, ref, candidate)
                    self.assertEqual(record["commit"], sha)
                else:
                    with self.assertRaises(PermissionError):
                        workspace._clone_task_repo("example", spec, ref, candidate)
            with self.assertRaises(FileExistsError):
                workspace._clone_task_repo("example", spec, ref, candidate)

    def test_python_extension_link_and_native_skip(self):
        pkg = self.base / "vllm"
        pkg.mkdir()
        extension = pkg / "example.abi3.so"
        extension.write_bytes(b"synthetic")
        expected = "vllm/example.abi3.so"
        for native in (False, True):
            ref = self.tmp / f"ref{native}"
            candidate = self.tmp / f"candidate{native}"
            spec = dict(path=str(self.base), commit="a" * 40)
            answers = ["", "", spec["commit"], "HEAD", "", "", "", spec["commit"], "opt", ""]
            with patch.object(workspace, "host_cmd", side_effect=answers):
                workspace._clone_task_repo("vllm", spec, ref, candidate, native=native)
            link = candidate / expected
            if native:
                self.assertFalse(link.exists())
            else:
                self.assertFalse(os.path.isabs(os.readlink(link)))
                self.assertEqual(link.resolve(), extension)
                link.unlink()
                link.symlink_to(self.tmp)
                with self.assertRaises(PermissionError):
                    workspace.link_vllm_abi3_extensions(self.base, candidate)
