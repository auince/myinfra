"""Offline checks of replay capture against synthetic source and data."""

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import capture_replay_bundle as replay


class ReplayBundleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.repo = self.root / "source"
        self.repo.mkdir()
        self.env = {"PATH": os.defpath, "HOME": str(self.root), "GIT_CONFIG_NOSYSTEM": "1"}

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args], env=self.env,
                                       stderr=subprocess.DEVNULL, text=True).strip()

    def init_repo(self):
        self.git("init", "-b", "main")
        source = self.repo / "pyproject.toml"
        source.write_text("old\n")
        self.git("add", ".")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", "base")
        return source

    def test_private_capture(self):
        source = self.init_repo()
        source.write_text("new\n")
        data = self.root / "data"
        data.mkdir()
        sample = data / "messages.jsonl"
        sample.write_bytes(b"{}\n{}")
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text('{"bos_token_id": 3, "hf_token": "canary"}')
        (model / "part.safetensors").write_bytes(b"weights")
        manifest = self.root / "run.json"
        manifest.write_text('{"steps": 5, "provider": {"api_key": "canary"}, "url": "https://u:canary@host/"}')
        gpu = self.root / "nvidia-smi"
        gpu.write_text('#!/bin/sh\necho "Key Rotation $*"\n')
        gpu.chmod(0o700)
        self.env["PATH"] = str(self.root) + os.pathsep + os.defpath
        out = self.root / "bundle.json"
        out.write_text("prior")
        out.chmod(0o644)
        subprocess.run([
            sys.executable, replay.__file__, "--out", out, "--manifest", manifest,
            "--run-dir", self.root, "--repo", f"trl={self.repo}", "--model", model,
            "--data", data, "--python", sys.executable, "--devices", "0,1",
            "--launch-cmd", "MYINFRA_API_KEY=canary train --steps 5 --token 'canary value'",
        ], env={**self.env, "MYINFRA_EXECUTION_MODE": "isolated", "MYINFRA_API_KEY": "canary",
                "MYINFRA_TOKEN": "canary", "OTHER": "canary"}, check=True)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        text = out.read_text()
        self.assertNotIn("canary", text)
        result = json.loads(text)
        self.assertEqual(result["schema"], "myinfra-replay-bundle/v1")
        self.assertEqual(result["env"], {"MYINFRA_EXECUTION_MODE": "isolated"})
        self.assertEqual(result["manifest"]["steps"], 5)
        self.assertIn("train --steps 5", result["launch_cmd"])
        self.assertEqual(result["devices"], ["0", "1"])
        self.assertEqual(result["nvidia_smi"], "Key Rotation -q -i 0,1")
        self.assertEqual(result["nvidia_topo"], "Key Rotation topo -m")
        self.assertTrue(result["host"]["kernel"])
        self.assertTrue(result["python"]["version"])
        packages = result["python"]["packages"]
        self.assertEqual(packages, sorted(packages))
        self.assertIn("nccl", result["python"]["versions"])
        repo = result["repos"]["trl"]
        self.assertEqual(repo["head"], self.git("rev-parse", "HEAD"))
        self.assertEqual(repo["branch"], "main")
        self.assertEqual(repo["status"], " M pyproject.toml")
        self.assertIn("+new", repo["diff"])
        self.assertEqual(repo["key_files"][source.name], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(result["model"]["config"], {"bos_token_id": 3})
        self.assertEqual(result["model"]["shards"], [{"name": "part.safetensors", "size_bytes": 7}])
        self.assertEqual(result["data"]["files"], [
            dict(path=str(sample), size_bytes=5, lines=2, sha256=hashlib.sha256(sample.read_bytes()).hexdigest())
        ])

    def test_size_limits_and_redaction(self):
        large = self.root / "large"
        with large.open("wb") as stream:
            stream.truncate(replay._DATA_LIMIT + 1)
        info = replay._data(self.root)
        self.assertIn("skipped", info)
        self.assertEqual(info["size_bytes"], replay._DATA_LIMIT + 1)
        self.assertNotIn("sha256", info["files"][0])
        path = self.init_repo()
        path.write_text("x" * (replay._DIFF_LIMIT + 1))
        repo = replay._repo(self.repo)
        self.assertTrue(repo["diff_truncated"])
        self.assertEqual(len(repo["diff"].encode()), replay._DIFF_LIMIT)
        path.write_text("access_token = 'canary'\n")
        (self.repo / "train.py").write_text("for token in tokenizer.encode(text): pass\n")
        self.git("add", "train.py")
        repo = replay._repo(self.repo)
        self.assertNotIn("canary", json.dumps(repo))
        self.assertIn("tokenizer.encode", repo["diff"])

    def test_ordinary_packages_and_single_file(self):
        packages = [["google-auth", "1.0"], ["secretstorage", "2.0"]]
        with patch.object(replay, "_probe", return_value=json.dumps({"packages": packages})):
            self.assertEqual(replay._python("python")["packages"], packages)
        path = self.root / "example.csv"
        path.write_bytes(b"header\r\n" + b"x" * (1024**2) + b"\n")
        item, = replay._data(path)["files"]
        self.assertEqual(item["lines"], 2)
        self.assertEqual(item["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
