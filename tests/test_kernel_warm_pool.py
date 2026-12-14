"""Exercise the page-hint worker with a small synthetic import cache and no device."""

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import CancelledError
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import coldstart, warm_pool


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class ImportHints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "private"
        self.cache.mkdir(mode=0o700)
        self.pkg = self.root / "site-packages"
        self.pkg.mkdir()
        self.prefix = self.cache / "pyc" / self.pkg.relative_to("/")
        self.meta = self.cache / "manifest.json"
        self.meta.write_text(
            json.dumps({"runtime": {"pkg": str(self.pkg), "version": sys.version}})
        )
        self.site = self.install("site")
        self.first = self.bytecode("torch/start", warm_pool._HEADER + b"12345678")
        self.second = self.bytecode("vllm/engine/core", warm_pool._HEADER + b"data")
        for source in (
            "vllm/v1/test",
            "vllm/model_executor/entry",
            "vllm/compilation/start",
            "other/text",
        ):
            self.bytecode(source, b"not a cache")

    def install(self, name):
        site = self.root / name
        (site / "F2").mkdir(parents=True)
        (site / "bin").mkdir()
        text = f"""from pathlib import Path
ve={str(self.root)!r}
pkg=Path({str(self.pkg)!r})
desc=Path({str(self.meta)!r})
raise AssertionError("never run launcher")
if True:
    args+=overlays
"""
        launcher = site / "bin/run.py"
        launcher.write_text(coldstart.render(text, self.cache, digest(self.meta.read_bytes())))
        obs = {"baseline": "UBF2", "inputs": {"bin/run.py": digest(launcher.read_bytes())}}
        (site / "F2/observation.json").write_text(json.dumps(obs))
        return site

    def bytecode(self, name, content):
        file = self.prefix / (name + "." + sys.implementation.cache_tag + ".pyc")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
        return file

    def test_two_sites_share_only_page_hints(self):
        other = self.install("second")

        def inventory():
            return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

        before = inventory()
        with (
            patch(
                "sys.argv",
                ["warm_pool", "--site", str(self.site), "F2", "--site", str(other), "F2"],
            ),
            patch("subprocess.Popen", side_effect=AssertionError),
            redirect_stdout(StringIO()) as output,
        ):
            warm_pool.main()
        self.assertNotIn(str(self.root), output.getvalue())
        first, second = json.loads(output.getvalue())
        self.assertFalse(first["duplicate"])
        self.assertEqual(first["files"], 2)
        self.assertEqual(first["bytes_read"], 28)
        self.assertTrue(second["duplicate"])
        self.assertEqual(second["bytes_read"], 0)
        self.assertEqual(inventory(), before)

    def test_bounds_and_rate_charged_per_chunk(self):
        with self.assertRaises(ValueError):
            warm_pool.WarmPool(mib=True)
        with self.assertRaises(ValueError):
            warm_pool.WarmPool(mib_per_second=33)
        self.first.write_bytes(warm_pool._HEADER + b"A" * (2**20 - len(warm_pool._HEADER)))
        with (
            warm_pool.WarmPool(mib=1, mib_per_second=2) as pool,
            patch.object(pool._stop, "wait", return_value=False) as wait,
        ):
            row = pool.submit(self.site, "F2").result(timeout=3)
        self.assertEqual(row["files"], 1)
        self.assertEqual(row["bytes_read"], 2**20)
        self.assertAlmostEqual(sum(call.args[0] for call in wait.call_args_list), 0.5)
        self.assertGreater(wait.call_count, 1)

    def test_each_site_rechecks_launcher_and_manifest_before_deduplication(self):
        with warm_pool.WarmPool() as pool:
            pool.submit(self.site, "F2").result(timeout=3)
            for path in (self.meta, self.site / "bin/run.py"):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    pool.submit(self.site, "F2").result(timeout=3)
                path.write_bytes(original)
            with self.assertRaises(ValueError):
                pool.submit(self.site, "../private").result(timeout=3)
            os.chmod(self.cache, 0o755)
            with self.assertRaises(ValueError):
                pool.submit(self.site, "F2").result(timeout=3)

    def test_bad_header_or_links_fail_without_priming(self):
        with warm_pool.WarmPool() as pool:
            self.first.write_bytes(b"bad p y c")
            with self.assertRaises(ValueError):
                pool.submit(self.site, "F2").result(timeout=3)
            self.first.unlink()
            self.first.symlink_to(self.second)
            with self.assertRaises(ValueError):
                pool.submit(self.site, "F2").result(timeout=3)
            self.first.unlink()
            ok = pool.submit(self.site, "F2").result(timeout=3)
            self.assertFalse(ok["duplicate"])
            self.assertEqual(ok["files"], 1)

    def test_bounded_nonblocking_queue_and_shutdown(self):
        entered = threading.Event()
        with warm_pool.WarmPool() as pool:

            def occupied(*_):
                entered.set()
                pool._stop.wait(timeout=5)
                raise CancelledError

            pool._read = occupied
            current = pool.submit(self.site, "F2")
            self.assertTrue(entered.wait(timeout=3))
            others = [pool.submit(self.site, "F2") for _ in range(7)]
            with self.assertRaisesRegex(RuntimeError, "full"):
                pool.submit(self.site, "F2")
        for job in [current, *others]:
            with self.assertRaises(CancelledError):
                job.result(timeout=1)
        with self.assertRaises(RuntimeError):
            pool.submit(self.site, "F2")
