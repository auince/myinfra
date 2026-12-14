import sys
import tempfile
import unittest
from pathlib import Path

from agent_framework.pilots.kernel_loop.artifact_cache import (
    ContentAddressedBuildCache,
    PersistentWorkerPool,
    compute_cache_key,
)


WORKER = [sys.executable, "-u", "-c", """
import json, os, sys, time

for line in sys.stdin:
    request = json.loads(line)
    payload = request["payload"]
    if payload.get("crash"):
        os._exit(1)
    if payload.get("stall"):
        sys.stdout.write("{")
        time.sleep(10)
    print(json.dumps(dict(id=request["id"], ok=True, result=payload, error=None)))
"""]


class ArtifactCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "build"
        (self.src / "bin").mkdir(parents=True)
        (self.src / "bin/app").write_bytes(b"\x00abc")
        (self.src / "log").write_text("ok")
        self.cache = ContentAddressedBuildCache(self.root / "cache", max_entries=2)
        self.key = compute_cache_key({"main.c": "src"}, {"cc": "v1"})

    def test_cache_miss_then_hit_and_stats(self):
        dest = self.root / "out"
        self.assertFalse(self.cache.export(self.key, dest))
        self.assertFalse(dest.exists())
        self.cache.put(self.key, self.src)
        self.assertTrue(self.cache.export(self.key, dest))
        self.assertEqual({p.relative_to(dest).as_posix() for p in dest.rglob("*")},
                         {"bin", "bin/app", "log"})
        self.assertEqual((dest / "bin/app").read_bytes(), b"\x00abc")
        self.assertEqual((dest / "log").read_text(), "ok")
        self.assertEqual(self.cache.stats(), dict(entries=1, total_bytes=6, hits=1,
                                                  misses=1, evictions=0))

    def test_toolchain_or_source_change_changes_key(self):
        self.cache.put(self.key, self.src)
        for key in (compute_cache_key({"main.c": "new"}, {"cc": "v1"}),
                    compute_cache_key({"main.c": "src"}, {"cc": "v2"})):
            self.assertNotEqual(self.key, key)
            self.assertFalse(self.cache.export(key, self.root / "out"))
        self.assertEqual(compute_cache_key({"a": "x", "b": "y"}, {"cc": "1", "os": "2"}),
                         compute_cache_key({"b": b"y", "a": b"x"}, {"os": "2", "cc": "1"}))

    def test_lru_eviction_by_max_entries(self):
        self.cache.put("1", self.src)
        self.cache.put("2", self.src)
        self.assertTrue(self.cache.export("1", self.root / "touch"))
        self.cache.put("3", self.src)
        self.assertFalse(self.cache.export("2", self.root / "two"))
        self.assertTrue(self.cache.export("1", self.root / "one"))
        self.assertTrue(self.cache.export("3", self.root / "three"))
        self.assertEqual(self.cache.stats()["evictions"], 1)
        limited = ContentAddressedBuildCache(self.root / "cache", max_bytes=6)
        self.assertEqual(limited.stats()["total_bytes"], 6)

    def test_exported_copy_is_isolated(self):
        self.cache.put(self.key, self.src)
        self.cache.export(self.key, self.root / "a")
        (self.root / "a/log").write_text("modified")
        self.cache.export(self.key, self.root / "b")
        self.assertEqual((self.root / "b/log").read_text(), "ok")

    def test_persistent_worker_reuses_pid_and_records_timings(self):
        with PersistentWorkerPool(WORKER) as pool:
            first, second = [pool.run({"i": i}) for i in range(2)]
            self.assertEqual(first["worker_pid"], second["worker_pid"])
            for i, reply in enumerate((first, second)):
                self.assertTrue(reply["ok"])
                self.assertEqual(reply["result"], {"i": i})
                self.assertGreaterEqual(reply["queue_ms"], 0)
                self.assertGreater(reply["execute_ms"], 0)
                self.assertFalse(reply["respawned"])
        pool.close()
        with self.assertRaises(RuntimeError):
            pool.run({})

    def test_worker_crash_and_timeout_auto_respawn(self):
        with PersistentWorkerPool(WORKER) as pool:
            current = pool.run({})
            for action in ("crash", "stall"):
                with self.subTest(action=action):
                    failed = pool.run({action: True}, timeout_s=0.2)
                    self.assertFalse(failed["ok"])
                    self.assertIn("timed out" if action == "stall" else "exited", failed["error"])
                    self.assertTrue(failed["respawned"])
                    self.assertEqual(current["worker_pid"], failed["worker_pid"])
                    current = pool.run({"ready": True})
                    self.assertTrue(current["ok"])
                    self.assertEqual(current["result"], {"ready": True})
                    self.assertNotEqual(current["worker_pid"], failed["worker_pid"])
