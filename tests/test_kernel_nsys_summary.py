import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from agent_framework.pilots.kernel_loop import nsys_summary as nsys


class NsightSummary(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.db = Path(root.name) / "closed # 1?.sqlite"

    def sql(self, text):
        with closing(sqlite3.connect(self.db)) as conn:
            conn.executescript(text)

    def capture(self):
        self.sql("""
        CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
        INSERT INTO StringIds VALUES
          (1,'block_gemm'), (2,'void block_gemm<int>(int*)'),
          (3,'cudaLaunchKernel_v7000'), (4,'cudaGraphLaunch_v10000'),
          (5,'cudaStreamSynchronize_v3020'), (6,'cudaMemcpyAsync_v3020'),
          (7,'LOCAL_CANARY');
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
          start,end,deviceId,streamId,shortName,demangledName,graphNodeId);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
          (12000,14000,0,1,1,2,0), (2000,7000,0,2,1,2,317),
          (1000,6000,0,1,1,2,21), (3000,4000,0,3,1,2,11);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,deviceId,bytes);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (6000,8000,0,128);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end,deviceId,bytes);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (9000,10000,0,24);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,nameId,globalTid);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
          (0,1000,3,34), (7000,9000,4,34), (8500,12500,5,88),
          (5000,6000,6,34), (2000,3000,111,99);
        """)

    def test_union_across_streams_and_apis(self):
        self.capture()
        before = self.db.read_bytes()
        report = nsys.summarize(self.db)
        self.assertEqual(self.db.read_bytes(), before)
        self.assertEqual(list(self.db.parent.iterdir()), [self.db])
        self.assertEqual(report["window"], "gpu_span")
        self.assertEqual(report["span_us"], 13)
        self.assertEqual(report["gpu_busy_us"], 10)
        self.assertAlmostEqual(report["gpu_busy_pct"], 76.9231)
        self.assertEqual(report["max_gap_us"], 2)
        self.assertEqual(report["gap_count"], 2)
        self.assertEqual(report["gap_us"], 3)
        self.assertEqual(report["num_kernels"], 4)
        self.assertEqual(report["graph_kernels"], 3)
        self.assertEqual(report["kernel_sum_us"], 13)
        self.assertEqual(
            report["top_kernels"],
            [{"family": "matmul", "name": "block_gemm", "us": 13, "share": 100, "n": 4}],
        )
        self.assertEqual(report["memcpy_count"], 1)
        self.assertEqual(report["memcpy_us"], 2)
        self.assertEqual(report["memcpy_bytes"], 128)
        self.assertEqual(report["memset_us"], 1)
        self.assertEqual(report["memset_bytes"], 24)
        self.assertEqual(report["runtime_count"], 5)
        self.assertEqual(report["runtime_unnamed"], 1)
        self.assertEqual(report["runtime_us"], 9)
        self.assertEqual(report["sync_us"], 4)
        self.assertEqual(report["launch_count"], 2)
        self.assertEqual(report["launch_us"], 3)
        self.assertEqual(nsys.public(report), report)
        self.assertNotIn("LOCAL_CANARY", json.dumps(report))

    def test_coverage_excludes_host_callbacks_from_gpu_launch(self):
        self.sql("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, name);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1000, 5000, 'example');
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, name);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
          (0,1000,'cudaLaunchHostFunc_v10000'),
          (3000,3500,'cudaLaunchKernelExC_v11060'),
          (3500,3700,'cudaGraphLaunch_ptsz_v10000');
        """)
        report = nsys.summarize(self.db)
        self.assertEqual(report["tables"], ["kernel", "runtime"])
        self.assertEqual(report["runtime_count"], 3)
        self.assertEqual(report["launch_count"], 2)
        self.assertEqual(report["launch_us"], 0.7)
        self.assertEqual(report["gpu_busy_pct"], 100)
        self.assertEqual(report["gap_count"], 0)
        with self.assertRaises(ValueError):
            nsys.public({**report, "tables": ["kernel", "private"]})

    def test_clipped_events_and_boundaries(self):
        self.capture()
        report = nsys.summarize(self.db, start_ns=6500, end_ns=15000)
        self.assertEqual(report["window"], "clipped")
        self.assertEqual(report["num_kernels"], 2)
        self.assertEqual(report["span_us"], 8.5)
        self.assertEqual(report["kernel_sum_us"], 2.5)
        self.assertEqual(report["gpu_busy_us"], 4.5)
        self.assertEqual(report["gap_us"], 4)
        self.assertEqual(report["gap_count"], 3)
        self.assertEqual(report["memcpy_us"], 1.5)
        self.assertNotIn("memcpy_bytes", report)
        self.assertEqual(report["memset_bytes"], 24)
        self.assertEqual(report["runtime_count"], 2)
        self.assertEqual(report["runtime_us"], 6)
        with self.assertRaisesRegex(ValueError, "no CUDA kernel"):
            nsys.summarize(self.db, start_ns=7000, end_ns=12000)
        for bad in ((True, 5000), (1, 1), (4, 2), (None, 3.5)):
            with self.subTest(bounds=bad), self.assertRaises(ValueError):
                nsys.summarize(self.db, start_ns=bad[0], end_ns=bad[1])

    def test_read_only_failure_paths(self):
        with self.assertRaises(ValueError):
            nsys.summarize(self.db)
        self.assertFalse(self.db.exists())
        self.db.write_bytes(b"not a database")
        with self.assertRaisesRegex(ValueError, "invalid Nsight Systems SQLite"):
            nsys.summarize(self.db)
        self.db.unlink()
        self.capture()
        alias = self.db.parent / "alias.sqlite"
        alias.symlink_to(self.db)
        with self.assertRaises(ValueError):
            nsys.summarize(alias)
        Path(str(self.db) + "-wal").touch()
        with self.assertRaises(ValueError):
            nsys.summarize(self.db)

    def test_bad_schema_no_kernel_and_mixed_devices(self):
        self.sql("CREATE VIEW CUPTI_ACTIVITY_KIND_KERNEL AS SELECT 1 AS start,2 AS end;")
        with self.assertRaisesRegex(ValueError, "invalid Nsight Systems schema"):
            nsys.summarize(self.db)
        self.sql("DROP VIEW CUPTI_ACTIVITY_KIND_KERNEL;")
        self.capture()
        self.sql("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET deviceId=1;")
        with self.assertRaisesRegex(ValueError, "mixed CUDA devices"):
            nsys.summarize(self.db)
        self.sql("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY; DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL;")
        with self.assertRaisesRegex(ValueError, "no CUDA kernel"):
            nsys.summarize(self.db)
        self.sql("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (4,1,0,1,1,2,0);")
        with self.assertRaisesRegex(ValueError, "invalid CUDA event interval"):
            nsys.summarize(self.db)

    def test_bounded_top_and_tainted_text(self):
        self.sql("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1,'/private/LOCAL_CANARY'),
             (1,2,'ghp_LOCAL_CANARY_123456789012345');
        """)
        report = nsys.summarize(self.db)
        report.update(path="LOCAL_CANARY")
        report["top_kernels"][0].update(extra="LOCAL_CANARY")
        self.assertNotIn("LOCAL_CANARY", json.dumps(nsys.public(report)))
        self.assertEqual(report["runtime_count"], 0)
        self.assertNotIn("memcpy_bytes", report)
        self.assertNotIn("graph_kernels", report)
        for field, value in (("gpu_busy_us", True), ("span_us", float("nan")), ("source", "other")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                nsys.public({**report, field: value})
        self.sql("""
          WITH RECURSIVE t(n) AS (VALUES (1) UNION ALL SELECT n+1 FROM t WHERE n<40)
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL SELECT 30,n+30,'kernel_'||n FROM t;
        """)
        report = nsys.summarize(self.db)
        self.assertEqual(len(report["top_kernels"]), 8)
        self.assertEqual(report["top_kernels"][0]["name"], "kernel_40")
        self.assertLess(len(json.dumps(report)), 3000)
