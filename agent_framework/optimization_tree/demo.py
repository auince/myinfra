"""CPU-only rehearsal. A real subprocess keeps computing through A's follow-up."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
import time

from . import Budget, Runtime, Tree, site_lease

# A pipe is a synchronization barrier, not a timer. The child does CPU work until
# the follow-up has observed it alive. Its final count is independently checked.
_CPU = """
import hashlib, select, sys
count = 0
while True:
    hashlib.pbkdf2_hmac("sha256", b"cpu-only", b"trial", 1000)
    count += 1
    if count == 1:
        print("ready", flush=True)
    if select.select([sys.stdin], [], [], 0)[0]:
        break
print(count, flush=True)
"""


def run():
    examples = json.loads(Path(__file__).with_name("tree-examples.json").read_text())
    trace = []
    lock = Lock()
    ready = Event()
    followup = Event()
    children = []

    def record(event, name, **extra):
        with lock:
            trace.append(dict(event=event, name=name, at=time.time(), monotonic_ns=time.monotonic_ns(), **extra))

    def check_b(event, name):
        if not ready.wait(5) or children[0].poll() is not None:
            raise RuntimeError("B did not overlap")
        record(event, name, b_alive=True)

    @contextmanager
    def lease(job):
        name = job["proposal"]["proposal_id"]
        with acquire(job) as held:
            if held:
                record("acquired", name, slots=job["resources"])
            yield held
        if held:
            record("released", name)

    def execute(job, cancelled):
        name = job["proposal"]["proposal_id"]
        record("execute", name, parent_revision_id=job["parent_revision_id"],
               node_id=job["node_id"], attempt_id=job["attempt_id"])
        if name == "B":
            with subprocess.Popen([sys.executable, "-I", "-c", _CPU], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True) as child:
                children.append(child)
                try:
                    if child.stdout.readline().strip() != "ready":
                        raise RuntimeError("CPU child failed")
                    record("cpu_ready", name)
                    ready.set()
                    if not followup.wait(5) or cancelled():
                        raise RuntimeError("follow-up failed")
                    stdout, _ = child.communicate("stop\n", timeout=5)
                    if child.returncode or int(stdout) < 1:
                        raise RuntimeError("invalid CPU trace")
                    record("cpu_exit", name, iterations=int(stdout))
                finally:
                    if child.poll() is None:
                        child.kill()
        else:
            check_b("execute_during_B", name)
            if name == "A1":
                if job["parent_revision_id"] != "rA":
                    raise RuntimeError("wrong parent")
                followup.set()
        # Scores and revisions are deterministic fixtures, never site evidence.
        return dict(status="succeeded", revision_id="r" + name, score={"A": 110, "A1": 120, "B": 105}[name],
                    evidence_ids=["ev" + name], summary="Scripted CPU trial " + name, gpu_seconds=0,
                    projection={"change_summary": "CPU rehearsal variant " + name})

    def analyze(claim, cancelled):
        ctx = claim["context"]
        name = ctx["proposal"]["proposal_id"]
        record("analysis", name, result_digest=claim["result_digest"],
               path=[n["revision_id"] for n in ctx["path"]])
        if name == "A":
            check_b("analysis_during_B", name)
            proposal = examples["tree_submit_analysis"]["proposals"][0]
            proposal.update(parent_node_id=ctx["parent_node_id"], parent_revision_id=ctx["parent_revision_id"])
            return dict(analysis=examples["tree_submit_analysis"]["analysis"], proposals=[proposal])
        return dict(analysis=dict(findings="Scripted trial reviewed", evidence_ids=ctx["result"]["evidence_ids"],
                                  decision="stop", next_steps="No further trials"), proposals=[])

    with TemporaryDirectory() as directory:
        acquire = site_lease(directory, {"cpu1", "cpu2"})
        tree = Tree(Path(directory) / "demo.db", task_id="demo", tree_id="tree", root_revision_id="r0",
                    baseline_score=100, goal="Compare CPU fixtures", rules="Local only", workload="CPU",
                    acceptance="Trial only", policy_version="p1", configs={"tile": [16, 32, 64]},
                    budget=Budget(8, 3, 2, 2, 60, 300, 8), resources=(("cpu1",), ("cpu2",)),
                    run_seconds=15, analysis_seconds=10)
        planner = tree.bind(actor_id="planner", scopes={"propose"})
        observer = tree.bind(actor_id="observer", scopes={"read"})
        runtime = Runtime(tree, execute=execute, lease=lease, analyze=analyze).start()
        try:
            planner.call("tree_propose", examples["tree_propose"])
            deadline = time.monotonic() + 12
            cursor = 0
            while time.monotonic() < deadline and not runtime.errors:
                page = observer.call("tree_status", {"cursor": cursor, "wait_ms": 500})
                cursor = page["cursor"]
                if page["state"] != "running":
                    break
            status = observer.call("tree_status", {})
            if status["state"] != "completed" or runtime.errors:
                raise RuntimeError("rehearsal incomplete", runtime.errors)
        finally:
            followup.set()
            runtime.stop()
    return dict(mode="CPU subprocess + scripted analysis and scores", trace=trace, status=status)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
