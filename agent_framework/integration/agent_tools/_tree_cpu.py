"""Private CPU-only tree exercise. No caller-supplied source, command or policy."""

from contextlib import ExitStack, contextmanager
from difflib import unified_diff
import fcntl
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import subprocess
from threading import Event, Lock, Thread
import time

from .local import _check_export


# All four complete Git trees are reviewed BEFORE creating the first backend.
# Compare fixed implementations on the same sum of squares, including a slow
# scalar variant. No sleep, queue query or dependency on another proposal.
TILES = (8, 16, 32, 64)
NAME = "tiles/__init__.py"
ROUNDS = 150_000
SIZE = 1024
EXPECTED = ROUNDS * SIZE * (SIZE + 1) * (2 * SIZE + 1) // 6
_MODULE = """import time

TILE = @TILE@

def stamp():
    before = time.monotonic_ns()
    wall = time.time_ns()
    return dict(before_ns=before, unix_ns=wall, after_ns=time.monotonic_ns())

def exercise():
    start = stamp()
    cpu = time.process_time_ns()
    total = 0
    data = tuple(range(1, @SIZE@ + 1))
    squares = tuple(x*x for x in data)
    for _ in range(@ROUNDS@):
        for i in range(0, len(data), TILE):
            if TILE == 32:
                total += sum(x*x for x in data[i:i+TILE])
            else:
                total += sum(squares[i:i+TILE])
    return [total, start, stamp(), time.process_time_ns() - cpu]
"""
_BUILDER = r'''import base64
import hashlib
from pathlib import Path
from zipfile import ZipFile

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = "tiles-1.0-py3-none-any.whl"
    info = "tiles-1.0.dist-info/"
    files = {
        "tiles/__init__.py": Path("tiles/__init__.py").read_bytes(),
        info+"METADATA": b"Metadata-Version: 2.1\nName: tiles\nVersion: 1.0\n",
        info+"WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    rows = []
    with ZipFile(Path(wheel_directory, name), "w") as out:
        for path, data in files.items():
            out.writestr(path, data)
            value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            rows.append(f"{path},sha256={value},{len(data)}\n")
        out.writestr(info+"RECORD", "".join(rows) + info+"RECORD,,\n")
    return name
'''


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def stamp():
    before = time.monotonic_ns()
    wall = time.time_ns()
    return dict(before_ns=before, unix_ns=wall, after_ns=time.monotonic_ns())


def files(tile):
    require(type(tile) is int and tile in TILES, "unreviewed tile")
    return {
        "pyproject.toml": '[build-system]\nrequires=[]\nbuild-backend="builder"\nbackend-path=["."]\n',
        "builder.py": _BUILDER,
        NAME: _MODULE.replace("@TILE@", str(tile)).replace("@SIZE@", str(SIZE))
                     .replace("@ROUNDS@", str(ROUNDS)),
    }


def git(repo, *args):
    env = dict(PATH=os.defpath, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1",
               GIT_AUTHOR_DATE="1700000000 +0000", GIT_COMMITTER_DATE="1700000000 +0000")
    return subprocess.check_output(
        ["git", "-c", "user.name=Trial", "-c", "user.email=trial@localhost", *args],
        cwd=repo, env=env, timeout=15, stderr=subprocess.DEVNULL)


def seed(repo, versions=TILES, contents=files):
    repo.mkdir()
    git(repo, "init", "--template=", ".")
    (repo / "tiles").mkdir()
    trees = {}
    for tile in reversed(versions):
        for name, value in contents(tile).items():
            (repo / name).write_text(value, encoding="utf-8")
        git(repo, "add", ".")
        trees[tile] = git(repo, "write-tree").decode().strip()
    git(repo, "commit", "-m", "CPU trial")
    return git(repo, "rev-parse", "HEAD").decode().strip(), trees


def checked(backend, tool, **args):
    result = backend.call(tool, args)
    require(result.get("ok") is True, tool)
    return result["data"]


def review(state, source, snapshot, tile, tree, parent, *, contents=files):
    """Raw retained Git object, private resolver and independently prepared bytes."""
    item, = snapshot["repos"]
    commit = item["commit"]
    require(item == dict(repo_id="tiles", commit=commit, tree=tree), "wrong tree")
    raw = git(state / "revisions/store/git/tiles", "cat-file", "commit", "refs/myinfra/" + commit)
    headers = raw.split(b"\n\n", 1)[0].decode().splitlines()
    parents = [h[7:] for h in headers if h.startswith("parent ")]
    require(commit == sha1(f"commit {len(raw)}\0".encode() + raw).hexdigest()
            and headers[0] == "tree " + tree and parents == ([parent] if parent else []),
            "wrong commit or parent")
    resolved = source.resolve_revision(snapshot["revision_id"])
    repo, = resolved["repos"]
    export = Path(repo["path"])
    _check_export(export, state / "revisions")
    require(resolved["revision_id"] == snapshot["revision_id"]
            and repo == {**item, "path": str(export), "submodules": []}
            and {p.relative_to(export).as_posix(): p.read_bytes() for p in export.rglob("*")
                 if p.is_file()} == {k: v.encode() for k, v in contents(tile).items()}, "wrong export")
    return {**item, "revision_id": snapshot["revision_id"], "git_parent": parent, "tile": tile,
            "module_sha256": sha256(contents(tile)[NAME].encode()).hexdigest()}


def build(context, source, reviewed, checkpoint):
    from agent_framework.source_runtime import Project, TrustedLocal, create_backend

    pin = reviewed["commit"]
    policy = TrustedLocal(
        {"tiles": Project("tiles", "1.0")}, ({"tiles": pin},),
        exported_trees={pin: reviewed["tree"]}, entrypoints={"trainer": "tiles:exercise"},
        timeout=30, max_jobs=1,
    )
    runtime = create_backend({**context, "resolve_revision": source.resolve_revision,
                              "runtime": {"policy": policy}})
    revision = reviewed["revision_id"]
    checkpoint()
    built = checked(runtime, "env_build", request_id="build", revision_id=revision)
    checkpoint()
    proof = checked(runtime, "env_verify", request_id="verify", **built)
    require(built["revision_id"] == revision and proof["verified"] is True
            and all(proof[k] == v for k, v in built.items()), "unverified build")
    package = runtime.inspect(revision, built["build_id"])["packages"]["tiles"]
    require(package["commit"] == pin and package["tree"] == reviewed["tree"]
            and package["files"][NAME] == reviewed["module_sha256"], "build mismatch")
    return runtime, proof, {k: package[k] for k in ("source_sha256", "build_sha256", "wheel_sha256")}


@contextmanager
def guard(child, cancelled):
    """Supervise the actual #44 child. Its owning context waits and reaps it."""
    done = Event()

    def watch():
        while not done.wait(0.025):
            if cancelled():
                child.kill()
                return

    watcher = Thread(target=watch)
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()


def exercise(runtime, proof, binding, record, cancelled):
    live = observe(runtime, proof, binding, record, cancelled, expected=EXPECTED)
    require(live["actual"] == EXPECTED, "wrong observation")
    return live


def observe(runtime, proof, binding, record, cancelled, *, expected):
    ids = {key: proof[key] for key in ("revision_id", "build_id", "proof_id")}
    child = None
    try:
        with runtime.process(*ids.values(), "trainer:cpu", digest(binding)) as handle:
            channel = runtime._live[handle]
            child = channel.child
            instance = digest(channel.identity)
            require(child.poll() is None, "dead child")
            record("live", instance=instance, child=child)
            with guard(child, cancelled):
                require(not cancelled(), "cancelled")
                start = stamp()
                actual, first, last, cpu = handle.run()
                finish = stamp()
                begin, end = first["after_ns"], last["before_ns"]
                live = handle.evidence()
                require(not cancelled() and child.poll() is None, "retired")
                record("observed", instance=instance)
                loaded = live["packages"]["tiles"]["modules"]["tiles"]["sha256"]
                identity = {**runtime.scope, **ids, "binding_sha256": digest(binding),
                            "slot": "trainer:cpu", "target": None}
                require(all(live[k] == v for k, v in identity.items())
                        and live["pid"] == child.pid and digest(channel.identity) == instance
                        and loaded == binding["snapshot"]["module_sha256"], "wrong execution")
                require(type(actual) is int and begin < end and cpu > 0
                        and start["unix_ns"] <= first["unix_ns"] < last["unix_ns"] <= finish["unix_ns"],
                        "wrong observation")
    finally:
        if child is not None:
            record("exit", instance=instance, returncode=child.poll())
    require(child.returncode == 0, "child exit")
    return {**identity, "instance": instance, "returncode": child.returncode,
            "before_sha256": live["before_sha256"], "after_sha256": live["after_sha256"],
            "loaded_sha256": loaded, "process_sha256": digest(live), "actual": actual,
            "expected": expected, "begin_ns": begin, "end_ns": end, "cpu_ns": cpu,
            "start": first, "finish": last}


class Slots:
    """Advisory nonblocking leases on the CPU fixture's logical slots only."""

    def __init__(self, root, groups):
        self.root = root
        self.groups = groups
        self.held = {}
        self.lock = Lock()
        self.timeline = []
        self.children = {}

    def _active(self):
        return {node: token for node, (child, token) in self.children.items() if child.poll() is None}

    def sample(self):
        with self.lock:
            return dict(**stamp(), active=self._active())

    def record(self, node, event, **fields):
        with self.lock:
            if event == "live":
                self.children[node] = (fields.pop("child"), fields["instance"])
            if event == "exit":
                self.children.pop(node, None)
            self.timeline.append(dict(node_id=node, event=event, **stamp(),
                                      active=self._active(), **fields))

    @contextmanager
    def lease(self, job):
        group = tuple(job["resources"])
        node = job["node_id"]
        require(group and group in self.groups, "unapproved group")
        with ExitStack() as locks:
            try:
                for slot in sorted(group):
                    stream = locks.enter_context((self.root / slot).open("ab"))
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                locks.close()
                yield False
                return
            with self.lock:
                require(node not in self.held, "duplicate lease")
                self.held[node] = digest(job)
            self.record(node, "acquired", resources=list(group), attempt_id=job["attempt_id"])
            try:
                yield True
            finally:
                with self.lock:
                    del self.held[node]
                    locks.close()
                    self.timeline.append(dict(node_id=node, event="released", **stamp(), active=self._active(),
                                              resources=list(group), attempt_id=job["attempt_id"]))


GROUPS = (("cpu-0", "scratch-0"), ("cpu-1", "scratch-1"))
IDENTITY = ("task_id", "tree_id", "node_id", "run_id", "attempt_id")


class TrialHost(Slots):
    """One fresh workspace per launch. Only the core owns retries and dispatch."""

    def __init__(self, root, task_id, tree_id):
        super().__init__(root, GROUPS)
        self.identity = dict(task_id=task_id, tree_id=tree_id)
        self.sources = {}
        self.evidence = {}
        self.repo = root / "fixture"
        self.origin, self.trees = seed(self.repo)
        (root / "nodes").mkdir(mode=0o700)

    def _context(self, job):
        node = job["node_id"]
        require(all(job[k] == v for k, v in self.identity.items())
                and node and node not in (".", "..") and Path(node).name == node,
                "invalid node scope")
        state = self.root / "nodes" / node
        state.mkdir(mode=0o700)  # Never overwrite or rerun an uncertain attempt.
        return {**{k: job[k] for k in IDENTITY}, "state_dir": str(state)}

    def baseline(self, node):
        from agent_framework.source_revisions import create_backend

        job = {**self.identity, "node_id": node, "run_id": "base-" + self.identity["tree_id"],
               "attempt_id": "base-" + self.identity["task_id"],
               "resources": list(GROUPS[0]), "expires_at": time.time() + 60}
        with self.lease(job) as acquired:
            require(acquired, "busy")
            ctx = self._context(job)
            source = create_backend({**ctx, "repos": {
                "tiles": {"path": str(self.repo), "commit": self.origin}}})
            snapshot = checked(source, "source_status")
            require(snapshot["repos"][0]["commit"] == self.origin, "unexpected root")
            return self._measure(job, ctx, source, snapshot, TILES[0], None, lambda: False)

    def _measure(self, job, ctx, source, snapshot, tile, initial, cancelled):
        node = job["node_id"]

        def stop():
            return time.time() >= job["expires_at"] or cancelled()

        def checkpoint():
            require(not stop(), "stopped")

        def record(event, **kwargs):
            self.record(node, event, **kwargs)

        checkpoint()
        parent = initial["repos"][0]["commit"] if initial else None
        reviewed = review(Path(ctx["state_dir"]), source, snapshot, tile, self.trees[tile], parent)
        runtime, proof, package = build(ctx, source, reviewed, checkpoint)
        checkpoint()
        binding = {k: job[k] for k in IDENTITY}
        binding.update(resources=list(job["resources"]), snapshot=reviewed, package=package,
                       parent_node_id=job.get("parent_node_id"),
                       parent_revision_id=job.get("parent_revision_id"), baseline=initial)
        live = exercise(runtime, proof, binding, record, stop)
        checkpoint()
        entry = {"binding": binding, "process": live}
        evidence_id = digest(entry)
        elapsed = live["end_ns"] - live["begin_ns"]
        with self.lock:
            self.sources[node] = (source, snapshot, tile)
            self.evidence[evidence_id] = entry
        record("verified", evidence_id=evidence_id)
        return dict(status="succeeded", revision_id=snapshot["revision_id"],
                    score=1e9 / elapsed, evidence_ids=[evidence_id], gpu_seconds=0,
                    summary=f"CPU trial tile={tile} sum={EXPECTED} elapsed_ns={elapsed}")

    def execute(self, job, cancelled):
        """Trusted Runtime callback. A failure never yields a score or a usable parent."""
        from agent_framework.source_revisions import derive_backend

        node = job["node_id"]
        stage = "lease"
        try:
            with self.lock:
                require(self.held.get(node) == digest(job), "not leased")
                parent, locked, old = self.sources[job["parent_node_id"]]
            stage = "scope"
            require(not cancelled() and time.time() < job["expires_at"]
                    and locked["revision_id"] == job["parent_revision_id"], "stale")
            change = job["proposal"]["change"]
            tile = change["value"]
            require(type(tile) is int and tile in TILES[1:] and tile != old
                    and change == {"kind": "config", "key": "tile", "value": tile}, "denied")
            stage = "derive"
            ctx = self._context(job)
            source = derive_backend(ctx, parent=parent, parent_node_id=job["parent_node_id"],
                                    parent_revision_id=job["parent_revision_id"],
                                    parent_snapshot=locked)
            initial = checked(source, "source_status")
            require(initial["revision_id"] == source.baseline_revision_id
                    and initial["repos"] == locked["repos"], "wrong parent")
            stage = "apply"
            patch = "".join(unified_diff(files(old)[NAME].splitlines(True),
                                         files(tile)[NAME].splitlines(True),
                                         "a/" + NAME, "b/" + NAME))
            require(not cancelled() and time.time() < job["expires_at"], "stopped")
            snapshot = checked(source, "source_apply", request_id="edit", repo_id="tiles",
                               expected_revision_id=source.baseline_revision_id, patch=patch)
            require(snapshot["parent_revision_id"] == source.baseline_revision_id, "stale")
            stage = "measure"
            result = self._measure(job, ctx, source, snapshot, tile, initial, cancelled)
            result["projection"] = {"change_summary": f"CPU fixture tile {old} to {tile}"}
            return result
        except Exception:
            self.record(node, "rejected", stage=stage)
            return dict(status="failed", revision_id=None, score=None, evidence_ids=[],
                        gpu_seconds=0, summary=f"CPU trial rejected at {stage}")
