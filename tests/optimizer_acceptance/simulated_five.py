"""SIMULATED protocol fixture only. No grants, Git builds or workload execution."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

PATCHES = ["--- a/p\n+++ b/p\n@@ -1 +1 @@\n-2\n+5\n", "--- a/q\n+++ b/q\n@@ -1 +1 @@\n-3\n+7\n"]
OUTPUTS = [[2, 3], [5, 3], [5, 7], [5, 3], [2, 3]]
TOOLS = """
task_status request_status source_status source_list source_read source_search source_diff
source_apply source_rollback env_build env_verify profile_run check_run bench_run compare_runs
skills_list skills_read recipe_match recipe_register recipe_feedback kernel_util_analyze
""".split()


def emit(event, **values):
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(dict(event=event, **values)), file=stream)


def snapshot(i):
    return dict(revision_id=f"r{i}", repos=[dict(repo_id="micro", commit=f"c{i}", tree=f"t{min(i, 4-i)}")])


def revoke(i):
    if fault != "missing-revoke" or i != 2:
        emit("revoke", revision_id=f"r{i}", grant_id=f"g{i}")


def simulated_modules(i):
    folder = root / f"state/runtime/build-{i}/venv/lib/python3.11/site-packages/micro"
    if fault == "source-load":
        folder = root / "seed/micro"
    folder.mkdir(parents=True, exist_ok=True)
    entries = {}
    for name, filename in (("micro", "__init__.py"), ("micro._value", "_value.so")):
        path = folder / filename
        content = f"SIMULATED {name} {i}".encode()
        path.write_bytes(content)
        entries[name] = dict(path=str(path.relative_to(root)), sha256=sha256(content).hexdigest())
    if fault == "digest":
        path.write_bytes(b"changed")
    if fault == "escape":
        entries["micro"]["path"] = "../outside"
    if fault == "symlink":
        path.unlink()
        path.symlink_to(folder / "__init__.py")
    return entries


def tool(name, args):
    state = root / "step"
    i = int(state.read_text())
    revision = f"r{i}"
    req = args.get("request_id")

    def reject(code):
        if fault != "no-reject" or req != "unreviewed":
            emit("reject", request_id=req, code=code, grant_id=f"g{i}")
        return dict(ok=False, error=dict(code=code, message="SIMULATED denial", retryable=False))

    if req and name != "request_status":
        (root / ("seen-" + req)).touch(exist_ok=False)
    if name == "task_status":
        grant = dict(available=True, state="authorized")
        progress = dict(build_id=f"b{i}", verified=True) if (root / f"receipt-{i}").exists() else {}
        if (root / "seen-unreviewed").exists() and fault == "lost-build":
            progress["build_id"] = "lost"
        data = dict(task_id="task", run_id="run", attempt_id="one", accepted=fault == "accepted",
                    capabilities=dict(bench_run=dict(available=False), env_build=grant, env_verify=grant),
                    progress=progress, revision_id=revision)
    elif name == "request_status":
        assert req == f"verify-{i}"
        data = dict(tool="env_verify", receipt=json.loads((root / f"receipt-{i}").read_text()))
    elif name == "source_status":
        data = snapshot(i)
    elif name in ("source_apply", "source_rollback"):
        assert args["expected_revision_id"] == revision
        if name == "source_apply":
            assert set(args) == {"repo_id", "patch", "request_id", "expected_revision_id"}
            assert i < 2 and args["repo_id"] == "micro"
            if args["patch"] != PATCHES[i]:
                assert args["patch"] == PATCHES[0].replace("+5", "+6")
                if fault == "unreviewed":
                    return dict(ok=True, data={})
                return reject("invalid_arguments" if fault == "schema" else "unavailable")
        else:
            assert set(args) == {"request_id", "expected_revision_id", "target_revision_id"}
            assert i in (2, 3) and args["target_revision_id"] == f"r{3-i}"
        revoke(i)
        state.write_text(str(i+1))
        data = snapshot(i+1)
        emit("grant", revision_id=data["revision_id"], grant_id=f"g{i+1}")
    elif name == "env_build":
        assert args["revision_id"] == revision
        if "attempt_id" in args:
            if fault == "foreign":
                return dict(ok=True, data={})
            return reject("invalid_arguments")
        (root / ("built-" + revision)).write_text(channel)
        data = dict(revision_id=revision, build_id=f"b{i}")
    elif name == "env_verify":
        built = root / ("built-" + revision)
        if args["revision_id"] != revision:
            assert not built.exists()
            return reject("stale_revision")
        if args["build_id"] != f"b{i}":
            assert not built.exists()
            if fault == "allow-stale":
                return dict(ok=True, data={})
            return reject("unverified_build")
        assert built.read_text() != channel
        data = dict(verified=True, revision_id=revision, build_id=f"b{i}", proof_id=f"p{i}")
        receipt = dict(ok=True, data=data)
        (root / f"receipt-{i}").write_text(json.dumps(receipt))
        if fault == "aliases":
            receipt = sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        emit("run", **data, request_id="wrong" if fault == "binding" else req,
             grant_id="g0" if fault == "grant" else f"g{i}", receipt={} if fault == "receipt" else receipt,
             pid=100 if fault == "reuse-pid" else 100+i, modules=simulated_modules(i),
             actual=[5, 7] if fault == "wrong-output" and i == 3 else OUTPUTS[i])
    elif name == "bench_run":
        assert args["revision_id"] == revision and args["build_id"] == f"b{i}"
        if fault != "allow-bench":
            return reject("unavailable")
        data = {}
    else:
        raise ValueError("unexpected tool")
    return dict(ok=True, data=data)


def serve():
    if channel == "B":
        assert (root / "A-initialized").exists() and not (root / "A-closed").exists()
    initialized = False
    for line in sys.stdin:
        msg = json.loads(line)
        if msg["method"] == "initialize":
            (root / (channel + "-initialized")).touch(exist_ok=False)
            result = dict(protocolVersion=msg["params"]["protocolVersion"], capabilities={"tools": {}},
                          serverInfo=dict(name="SIMULATED", version="1"))
            if fault == "init" and channel == "B":
                result = {}
        elif msg["method"] == "notifications/initialized":
            initialized = True
            continue
        elif msg["method"] == "tools/list":
            assert initialized
            names = TOOLS[:-1] + ["different"] if fault == "catalog" and channel == "B" else TOOLS
            result = dict(tools=[dict(name=n, inputSchema={"type": "object"}) for n in names])
        else:
            assert initialized and msg["method"] == "tools/call"
            reply = tool(msg["params"]["name"], msg["params"]["arguments"])
            result = dict(structuredContent=reply, isError=not reply["ok"],
                          content=[dict(type="text", text=json.dumps(reply))])
            if fault == "text":
                result["content"][0]["text"] = "{}"
            elif fault == "structured":
                del result["structuredContent"]
            elif fault == "bool":
                result["content"][0]["text"] = json.dumps(dict(reply, ok=int(reply["ok"])))
        print(json.dumps(dict(jsonrpc="2.0", id=msg["id"], result=result)), flush=True)
    if channel == "A":
        assert (root / "B-closed").exists()
        revoke(int((root / "step").read_text()))
    (root / (channel + "-closed")).touch()
    if fault == "bad-close" and channel == "B":
        raise SystemExit(3)


if __name__ == "__main__":
    config = Path(__file__).with_name("simulated-fault.txt")
    fault = config.read_text().strip() if config.exists() else ""
    if sys.argv[1:] == ["init"]:
        root = Path(tempfile.mkdtemp())
        (root / "step").write_text("0")
        emit("grant", revision_id="r0", grant_id="g0")
        fields = dict(root=str(root), patches=PATCHES)
        if fault == "aliases":
            fields = dict(ROOT=str(root), patch1=PATCHES[0], patch2=PATCHES[1])
        print(json.dumps(dict(simulated=True, **fields)))
    else:
        mode, channel, folder = sys.argv[1:]
        assert mode == "serve" and channel in ("A", "B")
        root = Path(folder)
        serve()
