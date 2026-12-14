"""MyInfra Qwen pilot. Capture a separate stock-only CUDA range inside the site sandbox."""

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from .fastsite import _check_source
from .nsys_summary import summarize
from .observe import event, launch, require_cleanup, save, sha


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unrecognized Qwen site launcher")
    return text.replace(old, new)


def render(text, tracing, nsys):
    # Retain the exact warmup and request range of the attested profiling job.
    lines = [
        ln
        for ln in tracing.splitlines()
        if ln.startswith("    args+=['--profiler-config',")
    ]
    if len(lines) != 1 or "'profiler':'torch'" not in lines[0]:
        raise ValueError("unsupported profiler driver")
    driver = _once(
        tracing,
        lines[0],
        "    args+=['--profiler-config',json.dumps({'profiler':'cuda','ignore_frontend':True})]",
    )
    if not all(
        driver.count("post('" + a + "_profile')") == 1 for a in ("start", "stop")
    ):
        raise ValueError("missing capture range")
    binary = Path(nsys)
    if (
        binary.name != "nsys"
        or binary.parent.name != "target-linux-x64"
        or not binary.is_absolute()
        or ".." in binary.parts
        or binary.parent.parent == Path("/")
    ):
        raise ValueError("unrecognized profiler installation")
    flags = [
        str(binary),
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--export=sqlite",
        "--output=/tmp/window",
    ]
    base = str(binary.parent.parent)
    entry = "    args+=['--chdir','/tmp','--',ve+'/bin/python','-Bu','/job/bin/'+('tracing.py' if task.startswith('UPROF') else 'trial.py')]"
    code = _once(
        text,
        entry,
        f"""    if len(sys.argv)!=3 or not task.startswith('UNSYS') or overlays:
        raise ValueError('Nsight requires a separate original-only run')
    args+=['--ro-bind',{base!r},{base!r},'--ro-bind',str(Path(__file__).with_name('driver.py')),'/job/bin/tracing.py']
    args+=['--chdir','/tmp','--']+{flags!r}+[ve+'/bin/python','-Bu','/job/bin/tracing.py']""",
    )
    compile(code, "<nsys-host>", "exec")
    compile(driver, "<nsys-driver>", "exec")
    return code, driver


def _digest(path):
    if (
        path.resolve(strict=True) != path
        or not path.is_file()
        or not path.stat().st_size
    ):
        raise ValueError("invalid Nsight artifact")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(root, name, observation):
    if not re.fullmatch("[A-Z][0-9]{1,8}", name):
        raise ValueError("bad capture id")
    pins = _check_source(root, observation)
    ns = shutil.which("nsys")
    if not ns:
        raise RuntimeError("nsys unavailable")
    text = (root / "bin/run.py").read_text()
    tracing = (root / "bin/tracing.py").read_text()
    if any(
        hashlib.sha256(s.encode()).hexdigest() != pins[p]
        for p, s in (("bin/run.py", text), ("bin/tracing.py", tracing))
    ):
        raise ValueError("launcher changed")
    binary = Path(ns).resolve(strict=True)
    code, driver = render(text, tracing, binary)
    folder = root / ("nsys-" + name)
    folder.mkdir(mode=0o700)
    (folder / "probe.py").write_text(code)
    (folder / "driver.py").write_text(driver)
    task = "UNSYS" + name
    event(folder, "nsys.start", task=task)
    launch(root, task, probe=folder / "probe.py")
    artifact = root / "scratch" / task
    summary = summarize(artifact / "window.sqlite")
    receipt = {
        "observation": observation,
        "inputs": pins,
        "task": task,
        "profiler": _digest(binary),
        "summary": summary,
        "files": {k: _digest(root / k) for k in _files(name)},
    }
    save(folder / "receipt.json", receipt)
    event(
        folder,
        "nsys.done",
        task=task,
        kernels=summary["num_kernels"],
        receipt=sha(folder / "receipt.json"),
    )
    return receipt


def _files(name):
    return (
        [f"nsys-{name}/{f}.py" for f in ("probe", "driver")]
        + [
            f"scratch/UNSYS{name}/" + f
            for f in (
                "window.nsys-rep",
                "window.sqlite",
                "lease",
                "clean",
                "command.json",
                "run-context.json",
            )
        ]
        + ["UNSYS" + name + ".control"]
    )


def read(root, name, observation, device):
    if not re.fullmatch("[A-Z][0-9]{1,8}", name):
        raise ValueError("bad capture id")
    path = root / ("nsys-" + name) / "receipt.json"
    if path.resolve(strict=True) != path or path.stat().st_size > 65536:
        raise ValueError("bad capture receipt")
    receipt = json.loads(path.read_bytes())
    task = "UNSYS" + name
    ns = shutil.which("nsys")
    if not ns:
        raise ValueError("missing profiler")
    binary = Path(ns).resolve(strict=True)
    journal = path.parent / "journal.jsonl"
    if journal.resolve(strict=True) != journal or journal.stat().st_size > 16384:
        raise ValueError("bad profiling journal")
    start, done = map(json.loads, journal.read_bytes().splitlines())
    if (
        start["event"] != "nsys.start"
        or done["event"] != "nsys.done"
        or start["task"] != task
        or done["task"] != task
        or done["receipt"] != sha(path)
        or receipt["profiler"] != _digest(binary)
    ):
        raise ValueError("unbound snapshot")
    code, driver = render(
        (root / "bin/run.py").read_text(), (root / "bin/tracing.py").read_text(), binary
    )
    if (
        code != (path.parent / "probe.py").read_text()
        or driver != (path.parent / "driver.py").read_text()
    ):
        raise ValueError("untrusted profiling driver")
    require_cleanup(root, task, 0)
    control = (root / (task + ".control")).read_text().splitlines()
    if (
        receipt["task"] != task
        or receipt["observation"] != observation
        or receipt["inputs"] != _check_source(root, observation)
        or receipt["files"] != {k: _digest(root / k) for k in _files(name)}
        or not any(line.startswith(device[:12] + " acquired ") for line in control)
        or device[:12] + " released" not in control
    ):
        raise ValueError("capture provenance mismatch")
    scratch = root / "scratch" / task
    (acquired,) = [
        i for i, msg in enumerate(control) if msg.startswith(device[:12] + " acquired ")
    ]
    (released,) = [
        i for i, msg in enumerate(control) if msg == device[:12] + " released"
    ]
    if (
        acquired >= released
        or json.loads((scratch / "run-context.json").read_bytes())["attempt_id"] != task
        or not 0
        < int((scratch / "lease").read_text())
        < json.loads((scratch / "clean").read_bytes())["time_ns"]
    ):
        raise ValueError("invalid profiling lease")
    summary = summarize(root / "scratch" / task / "window.sqlite")
    if summary != receipt["summary"]:
        raise ValueError("capture evidence mismatch")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("name")
    parser.add_argument("observation")
    args = parser.parse_args()
    os.umask(0o077)
    capture(args.site.resolve(), args.name, args.observation)
