"""Derive an isolated, CPU-local Qwen launcher with atomic read-only source overlays."""

import argparse
import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .fastsite import _check_source, _restore_guard
from .observe import save, sha


def _affinity(text, topology):
    (gpu,) = re.findall(r"gpu_index=(\d+)\)", text)
    (row,) = [
        r.split()
        for r in topology.splitlines()
        if r.split()[:1] == ["GPU" + gpu] and "Affinity" not in r.split()
    ]
    field = row[-3]
    cpus = set()
    if not re.fullmatch(r"[0-9,-]{1,500}", field):
        raise ValueError("missing CPU topology")
    for span in field.split(","):
        a, _, b = span.partition("-")
        if int(b or a) - int(a) > 4096:
            raise ValueError("invalid CPU range")
        cpus.update(range(int(a), int(b or a) + 1))
    cpus &= os.sched_getaffinity(0)
    if len(cpus) < 4:
        raise ValueError("insufficient CPU affinity")
    return sorted(cpus)


def _manifest_files(meta):
    import hashlib
    import json
    import re

    if "files" not in meta:
        rows = [meta]
    else:
        rows = meta["files"]
        if "file" in meta or not 2 <= len(rows) <= 3:
            raise ValueError("invalid file count")
        if any(
            set(row) != {"file", "base_sha256", "source_sha256", "compiled_sha256"} for row in rows
        ):
            raise ValueError("unexpected manifest member")
        for key in ("base_sha256", "source_sha256", "compiled_sha256"):
            digest = json.dumps(
                {r["file"]: r[key] for r in rows}, sort_keys=True, separators=(",", ":")
            ).encode()
            if hashlib.sha256(digest).hexdigest() != meta[key]:
                raise ValueError("manifest mismatch")
    names = [r["file"] for r in rows]
    if sorted(set(names)) != names or not all(
        re.fullmatch(r"vllm/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py", p) for p in names
    ):
        raise ValueError("untrusted source list")
    return rows


def _overlay(root, checkout, source, pkg, desc, base, sha, host_cmd):
    import hashlib
    import json
    import re
    from pathlib import Path

    if (
        not re.fullmatch(r"checkout-[a-z][0-9]+r[0-9]+", checkout.name)
        or checkout.resolve(strict=True) != checkout
        or checkout.parent != root
    ):
        raise ValueError("bad checkout")
    record = root / checkout.name.replace("checkout-", "build-") / "build.json"
    if record.resolve(strict=True) != record or not record.is_file():
        raise ValueError("linked candidate metadata")
    meta = json.loads(record.read_bytes())
    if meta["commit"] != sha or meta["base"] != base:
        raise ValueError("checkout identity")
    rows = _manifest_files(meta)
    files = [r["file"] for r in rows]
    diff = host_cmd(
        "git", "-C", str(checkout), "diff", "--no-renames", "--name-only", base, "HEAD"
    ).splitlines()
    if diff != files:
        raise ValueError("Git bundle differs")
    installed = json.loads(desc.read_bytes())["packages"]["vllm"]["files"]
    overlay = []
    for row in rows:
        path = row["file"]
        for folder, digest in [
            (pkg, row["base_sha256"]),
            (Path(source), row["base_sha256"]),
            (checkout, row["source_sha256"]),
        ]:
            item = folder / path
            if (
                item.resolve(strict=True) != item
                or not item.is_file()
                or hashlib.sha256(item.read_bytes()).hexdigest() != digest
            ):
                raise ValueError("source identity")
        if installed[path] != row["base_sha256"] or row["base_sha256"] == row["source_sha256"]:
            raise ValueError("changed deployment")
        overlay.extend(["--ro-bind", str(checkout / path), str(pkg / path)])
    return files, overlay


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected launcher template")
    return text.replace(old, new)


def render(text, cpus):
    if not cpus or sorted(set(cpus)) != cpus or any(type(n) is not int or n < 0 for n in cpus):
        raise ValueError("invalid CPU set")
    text = _once(
        text,
        "root=Path.cwd()",
        f"""root=Path.cwd()
_local_cpus={cpus!r}
if not set(_local_cpus)<=os.sched_getaffinity(0):
    raise ValueError('CPU topology unavailable')
os.sched_setaffinity(0,_local_cpus)
print("site_cpu_count",len(os.sched_getaffinity(0)),flush=True)
{inspect.getsource(_manifest_files)}
{inspect.getsource(_overlay)}
""",
    )
    start = text.index("    diff=host_cmd('git','-C',str(vsrc),'diff'")
    end = text.index("def _restore_guard(")
    if not start < end or "overlays=['--ro-bind'" not in text[start:end]:
        raise ValueError("unknown overlay")
    text = (
        text[:start]
        + """    members,overlays=_overlay(root,vsrc,v['path'],pkg,desc,v['commit'],sha,host_cmd)
    diff=members[0]
    print('overlay_count',len(members),flush=True)
"""
        + text[end:]
    )
    text = _once(
        text,
        "    if changed:\n        path = pkg / changed",
        "    for item in changed or []:\n        path = pkg / item",
    )
    text = _once(
        text, "allow_info = not changed or changed.startswith(", "allow_info = all(item.startswith("
    )
    text = _once(
        text, "    )\n    if allow_info:", "    ) for item in changed or [])\n    if allow_info:"
    )
    text = _once(text, "diff if overlays else None)", "members if overlays else None)")
    old = inspect.getsource(_restore_guard)
    before, block = old.split('    path = meta["file"]', 1)
    body, after = block.split('    with (root / (task + ".restore.json"))', 1)
    loop = '    for row in _manifest_files(meta):\n        path = row["file"]' + "".join(
        "\n    " + line if line else "\n"
        for line in body.replace('meta["base_sha256"]', 'row["base_sha256"]')
        .replace('meta["source_sha256"]', 'row["source_sha256"]')
        .split("\n")[1:]
    )
    new = (
        before
        + loop
        + '    with (root / (task + ".restore.json"))'
        + after.replace("sha256=original", 'sha256=meta["base_sha256"]')
    )
    text = _once(text, old, new)
    compile(text, "<bundle-launcher>", "exec")
    return text


def capable(root):
    proof = root / "bundle-release.json"
    if not proof.is_file() or proof.resolve() != proof:
        return False
    data = json.loads(proof.read_bytes())
    return data.get("version") == 1 and data["launcher"] == sha(root / "bin/run.py")


def install(root, dest, observation, cpus):
    pins = _check_source(root, observation)
    if root.resolve() != root or dest.parent != root.parent or os.path.lexists(dest):
        raise ValueError("require new sibling site")
    text = (root / "bin/run.py").read_text()
    old = json.loads((root / "runtime-release.json").read_bytes())
    if old["launcher"] != pins["bin/run.py"] or sha(root / "bin/run.py") != old["launcher"]:
        raise ValueError("unverified launcher")
    code = render(text, cpus)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".atomic-") as tmp:
        dst = Path(tmp) / "site"
        dst.mkdir(mode=0o700)
        (dst / "scratch").mkdir(mode=0o700)
        for name, digest in old["immutable"].items():
            path = root / name
            if (
                ".." in Path(name).parts
                or Path(name).is_absolute()
                or path.resolve(strict=True) != path
                or sha(path) != digest
            ):
                raise ValueError("site file changed")
            (dst / name).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(path, dst / name)
            if sha(dst / name) != digest:
                raise ValueError("copied file changed")
        (dst / "bin/run.py").write_text(code)
        save(
            dst / "bundle-release.json",
            {
                "version": 1,
                "source_launcher": old["launcher"],
                "launcher": sha(dst / "bin/run.py"),
                "cpus": cpus,
            },
        )
        if os.path.lexists(dest):
            raise ValueError("site already exists")
        dst.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, action="append", nargs=2, required=True)
    parser.add_argument("--observation", required=True)
    a = parser.parse_args()
    os.umask(0o077)
    topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, timeout=5)
    used = set()
    for src, dst in a.site:
        cpus = _affinity((src / "bin/run.py").read_text(), topo)
        if used.intersection(cpus):
            raise ValueError("overlapping CPU sets")
        used.update(cpus)
        install(src, dst, a.observation, cpus)
