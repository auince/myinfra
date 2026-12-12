"""Fresh, offline wheel build and install. The registry publishes only after import checks."""

from email.parser import BytesParser
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from agent_framework.schemas import canonical_digest
from .policy import PILOT, digest, normalized, pip_archive, require
from .snapshot import snapshot


def inventory(root):
    """Includes venv metadata, script entry points, all dependencies and source/wheel bytes."""
    files = {}
    require(root.is_dir() and not root.is_symlink(), "build root")
    for path in root.rglob("*"):
        key = path.relative_to(root).as_posix()
        if path.is_symlink():
            files[key] = ["link", os.readlink(path)]
        elif path.is_file():
            require(path.stat().st_nlink == 1, "linked build artifact")
            files[key] = [path.stat().st_mode, digest(path)]
        else:
            require(path.is_dir(), "unexpected build node")
            files[key] = ["dir"]
    return canonical_digest(files)


def _wheel(path, name, version=None):
    """Check the actual distribution name, not just a dependency's filename."""
    files = {}
    with zipfile.ZipFile(path) as wheel:
        info, = [p for p in wheel.namelist() if p.endswith(".dist-info/METADATA")]
        metadata = BytesParser().parsebytes(wheel.read(info))
        require(normalized(metadata["Name"]) == normalized(name)
                and (version is None or metadata["Version"] == version), "wheel identity")
        for item in wheel.infolist():
            member = item.filename
            require(not Path(member).is_absolute() and ".." not in Path(member).parts
                    and member not in files and not member.endswith((".pth", ".egg-link", ".pyc")),
                    "invalid wheel member")
            if not item.is_dir() and member.startswith(name + "/"):
                with wheel.open(item) as stream:
                    files[member] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def _install(project, repo, source, stage, root, pip, env):
    build = stage / repo
    shutil.copytree(source, build, symlinks=True)
    dest = root / "wheels" / repo
    dest.mkdir(parents=True)
    if project.name == "vllm":
        # This script edits dependency files. Never run it in the pinned source.
        subprocess.run([str(root / "venv/bin/python"), "-I", "-B", "tools/use_existing_torch.py"],
                       cwd=build, env=env, check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    inputs = inventory(build)
    pip("wheel", "--no-index", "--wheel-dir", str(dest), "--no-build-isolation", "--no-deps", str(build))
    wheel, = dest.glob("*.whl")
    files = _wheel(wheel, project.name, project.version)
    require(files and project.name + "/__init__.py" in files, "package absent from wheel")
    wheel_hash = digest(wheel)
    pip("install", "--no-index", "--no-compile", "--no-deps", str(wheel))
    return {"files": files, "wheel_sha256": wheel_hash, "wheel": wheel.as_uri(),
            "prepared_sha256": inputs, "version": project.version,
            "required": [project.name, *project.modules, *project.native],
            "native": list(project.native), "source_root": str(source)}


def build(root, scope, revision, resolve, policy):
    sources = root / "source"
    sources.mkdir()
    venv = root / "venv"
    repos = snapshot(resolve, revision, policy, root.parent, sources)
    lock = policy.lock()
    packages = {}
    with TemporaryDirectory(dir=root.parent) as tmp:
        home = Path(tmp)
        stage = home / "build"
        stage.mkdir()
        env = policy.environment(home, venv)

        def run(argv):
            subprocess.run(argv, env=env, cwd=home, check=True, timeout=policy.timeout,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)

        run([lock["python_path"], "-I", "-B", "-m", "venv", "--without-pip", str(venv)])

        def pip(*args):
            run([str(venv / "bin/python"), "-I", "-B", str(pip_archive() / "pip"),
                 "--isolated", "--disable-pip-version-check", "--no-cache-dir", *args])

        if policy.dependencies:
            deps = home / "deps"
            deps.mkdir()
            for dep in policy.dependencies:
                path = deps / Path(dep.path).name
                require(not path.exists(), "duplicate dependency")
                shutil.copyfile(dep.path, path)
                require(digest(path) == dep.sha256, "changed dependency")
                _wheel(path, path.name.split("-")[0])
            pip("install", "--no-index", "--no-compile", "--no-deps", *map(str, deps.iterdir()))

        site, = (venv / "lib").glob("python*/site-packages")
        for repo, project in policy.projects.items():
            name = project.name
            require(not (site / name).exists(), "preinstalled project")
            item = _install(project, repo, sources / repo, stage, root, pip, env)
            item.update(repos[name])
            item["build_sha256"] = canonical_digest({
                "package": item, "lock": lock,
                "upstream": {k: p["build_sha256"] for k, p in packages.items()},
            })
            packages[name] = item
        pip("check")
        for item in packages.values():
            for relative, expected in item["files"].items():
                path = site / relative
                require(path.resolve(strict=True) == path and digest(path) == expected,
                        "installed file differs from local wheel")
        for name in set(PILOT) - packages.keys():
            require(not (site / name).exists(), "untracked framework")
        require(not any(site.glob("*.pth")) and not any(site.glob("*.egg-link")),
                "mutable import path")
    return {"scope": scope, "revision_id": revision, "root": str(root),
            "site": str(site), "lock": lock, "repos": repos,
            "packages": packages, "inventory": inventory(root)}


def preflight(manifest, root, scope, revision, resolve, policy):
    require(manifest["scope"] == scope and manifest["revision_id"] == revision
            and manifest["root"] == str(root), "foreign build")
    require(snapshot(resolve, revision, policy, root.parent) == manifest["repos"],
            "source changed")
    require(policy.lock() == manifest["lock"], "build inputs changed")
    require(inventory(root) == manifest["inventory"], "build changed")
    python = root / "venv/bin/python"
    require(str(python.resolve(strict=True)) == manifest["lock"]["python_path"]
            and python.samefile(sys.executable), "interpreter changed")
