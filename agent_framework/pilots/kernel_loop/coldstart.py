"""Build an opt-in, immutable import cache for the isolated Qwen3 pilot.

Run make_cache once as the trusted site owner with the launcher's CPython.
Call render on each new site's trusted bin/run.py before collecting its first
observation. Neither operation changes a running site or imports model code.
"""

import ast
import hashlib
import importlib.util
import inspect
import json
import os
import py_compile
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# The immutable registry result belongs to this pilot and the installed Qwen3 module.
_INFO = "vllm-model_executor-models-qwen3-Qwen3ForCausalLM.json"
_QWEN = "vllm/model_executor/models/qwen3.py"
_REGISTRY = "vllm/model_executor/models/registry.py"
_EDITABLE = ("vllm/model_executor/", "vllm/v1/", "vllm/compilation/")
_PACKAGES = (
    "torch vllm torchgen triton numpy sympy transformers tokenizers huggingface_hub "
    "fastapi pydantic starlette uvicorn aiohttp requests regex msgspec safetensors "
    "networkx jinja2 tqdm anyio PIL packaging psutil"
).split()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(folder):
    """Include paths as well as contents, rejecting any added file or link."""
    digest = hashlib.sha256()
    for base, dirs, names in os.walk(folder, onerror=_unreadable):
        dirs.sort()
        for name in dirs:
            if os.path.islink(os.path.join(base, name)):
                raise ValueError("linked import directory")
        for name in sorted(names):
            p = os.path.join(base, name)
            if os.path.islink(p) or not os.path.isfile(p):
                raise ValueError("invalid import cache entry")
            digest.update(os.fsencode(os.path.relpath(p, folder)) + b"\0")
            with open(p, "rb") as source:
                digest.update(hashlib.file_digest(source, "sha256").digest())
    return digest.hexdigest()


def _unreadable(error):
    raise error


def _runtime(ve, pkg, desc, root):
    python = Path(ve) / "bin/python"
    if python.resolve(strict=True) != Path(sys.executable).resolve(strict=True):
        raise ValueError("different launch interpreter")
    return dict(
        python=_sha(python),
        version=sys.version,
        pkg=str(pkg),
        manifest=_sha(desc),
        build=_sha(root / "checked.json"),
        registry=_sha(pkg / "vllm/model_executor/models/registry.py"),
        model=_sha(pkg / "vllm/model_executor/models/qwen3.py"),
    )


def _source_layout(script):
    """Parse only literal paths from the approved launcher, without executing it."""
    paths = {}
    for node in ast.parse(script).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        field = node.targets[0]
        if not isinstance(field, ast.Name) or field.id not in ("ve", "pkg", "desc"):
            continue
        value = node.value
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "Path"
        ):
            (value,) = value.args
        path = Path(ast.literal_eval(value))
        if path.resolve(strict=True) != path:
            raise ValueError("noncanonical environment")
        paths[field.id] = path
    return paths["ve"], paths["pkg"], paths["desc"]


def _sources(pkg):
    std = Path(sys.base_prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    if pkg.name != "site-packages":
        raise ValueError("invalid package directory")
    for base in (std, *(pkg / name for name in _PACKAGES)):
        if not base.is_dir():
            continue
        if base != std and base.resolve() not in (base, std / "site-packages" / base.name):
            raise ValueError("unexpected dependency link")
        for directory, dirs, files in os.walk(base, onerror=_unreadable):
            dirs[:] = [
                d
                for d in dirs
                if d not in ("site-packages", "__pycache__", "test", "tests")
                and not os.path.islink(os.path.join(directory, d))
            ]
            for name in files:
                path = Path(directory, name)
                if not name.endswith(".py") or path.is_symlink():
                    continue
                if base != std and path.relative_to(pkg).as_posix().startswith(_EDITABLE):
                    continue
                yield path


def _compile(item):
    path, prefix = item
    # Use the logical absolute path, including any venv alias used by importlib.
    name = f"{path.stem}.{sys.implementation.cache_tag}.pyc"
    target = prefix / path.relative_to("/").with_name(name)
    try:
        py_compile.compile(
            str(path),
            cfile=str(target),
            doraise=True,
            optimize=0,
            invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
        )
    except py_compile.PyCompileError:
        # Optional dependencies may ship Python syntax for another interpreter.
        # Preserve normal source-import errors if such a module is ever requested.
        # PyCompileError itself cannot travel through ProcessPoolExecutor.
        target.unlink(missing_ok=True)
        return 0
    with target.open("rb") as file:
        if file.read(8) != importlib.util.MAGIC_NUMBER + (3).to_bytes(4, "little"):
            raise ValueError("expected checked-hash bytecode")
    return 1


def make_cache(original_site, cache_dir, *, baseline="UBF1", workers=4):
    """Build only from trusted packages and one baseline. Return the digest to pin."""
    root, cache = Path(original_site).resolve(strict=True), Path(cache_dir).absolute()
    if not re.fullmatch("UB[A-Z][0-9]{1,8}", baseline) or not 1 <= workers <= 16:
        raise ValueError("invalid baseline or worker count")
    if cache.resolve() != cache or cache.is_relative_to(root):
        raise ValueError("use a new external cache directory")
    ve, pkg, desc = _source_layout((root / "bin/run.py").read_text())
    runtime = _runtime(ve, pkg, desc, root)
    deployed = json.loads(desc.read_bytes())["packages"]
    build = json.loads((root / "checked.json").read_bytes())
    trial = root / "scratch" / baseline
    raw = trial / "vllm/modelinfos" / _INFO
    if raw.resolve() != raw or not raw.is_file() or raw.stat().st_size > 8192:
        raise ValueError("invalid model metadata")
    ctx = json.loads((trial / "run-context.json").read_bytes())
    metadata = json.loads(raw.read_bytes())
    module = pkg / _QWEN
    key = hashlib.md5(
        module.name.encode() + b"\0" + module.read_bytes() + b"\0", usedforsecurity=False
    ).hexdigest()
    if not (
        ctx["attempt_id"] == baseline
        and ctx["framework_commit"]
        == build["packages"]["vllm"]["commit"]
        == deployed["vllm"]["commit"]
        and json.loads((trial / "clean").read_bytes())["code"] == 0
        and metadata["hash"] == key
        and metadata["modelinfo"]["architecture"] == "Qwen3ForCausalLM"
        and deployed["vllm"]["files"][_QWEN] == runtime["model"]
        and deployed["vllm"]["files"][_REGISTRY] == runtime["registry"]
    ):
        raise ValueError("mismatched model or baseline")
    paths = list(_sources(pkg))
    for path in paths:
        if path.is_relative_to(pkg) and path.relative_to(pkg).parts[0] in ("torch", "vllm"):
            relative = path.relative_to(pkg)
            if _sha(path) != deployed[relative.parts[0]]["files"][relative.as_posix()]:
                raise ValueError("changed deployed source")
    cache.mkdir(mode=0o700)
    prefix = cache / "pyc"
    prefix.mkdir(mode=0o700)
    jobs = ((path, prefix) for path in paths)
    if workers == 1:
        count = sum(map(_compile, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            count = sum(pool.map(_compile, jobs, chunksize=32))
    manifest = dict(
        runtime=runtime,
        pyc_sha256=_tree(prefix),
        count=count,
        skipped=len(paths) - count,
        info_filename=_INFO,
        modelinfo=metadata,
    )
    path = cache / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, allow_nan=False))
    return _sha(path)


def _attach(cache, pin, root, work, ve, pkg, desc, env, args, changed):
    cache = Path(cache)
    prefix = cache / "pyc"
    manifest = cache / "manifest.json"
    if (
        cache.resolve() != cache
        or cache.stat().st_uid != os.getuid()
        or cache.stat().st_mode & 0o077
        or prefix.is_symlink()
        or not prefix.is_dir()
        or manifest.is_symlink()
        or _sha(manifest) != pin
    ):
        raise ValueError("untrusted import cache")
    record = json.loads(manifest.read_bytes())
    if record["runtime"] != _runtime(ve, pkg, desc, root) or _tree(prefix) != record["pyc_sha256"]:
        raise ValueError("import cache or deployment changed")
    if changed:
        path = pkg / changed
        pyc = path.relative_to("/").with_name(f"{path.stem}.{sys.implementation.cache_tag}.pyc")
        if os.path.lexists(prefix / pyc):
            raise ValueError("candidate must have no cached bytecode")
    isolated = "/myinfra-ro-pyc"
    args.extend(["--ro-bind", str(prefix), isolated])
    env["PYTHONPYCACHEPREFIX"] = isolated
    allow_info = not changed or changed.startswith(
        ("vllm/v1/worker/", "vllm/v1/core/", "vllm/v1/sample/")
    )
    if allow_info:
        folder = work / "vllm/modelinfos"
        folder.mkdir(parents=True, mode=0o700)
        with (folder / record["info_filename"]).open("x") as output:
            json.dump(record["modelinfo"], output)
    print(
        "coldstart",
        pin,
        "checked_pyc",
        record["count"],
        "skipped",
        record["skipped"],
        "seed_modelinfo",
        allow_info,
        flush=True,
    )


def render(original_run_text, cache_dir, cache_sha256):
    """Render an independent run.py with the immutable cache pin in its own source."""
    anchor = "    args+=overlays\n"
    if original_run_text.count(anchor) != 1 or not re.fullmatch("[a-f0-9]{64}", cache_sha256):
        raise ValueError("unsupported launcher or pin")
    cache = str(Path(cache_dir).absolute())
    functions = (_sha, _unreadable, _tree, _runtime, _attach)
    header = "import hashlib\n" + "\n".join(inspect.getsource(fn) for fn in functions)
    call = (
        f"    _attach({cache!r}, {cache_sha256!r}, root, work, ve, pkg, desc, env, args, "
        "diff if overlays else None)\n"
    )
    result = header + "\n" + original_run_text.replace(anchor, anchor + call)
    compile(result, "bin/run.py", "exec")
    return result
