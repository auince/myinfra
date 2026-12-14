"""Read-only observations. Compiled objects alone never establish a launch."""

import ast
import hashlib
import json
import re
from pathlib import Path

from .multi_evidence import entries
from .profile import rank

_CUDA = re.compile(
    r"\b__global__\s+(?:__launch_bounds__\s*\([^()]*\)\s*)?void\s+"
    r"(?:__launch_bounds__\s*\([^()]*\)\s*)?([A-Za-z_]\w*)\s*\(",
    re.ASCII,
)
_IGNORED = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\]|\\.)*"', re.DOTALL)


def _declarations(source):
    tree = ast.parse(source)
    names, extensions = set(), set()
    jit = {"triton.jit"}
    inline = {"load_inline"}
    constants = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "triton":
                    jit.add((alias.asname or alias.name) + ".jit")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                if node.module == "triton" and alias.name == "jit":
                    jit.add(name)
                if node.module == "vllm.triton_utils" and alias.name == "triton":
                    jit.add(name + ".jit")
                if node.module == "torch.utils.cpp_extension" and alias.name == "load_inline":
                    inline.add(name)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            constants[node.targets[0].id] = node.value
        elif (
            isinstance(node, ast.Constant)
            and type(node.value) is str
            and "__global__" in node.value
        ):
            names.update(_CUDA.findall(_IGNORED.sub(" ", node.value)))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if ast.unparse(dec.func if isinstance(dec, ast.Call) else dec) in jit:
                    names.add(node.name)
        if isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Name)
            and node.func.id in inline
            or isinstance(node.func, ast.Attribute)
            and node.func.attr == "load_inline"
        ):
            expr = (
                node.args[0]
                if node.args
                else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
            )
            if isinstance(expr, ast.Name):
                expr = constants.get(expr.id)
            if (
                isinstance(expr, ast.Constant)
                and isinstance(expr.value, str)
                and re.fullmatch(r"[A-Za-z_]\w{0,79}", expr.value, re.ASCII)
            ):
                extensions.add(expr.value)
    return names, extensions


def symbols(source):
    return _declarations(source)[0]


def matches(names, profile):
    """Count exact symbol tokens in an already checked trace. Top lists can miss launches."""
    if type(profile) is not dict:
        raise ValueError("invalid kernel profile")
    nsys = profile.get("source") == "nsys"
    rows = profile.get("top_kernels" if nsys else "kernels")
    if not isinstance(rows, list) or any(
        type(r) is not dict
        or type(r.get("name")) is not str
        or type(r.get("n")) is not int
        or r["n"] <= 0
        for r in rows
    ):
        raise ValueError("invalid trace rows")
    return {
        name: sum(
            row["n"]
            for row in rows
            if not (nsys and row["name"] == "redacted")
            and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", row["name"])
        )
        for name in sorted(names)
    }


def _regular(path):
    return path.is_file() and path.resolve(strict=True) == path and path.stat().st_nlink == 1


def _objects(folder, names, extensions):
    compiled, native = [], []
    if not (names or extensions):
        return compiled, native
    if folder.resolve() != folder:
        raise ValueError("linked object directory")
    # Only the dedicated task scratch directory. Do not run nm, load ELF or
    # expose the cache path. An extension filename identifies a module, not
    # which kernel(s), if any, were executed.
    for path in sorted(folder.rglob("*")):
        if path.suffix == ".cubin" and path.stem in names:
            target, key, symbol = compiled, "symbol", path.stem
        elif path.suffix == ".so":
            module = path.stem.split(".", 1)[0]
            module = module if module in extensions else re.sub(r"_v[0-9]+$", "", module)
            if module not in extensions:
                continue
            target, key, symbol = native, "module", module
        else:
            continue
        if not _regular(path) or not 0 < path.stat().st_size < 67108864:
            continue
        with path.open("rb") as stream:
            if key == "module":
                if stream.read(4) != b"\x7fELF":
                    continue
                stream.seek(0)
            target.append(
                {key: symbol, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
            )
    return compiled, native


def artifacts(root: Path, task, label, *, profile=None):
    if not re.fullmatch(r"[a-z][0-9]+r[0-9]+", label) or task != "UC" + label.upper():
        raise ValueError("candidate identity mismatch")
    build = root / ("build-" + label)
    manifest = build / "build.json"
    if not _regular(manifest) or manifest.stat().st_size > 1048576:
        raise ValueError("invalid build manifest")
    meta = json.loads(manifest.read_bytes())
    source = root.parents[1] / "vllm"
    before, after, extensions = set(), set(), set()
    checkout = root / ("checkout-" + label) if profile is not None else None
    for _, original, edited in entries(build, meta, source, checkout=checkout):
        before.update(symbols(original.read_text()))
        declared, modules = _declarations(edited.read_text())
        after.update(declared)
        extensions.update(modules)
    # Moving an existing entry between edited files must not create a new one.
    names = sorted(after - before)
    compiled, native = _objects(root / "scratch" / task, names, extensions)
    report = {"new_symbols": names, "compiled": compiled}
    if native:
        report["native_objects"] = native
    if "files" in meta:
        report["bundle"] = {k: meta[k] for k in ("base_sha256", "source_sha256", "compiled_sha256")}
    if profile is not None:
        (path,) = (root / "scratch" / ("UPROF" + label.upper()) / "prof").glob("*.pt.trace.json.gz")
        if not _regular(path):
            raise ValueError("invalid independent trace")
        observed = rank(path)
        if json.dumps(observed, sort_keys=True, allow_nan=False) != json.dumps(
            profile, sort_keys=True, allow_nan=False
        ):
            raise ValueError("independent trace mismatch")
        report.update(
            kernel_invocations=matches(names, observed), trace_sha256=observed["trace_sha256"]
        )
    return report
