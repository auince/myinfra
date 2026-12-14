"""Observe compiled device objects. Object presence alone does not establish a kernel launch."""

import ast
import re
from pathlib import Path

from .observe import sha


def symbols(source):
    tree = ast.parse(source)
    triton = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d).split("(")[0].endswith(".jit") for d in node.decorator_list)
    }
    native = {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        for name in re.findall(r"__global__\s+void\s+(\w+)\s*\(", node.value)
    }
    return triton | native


def artifacts(root: Path, task, label):
    build = root / ("build-" + label)
    import json

    meta = json.loads((build / "build.json").read_bytes())
    original = root.parents[1] / "vllm" / meta["file"]
    if sha(original) != meta["base_sha256"] or sha(build / "edited.py") != meta["source_sha256"]:
        raise ValueError("source changed")
    names = sorted(symbols((build / "edited.py").read_text()) - symbols(original.read_text()))
    scratch = root / "scratch" / task
    objects = []
    for path in scratch.rglob("*.cubin"):
        if (
            path.is_file()
            and path.resolve() == path
            and path.stat().st_size < 67108864
            and path.stem in names
        ):
            objects.append({"symbol": path.stem, "sha256": sha(path)})
    return dict(new_symbols=names, compiled=objects)
