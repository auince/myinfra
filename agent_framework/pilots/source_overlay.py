"""Static checks and private package copies for source-overlay pilots."""

from __future__ import annotations

import ast
import copy
import difflib
import os
import re
import shutil
import tokenize
from collections import deque
from collections.abc import Mapping
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from typing import Any

from .kernel_loop.materialize import (
    _BUILTIN_CALLS, _FORBIDDEN, _SAFE_CLASS_DUNDERS, _apply, _guard, _judge_name,
    explain_guard_error, explain_preflight,
)
from .stage_gate import SCREEN_FIELDS, validate_screen_options
from .worker_launch import normalize_system_aliases


def _interface(source):
    return {key: [ast.dump(node) for node in nodes]
            for key, nodes in _interface_nodes(source).items()}


def _interface_nodes(source):
    interfaces = {}

    def collect(body, scope):
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            key = (*scope, node.name)
            nested = list(node.body) if isinstance(node, ast.ClassDef) else None
            node.body = []
            interfaces.setdefault(key, []).append(node)
            if isinstance(node, ast.ClassDef):
                collect(nested, key)

    collect(ast.parse(source).body, ())
    return interfaces


def _without_signature(node):
    clone = copy.deepcopy(node)
    clone.args = None
    return ast.dump(clone)


def _private_module_function(key, nodes):
    return (len(key) == 1 and key[-1].startswith("_") and not key[-1].startswith("__")
            and nodes and all(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in nodes))


def _has_load_reference(source, name):
    return any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id == name
               for node in ast.walk(ast.parse(source)))


def _is_train_mode_override(key, old, new):
    """Allow adding `def train(self, mode=True)` on an existing class (e.g. to clear eval caches)."""
    if len(key) < 2 or key[:-1] not in old or key[-1] != "train":
        return False
    nodes = new.get(key)
    if not nodes or len(nodes) != 1 or not isinstance(nodes[0], ast.FunctionDef):
        return False
    args = nodes[0].args
    positional = args.posonlyargs + args.args
    if len(positional) != 2 or len(args.defaults) != 1:
        return False
    if args.vararg or args.kwarg or args.kwonlyargs:
        return False
    default = args.defaults[0]
    return isinstance(default, ast.Constant) and default.value is True


def _interface_preserved(before, after, *, allow_new_public=False):
    old, new = _interface_nodes(before), _interface_nodes(after)
    for key, old_nodes in old.items():
        new_nodes = new.get(key)
        if new_nodes is None:
            if _private_module_function(key, old_nodes) and not _has_load_reference(after, key[-1]):
                continue
            return False
        if len(new_nodes) != len(old_nodes):
            return False
        for old_node, new_node in zip(old_nodes, new_nodes):
            if ast.dump(new_node) == ast.dump(old_node):
                continue
            if (_private_module_function(key, old_nodes)
                    and isinstance(new_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and _without_signature(new_node) == _without_signature(old_node)):
                continue
            return False
    if allow_new_public:
        return True

    def private(name):
        return name.startswith("_") and not name.startswith("__")

    added = new.keys() - old.keys()
    for key in added:
        name = key[-1]
        if private(name) or _is_train_mode_override(key, old, new):
            continue
        if name.startswith("__") and name not in _SAFE_CLASS_DUNDERS:
            return False
        # Every added ancestor is itself checked, including public outer classes.
        if not any(private(key[i - 1]) and key[:i] in added for i in range(1, len(key))):
            return False
    return True


_EXCLUDED = {"tests", "__pycache__", "agent_framework", "agent_framework.py"}
_RESERVED = {n.casefold() for n in _FORBIDDEN | _BUILTIN_CALLS | _EXCLUDED | {"_pipeline", "myinfra_native"}}
_SYSTEM_DIRS = tuple(Path(p).resolve() for p in ("/etc", "/dev", "/proc", "/sys"))
_BROAD_ROOTS = {Path(p).resolve() for p in ("/", "/var", "/tmp", "/root")}


def _overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def is_valid_extra_package_name(package: str) -> bool:
    return (isinstance(package, str) and package.isidentifier() and not package.startswith("_")
            and not _judge_name(package) and package.casefold() not in _RESERVED)


def _validate_extra_packages(source, package_name, extra_packages):
    if extra_packages is None:
        return {}
    if not isinstance(extra_packages, Mapping):
        raise ValueError("invalid extra packages")
    if not extra_packages:
        return {}
    names = {package_name.casefold()} if package_name else set()
    roots = [source.resolve()] if source is not None else []
    home = Path.home().resolve()
    for package, root in extra_packages.items():
        if not is_valid_extra_package_name(package) or package.casefold() in names:
            raise ValueError("invalid extra package name")
        # A venv under home or a temporary checkout is fine. Never grant the
        # roots themselves, an enclosing checkout or a system/device tree.
        if (not isinstance(root, Path) or not root.is_absolute() or not root.is_dir() or root.is_symlink()
                or root.resolve() != root or (root / "__init__.py").is_symlink() or not (root / "__init__.py").is_file()
                or root in _BROAD_ROOTS or home.is_relative_to(root)
                or any(_overlap(root, other) for other in _SYSTEM_DIRS)
                or any(_judge_name(part) or part.casefold() in {
                           ".ssh", ".aws", ".gnupg", ".config", ".kube", "agent_framework", "myinfra_native", "_pipeline"}
                       for part in root.parts)):
            raise ValueError("invalid extra package directory")
        names.add(package.casefold())
        roots.append(root)
    # Sorting path components places every ancestor immediately before its
    # first descendant. Check overlaps once, including the primary checkout.
    roots.sort(key=lambda path: path.parts)
    if any(right.is_relative_to(left) for left, right in pairwise(roots)):
        raise ValueError("invalid extra package directory")
    return dict(extra_packages)


def _valid_name(name):
    return (isinstance(name, str) and name.endswith(".py") and "\\" not in name and "\x00" not in name
            and all(p and not p.startswith(".") and p.casefold() not in _EXCLUDED and not _judge_name(p)
                    for p in name.split("/")))


def _checked_path(path):
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("unsafe source path") from exc
    if path.is_symlink() or resolved != path.absolute():
        raise ValueError("unsafe source path")
    return path


def source_path(source, name, extra_sources, extra_packages: Mapping[str, Path] | None = None):
    """Read a parent's private copy first, falling back to authorized originals."""
    packages = _validate_extra_packages(source, None, extra_packages)
    return _source_path(source.resolve(), name, extra_sources, packages)


def _source_path(source, name, extra_sources, packages):
    if not _valid_name(name):
        raise ValueError("invalid source path")
    path = _checked_path(source / name)
    if path.exists():
        return path
    package, _, relative = name.partition("/")
    if package == "_pipeline" and name in (extra_sources or {}):
        return _checked_path(extra_sources[name])
    if package in packages and not (source / package).exists():
        return _checked_path(packages[package] / relative)
    return path


def validate_targets(source, targets, package_name="transformers", extra_sources: Mapping[str, Path] | None = None,
                     *, allow_namespace_package=False, extra_packages: Mapping[str, Path] | None = None):
    source = source.resolve()
    package = source / package_name
    init = package / "__init__.py"
    if (not package_name.isidentifier() or package.is_symlink() or init.is_symlink()
            or not package.is_dir() or not targets
            or (not init.is_file() and (not allow_namespace_package or init.exists()))):
        raise ValueError(f"expected {package_name} source checkout and at least one target")
    packages = _validate_extra_packages(source, package_name, extra_packages)
    extras = extra_sources or {}
    for name, path in extras.items():
        if (not isinstance(name, str) or not re.fullmatch(r"_pipeline/[A-Za-z_][A-Za-z0-9_]*\.py", name)
                or not isinstance(path, Path) or path.suffix != ".py" or path.resolve() != path
                or not path.is_file() or path.is_relative_to(source)
                or (source / "_pipeline").is_symlink()):
            raise ValueError("invalid pipeline source")
    for name in (*targets, *extras):
        if not _is_allowed_package_file(name, package_name, extras, packages):
            raise ValueError(f"invalid source target: {name}")
        path = _source_path(source, name, extras, packages)
        if path.suffix != ".py" or not path.is_file():
            raise ValueError(f"invalid source target: {name}")


def _compile_source(name, text):
    # Ensure Python will decode exactly the source inspected by the AST guard.
    try:
        if tokenize.detect_encoding(BytesIO(text.encode()).readline)[0] != "utf-8":
            raise ValueError("expected UTF-8 Python source")
        compile(text, name, "exec")
    except SyntaxError as exc:
        raise ValueError(f"invalid Python syntax in {name} at line {exc.lineno}") from exc


def is_allowed_package_file(rel_path: str, package_name: str,
                            extra_sources: Mapping[str, Path] | None = None,
                            extra_packages: Mapping[str, Path] | None = None) -> bool:
    if not isinstance(package_name, str):
        return False
    try:
        packages = _validate_extra_packages(None, package_name, extra_packages)
    except (ValueError, RuntimeError, OSError):
        return False
    return _is_allowed_package_file(rel_path, package_name, extra_sources, packages)


def _is_allowed_package_file(rel_path, package_name, extra_sources, packages):
    """Check a single path against roots validated once for this batch."""
    if not _valid_name(rel_path) or not package_name.isidentifier():
        return False
    package, _, relative = rel_path.partition("/")
    try:
        if package == "_pipeline":
            path = (extra_sources or {}).get(rel_path)
            if not isinstance(path, Path) or not re.fullmatch(r"_pipeline/[A-Za-z_][A-Za-z0-9_]*\.py", rel_path):
                return False
            _checked_path(path)
            return True
        if package == package_name:
            return bool(relative)
        if package not in packages or not relative:
            return False
        _checked_path(packages[package] / relative)
    except (ValueError, RuntimeError, OSError):
        return False
    return True


def list_package_files(source: Path, *, package_name: str,
                       extra_sources: Mapping[str, Path] | None = None,
                       extra_packages: Mapping[str, Path] | None = None,
                       limit: int | None = None) -> list[str]:
    if not package_name.isidentifier() or (source / package_name).is_symlink():
        return []
    packages = _validate_extra_packages(source, package_name, extra_packages)
    names = {n for n in extra_sources or {} if n.startswith("_pipeline/")
             and is_allowed_package_file(n, package_name, extra_sources)}
    for package, original in {package_name: source / package_name, **packages}.items():
        local = source / package
        if local.is_symlink():
            raise ValueError("unsafe package directory")
        root = local if local.is_dir() else original
        for path in root.rglob("*.py"):
            name = f"{package}/{path.relative_to(root).as_posix()}"
            if not path.is_symlink() and path.is_file() and is_allowed_package_file(name, package):
                names.add(name)
    files = sorted(names)
    return files if limit is None else files[:max(0, limit)]


_PRIORITY_DIRS = ("models", "generation", "layers", "kernels", "attention", "optimization", "trainer")
_CORE_PACKAGES = ("transformers", "vllm", "trl", "peft", "accelerate", "torch", "triton",
                  "torchvision", "ultralytics", "datasets", "timm", "flash_attn", "tokenizers")
_PRIMARY_LIMIT = 160
_CATALOG_LIMIT = 280
_PACKAGE_LIMIT = 48


def _balanced_files(catalog, targets, limit, *, companion=False):
    """Select one file per directory per round, preserving target order."""
    selected = list(dict.fromkeys(targets))[:limit]
    placed = set(selected)
    target_dirs = {Path(n).parent for n in targets}
    groups = {}
    if companion:
        catalog = sorted(catalog, key=lambda n: n.endswith("/__init__.py"))
    for name in catalog:
        if name not in placed:
            groups.setdefault(Path(name).parent, deque()).append(name)

    def priority(parent):
        hot = companion and any(key in parent.as_posix().casefold() for key in _PRIORITY_DIRS)
        init_only = companion and groups[parent][0].endswith("/__init__.py")
        return parent not in target_dirs, init_only, not hot, len(parent.parts), parent.as_posix()

    directories = deque(sorted(groups, key=priority))
    while directories and len(selected) < limit:
        parent = directories.popleft()
        selected.append(groups[parent].popleft())
        if groups[parent]:
            directories.append(parent)
    return selected


def _environment_sample(package, root):
    """Bound directory visits as well as results. Never follow package links."""
    pending = deque([root])
    files = []
    for _ in range(_PACKAGE_LIMIT if package in _CORE_PACKAGES else 8):
        if not pending:
            break
        directory = pending.popleft()
        children, modules = [], []
        try:
            entries = os.scandir(directory)
        except OSError:
            continue
        with entries:
            for entry in entries:
                name = entry.name
                if name.startswith(".") or name.casefold() in _EXCLUDED or _judge_name(name):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    children.append(directory / name)
                elif name.endswith(".py") and entry.is_file(follow_symlinks=False):
                    relative = (directory / name).relative_to(root).as_posix()
                    if _valid_name(relative):
                        modules.append(f"{package}/{relative}")
        pending.extend(sorted(children, key=lambda p: (p.name not in _PRIORITY_DIRS, p.name)))
        files.extend(sorted(modules)[:_PACKAGE_LIMIT])
    yield from _balanced_files(files, (), _PACKAGE_LIMIT, companion=True)


def _environment_files(packages, targets, limit):
    """Round-robin across core ML packages first, then the rest of the environment."""
    selected = dict.fromkeys(name for name in targets if name.partition("/")[0] in packages)
    for group in (_CORE_PACKAGES, sorted(packages.keys() - set(_CORE_PACKAGES))):
        if len(selected) >= limit:
            break
        samples = deque(_environment_sample(p, packages[p]) for p in group if p in packages)
        while samples and len(selected) < limit:
            sample = samples.popleft()
            name = next(sample, None)
            if name is not None:
                selected[name] = None
                samples.append(sample)
    return list(selected)[:limit]


class SourceScope:
    """Resolve authority once. Plans can focus on files but cannot widen the caller's scope."""

    def __init__(self, source, package, targets, *, restricted, extra_sources=None, allow_namespace_package=False,
                 extra_packages: Mapping[str, Path] | None = None):
        self.package = package
        self.extras = extra_sources or {}
        validate_targets(source, targets, package, self.extras, allow_namespace_package=allow_namespace_package,
                         extra_packages=extra_packages)
        self.extra_packages = dict(extra_packages or {})
        # Only a parent overlay may supply a local copy of an external input.
        # Never mistake an unrelated checkout entry for that private copy.
        for name in (*self.extras, *self.extra_packages):
            local = source / name
            if local.exists() or local.is_symlink():
                raise ValueError(f"checkout shadows an authorized source: {name}")
        self.targets = tuple(dict.fromkeys(targets))
        self.allowed_files = frozenset(self.targets) if restricted else None
        if restricted:
            self.package_files = list(self.targets)
        else:
            catalog = list_package_files(source, package_name=package, extra_sources=self.extras)
            primary = (package + "/", "_pipeline/")
            self.package_files = _balanced_files(
                catalog, [n for n in (*self.targets, *self.extras) if n.startswith(primary)], _PRIMARY_LIMIT)
            if self.extra_packages:
                self.package_files.extend(_environment_files(
                    self.extra_packages, self.targets, _CATALOG_LIMIT - len(self.package_files)))

    @property
    def package_edits(self):
        return self.allowed_files is None

    def optimizer_inputs(self, source, plan, branch):
        fields = dict(package_name=self.package, package_files=self.package_files)
        if self.package_edits:
            fields["allowed_new_file_prefix"] = f"{self.package}/_myinfra_kernels/"
            if self.extra_packages:
                names = sorted(self.extra_packages)
                fields["environment_packages"] = fields["extra_packages"] = names
                fields["allowed_new_file_prefixes"] = [
                    f"{p}/_myinfra_kernels/" for p in (self.package, *names)]
            references = re.findall(r"[\w./-]+\.py\b", " ".join(
                branch[k] for k in ("focus", "instructions", "hypothesis")))
            requested = [*branch.get("target_files", []), *plan.get("target_files", []), *references]
            source = source.resolve()
            packages = _validate_extra_packages(source, self.package, self.extra_packages)
            selected = [name for name in requested
                        if _is_allowed_package_file(name, self.package, self.extras, packages)
                        and _source_path(source, name, self.extras, packages).is_file()]
        else:
            # Do not probe guessed paths outside the explicit set, even for existence.
            selected = []
        fields["target_files"] = list(dict.fromkeys([*selected, *self.targets]))
        return fields


def _merge_text(name, original, left, right):
    lines = original.splitlines(True)
    hunks = set()
    for text in (left, right):
        changed = text.splitlines(True)
        matcher = difflib.SequenceMatcher(None, lines, changed, autojunk=False)
        for tag, start, end, i, j in matcher.get_opcodes():
            if tag != "equal":
                hunks.add((start, end, "".join(changed[i:j])))
    result, cursor, insertion = [], 0, None
    for start, end, replacement in sorted(hunks):
        if start < cursor or start == end == insertion:
            raise ValueError(f"merge conflict in {name}")
        result.extend(lines[cursor:start])
        result.append(replacement)
        cursor = end
        insertion = start if start == end else None
    return "".join([*result, *lines[cursor:]])


def merge_overlays(base_source: Path, parent_a: Path, parent_b: Path, out_dir: Path, *,
                   package_name: str, extra_sources: Mapping[str, Path] | None = None,
                   extra_packages: Mapping[str, Path] | None = None, allow_namespace_package=False,
                   allow_conflicts: bool = False) -> dict[str, Any]:
    base_source, parent_a, parent_b = (p.resolve() for p in (base_source, parent_a, parent_b))
    extras = extra_sources or {}
    packages = _validate_extra_packages(base_source, package_name, extra_packages)
    allowed_packages = (package_name, *sorted(packages))
    options = dict(package_name=package_name, extra_sources=extras)
    targets = [package_name + "/__init__.py"]
    if allow_namespace_package and not (base_source / targets[0]).exists():
        targets = list_package_files(base_source, package_name=package_name, limit=1)
    validate_targets(base_source, targets, extra_packages=packages, allow_namespace_package=allow_namespace_package,
                     **options)
    if (out_dir.is_symlink() or out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))
            or any(out_dir.resolve().is_relative_to(p.resolve()) for p in (base_source, parent_a, parent_b))):
        raise ValueError("expected a separate empty merge directory")
    names = set()
    for parent in (parent_a, parent_b):
        # Untouched packages are absent on disk. Don't diff an installed package against itself.
        present = {pkg: root for pkg, root in packages.items() if (parent / pkg).is_dir()}
        names.update(list_package_files(parent, extra_packages=present, **options))
    edits, from_a, from_b, conflicts = {}, [], [], {}
    for name in sorted(names):
        paths = [_source_path(root, name, extras, packages) for root in (base_source, parent_a, parent_b)]
        base, left, right = [p.read_bytes() if p.is_file() else None for p in paths]
        if base is None and name.partition("/")[2] == "_myinfra_kernels/__init__.py" and not (left or right):
            continue
        a = left is not None and left != base
        b = right is not None and right != base
        if not (a or b):
            continue
        if a:
            from_a.append(name)
        if b:
            from_b.append(name)
        before = (base or b"").decode()
        text = (left if a else right).decode()
        if a and b and left != right:
            try:
                text = _merge_text(name, before, text, right.decode())
            except ValueError:
                if not allow_conflicts:
                    raise
                right_text = right.decode()
                conflicts[name] = {
                    "parent_a_diff": "".join(difflib.unified_diff(
                        before.splitlines(True), text.splitlines(True),
                        fromfile=f"base/{name}", tofile=f"parent_a/{name}", n=2,
                    ))[:4000],
                    "parent_b_diff": "".join(difflib.unified_diff(
                        before.splitlines(True), right_text.splitlines(True),
                        fromfile=f"base/{name}", tofile=f"parent_b/{name}", n=2,
                    ))[:4000],
                }
                # Keep parent_a's valid version on disk for the optimizer to resolve semantically.
        _compile_source(name, text)
        if base is not None and not _interface_preserved(before, text, allow_new_public=name in extras):
            raise ValueError(f"changed public interface in {name}")
        _guard(before, text, allowed_package=package_name, allowed_packages=allowed_packages, source_rel_path=name,
               allow_runtime_tuning=True, is_pipeline=name in extras)
        edits[name] = text
    _write_overlay(base_source, out_dir, package_name, extras, edits, extra_packages=packages)
    return dict(merged_files=list(edits), from_a=from_a, from_b=from_b, conflicts=conflicts)


_NATIVE_EXTS = (".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp", ".rs")


def _is_trivial_init_source(text):
    """True when __init__.py is empty, comments only, or a single module docstring."""
    if not isinstance(text, str) or "\x00" in text or len(text.encode("utf-8")) > 16 * 1024:
        return False
    if not text.strip():
        return True
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    if not tree.body:
        return True
    return (
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and type(tree.body[0].value.value) is str
    )


def normalize_new_files(new_files, file_edits, *, package_name, extra_packages: Mapping[str, Path] | None = None,
                        allow_trl_kernels=False) -> dict[str, str]:
    """Drop redundant empty/comment/docstring-only kernel __init__.py when real edits accompany it."""
    if not isinstance(new_files, dict) or not new_files:
        return new_files
    packages = _validate_extra_packages(None, package_name, extra_packages)
    allowed_pkgs = {package_name, *packages}
    drop = []
    for name, text in new_files.items():
        if not isinstance(name, str):
            continue
        pkg, _, rel = name.partition("/")
        if pkg not in allowed_pkgs:
            continue
        is_kernel_init = rel == "_myinfra_kernels/__init__.py" or (
            allow_trl_kernels and pkg == "trl" and rel == "kernels/__init__.py"
        )
        if is_kernel_init and _is_trivial_init_source(text):
            drop.append(name)
    if not drop:
        return new_files
    remaining_new = {k: v for k, v in new_files.items() if k not in drop}
    if not remaining_new and not file_edits:
        return new_files
    return remaining_new


def validate_new_files(new_files, file_edits, source, *, package_name, extra_packages: Mapping[str, Path] | None = None,
                       allow_trl_kernels=False):
    """Check both the active parent and the backing installation before creating modules."""
    if not isinstance(new_files, dict):
        raise ValueError("invalid new_files")
    packages = _validate_extra_packages(source, package_name, extra_packages)
    occupied = {n.casefold() for n in file_edits}
    for name, text in new_files.items():
        if isinstance(name, str) and name.casefold().endswith(_NATIVE_EXTS):
            pkg = name.partition("/")[0] if "/" in name else package_name
            raise ValueError(
                f"standalone native file {name!r} is not supported; embed C++/CUDA/Rust source strings "
                f"inside {pkg}/_myinfra_kernels/<module>.py and compile via myinfra_native.load_cpp_ext or load_rust_cdylib"
            )
        if not _is_allowed_package_file(name, package_name, None, packages):
            raise ValueError("invalid kernel file")
        package, _, relative = name.partition("/")
        if name.casefold().endswith("/__init__.py"):
            raise ValueError(
                f"do not create {name!r}; {package}/_myinfra_kernels/__init__.py is auto-generated. "
                f"Put kernel code in {package}/_myinfra_kernels/<module>.py"
            )
        legacy = allow_trl_kernels and package_name == "trl" and re.fullmatch(r"trl/kernels/[a-z][a-z0-9_]*\.py", name)
        if ((not legacy and not re.fullmatch(r"_myinfra_kernels/[A-Za-z_][A-Za-z0-9_]*\.py", relative))
                or name.casefold() in occupied):
            raise ValueError(f"expected a new kernel module under {package}/_myinfra_kernels/")
        occupied.add(name.casefold())
        if source is not None and _checked_path(source.resolve() / name).exists():
            raise ValueError(f"new file already exists: {name}")
        if package in packages and _checked_path(packages[package] / relative).exists():
            raise ValueError(f"new file already exists: {name}")
        if (not isinstance(text, str) or not text.strip() or "\x00" in text
                or len(text.encode()) > 256 * 1024):
            raise ValueError("expected non-empty kernel source up to 256 KiB")


def preflight_overlay(source, proposal, targets, *, package_name="transformers",
                      extra_sources: Mapping[str, Path] | None = None, allow_package_edits: bool = False,
                      extra_packages: Mapping[str, Path] | None = None, max_files: int = 16) -> dict[str, str]:
    """Validate proposal syntax, interface and AST guards without copying files."""
    extras = extra_sources or {}
    source = source.resolve()
    validate_targets(source, targets, package_name, extras, extra_packages=extra_packages)
    packages = dict(extra_packages or {})
    if not isinstance(proposal, dict):
        raise ValueError("invalid proposal")
    validate_screen_options(proposal)
    changes = proposal.get("file_edits", {})
    additions = proposal.get("new_files", {})
    if additions and not allow_package_edits:
        raise ValueError("new files outside explicit targets")
    if (set(proposal) - SCREEN_FIELDS - {"name", "file_edits", "new_files"}
            or not isinstance(proposal.get("name"), str) or not proposal["name"].strip()
            or not isinstance(changes, dict) or not isinstance(additions, dict)
            or not (changes or additions) or (not allow_package_edits and not changes.keys() <= set(targets))):
        raise ValueError("expected in-place edits to approved files")
    additions = normalize_new_files(additions, changes, package_name=package_name, extra_packages=packages)
    if len(changes) + len(additions) > max_files:
        raise ValueError(f"proposal exceeds max_files={max_files}")
    if allow_package_edits and changes:
        validate_targets(source, changes, package_name, extras, extra_packages=packages)
    validate_new_files(additions, changes, source, package_name=package_name, extra_packages=packages)
    return guarded_edits(source, changes, additions, package_name, extras, packages)


def apply_overlay(source, proposal, overlay, targets, *, package_name="transformers",
                  extra_sources: Mapping[str, Path] | None = None, allow_package_edits: bool = False,
                  extra_packages: Mapping[str, Path] | None = None, max_files: int = 16):
    """Validate before copying. Never edit a checkout, symlink or shared inode."""
    extras = extra_sources or {}
    source = source.resolve()
    if (overlay.resolve().is_relative_to(source.resolve()) or overlay.is_symlink()
            or extras and ((overlay / "_pipeline").exists() or (overlay / "_pipeline").is_symlink())):
        raise ValueError("expected in-place edits to approved files")
    edits = preflight_overlay(
        source, proposal, targets, package_name=package_name, extra_sources=extras,
        allow_package_edits=allow_package_edits, extra_packages=extra_packages, max_files=max_files,
    )
    _write_overlay(source, overlay, package_name, extras, edits, extra_packages=dict(extra_packages or {}))


def guarded_edits(source, changes, additions, package_name, extras, packages) -> dict[str, str]:
    """Apply replacements and preflight every module before writing the private copy."""
    source = source.resolve()
    packages = _validate_extra_packages(source, package_name, packages)
    allowed_packages = (package_name, *sorted(packages))
    edits = {}
    for name, replacements in changes.items():
        options = dict(allow_runtime_tuning=True, allowed_package=package_name, allowed_packages=allowed_packages,
                       source_rel_path=name, is_pipeline=name in extras)
        before = _source_path(source, name, extras, packages).read_text(encoding="utf-8")
        try:
            after = _apply(before, replacements)
        except ValueError as exc:
            feedback = explain_preflight(before, replacements, **options)
            raise ValueError(feedback[1] if feedback else "invalid edit") from exc
        _compile_source(name, after)
        if not _interface_preserved(before, after, allow_new_public=name in extras):
            raise ValueError("changed public interface or module structure")
        try:
            _guard(before, after, **options)
        except ValueError as exc:
            feedback = explain_preflight(before, replacements, **options)
            raise ValueError(feedback[1] if feedback else "static validation failed") from exc
        edits[name] = after

    for name, text in additions.items():
        _compile_source(name, text)
        try:
            _guard("", text, allow_runtime_tuning=True, allowed_package=package_name, allowed_packages=allowed_packages,
                   source_rel_path=name, is_pipeline=False)
        except ValueError as exc:
            _, detail = explain_guard_error(
                exc, source_texts=(text,), allow_runtime_tuning=True,
                allowed_package=package_name, allowed_packages=allowed_packages, is_pipeline=False,
            )
            raise ValueError(f"{name}: {detail}") from exc
        edits[name] = text

    return edits


def _write_overlay(source, overlay, package_name, extras, edits, extra_packages: Mapping[str, Path] | None = None):
    def ignore(directory, names):
        # Dereferencing a link would make its target readable in later waves.
        return [n for n in names if n.casefold() in {"__pycache__", "tests"} or n.endswith(".pyc")
                or (Path(directory) / n).is_symlink()]

    source = source.resolve()
    packages = _validate_extra_packages(source, package_name, extra_packages)
    if (not package_name.isidentifier() or not all(
            _is_allowed_package_file(n, package_name, extras, packages) for n in edits)):
        raise ValueError("invalid overlay source")
    for name in edits:
        _checked_path(source / name)
    pipelines = {}
    for name in extras or {}:
        if not name.startswith("_pipeline/") or not is_allowed_package_file(name, package_name, extras):
            raise ValueError("invalid pipeline source")
        pipelines[name] = _source_path(source, name, extras, packages)
    copies = {package_name: _checked_path(source / package_name)}
    touched = {name.partition("/")[0] for name in edits}
    for package, original in packages.items():
        local = _checked_path(source / package)
        if local.is_dir() or package in touched:
            copies[package] = local if local.is_dir() else original

    # The GRPO API permits an output directory beside trl/ in a checkout.
    # In all cases the destination must be disjoint from the copied trees.
    destination = _checked_path(normalize_system_aliases(overlay.absolute()))
    if (overlay.is_symlink() or overlay.exists() and (not overlay.is_dir() or any(overlay.iterdir()))
            or any(_overlap(destination, root) for root in (*copies.values(), *packages.values()))):
        raise ValueError("expected a separate empty overlay directory")
    for package, root in copies.items():
        shutil.copytree(root, overlay / package, ignore=ignore)
    if pipelines:
        (overlay / "_pipeline").mkdir()
        for name, path in pipelines.items():
            shutil.copyfile(path, overlay / name)
    for package in copies:
        if any(n.startswith(package + "/_myinfra_kernels/") for n in edits):
            kernels = overlay / package / "_myinfra_kernels"
            kernels.mkdir(exist_ok=True)
            init = kernels / "__init__.py"
            if not init.exists():
                init.touch()
    for name, text in edits.items():
        (overlay / name).parent.mkdir(parents=True, exist_ok=True)
        (overlay / name).write_text(text, encoding="utf-8")
