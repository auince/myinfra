"""Static checks and private package copies for source-overlay pilots."""

from __future__ import annotations

import ast
import copy
import difflib
import re
import shutil
import tokenize
from collections import deque
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any

from .kernel_loop.materialize import _SAFE_CLASS_DUNDERS, _apply, _guard, explain_preflight
from .stage_gate import SCREEN_FIELDS, validate_screen_options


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
        if private(name):
            continue
        if name.startswith("__") and name not in _SAFE_CLASS_DUNDERS:
            return False
        # Every added ancestor is itself checked, including public outer classes.
        if not any(private(key[i - 1]) and key[:i] in added for i in range(1, len(key))):
            return False
    return True


def source_path(source, name, extra_sources):
    path = source / name
    if name in extra_sources and not path.exists() and not path.is_symlink():
        return extra_sources[name]
    return path


def validate_targets(source, targets, package_name="transformers", extra_sources: dict[str, Path] | None = None,
                     *, allow_namespace_package=False):
    package = source / package_name
    init = package / "__init__.py"
    if (not package_name.isidentifier() or package.is_symlink() or init.is_symlink()
            or not package.is_dir() or not targets
            or (not init.is_file() and (not allow_namespace_package or init.exists()))):
        raise ValueError(f"expected {package_name} source checkout and at least one target")
    extras = extra_sources or {}
    for name, path in extras.items():
        if (not isinstance(name, str) or not re.fullmatch(r"_pipeline/[A-Za-z_][A-Za-z0-9_]*\.py", name)
                or not isinstance(path, Path) or path.suffix != ".py" or path.resolve() != path
                or not path.is_file() or path.is_relative_to(source.resolve())
                or (source / "_pipeline").is_symlink()):
            raise ValueError("invalid pipeline source")
    for name in (*targets, *extras):
        if not is_allowed_package_file(name, package_name, extras):
            raise ValueError(f"invalid source target: {name}")
        path = source_path(source, name, extras)
        if path.suffix != ".py" or path.resolve() != path or not path.is_file():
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
                            extra_sources: Mapping[str, Path] | None = None) -> bool:
    if (not isinstance(rel_path, str) or not isinstance(package_name, str) or not package_name.isidentifier()
            or not rel_path.endswith(".py") or "\\" in rel_path or "\x00" in rel_path):
        return False
    parts = rel_path.split("/")
    if any(not p or p.startswith(".") or p.casefold() in {"tests", "__pycache__", "agent_framework", "agent_framework.py"}
           or p.casefold().startswith(("_myinfra_judge", "judge")) for p in parts):
        return False
    if parts[0] == "_pipeline":
        return bool(re.fullmatch(r"_pipeline/[A-Za-z_][A-Za-z0-9_]*\.py", rel_path)
                    and rel_path in (extra_sources or {}))
    return len(parts) >= 2 and parts[0] == package_name


def list_package_files(source: Path, *, package_name: str,
                       extra_sources: Mapping[str, Path] | None = None,
                       limit: int | None = None) -> list[str]:
    root = source / package_name
    if not package_name.isidentifier() or root.is_symlink():
        return []
    names = {p.relative_to(source).as_posix() for p in root.rglob("*.py")
             if p.is_file() and not p.is_symlink()}
    names.update(name for name in extra_sources or {} if name.startswith("_pipeline/"))
    files = sorted(n for n in names if is_allowed_package_file(n, package_name, extra_sources))
    return files if limit is None else files[:max(0, limit)]


class SourceScope:
    """Resolve authority once. Plans can focus on files but cannot widen the caller's scope."""

    def __init__(self, source, package, targets, *, restricted, extra_sources=None, allow_namespace_package=False):
        self.package = package
        self.extras = extra_sources or {}
        validate_targets(source, targets, package, self.extras, allow_namespace_package=allow_namespace_package)
        self.targets = tuple(dict.fromkeys(targets))
        self.allowed_files = frozenset(self.targets) if restricted else None
        if restricted:
            self.package_files = list(self.targets)
        else:
            catalog = list_package_files(source, package_name=package, extra_sources=self.extras)
            target_dirs = {Path(n).parent for n in self.targets}
            self.package_files = list(dict.fromkeys([*self.targets, *self.extras]))[:160]
            placed = set(self.package_files)
            groups = {}
            for name in catalog:
                if name not in placed:
                    groups.setdefault(Path(name).parent, deque()).append(name)
            directories = sorted(groups, key=lambda parent: (
                parent not in target_dirs, len(parent.parts), parent.as_posix()))
            while directories and len(self.package_files) < 160:
                remaining = []
                for parent in directories:
                    self.package_files.append(groups[parent].popleft())
                    if len(self.package_files) == 160:
                        break
                    if groups[parent]:
                        remaining.append(parent)
                directories = remaining

    @property
    def package_edits(self):
        return self.allowed_files is None

    def optimizer_inputs(self, source, plan, branch):
        fields = dict(package_name=self.package, package_files=self.package_files)
        if self.package_edits:
            fields["allowed_new_file_prefix"] = f"{self.package}/_myinfra_kernels/"
            references = re.findall(r"[\w./-]+\.py\b", " ".join(
                branch[k] for k in ("focus", "instructions", "hypothesis")))
            requested = [*branch.get("target_files", []), *plan.get("target_files", []), *references]
            selected = [name for name in requested if is_allowed_package_file(name, self.package, self.extras)
                        and source_path(source, name, self.extras).is_file()]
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
                   package_name: str, extra_sources: Mapping[str, Path] | None = None) -> dict[str, Any]:
    base_source, parent_a, parent_b = (p.resolve() for p in (base_source, parent_a, parent_b))
    extras = extra_sources or {}
    options = dict(package_name=package_name, extra_sources=extras)
    validate_targets(base_source, [package_name + "/__init__.py"], **options)
    if (out_dir.is_symlink() or out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))
            or any(out_dir.resolve().is_relative_to(p.resolve()) for p in (base_source, parent_a, parent_b))):
        raise ValueError("expected a separate empty merge directory")
    names = set(list_package_files(parent_a, **options)) | set(list_package_files(parent_b, **options))
    edits, from_a, from_b = {}, [], []
    for name in sorted(names):
        paths = [source_path(root, name, extras) for root in (base_source, parent_a, parent_b)]
        if any(p.resolve() != p.absolute() for p in paths):
            raise ValueError(f"unsafe merge path: {name}")
        base, left, right = [p.read_bytes() if p.is_file() else None for p in paths]
        if base is None and name == package_name + "/_myinfra_kernels/__init__.py" and not (left or right):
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
            text = _merge_text(name, before, text, right.decode())
        _compile_source(name, text)
        if base is not None and not _interface_preserved(before, text, allow_new_public=name in extras):
            raise ValueError(f"changed public interface in {name}")
        _guard(before, text, allowed_package=package_name, source_rel_path=name,
               allow_runtime_tuning=True, is_pipeline=name in extras)
        edits[name] = text
    _write_overlay(base_source, out_dir, package_name, extras, edits)
    return dict(merged_files=list(edits), from_a=from_a, from_b=from_b)


def apply_overlay(source, proposal, overlay, targets, *, package_name="transformers",
                  extra_sources: dict[str, Path] | None = None, allow_package_edits: bool = False,
                  max_files: int = 6):
    """Validate before copying. Never edit a checkout, symlink or shared inode."""
    extras = extra_sources or {}
    source = source.resolve()
    validate_targets(source, targets, package_name, extras)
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
            or not (changes or additions) or (not allow_package_edits and not changes.keys() <= set(targets))
            or overlay.resolve().is_relative_to(source.resolve()) or overlay.is_symlink()
            or extras and ((overlay / "_pipeline").exists() or (overlay / "_pipeline").is_symlink())):
        raise ValueError("expected in-place edits to approved files")
    if len(changes) + len(additions) > max_files:
        raise ValueError(f"proposal exceeds max_files={max_files}")
    if allow_package_edits and changes:
        if not all(is_allowed_package_file(n, package_name, extras) for n in changes):
            raise ValueError("invalid package file")
        validate_targets(source, changes, package_name, extras)
    edits = {}
    for name, replacements in changes.items():
        options = dict(allow_runtime_tuning=True, allowed_package=package_name,
                       source_rel_path=name, is_pipeline=name in extras)
        before = source_path(source, name, extras).read_text(encoding="utf-8")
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

    pattern = rf"{re.escape(package_name)}/_myinfra_kernels/[A-Za-z_][A-Za-z0-9_]*\.py"
    occupied = {name.casefold() for name in changes}
    for name, text in additions.items():
        if (not is_allowed_package_file(name, package_name, extras) or not re.fullmatch(pattern, name)
                or name.casefold().endswith("/__init__.py") or name.casefold() in occupied
                or (source / name).resolve() != source / name
                or any((root / name).exists() or (root / name).is_symlink() for root in (source, overlay))):
            raise ValueError("expected a new kernel module under " + package_name + "/_myinfra_kernels/")
        occupied.add(name.casefold())
        if (not isinstance(text, str) or not text.strip() or "\x00" in text
                or len(text.encode()) > 256 * 1024):
            raise ValueError("expected non-empty kernel source up to 256 KiB")
        _compile_source(name, text)
        try:
            _guard("", text, allow_runtime_tuning=True, allowed_package=package_name,
                   source_rel_path=name, is_pipeline=False)
        except ValueError as exc:
            token = getattr(exc, "token", None)
            hint = f" ({token!r})" if token and len(token) <= 128 else ""
            raise ValueError(f"{name}: {exc}{hint} - use only approved kernel imports and operations") from exc
        edits[name] = text

    _write_overlay(source, overlay, package_name, extras, edits)


def _write_overlay(source, overlay, package_name, extras, edits):
    def ignore(directory, names):
        # Dereferencing a link would make its target readable in later waves.
        return [n for n in names if n == "__pycache__" or n.endswith(".pyc")
                or (Path(directory) / n).is_symlink()]

    shutil.copytree(source / package_name, overlay / package_name, ignore=ignore)
    if extras:
        (overlay / "_pipeline").mkdir()
        for name in extras:
            shutil.copyfile(source_path(source, name, extras), overlay / name)
    if any(n.startswith(package_name + "/_myinfra_kernels/") for n in edits):
        kernels = overlay / package_name / "_myinfra_kernels"
        kernels.mkdir(exist_ok=True)
        init = kernels / "__init__.py"
        if not init.exists():
            init.touch()
    for name, text in edits.items():
        (overlay / name).parent.mkdir(parents=True, exist_ok=True)
        (overlay / name).write_text(text, encoding="utf-8")
