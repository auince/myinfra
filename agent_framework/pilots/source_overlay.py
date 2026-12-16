"""Static checks and private package copies for source-overlay pilots."""

from __future__ import annotations

import ast
import re
import shutil
import tokenize
from io import BytesIO
from pathlib import Path

from .kernel_loop.materialize import _SAFE_CLASS_DUNDERS, _apply, _guard, explain_preflight
from .stage_gate import SCREEN_FIELDS, validate_screen_options


def _interface(source):
    signatures = {}

    def collect(body, scope):
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            key = (*scope, node.name)
            if isinstance(node, ast.ClassDef):
                collect(node.body, key)
            node.body = []
            # Preserve repeated definitions such as overloads and property setters.
            signatures.setdefault(key, []).append(ast.dump(node))

    collect(ast.parse(source).body, ())
    return signatures


def _interface_preserved(before, after, *, allow_new_public=False):
    old, new = _interface(before), _interface(after)
    if not all(new.get(key) == signature for key, signature in old.items()):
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


def validate_targets(source, targets, package_name="transformers", extra_sources: dict[str, Path] | None = None):
    package = source / package_name
    init = package / "__init__.py"
    if (not package_name.isidentifier() or package.is_symlink() or init.is_symlink()
            or not init.is_file() or not targets):
        raise ValueError(f"expected {package_name} source checkout and at least one target")
    extras = extra_sources or {}
    for name, path in extras.items():
        if (not isinstance(name, str) or not re.fullmatch(r"_pipeline/[A-Za-z_][A-Za-z0-9_]*\.py", name)
                or not isinstance(path, Path) or path.suffix != ".py" or path.resolve() != path
                or not path.is_file() or path.is_relative_to(source.resolve())
                or (source / "_pipeline").is_symlink()):
            raise ValueError("invalid pipeline source")
    for name in (*targets, *extras):
        if not isinstance(name, str) or not (name.startswith(package_name + "/") or name in extras):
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


def apply_overlay(source, proposal, overlay, targets, *, package_name="transformers",
                  extra_sources: dict[str, Path] | None = None):
    """Validate before copying. Never edit a checkout, symlink or shared inode."""
    extras = extra_sources or {}
    validate_targets(source, targets, package_name, extras)
    if not isinstance(proposal, dict):
        raise ValueError("invalid proposal")
    validate_screen_options(proposal)
    changes = proposal.get("file_edits", {})
    additions = proposal.get("new_files", {})
    if (set(proposal) - SCREEN_FIELDS - {"name", "file_edits", "new_files"}
            or not isinstance(proposal.get("name"), str) or not proposal["name"].strip()
            or not isinstance(changes, dict) or not isinstance(additions, dict)
            or not (changes or additions) or not changes.keys() <= set(targets)
            or overlay.resolve().is_relative_to(source.resolve()) or overlay.is_symlink()
            or extras and ((overlay / "_pipeline").exists() or (overlay / "_pipeline").is_symlink())):
        raise ValueError("expected in-place edits to approved files")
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
        if (not isinstance(name, str) or not re.fullmatch(pattern, name)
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
                   source_rel_path=name, is_pipeline=name in extras)
        except ValueError as exc:
            token = getattr(exc, "token", None)
            hint = f" ({token!r})" if token and len(token) <= 128 else ""
            raise ValueError(f"{name}: {exc}{hint} - use only approved kernel imports and operations") from exc
        edits[name] = text

    shutil.copytree(source / package_name, overlay / package_name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if extras:
        (overlay / "_pipeline").mkdir()
        for name in extras:
            shutil.copyfile(source_path(source, name, extras), overlay / name)
    if additions:
        kernels = overlay / package_name / "_myinfra_kernels"
        kernels.mkdir(exist_ok=True)
        init = kernels / "__init__.py"
        if not init.exists():
            init.touch()
    for name, text in edits.items():
        (overlay / name).write_text(text, encoding="utf-8")
