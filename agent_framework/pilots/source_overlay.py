"""Static checks and private package copies for in-place inference pilots."""

import ast
import shutil

from .kernel_loop.materialize import _apply, _guard, explain_preflight
from .stage_gate import SCREEN_FIELDS, validate_screen_options


def _interface(source):
    """Compare module and class definitions, decorators and complete function signatures."""
    tree = ast.parse(source)
    functions = [node for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for node in functions:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.body = []
    return ast.dump(tree), [ast.dump(node) for node in functions]


def validate_targets(source, targets, package_name="transformers"):
    package = source / package_name
    init = package / "__init__.py"
    if package.is_symlink() or init.is_symlink() or not init.is_file() or not targets:
        raise ValueError(f"expected {package_name} source checkout and at least one target")
    for name in targets:
        path = source / name
        if (not name.startswith(package_name + "/") or path.suffix != ".py"
                or path.resolve() != path or not path.is_file()):
            raise ValueError(f"invalid source target: {name}")


def apply_overlay(source, proposal, overlay, targets, *, package_name="transformers"):
    """Validate before copying. Never edit a checkout, symlink or shared inode."""
    validate_targets(source, targets, package_name)
    validate_screen_options(proposal)
    changes = proposal.get("file_edits")
    if (set(proposal) - SCREEN_FIELDS != {"name", "file_edits"} or not isinstance(proposal["name"], str)
            or not proposal["name"].strip() or not isinstance(changes, dict)
            or not changes or not changes.keys() <= set(targets)
            or overlay.resolve().is_relative_to(source.resolve())):
        raise ValueError("expected in-place edits to approved files")
    edits = {}
    for name, replacements in changes.items():
        before = (source / name).read_text(encoding="utf-8")
        try:
            after = _apply(before, replacements)
            _guard(before, after)
        except (ValueError, SyntaxError) as exc:
            feedback = explain_preflight(before, replacements)
            if feedback:
                raise ValueError(feedback[1]) from exc
            raise
        compile(after, name, "exec")
        if _interface(before) != _interface(after):
            raise ValueError("changed public interface or module structure")
        edits[name] = after
    # A sparse namespace package would be shadowed by the pristine __init__.py.
    shutil.copytree(source / package_name, overlay / package_name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, text in edits.items():
        (overlay / name).write_text(text, encoding="utf-8")
