"""Build one guarded local Git candidate from one to three files without importing it.

The caller owns a clean, disposable clone and a private output directory. Static
checks reject risky edits, but Python, Triton and C++ are not sandboxed by AST
analysis. Never run a candidate (including its JIT) outside the isolated worker.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import py_compile
import re
import stat
import subprocess
import tempfile
import tokenize
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from myinfra_native import _validate_cpp_options, _validate_rust_options, validate_cpp_source

from .resident import BaselineIndex


def _require(ok, reason, *, token=None):
    if not ok:
        error = ValueError(reason)
        error.token = token
        raise error


def _digest(raw):
    return sha256(raw).hexdigest()


def _apply(original, edits):
    _require(type(edits) is list and 1 <= len(edits) <= 64, "invalid edit count")
    spans = []
    size = 0
    for edit in edits:
        _require(type(edit) is dict and set(edit) == {"old", "new"}, "invalid edit keys")
        old, new = edit["old"], edit["new"]
        _require(type(old) is str and old.strip(), "invalid text")
        for value in (old, new):
            _require(type(value) is str and "\x00" not in value, "invalid text")
            size += len(value.encode("utf-8"))
        _require(size <= 512 * 1024 and old != new, "oversize or unchanged edit")
        start = original.find(old)
        _require(
            start >= 0 and original.find(old, start + 1) == -1, "anchor must occur exactly once"
        )
        spans.append((start, start + len(old), new))
    cursor, parts = 0, []
    for start, end, text in sorted(spans):
        _require(start >= cursor, "overlapping anchors")
        parts.extend((original[cursor:start], text))
        cursor = end
    result = "".join([*parts, original[cursor:]])
    _require(original != result, "no effective edit")
    return result


# Permit numeric libraries and the Triton wrappers used by vLLM. Do not allow
# a candidate to import a harness, process, filesystem, or network module.
_IMPORTS = {
    "math",
    "typing",
    "functools",
    "operator",
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "triton",
    "triton.language",
    "triton.language.extra",
    "triton.language.extra.cuda",
    "vllm._custom_ops",
    "vllm.model_executor.layers.activation",
    "vllm.model_executor.layers.layernorm",
    "vllm.model_executor.layers.linear",
    "vllm.model_executor.layers.rotary_embedding",
    "vllm.model_executor.layers.rotary_embedding.base",
    "vllm.triton_utils",
    "torch.utils.cpp_extension",
    "myinfra_native",
}
_BUILTIN_CALLS = set(
    "eval exec compile open input globals locals vars dir getattr setattr delattr breakpoint "
    "__import__ exit quit".split()
)
_FORBIDDEN_MODULES = set(
    "os sys builtins subprocess socket ssl urllib requests pathlib shutil tempfile pickle ctypes "
    "importlib multiprocessing inspect types marshal runpy asyncio io signal threading resource "
    "time sysconfig pydoc agent_framework site_adapter materialize profile".split()
)
_FORBIDDEN = _FORBIDDEN_MODULES | set(
    """
hasattr help memoryview module_from_spec environ getenv putenv system popen spawn fork
read_text read_bytes write_text write_bytes unlink chmod chown mkdir rmdir remove rename
walk chdir connect urlopen request send sendall recv exec_module get_data get_source
save load load_library load_state_dict load_module dumps dump loads download hub distributed
attrgetter methodcaller open_file write_file raw_alloc malloc free cache_dir manual_seed set_rng_state set_default_dtype
set_default_device set_device set_num_threads set_float32_matmul_precision monkeypatch
set_deterministic_debug_mode _set_deterministic_algorithms
perf_counter monotonic sleep synchronize benchmark judge harness verifier verdict
invoke run_command run_process start_process Popen forkpty execv execve chroot mkfifo
ctypeslib fspath pathlike fopen write read sendto import_module getmembers get_attr
setattr_static run_path run_module current_process dispatcher dump_file dlopen exit_group
timer
""".split()
)
_DENY_TEXT = re.compile(
    r"(?i)(?:__(?:import|globals|builtins|subclasses|class|code|dict|loader|mro)__|(?:^|[/\\])(?:proc|sys|dev|etc|home|root|tmp|data)(?:[/\\]|$)|"
    r"(?:https?|file|ftp)://|\.\.[/\\]|\b(?:(?:_myinfra_)?judge\w*|harness|verdict|site_adapter|agent_framework)\b|"
    r"\b(?:api[_-]?key|authorization|access_token|subprocess|execve|fork|popen|socket)\b)"
)
_native = validate_cpp_source
_LOADERS = {"load_inline", "load_cpp_ext", "load_rust_cdylib"}
_NATIVE_API = {"load_cpp_ext", "load_rust_cdylib", "tensor_ptr"}
_LOADER_SIGNATURES = {
    "load_cpp_ext": (
        "load_cpp_ext(name, *, cpp_sources, cuda_sources=None, functions=None, "
        "extra_cflags=(), extra_cuda_cflags=(), with_cuda=False, abi=None)"
    ),
    "load_rust_cdylib": (
        "load_rust_cdylib(name, *, rust_source, opt_level=3, target_cpu_native=True)"
    ),
    "load_inline": (
        "load_inline(name, cpp_sources, cuda_sources=None, ...)"
    ),
}
_SAFE_DATA_ATTRS = frozenset({
    "save", "profile", "timer", "request", "read", "write", "remove", "rename",
})
_BASELINE_TIME_ATTRS = frozenset({"time", "perf_counter", "monotonic"})


def _inline(call, bindings, loader="load_inline"):
    positional = ("name", "cpp_sources", "cuda_sources") if loader == "load_inline" else ("name",)
    sig = _LOADER_SIGNATURES.get(loader, loader)
    _require(len(call.args) <= len(positional), f"use named inline options: expected {sig}")
    args = dict(zip(positional, call.args))
    for keyword in call.keywords:
        _require(keyword.arg and keyword.arg not in args, "dynamic or duplicate inline option")
        args[keyword.arg] = keyword.value

    def literal(value):
        if isinstance(value, (ast.List, ast.Tuple)):
            return [literal(item) for item in value.elts]
        if isinstance(value, ast.Name):
            origins = bindings.get(value, ())
            _require(len(origins) == 1, "unbound inline argument")
            value, = origins
            # Binding a name once doesn't freeze a list. This also protects
            # load_inline, which does not rerun our validators at runtime.
            _require(isinstance(value, (ast.Constant, ast.Tuple)), "expected immutable inline binding")
        try:
            return ast.literal_eval(value)
        except (TypeError, ValueError):
            raise ValueError("inline arguments must be static") from None

    options = {key: literal(value) for key, value in args.items()}
    if loader == "load_inline":
        for key in ("verbose", "keep_intermediates"):
            _require(type(options.pop(key, False)) is bool, "unsupported inline option")
        _require("abi" not in options, "unsupported inline option")
    validate = _validate_rust_options if loader == "load_rust_cdylib" else _validate_cpp_options
    try:
        validate(**options)
    except TypeError:
        raise ValueError(f"missing or unsupported inline option: expected {sig}") from None


def _is_loader_null_fallback_or_check(node, parent):
    """Permit `loader = None` fallback bindings and `if loader is not None:` checks only."""
    if not isinstance(node, ast.Name):
        return False
    if isinstance(node.ctx, ast.Store):
        if isinstance(parent, ast.Assign):
            return (node in parent.targets
                    and isinstance(parent.value, ast.Constant) and parent.value.value is None)
        if isinstance(parent, ast.AnnAssign):
            return (parent.target is node
                    and isinstance(parent.value, ast.Constant) and parent.value.value is None)
        return False
    if isinstance(node.ctx, ast.Load):
        if isinstance(parent, ast.Compare) and len(parent.ops) == 1 and isinstance(parent.ops[0], (ast.Is, ast.IsNot)):
            other = parent.comparators[0] if parent.left is node else parent.left
            return isinstance(other, ast.Constant) and other.value is None
        if isinstance(parent, ast.If) and parent.test is node:
            return True
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not) and parent.operand is node:
            return True
    return False


def _static_string(node, get_bindings):
    """Resolve a literal string or a single unambiguous constant-string binding."""
    if isinstance(node, ast.Constant) and type(node.value) is str:
        return node.value
    if isinstance(node, ast.Name):
        origins = get_bindings().get(node, ())
        if len(origins) == 1:
            value, = origins
            if isinstance(value, ast.Constant) and type(value.value) is str:
                return value.value
    return None


def _imports_pil(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == "PIL" or a.name.startswith("PIL.") for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "PIL" or node.module.startswith("PIL."):
                return True
    return False


def _scope_path(node, parents):
    parts = []
    cur = node
    while (cur := parents.get(cur)) is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(cur.name)
        elif isinstance(cur, (ast.Lambda, ast.GeneratorExp, ast.ListComp, ast.DictComp, ast.SetComp)):
            parts.append(type(cur).__name__)
    return tuple(reversed(parts))


def _baseline_flag_params(tree):
    """Collect (func_name, arg_name) pairs whose default in the baseline is bool or None."""
    flags = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args
        positional = args.posonlyargs + args.args
        for arg, default in zip(positional[len(positional) - len(args.defaults):], args.defaults):
            if isinstance(default, ast.Constant) and (type(default.value) is bool or default.value is None):
                flags.add((node.name, arg.arg))
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            if isinstance(default, ast.Constant) and (type(default.value) is bool or default.value is None):
                flags.add((node.name, arg.arg))
    return flags


def _flag_param_refs(tree, parents, flag_params):
    """Return Name(Load) nodes that unambiguously read a baseline bool/None flag parameter."""
    if not flag_params:
        return set()
    allowed = set()

    def walk_scope(node, env):
        # env maps var_name -> True (is an unmodified matching flag param) or False (shadowed/rebound)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local = dict(env)
            args = node.args
            positional = args.posonlyargs + args.args
            defaults_map = {
                arg.arg: default
                for arg, default in zip(positional[len(positional) - len(args.defaults):], args.defaults)
            }
            defaults_map.update({
                arg.arg: default
                for arg, default in zip(args.kwonlyargs, args.kw_defaults)
                if default is not None
            })
            # Check annotations/defaults in outer scope first.
            for dec in node.decorator_list:
                walk_scope(dec, env)
            if node.returns:
                walk_scope(node.returns, env)
            for default in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
                walk_scope(default, env)
            for arg in ast.iter_child_nodes(args):
                if isinstance(arg, ast.arg):
                    d = defaults_map.get(arg.arg)
                    is_flag = (
                        (node.name, arg.arg) in flag_params
                        and isinstance(d, ast.Constant)
                        and (type(d.value) is bool or d.value is None)
                    )
                    local[arg.arg] = is_flag
            # Any local store or import shadows the parameter.
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if sub is not stmt:
                            continue
                        local[sub.name] = False
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                        local[sub.id] = False
                    elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                        for alias in sub.names:
                            local[alias.asname or alias.name.split(".")[0]] = False
            for stmt in node.body:
                walk_scope(stmt, local)
            return
        if isinstance(node, ast.ClassDef):
            for expr in (*node.bases, *node.keywords, *node.decorator_list):
                walk_scope(expr, env)
            for stmt in node.body:
                walk_scope(stmt, {})
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner = dict(env)
            for gen in node.generators:
                walk_scope(gen.iter, inner)
                for target in ast.walk(gen.target):
                    if isinstance(target, ast.Name):
                        inner[target.id] = False
                for test in gen.ifs:
                    walk_scope(test, inner)
            for expr in (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,):
                walk_scope(expr, inner)
            return
        if isinstance(node, ast.Lambda):
            inner = dict(env)
            for arg in ast.iter_child_nodes(node.args):
                if isinstance(arg, ast.arg):
                    inner[arg.arg] = False
            walk_scope(node.body, inner)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and env.get(node.id) is True:
            parent = parents.get(node)
            if (not (isinstance(parent, ast.Call) and parent.func is node)
                    and not (isinstance(parent, ast.Attribute) and parent.value is node)):
                allowed.add(node)
            return
        for child in ast.iter_child_nodes(node):
            walk_scope(child, env)

    walk_scope(tree, {})
    return allowed


def _baseline_time_calls(tree):
    """Collect (scope_path, attr) for zero-arg time.{time,perf_counter,monotonic}() in baseline."""
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    scope = _Scope(runtime=True)
    scope.visit(tree)
    origins = dict(scope.uses())
    found = set()
    for node in parents:
        if (isinstance(node, ast.Call) and not node.args and not node.keywords
                and isinstance(node.func, ast.Attribute) and node.func.attr in _BASELINE_TIME_ATTRS
                and _import_origin(node.func.value, origins) == "time"):
            found.add((_scope_path(node, parents), node.func.attr))
    return found


def _safe_time_nodes(tree, parents, allowed_time_calls):
    if not allowed_time_calls:
        return set()
    scope = _Scope(runtime=True)
    scope.visit(tree)
    origins = dict(scope.uses())
    safe = set()
    for node in parents:
        if (isinstance(node, ast.Call) and not node.args and not node.keywords
                and isinstance(node.func, ast.Attribute) and node.func.attr in _BASELINE_TIME_ATTRS
                and _import_origin(node.func.value, origins) == "time"
                and (_scope_path(node, parents), node.func.attr) in allowed_time_calls):
            safe.add(node)
            safe.add(node.func)
            safe.add(node.func.value)
    return safe


def _safe_all_targets(tree):
    """Allow top-level `__all__ = ['foo', ...]` with literal safe identifiers."""
    targets = set()
    for stmt in tree.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "__all__"
                and isinstance(stmt.value, (ast.List, ast.Tuple))
                and all(isinstance(el, ast.Constant) and type(el.value) is str
                        and el.value.isidentifier() and not el.value.startswith("__")
                        and not _judge_name(el.value) for el in stmt.value.elts)):
            targets.add(stmt.targets[0])
    return targets


# Distinguish a literal None fallback from an unknown binding (None).
_NONE_LITERAL = object()


class _Scope(ast.NodeVisitor):
    """Collect bindings before resolving uses, including references before a local assignment."""

    def __init__(self, parent=None, *, is_class=False, comprehension=False, runtime=False, literals=False):
        self.literals = literals
        self.runtime = runtime
        self.parent = parent
        self.is_class = is_class
        self.comprehension = comprehension
        self.bindings = {}
        self.children = []
        self.references = []

    def bind(self, name, origin=None):
        self.bindings.setdefault(name, set()).add(origin)

    def child(self, **kwargs):
        # Methods and comprehension bodies do not close over the class namespace.
        scope = _Scope(self.parent if self.is_class else self, runtime=self.runtime, literals=self.literals, **kwargs)
        self.children.append(scope)
        return scope

    def visit_Import(self, node):
        for item in node.names:
            name = item.asname or item.name.split(".")[0]
            self.bind(name, item.name if item.asname else name)

    def visit_ImportFrom(self, node):
        for item in node.names:
            self.bind(item.asname or item.name, "." * node.level + (node.module or "") + "." + item.name)

    def _visit_target(self, target, value):
        if self.literals and isinstance(target, ast.Name):
            self.bind(target.id, value)
        elif isinstance(target, ast.Name) and isinstance(value, ast.Constant) and value.value is None:
            self.bind(target.id, _NONE_LITERAL)
        else:
            self.visit(target)

    def visit_Assign(self, node):
        for target in node.targets:
            self._visit_target(target, node.value)
        self.visit(node.value)

    def visit_AnnAssign(self, node):
        self._visit_target(node.target, node.value)
        self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.references.append(node)
        else:
            self.bind(node.id)

    def visit_Attribute(self, node):
        # These stores change a backend flag, not the imported module binding.
        # _runtime_attributes checks each receiver against its resolved origin.
        if self.runtime and node.attr in {"benchmark", "allow_tf32"}:
            return self.generic_visit(node)
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            base = node.value
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name):
                self.bind(base.id)
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        # A walrus in a comprehension binds in the enclosing non-comprehension scope.
        owner = self
        while owner.comprehension:
            owner = owner.parent
        owner.visit(node.target)
        self.visit(node.value)

    def visit_FunctionDef(self, node):
        if not isinstance(node, ast.Lambda):
            # Keep the exact definition so runtime grants respect shadowing and rebinding.
            self.bind(node.name, node if self.runtime else None)
            for decorator in node.decorator_list:
                self.visit(decorator)
            if node.returns:
                self.visit(node.returns)
        self.visit(node.args)  # Defaults and annotations run in the outer scope.
        child = self.child()
        # Distinguish a required parameter from every other binding. A second
        # assignment adds None and makes its origin ambiguous, even across branches.
        args = node.args
        positional = args.posonlyargs + args.args
        required = set(positional[:len(positional) - len(args.defaults)])
        required.update(a for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is None)
        for arg in ast.iter_child_nodes(args):
            if isinstance(arg, ast.arg):
                child.bind(arg.arg, arg if arg in required else None)
        for stmt in [node.body] if isinstance(node, ast.Lambda) else node.body:
            child.visit(stmt)

    visit_AsyncFunctionDef = visit_Lambda = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.bind(node.name)
        for expr in (*node.bases, *node.keywords, *node.decorator_list):
            self.visit(expr)
        child = self.child(is_class=True)
        for stmt in node.body:
            child.visit(stmt)

    def visit_ListComp(self, node):
        child = self.child(comprehension=True)
        for i, gen in enumerate(node.generators):
            (child if i else self).visit(gen.iter)
            child.visit(gen.target)
            for test in gen.ifs:
                child.visit(test)
        for expr in (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,):
            child.visit(expr)

    visit_SetComp = visit_GeneratorExp = visit_DictComp = visit_ListComp

    def generic_visit(self, node):
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.MatchMapping)):
            self.bind(getattr(node, "name", None) or getattr(node, "rest", None))
        if isinstance(node, (ast.Nonlocal, ast.Global)):
            for name in node.names:
                self.bind(name)
        super().generic_visit(node)

    def resolve(self, name):
        if name in self.bindings:
            return self.bindings[name]
        return self.parent.resolve(name) if self.parent else set()

    def uses(self):
        for ref in self.references:
            yield ref, self.resolve(ref.id)
        for child in self.children:
            yield from child.uses()


def _language_path(name, origins):
    real = origins - {_NONE_LITERAL}
    if len(real) == 1:
        origin, = real
        if origin in ("triton.language", "vllm.triton_utils.tl"):
            return name
        if origin in ("triton", "vllm.triton_utils.triton"):
            return name + ".language"
    return None


def _triton_paths(tree, *, references=None, local_names=None, parameters=None):
    """Resolve uses by AST identity so unrelated scopes can reuse the same spelling."""
    scope = _Scope()
    scope.visit(tree)
    paths = {path for name, origins in scope.bindings.items()
             if (path := _language_path(name, origins))}
    for ref, origins in scope.uses():
        if origins and local_names is not None and ref.id in _BUILTIN_CALLS:
            local_names.add(ref)
        if parameters is not None and len(origins) == 1 and isinstance(next(iter(origins)), ast.arg):
            parameters.add(ref)
        if origins and (path := _language_path(ref.id, origins)):
            paths.add(path)
            if references is not None:
                references[ref] = path
    return paths


def _is_language(ref, references):
    if isinstance(ref, ast.Name):
        return references.get(ref) == ref.id
    return (isinstance(ref, ast.Attribute) and ref.attr == "language"
            and isinstance(ref.value, ast.Name)
            and references.get(ref.value) == ref.value.id + ".language")


def _load_key(node, parents):
    """Distinguish trusted, pre-existing non-Triton loads in unrelated scopes."""
    parts = [ast.dump(node)]
    while (node := parents.get(node)) is not None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(node.name)
        elif isinstance(node, (ast.Lambda, ast.GeneratorExp, ast.ListComp, ast.DictComp, ast.SetComp)):
            parts.append(type(node).__name__)
    return "/".join(parts)


# Only ordinary tensor operations can rely on a parameter's lexical binding.
# Method names confer no authority on an import, an alias or a standalone call.
_TENSOR_METHODS = frozenset("""
reshape flatten unflatten view transpose permute movedim squeeze unsqueeze contiguous
expand expand_as reshape_as view_as clone sum mean norm amax amin matmul mm bmm
""".split())


def _tensor_receiver(call):
    """Return the exact Name used as the receiver of a tensor method chain."""
    while isinstance(call.func, ast.Attribute) and call.func.attr in _TENSOR_METHODS:
        base = call.func.value
        if isinstance(base, ast.Name):
            return base
        if not isinstance(base, ast.Call):
            break
        call = base
    return None


def _baseline_loads(tree):
    # An unchanged tl.load subtree may lose its import binding after a signature edit.
    # Only exempt non-Triton accesses already present in that same lexical scope.
    references = {}
    _triton_paths(tree, references=references)
    parents = {child: n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}
    return {_load_key(n, parents) for n in parents if isinstance(n, ast.Attribute)
            and n.attr == "load" and not _is_language(n.value, references)}


_baseline = BaselineIndex(_baseline_loads)


_RUNTIME_IMPORTS = frozenset("""
myinfra_native
torch.utils torch.utils.data torch.utils.checkpoint torch.amp torch.cuda torch.cuda.amp
torch.backends torch.backends.cudnn torch.backends.cuda torch.nn.utils torch.nn.utils.fusion
torch.nn.modules.utils torch.optim
torchvision torchvision.models torchvision.transforms torchvision.transforms.v2 torchvision.io
PIL PIL.Image itertools collections contextlib dataclasses random peft transformers vllm
trl torch._dynamo torch._inductor torch.compiler torch.nn.attention torch.nn.attention.flex_attention
torch.cuda.graphs torch.autograd flash_attn xformers einops numpy weakref enum warnings copy accelerate
torch.fx torch.fx.passes torch._inductor.config torch._dynamo.config torch.library torch.ops
torch.nested torch.autograd.graph torch.cuda.nvtx flashinfer triton.ops triton.testing cython numba
""".split())


def _judge_name(name):
    return name.casefold().startswith(("_myinfra_judge", "judge"))


def _package_roots(package, allowed_packages):
    if allowed_packages is None:
        return (package,) if package else ()
    _require(isinstance(allowed_packages, tuple) and all(
        isinstance(name, str) and name.isidentifier() and not name.startswith("__")
        and name not in _FORBIDDEN | _BUILTIN_CALLS | {"_pipeline"} and not _judge_name(name)
        for name in allowed_packages
    ), "invalid allowed packages")
    return allowed_packages


def _allowed_import(module, imports, package=None, allowed_packages: tuple[str, ...] | None = None):
    if module in _IMPORTS or (module in imports and module in _RUNTIME_IMPORTS):
        return True
    if not module or not all(part.isidentifier() and not part.startswith("__")
                             and not _judge_name(part) and part not in _FORBIDDEN | _BUILTIN_CALLS
                             for part in module.split(".")):
        return False
    return module in imports or module.split(".")[0] in _package_roots(package, allowed_packages)


_SAFE_CLASS_DUNDERS = frozenset({
    "__init__", "__len__", "__getitem__", "__iter__", "__next__", "__call__", "__enter__", "__exit__",
})
_PIPELINE_QUEUE = frozenset({"Queue", "SimpleQueue", "LifoQueue", "PriorityQueue", "Empty", "Full"})
_RUNTIME_CALLS = {
    "custom_op": "torch.library.custom_op",
    "register_fake": "torch.library.register_fake",
    "graph": "torch.cuda.graph",
    "mark_dynamic": "torch._dynamo.mark_dynamic",
    "disable": "torch.compiler.disable",
}
_BACKEND_CALLS = _RUNTIME_CALLS | {
    "sdp_kernel": "torch.backends.cuda.sdp_kernel",
    "sdpa_kernel": "torch.nn.attention.sdpa_kernel",
}
_PIPELINE_CALLS = _BACKEND_CALLS | {
    "Stream": "torch.cuda.Stream",
    "CUDAGraph": "torch.cuda.CUDAGraph",
    "empty_cache": "torch.cuda.empty_cache",
    "use_deterministic_algorithms": "torch.use_deterministic_algorithms",
}
_TUNING_ATTRIBUTES = frozenset((*_PIPELINE_CALLS, "allow_tf32"))
_CONTEXT_ATTRIBUTES = _TUNING_ATTRIBUTES | {
    "compile", "open", "set_float32_matmul_precision", "synchronize", "__init__", "benchmark",
}
_PIPELINE_FUTURES = frozenset({
    "ThreadPoolExecutor", "as_completed", "wait", "Future", "FIRST_COMPLETED", "ALL_COMPLETED",
})


def _runtime_call(origin, *, is_pipeline, allow_backend_tuning):
    if not origin:
        return False
    module, _, name = origin.rpartition(".")
    if name.startswith("_foreach_"):
        return module == "torch" and name != "_foreach_"
    calls = _RUNTIME_CALLS
    if allow_backend_tuning:
        calls = _PIPELINE_CALLS if is_pipeline else _BACKEND_CALLS
    return calls.get(name) == origin


def _tuning_name(name, names):
    return name in names or name.startswith("_foreach_")


def _tuning_import(node, name):
    # torch.autograd.graph is a module, distinct from the torch.cuda.graph call.
    return (isinstance(node, ast.ImportFrom)
            and _tuning_name(name, _TUNING_ATTRIBUTES)
            and not (node.module == "torch.autograd" and name == "graph" and not node.level))


def _relative_import(node, source_rel_path, package, imports, runtime,
                     allowed_packages: tuple[str, ...] | None = None):
    packages = _package_roots(package, allowed_packages)
    if not packages or not source_rel_path:
        return False
    path = Path(source_rel_path)
    parts = path.parts[:-1]
    if (path.is_absolute() or path.suffix != ".py" or parts[:1] == ("_pipeline",)
            or not all(p.isidentifier() for p in parts)):
        return False
    if not parts or parts[0] not in packages:
        # Legacy single-package callers may pass a package-relative path.
        if allowed_packages is not None:
            return False
        parts = (package, *parts)
    if node.level > len(parts):
        return False
    parent = parts[:len(parts) - node.level + 1]
    resolved = (*parent, *node.module.split(".")) if node.module else parent
    for index, part in enumerate(resolved):
        if part.startswith("_myinfra_kernels") and (
                not runtime or index != 1 or part != "_myinfra_kernels"):
            return False
    return _allowed_import(".".join(resolved), imports, package, allowed_packages)


def _import_origin(ref, origins):
    """Resolve a dotted expression only when its root has one definite import."""
    attrs = []
    while isinstance(ref, ast.Attribute):
        attrs.append(ref.attr)
        ref = ref.value
    bindings = set(origins.get(ref, ())) - {_NONE_LITERAL}
    if len(bindings) == 1:
        root, = bindings
        if isinstance(root, str):
            return ".".join((root, *reversed(attrs)))
    return None


def _runtime_attributes(tree, parents, *, is_pipeline=False, allow_backend_tuning=True,
                        allow_pil_load=False, blocked_aliases=frozenset(), triton_refs=None):
    """Grant exceptions to individual AST references with unambiguous origins."""
    scope = _Scope(runtime=True)
    scope.visit(tree)
    origins = dict(scope.uses())
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    bad_roots = set(blocked_aliases) | {"builtins", "__builtins__"}
    custom_ops = {
        node for node in parents if isinstance(node, functions)
        and any(_import_origin(dec.func if isinstance(dec, ast.Call) else dec, origins)
                == "torch.library.custom_op" for dec in node.decorator_list)
    }
    allowed = set()
    for ref, parent in parents.items():
        called = isinstance(parent, ast.Call) and parent.func is ref
        if (called and _runtime_call(_import_origin(ref, origins), is_pipeline=is_pipeline,
                                     allow_backend_tuning=allow_backend_tuning)):
            allowed.add(ref)
            continue
        decorator = isinstance(parent, functions) and ref in parent.decorator_list
        if decorator and _import_origin(ref, origins) in {
            "torch.compiler.disable", "torch.library.custom_op", "torch.library.register_fake",
        }:
            allowed.add(ref)
            continue
        if not isinstance(ref, ast.Attribute):
            continue
        base = ref.value
        if ref.attr == "register_fake" and (called or decorator) and isinstance(base, ast.Name):
            bindings = set(origins.get(base, ())) - {_NONE_LITERAL}
            if len(bindings) == 1 and next(iter(bindings)) in custom_ops:
                allowed.add(ref)
        elif ref.attr == "graph" and not called and isinstance(ref.ctx, ast.Load):
            # Preserve the autograd module and FX graph data without allowing
            # the cuda.graph callable to be captured for indirect dispatch.
            if (_import_origin(base, origins) == "torch.autograd"
                    or isinstance(base, ast.Call) and _import_origin(base.func, origins)
                    in {"torch.fx.symbolic_trace", "torch.fx.GraphModule"}):
                allowed.add(ref)
        elif (ref.attr.startswith("_foreach_") and ref.attr != "_foreach_" and not called
              and isinstance(ref.ctx, ast.Load) and _import_origin(base, origins) == "torch"):
            # Permit non-capturing feature detection (`try: torch._foreach_mul_` or `is not None`).
            if isinstance(parent, ast.Expr):
                allowed.add(ref)
            elif (isinstance(parent, ast.Compare) and len(parent.ops) == 1
                  and isinstance(parent.ops[0], (ast.Is, ast.IsNot))
                  and any(isinstance(x, ast.Constant) and x.value is None
                          for x in (parent.left, *parent.comparators))):
                allowed.add(ref)
        elif (ref.attr in _SAFE_DATA_ATTRS and not called and isinstance(ref.ctx, ast.Load)
              and _import_origin(base, origins) is None
              and not any(isinstance(part, ast.Name) and part.id in bad_roots
                          for part in ast.walk(base))):
            # Allow reading attribute fields like self.args.save on non-module receivers.
            allowed.add(ref)
        elif (allow_pil_load and ref.attr == "load" and called
              and not parent.args and not parent.keywords
              and _import_origin(base, origins) is None
              and not _is_language(base, triton_refs or {})
              and not any(isinstance(part, ast.Name) and part.id in bad_roots
                          for part in ast.walk(base))):
            # Allow PIL.Image.load() (zero-arg) when PIL is imported in the module.
            allowed.add(ref)
        elif called and is_pipeline and ref.attr == "synchronize":
            # Stream/event instances can synchronize too. An imported module
            # or an explicitly bound CUDA namespace must resolve to torch.cuda.
            origin = _import_origin(base, origins)
            explicit_cuda = (isinstance(base, ast.Attribute) and base.attr == "cuda" and origins.get(base.value)
                             or isinstance(base, ast.Name) and base.id == "cuda" and origins.get(base))
            if (origin or explicit_cuda) and origin != "torch.cuda":
                continue
            allowed.add(ref)
        elif (called and ref.attr == "__init__" and isinstance(base, ast.Call)
              and isinstance(base.func, ast.Name) and base.func.id == "super"):
            allowed.add(ref)
        elif ref.attr == "benchmark" and not called and _import_origin(base, origins) == "torch.backends.cudnn":
            allowed.add(ref)
        elif (ref.attr == "allow_tf32" and not called and allow_backend_tuning
              and _import_origin(base, origins) in {"torch.backends.cuda.matmul", "torch.backends.cudnn"}):
            allowed.add(ref)
        elif called and ref.attr == "set_float32_matmul_precision":
            if isinstance(base, ast.Name) and base.id == "torch" and origins.get(base) == {"torch"}:
                allowed.add(ref)
        elif called and ref.attr == "compile" and allow_backend_tuning:
            if isinstance(base, ast.Name) and origins.get(base) == {"torch"}:
                allowed.add(ref)
        elif called and ref.attr == "open":
            if (isinstance(base, ast.Name) and origins.get(base) == {"PIL.Image"}
                    or isinstance(base, ast.Attribute) and base.attr == "Image"
                    and isinstance(base.value, ast.Name) and origins.get(base.value) == {"PIL"}):
                allowed.add(ref)
    return allowed


def _guard(before, edited, *, extra_imports=(), allow_runtime_tuning=False, allowed_package=None,
           allowed_packages: tuple[str, ...] | None = None, source_rel_path=None, is_pipeline=False):
    # Validate all new/changed nodes, including calls altered via partial-token edits.
    # Preserve existing unrelated imports and idioms from the trusted baseline.
    if source_rel_path is not None:
        is_pipeline = is_pipeline and bool(re.fullmatch(r"_pipeline/[A-Za-z_][A-Za-z0-9_]*\.py", str(source_rel_path)))
        allow_runtime_tuning = allow_runtime_tuning or is_pipeline
    packages = _package_roots(allowed_package, allowed_packages)
    seen, function_names, baseline_loads = _baseline(before)
    tree = ast.parse(edited)
    bindings = None
    inline_names = {name: name for name in _LOADERS}
    native_modules = set()
    blocked_aliases = set()
    # A local CUDA graph handle is often called graph. Track the callable when imported.
    tuning_aliases = set(_PIPELINE_CALLS) - {"graph"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            for alias in node.names:
                module = node.module if isinstance(node, ast.ImportFrom) else alias.name
                if module and module.split(".")[0] in _FORBIDDEN_MODULES:
                    blocked_aliases.add(alias.asname or alias.name.split(".")[0])
                if isinstance(node, ast.Import) and module == "myinfra_native":
                    native_modules.add(alias.asname or alias.name)
                if alias.name in _LOADERS:
                    key = alias.asname or alias.name
                    _require(inline_names.setdefault(key, alias.name) == alias.name, "ambiguous native loader")
                if _tuning_import(node, alias.name):
                    tuning_aliases.add(alias.asname or alias.name)
    # A dynamic alias must never route around literal source and compiler-option checks.
    parents = {child: n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}
    references, local_names, parameters = {}, set(), set()
    _triton_paths(tree, references=references, local_names=local_names, parameters=parameters)

    imports = set(extra_imports)
    if allow_runtime_tuning:
        imports.update(_RUNTIME_IMPORTS)
    trusted_attributes = None
    forbidden = _FORBIDDEN | {"ProcessPoolExecutor"} if allow_runtime_tuning else _FORBIDDEN
    # In GRPO the trainer hook owns compilation, TF32 and SDPA selection,
    # including when the proposal also edits a companion or creates a kernel.
    allow_backend_tuning = is_pipeline or (allowed_package or next(iter(packages), None)) != "trl"
    original_tree = None

    def get_original_tree():
        nonlocal original_tree
        if original_tree is None:
            original_tree = ast.parse(before)
        return original_tree

    allow_pil_load = allow_runtime_tuning and (_imports_pil(tree) or (bool(before) and _imports_pil(get_original_tree())))
    tuning = dict(is_pipeline=is_pipeline, allow_backend_tuning=allow_backend_tuning)
    granted = _runtime_attributes(
        tree, parents, **tuning, allow_pil_load=allow_pil_load,
        blocked_aliases=blocked_aliases, triton_refs=references,
    )
    runtime = granted if allow_runtime_tuning else {
        ref for ref in granted if isinstance(ref, ast.Attribute) and ref.attr == "compile"
    }
    safe_flag_names = _flag_param_refs(tree, parents, _baseline_flag_params(get_original_tree())) if (allow_runtime_tuning and before) else set()
    safe_time_nodes = _safe_time_nodes(tree, parents, _baseline_time_calls(get_original_tree())) if (allow_runtime_tuning and before) else set()
    safe_all_targets = _safe_all_targets(tree) if allow_runtime_tuning else set()
    safe_local_save_names = set()
    if allow_runtime_tuning:
        save_scope = _Scope(runtime=True)
        save_scope.visit(tree)
        save_origins = dict(save_scope.uses())
        # Collect imported "save" aliases so local variable forgiveness never covers imports.
        imported_save_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (alias.asname or alias.name) == "save":
                        imported_save_nodes.add(alias.asname or alias.name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Name) or node.id != "save":
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.Call) and parent.func is node:
                continue
            if isinstance(node.ctx, ast.Store) and "save" not in imported_save_nodes:
                safe_local_save_names.add(node)
            elif isinstance(node.ctx, ast.Load):
                b = save_origins.get(node, ())
                if b and not any(isinstance(x, str) for x in b):
                    safe_local_save_names.add(node)
    bad_roots = blocked_aliases | {"builtins", "__builtins__"}

    def get_bindings():
        nonlocal bindings
        if bindings is None:
            scope = _Scope(literals=True)
            scope.visit(tree)
            bindings = dict(scope.uses())
        return bindings

    def safe_name_dunder(ref):
        parent = parents.get(ref)
        if isinstance(parent, ast.Call) and parent.func is ref:
            return False
        if isinstance(ref, ast.Name):
            return ref.id == "__name__" and isinstance(ref.ctx, ast.Load)
        if isinstance(ref, ast.Attribute):
            return (ref.attr == "__name__" and isinstance(ref.ctx, ast.Load)
                    and not any(isinstance(part, ast.Name) and part.id in bad_roots
                                for part in ast.walk(ref.value)))
        return False

    def contextual(ref, attributes=_CONTEXT_ATTRIBUTES, ancestry=parents):
        if isinstance(ref, ast.Name):
            if ref.id == "graph" and ref.id not in tuning_aliases:
                parent = ancestry[ref]
                return isinstance(parent, ast.Call) and parent.func is ref
            return _tuning_name(ref.id, tuning_aliases)
        return isinstance(ref, ast.Attribute) and _tuning_name(ref.attr, attributes)

    restricted_names = forbidden | blocked_aliases

    def restricted_load(ref):
        return (isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load)
                and (ref.id in restricted_names or _judge_name(ref.id)))

    def parameter_receivers(nodes, params):
        return {ref for node in nodes if isinstance(node, ast.Call)
                and (ref := _tensor_receiver(node)) in params and restricted_load(ref)}

    def reference_key(ref, ancestry):
        # Match uses, not just spelling. A method receiver cannot justify a
        # subsequent use as an argument, a bare attribute or a callable.
        return _load_key(ref, ancestry), ast.dump(ancestry[ref])

    tensor_receivers = parameter_receivers(parents, parameters)
    trusted_names = None

    def method_eval(ref):
        parent = parents.get(ref)
        return (isinstance(ref, ast.Attribute) and ref.attr == "eval"
                and isinstance(parent, ast.Call) and parent.func is ref
                and not any(isinstance(part, ast.Name) and part.id in blocked_aliases | {"builtins", "__builtins__"}
                            for part in ast.walk(ref.value)))

    def safe_getattr_call(call):
        if (not isinstance(call.func, ast.Name) or call.func.id != "getattr"
                or len(call.args) not in (2, 3) or call.keywords):
            return False
        value = _static_string(call.args[1], get_bindings)
        if (not value or not value.isidentifier() or value.startswith("__")
                or _judge_name(value) or value in forbidden or value in _LOADERS
                or value in _BUILTIN_CALLS or _tuning_name(value, _CONTEXT_ATTRIBUTES)):
            return False
        receiver = call.args[0]
        while isinstance(receiver, ast.Attribute):
            receiver = receiver.value
        return not (isinstance(receiver, ast.Name)
                    and receiver.id in forbidden | blocked_aliases | _BUILTIN_CALLS
                    | {"builtins", "__builtins__"})

    def safe_hasattr_call(call):
        if (not isinstance(call.func, ast.Name) or call.func.id != "hasattr"
                or len(call.args) != 2 or call.keywords):
            return False
        value = _static_string(call.args[1], get_bindings)
        if (not value or not value.isidentifier() or value.startswith("__")
                or _judge_name(value) or value in _FORBIDDEN_MODULES
                or value in _BUILTIN_CALLS or value in _LOADERS):
            return False
        receiver = call.args[0]
        while isinstance(receiver, ast.Attribute):
            receiver = receiver.value
        return not (isinstance(receiver, ast.Name)
                    and receiver.id in forbidden | blocked_aliases | _BUILTIN_CALLS
                    | {"builtins", "__builtins__"})

    def is_tl_load(ref):
        parent = parents.get(ref)
        return (
            isinstance(ref, ast.Attribute)
            and ref.attr == "load"
            and isinstance(parent, ast.Call)
            and parent.func is ref
            and _is_language(ref.value, references)
        )

    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == "load" and not is_tl_load(n) and n not in runtime:
            _require(_load_key(n, parents) in baseline_loads, "changed Triton import binding")
        if isinstance(n, ast.Name) and n.id in native_modules:
            member = parents[n]
            _require(isinstance(member, ast.Attribute) and member.attr in _NATIVE_API
                     and isinstance(parents[member], ast.Call) and parents[member].func is member,
                     "unsupported native access")
        if isinstance(n, (ast.Name, ast.Attribute)):
            loader = inline_names.get(n.id) if isinstance(n, ast.Name) else n.attr
            if loader in _LOADERS:
                call = parents[n]
                if not _is_loader_null_fallback_or_check(n, call):
                    _require(isinstance(call, ast.Call) and call.func is n, "indirect inline loader")
                    _inline(call, get_bindings(), loader)
        if not isinstance(n, (ast.stmt, ast.expr, ast.alias)):
            continue
        key = ast.dump(n)
        # Recheck authority even if only the binding changed in a child wave.
        if (seen[key] and restricted_load(n) and n not in tensor_receivers
                and n not in safe_flag_names and n not in safe_time_nodes):
            if trusted_names is None:
                original = get_original_tree()
                ancestry = {c: p for p in ast.walk(original) for c in ast.iter_child_nodes(p)}
                previous = set()
                _triton_paths(original, parameters=previous)
                receivers = parameter_receivers(ancestry, previous)
                trusted_names = Counter(reference_key(ref, ancestry) for ref in ancestry
                                        if restricted_load(ref) and ref not in receivers)
            origin = reference_key(n, parents)
            _require(trusted_names[origin] > 0, "unsupported symbol", token=n.id)
            trusted_names[origin] -= 1
        if (n not in runtime and seen[key] and contextual(n)
                and (allow_runtime_tuning or isinstance(n, ast.Attribute) and n.attr == "compile")):
            if trusted_attributes is None:
                original = get_original_tree()
                ancestry = {c: p for p in ast.walk(original) for c in ast.iter_child_nodes(p)}
                orig_granted = _runtime_attributes(
                    original, ancestry, **tuning, allow_pil_load=allow_pil_load,
                )
                trusted_attributes = Counter(
                    reference_key(ref, ancestry) for ref in ancestry
                    if contextual(ref, ancestry=ancestry) and ref not in orig_granted
                )
            origin = reference_key(n, parents)
            _require(trusted_attributes[origin] > 0, "unsupported symbol",
                     token=n.attr if isinstance(n, ast.Attribute) else n.id)
            trusted_attributes[origin] -= 1
        if seen[key] > 0:
            seen[key] -= 1
            continue
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _require(
                not n.name.startswith("__") or n.name in function_names
                or (allow_runtime_tuning and isinstance(parents.get(n), ast.ClassDef)
                    and n.name in _SAFE_CLASS_DUNDERS),
                "unsafe special method", token=n.name,
            )
        if isinstance(n, ast.Delete):
            _require(all(isinstance(t, ast.Name) and not t.id.startswith("__") for t in n.targets),
                     "unsafe state change")
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            _require(
                allow_runtime_tuning and all(
                    not name.startswith("__") and not _judge_name(name)
                    and name not in restricted_names and name not in _BUILTIN_CALLS
                    and name not in inline_names and not _tuning_name(name, tuning_aliases)
                    for name in n.names
                ),
                "unsafe state change",
            )
        if isinstance(n, (ast.ImportFrom, ast.Import)):
            if (isinstance(n, ast.ImportFrom) and n.level == 0 and n.module == "__future__"
                    and n.names and all(a.name == "annotations" and a.asname is None for a in n.names)):
                continue
            for a in n.names:
                module = n.module if isinstance(n, ast.ImportFrom) else a.name
                if isinstance(n, ast.ImportFrom) and n.level:
                    supported = _relative_import(
                        n, source_rel_path, allowed_package, imports, allow_runtime_tuning, allowed_packages
                    )
                    token = "." * n.level + (module or "")
                elif module == "queue":
                    supported = allow_runtime_tuning and is_pipeline and (
                        isinstance(n, ast.Import) or a.name in _PIPELINE_QUEUE
                    )
                    token = a.name
                elif module == "concurrent.futures" and allow_runtime_tuning:
                    # A module binding would expose the process pool as well.
                    supported = is_pipeline and isinstance(n, ast.ImportFrom) and a.name in _PIPELINE_FUTURES
                    token = a.name
                else:
                    supported = _allowed_import(module, imports, allowed_package, allowed_packages)
                    token = module if not supported else a.name
                if (allow_runtime_tuning or packages) and a.asname:
                    _require(a.asname not in forbidden | _BUILTIN_CALLS and not _judge_name(a.asname)
                             and not a.asname.startswith("__"), "unsafe imported name", token=a.asname)
                _require(supported and a.name != "*" and not a.name.startswith("__"),
                         "unsupported import", token=token)
                if module == "myinfra_native" and isinstance(n, ast.ImportFrom):
                    _require(a.name in _NATIVE_API, "unsupported native import")
                if module == "torch.utils.cpp_extension" and isinstance(n, ast.ImportFrom):
                    _require(a.name == "load_inline", "unsupported native loader")
                if isinstance(n, ast.ImportFrom):
                    if _tuning_import(n, a.name):
                        _require(allow_runtime_tuning and not n.level
                                 and _runtime_call(f"{module}.{a.name}", **tuning),
                                 "unsafe imported name", token=a.name)
                    _require(not _judge_name(a.name) and a.name not in forbidden | _BUILTIN_CALLS,
                             "unsafe imported name", token=a.name)
        if isinstance(n, (ast.Name, ast.Attribute)):
            name = n.id if isinstance(n, ast.Name) else n.attr
            parent_call = parents.get(n)
            safe_getattr_name = (
                isinstance(n, ast.Name) and n.id == "getattr"
                and isinstance(parent_call, ast.Call) and parent_call.func is n
                and safe_getattr_call(parent_call)
            )
            safe_hasattr_name = (
                isinstance(n, ast.Name) and n.id == "hasattr"
                and isinstance(parent_call, ast.Call) and parent_call.func is n
                and safe_hasattr_call(parent_call)
            )
            _require(
                (not name.startswith("__") or n in runtime
                 or (allow_runtime_tuning and (safe_name_dunder(n) or n in safe_all_targets)))
                and not _judge_name(name)
                and (not contextual(n, _TUNING_ATTRIBUTES) or n in runtime)
                and (name not in forbidden or is_tl_load(n) or n in runtime or n in tensor_receivers
                     or safe_hasattr_name or n in safe_flag_names or n in safe_time_nodes
                     or n in safe_local_save_names)
                and (name not in _BUILTIN_CALLS or safe_getattr_name or method_eval(n) or n in runtime
                     or n in local_names and name != "eval"
                     or isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
                and (name not in blocked_aliases or n in tensor_receivers or n in safe_flag_names
                     or n in safe_time_nodes),
                "unsupported symbol",
                token=name,
            )
        if isinstance(n, ast.Call):
            _require(isinstance(n.func, (ast.Name, ast.Attribute, ast.Subscript)), "indirect call")
            safe_getattr = safe_getattr_call(n)
            safe_hasattr = safe_hasattr_call(n)
            if isinstance(n.func, ast.Name) and n.func.id == "getattr":
                _require(safe_getattr, "unsafe call target", token="getattr")
            if isinstance(n.func, ast.Name) and n.func.id == "hasattr":
                _require(safe_hasattr, "unsafe call target", token="hasattr")
            # An unchanged call target can gain new arguments. Recheck its authority
            # even when the function subtree already occurred in the baseline.
            receiver = _tensor_receiver(n)
            for ref in ast.walk(n.func):
                if isinstance(ref, (ast.Name, ast.Attribute)):
                    ident = ref.id if isinstance(ref, ast.Name) else ref.attr
                    parameter_receiver = ref is receiver and ref in tensor_receivers
                    _require(
                        (not ident.startswith("__") or ref in runtime
                         or (allow_runtime_tuning and safe_name_dunder(ref)))
                        and not _judge_name(ident)
                        and (not contextual(ref, _TUNING_ATTRIBUTES) or ref in runtime)
                        and (ident not in blocked_aliases or parameter_receiver or ref in safe_time_nodes)
                        and (ident not in _BUILTIN_CALLS or safe_getattr and ref is n.func
                             or method_eval(ref) or ref in runtime
                             or ref is not n.func and ref in local_names and ident != "eval")
                        and (ident not in forbidden or is_tl_load(ref) or ref in runtime or parameter_receiver
                             or safe_hasattr and ref is n.func or ref in safe_time_nodes),
                        "unsafe call target",
                        token=ident,
                    )
            if isinstance(n.func, ast.Subscript):
                _require(isinstance(n.func.value, (ast.Name, ast.Attribute)), "unsafe dispatch")
        if isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes)):
            _require(type(n.value) is str and not _DENY_TEXT.search(n.value)
                     and not (allow_runtime_tuning and n.value == ".."), "unsafe literal")


def explain_guard_error(
    exc: BaseException, *, source_texts, allow_runtime_tuning=False, is_pipeline=False,
    extra_imports=(), allowed_package=None, allowed_packages: tuple[str, ...] | None = None,
) -> tuple[str, str]:
    """Convert a guard exception into a stable reason and actionable retry guidance."""
    if isinstance(exc, SyntaxError):
        return "invalid Python syntax", "invalid Python syntax"
    if not isinstance(exc, (TypeError, RecursionError, OverflowError, ValueError)):
        return "static validation failed", "static validation failed"
    if type(exc) is ValueError and exc.args == ("unsafe state change",):
        return "unsafe state change", (
            "unsafe state change: do not use del on attributes/subscripts, or global/nonlocal "
            "on restricted/loader names; let local variables go out of scope naturally"
        )
    if type(exc) is not ValueError or not hasattr(exc, "token"):
        return "static validation failed", "static validation failed"
    reason, token = str(exc), exc.token
    if reason == "anchor must occur exactly once":
        return reason, (
            f"{reason}: copy the exact old text with 2-3 surrounding lines "
            "so the anchor is unique in the file"
        )
    if reason.startswith(("missing or unsupported inline option", "use named inline options")):
        return reason.split(":", 1)[0], reason
    # Limit retry feedback to short identifiers introduced by this proposal.
    if not token or len(token) > 128 or not any(token in text for text in source_texts):
        return reason, reason
    # Calls are visited before their Name nodes. Keep the guard's exception intact.
    if reason == "unsafe call target" and token == "hasattr":
        reason = "unsupported symbol"
    if reason == "unsupported import":
        permitted = _IMPORTS.union(extra_imports, _RUNTIME_IMPORTS if allow_runtime_tuning else ())
        packages = _package_roots(allowed_package, allowed_packages)
        permitted.update(package + "._myinfra_kernels" for package in packages)
        advice = "use absolute, explicit imports from " + ", ".join(sorted(permitted))
        if allow_runtime_tuning and is_pipeline and token == "ProcessPoolExecutor":
            advice = "use ThreadPoolExecutor from concurrent.futures for pipeline threads"
        elif token.startswith(".") and packages and allow_runtime_tuning:
            advice = "relative imports must resolve inside the current package"
    elif reason in ("unsupported symbol", "unsafe imported name", "unsafe special method"):
        advice = "use direct local variables or allowed torch/triton operations"
    elif reason == "unsafe call target":
        advice = "avoid forbidden call targets"
    else:
        return reason, reason
    return reason, f"{reason} ({token!r}): {advice}"


def explain_preflight(before: str, edits, *, guard=_guard, extra_imports=(),
                      allow_runtime_tuning=False, allowed_package=None,
                      allowed_packages: tuple[str, ...] | None = None,
                      source_rel_path=None, is_pipeline=False) -> tuple[str, str] | None:
    """Return a stable reason and retry guidance without echoing source or exception text."""
    try:
        options = {}
        if (extra_imports or allow_runtime_tuning or allowed_package is not None
                or allowed_packages is not None or source_rel_path or is_pipeline):
            options = dict(extra_imports=extra_imports, allow_runtime_tuning=allow_runtime_tuning,
                           allowed_package=allowed_package)
            if allowed_packages is not None:
                options.update(allowed_packages=allowed_packages)
            if source_rel_path is not None or is_pipeline:
                options.update(source_rel_path=source_rel_path, is_pipeline=is_pipeline)
            if guard is not _guard:
                signature = inspect.signature(guard)
                try:
                    signature.bind(before, before, **options)
                except TypeError:
                    signature.bind(before, before)
                    options = {}
        guard(before, _apply(before, edits), **options)
    except (SyntaxError, TypeError, RecursionError, OverflowError, ValueError) as exc:
        return explain_guard_error(
            exc, source_texts=[e["new"] for e in edits], allow_runtime_tuning=allow_runtime_tuning,
            is_pipeline=is_pipeline, extra_imports=extra_imports,
            allowed_package=allowed_package, allowed_packages=allowed_packages,
        )
    return None


def _check_path(name):
    _require(
        type(name) is str
        and len(name) <= 512
        and re.fullmatch(r"vllm/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py", name),
        "expected one vllm Python path",
    )
    _require(
        not set(Path(name).with_suffix("").parts)
        & {"tests", "test", "judge", "harness", "agent_framework", "site_adapter", "verifier"},
        "protected path",
    )


def _check_changes(changes, max_files):
    _require(type(changes) is list and 2 <= len(changes) <= max_files, "invalid file count")
    seen = set()
    for change in changes:
        _require(type(change) is dict and set(change) == {"file", "edits"}, "invalid proposal")
        _check_path(change["file"])
        key = change["file"].lower()
        _require(key not in seen, "duplicate file")
        seen.add(key)


def bundle_sha256(files: list[dict], key: str) -> str:
    """Hash a path-to-digest map. Reordering edits cannot evade bundle deduplication."""
    _require(key in ("base_sha256", "source_sha256", "compiled_sha256"), "invalid digest key")
    _require(type(files) is list and 2 <= len(files) <= 3, "invalid file count")
    mapping = {}
    for entry in files:
        _require(type(entry) is dict, "invalid bundle record")
        name, digest = entry.get("file"), entry.get(key)
        _check_path(name)
        _require(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest), "invalid digest")
        _require(name.lower() not in {k.lower() for k in mapping}, "duplicate file")
        mapping[name] = digest
    return _digest(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode())


def materialize(repo: Path, proposal: dict, out: Path) -> dict:
    """Commit one guarded replacement. The single-file layout is unchanged."""
    _require(type(proposal) is dict and set(proposal) == {"file", "edits"}, "invalid proposal")
    _check_path(proposal["file"])
    return _build(repo, [proposal], out, None)


def materialize_many(repo: Path, changes: list[dict], out: Path, *, index: dict[str, str]) -> dict:
    """Build two or three changes against a host-attested path-to-SHA256 catalog.

    The caller owns a private, disposable clone. A multi-file receipt uses files[]
    and never aliases one part as the whole candidate. Its paths are relative to
    edited/ and compiled/ (with a trailing c for Python bytecode).
    """
    _check_changes(changes, 3)
    _require(type(index) is dict, "missing source catalog")
    _require(all(c["file"] in index for c in changes), "unattested source")
    return _build(repo, sorted(changes, key=lambda c: c["file"]), out, dict(index))


def _source(repo, git, base, change, pins):
    name = change["file"]
    target = repo / name
    _require(
        target.is_file()
        and target.resolve(strict=True) == target
        and stat.S_ISREG(target.lstat().st_mode)
        and target.stat().st_nlink == 1
        and target.stat().st_size <= 8 * 1024 * 1024,
        "unsupported source path",
    )
    record = git("ls-tree", "-z", base, "--", name)
    _require(record.startswith((b"100644 blob ", b"100755 blob ")), "expected tracked source")
    raw = git("cat-file", "blob", base + ":" + name)
    _require(raw == target.read_bytes(), "source differs from base")
    if pins is not None:
        _require(type(pins[name]) is str and _digest(raw) == pins[name], "source drift")
    original = raw.decode("utf-8")
    edited = _apply(original, change["edits"])
    source = edited.encode("utf-8")
    _require(
        tokenize.detect_encoding(BytesIO(source).readline)[0] == "utf-8", "unexpected encoding"
    )
    _guard(original, edited)
    return raw, source, record[:6].decode()


def _build(repo, changes, out, pins):
    repo, out = Path(repo), Path(out)
    for entry in (repo, out):
        _require(not entry.is_symlink(), "symlink root")
        # Check existing ancestors before resolve() erases links. The standard macOS
        # /var and /tmp aliases may form part of the trusted temporary directory.
        for parent in entry.absolute().parents:
            if parent.is_symlink():
                _require(
                    (str(parent), str(parent.resolve()))
                    in {("/tmp", "/private/tmp"), ("/var", "/private/var")},
                    "symlink parent",
                )
    repo, out = repo.resolve(strict=True), out.resolve()
    _require(not out.is_relative_to(repo) and not repo.is_relative_to(out), "overlapping paths")
    _require(
        (repo / ".git").is_dir() and not (repo / ".git").is_symlink(), "expected isolated clone"
    )
    _require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "occupied output")
    env = {
        "PATH": os.defpath,
        "HOME": os.devnull,
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }

    def git(*args, data=b"", index=None):
        cmd = [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "user.name=MyInfra Worker",
            "-c",
            "user.email=worker@localhost",
            "-c",
            "commit.gpgSign=false",
            *args,
        ]
        run = subprocess.run(
            cmd,
            cwd=repo,
            input=data,
            capture_output=True,
            timeout=60,
            env=env if index is None else dict(env, GIT_INDEX_FILE=str(index)),
        )
        _require(run.returncode == 0, "Git operation failed: " + args[0])
        return run.stdout

    # Do not run checkout filters or include extra config from the worker clone.
    keys = git("config", "--local", "--no-includes", "--name-only", "--list").splitlines()
    _require(
        not any(
            key.lower().startswith(
                (
                    b"filter.",
                    b"include.",
                    b"includeif.",
                    b"core.worktree",
                    b"extensions.worktreeconfig",
                )
            )
            for key in keys
        ),
        "unsafe clone config",
    )
    base = git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    _require(not git("status", "--porcelain", "--untracked-files=all"), "dirty clone")
    # Check all parts before staging any artifact or writing to the repository.
    parts = {c["file"]: _source(repo, git, base, c, pins) for c in changes}
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".candidate-", dir=out.parent) as tmp:
        root = Path(tmp)
        dest = root / "files"
        dest.mkdir(mode=0o700)
        files = []
        for name, (raw, source, _) in parts.items():
            if pins is None:
                src, pyc = dest / "edited.py", dest / "module.pyc"
            else:
                src, pyc = dest / "edited" / name, dest / "compiled" / (name + "c")
                src.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                pyc.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            src.write_bytes(source)
            try:
                py_compile.compile(
                    str(src),
                    cfile=str(pyc),
                    dfile=name,
                    doraise=True,
                    invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
                )
            except py_compile.PyCompileError:
                raise ValueError("invalid Python syntax") from None
            files.append(
                dict(
                    file=name,
                    base_sha256=_digest(raw),
                    source_sha256=_digest(source),
                    compiled_sha256=_digest(pyc.read_bytes()),
                )
            )

        index = root / "index"
        git("read-tree", base, index=index)
        for name, (_, source, mode) in parts.items():
            blob = git("hash-object", "-w", "--stdin", data=source).decode().strip()
            git("update-index", "--cacheinfo", mode, blob, name, index=index)
        tree = git("write-tree", index=index).decode().strip()
        commit = (
            git("commit-tree", tree, "-p", base, "-m", "perf: local generated candidate")
            .decode()
            .strip()
        )
        _require(
            git("diff", "--name-only", "-z", base, commit)
            == b"".join(name.encode() + b"\0" for name in parts),
            "unexpected commit scope",
        )
        patch = git("diff", "--no-ext-diff", "--no-textconv", base, commit, "--", *parts)
        (dest / "candidate.patch").write_bytes(patch)
        meta = dict(base=base, commit=commit, patch_sha256=_digest(patch))
        if pins is None:
            meta.update(files[0])
        else:
            meta["files"] = files
            for key in ("base_sha256", "source_sha256", "compiled_sha256"):
                meta[key] = bundle_sha256(files, key)
        (dest / "build.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
        _require(
            git("rev-parse", "HEAD").decode().strip() == base
            and not git("status", "--porcelain", "--untracked-files=all")
            and all(
                (repo / name).resolve(strict=True) == repo / name
                and (repo / name).read_bytes() == raw
                for name, (raw, _, _) in parts.items()
            ),
            "concurrent clone change",
        )
        previous = git("branch", "--show-current").decode().strip()
        branch = "codex/materialize-" + uuid4().hex
        git("switch", "-q", "-c", branch, commit)
        try:
            _require(
                all((repo / name).read_bytes() == source for name, (_, source, _) in parts.items())
                and not git("status", "--porcelain"),
                "candidate checkout mismatch",
            )
            dest.replace(out)
        except BaseException:
            # Undo only our private branch. Never reset a working tree or move another ref.
            if previous:
                git("switch", "-q", "--no-guess", "--", previous)
            else:
                git("switch", "-q", "--detach", base)
            git("update-ref", "-d", "refs/heads/" + branch, commit)
            raise
        return meta
