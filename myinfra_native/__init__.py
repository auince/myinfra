"""Native compute helpers for the isolated worker.

The controller imports the same pure-Python validators used before compilation.
Static checks are defense in depth. Untrusted code and its compiler must run
inside the worker's networkless bwrap namespace and private TMPDIR.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

__all__ = ["load_cpp_ext", "load_rust_cdylib", "tensor_ptr"]

_IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{0,79}")
_HEADER = re.compile(
    r"(?:torch/(?:extension|types)\.h|ATen/(?:ATen|Parallel|cuda/(?:CUDAContext|CUDAGuard|CUDAEvent))\.h|"
    r"c10/(?:cuda/(?:CUDAGuard|CUDAStream|CUDAException)|util/(?:BFloat16|Half))\.h|"
    r"cuda(?:_runtime|_bf16|_fp16|_fp8|_runtime_api|_pipeline|_barrier)?\.h|"
    r"cublas(?:Lt|_v2)?\.h|stdint\.h|stddef\.h|cmath|math\.h|vector|algorithm|cstdint|limits|"
    r"omp\.h|immintrin\.h|mma\.h|cooperative_groups\.h|cub/cub\.cuh|array|tuple|cstring|numeric|type_traits)"
)
_NATIVE_DANGER = re.compile(
    r"(?i)\b(?:system|popen|exec\w*|fork|open(?:at)?|fopen|freopen|fread|fwrite|read|write|"
    r"remove|unlink|rename|chmod|getenv|setenv|putenv|socket|send|recv|connect|dlopen|dlsym|"
    r"syscall|asm|__asm__|__attribute__|atexit|exit|abort|printf|fprintf|sleep|clock_gettime|"
    r"filesystem|fstream|ifstream|ofstream|pybind11|Py[A-Z_]\w*|__import__|import|"
    r"cuda(?:SetDevice|DeviceReset|DeviceSynchronize|StreamSynchronize|LaunchHostFunc|"
    r"Host\w*|Ipc\w*)|cuModule\w*|_Pragma|__pragma|__asm|__has_include|__builtin_\w*|"
    r"mmap|mprotect|ioctl|ptrace|environ|chdir|kill|vfork|posix_spawn\w*|unlinkat|"
    r"open64|fopen64|puts|fputs|sprintf|snprintf|stdin|stdout|stderr|cout|cerr|cin)\b"
)
_FLAGS = re.compile(
    r"(?:-O[0-3]|-Ofast|-march=native|-f(?:openmp|fast-math|unroll-loops)|"
    r"-std=c\+\+(?:14|17|20)|--expt-relaxed-constexpr|"
    r"--expt-extended-lambda|-lineinfo|--use_fast_math|-U__CUDA_NO_[A-Z0-9_]+|"
    r"-arch=sm_[0-9]{2,3}[af]?|--maxrregcount=[0-9]{1,3}|"
    r"-gencode=arch=compute_[0-9]{2,3}[af]?,code=(?:(?:sm|compute)_[0-9]{2,3}[af]?|"
    r"\[(?:sm|compute)_[0-9]{2,3}[af]?,(?:sm|compute)_[0-9]{2,3}[af]?\]))"
)
_RUST_DANGER = re.compile(
    r'\b(?:process|net|fs|env|os|io|path|thread|libc|Command|TcpStream|UdpSocket|File|'
    r'include_bytes|include_str|include|option_env|asm|global_asm|naked_asm|dlopen|dlsym|'
    r'link|link_name|link_section|export_name|cfg_attr|macro_rules|println|eprintln|print|eprint)\b'
    r'|\bextern\b(?!\s*"C"\s*fn\b)'
)


def _require(ok, reason):
    if not ok:
        error = ValueError(reason)
        error.token = None  # Stable preflight reason without echoing candidate source.
        raise error


def _identifier(name):
    _require(type(name) is str and _IDENTIFIER.fullmatch(name) and not name.startswith("__"),
             "invalid native identifier")


def _source(code):
    _require(type(code) is str and len(code) <= 128 * 1024 and "\x00" not in code, "invalid inline source")


_COMMENT_OR_STRING = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\r\n]*|/\*[\s\S]*?\*/'
)


def _strip_comments(code: str) -> str:
    """Replace // and /* */ comments with whitespace while preserving newlines and literals."""
    def repl(match: re.Match[str]) -> str:
        text = match.group(0)
        if text.startswith("//"):
            return " "
        if text.startswith("/*"):
            return "\n" * text.count("\n") or " "
        return text

    return _COMMENT_OR_STRING.sub(repl, code)


_SAFE_COND_GUARD = re.compile(
    r"\s*#\s*(?:ifdef|ifndef)\s+(?:__CUDACC__|__CUDA_ARCH__|__HIP_PLATFORM_AMD__|_OPENMP|__AVX2__|__AVX512F__|__FMA__)\s*"
)
_SAFE_IF_GUARD = re.compile(
    r"\s*#\s*if\s+"
    r"(?:defined\s*\(\s*(?:__CUDACC__|__CUDA_ARCH__|_OPENMP|__AVX2__|__AVX512F__)\s*\)"
    r"|__CUDA_ARCH__\s*(?:>=|>|<=|<|==|!=)\s*[0-9]{3,4})"
    r"(?:\s*(?:&&|\|\|)\s*"
    r"(?:defined\s*\(\s*(?:__CUDACC__|__CUDA_ARCH__|_OPENMP|__AVX2__|__AVX512F__)\s*\)"
    r"|__CUDA_ARCH__\s*(?:>=|>|<=|<|==|!=)\s*[0-9]{3,4}))*\s*"
)
_SAFE_ELSE_ENDIF = re.compile(r"\s*#\s*(?:else|endif)\s*")


def validate_cpp_source(code):
    _source(code)
    _require(not re.search(r"\\[ \t]*[\r\n]|\\[uxU0-7]|\?\?|%:|##", code), "encoded native source")
    stripped = _strip_comments(code)
    for line in stripped.splitlines():
        if "#" in line:
            match = re.fullmatch(r"\s*#\s*include\s*<([^>]+)>\s*", line)
            _require(
                (match and _HEADER.fullmatch(match[1]))
                or re.fullmatch(r"\s*#\s*pragma\s+unroll(?:\s+[0-9]+)?\s*", line)
                or re.fullmatch(r"\s*#\s*pragma\s+omp\s+(?:parallel|for|simd|atomic|critical|barrier)"
                                r"\b[\w\s(),:+*/&|.=-]*", line)
                or _SAFE_COND_GUARD.fullmatch(line)
                or _SAFE_IF_GUARD.fullmatch(line)
                or _SAFE_ELSE_ENDIF.fullmatch(line),
                "unsupported native directive",
            )
    _require(not _NATIVE_DANGER.search(stripped), "unsafe native operation")


def validate_rust_source(code):
    _source(code)
    stripped = _strip_comments(code)
    _require(stripped.strip() and not _RUST_DANGER.search(stripped), "unsafe native operation")


def _validate_cpp_options(name, *, cpp_sources, cuda_sources=None, functions=None, extra_cflags=(),
                          extra_cuda_cflags=(), with_cuda=False, abi=None):
    _identifier(name)
    _require(type(with_cuda) is bool and (abi is None or type(abi) is str and abi == "c"), "unsupported inline option")

    def source_text(value):
        pieces = [value] if type(value) is str else value
        _require(type(pieces) in (tuple, list) and all(type(s) is str for s in pieces), "invalid source strings")
        code = "\n".join(pieces)
        validate_cpp_source(code)
        return code

    cpp = source_text(cpp_sources)
    cuda = "" if cuda_sources is None else source_text(cuda_sources)
    _require(cpp.strip() or cuda.strip(), "empty native source")
    if type(functions) is str:
        functions = [functions]
    if functions is not None:
        _require(type(functions) in (tuple, list) and functions, "invalid native identifier")
        functions = tuple(functions)
        for fn in functions:
            _identifier(fn)
            _require(not _NATIVE_DANGER.search(fn), "unsafe native operation")

    def checked_flags(flags):
        _require(type(flags) in (tuple, list), "unsafe compiler flags")
        flags = tuple(flags)
        _require(all(type(s) is str and _FLAGS.fullmatch(s) for s in flags), "unsafe compiler flags")
        return flags

    return cpp, cuda, functions or (), checked_flags(extra_cflags), checked_flags(extra_cuda_cflags)


def _validate_rust_options(name, *, rust_source, opt_level=3, target_cpu_native=True):
    _identifier(name)
    validate_rust_source(rust_source)
    _require(type(opt_level) is int and 0 <= opt_level <= 3 and type(target_cpu_native) is bool,
             "unsafe compiler flags")


def _compile(argv):
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            errors="replace", timeout=300,
                            env=dict(os.environ, RUSTUP_AUTO_INSTALL="0", RUSTUP_NO_UPDATE_CHECK="1"))
    if result.returncode:
        raise RuntimeError(f"myinfra_native {Path(argv[0]).name} compile error: {result.stderr[-8192:]}")


def _build(name, options, compile_into, *, python_module=False):
    import fcntl

    digest = hashlib.sha256(json.dumps(options, separators=(",", ":")).encode()).hexdigest()
    key = f"{name}_{digest[:16]}"
    root = Path(os.environ.get("TMPDIR", "/tmp")) / "myinfra_native_build"
    directory = root / key
    for folder in (root, directory):
        folder.mkdir(mode=0o700, exist_ok=True)
        info = folder.lstat()
        _require(not folder.is_symlink() and folder.is_dir() and info.st_uid == os.getuid()
                 and info.st_mode & 0o077 == 0, "unsafe native build directory")
    suffix = ".dylib" if sys.platform == "darwin" and not python_module else ".so"
    library = directory / (key + suffix)
    # Multiple ranks can share one scratch directory. Publish only complete builds.
    fd = os.open(directory / "lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _require(not library.is_symlink(), "unsafe native library")
        if not library.is_file():
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                temp = Path(tmp) / library.name
                compile_into(temp)
                temp.replace(library)
    finally:
        os.close(fd)
    return library


def _exports(library):
    # dlsym(handle, name) alone also resolves libc and other dependencies.
    flags = ["-gU"] if sys.platform == "darwin" else ["-D", "--defined-only"]
    table = subprocess.check_output(["nm", *flags, str(library)], text=True, timeout=10)
    for line in table.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == "T":
            yield fields[2].removeprefix("_") if sys.platform == "darwin" else fields[2]


class _Handle:
    """A narrow C ABI. Neither the handle nor the callable has ctypes attributes."""

    __slots__ = ("bind",)

    def __init__(self, library, functions=()):
        import ctypes

        exports = set(_exports(library))
        lib = ctypes.CDLL(str(library))
        tags = {"usize": ctypes.c_size_t, "i64": ctypes.c_int64, "i32": ctypes.c_int32,
                "f64": ctypes.c_double, "f32": ctypes.c_float, "void": None}
        for kind in ("f32", "f64", "i64", "i32", "u8"):
            tags[kind + "_ptr"] = ctypes.c_void_p

        def bind(fn_name, argtypes, restype):
            _identifier(fn_name)
            _require(not functions or fn_name in functions, "undeclared native function")
            _require(type(argtypes) in (tuple, list), "invalid native signature")
            argtypes = tuple(argtypes)
            _require(all(type(t) is str and t in tags and t != "void" for t in argtypes)
                     and type(restype) is str and restype in tags, "invalid native signature")
            symbol = fn_name
            if symbol not in exports and fn_name in functions:
                # Also accept an unambiguous global C++ function (Itanium ABI).
                matches = [s for s in exports if s.startswith(f"_Z{len(fn_name)}{fn_name}")]
                _require(len(matches) == 1, "missing or overloaded native function")
                symbol = matches[0]
            _require(symbol in exports, "unknown native function")
            prototype = ctypes.CFUNCTYPE(tags[restype], *(tags[t] for t in argtypes))
            native = prototype((symbol, lib))

            def invoke(*args):
                _require(len(args) == len(argtypes) and all(type(x) in (int, float) for x in args),
                         "invalid native arguments")
                return native(*args)

            return invoke

        self.bind = bind


def load_rust_cdylib(name, *, rust_source, opt_level=3, target_cpu_native=True):
    """Build directly with rustc. No Cargo, network or registry is needed."""
    _validate_rust_options(name, rust_source=rust_source, opt_level=opt_level, target_cpu_native=target_cpu_native)
    rustc = os.environ.get("MYINFRA_RUSTC_BIN") or shutil.which("rustc")
    if not rustc:
        raise RuntimeError("myinfra_native requires rustc")

    def compile_into(output):
        src = output.with_name("compute.rs")
        src.write_text(rust_source, encoding="utf-8")
        argv = [rustc, "--edition", "2021", "--crate-type", "cdylib", "-C", f"opt-level={opt_level}"]
        if target_cpu_native:
            argv.extend(("-C", "target-cpu=native"))
        _compile([*argv, "-o", str(output), str(src)])

    return _Handle(_build(name, ("rust", rustc, rust_source, opt_level, target_cpu_native), compile_into))


def load_cpp_ext(name, *, cpp_sources, cuda_sources=None, functions=None, extra_cflags=(),
                 extra_cuda_cflags=(), with_cuda=False, abi=None):
    """Compile C/C++ and optional CUDA directly without Ninja.

    Plain functions use .bind(). For Torch tensor functions, pass functions
    to generate a Python module, or specify abi="c" for an explicit C ABI.
    """
    cpp, cuda, functions, extra_cflags, extra_cuda_cflags = _validate_cpp_options(
        name, cpp_sources=cpp_sources, cuda_sources=cuda_sources, functions=functions,
        extra_cflags=extra_cflags, extra_cuda_cflags=extra_cuda_cflags, with_cuda=with_cuda, abi=abi,
    )
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("myinfra_native requires g++ or clang++")
    use_cuda = bool(cuda.strip()) or with_cuda
    use_torch = bool(re.search(r"(?:<(?:torch|ATen|c10)/|\b(?:torch|at|c10)::)", cpp + "\n" + cuda))
    python_module = bool(use_torch and functions and not abi and not re.search(r'extern\s*"C"', cpp))
    includes, libs = [], []
    if use_torch:
        import sysconfig
        import torch
        from torch.utils.cpp_extension import include_paths, library_paths

        includes.extend("-I" + p for p in [*include_paths(), sysconfig.get_path("include")])
        includes.append(f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}")
        for path in library_paths():
            libs.extend(("-L" + path, "-Wl,-rpath," + path))
        libs.extend(("-lc10", "-ltorch", "-ltorch_cpu", "-ltorch_python"))
        if use_cuda:
            libs.extend(("-lc10_cuda", "-ltorch_cuda"))
        if sys.platform == "darwin":
            libs.extend(("-undefined", "dynamic_lookup"))
    if use_cuda:
        home = os.environ.get("CUDA_HOME")
        nvcc = str(Path(home) / "bin/nvcc") if home else shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("myinfra_native requires nvcc")
        toolkit = Path(nvcc).resolve().parent.parent
        includes.append(f"-I{toolkit}/include")
        libs.extend((f"-L{toolkit}/lib64", f"-Wl,-rpath,{toolkit}/lib64", "-lcudart"))

    def compile_into(output):
        source = cpp
        default_std = "-std=c++20" if use_torch else "-std=c++17"

        def standard(flags):
            return [] if any(flag.startswith("-std=") for flag in flags) else [default_std]

        if python_module:
            source = "#include <torch/extension.h>\n" + source
            source += f"\nPYBIND11_MODULE({output.stem}, m) {{\n"
            source += "".join(f'    m.def("{fn}", &{fn});\n' for fn in functions) + "}\n"
        src = output.with_name("compute.cpp")
        src.write_text(source, encoding="utf-8")
        objects = []
        if cuda.strip():
            cu = output.with_name("compute.cu")
            headers = "#include <cuda.h>\n#include <cuda_runtime.h>\n"
            if use_torch:
                headers += "#include <torch/types.h>\n"
            cu.write_text(headers + cuda, encoding="utf-8")
            obj = str(cu.with_suffix(".o"))
            _compile([nvcc, "-c", "-O3", *standard(extra_cuda_cflags), "-Xcompiler", "-fPIC", *includes,
                      *extra_cuda_cflags, "-o", obj, str(cu)])
            objects.append(obj)
        _compile([compiler, "-shared", "-fPIC", "-O3", *standard(extra_cflags), *includes, *extra_cflags,
                  "-o", str(output), str(src), *objects, *libs])

    key = ("cpp", compiler, cpp, cuda, functions, extra_cflags, extra_cuda_cflags, use_cuda, abi, includes, libs)
    path = _build(name, key, compile_into, python_module=python_module)
    if not python_module:
        return _Handle(path, functions)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor_ptr(tensor) -> int:
    import torch

    _require(isinstance(tensor, torch.Tensor) and tensor.is_contiguous(), "expected contiguous tensor")
    address = tensor.data_ptr()
    _require(type(address) is int and address >= 0, "invalid tensor address")
    return address
