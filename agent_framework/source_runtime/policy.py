"""Operator-only inputs. No project, command, path or approval comes from MCP."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import ensurepip

from agent_framework.schemas import canonical_digest, validate_sha256


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:@-]{0,255}", value)


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Project:
    """One distribution per repo. Order in the policy is installation order."""

    name: str
    version: str
    modules: tuple[str, ...] = ()
    native: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()


PILOT = {
    "torch": Project("torch", "2.13.0+cu129", native=("torch._C",)),
    "vllm": Project("vllm", "0.32.0", ("vllm._custom_ops",),
                    ("vllm._C_stable_libtorch",), ("torch",)),
    "trl": Project("trl", "1.21.0.dev0", ("trl.trainer.grpo_trainer",),
                   requires=("torch", "vllm")),
}
PILOT_COMMITS = {
    "vllm": "5df63a7203cdb9328d824a27b682e77c7b9928be",
    "trl": "3dc70fbaaf80c3fcf3fa1b2860f30f659dca0e81",
}
PILOT_CONSTRAINTS = {
    "torchvision": "0.28.0+cu129", "torchaudio": "2.11.0+cu129",
    "torchcodec": "0.16.0+cu129", "triton": "3.7.1",
    "flashinfer-python": "0.7.0.post1", "nvidia-cutlass-dsl": "4.8.0",
    "transformers": "5.19.0", "peft": "0.22.0", "accelerate": "1.16.0",
}


@dataclass(frozen=True)
class Wheel:
    path: str
    sha256: str


@dataclass(frozen=True)
class TrustedLocal:
    """Explicit opt-in for already reviewed, trusted code. A venv is not a sandbox.

    reviewed enumerates complete commit combinations, never a branch or a prefix.
    entrypoints maps a private role to a reviewed no-argument module:function.
    """

    projects: dict[str, Project]
    reviewed: tuple[dict[str, str], ...]
    dependencies: tuple[Wheel, ...] = ()
    entrypoints: dict[str, str] = field(default_factory=dict)
    exported_trees: dict[str, str] = field(default_factory=dict)
    tool_path: str = os.defpath
    cuda_home: str = ""
    max_jobs: int = 2
    timeout: int = 120

    def check(self, commits):
        require(commits and commits.keys() == self.projects.keys()
                and commits in self.reviewed, "unreviewed snapshot")
        names = set()
        for repo, project in self.projects.items():
            name = project.name
            require(identifier(repo) and re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", commits[repo])
                    and commits[repo].strip("0"),
                    "full Git commit required")
            require(name.isidentifier() and project.version and normalized(name) not in names,
                    "invalid project")
            require({normalized(dep) for dep in project.requires} <= names, "build order")
            if name in PILOT:
                require(set(PILOT[name].requires) <= names and
                        set(PILOT[name].native) <= set(project.native), "framework requirements")
            for item in (*project.modules, *project.native):
                require(item.startswith(name + ".") and all(x.isidentifier() for x in item.split(".")),
                        "invalid module")
            names.add(normalized(name))
        for role, entry in self.entrypoints.items():
            module, function = entry.split(":")
            require(role in ("inference", "trainer", "rollout") and function.isidentifier()
                    and all(x.isidentifier() for x in module.split("."))
                    and module.split(".")[0] in {p.name for p in self.projects.values()},
                    "entrypoint must belong to a reviewed project")
        require(all(Path(p).is_absolute() for p in self.tool_path.split(os.pathsep))
                and self.max_jobs > 0 and self.timeout > 0, "toolchain")
        versions = {}
        for wheel in self.dependencies:
            path = Path(wheel.path)
            package, version, _ = path.name.split("-", 2)
            name = normalized(package)
            require(path.is_absolute() and path.suffix == ".whl" and
                    name not in names | set(PILOT) | versions.keys()
                    and digest(path) == validate_sha256(wheel.sha256), "dependency lock")
            versions[name] = version
        selected = {p.name: p.version for p in self.projects.values()}
        if selected.get("torch") == PILOT["torch"].version:
            require(self.cuda_home and not any("cu13" in n for n in versions), "CUDA 12.9 lock")
            for name, version in PILOT_CONSTRAINTS.items():
                if name in versions or PILOT.keys() <= selected.keys():
                    require(versions.get(name) == version, "pilot dependency version")

    def environment(self, home, venv):
        env = {
            "PATH": f"{venv}/bin:{self.tool_path}", "VIRTUAL_ENV": str(venv),
            "HOME": str(home), "TMPDIR": str(home), "LANG": "C", "PYTHONUTF8": "1",
            "PIP_CONFIG_FILE": os.devnull, "PIP_NO_INDEX": "1", "PIP_NO_CACHE_DIR": "1",
            "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "",
            "MAX_JOBS": str(self.max_jobs), "CMAKE_PREFIX_PATH": str(venv),
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "CCACHE_DISABLE": "1",
            "TORCH_EXTENSIONS_DIR": str(home / "extensions"),
            "SOURCE_DATE_EPOCH": "315532800",
        }
        for name, key in (("cc", "CC"), ("c++", "CXX")):
            if path := shutil.which(name, path=self.tool_path):
                env[key] = path
        if self.cuda_home:
            require(Path(self.cuda_home).is_absolute(), "invalid CUDA root")
            env.update(CUDA_HOME=self.cuda_home, TORCH_CUDA_ARCH_LIST="8.9", USE_CUDA="1")
        return env

    def lock(self):
        tools = {}
        for name in ("cc", "c++", "cmake", "ninja", "nvcc", "ld"):
            path = shutil.which(name, path=self.tool_path)
            if path:
                flag = "-v" if name == "ld" and sys.platform == "darwin" else "--version"
                result = subprocess.run([path, flag], env={"PATH": self.tool_path},
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)
                tools[name] = {"path": path, "sha256": digest(Path(path)),
                               "version": result.stdout.decode(errors="replace").strip()}
        if self.cuda_home:
            require({"cc", "c++", "cmake", "ninja", "nvcc"} <= tools.keys() and
                    "release 12.9," in tools["nvcc"]["version"] and
                    Path(tools["nvcc"]["path"]).samefile(Path(self.cuda_home) / "bin/nvcc"),
                    "missing CUDA toolchain")
        config = asdict(self)
        del config["reviewed"]  # Eligibility is checked separately, including on reuse.
        return {
            "policy": canonical_digest(json.loads(json.dumps(config))),
            "order": list(self.projects),
            "dependencies": [asdict(w) for w in self.dependencies],
            "tools": tools, "cuda": "12.9" if self.cuda_home else None,
            "pip_sha256": digest(pip_archive()),
            "python": python_lock(), "python_path": str(Path(sys.executable).resolve()),
            "python_sha256": digest(Path(sys.executable)),
            "runtime": {file.name: digest(file) for file in Path(__file__).parent.glob("*.py")},
        }


def python_lock():
    return {"version": sys.version, "abi": sysconfig.get_config_var("SOABI"),
            "platform": sysconfig.get_platform(), "suffix": sysconfig.get_config_var("EXT_SUFFIX")}


def pip_archive():
    # Invoke the interpreter's bundled pip as a zip app, outside site-packages.
    root = Path(ensurepip.__file__).parent / "_bundled"
    archive, = root.glob("pip-*.whl")
    return archive
