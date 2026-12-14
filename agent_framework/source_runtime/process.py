"""Private live channel from each Popen child. No API to import a proof or PID."""

from contextlib import contextmanager
from importlib.machinery import EXTENSION_SUFFIXES
import json
from pathlib import Path
import secrets
import socket
import subprocess
from tempfile import TemporaryDirectory

from agent_framework.schemas import canonical_digest
from .policy import require


def _verify(report, manifest, imports, pid, challenge):
    root = Path(manifest["root"]) / "venv"
    site = Path(manifest["site"])
    require(report["pid"] == pid and report["challenge"] == challenge
            and report["prefix"] == str(root) and report["executable"] == str(root / "bin/python")
            and report["python"] == manifest["lock"]["python"], "wrong process")
    loaded = report["packages"]
    for path, checksum in report["images"].items():
        member = Path(path).relative_to(site)
        owner = manifest["packages"][member.parts[0]]
        require(owner["files"].get(member.as_posix()) == checksum, "foreign native image")
    require({name for name in imports if imports[name]} <= loaded.keys() <= imports.keys(),
            "missing or unknown framework")
    for name, observed in loaded.items():
        package = manifest["packages"][name]
        direct = observed["direct_url"]
        require(observed["distribution"] == str(site) and observed["version"] == package["version"]
                and direct["url"] == package["wheel"] and "dir_info" not in direct
                and direct["archive_info"]["hashes"]["sha256"] == package["wheel_sha256"],
                "wrong installation")
        modules = observed["modules"]
        if name == "torch" and manifest["lock"]["cuda"]:
            require(observed["cuda"] == manifest["lock"]["cuda"]
                    and type(observed["cxx11_abi"]) is bool, "wrong PyTorch ABI")
        require(set(package["required"]) <= modules.keys(), "missing imports")
        for module, item in modules.items():
            require(module.split(".", 1)[0] == name, "foreign module")
            path = Path(item["path"])
            relative = path.relative_to(site).as_posix()
            base = module.replace(".", "/")
            native = any(relative == base + suffix for suffix in EXTENSION_SUFFIXES)
            if native:
                require(report["images"].get(str(path)) == item["sha256"], "extension not mapped")
            require((native or relative in (base + ".py", base + "/__init__.py"))
                    and item["native"] is native and (native or module not in package["native"])
                    and package["files"].get(relative) == item["sha256"], "wrong module origin")
    return report


class _Channel:
    def __init__(self, child, channel, reader, manifest, imports, identity):
        self.child, self.channel, self.reader = child, channel, reader
        self.manifest, self.imports = manifest, imports
        self.identity = {**identity, "pid": child.pid, "instance": secrets.token_hex(32)}
        self.execution = None

    def observe(self, run=False):
        challenge = secrets.token_hex(32)
        self.channel.sendall(json.dumps({"challenge": challenge, "run": run}).encode() + b"\n")
        report = json.loads(self.reader.readline(32 * 1024 * 1024))
        require(self.child.poll() is None, "retired child")
        return _verify(report, self.manifest, self.imports, self.child.pid, challenge)

    def execute(self):
        self.execution = None
        start = self.observe()
        end = self.observe(run=True)
        require(end["result"] is not None, "missing workload output")
        self.execution = {
            **self.identity, "before_sha256": canonical_digest(start),
            "after_sha256": canonical_digest(end), "packages": end["packages"], "images": end["images"],
        }
        return end["result"]

    def evidence(self):
        require(self.execution, "no execution in this child")
        current = self.observe()
        require(all(current[k] == self.execution[k] for k in ("packages", "images")),
                "loaded modules changed")
        return self.execution


@contextmanager
def launch(manifest, policy, identity, entry=None):
    root = Path(manifest["root"])
    imports = {name: item["required"] for name, item in manifest["packages"].items()}
    if identity["slot"].startswith("trainer:") and "vllm" in imports:
        imports["vllm"] = []  # Validate it too if the trainer actually imports it.
    venv = root / "venv"
    parent, child = socket.socketpair()
    with parent, child, TemporaryDirectory(dir=root.parent) as temp:
        parent.settimeout(policy.timeout)
        process = subprocess.Popen(
            [str(venv / "bin/python"), "-I", "-B", str(Path(__file__).with_name("_child.py")),
             str(child.fileno())],
            cwd=temp, env=policy.environment(Path(temp), venv),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            pass_fds=(child.fileno(),),
        )
        child.close()
        try:
            with parent.makefile("rb") as reader:
                config = {"imports": imports, "entry": entry, "cuda": manifest["lock"]["cuda"]}
                parent.sendall(json.dumps(config).encode() + b"\n")
                yield _Channel(process, parent, reader, manifest, imports, identity)
        finally:
            parent.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
