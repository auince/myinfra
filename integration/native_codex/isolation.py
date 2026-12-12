"""Fail-closed offline preparation for a single approved macOS arm64 CLI build."""

import hashlib
import json
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys


ENTRY = "5297571bd4146066ad0000355a9c0115aded82e8"
MANIFEST = "6f1f56c5157ec285ea641f7d450610b57b1ac06c9359dbabba461d24a043ae21"
LOCK = "fbd8dff76f021606cc0ae9a7d4a817c531b3fbb95f1904d16c028af9778ec129"
VERSION = "0.177.3"
BINARY = "d4f50deb12d135d4425ff293a796923accec4164bf97aae8b9db49446ca4db0d"
CARD = "tiered-profiling"
BODY = "177e3ef1f9941ece3967af3ff6ed2362bffc5043bd501ff23219c6608d45db4f"
SANDBOX = "/usr/bin/sandbox-exec"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    require(path.is_file() and not path.is_symlink() and digest(path.read_bytes()) == expected,
            "unverified file")


def source(cli):
    require(sys.platform == "darwin" and platform.machine() == "arm64"
            and sys.version_info[:2] == (3, 11) and Path(SANDBOX).is_file(), "platform")
    require(cli == cli.resolve() and cli.parts[-4:] == ("CodexCLI.app", "Contents", "MacOS", "codex"),
            "direct CLI path")
    checked(cli, BINARY)
    package = json.loads((cli.parents[3] / "codex-package.json").read_bytes())
    require((package["version"], package["variant"], package["target"]) ==
            (VERSION, "codex", "aarch64-apple-darwin"), "package identity")


def environment(root):
    return dict(PATH="/usr/bin:/bin", LANG="C", HOME=str(root / "home"),
                CFFIXED_USER_HOME=str(root / "home"),
                TMPDIR=str(root / "tmp"), CODEX_HOME=str(root / "codex"))


def run(argv, root, env):
    return subprocess.run(argv, cwd=root, env=env, check=True, timeout=90, capture_output=True,
                          stdin=subprocess.DEVNULL).stdout


def export(root):
    """Run the approved exporter from Git objects. No worktree overlays or lazy fetch."""
    env = dict(environment(root), GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1",
               GIT_NO_REPLACE_OBJECTS="1", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
    entry = root / "bundle.py"
    entry.write_bytes(run(["git", "cat-file", "blob", ENTRY + ":integration/local_bundle/bundle.py"],
                          Path.cwd(), env))
    tree = Path(run([sys.executable, "-IBS", entry, "--entry", ENTRY, "--variant", "profile-search"],
                    Path.cwd(), env).decode().strip()).resolve()
    require(tree.is_relative_to(root), "unexpected export location")
    checked(tree.parent / "manifest.json", MANIFEST)
    checked(tree / "skills" / CARD / "SKILL.md", BODY)
    return tree


def wheels_copy(wheels, dest):
    lock = Path(__file__).with_name("requirements.lock")
    checked(lock, LOCK)
    if (wheels / "requirements.txt").exists():
        checked(wheels / "requirements.txt", LOCK)
    remaining = {line.split("--hash=sha256:")[1] for line in lock.read_text().splitlines()}
    require(len(remaining) == 28, "wheel count")
    dest.mkdir()
    shutil.copyfile(lock, dest / lock.name)
    checked(dest / lock.name, LOCK)
    for wheel in wheels.glob("*.whl"):
        require(wheel.is_file() and not wheel.is_symlink(), "wheel type")
        path = dest / wheel.name
        shutil.copyfile(wheel, path)
        checksum = digest(path.read_bytes())
        require(checksum in remaining, "unexpected wheel")
        remaining.remove(checksum)
    require(not remaining, "missing wheels")


def runtime(root, wheels):
    """Use a relocatable CPython. Its original installation is outside the client sandbox."""
    dest = root / "runtime"
    py = dest / "bin" / "python3.11"
    py.parent.mkdir(parents=True)
    lib = Path(sys.base_prefix) / "lib"
    shutil.copy2(Path(sys.executable).resolve(), py)
    shutil.copytree(lib / "python3.11", dest / "lib/python3.11", symlinks=True,
                    ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc"))
    if (lib / "libpython3.11.dylib").is_file():
        shutil.copy2(lib / "libpython3.11.dylib", dest / "lib")
    env = dict(environment(root), PIP_CONFIG_FILE="/dev/null", PIP_DISABLE_PIP_VERSION_CHECK="1")
    require(run([py, "-IBS", "-c", "import sys;print(sys.base_prefix)"], root, env).decode().strip()
            == str(dest), "non-relocatable interpreter")
    cache = root / "wheels"
    wheels_copy(wheels, cache)
    venv = dest / "venv"
    run([py, "-IB", "-m", "venv", venv], root, env)
    run([venv / "bin/python", "-IB", "-m", "pip", "install", "--no-index", "--require-hashes",
         "--only-binary=:all:", "--disable-pip-version-check", "--no-cache-dir", "--no-compile",
         "--find-links", cache, "-r", cache / "requirements.lock"], root, env)
    return py


def profile(cli, py, scope, port):
    """scope is fresh, never a checkout. Expose no home, shell, Mach services or other sockets."""
    require(type(port) is int and 0 < port < 65536, "loopback port")
    require(scope.parent == py.parents[2] and py.parent.parent.name == "runtime", "private layout")
    for path in (scope, py, cli):
        require(path.is_absolute() and not any(c in str(path) for c in '"\\\n\r\0'), "unsafe path")
    return f"""(version 1)
(deny default)
(import "dyld-support.sb")
(allow process-fork sysctl-read)
(allow process-exec (literal "{py}") (literal "{cli}"))
(allow file-read* file-map-executable
  (subpath "/System/Library") (subpath "/usr/lib") (subpath "/usr/share")
  (literal "/dev/random") (literal "/dev/urandom") (literal "/dev/null")
  (literal "{cli}") (subpath "{py.parent.parent}") (subpath "{scope}"))
(allow file-write* (literal "/dev/null") (subpath "{scope/'codex'}")
  (subpath "{scope/'tmp'}") (subpath "{scope/'state'}"))
(allow file-read-metadata file-test-existence
  (literal "/etc") (literal "/private/etc") (subpath "/private/etc/codex")
  (literal "/tmp") (literal "/") (literal "/private") (literal "/private/tmp")
  (literal "{scope.parent}"))
(allow network-outbound (remote tcp "localhost:{port}"))
"""


# The negative network test uses a second live loopback listener, never a remote host.
PROBE = """
import socket, subprocess, sys
from importlib.metadata import version
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parents[1] / 'venv/lib/python3.11/site-packages'))
from mcp import ClientSession
if version('mcp') != '2.3.0': raise RuntimeError()
for op in (lambda: open(sys.argv[1]), lambda: open('write-test', 'w'),
           lambda: subprocess.run(['/usr/bin/true']),
           lambda: socket.create_connection(('127.0.0.1', int(sys.argv[2])), 2)):
    try: op()
    except PermissionError: continue
    raise RuntimeError()
socket.create_connection(('127.0.0.1', int(sys.argv[3])), 2).close()
print('isolated')
"""


def preflight(cli, py, scope, listener):
    require(listener.getsockname()[0] == "127.0.0.1", "listener scope")
    port = listener.getsockname()[1]
    cmd = [SANDBOX, "-p", profile(cli, py, scope, port)]
    env = environment(scope)
    cwd = scope / "work"
    guard = scope.parent / "outside"
    guard.write_bytes(b"denied")
    with socket.create_server(("127.0.0.1", 0)) as other:
        require(run([*cmd, py, "-IBS", "-c", PROBE, guard, str(other.getsockname()[1]), str(port)],
                    cwd, env) == b"isolated\n", "sandbox probe")
    listener.settimeout(2)
    listener.accept()[0].close()
    listener.settimeout(None)
    checked(cli, BINARY)
    require(run([*cmd, cli, "--version"], cwd, env).decode().strip() == "codex-cli " + VERSION,
            "CLI version")
    return [*cmd, cli]
