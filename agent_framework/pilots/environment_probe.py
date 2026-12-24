"""Standalone, stdlib-only code for worker_launch's -I -B -S probe."""

import ast
import json
import os
from pathlib import Path
import re
import site
import sys
import sysconfig
from urllib.parse import unquote, urlsplit

_BROAD_ROOTS = {Path(path).resolve() for path in ("/", "/tmp", "/var", "/root")}
_SYSTEM_DIRS = tuple(Path(path).resolve() for path in ("/etc", "/dev", "/proc", "/sys"))


def normalize_system_aliases(path: Path) -> Path:
    """Normalize system temporary roots without following links inside them."""
    for root in (Path("/tmp"), Path("/var")):
        if path.is_relative_to(root):
            return root.resolve() / path.relative_to(root)
    return path


def site_paths():
    # Before 3.14, -S also disables the venv prefix adjustment normally done
    # by site.main(). Reconstruct its paths without executing any .pth files.
    prefix = Path(sys.executable).parent.parent
    config = prefix / "pyvenv.cfg"
    if not config.is_file():
        paths = sysconfig.get_paths()
        return [*site.getsitepackages(), paths["purelib"], paths["platlib"]]
    paths = sysconfig.get_paths(vars={"base": str(prefix), "platbase": str(prefix)})
    roots = [*site.getsitepackages([str(prefix)]), paths["purelib"], paths["platlib"]]
    for line in config.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "include-system-site-packages" and value.strip().lower() == "true":
            roots.extend(site.getsitepackages([sys.base_prefix, sys.base_exec_prefix]))
    return roots


def regular_file(path):
    return not path.is_symlink() and path.is_file()


def editable_roots(directory):
    for pth in sorted(directory.glob("*.pth")):
        if not regular_file(pth):
            continue
        try:
            for line in pth.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith(("#", "import ", "import\t")) and "\0" not in line:
                    yield directory / line
        except (OSError, UnicodeError):
            continue


def safe_root(root, stdlib, *, site_dir=False):
    if not root.is_absolute():
        return None
    original = normalize_system_aliases(root)
    root = Path(os.path.normpath(original))
    if (root in _BROAD_ROOTS or Path.home().resolve().is_relative_to(root)
            or any(root.is_relative_to(p) for p in _SYSTEM_DIRS)
            or any(part.casefold().startswith(("judge", "_myinfra_judge")) or part.casefold() in {
                ".ssh", ".aws", ".gnupg", ".config", ".kube", "agent_framework", "myinfra_native", "_pipeline"
            } for part in root.parts)
            or os.pathsep in str(root) or not str(root).isprintable()):
        return None
    # A base interpreter's own site-packages may be nested under stdlib.
    if root.is_relative_to(stdlib) and not (site_dir and root.name in {"site-packages", "dist-packages"}):
        return None
    try:
        # Normalizing a link/.. pair before resolving it can silently
        # select a different tree for a relative .pth entry.
        if original.resolve(strict=True) == root and root.is_dir():
            return root
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def valid_name(name):
    return (isinstance(name, str) and name.isidentifier() and not name.startswith("_")
            and name not in sys.stdlib_module_names and not name.casefold().startswith("judge")
            and name.casefold() not in {"agent_framework", "myinfra_native", "tests"})


def is_package(path):
    try:
        return (valid_name(path.name) and not path.is_symlink() and path.is_dir()
                and regular_file(path / "__init__.py"))
    except OSError:
        return False


def editable_package(name, path, stdlib):
    """Validate one named target without granting its siblings."""
    if path.name != name or ".." in path.parts:
        return None
    root = safe_root(path.parent, stdlib)
    if root and is_package(root / name):
        return root / name
    return None


def finder_packages(directory, stdlib):
    for finder in sorted(directory.glob("__editable__*.py")):
        try:
            if not regular_file(finder):
                continue
            for node in ast.parse(finder.read_text(encoding="utf-8-sig")).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    target = node.targets[0]
                elif isinstance(node, ast.AnnAssign):
                    target = node.target
                else:
                    continue
                if not (isinstance(target, ast.Name) and target.id == "MAPPING" and isinstance(node.value, ast.Dict)):
                    continue
                for name, value in ast.literal_eval(node.value).items():
                    if not isinstance(value, str):
                        continue
                    path = Path(value)
                    if path.name == "__init__.py":
                        path = path.parent
                    package = editable_package(name, path, stdlib)
                    if package:
                        yield str(package)
        except (OSError, SyntaxError, ValueError, TypeError, RecursionError):
            continue


def editable_candidates(directory, stdlib):
    for info in sorted(directory.glob("*.dist-info")):
        try:
            direct = info / "direct_url.json"
            if info.is_symlink() or not info.is_dir() or not regular_file(direct):
                continue
            metadata = json.loads(direct.read_text(encoding="utf-8"))
            details = metadata.get("dir_info") if isinstance(metadata, dict) else None
            if not isinstance(details, dict) or details.get("editable") is not True:
                continue
            top = info / "top_level.txt"
            if regular_file(top):
                names = top.read_text(encoding="utf-8").splitlines()
            elif not top.is_symlink() and not top.exists():
                dist = info.name.removesuffix(".dist-info").rsplit("-", 1)[0]
                names = [re.sub(r"[-_.]+", "_", dist).lower()]
            else:
                continue
            # Supply local project paths explicitly. Normal site startup
            # would run every executable .pth before find_spec even starts.
            roots = [str(directory)]
            location = metadata.get("url", "")
            if not isinstance(location, str):
                continue
            url = urlsplit(location)
            if url.scheme == "file" and url.netloc in ("", "localhost"):
                project = Path(unquote(url.path))
                for path in (project / "src", project):
                    root = safe_root(path, stdlib)
                    if root:
                        roots.append(str(root))
            for name in map(str.strip, names):
                if valid_name(name):
                    yield name, roots
        except (OSError, ValueError, TypeError, RecursionError):
            continue


def inventory():
    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    seen = set()
    packages = []
    sites = []

    def scan(root, *, site_dir=False):
        root = safe_root(root, stdlib, site_dir=site_dir)
        if root is None or root in seen:
            return
        try:
            seen.add(root)
            packages.extend(str(path) for path in sorted(root.iterdir()) if is_package(path))
            if site_dir:
                sites.append(root)
                for editable in editable_roots(root):
                    scan(editable)
        except (OSError, RuntimeError):
            return

    for root in dict.fromkeys(site_paths()):
        scan(Path(root), site_dir=True)
    candidates = {}
    for directory in sites:
        packages.extend(finder_packages(directory, stdlib))
        for name, roots in editable_candidates(directory, stdlib):
            candidates.setdefault(name, []).extend(roots)
    return dict(packages=packages, candidates=candidates, stdlib=str(stdlib))


if __name__ == "__main__":
    print(json.dumps(inventory()))
