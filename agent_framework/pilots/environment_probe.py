"""Standalone, stdlib-only code for worker_launch's -I -B -S probe."""

import json
import os
from pathlib import Path
import site
import sys
import sysconfig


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


def editable_roots(directory):
    for pth in sorted(directory.glob("*.pth")):
        if pth.is_symlink() or not pth.is_file():
            continue
        try:
            for line in pth.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith(("#", "import ", "import\t")) and "\0" not in line:
                    yield directory / line
        except (OSError, UnicodeError):
            continue


def packages():
    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    home = Path.home().resolve()
    broad = {Path(path).resolve() for path in ("/", "/tmp", "/var", "/root")}
    system = [Path(path).resolve() for path in ("/etc", "/dev", "/proc", "/sys")]
    seen = set()

    def scan(root, *, site_dir=False):
        if not root.is_absolute():
            return
        for alias in (Path("/tmp"), Path("/var")):
            if root.is_relative_to(alias):
                root = alias.resolve() / root.relative_to(alias)
        original = root
        root = Path(os.path.normpath(original))
        if (root in seen or root in broad or home.is_relative_to(root)
                or any(root.is_relative_to(p) for p in system)
                or any(part.casefold().startswith(("judge", "_myinfra_judge")) or part.casefold() in {
                    ".ssh", ".aws", ".gnupg", ".config", ".kube", "agent_framework", "myinfra_native", "_pipeline"
                } for part in root.parts)
                or os.pathsep in str(root) or not str(root).isprintable()):
            return
        # A base interpreter's own site-packages may be nested under stdlib.
        if root.is_relative_to(stdlib) and not (site_dir and root.name in {"site-packages", "dist-packages"}):
            return
        try:
            # Normalizing a link/.. pair before resolving it can silently
            # select a different tree for a relative .pth entry.
            if original.resolve(strict=True) != root or not root.is_dir():
                return
            seen.add(root)
            for path in sorted(root.iterdir()):
                name = path.name
                if (not name.isidentifier() or name.startswith("_") or name in sys.stdlib_module_names
                        or name.casefold().startswith("judge")
                        or name.casefold() in {"agent_framework", "myinfra_native", "tests"}
                        or path.is_symlink() or not path.is_dir()):
                    continue
                init = path / "__init__.py"
                if not init.is_symlink() and init.is_file():
                    yield str(path)
            if site_dir:
                for editable in editable_roots(root):
                    yield from scan(editable)
        except (OSError, RuntimeError):
            return

    for root in site_paths():
        yield from scan(Path(root), site_dir=True)


if __name__ == "__main__":
    print(json.dumps(list(packages())))
