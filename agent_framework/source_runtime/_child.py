"""Standalone child, executed as a real .py file under venv/bin/python -I -B."""

import hashlib
import ctypes
from importlib import import_module, machinery, metadata
import json
import os
from pathlib import Path
import socket
import sys
import sysconfig


def mapped_files():
    """Consult the native loader as well as Python module metadata."""
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        for i in range(dyld._dyld_image_count()):
            yield os.fsdecode(dyld._dyld_get_image_name(i))
    elif sys.platform == "linux":
        seen = set()
        with open("/proc/self/maps") as maps:
            for line in maps:
                fields = line.strip().split(None, 5)
                if len(fields) == 6 and "x" in fields[1] and fields[5].startswith("/"):
                    path = fields[5]
                    if path not in seen:
                        seen.add(path)
                        yield path
    else:
        raise RuntimeError("unsupported native loader")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observe(config):
    packages = {}
    site = Path(sysconfig.get_path("platlib"))
    images = {}
    for image in mapped_files():
        path = Path(image)
        if ((path.is_relative_to(site) and path.relative_to(site).parts[0] in config["imports"])
                or path.name.startswith(("libtorch", "libc10"))):
            images[str(path)] = file_hash(path)
    for name, required in config["imports"].items():
        loaded = {}
        for key, module in tuple(sys.modules.items()):
            if module is None or key.split(".", 1)[0] != name:
                continue
            path = Path(module.__file__)
            spec = module.__spec__
            if not path.is_absolute() or path.resolve(strict=True) != path or spec.origin != str(path):
                raise ValueError("module path")
            loaded[key] = {"path": str(path), "sha256": file_hash(path),
                           "native": isinstance(spec.loader, machinery.ExtensionFileLoader)}
        if required or loaded:
            dist = metadata.distribution(name)
            packages[name] = {
                "distribution": str(dist.locate_file("")), "version": dist.version,
                "direct_url": json.loads(dist.read_text("direct_url.json")), "modules": loaded,
            }
            if name == "torch" and config["cuda"]:
                torch = sys.modules[name]
                packages[name]["cuda"] = torch.version.cuda
                packages[name]["cxx11_abi"] = torch._C._GLIBCXX_USE_CXX11_ABI
    return {
        "pid": os.getpid(), "prefix": sys.prefix, "executable": sys.executable,
        "python": {"version": sys.version, "abi": sysconfig.get_config_var("SOABI"),
                   "platform": sysconfig.get_platform(), "suffix": sysconfig.get_config_var("EXT_SUFFIX")},
        "packages": packages, "images": images,
    }


def main(channel):
    with channel, channel.makefile("rb") as reader:
        config = json.loads(reader.readline())
        for names in config["imports"].values():
            for name in names:
                import_module(name)
        entry = None
        if config["entry"]:
            module, function = config["entry"].split(":")
            entry = getattr(import_module(module), function)
        for line in reader:
            request = json.loads(line)
            result = entry() if request["run"] else None
            receipt = {**observe(config), "challenge": request["challenge"], "result": result}
            channel.sendall(json.dumps(receipt, allow_nan=False).encode() + b"\n")


if __name__ == "__main__":
    main(socket.socket(fileno=int(sys.argv[1])))
