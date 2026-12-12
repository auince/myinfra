"""Standalone child, executed as a real .py file under venv/bin/python -I -B."""

import hashlib
from importlib import import_module, machinery, metadata
import json
import os
from pathlib import Path
import socket
import sys
import sysconfig


def observe(config):
    packages = {}
    for name, required in config["imports"].items():
        loaded = {}
        for key, module in tuple(sys.modules.items()):
            if module is None or key.split(".", 1)[0] != name:
                continue
            path = Path(module.__file__)
            spec = module.__spec__
            if not path.is_absolute() or path.resolve(strict=True) != path or spec.origin != str(path):
                raise ValueError("module path")
            with path.open("rb") as stream:
                loaded[key] = {
                    "path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                    "native": isinstance(spec.loader, machinery.ExtensionFileLoader),
                }
        if required or loaded:
            dist = metadata.distribution(name)
            packages[name] = {
                "distribution": str(dist.locate_file("")), "version": dist.version,
                "direct_url": json.loads(dist.read_text("direct_url.json")), "modules": loaded,
            }
    return {
        "pid": os.getpid(), "prefix": sys.prefix, "executable": sys.executable,
        "python": {"version": sys.version, "abi": sysconfig.get_config_var("SOABI"),
                   "platform": sysconfig.get_platform(), "suffix": sysconfig.get_config_var("EXT_SUFFIX")},
        "packages": packages,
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
