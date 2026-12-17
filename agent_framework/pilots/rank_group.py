"""Launch a rank group inside one network namespace so loopback rendezvous works."""
from pathlib import Path
import os
import sys

from .grpo_loop.evaluator import _run_local_ranks


if __name__ == "__main__":
    world, timeout, *command = sys.argv[1:]
    _run_local_ranks(command, dict(os.environ), Path.cwd(), int(world), float(timeout))
