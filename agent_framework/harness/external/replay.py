"""Private #16 child. Emit one archived observation, never run candidate code."""

from pathlib import Path
import sys


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "baseline":
        try:
            Path("first").touch(exist_ok=False)
        except FileExistsError:
            name = "rebaseline"
    sys.stdout.buffer.write(Path(name).read_bytes())
