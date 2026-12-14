"""Warm local model files or summarize startup phases from a vLLM trial log."""

import argparse
import json
import os
from pathlib import Path
import re
import stat
import time


_PATTERNS = ("*.safetensors", "*.bin", "*.json")
_GIB = 1024**3
_MIB = 1024**2


def _model_files(root: Path):
    for entry in sorted(root.iterdir()):
        if not any(entry.match(pattern) for pattern in _PATTERNS):
            continue
        try:
            target = entry.resolve(strict=True)
            if target.is_relative_to(root) and target.is_file():
                yield target
        except (FileNotFoundError, NotADirectoryError, RuntimeError):
            # Broken links and link cycles are not model files.
            continue


def warm_model_weights(
    model_dir: Path,
    *,
    max_bytes: int = 16 * 1024**3,
    chunk_bytes: int = 8 * 1024 * 1024,
    use_fadvise: bool = True,
) -> dict:
    """Read whole files in name order, stopping before the first over-budget file."""
    if max_bytes < 0 or chunk_bytes <= 0:
        raise ValueError("max_bytes must be nonnegative and chunk_bytes positive")

    start = time.perf_counter()
    root = model_dir.resolve(strict=True)
    can_advise = (
        use_fadvise
        and hasattr(os, "posix_fadvise")
        and hasattr(os, "POSIX_FADV_WILLNEED")
    )
    used_fadvise = False
    files = warmed = 0
    for path in _model_files(root):
        with path.open("rb", buffering=0) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                continue
            size = info.st_size
            if size > max_bytes - warmed:
                break

            if can_advise and size:
                try:
                    os.posix_fadvise(
                        stream.fileno(), 0, size, os.POSIX_FADV_WILLNEED
                    )
                    used_fadvise = True
                except OSError:
                    # Sequential reads still work on filesystems without advice.
                    pass

            remaining = size
            while remaining:
                count = len(stream.read(min(chunk_bytes, remaining)))
                if not count:
                    break  # Truncated since fstat.
                warmed += count
                remaining -= count
            files += 1

    elapsed = time.perf_counter() - start
    return {
        "files": files,
        "bytes_warmed": warmed,
        "elapsed_ms": elapsed * 1000,
        "throughput_mb_s": warmed / _MIB / elapsed if elapsed else 0.0,
        "used_fadvise": used_fadvise,
    }


_SECONDS = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b", re.I)
_PHASES = {
    "model_load": re.compile(r"loading safetensors|model loading took", re.I),
    "graph_capture": re.compile(r"graph capturing|capturing CUDA graphs", re.I),
}
_READY = re.compile(r"\bservice_ready\b", re.I)
_SUMMARY = re.compile(r"\b(window|elapsed)(?:_s)?\b", re.I)
_VALUE = re.compile(r"""["']?\s*[:=]\s*(\d+(?:\.\d+)?)\b(?!\s*ms)""", re.I)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_trial_phases(trial_log: Path) -> dict:
    """Collect unique markers in encounter order and the last reported timings.

    Missing timings remain null. Window and elapsed lines are retained verbatim
    so that summaries with custom units or labels can still be inspected.
    """
    result = {
        "total_lines": 0,
        "markers_found": [],
        "model_load_s": None,
        "graph_capture_s": None,
        "service_ready": False,
        "window_s": None,
        "elapsed_s": None,
        "summary_lines": [],
    }
    markers = result["markers_found"]

    def mark(name: str) -> None:
        if name not in markers:
            markers.append(name)

    with trial_log.open(encoding="utf-8", errors="replace") as log:
        for raw in log:
            result["total_lines"] += 1
            line = _ANSI.sub("", raw.strip())
            for phase, pattern in _PHASES.items():
                match = pattern.search(line)
                if not match:
                    continue
                mark(phase)
                # Ignore timestamps, memory sizes and progress-bar rates.
                duration = _SECONDS.search(line, match.end())
                if duration:
                    result[phase + "_s"] = float(duration[1])

            if _READY.search(line):
                mark("service_ready")
                result["service_ready"] = True

            summaries = list(_SUMMARY.finditer(line))
            if summaries:
                result["summary_lines"].append(raw.rstrip("\r\n"))
            for index, match in enumerate(summaries):
                name = match[1].lower()
                mark(name)
                end = (
                    summaries[index + 1].start()
                    if index + 1 < len(summaries)
                    else len(line)
                )
                duration = _SECONDS.search(line, match.end(), end)
                if not duration:
                    duration = _VALUE.match(line, match.end(), end)
                if duration:
                    result[name + "_s"] = float(duration[1])

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--warm", type=Path, metavar="MODEL_DIR")
    mode.add_argument("--parse-log", type=Path, metavar="TRIAL_LOG")
    parser.add_argument(
        "--max-gb",
        type=float,
        default=16,
        help="maximum GiB of whole model files to read (default 16)",
    )
    args = parser.parse_args()
    try:
        if args.warm is not None:
            report = warm_model_weights(
                args.warm, max_bytes=int(args.max_gb * _GIB)
            )
        else:
            report = parse_trial_phases(args.parse_log)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
