#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${MYINFRA_PYTHON:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "/home/user/miniforge3/envs/myinfra/bin/python" ]]; then
    PYTHON_BIN="/home/user/miniforge3/envs/myinfra/bin/python"
  elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
  else
    PYTHON_BIN="python3"
  fi
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" -B -m agent_framework.harness.workspace setup-home "$@"
