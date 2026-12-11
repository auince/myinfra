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

# Scrub ambient credentials and proxies before invoking the sandbox builder.
unset SSH_AUTH_SOCK HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
for var_name in $(compgen -e); do
  case "$var_name" in
    OPENAI_*|ANTHROPIC_*|CODEX_*|CLAUDE*|GEMINI_*|GOOGLE_*|AGY_*)
      unset "$var_name" || true
      ;;
  esac
done

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" -B -m agent_framework.harness.task_sandbox "$@"
