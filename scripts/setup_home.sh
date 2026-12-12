#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$(command -v python3.11 || command -v python3)"
exec /usr/bin/env -i PATH=/usr/bin:/bin "$python" -B -S -m agent_framework.harness.workspace setup-home "$@"
