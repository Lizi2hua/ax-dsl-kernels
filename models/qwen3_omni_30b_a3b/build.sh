#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONOPTIMIZE
# The scheduler can emit different microcode for different Python hash iteration orders.
export PYTHONHASHSEED=0
exec "${PYTHON:-python3}" -B "$(dirname "$0")/build.py" "$@"
