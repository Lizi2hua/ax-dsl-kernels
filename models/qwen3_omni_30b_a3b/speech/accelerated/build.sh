#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONOPTIMIZE
# Fix scheduler iteration order before Python starts and preserve the four-core launch settings.
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export DISABLE_BF16_NMC=1 ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${PYTHON:-python3}" -B "$(dirname "$0")/build.py" "$@"
