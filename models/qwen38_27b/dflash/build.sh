#!/usr/bin/env bash
# Build all 11 Qwen3.8-27B Multi-Batch DFlash2 kernels (block_size=8, H=5120, I=17408, L_draft=5).
# Requires: npu-codebase venv + script/npu_dev + PYTHONPATH=npu-codebase/ax-kernels.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
NPU_CODEBASE=${NPU_CODEBASE:-/ai_data/wli/Github_ax/npu-codebase}
OUT_DIR=${OUT_DIR:-$HERE/output}

cd "$NPU_CODEBASE"
# shellcheck disable=SC1091
source script/npu_dev
export PYTHONPATH="$NPU_CODEBASE/ax-kernels"

MODES=(
  fc8
  fc128
  ctx_prefill
  apply
  draft1
  draft4
  draft8
  mixed_t128_dflash
  verify_1x8
  verify_2x8
  verify_4x8
)

if [ "$#" -gt 0 ]; then
  MODES=("$@")
fi

for m in "${MODES[@]}"; do
  echo "=== Building mode: $m ==="
  .venv/bin/python3 "$HERE/scripts/build_dflash_27b.py" --mode "$m" --out-dir "$OUT_DIR"
done

echo "=== Checking OCM swap_bytes ==="
grep -H '"swap_bytes"' "$OUT_DIR"/build_*/build_context.json || true
