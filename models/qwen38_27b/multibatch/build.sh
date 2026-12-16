#!/bin/sh
# Build the four Qwen3.8-27B multi-batch kernels (decode.batch, mixed.step.t128, mixed.step, lm_head.verify8).
#   sh build.sh <out dir>
# The environment of npu-codebase: `source script/npu_dev` with its .venv, and PYTHONPATH unset (the scripts insert
# their own paths). The four builds are independent: run them in parallel (each takes tens of minutes on the build
# host: the axnn scheduler dominates). The axmodels are written to <out dir>, board_io.fix applied (FP4 / E8M0 IO
# declared u8 with half the last dim, as the board runtime loads them).
set -eu
D=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$D/out}
mkdir -p "$OUT"
export RUN_MODE=${RUN_MODE:-CRUN}
SLOTS=${SLOTS:-8}
PAGES=${PAGES:-1024}
PAR=${PAR:-0}
run() {
    if [ "$PAR" = 1 ]; then
        "$@" &
    else
        "$@"
    fi
}
run python3 "$D/scripts/build_batch_decode_27b.py" --rows 8 --max-slots "$SLOTS" --pages "$PAGES" --out "$OUT"
run python3 "$D/scripts/build_mixed_step_27b.py" --rows 128 --max-slots "$SLOTS" --pages "$PAGES" --out "$OUT"
run python3 "$D/scripts/build_mixed_step_27b.py" --rows 256 --max-slots "$SLOTS" --pages "$PAGES" --out "$OUT"
run python3 "$D/scripts/build_lm_head_m8_27b.py" --rows 8 --out "$OUT"
[ "$PAR" = 1 ] && wait
ls -la "$OUT"/*.axmodel
