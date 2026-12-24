#!/usr/bin/env bash
# Build Unlimited-SVG AX8860 (4-core) LLM + DeepEncoder 2048x2048 ViT kernels.
# Requires: npu-codebase (commit 0e202e8d2) venv + script/npu_dev sourced.
#
# Usage:
#   ./build.sh [bf16|nvfp8|mxfp8|nvfp4|vit|all] [out_dir]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/src"
TARGET="${1:-bf16}"
OUT="${2:-$HERE/out_${TARGET}}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$OUT"

build_vit() {
  local vout="$1"
  mkdir -p "$vout"
  echo "=== Building DeepEncoder 2048x2048 ViT (10 deterministic kernels) -> $vout ==="
  # 1) sam_patch, sam_win_pack, sam_win_unpack, clip_proj
  "$PYTHON" "$SRC/build_vit_opt.py" "$vout/vit_opt" --target all --compile-only
  cp "$vout/vit_opt/usvg_sam_patch.axmodel"      "$vout/usvg_sam_patch.axmodel"
  cp "$vout/vit_opt/usvg_sam_win_pack.axmodel"   "$vout/usvg_sam_win_pack.axmodel"
  cp "$vout/vit_opt/usvg_sam_win_unpack.axmodel" "$vout/usvg_sam_win_unpack.axmodel"
  cp "$vout/vit_opt/usvg_clip_proj.axmodel"      "$vout/usvg_clip_proj.axmodel"

  # 2) sam_neck (deterministic FP32-acc)
  "$PYTHON" "$SRC/build_vit_neck_fp32acc.py" "$vout/vit_neck"
  cp "$vout/vit_neck/usvg_sam_neck.axmodel" "$vout/usvg_sam_neck.axmodel"

  # 3) Squeeze W1: sam_glb_pre (v2), sam_glb_post (v3_r4_f512)
  "$PYTHON" "$SRC/build_vit_squeeze_w1.py" "$vout/vit_w1"
  cp "$vout/vit_w1/usvg_sam_glb_pre_v2.axmodel"         "$vout/usvg_sam_glb_pre.axmodel"
  cp "$vout/vit_w1/usvg_sam_glb_post_v3_r4_f512.axmodel" "$vout/usvg_sam_glb_post.axmodel"

  # 4) Squeeze W2: sam_glb_attn (q8k4_fuse_st)
  "$PYTHON" "$SRC/build_vit_squeeze_w2.py" "$vout/vit_w2"
  cp "$vout/vit_w2/usvg_sam_glb_attn_q8k4_fuse_st.axmodel" "$vout/usvg_sam_glb_attn.axmodel"

  # 5) Squeeze W4: clip_layer (v5_qb384_bc256_bf), sam_win (v4b_hg3_bf_oc384_fc768)
  "$PYTHON" "$SRC/build_vit_squeeze_w4.py" "$vout/vit_w4"
  cp "$vout/vit_w4/usvg_clip_v5_qb384_bc256_bf.axmodel"       "$vout/usvg_clip_layer.axmodel"
  cp "$vout/vit_w4/usvg_sam_win_v4b_hg3_bf_oc384_fc768.axmodel" "$vout/usvg_sam_win.axmodel"
}

build_llm_bf16() {
  local lout="$1"
  mkdir -p "$lout"
  echo "=== Building Unlimited-SVG Full-BF16 LLM -> $lout ==="
  "$PYTHON" "$SRC/build_llm_bf16.py" "$lout" --target decode --compile-only
  "$PYTHON" "$SRC/build_llm_bf16.py" "$lout" --target prefill --prefill-rows 256 --compile-only
  "$PYTHON" "$SRC/build_llm_bf16_roofline.py" "$lout/roofline"
  cp "$lout/roofline/unlimited_svg_prefill1024.axmodel" "$lout/"
  cp "$lout/roofline/unlimited_svg_prefill64.axmodel"   "$lout/"
}

build_llm_nvfp8() {
  local lout="$1"
  mkdir -p "$lout"
  echo "=== Building Unlimited-SVG NVFP8 LLM -> $lout ==="
  "$PYTHON" "$SRC/build_llm_nvfp8.py" "$lout" --target all --compile-only
}

build_llm_mxfp8() {
  local lout="$1"
  mkdir -p "$lout"
  echo "=== Building Unlimited-SVG MXFP8 LLM -> $lout ==="
  "$PYTHON" "$SRC/build_llm_mxfp8.py" "$lout" --target all --compile-only
}

build_llm_nvfp4() {
  local lout="$1"
  mkdir -p "$lout"
  echo "=== Building Unlimited-SVG NVFP4 LLM -> $lout ==="
  "$PYTHON" "$SRC/build_llm.py" "$lout" --target all --compile-only
}

case "$TARGET" in
  vit)   build_vit "$OUT" ;;
  bf16)  build_llm_bf16 "$OUT";  build_vit "$OUT" ;;
  nvfp8) build_llm_nvfp8 "$OUT"; build_vit "$OUT" ;;
  mxfp8) build_llm_mxfp8 "$OUT"; build_vit "$OUT" ;;
  nvfp4) build_llm_nvfp4 "$OUT"; build_vit "$OUT" ;;
  all)
    for p in bf16 nvfp8 mxfp8 nvfp4; do
      "$0" "$p" "$OUT/$p"
    done
    ;;
  *)
    echo "Unknown target: $TARGET (expected bf16|nvfp8|mxfp8|nvfp4|vit|all)" >&2
    exit 1
    ;;
esac
