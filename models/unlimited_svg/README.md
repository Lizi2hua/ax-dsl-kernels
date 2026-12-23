# Unlimited-SVG (DeepSeek-V2 MoE 3B-A0.57B + DeepEncoder 2048x2048 ViT)

4-core AX8860 NPU kernels for `baidu/Unlimited-SVG` (adapter `unlimited_svg` in `ggml-axera`), covering four LLM weight precisions (Full-BF16, NVFP8, MXFP8, NVFP4) and a shared 10-kernel DeepEncoder 2048x2048 ViT (SAM-ViT-B + CLIP-ViT-L + linear projector).

Toolchain: `npu-codebase` commit `0e202e8d2` (`axnn` DSL). All kernels take weights as runtime inputs bound from GGUF at load time (compiled with random weights matching `cfg/config.json`).

## Model Geometry (`cfg/config.json`)

- **LLM**: 12 layers (1 dense layer `ffn=6848` + 11 MoE layers: 64 routed experts + 2 shared experts, top-6, `moe_ffn=896`), `hidden=1280`, 10 MHA heads (`head_dim=128`), `vocab=129280`, 16K context (`128 + 4` KV pages of 128 tokens, BF16 KV).
- **DeepEncoder ViT**: 2048x2048 global view (`crop_mode=False`, no tiling):
  - SAM-ViT-B (12 layers, `hidden=768`, 12 heads, 128x128 patch grid: 8 window layers of 14x14 + 4 global attention layers + 4x downsample conv neck -> 32x32x1024)
  - CLIP-ViT-L (24 layers, `hidden=1024`, 16 heads, 1025 tokens = CLS + 32x32)
  - Concat `[SAM(1024), CLIP(1024)]` -> linear projector `2048 -> 1280` (1024 visual tokens + 32 row newlines + 1 view separator = 1057 tokens).

## Kernel Inventory

### LLM Kernels (4 precision variants)

| precision | kernels | entry scripts | manifest / checksums |
|---|---|---|---|
| **Full-BF16** | `unlimited_svg_decode1`, `prefill1024`, `prefill256`, `prefill64` | `src/build_llm_bf16.py`, `src/build_llm_bf16_roofline.py`, `src/unlimited_svg_{text_kernel,attn,moe_bf16,mlp_bf16}.py` | `manifests/bf16/{manifest.json,kernels.md5}` |
| **NVFP8** (E4M3 + per-32 E4M3 + FP32 scale2) | `unlimited_svg_decode1`, `prefill1024`, `prefill256`, `prefill64` | `src/build_llm_nvfp8.py`, `src/unlimited_svg_{text_kernel,attn,moe_nvfp8,mlp_nvfp8}.py`, `src/quantize_nvfp8_gguf.py` | `manifests/nvfp8/{manifest.json,kernels.md5}` |
| **MXFP8** (OCP E4M3 + per-32 E8M0) | `unlimited_svg_decode1`, `prefill1024`, `prefill256`, `prefill64` | `src/build_llm_mxfp8.py`, `src/unlimited_svg_{text_kernel,attn,moe_mxfp8,mlp_mxfp8}.py`, `src/quantize_mxfp8_gguf.py` | `manifests/mxfp8/{manifest.json,kernels.md5}` |
| **NVFP4** (E2M1 + per-16 E4M3 + FP32 scale2) | `unlimited_svg_decode1`, `prefill1024` | `src/build_llm.py`, `src/unlimited_svg_{text_kernel,attn,moe}.py` | `manifests/nvfp4/{manifest.json,kernels.md5}` |

### DeepEncoder 2048x2048 ViT Kernels (shared across all 4 LLM precisions)

| role | file | entry / champion config | board latency (.184) |
|---|---|---|---|
| `vit.sam_patch` | `usvg_sam_patch.axmodel` | `src/build_vit_opt.py` (u8 RGB -> BF16 16x16 conv + pos_embed) | ~12 ms (1 call) |
| `vit.sam_win_pack` / `unpack` | `usvg_sam_win_{pack,unpack}.axmodel` | `src/build_vit_opt.py` (128x128 <-> 100 windows of 14x14) | ~16 ms total |
| `vit.sam_win` | `usvg_sam_win.axmodel` | `src/build_vit_squeeze_w4.py` (`v4b_hg3_bf_oc384_fc768`: 4-head group, BF16 QKV/FC) | 4.01 ms x 40 = 160.4 ms |
| `vit.sam_glb_pre` | `usvg_sam_glb_pre.axmodel` | `src/build_vit_squeeze_w1.py` (`v2`) | 3.36 ms x 4 = 13.4 ms |
| `vit.sam_glb_attn` | `usvg_sam_glb_attn.axmodel` | `src/build_vit_squeeze_w2.py` (`q8k4_fuse_st`: fused Q8/K4 FlashAttn + rel_pos) | 74.95 ms x 4 = 299.8 ms |
| `vit.sam_glb_post` | `usvg_sam_glb_post.axmodel` | `src/build_vit_squeeze_w1.py` (`v3_r4_f512`) | 7.31 ms x 4 = 29.2 ms |
| `vit.sam_neck` | `usvg_sam_neck.axmodel` | `src/build_vit_neck_fp32acc.py` (FP32-acc conv neck, deterministic) | 17.6 ms (1 call) |
| `vit.clip_layer` | `usvg_clip_layer.axmodel` | `src/build_vit_squeeze_w4.py` (`v5_qb384_bc256_bf`: QB=384, BC=256, 0.8 MB) | 2.41 ms x 24 = 57.8 ms |
| `vit.clip_proj` | `usvg_clip_proj.axmodel` | `src/build_vit_opt.py` (post-LN + concat + linear 2048->1280) | ~2 ms (1 call) |

## Verification (AX8860 Board `.184`)

- **ViT end-to-end (`encode`)**: `726.2 ms -> 580.3 ms` warm server (`751.6 ms -> 607.9 ms` cold CLI), **100% deterministic** (3/3 identical MD5 outputs across test images).
- **SVG render accuracy (`resvg` vs GT, 4-image suite)**: mean SSIM `0.9775` / PSNR `29.33 dB` (Full-BF16).
- **LLM decode throughput**: Full-BF16 ~115 tok/s, NVFP8 ~193 tok/s, MXFP8 ~189 tok/s, NVFP4 ~294 tok/s.

## Build

```bash
# Source npu-codebase (commit 0e202e8d2) venv and script/npu_dev first
./build.sh bf16   ./out_bf16
./build.sh nvfp8  ./out_nvfp8
./build.sh mxfp8  ./out_mxfp8
./build.sh nvfp4  ./out_nvfp4
# Then inspect kernel IO tables on board (tools/board/iojson) and run src/make_manifest.py
```
