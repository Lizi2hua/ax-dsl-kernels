# Qwen4-35B-A3B DFlash2 + Prefill EP4 Single-User Release (`qwen4a35-dflash2`)

This branch adds clean-slate 4-core AX-DSL kernels for lossless direct NPU DFlash2 speculative decoding, 4-way Expert-Parallel prefill MoE, optimized 256K QSA prefill, and standalone NVFP4 `dec_head` on AX8860P (256-bit LPDDR5X-7500).

## New & Upgraded Kernels

### 1. Direct NPU DFlash2 (`dflash2/kernels/`)
- **`qwen4_verify8_fused.py` + `qwen4_verify8_ops.py`** -> `qwen4_verify8_fused_v248320.axmodel`
  - Single-launch 40-layer 4-core lossless 8-row verification kernel with on-chip 5-layer DFlash2 feature tap (`fc` projection), deferred rank-1 GDN state materialization, and streaming NVFP4 LM Head + argmax.
  - Drop-in compatible with `qwen4exp-banks.bin`, `qwen4exp-gdn-nvfp4.bin`, and the paged 256K QSA/GDN/PLE state pool.
- **`dflash2_draft_fused.py`** ->
  - `qwen4_dflash2_draft_fused_v248320.axmodel`: fused 5-layer Draft + NVFP4 LM Head + Top-16 selector + deferred context KV scatter (~3.16 ms/round).
  - `qwen4_dflash2_ctx_prefill_c256.axmodel`: 256-row Draft KV context prefill (~1.5 ms/page).
  - `qwen4_dflash2_tap_prefill_c256.axmodel`: 256-row 5-layer target feature tap projection.
  - `qwen4_lm_head8_v248320.axmodel`: 8-row NVFP4 full-vocab (`248,320`) logits head for non-greedy / grammar-constrained decoding (~1.45 ms).

### 2. Prefill & Decode Head Optimizations (`prefill_opt/`)
- **`pre_moe_ep4.py`** -> `pre_moe_4096.axmodel`, `pre_moe_2048.axmodel`, `pre_moe_1024.axmodel`
  - 4-way Expert-Parallel MoE (each core owns 64 strided experts, cutting cross-core barriers from ~1,200 to 1) using the existing `moe_scratch[4, 4097, 2048]` ABI.
- **`pre_qsa_opt.py`** -> `pre_qsa_256k.axmodel`
  - Unified 256K QSA prefill with fast sharded HC read (`hc_read_sharded_fast`) and fused HC write + FFN read.
- **`dec_head_nvfp4.py`** -> `dec_head_nvfp4.axmodel`
  - 1-row final HC + NVFP4 LM Head reusing `dflash2-npu-banks.bin`'s `lm_head_w/s/s2` (286 MiB vs 524 MiB MXFP8, ~1.4 ms vs ~2.7 ms).

## Verified AX8860P Board Performance (Single-User, `llama.cpp` `axera-dev`)
- **Prefill (`p4k`, 4096 tok)**: **2,448–2,619 tok/s** (with `PLE_CMM=auto` sequential `pread()`).
- **Decode (`code_rbt`, DFlash2)**: **140.2 tok/s**.
- **Decode (Maclaurin series math, DFlash2)**: **198.2 tok/s** (1,337 tok, 86.7% accept, mean len 7.07).
- **Coding Agent Tool-Calling (`tools` + `grammar=1`, DFlash2)**:
  - `temp=1.0`: **122.3 tok/s** (37.9 ms/round)
  - `temp=0.2`: **133.7 tok/s** (38.2 ms/round)
  - `temp=0.0`: **150.2 tok/s** (38.3 ms/round)
- **LCP Multi-Turn Checkpoint Restore (64K ctx, `f_keep=0.999`)**: 61.6 MiB `PARTIAL_ONLY` restore in **7.5–8.3 ms**; 23.5K tail-edit TTFT drops from 10.1 s to **590 ms**.

## Manifest & Integrity
- Updated `models/q4a35/manifest.json`, `models/q4a35/kernels.md5` (32/32 artifacts), and `models/q4a35/dflash2-banks.json`.
