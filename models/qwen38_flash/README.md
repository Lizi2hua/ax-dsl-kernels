# Qwen3.8-Flash-Next (`qwen38_flash`, 125B-A6B, AX8860P, 4 cores)

Lossless AX-DSL single-user and multi-user (1–8 concurrent slots) NPU kernels for **Qwen3.8-Flash-Next** (48 layers: 36 GDN linear-attention layers + 12 QSA sparse-attention layers, 512 routed NVFP4 experts / top-10 + shared expert, PLE, 4-stream hyper-connections, 512-token paged KV up to 262,144 unified context).

All kernels are compiled strictly lossless under **`DISABLE_BF16_NMC=1`** (BF16 KV cache, FP32 GDN recurrent state, bit-exact NVFP4 routed experts) with **0 OCM spills** and **zero extra target weight CMM** (reusing the target model's live `dense`, `experts_seg0..2`, `rope`, and state buffers in-place).

## Directory Layout

- `decode_opt/compile_decode_opt.py`: Lossless single-user `decode.axmodel` (`parallel_indexer=True`, `overlap_moe_shared=True`, `prefetch_gdn_panels=True`, `prefetch_vz=True`).
- `dflash2/kernels/`:
  - `q38fn_dflash2_draft_fused.py`: 5-layer non-causal DFlash2 draft kernel (`block_size=8`, `n_max=7`), context prefill, and tap prefill kernels.
  - `q38fn_verify8_fused.py` / `q38fn_verify8_ops.py`: Fused 48-layer lossless `Verify8 v3` kernel (zero-spill 2-expert software-pipelined MoE + GDN/QSA DMA prefetch + 1-ahead streaming `lm_head8`).
- `dflash2/tools/`: `build_q38fn_draft.py` (draft kernels + `dflash2-npu-banks.bin` / `dflash2-selector-cpu.bin` / `dflash2-banks.json`) and `build_q38fn_verify8.py` (`q38fn_verify8_fused.axmodel` + `q38fn_lm_head8.axmodel`).
- `multiuser/kernels/`:
  - `q38fn_batch8_fused.py` / `q38fn_batch8_ops.py`: Dynamic `B = 1..8` lossless multi-slot decode (`q38fn_dec_batch8.axmodel`, `unroll_factor=1`, 512×512 unified paged QSA KV).
  - `q38fn_dflash2_draft_8x4.py`: Single-pass 8×4 multi-user DFlash2 draft (`q38fn_dflash2_draft_8x4.axmodel`).
  - `q38fn_verify_8x4_fused.py` / `q38fn_verify_8x4_ops.py`: Single-pass 8×4 multi-user fused verify (`q38fn_verify_8x4_fused.axmodel`, `unroll_factor=1`) + `q38fn_lm_head32.axmodel`.
- `multiuser/tools/`: `build_q38fn_batch8.py` and `build_q38fn_8x4.py`.
- `multiuser/scripts/`: `verify_q38fn_multiuser.py` (10-suite correctness & isolation verifier) and `bench_q38fn_multiuser.py` (1/2/4/8-user throughput benchmark).
- Release metadata: `dflash2-banks.json` and `kernels.md5`.

## Key Compiler Notes (AXNN `up1214`)

- **Always build with `DISABLE_BF16_NMC=1`** to keep strict N0/N1 lossless accuracy (FP32 presum NMC, BF16 KV, FP32 GDN state).
- **Keep `unroll_factor=1` on inner `ax.dsl.range` loops inside `_run_segment`**: `unroll_factor=2` triggers an AXNN `up1214` odd-page epilogue bug causing slots `{4, 5, 7}` divergence at odd page counts (`hp=1, 3`). Setting `unroll_factor=1` eliminates the bug completely, achieves 0 OCM spills, shrinks `q38fn_dec_batch8.axmodel` by 3.2 MB, and improves throughput.

## Quick Build Commands

```bash
export DISABLE_BF16_NMC=1

# 1. Single-user DFlash2 draft & Verify8 v3 + lm_head8
python3 models/qwen38_flash/dflash2/tools/build_q38fn_draft.py --compile --pack --hf-dir <path-to-dflash2-hf-dir>
python3 models/qwen38_flash/dflash2/tools/build_q38fn_verify8.py

# 2. Multi-user Batch8 + DFlash2 8x4 + lm_head32
python3 models/qwen38_flash/multiuser/tools/build_q38fn_batch8.py
python3 models/qwen38_flash/multiuser/tools/build_q38fn_8x4.py
```

Companion `llama.cpp` runtime branch: `ZHEQIUSHUI/llama.cpp` (`qwen38-fn-multiuser` @ `7a0a50b56`).
