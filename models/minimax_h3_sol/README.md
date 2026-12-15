# MiniMax-H3 Sol — 两阶段级联方案（Sol-H3-Spark）

本目录提供 AX8860（4 核）上 **MiniMax-H3 两阶段级联方案**（Stage 1.5 / Stage 2 / Stage 3）的专属 NPU AXDSL 内核、`axnn` 补丁、LTX-2.5 权重打包/预编译工具与实测基线文档（源码基线：`npu-codebase` `feat/h3-staging-2stage`，commit `6b5201be`，见 `npu_base_commit.txt`），架构参考 [NVlabs Sol-H3-Spark](https://github.com/NVlabs/Sana/blob/sol-engine/models/minimax_h3/Sol-H3-Spark)。

### 与另外两个核心模块的组合关系

本目录**不重复**存放 Stage 1 与低内存管理代码，运行时按以下方式组合：
- **Stage 1 基础内核**：复用 [`models/minimax_h3`](../minimax_h3/README.md)（Qwen3-VL TE + 4 步 MiniMax-H3 FP8-block DiT + AIR 编码器）。
- **低内存阶段调度与 Ping-Pong**：复用 [`models/minimax_h3_lowmem`](../minimax_h3_lowmem/README.md)（Dual CMM Bump Arena + Form-B Ping-Pong 异步流式加载器，同时驱动 Stage 1 H3 50 层与 Stage 2 LTX-2.5 48 层；搭配方式详见 [`models/minimax_h3_lowmem/README.md`](../minimax_h3_lowmem/README.md#搭配方式二与-modelsminimax_h3_sol-搭配两阶段-15s-低内存)）。
- **Stage 1.5 / 2 / 3 专属内核（本目录）**：H3 ×2 3D Latent Upscaler、H3-to-LTX Conv3D Adapter、LTX-2.5 22B（FP8 FFN + 4 核分块 Exact Dense L0 + Sol/VSA 稀疏注意力）、全 NPU 驻留 THWC Conv3D Video VAE 解码器。

### 两阶段流水线与 v16 实测基线

面向 **15 秒 1344×768（361 帧 24 fps H.264 + 32 kHz 立体声 AAC）**：
- **Stage 1**：Qwen3-VL TE + 4 步 MiniMax-H3 低清生成基础音视频与运动结构。
- **Stage 1.5**：H3 ×2 3D Latent Upscaler（LBH `LatentResizer3D`）→ `H3ToLTXAdapter`（3D Conv 映射到 LTX-2.5 128ch latent）→ LTX AudioVAE 编码 + 离线 12 MiB 固定 Prompt AV Cache（板端零 Gemma-4 驻留）+ 高清首帧编码。
- **Stage 2**：LTX-2.5 22B（48 层 FP8-block + Distilled LoRA 合并）3 步联合音视频精修，Layer 0 采用 4 核分块 Exact Dense Attention，Layers 1..47 采用 **Sol/VSA 稀疏注意力**（3D Cube + `topk_k=64`）。
- **Stage 3**：全 NPU 驻留 THWC Conv3D 分块视频解码（9 帧重叠）+ 流式 H.264/AAC MP4 封装。

**v16 基线实测数据**（详见 `MINIMAX_H3_BASELINE.md`）：
- **整条流水线耗时**：**858.64 s**（TE 28.2 s / H3 DiT 319.0 s / Upscaler+Adapter 33.0 s / 高清首帧 11.6 s / Stage 2 三步 347.8 s / Stage 3 解码封装 108.7 s）
- **整板 CMM 采样峰值**：**24.464 GiB**
- **服务进程树 RSS 采样峰值**：**5.589 GiB**

## 目录结构

| 路径 | 对应 `npu-codebase` 路径 | 职责 |
|---|---|---|
| `ax_kernels/minimax_h3/` | `ax-kernels/ax_kernels/minimax_h3/` | Stage 1.5/2/3 核心 AXDSL 内核库：`ltx_dit/`（LTX-2.5 FFN、Exact Dense / Opt2 Dense、Sol-Attn、AV Stream、IO/IO-Proj）、`ltx_gemma4.py`（4 核 Gemma-4 12B FP8 在线 Prompt 编码器）、`h3_upscaler.py`、`h3_ltx_adapter.py`、`ltx_video_vae_decoder.py`、`ltx_vae_fused_ops.py`、`ltx_audio_vae_encoder.py`、`conv3d_common.py`、`conv3d_fused.py`、`conv3d_mxfp8.py`、`norm3d_common.py` 等 35 个文件 |
| `sgl_kernel_axera/ltx25/` | `sgl-kernel-axera/python/sgl_kernel_axera/ltx25/` | LTX-2.5 22B 运行时内核：`fp8_linear.py`、`sol_vsa_attn.py`、`attn_kernel.py`、`conv3d_axera.py`、`thwc_ops.py`、`fused_ops.py`、`pingpong_loader.py` |
| `patches/axnn_conv3d_runtime_weight.patch` | `axnn/`（commit `398ef675`） | **必需补丁**：为 AX8860 `axnn` 增加 runtime-weight Conv3D 支持，编译 Stage 1.5 / Stage 3 的 3D Conv DSL 内核依赖此补丁 |
| `patches/axnn_dsl_cache_and_dau_opt.patch` | `axnn/`（`cab3e435..6b5201be`） | **推荐补丁**：AX8860 DSL 缓存优化（`builder_.py`、`cache.py`）与 4-DAU `reduce_max_sub` / tiler 寄存器优化（`cmd_dau.py`、`tiler_reg.py`） |
| `tools/` | `tools/minimax_h3/` | `pack_ltx25_fp8block.py`、`pack_ltx25_gemma4_fp8block.py`、`build_ltx25_prompt_cache.py`、`compile_ltx25_fp8_host.py`、`compile_ltx25_sol_vsa_host.py`、`compile_ltx25_gemma4_host.py`、`prepare_ltx25_stage2_small_cmm_pack.py`、`prepare_ltx_vae_cmm_pack.py`、`test_compile_dit_dense_29604.py`、`two_stage_15s_baseline.env`、`validate_two_stage_15s_gpu.py` |
| `MINIMAX_H3_BASELINE.md` | `sglang_axera/scripts/axera/MINIMAX_H3_BASELINE.md` | v16 基线实测数据、启动契约与验收记录 |

---

## 1. 需要下载的权重与离线准备

除完整准备 [`models/minimax_h3/README.md`](../minimax_h3/README.md#1-需要下载的权重) 中的 **Stage 1 权重与 CMM 直读包**外，两阶段方案还需准备以下 **Stage 1.5 / Stage 2 / Stage 3 权重**：

| 阶段 | 组件 | 权重文件 / 目录 | 用途与对应环境变量 |
|---|---|---|---|
| Stage 1.5 | H3 ×2 3D Latent Upscaler | `H3-upscaler/minimax_h3_latent_upscaler_3d_bf16.safetensors`（LBH-123-AI `LatentResizer3D`） | 将 H3 低清 24ch latent 空间 ×2 上采样（`H3_TWO_STAGE_UPSCALER`） |
| Stage 1.5 | H3-to-LTX Latent Adapter | `H3-to-LTX-Latent-Adapter/`（Sol-H3-Spark Conv3D 适配器目录，含 `config.json` 与权重） | 将 H3 latent 对齐并映射到 LTX-2.5 128ch latent 空间（`H3_TWO_STAGE_ADAPTER_DIR`） |
| Stage 2 | LTX-2.5 22B Base Transformer | `Lightricks/LTX-2.5-Pre-Trained`：`ltx-2.5-22b-dev-transformer-bf16.safetensors`（或 `ltx-2.5-22b-pt-bf16.safetensors`） | 与 Distilled LoRA 离线合并并量化打包为 128×128 FP8-block payload |
| Stage 2 | LTX-2.5 22B Distilled LoRA | `ltx-2.5-22b-distilled-lora-450-bf16.safetensors` | 以默认强度 `0.8` 合并进 LTX-2.5 22B 基础权重 |
| Stage 2 | Gemma-4 12B + Text Connector | `ltx-2.5-22b-gemma4-12b/` + `ltx-2.5-22b-pt-bf16.safetensors` | **仅在 GPU 主机离线运行一次**，生成 12 MiB 固定 Prompt Cache；板端**不需要**部署 Gemma-4 |
| Stage 3 | LTX-2.5 Video Conv VAE | LTX-2.5 Video VAE checkpoint（`.safetensors`） | Stage 1.5 高清首帧编码 + Stage 3 THWC Conv3D 分块视频解码（`H3_TWO_STAGE_LTX_VIDEO_VAE`） |
| Stage 1.5/3 | LTX-2.5 Audio VAE | LTX-2.5 Audio VAE checkpoint（`.safetensors`） | Stage 1.5 音频编码 + Stage 3 音频解码（`H3_TWO_STAGE_LTX_AUDIO_VAE`） |

### 1.1 离线打包 LTX-2.5 22B FP8-Block Payload

将 LTX-2.5 Base Transformer 与 Distilled LoRA 合并，量化打包为 Ping-Pong CMM 直读格式（生成 `meta.json`、`shared.pt`、`blocks/block0..47.pt`）：

```bash
source script/npu_dev
export TWO_STAGE_ROOT="$PWD/out/h3/two_stage_weights"

python tools/minimax_h3/pack_ltx25_fp8block.py \
  --base /path/to/ltx-2.5-22b-dev-transformer-bf16.safetensors \
  --lora /path/to/ltx-2.5-22b-distilled-lora-450-bf16.safetensors \
  --lora-strength 0.8 \
  --output-dir "$TWO_STAGE_ROOT/ltx25_dev_lora450_fp8block"
```

### 1.2 离线构建 Stage 2 Prompt Context Cache（12 MiB）

在 GPU 主机离线运行一次，板端通过 `H3_TWO_STAGE_PROMPT_CACHE` 直接加载：

```bash
python tools/minimax_h3/build_ltx25_prompt_cache.py \
  --gemma-dir /path/to/ltx-2.5-22b-gemma4-12b \
  --connector-ckpt /path/to/ltx-2.5-22b-pt-bf16.safetensors \
  --output "$TWO_STAGE_ROOT/ltx25_fixed_prompt_cache.pt"
```

可选：在 GPU 主机先用 `tools/validate_two_stage_15s_gpu.py --weights-root "$TWO_STAGE_ROOT"` 验证 Stage 1.5/2/3 权重与形状完整性。

---

## 2. 主机预编译

在 `npu-codebase` **`feat/h3-staging-2stage`** 根目录执行（若使用旧版 `axnn`，须先应用本目录 `patches/axnn_conv3d_runtime_weight.patch`）：

```bash
source script/npu_dev
export RUN_MODE=BRUN TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONPATH="$PWD/sgl-kernel-axera/python:$PWD/ax-kernels:$PWD/axnn:$PWD/torch_axera/third_party${PYTHONPATH:+:$PYTHONPATH}"
export CACHE="$PWD/out/h3/deploy/two_stage_cache"
mkdir -p "$CACHE"
```

### 2.1 Stage 1 预编译
按 [`models/minimax_h3/README.md`](../minimax_h3/README.md#2-主机预编译与-cmm-直读包构建) 与 [`models/minimax_h3_lowmem/README.md`](../minimax_h3_lowmem/README.md#2-主机预编译差异) 完成 Stage 1 的 TE（ViT / LLM / Refiner）、DiT（`--lora --stream-only`）、AdaLN、音视频 AIR 编码器与 `prepare_cmm_weights.py` 直读包（所有 `.compiled.axmodel` 输出到同一 `$CACHE` 目录）。

### 2.2 Stage 2 LTX-2.5 22B 内核预编译

```bash
# 1) 预编译 LTX-2.5 22B 全部 8 种 (OC, IC, has_bias) FP8-block 线性层内核
python tools/minimax_h3/compile_ltx25_fp8_host.py --cache "$CACHE"

# 2) 预编译 LTX-2.5 15s 768p Variance-Calibrated Sol/VSA 稀疏注意力内核
#    15s 几何：4 cores × 8 heads/core，num_blocks=363（覆盖 46368 video tokens），topk_k=64
python tools/minimax_h3/compile_ltx25_sol_vsa_host.py \
  --cache "$CACHE" --core-num 4 --local-heads 8 --num-blocks 363 --topk-k 64
```

> **提示**：开启 `H3_TWO_STAGE_LIJUN_KERNELS=1`、`H3_TWO_STAGE_LIJUN_CONV=1`、`H3_TWO_STAGE_LIJUN_VAE=1` 对应的 `ax_kernels/minimax_h3` 快速路径内核（Fused FP8 FFN、5.4s L0 Exact Dense、Head-Major 3-Launch Sol-Attn、THWC Conv3D Upscaler/Adapter/VAE），首次缺失缓存时可临时设置 `H3_ALLOW_BOARD_COMPILE=1` 在相同 `MINIMAX_H3_BRUN_CACHE` 中落盘编译产物，正式评测与部署切回 `H3_ALLOW_BOARD_COMPILE=0`。

---

## 3. 板端运行与验收

### 3.1 两阶段专属环境变量

| 环境变量 | 推荐值 / 路径 | 说明 |
|---|---|---|
| `SGLANG_AXERA_H3_STAGED` | `1` | 必须同时开启 `minimax_h3_lowmem` 双 CMM Arena 与 Ping-Pong 调度 |
| `SGLANG_AXERA_H3_TWO_STAGE` | `1` | 启用两阶段 Sol-H3-Spark 级联流水线 |
| `MINIMAX_H3_BRUN_CACHE` / `MINIMAX_H3_BRUN_CACHE2` | 预编译缓存目录 | 统一指向预编译好的两阶段缓存目录 |
| `H3_TWO_STAGE_UPSCALER` | `.../minimax_h3_latent_upscaler_3d_bf16.safetensors` | Stage 1.5 H3 ×2 Latent Upscaler 权重 |
| `H3_TWO_STAGE_ADAPTER_DIR` | `.../H3-to-LTX-Latent-Adapter` | Stage 1.5 H3-to-LTX Conv3D Adapter 目录 |
| `H3_TWO_STAGE_LTX_PAYLOAD` | `.../ltx25_dev_lora450_fp8block` | Stage 2 LTX-2.5 22B FP8-block Ping-Pong payload |
| `H3_TWO_STAGE_LTX_VIDEO_VAE` | `.../ltx25_video_vae.safetensors` | Stage 1.5 高清首帧编码 & Stage 3 Video VAE 解码 |
| `H3_TWO_STAGE_LTX_AUDIO_VAE` | `.../ltx25_audio_vae.safetensors` | Stage 1.5/3 Audio VAE 编解码 |
| `H3_TWO_STAGE_PROMPT_CACHE` | `.../ltx25_fixed_prompt_cache.pt` | Stage 2 离线 12 MiB Prompt AV Context Cache |
| `H3_TWO_STAGE_LIJUN_KERNELS` | `1` | 启用 `ax_kernels/minimax_h3/ltx_dit/` 快速路径（Fused FP8 FFN、L0 Dense、Head-Major Sol-Attn） |
| `H3_TWO_STAGE_LIJUN_CONV` | `1` | 启用 Stage 1.5 全 NPU THWC Conv3D Upscaler/Adapter 快速路径 |
| `H3_TWO_STAGE_LIJUN_VAE` | `1` | 启用 Stage 3 全 NPU THWC Conv3D Video VAE 解码快速路径 |
| `H3_FFMPEG_PRESET` | `ultrafast` | Stage 3 异步流式 H.264 编码预设 |
| `H3_ALLOW_BOARD_COMPILE` | `0` | 正式运行禁止板端编译 |

### 3.2 启动服务（严格遵循 v16 基线启动契约）

> **重要**：板端推理启动时**不要** `source script/npu_dev`（它会设置 `OMP_NUM_THREADS=1`，导致 CPU 侧退化 ~9%），并显式 `unset OMP_NUM_THREADS`。

```bash
set -e
source .venv/bin/activate
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export PYTHONPATH="$PWD/sglang_axera/python:$PWD/sgl-kernel-axera/python:$PWD/ax-kernels:$PWD/axnn:$PWD/torch_axera/third_party${PYTHONPATH:+:$PYTHONPATH}"

export DEP="$PWD/out/h3/deploy"
export BUNDLE="$DEP/release/FL2VA"
export PAYLOAD="$DEP/dit_fp8block_4step_bypass"
export TWO_STAGE_ROOT="$PWD/out/h3/two_stage_weights"

env -u OMP_NUM_THREADS \
  RUN_MODE=BRUN \
  H3_ALLOW_BOARD_COMPILE=0 \
  MINIMAX_H3_BRUN_CACHE="$DEP/two_stage_cache" \
  MINIMAX_H3_BRUN_CACHE2="$DEP/two_stage_cache" \
  SGLANG_AXERA_H3_STAGED=1 \
  SGLANG_AXERA_H3_TWO_STAGE=1 \
  H3_CMM_DIRECT=1 \
  H3_CMM_WEIGHT_DIR="$DEP/cmm-weights" \
  H3_ARENA_WEIGHT_GB=20.3 \
  H3_ARENA_ACT_GB=3.2 \
  SGLANG_AXERA_DIT_FP8BLOCK="$PAYLOAD" \
  SGLANG_AXERA_DIT_ATTN_CORE_NUM=4 \
  SGLANG_AXERA_DIT_FINAL_LAYER=1 \
  SGLANG_AXERA_DIT_EMBED_TEXT_CAP=4096 \
  SGLANG_AXERA_H3_TE=1 \
  SGLANG_AXERA_H3_TE_CKPT="$DEP/weights/te_pqs.safetensors" \
  SGLANG_AXERA_H3_REFINER=1 \
  SGLANG_AXERA_H3_SHARED_PT="$PAYLOAD/shared.pt" \
  SGLANG_AXERA_H3_VIDEO_VAE="$DEP/air/video-768x1344/axmodel/video_vae_encoder.axmodel" \
  SGLANG_AXERA_H3_AUDIO_VAE="$DEP/air/audio/axmodel/audio_vae_encoder.axmodel" \
  H3_TWO_STAGE_UPSCALER="$TWO_STAGE_ROOT/H3-upscaler/minimax_h3_latent_upscaler_3d_bf16.safetensors" \
  H3_TWO_STAGE_ADAPTER_DIR="$TWO_STAGE_ROOT/H3-to-LTX-Latent-Adapter" \
  H3_TWO_STAGE_LTX_PAYLOAD="$TWO_STAGE_ROOT/ltx25_dev_lora450_fp8block" \
  H3_TWO_STAGE_LTX_VIDEO_VAE="$TWO_STAGE_ROOT/ltx25_video_vae.safetensors" \
  H3_TWO_STAGE_LTX_AUDIO_VAE="$TWO_STAGE_ROOT/ltx25_audio_vae.safetensors" \
  H3_TWO_STAGE_PROMPT_CACHE="$TWO_STAGE_ROOT/ltx25_fixed_prompt_cache.pt" \
  H3_TWO_STAGE_LIJUN_KERNELS=1 \
  H3_TWO_STAGE_LIJUN_CONV=1 \
  H3_TWO_STAGE_LIJUN_VAE=1 \
  H3_FFMPEG_PRESET=ultrafast \
  H3_TIMELINE=1 \
  sglang serve --model-path "$BUNDLE" --host 127.0.0.1 --port 30010 --num-gpus 1 --dit-layerwise-offload false
```

### 3.3 请求与验收

待 `http://127.0.0.1:30010/health` 就绪后，发送 15 秒 768p（`duration_seconds: 15`, `seconds: 15`, `num_inference_steps: 4`）FL2VA 请求，下载 MP4 后使用 `ffprobe` 与 `ffmpeg -v error -i output.mp4 -f null -` 校验 361 帧 1344×768 24 fps H.264 视频流与 32 kHz 立体声 AAC 音频流完整可解。详细基线记录与排查项见 `MINIMAX_H3_BASELINE.md`。
