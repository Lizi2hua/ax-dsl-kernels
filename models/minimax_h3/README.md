# MiniMax-H3 — 单阶段 4 步 Dense DiT Attn 方案

本目录提供 AX8860（4 核）上 **MiniMax-H3 单阶段 4 步 Turbo LoRA + Dense Stream DiT Attention** 端到端音视频生成（FL2VA / T2VA）的完整 NPU AXDSL 内核、AIR 编码器构建脚本、权重打包与主机预编译工具（源码基线：`npu-codebase` `feat/h3-e2e`，commit `007b9132`，见 `npu_base_commit.txt`）。

### 与另外两个核心模块的组合关系

MiniMax-H3 在本仓库按三个正交核心模块组织，无重复代码：

| 模块 | 核心职责 | 组合方式 |
|---|---|---|
| **`models/minimax_h3`（本目录）** | 单阶段 4 步 Dense DiT Attn 基础全链路内核（TE/ViT/Refiner、FP8-block+LoRA DiT、Sol Video VAE、BigVGAN Audio VAE、AIR 编码器） | 独立运行（DiT 常驻 CMM，5s 768p 峰值 CMM 57.5 GiB），也是低内存与两阶段方案的 **Stage 1 基础内核** |
| [`models/minimax_h3_lowmem`](../minimax_h3_lowmem/README.md) | Staging 模块按阶段加载/卸载 + Dual CMM Arena + Ping-Pong 异步流式加载 | 叠加在本目录之上实现低内存 SKU（28 GiB CMM）部署与 15s 支持；亦可与 `minimax_h3_sol` 组合 |
| [`models/minimax_h3_sol`](../minimax_h3_sol/README.md) | 两阶段 Sol-H3-Spark 级联内核（Stage 1.5 Upscaler/Adapter + Stage 2 LTX-2.5 22B Sol/VSA + Stage 3 Conv3D VAE） | 以本目录作为 Stage 1，搭配 `minimax_h3_lowmem` 运行 15s 768p 两阶段高清生成 |

### 实测板端资源占用（常驻模式，5 秒 1344×768）

以**单张首帧、1344×768、5 秒、4 步 Turbo LoRA**、DiT 权重常驻 CMM 为例：
- **Host（Linux `MemTotal - MemAvailable`）**：峰值 **4.40 GiB**（整板 27.40 GiB）
- **CMM**：峰值 **57.50 GiB**（整板 100 GiB）

> 如需在 28 GiB CMM 低内存板卡运行或支持 15 秒生成，请搭配 [`models/minimax_h3_lowmem`](../minimax_h3_lowmem/README.md)。

## 目录结构

| 路径 | 对应 `npu-codebase` 路径 | 职责 |
|---|---|---|
| `ax_kernels/minimax_h3_audio_vae/` | `ax-kernels/ax_kernels/minimax_h3_audio_vae/` | BigVGAN 音频 VAE 解码器（BF16）AXDSL 内核与测试 |
| `ax_kernels/minimax_h3_sol_vae/` | `ax-kernels/ax_kernels/minimax_h3_sol_vae/` | Sol 视频 VAE 解码器（MXFP8）ViT 窗口注意力/FFN AXDSL 内核与测试 |
| `ax_kernels/minimax_h3_te/` | `ax-kernels/ax_kernels/minimax_h3_te/` | Qwen3-VL 视觉塔（ViT）AXDSL 内核与运行器 |
| `axnn_dsl_kernels/minimax_h3_video_vae_enc/` | `axnn/axnn/dsl/kernels/minimax_h3_video_vae_enc/` | 视频 VAE 编码器（Multi-Frame）AXDSL 内核 |
| `sgl_kernel_axera/minimax_h3/` | `sgl-kernel-axera/python/sgl_kernel_axera/minimax_h3/` | DiT FP8-block + LoRA bypass、Dense Attention Stream（含 M=512 SHOCM QKV 与低清 `lowres_attention.py` `attention_29604`）、Embedding、Final Layer、TE Refiner、LLM Residual、CMM 直读加载器与 `_fast_cmm_io.c`（O_DIRECT + NEON STNP 加速扩展；打包时需在 `sgl-kernel-axera/pyproject.toml` 配置 `"sgl_kernel_axera.minimax_h3" = ["_fast_cmm_io.c"]`） |
| `tools/` | `tools/minimax_h3/` | 权重打包、AWQ PQS 折叠、AdaLN 预计算、CMM 直读包构建、全套主机预编译脚本、音视频 AIR 编码器脚本（`tools/air/`）与原始板端指南（`BOARD_INFERENCE.md`、`CMM_WEIGHTS.md`） |

---

## 1. 需要下载的权重

在具备 AXERA 开发环境与 Hugging Face CLI（`hf`）的开发主机上执行（以下示例均在 `npu-codebase` `feat/h3-e2e` 根目录执行）：

| 组件 | 来源与文件 | 用途 |
|---|---|---|
| 流水线配置与音频编码器 | HF `MiniMaxAI/MiniMax-H3`：`FL2VA/*`（含 `model_index.json`、`audio_vae/model.safetensors` 等） | 提供流水线配置、tokenizer、processor 及音频 AIR 编译源（保留完整目录结构，无需下载 `Ref2VA`） |
| DiT 基础权重 | HF `Comfy-Org/MiniMax-H3`：`diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors` | 打包 FP8-block 主干权重与 `shared.pt` |
| 4 步 Turbo LoRA | 同上：`loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | 与 DiT 成对打包为 bypass payload，服务端**不要**再传 `--lora-path` |
| Qwen3-VL 文本/视觉编码器 | 同上：`text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 含 50 层 NVFP4-AWQ LLM 与 BF16 ViT；需经 `requant_te_nvfp4_pqs.py` 折叠 `pre_quant_scale` |
| 视频关键帧编码器 | 同上：`vae/minimax_h3_video_vae_fp16.safetensors` | 视频 AIR 编码器编译源（含 latent 统计元数据） |
| 音频解码器（BigVGAN） | 同上：`vae/minimax_h3_audio_vae_fp32.safetensors` | BigVGAN BF16 解码器权重源（已合并 weight norm） |
| Sol 视频解码器 | **项目内部交付件** `minimax_h3_sol_vae_mxfp8.safetensors`（SHA-256: `766e7d46b374c371725146b550004fe0e1ceb35b660d8cb8b5db962988448dcf`） | 对应 `tools/decoders_manifest.json` 中 `video_vae_decoder_sol.artifact_mxfp8`，公开 Comfy FP16 版不可替代 |

### 下载与离线权重打包

```bash
source script/npu_dev
export H3="$PWD/out/h3" T=tools/minimax_h3
export DEP="$H3/deploy" SRC="$H3/sources/comfy"
export BUNDLE="$DEP/release/FL2VA" CACHE="$DEP/cache" AIR="$DEP/air"
export PAYLOAD="$DEP/dit_fp8block_4step_bypass"
mkdir -p "$SRC" "$CACHE" "$AIR" "$DEP/weights"

# 1) 下载公开权重
hf download MiniMaxAI/MiniMax-H3 --include 'FL2VA/*' --local-dir "$DEP/release"
hf download Comfy-Org/MiniMax-H3 --local-dir "$SRC" \
  diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors \
  loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors

# 2) 将内部交付件 minimax_h3_sol_vae_mxfp8.safetensors 放入 $DEP/weights/ 并校验
set -e
export SOL="$DEP/weights/minimax_h3_sol_vae_mxfp8.safetensors"
printf '%s  %s\n' 766e7d46b374c371725146b550004fe0e1ceb35b660d8cb8b5db962988448dcf "$SOL" | sha256sum -c -
test -s "$BUNDLE/model_index.json" && test -s "$BUNDLE/audio_vae/model.safetensors"

# 3) 打包 DiT FP8-block + 4 步 LoRA bypass payload（生成 meta.json、shared.pt、blocks/block0..49.pt）
export H3_PACK_CKPT="$SRC/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
export H3_PACK_LORA="$SRC/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
export H3_PACK_OUT="$PAYLOAD"
python "$T/pack_dit_fp8block_4step_bypass.py"

# 4) 折叠 TE AWQ pre_quant_scale（原位改写，务必操作副本）
cp --reflink=auto "$SRC/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" "$DEP/weights/te.tmp"
python "$T/requant_te_nvfp4_pqs.py" --ckpt "$DEP/weights/te.tmp"
mv "$DEP/weights/te.tmp" "$DEP/weights/te_pqs.safetensors"
cp --reflink=auto "$SRC/vae/minimax_h3_audio_vae_fp32.safetensors" "$DEP/weights/"
```

---

## 2. 主机预编译与 CMM 直读包构建

主机和板端必须使用相同版本的代码及兼容的 AXERA 工具链。以下三步均在开发主机执行：

### 2.1 预编译 DSL 内核与预计算 AdaLN 调度表

```bash
export RUN_MODE=BRUN TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TE_SYNTH_CKPT="$H3/te_llm_synth_layer0.safetensors"
export PYTHONPATH="$PWD/sgl-kernel-axera/python:$PWD/ax-kernels:$PWD/axnn:$PWD/torch_axera/third_party${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_AXERA_DIT_EMBED_TEXT_CAP=4096

# Qwen3-VL 视觉塔 + 语言模型（8192 上下文，256 行分块 prefill）+ Refiner（上限 2560 tokens）
python "$T/compile_qwen_vit_host.py" "$CACHE"
python "$T/compile_te_llm_host.py" "$CACHE" --max-seq-len 8192
python "$T/compile_te_refiner_host.py" "$CACHE" "$PAYLOAD/shared.pt" --max-tokens 2560
python "$T/compile_te_refiner_host.py" "$CACHE" "$PAYLOAD/shared.pt" --max-tokens 2560 --audit-only

# DiT FP8-block + LoRA + Dense Stream（固定 512 行分块，每段默认上限 100×512=51200 行）
python "$T/compile_dit_fp8block_host.py" --cache "$CACHE" --lora --stream

# 预计算 4 步固定调度 AdaLN 表到 $PAYLOAD/adaln-5s/
python "$T/prepare_dit_adaln.py" --payload "$PAYLOAD" --steps 4 --video-shift 12 --audio-shift 3
test "$(cat "$PAYLOAD/adaln-5s/READY")" = 2

# Sol 视频 VAE 解码器（5s 768p latent 尺寸 [37, 48, 84]）与 BigVGAN 音频 VAE 解码器
python "$T/compile_sol_vae_host.py" --cache "$CACHE" --weights "$SOL" \
  --weight-dtype mxfp8 --shape 37 48 84
python "$T/compile_audio_vae_host.py" --cache "$CACHE" \
  --checkpoint "$DEP/weights/minimax_h3_audio_vae_fp32.safetensors" \
  --weight-dtype bf16 --steps 200 400 600
```

### 2.2 编译音视频 AIR 编码器

```bash
mkdir -p "$H3/air-input/audio_vae"
ln -sfn "$BUNDLE/audio_vae/config.json" "$H3/air-input/audio_vae/config.json"
ln -sfn "$BUNDLE/audio_vae/model.safetensors" "$H3/air-input/audio_vae/diffusion_pytorch_model.safetensors"
ffmpeg -nostdin -hide_banner -loglevel error -y -f lavfi \
  -i 'anullsrc=r=32000:cl=stereo' -t 5 -c:a pcm_s16le "$H3/air-input/stereo-5s.wav"

python "$T/air/audio_vae_encoder_build.py" --model-dir "$H3/air-input" \
  --audio "$H3/air-input/stereo-5s.wav" --out "$AIR/audio" --compile

python "$T/air/video_vae_encoder_build.py" \
  --checkpoint "$SRC/vae/minimax_h3_video_vae_fp16.safetensors" \
  --height 768 --width 1344 --out "$AIR/video-768x1344" --compile
```

### 2.3 生成本地 CMM 直读权重包并同步到目标板

```bash
python "$T/prepare_cmm_weights.py" \
  --te-ckpt "$DEP/weights/te_pqs.safetensors" \
  --dit-payload "$PAYLOAD" \
  --sol-ckpt "$SOL" --sol-dtype mxfp8 \
  --audio-ckpt "$DEP/weights/minimax_h3_audio_vae_fp32.safetensors" --audio-dtype bf16 \
  --out "$DEP/cmm-weights"
test "$(cat "$DEP/cmm-weights/READY")" = 2

# 同步 $DEP 目录到目标板（例如 /data/h3/deploy），然后链接到板端仓库的 out/h3/deploy
```

---

## 3. 板端运行与验收

在目标 AX8860 板卡的 `npu-codebase` 根目录执行：

```bash
set -e
source .venv/bin/activate
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export PYTHONPATH="$PWD/sglang_axera/python:$PWD/sgl-kernel-axera/python:$PWD/ax-kernels:$PWD/axnn:$PWD/torch_axera/third_party${PYTHONPATH:+:$PYTHONPATH}"
export DEP="$PWD/out/h3/deploy" BUNDLE="$PWD/out/h3/deploy/release/FL2VA"
export PAYLOAD="$DEP/dit_fp8block_4step_bypass"

export RUN_MODE=BRUN H3_ALLOW_BOARD_COMPILE=0
export MINIMAX_H3_BRUN_CACHE="$DEP/cache"
export SGLANG_AXERA_DIT_FP8BLOCK="$PAYLOAD"
export SGLANG_AXERA_DIT_ATTN_CORE_NUM=4 SGLANG_AXERA_DIT_FINAL_LAYER=1
export SGLANG_AXERA_DIT_EMBED_TEXT_CAP=4096
export SGLANG_AXERA_H3_TE=1 SGLANG_AXERA_H3_TE_CKPT="$DEP/weights/te_pqs.safetensors"
export SGLANG_AXERA_H3_REFINER=1 SGLANG_AXERA_H3_SHARED_PT="$PAYLOAD/shared.pt"
export SGLANG_AXERA_H3_VIDEO_VAE="$DEP/air/video-768x1344/axmodel/video_vae_encoder.axmodel"
export SGLANG_AXERA_H3_AUDIO_VAE="$DEP/air/audio/axmodel/audio_vae_encoder.axmodel"
export SGLANG_AXERA_H3_VIDEO_DECODER="$DEP/weights/minimax_h3_sol_vae_mxfp8.safetensors"
export SGLANG_AXERA_H3_VIDEO_DECODER_DTYPE=mxfp8
export SGLANG_AXERA_H3_AUDIO_DECODER="$DEP/weights/minimax_h3_audio_vae_fp32.safetensors"
export SGLANG_AXERA_H3_AUDIO_DECODER_DTYPE=bf16
export H3_CMM_DIRECT=1 H3_CMM_WEIGHT_DIR="$DEP/cmm-weights"

sglang serve --model-path "$BUNDLE" --host 127.0.0.1 --port 30010 --num-gpus 1 --dit-layerwise-offload false
```

### 发送 FL2VA 请求并验收

待 `http://127.0.0.1:30010/health` 返回正常后，在另一终端发起 4 步 5 秒首帧生成请求并校验输出音视频流：

```bash
set -e
IMG_URL="data:image/png;base64,$(base64 -w0 /path/to/first_frame.png)"
API=http://127.0.0.1:30010/v1/videos

JOB=$(jq -n --arg url "$IMG_URL" \
  '{prompt:"a cinematic shot of waves crashing at sunset",
    input_reference:$url,
    frame_index:[0],
    target:{short_edge:768,aspect_ratio:"16:9",duration_seconds:5},
    seconds:5,num_inference_steps:4,guidance_scale:1.0,seed:0}' \
  | curl -fsS -H 'Content-Type: application/json' --data-binary @- "$API" | jq -er '.id')

while :; do
  RESULT=$(curl -fsS "$API/$JOB")
  case $(jq -er '.status' <<<"$RESULT") in
    completed) break ;;
    failed|cancelled|canceled) printf '%s\n' "$RESULT" >&2; exit 1 ;;
  esac
  sleep 5
done

curl -fSL "$API/$JOB/content" -o "out/h3/$JOB.mp4"
ffprobe -v error -show_entries stream=codec_type,codec_name,width,height,sample_rate -of compact "out/h3/$JOB.mp4"
```

更多细节（精度对照、缓存零重编译审计等）见本目录 `tools/BOARD_INFERENCE.md` 与 `tools/CMM_WEIGHTS.md`。
