# MiniMax-H3 Low-Memory — Staging 模块加载/卸载与 Ping-Pong 方案

本目录提供 AX8860 低内存 SKU（如 OS 4 GiB / CMM 28 GiB）的核心显存/内存管理层：**Dual CMM Bump Arena + Form-B Ping-Pong 异步 SSD→CMM 权重流式加载 + 阶段化模块卸载 + Fast GC**（核心源码来自 `npu-codebase` `feat/h3-staging` `80413cfd`，并已同步至 `feat/h3-staging-2stage` `6b5201be`，可无缝服务单阶段与两阶段方案，见 `npu_base_commit.txt`）。

本模块**不是独立模型**，而是可叠加的**低内存运行时与内存调度层**，专门用于与以下两个方案模块搭配使用：
- **搭配 [`models/minimax_h3`](../minimax_h3/README.md)**：将单阶段 4 步 Dense DiT Attn 的 CMM 峰值从 ~57.5 GiB 压缩到 28 GiB CMM 以内，并支持 15 秒 768p。
- **搭配 [`models/minimax_h3_sol`](../minimax_h3_sol/README.md)**：让 Stage 1（H3 DiT）、Stage 1.5（Upscaler/Adapter）、Stage 2（LTX-2.5 22B 48 层 Ping-Pong）与 Stage 3（Conv3D VAE）共享同一双 CMM Arena，实现 15 秒 768p 两阶段全链路峰值 CMM **24.464 GiB**。

## 核心机制

1. **双 CMM Bump Arena（`sgl_kernel_axera/minimax_h3/arena.py`）**
   - AX8860 CMM 无内存紧缩机制，多 GiB 张量反复 `malloc/free` 会导致缓存分配器碎片滞留（实测释放 TE 后 16 GiB 中有 12 GiB 无法回收）。
   - 启动时一次性冻结两块连续 CMM Slab：`weight_arena`（默认 `20.3 GiB`）与 `act_arena`（默认 `3.2 GiB`），外加可选的 `persistent` 头部切片（跨阶段保存 latent 等小张量）。
   - 阶段内按栈式 bump 指针分配，阶段退出时调用 `reset_to(mark)`（以及两阶段场景的 `persistent_cursor()` / `reset_persistent_to()`）零碎片回收。
2. **Form-B 双槽 Ping-Pong 异步流式加载器（`sgl_kernel_axera/minimax_h3/pingpong.py`）**
   - 仅将各 Transformer 块的 Norm / Scale / LoRA 常驻 `weight_arena`，将体积庞大的 FP8 线性层权重（H3 每层 ~385 MiB，LTX-2.5 每层 ~370 MiB）通过 `weight_arena` 中划分出的两个固定槽位交替加载。
   - 后台 I/O 线程调用 `FileWeightGroup.read_into(..., sync_stream=False)` 向空闲槽位异步直读 SSD→CMM，与当前槽位的 NPU 计算完全重叠，消除缓存分配器抖动且几乎隐藏全部磁盘读延迟。
   - 统一支持多级属性路径（如 `attn1.to_q`）与多 dtype 视图，因此同一 `DitPingPongStreamer` 同时驱动 Stage 1 的 H3（50 层）与 Stage 2 的 LTX-2.5（48 层）。
3. **模块化阶段加载/卸载、Fast GC 与 CMM I/O 加速**
   - Qwen3-VL TE（LLM + ViT）编码完成后整体卸载并回卷 Arena；ViT 增加 `restage(prepared)` 以支持下一次请求重新挂载。
   - Audio/Video VAE 编解码器按需加载并在阶段结束后卸载（`H3_STAGED_AUDIO_AIR=lazy`）。
   - `gc_utils.py`（`H3_FAST_GC=1`）通过冻结常驻 Python 对象 + gen-0 回收 + `malloc_trim(0)` 消除阶段切换时 ~2.6s 的 GC 停顿。
   - 原本以补丁形式维护的 5 个低内存钩子文件（ViT `runner.py`、`cmm_weights.py`、`kernels.py`、`te_refiner.py`、`compile_dit_fp8block_host.py`）已直接合入 [`models/minimax_h3`](../minimax_h3/README.md) 并同步至 `6b5201be`（含 O_DIRECT/NEON STNP `_fast_cmm_io.c`、`register_arena_slabs`、`pingpong_io_threads` 与 `--dense-29604-only`）。

## 目录结构

| 路径 | 对应 `npu-codebase` 路径 | 职责 |
|---|---|---|
| `sgl_kernel_axera/minimax_h3/arena.py` | `sgl-kernel-axera/python/sgl_kernel_axera/minimax_h3/arena.py` | Dual CMM Bump Arena（支持单阶段与两阶段 `persistent_cursor` / `h3_two_stage` 以及 `register_arena_slabs` 预映射） |
| `sgl_kernel_axera/minimax_h3/pingpong.py` | `sgl-kernel-axera/python/sgl_kernel_axera/minimax_h3/pingpong.py` | Form-B 双槽 Ping-Pong 异步 SSD→CMM 流式加载器（兼容 H3 50 层与 LTX-2.5 48 层，支持多线程 CMM I/O） |
| `sgl_kernel_axera/minimax_h3/gc_utils.py` | `sgl-kernel-axera/python/sgl_kernel_axera/minimax_h3/gc_utils.py` | Fast GC 辅助工具（`H3_FAST_GC=1` 冻结常驻对象并调用 `malloc_trim(0)`） |
| `tests/` | `sgl-kernel-axera/tests/` | `test_minimax_h3_arena.py`、`test_minimax_h3_pingpong.py`、`test_minimax_h3_te_staged_arena.py`、`test_minimax_h3_cmm_weights.py` 单元测试 |
| `tools/validate_te_text_only_board.py` | `tools/minimax_h3/validate_te_text_only_board.py` | 板端纯文本（无首帧）TE 阶段独立验证脚本 |

---

## 关键环境变量一览

| 环境变量 | 默认值 / 推荐值 | 说明 |
|---|---|---|
| `SGLANG_AXERA_H3_STAGED` | `1` | 开启低内存阶段化生命周期（Dual CMM Arena + Ping-Pong DiT + 模块加载/卸载） |
| `H3_CMM_DIRECT` | `1` | **强制要求**：Staged 模式必须启用 CMM 直读，配合 `H3_CMM_WEIGHT_DIR` 指向 `prepare_cmm_weights.py` 输出目录 |
| `H3_ARENA_WEIGHT_GB` | `20.3` | `weight_arena` 预留 CMM 容量（GiB），可按板卡可用 CMM 微调 |
| `H3_ARENA_ACT_GB` | `3.2` | `act_arena` 预留 CMM 容量（GiB） |
| `H3_ARENA_PERSIST_MB` | `0`（自动） | 常驻头部保留大小（MiB），用于跨阶段保留条件/latent |
| `H3_STAGED_AUDIO_AIR` | `lazy` | 音频 AIR 编码器策略：`lazy` 按需加载卸载；`preload` 启动常驻 |
| `SGLANG_AXERA_DIT_KV_CHUNKS` | `100`（5s）/ `227`（15s） | 须与主机预编译 `compile_dit_fp8block_host.py --kv-chunks` 保持一致 |
| `SGLANG_AXERA_DIT_HOST_EMBED` | `0`（或 `1`） | 设为 `1` 将 DiT embedding 放 Host 执行以进一步节省 CMM |

---

## 搭配方式一：与 `models/minimax_h3` 搭配（单阶段 5s / 15s 低内存）

用于在 CMM ≤ 28 GiB 的 AX8860 板卡上运行单阶段 4 步 MiniMax-H3（支持 5 秒与 15 秒 768p）。

### 1. 代码与权重准备
- 使用 `npu-codebase` **`feat/h3-staging`** / **`feat/h3-staging-2stage`** 分支（或在 `models/minimax_h3` 基础上直接合入本目录的 `arena.py`、`pingpong.py`、`gc_utils.py`；低内存接入钩子已内置于 `models/minimax_h3`）。
- 权重下载与打包完全复用 [`models/minimax_h3/README.md`](../minimax_h3/README.md#1-需要下载的权重)，**必须**运行 `prepare_cmm_weights.py` 生成 `$DEP/cmm-weights`（`READY=2`），因为 `SGLANG_AXERA_H3_STAGED=1` 不支持回退到主机中转加载。

### 2. 主机预编译差异
TE（ViT / LLM / Refiner）、AdaLN、Audio VAE 与双路 AIR 编码器的预编译与 `models/minimax_h3` 完全一致；DiT 与 Sol VAE 改为流式编译：

```bash
# DiT FP8-block + LoRA（跳过 monolithic block，仅编译流式内核）
# 5 秒 768p（默认 kv_chunks=100）：
python tools/minimax_h3/compile_dit_fp8block_host.py --cache "$CACHE" --lora --stream-only
# 15 秒 768p（kv_chunks=227，覆盖 ~116k tokens）：
python tools/minimax_h3/compile_dit_fp8block_host.py --cache "$CACHE" --lora --stream-only --kv-chunks 227

# Sol 视频 VAE 解码器（按目标时长编译对应 latent 尺寸 [T, H, W]）
# 5s: --shape 37 48 84；15s: --shape 107 48 84
python tools/minimax_h3/compile_sol_vae_host.py --cache "$CACHE" --weights "$SOL" \
  --weight-dtype mxfp8 --shape 37 48 84
```

### 3. 板端运行命令
在 `models/minimax_h3` 启动环境变量的基础上，追加低内存 Staged 开关即可：

```bash
# （基础路径与模型环境变量同 models/minimax_h3/README.md 第 3 节）
export SGLANG_AXERA_H3_STAGED=1
export H3_CMM_DIRECT=1 H3_CMM_WEIGHT_DIR="$DEP/cmm-weights"
export H3_ARENA_WEIGHT_GB=20.3 H3_ARENA_ACT_GB=3.2
export H3_STAGED_AUDIO_AIR=lazy
export SGLANG_AXERA_DIT_KV_CHUNKS=100   # 15s 改为 227

sglang serve --model-path "$BUNDLE" --host 127.0.0.1 --port 30010 --num-gpus 1 --dit-layerwise-offload false
```

发送请求与 `ffprobe` 验收方式与 `models/minimax_h3` 完全相同（15 秒请求将 `duration_seconds` / `seconds` 设为 `15`）。纯文本 TE 阶段可用 `tools/validate_te_text_only_board.py` 单独回归验证。

---

## 搭配方式二：与 `models/minimax_h3_sol` 搭配（两阶段 15s 低内存）

两阶段 Sol-H3-Spark 方案（Stage 1 H3 + Stage 1.5 Upscaler/Adapter + Stage 2 LTX-2.5 22B + Stage 3 Conv3D VAE）**强制依赖**本模块实现全链路低内存调度，四阶段在同一个 `weight_arena` / `act_arena` 上严格顺序执行：

```text
Stage 1 (H3 TE → H3 DiT 50层 Ping-Pong)
   └─ reset weight/act arena，保留 Stage 1 latent 于 persistent head
Stage 1.5 (H3×2 Upscaler → H3-to-LTX Adapter → LTX AudioVAE Enc + HR 首帧)
   └─ reset weight/act arena，保留 LTX latent + 12 MiB Prompt Cache 于 persistent head
Stage 2 (LTX-2.5 22B 48层 Ping-Pong，2×~370 MiB 槽位，3 步 Sol/VSA 精修)
   └─ reset weight/act arena，保留精修后 AV latent
Stage 3 (LTX-2.5 THWC Conv3D 分块解码 + 异步流式 H.264/AAC MP4 封装)
   └─ reset_persistent_to(cursor) 释放全部跨阶段缓冲
```

### 1. 代码与权重准备
- 使用 `npu-codebase` **`feat/h3-staging-2stage`** 分支（集合了 `minimax_h3` + `minimax_h3_lowmem` + `minimax_h3_sol`）。
- 准备 Stage 1 权重与 CMM 直读包（同 `minimax_h3`），再按 [`models/minimax_h3_sol/README.md`](../minimax_h3_sol/README.md#1-需要下载的权重与离线准备) 准备 Stage 1.5/2/3 权重，并用 `pack_ltx25_fp8block.py` 将 LTX-2.5 22B 打包为 Ping-Pong CMM 直读格式（`blocks/block0..47.pt`）。

### 2. 板端组合启动要点
同时开启 `SGLANG_AXERA_H3_STAGED=1` 与 `SGLANG_AXERA_H3_TWO_STAGE=1`，并指定 Stage 1.5/2/3 权重路径与快速路径开关（完整启动命令与 v16 基线契约见 [`models/minimax_h3_sol/README.md`](../minimax_h3_sol/README.md#3-板端运行与验收)）：

```bash
# 注意：板端推理启动时不要 source script/npu_dev，并显式 unset OMP_NUM_THREADS
env -u OMP_NUM_THREADS \
  SGLANG_AXERA_H3_STAGED=1 \
  SGLANG_AXERA_H3_TWO_STAGE=1 \
  H3_CMM_DIRECT=1 \
  H3_CMM_WEIGHT_DIR="$DEP/cmm-weights" \
  H3_ARENA_WEIGHT_GB=20.3 \
  H3_ARENA_ACT_GB=3.2 \
  H3_TWO_STAGE_UPSCALER="$TWO_STAGE_ROOT/H3-upscaler/minimax_h3_latent_upscaler_3d_bf16.safetensors" \
  H3_TWO_STAGE_ADAPTER_DIR="$TWO_STAGE_ROOT/H3-to-LTX-Latent-Adapter" \
  H3_TWO_STAGE_LTX_PAYLOAD="$TWO_STAGE_ROOT/ltx25_dev_lora450_fp8block" \
  H3_TWO_STAGE_LTX_VIDEO_VAE="$TWO_STAGE_ROOT/ltx25_video_vae.safetensors" \
  H3_TWO_STAGE_LTX_AUDIO_VAE="$TWO_STAGE_ROOT/ltx25_audio_vae.safetensors" \
  H3_TWO_STAGE_PROMPT_CACHE="$TWO_STAGE_ROOT/ltx25_fixed_prompt_cache.pt" \
  H3_TWO_STAGE_LIJUN_KERNELS=1 \
  H3_TWO_STAGE_LIJUN_CONV=1 \
  H3_TWO_STAGE_LIJUN_VAE=1 \
  H3_ALLOW_BOARD_COMPILE=0 \
  sglang serve --model-path "$BUNDLE" --host 127.0.0.1 --port 30010 --num-gpus 1 --dit-layerwise-offload false
```

在此组合下，15 秒 1344×768 全链路实测 CMM 采样峰值为 **24.464 GiB**、服务进程树 RSS 采样峰值为 **5.589 GiB**（详见 `../minimax_h3_sol/MINIMAX_H3_BASELINE.md`）。
