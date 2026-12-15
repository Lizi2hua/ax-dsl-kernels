#!/usr/bin/env python3
"""Host-precompile the axera fp8block DiT kernels for board replay.

Covers the three kernels the serving fp8block chain launches
(``minimax_h3_embedding_kernel``, ``minimax_h3_dit_block_kernel``,
``minimax_h3_final_layer_kernel``) with CPU fixtures shaped to the serving
fl2va 768p/5s packed layout (kf 1008 + audio 414 + video 37296 rows,
hidden 5376, FFN 14336, 4 cores, dense attention). The embedding entries
compile against a text-cap-sized working buffer so one pair serves every
request text length (see ``_embed_seq_cap``); the dense block/final entries
keep the campaign's fixed 40653-row shape (serving replays the
length-independent ``--stream`` set instead). Launches are patched to
compile-on-miss (the BRUN launch path needs AXCL even for cache keys)
exactly like the TE/dense precompile drivers.

``--lora`` additionally records the turbo-LoRA bypass variant of the block
kernel (bf16 A/B adapter fixtures at the payload's real ranks: qkv 384,
out/fc1/fc2 128) consumed by the ``dit_fp8block_4step_bypass`` payload; the
default arm keeps the plain graph for merged payloads.

For the two-stage 672x384 first pass, use --dense-29604-only to prepare
its two additional cache entries. Match MINIMAX_H3_MXFP8_IC_TILE to the
board (512 on the B profile) and enable MINIMAX_H3_DENSE_29604=1 at serving.
The standard dense-stream cache supplies QKV and other packed lengths.

Usage (repo root, after ``source script/npu_dev``):

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \\
    PYTHONPATH=<repo>/axnn:<repo>/sgl-kernel-axera/python \\
    python tools/minimax_h3/compile_dit_fp8block_host.py --cache out/dit_fp8block_cache [--lora]
"""
import argparse
import os
import sys
from pathlib import Path

import torch

HIDDEN = 5376
HEAD_DIM = 128
HEADS = 56
INNER = HEADS * HEAD_DIM
FFN = 14336
ROPE_WIDTH = 96
CORE_NUM = 4
TEXT_LEN = 1935
KF_ROWS = 1008
AUD_ROWS = 414
VID_ROWS = 37296
SEQ = TEXT_LEN + KF_ROWS + AUD_ROWS + VID_ROWS
FP8 = torch.float8_e4m3fn
LORA_RANKS = {"qkv": 384, "out": 128, "fc1": 128, "fc2": 128}


def _embed_seq_cap(media_rows: int, audio_rows: int) -> int:
    """Packed working rows for the embedding entries.

    Text cap (plus the dummy-audio throwaway span) over the media layout, so
    the working shape — part of the cache key — stays independent of the
    request text length. Must match _axera_embed_seq_cap in
    sglang_axera/.../runtime/models/dits/minimax_h3.py.
    """
    text_cap = int(os.environ.get("SGLANG_AXERA_DIT_EMBED_TEXT_CAP", "4096"))
    return (media_rows + audio_rows + text_cap + 63) // 64 * 64


def _compile_on_miss_patch():
    """KernelBuilder.__call__ -> axcl-free compile(), fronted by a cache check."""
    import axnn.dsl as _ax
    from axnn.dsl import ctx
    from axnn.dsl.builder_ import KernelBuilder
    from axnn.dsl.cache import resolve_external_vars

    torch.Tensor.memory_type = property(lambda self: _ax.MemoryType.DDR)

    # A compile-only host has no AXCL: launching (ax.init_session) needs a
    # device, compiling does not. Stub the session guard the run wrappers
    # call so builders only ever take the cache-check/compile path.
    from sgl_kernel_axera.minimax_h3 import kernels as _kernels

    _kernels.ensure_brun_session = lambda: None

    def _compile_on_miss(self, *args, **kwargs):
        self._initialize_cache_metadata()
        self._enable_cross_block_idma_prefetch = os.environb.get(b"ENABLE_CROSS_BLOCK_IDMA_PREFETCH", b"1") == b"1"
        self._cache_key, _ = self._cache_key_generator.gen_cache_key(
            args,
            kwargs,
            *self._launch,
            ctx.configured_chip_num,
            ctx.configured_chip_id,
            self._enable_cross_block_idma_prefetch,
            self._use_mlir,
            resolve_external_vars(self._cache_external_refs) if self._cache_external_refs else None,
        )
        cache_file = self._cache_file_path(self._cache_key)
        if cache_file.is_file():
            return cache_file
        return self.compile(*args, **kwargs)

    KernelBuilder.__call__ = _compile_on_miss


def _block_fixtures():
    """fp8block weight fixtures with the payload's exact layouts."""
    bf = dict(dtype=torch.bfloat16)
    return dict(
        qkv_codes=torch.zeros(3 * INNER, HIDDEN, dtype=torch.uint8),
        qkv_scale=torch.ones(3 * INNER, HIDDEN // 128, **bf),
        out_codes=torch.zeros(HIDDEN, INNER, dtype=torch.uint8),
        out_scale=torch.ones(HIDDEN, INNER // 128, **bf),
        fc1_codes=torch.zeros(2 * FFN, HIDDEN, dtype=torch.uint8),
        fc1_scale=torch.ones(2 * FFN // 128, HIDDEN // 128, **bf),
        fc2_codes=torch.zeros(HIDDEN, FFN, dtype=torch.uint8),
        fc2_scale=torch.ones(HIDDEN // 128, FFN // 128, **bf),
    )


def _lora_fixtures():
    """bf16 (A, B) adapter fixtures at the turbo LoRA's real ranks."""
    bf = dict(dtype=torch.bfloat16)
    return dict(
        qkv=(
            torch.zeros(LORA_RANKS["qkv"], HIDDEN, **bf),
            torch.zeros(3 * INNER, LORA_RANKS["qkv"], **bf),
        ),
        out=(
            torch.zeros(LORA_RANKS["out"], INNER, **bf),
            torch.zeros(HIDDEN, LORA_RANKS["out"], **bf),
        ),
        fc1=(
            torch.zeros(LORA_RANKS["fc1"], HIDDEN, **bf),
            torch.zeros(2 * FFN, LORA_RANKS["fc1"], **bf),
        ),
        fc2=(
            torch.zeros(LORA_RANKS["fc2"], FFN, **bf),
            torch.zeros(HIDDEN, LORA_RANKS["fc2"], **bf),
        ),
    )


def _compile_stream_entries(cache_root, t, m, fx, lora_fx, *, kv_chunks=None, dense_29604_only=False):
    """Record the fixed-512 dense-stream kernel set (plain and lora variants).

    The three stream builders take only fixed shapes -- the request length
    lives in host-side launch planning and runtime control rows -- so these
    entries serve every packed length up to ``kv_chunks * 512`` tokens per
    segment. Fixtures mirror the serving launch ABI at the real geometry
    (4 cores, 14 workspace heads, K/V capacity ``kv_chunks * 512`` rows,
    adaln plan rows m*3).
    """
    from sgl_kernel_axera.minimax_h3.kernels import (
        MAX_KV_CHUNKS,
        minimax_h3_dit_stream_adaln_kernel,
        minimax_h3_dit_stream_attention_kernel,
        minimax_h3_dit_stream_mlp_kernel,
        minimax_h3_dit_stream_qkv_kernel,
        minimax_h3_final_layer_stream_kernel,
    )

    for builder in (
        minimax_h3_dit_stream_adaln_kernel,
        minimax_h3_dit_stream_qkv_kernel,
        minimax_h3_dit_stream_attention_kernel,
        minimax_h3_dit_stream_mlp_kernel,
        minimax_h3_final_layer_stream_kernel,
    ):
        builder.enable_cache = True
        builder.cache_path = cache_root

    bf = dict(dtype=torch.bfloat16)
    plan_rows = m * 3
    workspace_heads = (HEADS + CORE_NUM - 1) // CORE_NUM
    kv_rows = (MAX_KV_CHUNKS if kv_chunks is None else int(kv_chunks)) * 512
    chunk = 512

    # Per-chunk tensors (exactly what the run loop binds per launch).
    x_chunk = torch.zeros(chunk, HIDDEN, **bf)
    index_chunk = torch.zeros(chunk, dtype=torch.uint32)
    rope_chunk = torch.zeros(chunk, ROPE_WIDTH, **bf)
    position_ids = torch.arange(chunk, dtype=torch.int32).reshape(chunk, 1).expand(chunk, 8).contiguous()
    q_chunk = torch.zeros(CORE_NUM, chunk, workspace_heads, HEAD_DIM, **bf)
    k_ws = torch.zeros(CORE_NUM, workspace_heads, kv_rows, HEAD_DIM, **bf)
    v_ws = torch.zeros_like(k_ws)
    chunk_offset = torch.zeros(1, dtype=torch.uint32)
    attn_ws = torch.zeros(CORE_NUM, chunk, workspace_heads, HEAD_DIM, **bf)
    residual = torch.zeros(chunk, HIDDEN, **bf)
    attention_out = torch.zeros(chunk, HIDDEN, **bf)
    ffn_ws = torch.zeros(chunk, FFN, **bf)
    tail_start = (t - 1) // chunk * chunk
    controls_i32 = (tail_start, chunk, t)  # range_stop, range_step, valid_len
    controls_u32 = (0, tail_start)  # segment_offset, tail_offset
    shift_scale = torch.zeros(plan_rows, HIDDEN, **bf)
    gate = torch.zeros(plan_rows, HIDDEN, **bf)

    def stream_call(lora_pair=None):
        qkv_lora = None if lora_pair is None else lora_pair["qkv"]
        out_lora = None if lora_pair is None else lora_pair["out"]
        fc1_lora = None if lora_pair is None else lora_pair["fc1"]
        fc2_lora = None if lora_pair is None else lora_pair["fc2"]
        attention_builder = minimax_h3_dit_stream_attention_kernel
        mlp_builder = minimax_h3_dit_stream_mlp_kernel
        mlp_args = (*(fc1_lora or (None, None)), *(fc2_lora or (None, None)))
        if dense_29604_only:
            from sgl_kernel_axera.minimax_h3.lowres_attention import attention_29604
            from ax_kernels.minimax_h3.dit_stream import minimax_h3_dit_stream_mlp_kernel as onchip_mlp

            attention_builder, mlp_builder = attention_29604, onchip_mlp
            for builder in (attention_builder, mlp_builder):
                builder.enable_cache = True
                builder.cache_path = cache_root
            unit = torch.ones(1, dtype=torch.float32)
            mlp_args = (False, *fc1_lora, unit, *fc2_lora, unit)
        else:
            minimax_h3_dit_stream_qkv_kernel[CORE_NUM](
                x_chunk,
                index_chunk,
                torch.zeros(HIDDEN, **bf),
                shift_scale,
                shift_scale,
                fx["qkv_codes"].view(FP8),
                torch.zeros(HEAD_DIM, **bf),
                torch.zeros(HEAD_DIM, **bf),
                rope_chunk,
                position_ids,
                fx["qkv_scale"],
                None,
                q_chunk,
                k_ws,
                v_ws,
                chunk_offset,
                True,
                None if qkv_lora is None else qkv_lora[0],
                None if qkv_lora is None else qkv_lora[1],
            )
        attention_builder[CORE_NUM](
            q_chunk,
            k_ws,
            v_ws,
            torch.tensor([controls_i32[0]], dtype=torch.int32),
            torch.tensor([controls_i32[1]], dtype=torch.int32),
            torch.tensor([controls_u32[0]], dtype=torch.uint32),
            torch.tensor([controls_i32[2]], dtype=torch.int32),
            torch.tensor([controls_u32[1]], dtype=torch.uint32),
            x_chunk,
            index_chunk,
            gate,
            fx["out_codes"].view(FP8),
            fx["out_scale"],
            None,
            attn_ws,
            residual,
            attention_out,
            None if out_lora is None else out_lora[0],
            None if out_lora is None else out_lora[1],
        )
        mlp_builder[CORE_NUM](
            residual,
            index_chunk,
            torch.zeros(HIDDEN, **bf),
            shift_scale,
            shift_scale,
            gate,
            fx["fc1_codes"].view(FP8),
            fx["fc2_codes"].view(FP8),
            fx["fc1_scale"],
            None,
            fx["fc2_scale"],
            None,
            ffn_ws,
            attention_out,
            *mlp_args,
        )

    if dense_29604_only:
        stream_call(lora_fx)
        return

    stream_call()
    if lora_fx is not None:
        stream_call(lora_fx)

    # Final-layer stream: one fixed-512 entry (length lives in the host launch
    # plan), with the precomputed-AdaLN ABI the serving chain uses. The head
    # widths are model constants (96 video / 32 audio latent channels).
    minimax_h3_final_layer_stream_kernel[CORE_NUM](
        x_chunk,
        torch.zeros(chunk, dtype=torch.int32),
        torch.zeros(HIDDEN, **bf),
        torch.zeros(m, HIDDEN, **bf),
        torch.zeros(m, HIDDEN, **bf),
        torch.zeros(96, HIDDEN, **bf),
        torch.zeros(96, **bf),
        torch.zeros(32, HIDDEN, **bf),
        torch.zeros(32, **bf),
        torch.zeros(chunk, 96, **bf),
        torch.zeros(chunk, 32, **bf),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, help="output MINIMAX_H3_BRUN_CACHE directory")
    p.add_argument("--seq", type=int, default=SEQ, help="packed row count")
    p.add_argument("--kf-rows", type=int, default=KF_ROWS, help="keyframe rows")
    p.add_argument("--aud-rows", type=int, default=AUD_ROWS, help="audio rows")
    p.add_argument("--vid-rows", type=int, default=VID_ROWS, help="video rows")
    p.add_argument("--adaln-slots", type=int, default=3, help="unique timestep slots M")
    p.add_argument(
        "--lora",
        action="store_true",
        help="also record the turbo-LoRA bypass block variant",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help="also record the fixed-512 dense-stream kernel set (length-"
        "independent: one entry set serves every request length up to "
        "kv_chunks x 512 tokens per segment)",
    )
    p.add_argument(
        "--kv-chunks",
        type=int,
        default=None,
        help="override K/V chunk capacity for --stream (e.g. 227 for 15s 768p)",
    )
    p.add_argument(
        "--stream-only",
        action="store_true",
        help="compile only embedding + dense-stream + final-stream entries (skip monolithic dense block/final)",
    )
    p.add_argument(
        "--dense-29604-only",
        action="store_true",
        help="compile only the 672x384 stage-1 profile (29604 tokens, 4 cores, FP8 + LoRA)",
    )
    a = p.parse_args()

    import axnn.dsl as ax

    from sgl_kernel_axera.minimax_h3 import (
        minimax_h3_dit_block_kernel,
        minimax_h3_embedding_kernel,
        minimax_h3_final_layer_kernel,
        run_minimax_h3_dit_block,
        run_minimax_h3_final_layer,
    )
    from sgl_kernel_axera.minimax_h3.kernels import minimax_h3_embedding_kernel as embed_builder

    out = Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    for builder in (
        minimax_h3_dit_block_kernel,
        minimax_h3_embedding_kernel,
        minimax_h3_final_layer_kernel,
    ):
        builder.enable_cache = True
        builder.cache_path = out
    _compile_on_miss_patch()
    ax.init(chip_num=1, core_num=CORE_NUM)

    t = a.seq
    m = a.adaln_slots
    bf = dict(dtype=torch.bfloat16)
    fx = _block_fixtures()

    if a.dense_29604_only:
        _compile_stream_entries(out, 29604, 3, fx, _lora_fixtures(), kv_chunks=60, dense_29604_only=True)
        return 0

    # -- embedding kernel: (kf + audio) and (video + dummy audio) call shapes.
    # Destination bases are a runtime INT32 [2] tensor and the packed working
    # buffer is sized to the serving text cap, so one entry pair serves every
    # request text length of the media layout (values do not enter the cache
    # key; the buffer formula must match _axera_embed_seq_cap in
    # runtime/models/dits/minimax_h3.py). The dummy audio of the video-only
    # call lands in throwaway capacity rows so no IO binding is ever empty
    # (the engine rejects zero-sized bindings, 0x80305803).
    embed_seq_cap = _embed_seq_cap(a.kf_rows + a.aud_rows + a.vid_rows, a.aud_rows)

    def embed_call(video_rows, audio_rows):
        hidden = torch.zeros(embed_seq_cap, HIDDEN, **bf)
        embed_builder[CORE_NUM](
            torch.zeros(video_rows, 96, **bf),
            torch.zeros(audio_rows, 32, **bf),
            torch.zeros(HIDDEN, 96, **bf),
            torch.zeros(HIDDEN, **bf),
            torch.zeros(HIDDEN, 32, **bf),
            torch.zeros(HIDDEN, **bf),
            torch.arange(video_rows, dtype=torch.int32),
            torch.arange(audio_rows, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            hidden,
        )

    embed_call(a.kf_rows, a.aud_rows)
    embed_call(a.vid_rows, a.aud_rows)

    # -- block kernel (dense): plain, then the lora bypass variant --
    # The serving builds its request-static rope cache over the PADDED packed
    # sequence (img_position_ids covers the 64-row-aligned buffer) and slices
    # only the positions; cos_sin keeps the padded rows. The cache key sees
    # that shape — a t-length fixture never hits the serving launch.
    rope_rows = (t + 63) // 64 * 64
    cos_sin = torch.zeros(rope_rows, ROPE_WIDTH, **bf)
    positions = torch.zeros(t, dtype=torch.int32)
    combined = torch.zeros(t, dtype=torch.int64)
    adaln_params = tuple(torch.zeros(m * 3, HIDDEN, **bf) for _ in range(6))

    def block_call(lora_fx=None):
        run_minimax_h3_dit_block(
            torch.zeros(t, HIDDEN, **bf),
            torch.zeros(m, 8, **bf),
            combined,
            torch.zeros(HIDDEN, **bf),  # norm1
            torch.zeros(HIDDEN, **bf),  # norm2
            fx["qkv_codes"].view(FP8),
            torch.zeros(HEAD_DIM, **bf),  # q norm
            torch.zeros(HEAD_DIM, **bf),  # k norm
            fx["out_codes"].view(FP8),
            fx["fc1_codes"].view(FP8),
            fx["fc2_codes"].view(FP8),
            qkv_scale=fx["qkv_scale"],
            out_scale=fx["out_scale"],
            fc1_scale=fx["fc1_scale"],
            fc2_scale=fx["fc2_scale"],
            qkv_lora=None if lora_fx is None else lora_fx["qkv"],
            out_lora=None if lora_fx is None else lora_fx["out"],
            fc1_lora=None if lora_fx is None else lora_fx["fc1"],
            fc2_lora=None if lora_fx is None else lora_fx["fc2"],
            cu_seqlens=(0, t),
            rope_cache=(cos_sin, positions),
            adaln_params=adaln_params,
            core_num=CORE_NUM,
        )

    if not a.stream_only:
        block_call()
        if a.lora:
            block_call(_lora_fixtures())

    if a.stream or a.stream_only:
        _compile_stream_entries(
            out,
            t,
            m,
            fx,
            _lora_fixtures() if a.lora else None,
            kv_chunks=a.kv_chunks,
        )

    # -- final layer kernel --
    if not a.stream_only:
        inverse = torch.zeros(t, dtype=torch.int64)
        run_minimax_h3_final_layer(
            torch.zeros(t, HIDDEN, **bf),
            inverse,
            torch.zeros(HIDDEN, **bf),  # final norm
            torch.zeros(96, HIDDEN, **bf),  # video head
            torch.zeros(96, **bf),
            torch.zeros(32, HIDDEN, **bf),  # audio head
            torch.zeros(32, **bf),
            adaln_input=torch.zeros(m, 8, **bf),
            adaln_params=(
                torch.zeros(m, HIDDEN, **bf),
                torch.zeros(m, HIDDEN, **bf),
            ),
            core_num=CORE_NUM,
        )

    models = sorted(out.glob("*.compiled.axmodel"))
    print(f"cache dir: {out}")
    print(f"compiled entries: {len(models)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
