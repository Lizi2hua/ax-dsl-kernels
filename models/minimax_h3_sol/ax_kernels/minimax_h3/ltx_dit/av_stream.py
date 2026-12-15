"""Joint AudioVideo Transformer block and 3-step Stage 2 refiner orchestration for LTX-2.5.

Mirrors the exact dataflow of ``ltx_core.model.transformer.BasicAVTransformerBlock``
and ``Sol-H3-Spark``'s 3-update refiner (``SIGMAS = (0.909375, 0.725, 0.421875, 0.0)``,
layer 0 dense, layers 1..47 Sol-Attn with ``taus = (1.0, 1.25, 1.5)``, and frozen
clean source audio latent held constant across Euler updates while still running
all 48 audio sub-blocks for bidirectional A2V/V2A conditioning).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch

from ..lora_common import Bf16LoRAWeight
from .common import LTX_NORM_EPS
from .dense_attn import LTX_ATTN_KV_TILE
from .dense_attn import LTX_ATTN_Q_TILE
from .dense_attn import LTX_PROJ_ROW_TILE
from .dense_attn import run_ltx_attn_out_post
from .dense_attn import run_ltx_dense_attention
from .dense_attn import run_ltx_kv_proj
from .dense_attn import run_ltx_q_proj
from .dense_attn import run_ltx_qkv_sol_repack
from .ffn import LTX_FFN_CHUNK_TOKENS
from .ffn import LTX_FFN_ROW_TILE
from .ffn import run_ltx_ffn
from .io_kernels import run_ltx_final_layer
from .io_kernels import run_ltx_patchify_proj
from .sol_attn import LTX_SOL_BLOCK
from .sol_attn import LtxSolAttnStreamContext
from .sol_attn import init_ltx_sol_attn_stream
from .sol_attn import run_ltx_sol_attn
from .sol_attn import run_ltx_sol_attn_prepacked

STAGE2_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)
STAGE2_SOL_TAUS = (1.0, 1.25, 1.5)


@dataclass
class LtxAttentionWeights:
    """Runtime weight tensors (BF16, Block FP8, MXFP8, or NVFP4) for one LTX ``Attention`` sublayer."""

    q_weight: torch.Tensor
    q_bias: torch.Tensor
    q_norm_weight: torch.Tensor
    k_weight: torch.Tensor
    k_bias: torch.Tensor
    k_norm_weight: torch.Tensor
    v_weight: torch.Tensor
    v_bias: torch.Tensor
    out_weight: torch.Tensor
    out_bias: torch.Tensor
    heads: int
    head_dim: int
    gate_logits_weight: Optional[torch.Tensor] = None
    gate_logits_bias: Optional[torch.Tensor] = None
    q_scale: Optional[torch.Tensor] = None
    q_scale2: Optional[torch.Tensor] = None
    k_scale: Optional[torch.Tensor] = None
    k_scale2: Optional[torch.Tensor] = None
    v_scale: Optional[torch.Tensor] = None
    v_scale2: Optional[torch.Tensor] = None
    out_scale: Optional[torch.Tensor] = None
    out_scale2: Optional[torch.Tensor] = None
    q_lora: Optional[Bf16LoRAWeight] = None
    k_lora: Optional[Bf16LoRAWeight] = None
    v_lora: Optional[Bf16LoRAWeight] = None
    out_lora: Optional[Bf16LoRAWeight] = None
    gate_logits_lora: Optional[Bf16LoRAWeight] = None


@dataclass
class LtxFeedForwardWeights:
    """Runtime weight tensors (BF16, Block FP8, MXFP8, or NVFP4) for one LTX ``FeedForward`` sublayer."""

    fc1_weight: torch.Tensor
    fc2_weight: torch.Tensor
    fc1_bias: Optional[torch.Tensor] = None
    fc2_bias: Optional[torch.Tensor] = None
    fc1_scale: Optional[torch.Tensor] = None
    fc1_scale2: Optional[torch.Tensor] = None
    fc2_scale: Optional[torch.Tensor] = None
    fc2_scale2: Optional[torch.Tensor] = None
    fc1_lora: Optional[Bf16LoRAWeight] = None
    fc2_lora: Optional[Bf16LoRAWeight] = None


@dataclass
class LtxAVBlockWeights:
    """Runtime BF16 weights and pre-resolved timestep AdaLN values for one ``BasicAVTransformerBlock``."""

    # Video sublayers
    video_attn1: LtxAttentionWeights
    video_attn2: LtxAttentionWeights
    video_ff: LtxFeedForwardWeights
    # Audio sublayers
    audio_attn1: LtxAttentionWeights
    audio_attn2: LtxAttentionWeights
    audio_ff: LtxFeedForwardWeights
    # Bidirectional AV cross-attention
    a2v_attn: LtxAttentionWeights
    v2a_attn: LtxAttentionWeights


@dataclass
class LtxAVBlockModulation:
    """Pre-resolved per-block BF16 AdaLN modulation vectors (table + timestep)."""

    # Video self-attention & FFN (indices 0..5 of scale_shift_table)
    v_shift_msa: torch.Tensor
    v_scale_msa: torch.Tensor
    v_gate_msa: torch.Tensor
    v_shift_mlp: torch.Tensor
    v_scale_mlp: torch.Tensor
    v_gate_mlp: torch.Tensor
    # Audio self-attention & FFN
    a_shift_msa: torch.Tensor
    a_scale_msa: torch.Tensor
    a_gate_msa: torch.Tensor
    a_shift_mlp: torch.Tensor
    a_scale_mlp: torch.Tensor
    a_gate_mlp: torch.Tensor
    # Bidirectional AV cross-attention (pre-AV snapshot)
    v_scale_a2v: torch.Tensor
    v_shift_a2v: torch.Tensor
    v_gate_a2v: torch.Tensor
    a_scale_a2v: torch.Tensor
    a_shift_a2v: torch.Tensor
    a_scale_v2a: torch.Tensor
    a_shift_v2a: torch.Tensor
    a_gate_v2a: torch.Tensor
    v_scale_v2a: torch.Tensor
    v_shift_v2a: torch.Tensor
    # Optional cross-attention AdaLN (indices 6..8 + prompt_scale_shift_table)
    v_shift_ca_q: Optional[torch.Tensor] = None
    v_scale_ca_q: Optional[torch.Tensor] = None
    v_gate_ca: Optional[torch.Tensor] = None
    v_shift_ca_kv: Optional[torch.Tensor] = None
    v_scale_ca_kv: Optional[torch.Tensor] = None
    a_shift_ca_q: Optional[torch.Tensor] = None
    a_scale_ca_q: Optional[torch.Tensor] = None
    a_gate_ca: Optional[torch.Tensor] = None
    a_shift_ca_kv: Optional[torch.Tensor] = None
    a_scale_ca_kv: Optional[torch.Tensor] = None


@dataclass
class LtxAVStreamContext:
    """Persistent device workspaces for streaming LTX-2.5 AV Transformer blocks.

    Mirrors ``MinimaxH3DitStreamContext``: owns the chunked Video Sol-Attn
    stream context plus reusable FFN scratch and legacy ``sq_workspace``
    buffers (kept for API compatibility; QK/Post-SA RMSNorm now reduces in
    ``SHARED_OCM``) so 48 layers x 3 steps avoid repeated large DDR allocations.
    """

    v_tokens: int
    a_tokens: int
    v_dim: int
    a_dim: int
    v_ffn_dim: int
    a_ffn_dim: int
    core_num: int
    device: torch.device
    video_sol_ctx: LtxSolAttnStreamContext
    v_sq_workspace: torch.Tensor
    a_sq_workspace: torch.Tensor
    v_ffn_workspace: Optional[torch.Tensor] = None
    a_ffn_workspace: Optional[torch.Tensor] = None

    def make_video_sol_attn_fn(
        self,
        *,
        tau: float = 1.0,
        sink_tokens: int = 0,
        sink_start: int = 0,
    ) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        """Return a video self-attention callback backed by this context's ``video_sol_ctx``."""

        def _sol_fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return run_ltx_sol_attn(
                q,
                k,
                v,
                tau=tau,
                sink_tokens=sink_tokens,
                sink_start=sink_start,
                block_size=self.video_sol_ctx.block_size,
                core_num=self.core_num,
                stream_ctx=self.video_sol_ctx,
            )

        # Metadata enabling _run_attention_sublayer to fuse QKV projection directly into Sol-Attn workspaces.
        _sol_fn._ltx_sol_spec = (self.video_sol_ctx, float(tau), int(sink_tokens), int(sink_start))
        return _sol_fn

    def make_stage2_layer_attn_fn(
        self,
        *,
        tau: float,
        dense_layers: Sequence[int] = (0,),
        sink_tokens: int = 0,
        sink_start: int = 0,
    ) -> Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        """Return a Stage-2 per-layer callback (dense on ``dense_layers``, Sol-Attn otherwise)."""
        dense_set = set(dense_layers)
        sol_fn = self.make_video_sol_attn_fn(tau=tau, sink_tokens=sink_tokens, sink_start=sink_start)

        def _layer_fn(layer_idx: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            if layer_idx in dense_set:
                return run_ltx_dense_attention(q, k, v, core_num=self.core_num)
            return sol_fn(q, k, v)

        _layer_fn._ltx_layer_sol_fn = lambda layer_idx: None if layer_idx in dense_set else sol_fn
        return _layer_fn


def init_ltx_av_stream(
    v_tokens: int,
    a_tokens: int,
    *,
    v_heads: int = 32,
    v_head_dim: int = 128,
    a_heads: int = 32,
    a_head_dim: int = 64,
    v_ffn_dim: int = 16384,
    a_ffn_dim: int = 8192,
    sol_block_size: int = LTX_SOL_BLOCK,
    sol_kv_chunks: Optional[int] = None,
    core_num: int = 4,
    device: torch.device | str = "cpu",
) -> LtxAVStreamContext:
    """Allocate persistent device workspaces for LTX-2.5 AV DiT blocks."""
    dev = torch.device(device)
    v_dim = v_heads * v_head_dim
    a_dim = a_heads * a_head_dim
    video_sol_ctx = init_ltx_sol_attn_stream(
        v_tokens,
        v_heads,
        v_head_dim,
        device=dev,
        block_size=sol_block_size,
        kv_chunks=sol_kv_chunks,
        core_num=core_num,
    )
    return LtxAVStreamContext(
        v_tokens=int(v_tokens),
        a_tokens=int(a_tokens),
        v_dim=int(v_dim),
        a_dim=int(a_dim),
        v_ffn_dim=int(v_ffn_dim),
        a_ffn_dim=int(a_ffn_dim),
        core_num=int(core_num),
        device=dev,
        video_sol_ctx=video_sol_ctx,
        v_sq_workspace=torch.empty((core_num, v_tokens, 1), dtype=torch.float32, device=dev),
        a_sq_workspace=torch.empty((core_num, a_tokens, 1), dtype=torch.float32, device=dev),
        v_ffn_workspace=None,
        a_ffn_workspace=None,
    )


def _run_attention_sublayer(
    x_q: torch.Tensor,
    x_kv: torch.Tensor,
    residual_x: torch.Tensor,
    weights: LtxAttentionWeights,
    *,
    q_scale: Optional[torch.Tensor] = None,
    q_shift: Optional[torch.Tensor] = None,
    q_affine_only: bool = False,
    kv_scale: Optional[torch.Tensor] = None,
    kv_shift: Optional[torch.Tensor] = None,
    kv_affine_only: bool = False,
    q_cos: Optional[torch.Tensor] = None,
    q_sin: Optional[torch.Tensor] = None,
    k_cos: Optional[torch.Tensor] = None,
    k_sin: Optional[torch.Tensor] = None,
    attn_mask: Optional[torch.Tensor] = None,
    residual_gate: Optional[torch.Tensor] = None,
    emit_post_sa_norm: bool = False,
    gate_source_x: Optional[torch.Tensor] = None,
    attn_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    q_sq_workspace: Optional[torch.Tensor] = None,
    kv_sq_workspace: Optional[torch.Tensor] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    q_tile: int = LTX_ATTN_Q_TILE,
    kv_tile: int = LTX_ATTN_KV_TILE,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one complete LTX Attention sublayer (Q/KV proj + full-width QK norm + RoPE + Attn + Out/Post)."""
    # Note: when apply_gated_attention=True, upstream Attention.forward passes the
    # attention module's *input* tensor (after AdaZero / cross_attention_adaln)
    # into to_gate_logits(x). Emit modulated x directly on-device inside Q-proj
    # (P0-CORR-02) to eliminate any host CPU round-trip.
    gate_src = None
    emit_mod_out = None
    if weights.gate_logits_weight is not None:
        if gate_source_x is not None:
            gate_src = gate_source_x
        elif q_scale is not None and q_shift is not None:
            emit_mod_out = torch.empty_like(x_q.contiguous())
            gate_src = emit_mod_out
        else:
            gate_src = x_q

    sol_spec = getattr(attn_fn, "_ltx_sol_spec", None) if (attn_fn is not None and attn_mask is None) else None
    use_fused_sol = bool(
        sol_spec is not None
        and x_q is x_kv
        and q_scale is kv_scale
        and q_shift is kv_shift
        and q_affine_only == kv_affine_only
        and q_cos is k_cos
        and q_sin is k_sin
        and weights.gate_logits_weight is None
        and sol_spec[0].core_num == core_num
        and sol_spec[0].tokens == x_q.shape[0]
        and sol_spec[0].heads == weights.heads
        and sol_spec[0].head_dim == weights.head_dim
        and sol_spec[0].device == x_q.device
    )

    if use_fused_sol:
        sol_ctx, sol_tau, sol_sink_tokens, sol_sink_start = sol_spec
        run_ltx_qkv_sol_repack(
            x_q,
            weights.q_weight,
            weights.q_bias,
            weights.q_norm_weight,
            weights.k_weight,
            weights.k_bias,
            weights.k_norm_weight,
            weights.v_weight,
            weights.v_bias,
            sol_ctx=sol_ctx,
            heads=weights.heads,
            head_dim=weights.head_dim,
            q_scale=weights.q_scale,
            q_scale2=weights.q_scale2,
            k_scale=weights.k_scale,
            k_scale2=weights.k_scale2,
            v_scale=weights.v_scale,
            v_scale2=weights.v_scale2,
            q_lora=weights.q_lora,
            k_lora=weights.k_lora,
            v_lora=weights.v_lora,
            scale=q_scale,
            shift=q_shift,
            affine_only_mod=q_affine_only,
            cos_pe=q_cos,
            sin_pe=q_sin,
            eps=eps,
            core_num=core_num,
            row_tile=row_tile,
        )
        attn_out = run_ltx_sol_attn_prepacked(
            sol_ctx,
            tau=sol_tau,
            sink_tokens=sol_sink_tokens,
            sink_start=sol_sink_start,
        )
    else:
        q = run_ltx_q_proj(
            x_q,
            weights.q_weight,
            weights.q_bias,
            weights.q_norm_weight,
            heads=weights.heads,
            head_dim=weights.head_dim,
            q_scale=weights.q_scale,
            q_scale2=weights.q_scale2,
            q_lora=weights.q_lora,
            scale=q_scale,
            shift=q_shift,
            affine_only_mod=q_affine_only,
            cos_pe=q_cos,
            sin_pe=q_sin,
            eps=eps,
            core_num=core_num,
            row_tile=row_tile,
            sq_workspace=q_sq_workspace,
            mod_out=emit_mod_out,
        )
        k, v = run_ltx_kv_proj(
            x_kv,
            weights.k_weight,
            weights.k_bias,
            weights.k_norm_weight,
            weights.v_weight,
            weights.v_bias,
            heads=weights.heads,
            head_dim=weights.head_dim,
            k_scale=weights.k_scale,
            k_scale2=weights.k_scale2,
            v_scale=weights.v_scale,
            v_scale2=weights.v_scale2,
            k_lora=weights.k_lora,
            v_lora=weights.v_lora,
            scale=kv_scale,
            shift=kv_shift,
            affine_only_mod=kv_affine_only,
            cos_pe=k_cos,
            sin_pe=k_sin,
            eps=eps,
            core_num=core_num,
            row_tile=row_tile,
            sq_workspace=kv_sq_workspace,
        )
        if attn_fn is not None and attn_mask is None:
            attn_out = attn_fn(q, k, v)
        else:
            attn_out = run_ltx_dense_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                core_num=core_num,
                q_tile=q_tile,
                kv_tile=kv_tile,
            )

    return run_ltx_attn_out_post(
        attn_out,
        residual_x,
        weights.out_weight,
        weights.out_bias,
        out_scale=weights.out_scale,
        out_scale2=weights.out_scale2,
        out_lora=weights.out_lora,
        gate=residual_gate,
        gate_logits_weight=weights.gate_logits_weight,
        gate_logits_bias=weights.gate_logits_bias,
        gate_logits_lora=weights.gate_logits_lora,
        gate_source_x=gate_src,
        emit_post_sa_norm=emit_post_sa_norm,
        eps=eps,
        core_num=core_num,
        row_tile=row_tile,
        sq_workspace=q_sq_workspace if emit_post_sa_norm else None,
    )


def run_ltx_av_block(
    vx: torch.Tensor,
    ax_in: torch.Tensor,
    v_context: torch.Tensor,
    a_context: torch.Tensor,
    weights: LtxAVBlockWeights,
    mod: LtxAVBlockModulation,
    *,
    v_cos: torch.Tensor,
    v_sin: torch.Tensor,
    a_cos: torch.Tensor,
    a_sin: torch.Tensor,
    v_cross_cos: torch.Tensor,
    v_cross_sin: torch.Tensor,
    a_cross_cos: torch.Tensor,
    a_cross_sin: torch.Tensor,
    v_self_mask: Optional[torch.Tensor] = None,
    v_ctx_mask: Optional[torch.Tensor] = None,
    a_self_mask: Optional[torch.Tensor] = None,
    a_ctx_mask: Optional[torch.Tensor] = None,
    video_self_attn_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    stream_ctx: Optional[LtxAVStreamContext] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    q_tile: int = LTX_ATTN_Q_TILE,
    kv_tile: int = LTX_ATTN_KV_TILE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one full LTX-2.5 ``BasicAVTransformerBlock`` on 4 AX8860 cores.

    Preserves the exact upstream pre-AV snapshot invariant: V2A reads ``vx_pre_av``
    (before A2V mutates ``vx``) so audio-video cross-attention is order-invariant.
    """
    if stream_ctx is not None:
        if (
            stream_ctx.v_tokens != vx.shape[0]
            or stream_ctx.a_tokens != ax_in.shape[0]
            or stream_ctx.v_dim != vx.shape[1]
            or stream_ctx.a_dim != ax_in.shape[1]
            or stream_ctx.v_ffn_dim != weights.video_ff.fc1_weight.shape[0]
            or stream_ctx.a_ffn_dim != weights.audio_ff.fc1_weight.shape[0]
            or stream_ctx.core_num != core_num
            or stream_ctx.device != vx.device
            or stream_ctx.device != ax_in.device
        ):
            raise ValueError(
                "stream_ctx mismatch with block inputs/weights: "
                f"ctx=({stream_ctx.v_tokens},{stream_ctx.a_tokens},{stream_ctx.v_dim},{stream_ctx.a_dim},"
                f"{stream_ctx.v_ffn_dim},{stream_ctx.a_ffn_dim},core={stream_ctx.core_num},dev={stream_ctx.device}) "
                f"vs got=({vx.shape[0]},{ax_in.shape[0]},{vx.shape[1]},{ax_in.shape[1]},"
                f"{weights.video_ff.fc1_weight.shape[0]},{weights.audio_ff.fc1_weight.shape[0]},"
                f"core={core_num},dev={vx.device}/{ax_in.device})"
            )
    v_sq_ws = None if stream_ctx is None else stream_ctx.v_sq_workspace
    a_sq_ws = None if stream_ctx is None else stream_ctx.a_sq_workspace
    v_ffn_ws = None if stream_ctx is None else stream_ctx.v_ffn_workspace
    a_ffn_ws = None if stream_ctx is None else stream_ctx.a_ffn_workspace

    # 1. Video Self-Attention + Post-SA RMSNorm
    vx, vx_normed = _run_attention_sublayer(
        vx,
        vx,
        vx,
        weights.video_attn1,
        q_scale=mod.v_scale_msa,
        q_shift=mod.v_shift_msa,
        kv_scale=mod.v_scale_msa,
        kv_shift=mod.v_shift_msa,
        q_cos=v_cos,
        q_sin=v_sin,
        k_cos=v_cos,
        k_sin=v_sin,
        attn_mask=v_self_mask,
        residual_gate=mod.v_gate_msa,
        emit_post_sa_norm=True,
        attn_fn=video_self_attn_fn,
        q_sq_workspace=v_sq_ws,
        kv_sq_workspace=v_sq_ws,
        eps=eps,
        core_num=core_num,
        row_tile=row_tile,
        q_tile=q_tile,
        kv_tile=kv_tile,
    )

    # 2. Video Text Cross-Attention (optional cross_attention_adaln)
    vx, _ = _run_attention_sublayer(
        vx_normed,
        v_context,
        vx,
        weights.video_attn2,
        q_scale=mod.v_scale_ca_q,
        q_shift=mod.v_shift_ca_q,
        q_affine_only=mod.v_scale_ca_q is not None,
        kv_scale=mod.v_scale_ca_kv,
        kv_shift=mod.v_shift_ca_kv,
        kv_affine_only=mod.v_scale_ca_kv is not None,
        attn_mask=v_ctx_mask,
        residual_gate=mod.v_gate_ca,
        emit_post_sa_norm=False,
        q_sq_workspace=v_sq_ws,
        eps=eps,
        core_num=core_num,
        row_tile=row_tile,
        q_tile=q_tile,
        kv_tile=kv_tile,
    )

    # 3. Audio Self-Attention + Post-SA RMSNorm
    ax_cur, ax_normed = _run_attention_sublayer(
        ax_in,
        ax_in,
        ax_in,
        weights.audio_attn1,
        q_scale=mod.a_scale_msa,
        q_shift=mod.a_shift_msa,
        kv_scale=mod.a_scale_msa,
        kv_shift=mod.a_shift_msa,
        q_cos=a_cos,
        q_sin=a_sin,
        k_cos=a_cos,
        k_sin=a_sin,
        attn_mask=a_self_mask,
        residual_gate=mod.a_gate_msa,
        emit_post_sa_norm=True,
        q_sq_workspace=a_sq_ws,
        kv_sq_workspace=a_sq_ws,
        eps=eps,
        core_num=core_num,
        row_tile=row_tile,
        q_tile=q_tile,
        kv_tile=kv_tile,
    )

    # 4. Audio Text Cross-Attention
    ax_cur, _ = _run_attention_sublayer(
        ax_normed,
        a_context,
        ax_cur,
        weights.audio_attn2,
        q_scale=mod.a_scale_ca_q,
        q_shift=mod.a_shift_ca_q,
        q_affine_only=mod.a_scale_ca_q is not None,
        kv_scale=mod.a_scale_ca_kv,
        kv_shift=mod.a_shift_ca_kv,
        kv_affine_only=mod.a_scale_ca_kv is not None,
        attn_mask=a_ctx_mask,
        residual_gate=mod.a_gate_ca,
        emit_post_sa_norm=False,
        q_sq_workspace=a_sq_ws,
        eps=eps,
        core_num=core_num,
        row_tile=row_tile,
        q_tile=q_tile,
        kv_tile=kv_tile,
    )

    # 5. Pre-AV Snapshot: A2V and V2A BOTH read pre-AV states.
    vx_pre_av = vx
    ax_pre_av = ax_cur

    # 5a. Audio-to-Video Cross-Attention (Q: video, K/V: audio)
    vx, _ = _run_attention_sublayer(
        vx_pre_av,
        ax_pre_av,
        vx_pre_av,
        weights.a2v_attn,
        q_scale=mod.v_scale_a2v,
        q_shift=mod.v_shift_a2v,
        kv_scale=mod.a_scale_a2v,
        kv_shift=mod.a_shift_a2v,
        q_cos=v_cross_cos,
        q_sin=v_cross_sin,
        k_cos=a_cross_cos,
        k_sin=a_cross_sin,
        residual_gate=mod.v_gate_a2v,
        emit_post_sa_norm=False,
        q_sq_workspace=v_sq_ws,
        kv_sq_workspace=a_sq_ws,
        eps=eps,
        core_num=core_num,
        row_tile=row_tile,
        q_tile=q_tile,
        kv_tile=kv_tile,
    )

    # 5b. Video-to-Audio Cross-Attention (Q: audio, K/V: pre-AV video)
    ax_cur, _ = _run_attention_sublayer(
        ax_pre_av,
        vx_pre_av,
        ax_pre_av,
        weights.v2a_attn,
        q_scale=mod.a_scale_v2a,
        q_shift=mod.a_shift_v2a,
        kv_scale=mod.v_scale_v2a,
        kv_shift=mod.v_shift_v2a,
        q_cos=a_cross_cos,
        q_sin=a_cross_sin,
        k_cos=v_cross_cos,
        k_sin=v_cross_sin,
        residual_gate=mod.a_gate_v2a,
        emit_post_sa_norm=False,
        q_sq_workspace=a_sq_ws,
        kv_sq_workspace=v_sq_ws,
        eps=eps,
        core_num=core_num,
        row_tile=row_tile,
        q_tile=q_tile,
        kv_tile=kv_tile,
    )

    # 6. Video FFN & Audio FFN (GELU-tanh + gated residual)
    vx = run_ltx_ffn(
        vx,
        mod.v_scale_mlp,
        mod.v_shift_mlp,
        mod.v_gate_mlp,
        weights.video_ff.fc1_weight,
        weights.video_ff.fc2_weight,
        fc1_bias=weights.video_ff.fc1_bias,
        fc2_bias=weights.video_ff.fc2_bias,
        fc1_scale=weights.video_ff.fc1_scale,
        fc1_scale2=weights.video_ff.fc1_scale2,
        fc2_scale=weights.video_ff.fc2_scale,
        fc2_scale2=weights.video_ff.fc2_scale2,
        fc1_lora=weights.video_ff.fc1_lora,
        fc2_lora=weights.video_ff.fc2_lora,
        eps=eps,
        core_num=core_num,
        row_tile=min(row_tile, LTX_FFN_ROW_TILE),
        chunk_tokens=LTX_FFN_CHUNK_TOKENS,
        ffn_workspace=v_ffn_ws,
    )
    ax_cur = run_ltx_ffn(
        ax_cur,
        mod.a_scale_mlp,
        mod.a_shift_mlp,
        mod.a_gate_mlp,
        weights.audio_ff.fc1_weight,
        weights.audio_ff.fc2_weight,
        fc1_bias=weights.audio_ff.fc1_bias,
        fc2_bias=weights.audio_ff.fc2_bias,
        fc1_scale=weights.audio_ff.fc1_scale,
        fc1_scale2=weights.audio_ff.fc1_scale2,
        fc2_scale=weights.audio_ff.fc2_scale,
        fc2_scale2=weights.audio_ff.fc2_scale2,
        fc1_lora=weights.audio_ff.fc1_lora,
        fc2_lora=weights.audio_ff.fc2_lora,
        eps=eps,
        core_num=core_num,
        row_tile=min(row_tile, LTX_FFN_ROW_TILE),
        chunk_tokens=LTX_FFN_CHUNK_TOKENS,
        ffn_workspace=a_ffn_ws,
    )
    return vx, ax_cur


def euler_step_from_x0(
    noisy_latent: torch.Tensor,
    denoised_x0: torch.Tensor,
    sigma: float,
    sigma_next: float,
) -> torch.Tensor:
    """Exact Stage 2 Euler flow-matching step from ``x0`` prediction.

    Computes ``v = (x - x0) / sigma`` and ``x_next = x + v * (sigma_next - sigma)``
    in FP32, matching LTX-2's ``EulerDiffusionStep`` (returning ``x0`` when
    ``sigma_next == 0``).
    """
    if sigma_next == 0.0:
        return denoised_x0.to(dtype=noisy_latent.dtype).contiguous()
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive for non-terminal Euler step, got {sigma}")
    x_f = noisy_latent.float()
    x0_f = denoised_x0.float()
    velocity = (x_f - x0_f) / float(sigma)
    x_next = x_f + velocity * float(sigma_next - sigma)
    return x_next.to(dtype=noisy_latent.dtype).contiguous()


def run_ltx_av_refiner_step(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    v_context: torch.Tensor,
    a_context: torch.Tensor,
    *,
    video_patchify_weight: torch.Tensor,
    video_patchify_bias: torch.Tensor,
    audio_patchify_weight: torch.Tensor,
    audio_patchify_bias: torch.Tensor,
    blocks: Sequence[LtxAVBlockWeights],
    block_mods: Sequence[LtxAVBlockModulation],
    video_final_scale: torch.Tensor,
    video_final_shift: torch.Tensor,
    video_proj_out_weight: torch.Tensor,
    video_proj_out_bias: torch.Tensor,
    sigma: float,
    sigma_next: float,
    v_cos: torch.Tensor,
    v_sin: torch.Tensor,
    a_cos: torch.Tensor,
    a_sin: torch.Tensor,
    v_cross_cos: torch.Tensor,
    v_cross_sin: torch.Tensor,
    a_cross_cos: torch.Tensor,
    a_cross_sin: torch.Tensor,
    layer_video_attn_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    stream_ctx: Optional[LtxAVStreamContext] = None,
    audio_frozen: bool = True,
    audio_final_scale: Optional[torch.Tensor] = None,
    audio_final_shift: Optional[torch.Tensor] = None,
    audio_proj_out_weight: Optional[torch.Tensor] = None,
    audio_proj_out_bias: Optional[torch.Tensor] = None,
    video_patchify_lora: Optional[Bf16LoRAWeight] = None,
    audio_patchify_lora: Optional[Bf16LoRAWeight] = None,
    video_proj_out_lora: Optional[Bf16LoRAWeight] = None,
    audio_proj_out_lora: Optional[Bf16LoRAWeight] = None,
    core_num: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one full LTX-2.5 joint AV denoising step (with optional frozen audio and BF16 LoRA)."""
    vx = run_ltx_patchify_proj(
        video_latent, video_patchify_weight, video_patchify_bias, lora=video_patchify_lora, core_num=core_num
    )
    ax_h = run_ltx_patchify_proj(
        audio_latent, audio_patchify_weight, audio_patchify_bias, lora=audio_patchify_lora, core_num=core_num
    )

    layer_sol_getter = (
        getattr(layer_video_attn_fn, "_ltx_layer_sol_fn", None) if layer_video_attn_fn is not None else None
    )
    for layer_idx, (bw, bm) in enumerate(zip(blocks, block_mods, strict=True)):
        if layer_video_attn_fn is not None:
            sol_layer_fn = None if layer_sol_getter is None else layer_sol_getter(layer_idx)
            v_fn = (
                sol_layer_fn
                if sol_layer_fn is not None
                else (lambda q, k, v, idx=layer_idx: layer_video_attn_fn(idx, q, k, v))
            )
        else:
            v_fn = None
        vx, ax_h = run_ltx_av_block(
            vx,
            ax_h,
            v_context,
            a_context,
            bw,
            bm,
            v_cos=v_cos,
            v_sin=v_sin,
            a_cos=a_cos,
            a_sin=a_sin,
            v_cross_cos=v_cross_cos,
            v_cross_sin=v_cross_sin,
            a_cross_cos=a_cross_cos,
            a_cross_sin=a_cross_sin,
            video_self_attn_fn=v_fn,
            stream_ctx=stream_ctx,
            core_num=core_num,
        )

    video_x0 = run_ltx_final_layer(
        vx,
        video_final_scale,
        video_final_shift,
        video_proj_out_weight,
        video_proj_out_bias,
        proj_lora=video_proj_out_lora,
        noisy_latent=video_latent,
        sigma=sigma,
        core_num=core_num,
    )
    video_next = euler_step_from_x0(video_latent, video_x0, sigma, sigma_next)

    if audio_frozen:
        # Hold clean source audio latent frozen externally as in Sol-H3-Spark Stage 2.
        audio_next = audio_latent
    else:
        if audio_final_scale is None or audio_proj_out_weight is None or audio_proj_out_bias is None:
            raise ValueError("unfrozen audio step requires audio final layer weights and modulation")
        audio_x0 = run_ltx_final_layer(
            ax_h,
            audio_final_scale,
            audio_final_shift,
            audio_proj_out_weight,
            audio_proj_out_bias,
            proj_lora=audio_proj_out_lora,
            noisy_latent=audio_latent,
            sigma=sigma,
            core_num=core_num,
        )
        audio_next = euler_step_from_x0(audio_latent, audio_x0, sigma, sigma_next)
    return video_next, audio_next
