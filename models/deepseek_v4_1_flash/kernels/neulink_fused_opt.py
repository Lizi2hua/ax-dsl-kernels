"""P1.1b Fused Compute + Standalone 2-Bank Ping-Pong Hardware neulink_add AllReduce kernels.

Out-of-tree wrapper around the exact production DeepSeek-V4.1-Flash compute kernels
(`attention_batched_opt` for all 6 modes + carry, `moe_opt`) and standalone `neulink_add`
for any T divisible by 4 (T in {8, 16, 32, 64, 128, 256, 2048}).

Zero modifications to upstream `npu-codebase`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import os

_REPO_ROOT = Path(__file__).resolve().parents[3]
_NPU_ROOT = Path(os.environ.get("NPU_CODEBASE_DIR", str(_REPO_ROOT.parent / "npu-codebase")))
for _p in (str(_NPU_ROOT / "axnn"), str(_NPU_ROOT / "ax-kernels"), str(_REPO_ROOT)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.common import publish
from models.deepseek_v4_1_flash.kernels.attention_batched_opt import attention_batched_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt

CHIP_NUM = 4
PAIRS_01_23 = {0: 1, 1: 0, 2: 3, 3: 2}
PAIRS_03_12 = {0: 3, 3: 0, 1: 2, 2: 1}

EVEN_SIG_NAMES = ("even_s1_b", "even_s1_a", "even_s2_b", "even_s2_a")
ODD_SIG_NAMES = ("odd_s1_b", "odd_s1_a", "odd_s2_b", "odd_s2_a")
ALL_SIG_NAMES = EVEN_SIG_NAMES + ODD_SIG_NAMES


def _emit_chunked_get_acc_put(owned, peer: int, chunk_rows: int | None):
    """Emit shmem_get_accumulate + shmem_put on `owned`, optionally chunked by rows."""
    n_rows = owned.shape[0]
    if chunk_rows is None or n_rows <= chunk_rows:
        ax.parallel.shmem_get_accumulate(dst=owned, src=owned, pe=peer)
        ax.parallel.shmem_put(dst=owned, src=owned, pe=peer)
    else:
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            sub = owned[r0:r1, :]
            ax.parallel.shmem_get_accumulate(dst=sub, src=sub, pe=peer)
            ax.parallel.shmem_put(dst=sub, src=sub, pe=peer)


def neulink_all_reduce_pingpong_bf16(
    partial,
    even_s1_b,
    even_s1_a,
    even_s2_b,
    even_s2_a,
    odd_s1_b,
    odd_s1_a,
    odd_s2_b,
    odd_s2_a,
    *,
    rank: int,
    parity: str,
    chunk_rows: int | None = None,
):
    """In-place 2-bank ping-pong BF16 neulink_add AllReduce on `partial[T, 5120]` (T % 4 == 0)."""
    assert parity in ("even", "odd"), f"Invalid parity: {parity}"
    rows = partial.shape[0]
    assert rows % 4 == 0 and rows >= 4, f"T must be divisible by 4, got {rows}"
    q = rows // 4

    # All 4 NPU cores publish their writes to `partial` and subscribe before NeuLink starts.
    publish(partial)

    # Pre-register all 4 contiguous [T/4, H] views in chip-invariant order for CRUN/BRUN.
    q0 = partial[0:q, :]
    q1 = partial[q : 2 * q, :]
    q2 = partial[2 * q : 3 * q, :]
    q3 = partial[3 * q : 4 * q, :]

    if ax.program_id(0) != 0:
        return partial

    if parity == "even":
        curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a
        prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
    else:
        curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
        prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a

    # Stream 0: Block B (rows [T/2:T]), Round 1 = PAIRS_03_12, Round 2 = PAIRS_01_23.
    # Stream 1: Block A (rows [0:T/2]), Round 1 = PAIRS_01_23, Round 2 = PAIRS_03_12.
    for (first, second), owners, rounds in (
        (
            (q2, q3),
            (0, 2),
            ((PAIRS_03_12, curr_s1_b, prev_s1_b), (PAIRS_01_23, curr_s2_b, prev_s2_b)),
        ),
        (
            (q0, q1),
            (1, 3),
            ((PAIRS_01_23, curr_s1_a, prev_s1_a), (PAIRS_03_12, curr_s2_a, prev_s2_a)),
        ),
    ):
        owned = first if rank in owners else second
        # 32B (16 x BF16) contiguous 32B-aligned anchor inside `owned` for NPU->NeuLink barrier.
        anchor = owned[0:1, :16]
        with ax.parallel.stream():
            # Local 32B self-copy (c2c_en=0) forces this subchannel to wait for ALL 4 NPU cores'
            # published writes to `partial` BEFORE firing curr_sig=1 to the peer chip!
            ax.parallel.shmem_put(dst=anchor, src=anchor, pe=rank)
            for peers, curr_sig, prev_sig in rounds:
                peer = peers[rank]
                ax.parallel.shmem_signal_update(curr_sig, 1, ax.SigOp.SET, peer)
                ax.parallel.signal_wait(curr_sig, 1)
                # Race-free in-graph local reset of previous bank's corresponding signal (c2c_en=0, val=0)
                ax.parallel.shmem_signal_update(prev_sig, 0, ax.SigOp.SET, rank)
                _emit_chunked_get_acc_put(owned, peer, chunk_rows)
                ax.parallel.shmem_signal_update(curr_sig, 2, ax.SigOp.SET, peer)
                ax.parallel.signal_wait(curr_sig, 2)

    return partial


def make_attn_tp4_fused(run_mode: ax.RunMode, dump_path: Path, parity: str = "even"):
    """Build TP=4 Attention (`attention_batched_opt` or `_carry`) + fused 2-bank ping-pong `neulink_add`."""
    assert parity in ("even", "odd")

    @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=dump_path)
    def attn_tp4_fused(
        residual,
        incoming_pre,
        positions,
        cos,
        sin,
        swa_base,
        swa_write_dest,
        main_base,
        pair_a_idx,
        pair_b_idx,
        main_write_dest,
        ccos,
        csin,
        hc,
        hc_scale,
        base,
        gain,
        norm,
        wqa,
        sqa,
        nq,
        wqb,
        sqb,
        wkv,
        skv,
        nkv,
        woa,
        soa,
        wob,
        sob,
        sink,
        wc,
        sc,
        wg,
        sg,
        nc,
        wk,
        sk,
        nk,
        wi,
        si,
        wh,
        sh,
        swa,
        swa_scale,
        main,
        main_scale,
        index,
        index_scale,
        selected,
        blocks,
        partial,
        post,
        comb,
        next_pre,
        mode,
        ratio,
        cap_per_seq=4096,
        valid_lengths=None,
        prev_branch=None,
        prev_post=None,
        prev_comb=None,
        residual_out=None,
        carry_pool=None,
        verify_carry=None,
        opt_prefetch_proj=True,
        opt_proj_slab=256,
        even_s1_b=None,
        even_s1_a=None,
        even_s2_b=None,
        even_s2_a=None,
        odd_s1_b=None,
        odd_s1_a=None,
        odd_s2_b=None,
        odd_s2_a=None,
        chip_id: int = 0,
    ):
        attention_batched_opt.func(
            residual=residual,
            incoming_pre=incoming_pre,
            positions=positions,
            cos=cos,
            sin=sin,
            swa_base=swa_base,
            swa_write_dest=swa_write_dest,
            main_base=main_base,
            pair_a_idx=pair_a_idx,
            pair_b_idx=pair_b_idx,
            main_write_dest=main_write_dest,
            ccos=ccos,
            csin=csin,
            hc=hc,
            hc_scale=hc_scale,
            base=base,
            gain=gain,
            norm=norm,
            wqa=wqa,
            sqa=sqa,
            nq=nq,
            wqb=wqb,
            sqb=sqb,
            wkv=wkv,
            skv=skv,
            nkv=nkv,
            woa=woa,
            soa=soa,
            wob=wob,
            sob=sob,
            sink=sink,
            wc=wc,
            sc=sc,
            wg=wg,
            sg=sg,
            nc=nc,
            wk=wk,
            sk=sk,
            nk=nk,
            wi=wi,
            si=si,
            wh=wh,
            sh=sh,
            swa=swa,
            swa_scale=swa_scale,
            main=main,
            main_scale=main_scale,
            index=index,
            index_scale=index_scale,
            selected=selected,
            blocks=blocks,
            partial=partial,
            post=post,
            comb=comb,
            next_pre=next_pre,
            mode=mode,
            ratio=ratio,
            cap_per_seq=cap_per_seq,
            valid_lengths=valid_lengths,
            prev_branch=prev_branch,
            prev_post=prev_post,
            prev_comb=prev_comb,
            residual_out=residual_out,
            carry_pool=carry_pool,
            verify_carry=verify_carry,
            opt_prefetch_proj=opt_prefetch_proj,
            opt_proj_slab=opt_proj_slab,
        )
        neulink_all_reduce_pingpong_bf16(
            partial,
            even_s1_b,
            even_s1_a,
            even_s2_b,
            even_s2_a,
            odd_s1_b,
            odd_s1_a,
            odd_s2_b,
            odd_s2_a,
            rank=chip_id,
            parity=parity,
        )
        return partial, next_pre, post, comb, residual_out

    return attn_tp4_fused


def make_moe_ep4_fused(run_mode: ax.RunMode, dump_path: Path, parity: str = "odd"):
    """Build EP=4 MoE (`moe_opt`) + fused 2-bank ping-pong `neulink_add`."""
    assert parity in ("even", "odd")

    @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=dump_path)
    def moe_ep4_fused(
        residual,
        incoming_pre,
        valid,
        hc,
        hc_scale,
        base,
        gain,
        norm,
        router_shared_gate_up,
        router_shared_scale,
        bias,
        shared_down,
        shared_down_scale,
        expert_gate_up,
        expert_gate_up_scale,
        expert_down,
        expert_down_scale,
        partial,
        post,
        comb,
        next_pre,
        rank=0,
        tmp_x=None,
        prev_branch=None,
        prev_post=None,
        prev_comb=None,
        residual_out=None,
        opt_k_prefetch: bool = False,
        opt_k_prefetch_routed: bool = False,
        opt_tiled_mhc: bool = False,
        opt_lanes16: bool = False,
        opt_lanes32: bool = True,
        opt_mhc_ksplit: bool | None = None,
        opt_merge_down_spans: bool | None = None,
        opt_prune_ratio: float = 0.0,
        top_k: int = 6,
        router_bf16=None,
        even_s1_b=None,
        even_s1_a=None,
        even_s2_b=None,
        even_s2_a=None,
        odd_s1_b=None,
        odd_s1_a=None,
        odd_s2_b=None,
        odd_s2_a=None,
        chip_id: int = 0,
    ):
        moe_opt.func(
            residual=residual,
            incoming_pre=incoming_pre,
            valid=valid,
            hc=hc,
            hc_scale=hc_scale,
            base=base,
            gain=gain,
            norm=norm,
            router_shared_gate_up=router_shared_gate_up,
            router_shared_scale=router_shared_scale,
            bias=bias,
            shared_down=shared_down,
            shared_down_scale=shared_down_scale,
            expert_gate_up=expert_gate_up,
            expert_gate_up_scale=expert_gate_up_scale,
            expert_down=expert_down,
            expert_down_scale=expert_down_scale,
            partial=partial,
            post=post,
            comb=comb,
            next_pre=next_pre,
            rank=rank,
            tmp_x=tmp_x,
            prev_branch=prev_branch,
            prev_post=prev_post,
            prev_comb=prev_comb,
            residual_out=residual_out,
            opt_k_prefetch=opt_k_prefetch,
            opt_k_prefetch_routed=opt_k_prefetch_routed,
            opt_tiled_mhc=opt_tiled_mhc,
            opt_lanes16=opt_lanes16,
            opt_lanes32=opt_lanes32,
            opt_mhc_ksplit=opt_mhc_ksplit,
            opt_merge_down_spans=opt_merge_down_spans,
            opt_prune_ratio=opt_prune_ratio,
            top_k=top_k,
            router_bf16=router_bf16,
        )
        neulink_all_reduce_pingpong_bf16(
            partial,
            even_s1_b,
            even_s1_a,
            even_s2_b,
            even_s2_a,
            odd_s1_b,
            odd_s1_a,
            odd_s2_b,
            odd_s2_a,
            rank=chip_id,
            parity=parity,
        )
        return partial, next_pre, post, comb, residual_out

    return moe_ep4_fused


def make_standalone_neulink_add(
    run_mode: ax.RunMode,
    dump_path: Path,
    parity: str,
    chunk_rows: int | None = None,
):
    """Build standalone 2-bank ping-pong BF16 `neulink_add` AllReduce for any T % 4 == 0.

    Matches `p1_stage1/p1_allreduce_bf16.py` exactly (`buffer` [T, 5120] BF16, 8 signal slots,
    and 64B `local_in`/`local_out` dummy compute anchor required by AX8860 serializer).
    """
    assert parity in ("even", "odd")

    @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=dump_path)
    def standalone_neulink_add_bf16(
        buffer,
        even_s1_b,
        even_s1_a,
        even_s2_b,
        even_s2_a,
        odd_s1_b,
        odd_s1_a,
        odd_s2_b,
        odd_s2_a,
        rank,
        local_in=None,
        local_out=None,
    ):
        rows = buffer.shape[0]
        assert rows % 4 == 0 and rows >= 4, f"T must be divisible by 4, got {rows}"
        q = rows // 4

        if parity == "even":
            curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a
            prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
        else:
            curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
            prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a

        # Pre-register all 4 contiguous [T/4, 5120] views in chip-invariant order.
        q0 = buffer[0:q, :]
        q1 = buffer[q : 2 * q, :]
        q2 = buffer[2 * q : 3 * q, :]
        q3 = buffer[3 * q : 4 * q, :]

        for (first, second), owners, rounds in (
            (
                (q2, q3),
                (0, 2),
                ((PAIRS_03_12, curr_s1_b, prev_s1_b), (PAIRS_01_23, curr_s2_b, prev_s2_b)),
            ),
            (
                (q0, q1),
                (1, 3),
                ((PAIRS_01_23, curr_s1_a, prev_s1_a), (PAIRS_03_12, curr_s2_a, prev_s2_a)),
            ),
        ):
            owned = first if rank in owners else second
            with ax.parallel.stream():
                for peers, curr_sig, prev_sig in rounds:
                    peer = peers[rank]
                    ax.parallel.shmem_signal_update(curr_sig, 1, ax.SigOp.SET, peer)
                    ax.parallel.signal_wait(curr_sig, 1)
                    ax.parallel.shmem_signal_update(prev_sig, 0, ax.SigOp.SET, rank)
                    _emit_chunked_get_acc_put(owned, peer, chunk_rows)
                    ax.parallel.shmem_signal_update(curr_sig, 2, ax.SigOp.SET, peer)
                    ax.parallel.signal_wait(curr_sig, 2)

        if local_out is not None:
            ax.dsl.store(ax.dsl.load(local_in), r=local_out)
        return local_out

    return standalone_neulink_add_bf16
