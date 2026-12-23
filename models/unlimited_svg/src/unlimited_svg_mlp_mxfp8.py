"""Clean 4-core MXFP8 (E4M3 + per-32 E8M0) Dense MLP for Unlimited-SVG Layer 0 (H=1280, I=6912).

Uses exact HF FP32 RMSNorm, single-barrier SHOCM intermediate broadcast, FP32 IC accumulation,
and MXFP8 weights (w: fp8_e4m3, w_scale: mxe8m0, group=32). Works for T=1, 64, 256, 1024.
"""
from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.models.bank_access import load_tile, store_tile


def dense_mlp_mxfp8(
    x,
    *,
    w_norm,
    w1,
    w_scale1,
    w2,
    w_scale2,
    w3,
    w_scale3,
    output,
    tile_size=64,
    eps=1e-6,
    banks=None,
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4, "dense_mlp_mxfp8 requires 4 cores"

    batch_size, seq_len, hidden_size = x.shape
    token_count = batch_size * seq_len
    x_flat = x.reshape(token_count, hidden_size)
    out_flat = output.reshape(token_count, hidden_size)

    intermediate_size = w1.shape[0]
    assert intermediate_size % core_num == 0 and hidden_size % core_num == 0
    assert hidden_size % 32 == 0 and intermediate_size % 32 == 0
    inter_per_core = intermediate_size // core_num
    hidden_per_core = hidden_size // core_num

    inter_start = core_id * inter_per_core
    h_start = core_id * hidden_per_core
    h_slice = slice(h_start, h_start + hidden_per_core)

    w_norm_local = load_tile(w_norm[h_slice], banks=banks)
    tok_tile = min(token_count, min(int(tile_size), 64))
    fc_ic_tile = hidden_size if token_count == 1 else (640 if hidden_size % 640 == 0 else 512)
    fc_oc_tile = 512 if (token_count == 1 and inter_per_core % 512 == 0) else 256
    down_ic_tile = 1728 if (token_count == 1 and intermediate_size % 1728 == 0) else (768 if intermediate_size % 768 == 0 else 512)

    for t0 in range(0, token_count, tok_tile):
        t1 = min(token_count, t0 + tok_tile)
        tm = t1 - t0
        t_slice = slice(t0, t1)

        if x.memory_type == ax.MemoryType.DDR:
            x_local = load_tile(x_flat[t_slice, h_slice], banks=banks)
        else:
            x_local = ax.dsl.create_tensor((tm, hidden_per_core), x_flat.dtype)
            ax.dsl.move(x_flat[t_slice, h_slice], r=x_local)

        # 4-core FP32 RMSNorm (exact HF DeepseekV2RMSNorm)
        sq_shared = ax.dsl.create_tensor(
            (core_num, tm, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"mlp_mx8_sq_{t0}"
        )
        ax.dsl.sum(
            ax.dsl.mul(x_local, x_local, output_dtype=ax.fp32),
            dim=-1,
            keepdim=True,
            output_dtype=ax.fp32,
            r=sq_shared[core_id : core_id + 1].reshape(tm, 1),
        )
        axd.pub(sq_shared)
        axd.sub(sq_shared)

        sq_sum = sq_shared[0:1].reshape(tm, 1)
        for owner in range(1, core_num):
            sq_sum = ax.dsl.add(sq_sum, sq_shared[owner : owner + 1].reshape(tm, 1))
        rms = ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.div(sq_sum, ax.dsl.full((1,), ax.fp32, hidden_size), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, eps),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        )

        x_norm_shared = ax.dsl.create_tensor(
            (tm, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"mlp_mx8_norm_{t0}"
        )
        norm_local = ax.dsl.div(x_local, rms, output_dtype=ax.bf16)
        w_norm_bf16 = ax.dsl.cast(w_norm_local, dtype=ax.bf16)
        ax.dsl.mul(norm_local, w_norm_bf16, output_dtype=ax.bf16, r=x_norm_shared[:, h_slice])
        axd.pub(x_norm_shared)
        axd.sub(x_norm_shared)

        # Gate & Up projections -> broadcast activated intermediate [tm, I_DENSE] in SHOCM
        mul_shared = ax.dsl.create_tensor(
            (tm, intermediate_size), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"mlp_mx8_act_{t0}"
        )
        for oc0 in range(0, inter_per_core, fc_oc_tile):
            oc1 = min(inter_per_core, oc0 + fc_oc_tile)
            ht = oc1 - oc0
            g_oc = slice(inter_start + oc0, inter_start + oc1)
            r1 = ax.dsl.create_tensor((tm, ht), ax.fp32)
            r2 = ax.dsl.create_tensor((tm, ht), ax.fp32)
            for ic0 in range(0, hidden_size, fc_ic_tile):
                ic1 = min(hidden_size, ic0 + fc_ic_tile)
                ic_sl = slice(ic0, ic1)
                sc_sl = slice(ic0 // 32, ic1 // 32)
                w1_t = load_tile(w1[g_oc, ic_sl], banks=banks)
                s1_t = load_tile(w_scale1[g_oc, sc_sl], banks=banks)
                ax.dsl.matmul(
                    x_norm_shared[:, ic_sl],
                    w1_t,
                    w_scale=s1_t,
                    transposed=True,
                    output_dtype=ax.fp32,
                    output_add_assign=(ic0 > 0),
                    r=r1,
                )
                w2_t = load_tile(w2[g_oc, ic_sl], banks=banks)
                s2_t = load_tile(w_scale2[g_oc, sc_sl], banks=banks)
                ax.dsl.matmul(
                    x_norm_shared[:, ic_sl],
                    w2_t,
                    w_scale=s2_t,
                    transposed=True,
                    output_dtype=ax.fp32,
                    output_add_assign=(ic0 > 0),
                    r=r2,
                )
            r1_bf16 = ax.dsl.cast(r1, dtype=ax.bf16)
            r2_bf16 = ax.dsl.cast(r2, dtype=ax.bf16)
            ax.dsl.mul(
                ax.dsl.silu(r1_bf16, output_dtype=ax.bf16),
                r2_bf16,
                output_dtype=ax.bf16,
                r=mul_shared[:, g_oc],
            )
        axd.pub(mul_shared)
        axd.sub(mul_shared)

        # Down projection: each core directly computes its owned hidden shard [tm, H/4] in FP32
        down_owned = ax.dsl.create_tensor((tm, hidden_per_core), ax.fp32)
        for ic0 in range(0, intermediate_size, down_ic_tile):
            ic1 = min(intermediate_size, ic0 + down_ic_tile)
            w3_t = load_tile(w3[h_slice, ic0:ic1], banks=banks)
            s3_t = load_tile(w_scale3[h_slice, ic0 // 32 : ic1 // 32], banks=banks)
            ax.dsl.matmul(
                mul_shared[:, ic0:ic1],
                w3_t,
                w_scale=s3_t,
                transposed=True,
                output_dtype=ax.fp32,
                output_add_assign=(ic0 > 0),
                r=down_owned,
            )

        res_bf16 = ax.dsl.add(ax.dsl.cast(down_owned, dtype=ax.bf16), x_local, output_dtype=ax.bf16)
        if output.memory_type == ax.MemoryType.DDR:
            store_tile(r=out_flat[t_slice, h_slice], x=res_bf16, banks=banks)
        else:
            ax.dsl.move(res_bf16, r=out_flat[t_slice, h_slice])

    return output
