import os
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.minimax_h3.kernels import (
    HEAD_DIM,
    HEAD_CNT,
    QUERY_GROUP_TILE,
    QUERY_STATE_TILE,
    _scalar_i32,
    _scalar_u32,
    _project_attention_output,
)
from sgl_kernel_axera.minimax_h3.dense_attn_kernel import (
    HIDDEN_CHANNEL_TILE,
    _init_online_attention_state,
    _online_attention_merge_head_group_wide,
    _online_attention_merge_pair_update,
    _token_indices,
    _tail_column_penalty,
    _normalize_attention_state,
    _combined_indices_tile,
    _load_token_rows,
    _store_token_rows,
)
from sgl_kernel_axera.minimax_h3.projection import (
    FP8_BLOCK_SIZE,
    is_fp8_projection_weight as _is_fp8_projection_weight,
    projection_scale_rows as _projection_scale_rows,
)


def _can_use_fast_fp8_oproj(out_weight, out_scale, out_scale2, hidden_size, head_count, head_dim, core_num):
    """Return True when the self-first M=512 FP8 per-row O-projection fast path is exact and valid."""
    if out_scale2 is not None or out_scale is None:
        return False
    if not _is_fp8_projection_weight(out_weight, out_scale):
        return False
    # Require per-row FP8 scales (scale_output_block_size == 1) so each core owns an exact
    # hidden_size // core_num shard (e.g. 1344 channels for hidden=5376, core_num=4).
    if out_scale.shape[0] != out_weight.shape[0]:
        return False
    if hidden_size % core_num != 0 or head_count % core_num != 0:
        return False
    s_ic = (head_count // core_num) * head_dim
    if s_ic % (2 * FP8_BLOCK_SIZE) != 0:
        return False
    return True


def _project_attention_output_fast_fp8(
    *,
    attention_workspace,
    local_outs,
    out_weight,
    out_scale,
    output,
    core_id,
    core_num,
    token_count,
    hidden_size,
    head_count,
    head_dim,
    combined_indices,
    residual_source,
    residual_gate,
    residual_output,
    out_lora,
):
    """Self-first single-pass M=512 FP8+LoRA O-projection for attention_29604.

    1. Publishes ``attention_workspace`` and immediately projects ``source_core == core_id``
       directly from local OCM ``local_outs`` BEFORE calling ``axd.sub(attention_workspace)``,
       hiding the cross-core sync barrier and eliminating 1/4 of attention workspace DDR loads.
    2. Runs a single M=512 pass (halving out_weight/LoRA DDR reads vs 2x256) while slicing
       activations per IC half (896 channels = 7 heads) to keep peak OCM well below 4 MiB.
    3. Uses one full OC shard (1344 channels) per wave and single-shot LoRA B accumulation,
       reading remote cores in rotated order ``(core_id + 1..core_num-1) % core_num``.
    """
    per_core_oc = hidden_size // core_num
    output_rows = slice(core_id * per_core_oc, (core_id + 1) * per_core_oc)
    s_heads = head_count // core_num
    s_ic = s_heads * head_dim
    ic_tile = s_ic // 2 if (s_ic // 2) % FP8_BLOCK_SIZE == 0 and (s_ic // 2) % head_dim == 0 else FP8_BLOCK_SIZE * 4
    oc_tile = per_core_oc if per_core_oc * ic_tile <= 1344 * 896 else min(per_core_oc, 672)

    if core_num > 1:
        axd.pub(attention_workspace)

    projected = ax.dsl.create_tensor((token_count, per_core_oc), dtype=attention_workspace.dtype)
    out_t = None
    if out_lora is not None:
        out_t = ax.dsl.create_tensor((token_count, out_lora[0].shape[0]), dtype=attention_workspace.dtype)

    core_order = [(core_id + off) % core_num for off in range(core_num)]
    for step_idx, source_core in enumerate(core_order):
        if step_idx == 1 and core_num > 1:
            axd.sub(attention_workspace)

        s_h0 = source_core * s_heads
        s_cols = slice(s_h0 * head_dim, (s_h0 + s_heads) * head_dim)
        src_scale = _projection_scale_rows(out_weight, out_scale, output_rows)[
            :, s_cols.start // FP8_BLOCK_SIZE : s_cols.stop // FP8_BLOCK_SIZE
        ]
        w_sub = out_weight[output_rows, s_cols]
        first_core = step_idx == 0

        for ic0 in range(0, s_ic, ic_tile):
            ic1 = min(ic0 + ic_tile, s_ic)
            h_rel0 = ic0 // head_dim
            h_rel1 = ic1 // head_dim
            if source_core == core_id:
                if isinstance(local_outs, (tuple, list)):
                    src_part = ax.dsl.concat(
                        local_outs[0][:, h_rel0:h_rel1, :],
                        local_outs[1][:, h_rel0:h_rel1, :],
                        dim=0,
                    ).reshape(token_count, ic1 - ic0)
                else:
                    src_part = local_outs[:, h_rel0:h_rel1, :].reshape(token_count, ic1 - ic0)
            else:
                src_part = ax.dsl.load(
                    attention_workspace[source_core : source_core + 1, 0:token_count, h_rel0:h_rel1, :]
                ).reshape(token_count, ic1 - ic0)

            for oc0 in range(0, per_core_oc, oc_tile):
                oc1 = min(oc0 + oc_tile, per_core_oc)
                w_tile = ax.dsl.create_tensor((oc1 - oc0, ic1 - ic0), dtype=out_weight.dtype)
                ax.dsl.load(w_sub[oc0:oc1, ic0:ic1], r=w_tile)
                s_tile = ax.dsl.load(src_scale[oc0:oc1, ic0 // FP8_BLOCK_SIZE : ic1 // FP8_BLOCK_SIZE])
                ax.dsl.matmul(
                    src_part,
                    w_tile,
                    transposed=True,
                    output_dtype=projected.dtype,
                    output_add_assign=(not first_core) or (ic0 > 0),
                    w_scale=s_tile,
                    r=projected[:, oc0:oc1],
                )
            if out_lora is not None:
                a_tile = ax.dsl.load(out_lora[0][:, s_cols.start + ic0 : s_cols.start + ic1])
                ax.dsl.matmul(
                    src_part,
                    a_tile,
                    transposed=True,
                    output_dtype=out_t.dtype,
                    output_add_assign=(not first_core) or (ic0 > 0),
                    r=out_t,
                )

    if out_lora is not None:
        b_tile = ax.dsl.load(out_lora[1][output_rows, :])
        ax.dsl.matmul(
            out_t,
            b_tile,
            transposed=True,
            output_dtype=projected.dtype,
            output_add_assign=True,
            r=projected,
        )

    parameter_indices = _combined_indices_tile(combined_indices, None, 0, token_count)
    for local_start in range(0, per_core_oc, HIDDEN_CHANNEL_TILE):
        local_end = min(local_start + HIDDEN_CHANNEL_TILE, per_core_oc)
        local_channels = slice(local_start, local_end)
        channels = slice(output_rows.start + local_start, output_rows.start + local_end)
        residual = _load_token_rows(residual_source[:, channels], None, 0, token_count)
        gate = ax.dsl.index_select(residual_gate[:, channels], parameter_indices, dim=0)
        gated = ax.dsl.mul(projected[:, local_channels], gate, output_dtype=residual_source.dtype)
        result = ax.dsl.add(residual, gated, output_dtype=residual_source.dtype)
        _store_token_rows(residual_output[:, channels], result, None, 0, token_count)

    ax.dsl.store(r=output[0:token_count, output_rows], x=projected)
    return output


@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "BRUN")), enable_cache=True)
def attention_29604(
    q_chunk,
    k_workspace,
    v_workspace,
    range_stop,
    range_step,
    segment_offset,
    valid_len,
    tail_offset,
    x,
    combined_indices,
    gate_msa,
    out_weight,
    out_scale,
    out_scale2,
    attention_workspace,
    residual_workspace,
    attention_output,
    out_lora_a=None,
    out_lora_b=None,
):
    """Fused attention and output projection for one 29604-token packed sequence.

    Scans 57 complete 512-token KV pages in 3x19-page iterations (zero peel) plus
    the masked 420-row tail page (bit-exact ``attention_workspace``), then runs
    self-first M=512 FP8+LoRA output projection and gated residual fusion.
    """
    out_lora = None if out_lora_a is None else (out_lora_a, out_lora_b)
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    local_heads = q_chunk.shape[2]
    assert q_chunk.shape[1] == QUERY_GROUP_TILE

    # 3 iterations x 19 pages = 57 complete pages (29,184 tokens), zero peel,
    # followed by 1 masked 420-row tail page (total 29,604 valid tokens).
    loop_stop = _scalar_i32(57 * 512, "u19_stop")
    loop_step = _scalar_i32(19 * 512, "u19_step")
    segment_offset = ax.dsl.load(segment_offset)
    valid_len = ax.dsl.load(valid_len)
    tail_offset = ax.dsl.load(tail_offset)
    block_stride = _scalar_i32(1, "stream_kv_range_stride")

    k_ws = k_workspace[core_id : core_id + 1, :, :, :].reshape(local_heads, k_workspace.shape[2], HEAD_DIM)
    v_ws = v_workspace[core_id : core_id + 1, :, :, :].reshape(local_heads, v_workspace.shape[2], HEAD_DIM)

    q_len = QUERY_GROUP_TILE
    # Unified M=512 SHOCM+private-OCM Q staging: 10/14 Q heads live in zero-sync per-core
    # SHARED_OCM (5.0 MiB <= 6 MiB) and 4/14 in private OCM, halving QK/PV launches and
    # eliminating the 2x256 O-projection concat while keeping the 3x19 zero-peel KV loop.
    shocm_heads = min(local_heads, (5 * 1024 * 1024) // max(core_num * q_len * HEAD_DIM * 2, 1))
    shocm_heads = (shocm_heads // 2) * 2
    use_m512_shocm = bool(
        core_num > 1
        and local_heads >= 4
        and local_heads % 2 == 0
        and shocm_heads >= 2
        and (local_heads - shocm_heads) % 2 == 0
    )

    if use_m512_shocm:
        q_sh = ax.dsl.create_tensor(
            (core_num, shocm_heads, q_len, HEAD_DIM),
            q_chunk.dtype,
            ax.MemoryType.SHARED_OCM,
            name="q29604_shocm",
        )
        q_tok_hi = ax.dsl.load(q_chunk[core_id : core_id + 1, :, :shocm_heads, :].reshape(q_len, shocm_heads, HEAD_DIM))
        q_hi_t = ax.dsl.transpose(q_tok_hi, perm=(1, 0, 2))
        ax.dsl.move(q_hi_t, r=q_sh[core_id : core_id + 1].reshape(shocm_heads, q_len, HEAD_DIM))
        q_hi = q_sh[core_id : core_id + 1].reshape(shocm_heads, q_len, HEAD_DIM)

        rem_heads = local_heads - shocm_heads
        q_lo = (
            ax.dsl.transpose(
                ax.dsl.load(q_chunk[core_id : core_id + 1, :, shocm_heads:, :].reshape(q_len, rem_heads, HEAD_DIM)),
                perm=(1, 0, 2),
            )
            if rem_heads > 0
            else None
        )
        max_s, norm_s, acc_s = _init_online_attention_state(local_heads, q_len, HEAD_DIM)

        def _merge_all_m512(q_hi_b, q_lo_b, k_b, v_b, b_idx, m_b, n_b, a_b, tail_penalty=None, write_max=True):
            for head_start in range(0, local_heads, 2):
                head_end = head_start + 2
                h_sl = slice(head_start, head_end)
                k_grp = ax.dsl.index_select(k_b[h_sl], b_idx, dim=1)
                v_grp = ax.dsl.index_select(v_b[h_sl], b_idx, dim=1)
                q_grp = (
                    q_hi_b[head_start:head_end]
                    if head_start < shocm_heads
                    else q_lo_b[head_start - shocm_heads : head_end - shocm_heads]
                )
                updated_max, _, _ = _online_attention_merge_head_group_wide(
                    q_grp,
                    k_grp,
                    v_grp,
                    m_b[h_sl],
                    n_b[h_sl],
                    a_b[h_sl],
                    1.0,
                    tail_penalty=tail_penalty,
                )
                if write_max:
                    ax.dsl.move(updated_max, r=m_b[h_sl])

        if q_lo is not None:

            def body_m512(index, q_hi_b, q_lo_b, k_b, v_b, m_b, n_b, a_b, seg_off, blk_str):
                offset = ax.dsl.add(ax.dsl.mul(index, blk_str, output_dtype=ax.uint32), seg_off)
                for page in range(19):
                    po = ax.dsl.add(offset, _scalar_u32(page * 512, "u19_off"))
                    bi = _token_indices(po, 512, "u19_idx")
                    _merge_all_m512(q_hi_b, q_lo_b, k_b, v_b, bi, m_b, n_b, a_b)
                return q_hi_b, q_lo_b, k_b, v_b, m_b, n_b, a_b, seg_off, blk_str

            res = ax.dsl.range(
                ax.dsl.zeros((1,), dtype=ax.int32),
                ax.dsl.zeros((1,), dtype=ax.int32),
                loop_stop,
                loop_step,
                body_m512,
                q_hi,
                q_lo,
                k_ws,
                v_ws,
                max_s,
                norm_s,
                acc_s,
                segment_offset,
                block_stride,
            )
            max_s, norm_s, acc_s = res[4], res[5], res[6]
        else:

            def body_m512_hi(index, q_hi_b, k_b, v_b, m_b, n_b, a_b, seg_off, blk_str):
                offset = ax.dsl.add(ax.dsl.mul(index, blk_str, output_dtype=ax.uint32), seg_off)
                for page in range(19):
                    po = ax.dsl.add(offset, _scalar_u32(page * 512, "u19_off"))
                    bi = _token_indices(po, 512, "u19_idx")
                    _merge_all_m512(q_hi_b, None, k_b, v_b, bi, m_b, n_b, a_b)
                return q_hi_b, k_b, v_b, m_b, n_b, a_b, seg_off, blk_str

            res = ax.dsl.range(
                ax.dsl.zeros((1,), dtype=ax.int32),
                ax.dsl.zeros((1,), dtype=ax.int32),
                loop_stop,
                loop_step,
                body_m512_hi,
                q_hi,
                k_ws,
                v_ws,
                max_s,
                norm_s,
                acc_s,
                segment_offset,
                block_stride,
            )
            max_s, norm_s, acc_s = res[3], res[4], res[5]

        tail_indices = _token_indices(tail_offset, 512, "grouped_attn_k_tail")
        _merge_all_m512(
            q_hi,
            q_lo,
            k_ws,
            v_ws,
            tail_indices,
            max_s,
            norm_s,
            acc_s,
            tail_penalty=_tail_column_penalty(tail_offset, valid_len),
            write_max=False,
        )

        local_out_payload = _normalize_attention_state(acc_s, norm_s, q_chunk.dtype)
        ax.dsl.store(
            r=attention_workspace[core_id : core_id + 1, 0:q_len, :, :].reshape(q_len, local_heads, HEAD_DIM),
            x=local_out_payload,
        )
    else:
        q0 = ax.dsl.transpose(
            ax.dsl.load(
                q_chunk[core_id : core_id + 1, :QUERY_STATE_TILE, :, :].reshape(QUERY_STATE_TILE, local_heads, HEAD_DIM)
            ),
            perm=(1, 0, 2),
        )
        q1 = ax.dsl.transpose(
            ax.dsl.load(
                q_chunk[core_id : core_id + 1, QUERY_STATE_TILE:, :, :].reshape(QUERY_STATE_TILE, local_heads, HEAD_DIM)
            ),
            perm=(1, 0, 2),
        )
        max0, norm0, acc0 = _init_online_attention_state(local_heads, QUERY_STATE_TILE, HEAD_DIM)
        max1, norm1, acc1 = _init_online_attention_state(local_heads, QUERY_STATE_TILE, HEAD_DIM)

        def body(index, q0, q1, k_ws, v_ws, max0, max1, norm0, norm1, acc0, acc1, segment_offset, block_stride):
            offset = ax.dsl.add(ax.dsl.mul(index, block_stride, output_dtype=ax.uint32), segment_offset)
            for page in range(19):
                po = ax.dsl.add(offset, _scalar_u32(page * 512, "u19_off"))
                bi = _token_indices(po, 512, "u19_idx")
                r = _online_attention_merge_pair_update(
                    q0, q1, k_ws, v_ws, bi, max0, max1, norm0, norm1, acc0, acc1, 1.0, head_group_tile=2
                )
                max0, max1 = r.max_states
                norm0, norm1 = r.normalizers
                acc0, acc1 = r.accumulators
            return q0, q1, k_ws, v_ws, max0, max1, norm0, norm1, acc0, acc1, segment_offset, block_stride

        res = ax.dsl.range(
            ax.dsl.zeros((1,), dtype=ax.int32),
            ax.dsl.zeros((1,), dtype=ax.int32),
            loop_stop,
            loop_step,
            body,
            q0,
            q1,
            k_ws,
            v_ws,
            max0,
            max1,
            norm0,
            norm1,
            acc0,
            acc1,
            segment_offset,
            block_stride,
        )
        max0, max1, norm0, norm1, acc0, acc1 = res[4:10]

        tail_indices = _token_indices(tail_offset, 512, "grouped_attn_k_tail")
        tail_res = _online_attention_merge_pair_update(
            q0,
            q1,
            k_ws,
            v_ws,
            tail_indices,
            max0,
            max1,
            norm0,
            norm1,
            acc0,
            acc1,
            1.0,
            head_group_tile=2,
            tail_penalty=_tail_column_penalty(tail_offset, valid_len),
            write_maximum=False,
        )

        local_outs = []
        for state_idx, (acc, nrm) in enumerate(zip(tail_res.accumulators, tail_res.normalizers)):
            sl = slice(state_idx * QUERY_STATE_TILE, (state_idx + 1) * QUERY_STATE_TILE)
            normed = _normalize_attention_state(acc, nrm, q_chunk.dtype)
            local_outs.append(normed)
            ax.dsl.store(
                r=attention_workspace[core_id : core_id + 1, sl, :, :].reshape(QUERY_STATE_TILE, local_heads, HEAD_DIM),
                x=normed,
            )
        local_out_payload = tuple(local_outs)

    if _can_use_fast_fp8_oproj(out_weight, out_scale, out_scale2, x.shape[1], HEAD_CNT, HEAD_DIM, core_num):
        _project_attention_output_fast_fp8(
            attention_workspace=attention_workspace,
            local_outs=local_out_payload,
            out_weight=out_weight,
            out_scale=out_scale,
            output=attention_output,
            core_id=core_id,
            core_num=core_num,
            token_count=QUERY_GROUP_TILE,
            hidden_size=x.shape[1],
            head_count=HEAD_CNT,
            head_dim=HEAD_DIM,
            combined_indices=combined_indices,
            residual_source=x,
            residual_gate=gate_msa,
            residual_output=residual_workspace,
            out_lora=out_lora,
        )
    else:
        _project_attention_output(
            attention_workspace=attention_workspace,
            out_weight=out_weight,
            out_scale=out_scale,
            out_scale2=out_scale2,
            output=attention_output,
            core_id=core_id,
            core_num=core_num,
            token_count=QUERY_GROUP_TILE,
            hidden_size=x.shape[1],
            head_count=HEAD_CNT,
            head_dim=HEAD_DIM,
            combined_indices=combined_indices,
            residual_source=x,
            residual_gate=gate_msa,
            residual_output=residual_workspace,
            dynamic=False,
            out_lora=out_lora,
        )
    return attention_workspace, residual_workspace, attention_output
