"""Clean 4-core NVFP8 (E4M3 + per-32 E4M3 + FP32 scale2) MoE kernel for Unlimited-SVG."""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.models.bank_access import gather_rows, load_tile, store_tile


def _rmsnorm_4core(x_local, w_norm_local, hidden_size, eps, core_id, core_num, name_prefix):
    m = x_local.shape[0]
    width = x_local.shape[1]
    hs = slice(core_id * width, (core_id + 1) * width)

    sq_shared = ax.dsl.create_tensor(
        (core_num, m, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sq"
    )
    ax.dsl.sum(
        ax.dsl.mul(x_local, x_local, output_dtype=ax.fp32),
        dim=-1,
        keepdim=True,
        output_dtype=ax.fp32,
        r=sq_shared[core_id : core_id + 1].reshape(m, 1),
    )
    axd.pub(sq_shared)
    axd.sub(sq_shared)

    sq_sum = sq_shared[0:1].reshape(m, 1)
    for owner in range(1, core_num):
        sq_sum = ax.dsl.add(sq_sum, sq_shared[owner : owner + 1].reshape(m, 1))
    rms = ax.dsl.sqrt(
        ax.dsl.add(
            ax.dsl.div(sq_sum, ax.dsl.full((1,), ax.fp32, hidden_size), output_dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, eps),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )

    x_norm_shared = ax.dsl.create_tensor(
        (m, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_norm"
    )
    norm_local = ax.dsl.div(x_local, rms, output_dtype=ax.bf16)
    w_norm_bf16 = ax.dsl.cast(w_norm_local, dtype=ax.bf16)
    ax.dsl.mul(norm_local, w_norm_bf16, output_dtype=ax.bf16, r=x_norm_shared[:, hs])
    axd.pub(x_norm_shared)
    axd.sub(x_norm_shared)
    return x_norm_shared


def _nvfp8_linear_ocm(x, w_ocm, s_ocm, s2_ocm, *, ic_tile=640, output_dtype=ax.bf16):
    m, k = x.shape
    n = w_ocm.shape[0]
    acc = ax.dsl.create_tensor((m, n), ax.fp32)
    for ic0 in range(0, k, ic_tile):
        ic1 = min(k, ic0 + ic_tile)
        ax.dsl.matmul(
            x[:, ic0:ic1],
            w_ocm[:, ic0:ic1],
            w_scale=s_ocm[:, ic0 // 32 : ic1 // 32],
            transposed=True,
            output_dtype=ax.fp32,
            output_add_assign=(ic0 > 0),
            r=acc,
        )
    return ax.dsl.mul(acc, s2_ocm, output_dtype=output_dtype)


def _nvfp8_shared_mlp_tile(
    x_norm,
    w_sh_gate, s_sh_gate, s2_sh_gate,
    w_sh_up, s_sh_up, s2_sh_up,
    w_sh_down, s_sh_down, s2_sh_down,
    core_id,
    core_num,
    *,
    banks=None,
    name_prefix="sh",
):
    m, hidden = x_norm.shape
    si = w_sh_gate.shape[0]
    sc = si // core_num
    w_h = hidden // core_num
    hs = slice(core_id * w_h, (core_id + 1) * w_h)

    s2_g = load_tile(s2_sh_gate, banks=banks)
    s2_u = load_tile(s2_sh_up, banks=banks)
    s2_d = load_tile(s2_sh_down, banks=banks)

    act_shared = ax.dsl.create_tensor(
        (m, si), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_act"
    )
    oc_tile = sc if m == 1 else (224 if sc % 224 == 0 else min(sc, 256))
    ic_tile = hidden if m == 1 else (640 if hidden % 640 == 0 else 512)

    for oc0 in range(0, sc, oc_tile):
        oc1 = min(sc, oc0 + oc_tile)
        g_oc = slice(core_id * sc + oc0, core_id * sc + oc1)
        g_acc = ax.dsl.create_tensor((m, oc1 - oc0), ax.fp32)
        u_acc = ax.dsl.create_tensor((m, oc1 - oc0), ax.fp32)
        for ic0 in range(0, hidden, ic_tile):
            ic1 = min(hidden, ic0 + ic_tile)
            sc_sl = slice(ic0 // 32, ic1 // 32)
            wg = load_tile(w_sh_gate[g_oc, ic0:ic1], banks=banks)
            sg = load_tile(s_sh_gate[g_oc, sc_sl], banks=banks)
            ax.dsl.matmul(
                x_norm[:, ic0:ic1], wg, w_scale=sg, transposed=True, output_dtype=ax.fp32,
                output_add_assign=(ic0 > 0), r=g_acc,
            )
            wu = load_tile(w_sh_up[g_oc, ic0:ic1], banks=banks)
            su = load_tile(s_sh_up[g_oc, sc_sl], banks=banks)
            ax.dsl.matmul(
                x_norm[:, ic0:ic1], wu, w_scale=su, transposed=True, output_dtype=ax.fp32,
                output_add_assign=(ic0 > 0), r=u_acc,
            )
        g_bf = ax.dsl.mul(g_acc, s2_g, output_dtype=ax.bf16)
        u_bf = ax.dsl.mul(u_acc, s2_u, output_dtype=ax.bf16)
        ax.dsl.mul(
            ax.dsl.silu(g_bf, output_dtype=ax.bf16),
            u_bf,
            output_dtype=ax.bf16,
            r=act_shared[:, core_id * sc + oc0 : core_id * sc + oc1],
        )

    axd.pub(act_shared)
    axd.sub(act_shared)

    down_ic_tile = si if m == 1 else (448 if si % 448 == 0 else 512)
    down_acc = ax.dsl.create_tensor((m, w_h), ax.fp32)
    for ic0 in range(0, si, down_ic_tile):
        ic1 = min(si, ic0 + down_ic_tile)
        wd = load_tile(w_sh_down[hs, ic0:ic1], banks=banks)
        sd = load_tile(s_sh_down[hs, ic0 // 32 : ic1 // 32], banks=banks)
        ax.dsl.matmul(
            act_shared[:, ic0:ic1], wd, w_scale=sd, transposed=True, output_dtype=ax.fp32,
            output_add_assign=(ic0 > 0), r=down_acc,
        )
    return ax.dsl.mul(down_acc, s2_d, output_dtype=ax.bf16)


def _decode_moe_nvfp8(
    x,
    *,
    input_norm_w,
    w_route,
    w_shared_expert_mlp_gate, w_scale_shared_expert_mlp_gate, w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up, w_scale_shared_expert_mlp_up, w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down, w_scale_shared_expert_mlp_down, w_scale2_shared_expert_mlp_down,
    w_gate, w_scale_gate, w_scale2_gate,
    w_down, w_scale_down, w_scale2_down,
    output_ax,
    top_k,
    num_experts,
    norm_eps,
    add_residual,
    banks=None,
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    hidden = x.shape[-1]
    width = hidden // core_num
    hs = slice(core_id * width, (core_id + 1) * width)

    experts, _, intermediate = w_down.shape
    assert experts == num_experts
    channels = intermediate // core_num
    cs = slice(core_id * channels, (core_id + 1) * channels)

    if x.memory_type == ax.MemoryType.DDR:
        x_local = load_tile(x[:, hs], banks=banks)
    else:
        x_local = ax.dsl.create_tensor((1, width), x.dtype)
        ax.dsl.move(x[:, hs], r=x_local)

    w_norm_local = load_tile(input_norm_w[hs], banks=banks)
    x_norm = _rmsnorm_4core(x_local, w_norm_local, hidden, norm_eps, core_id, core_num, "moe_nv8_dec")

    e_per_core = num_experts // core_num
    es = slice(core_id * e_per_core, (core_id + 1) * e_per_core)
    logits = ax.dsl.create_tensor((1, num_experts), ax.fp32, ax.MemoryType.SHARED_OCM, name="moe_nv8_rlog")
    w_r = load_tile(w_route[es], banks=banks)
    ax.dsl.matmul(x_norm, w_r, transposed=True, output_dtype=ax.fp32, r=logits[:, es])
    axd.pub(logits)
    axd.sub(logits)

    probs = ax.dsl.softmax(logits, dim=-1, output_dtype=ax.fp32)
    route_weights, selected_ids = ax.dsl.topk(probs, k=top_k, dim=-1)

    sh_bf16 = _nvfp8_shared_mlp_tile(
        x_norm,
        w_shared_expert_mlp_gate, w_scale_shared_expert_mlp_gate, w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up, w_scale_shared_expert_mlp_up, w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down, w_scale_shared_expert_mlp_down, w_scale2_shared_expert_mlp_down,
        core_id, core_num, banks=banks, name_prefix="moe_nv8_dec_sh",
    )

    routed_acc = ax.dsl.zeros((1, width), ax.fp32)
    exp_acts = [
        ax.dsl.create_tensor((1, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"moe_nv8_eact_{b}")
        for b in range(top_k)
    ]
    w_gate_4d = w_gate.reshape(experts, 2, intermediate, hidden)
    s_gate_4d = w_scale_gate.reshape(experts, 2, intermediate, hidden // 32)
    s2_gate_ocm = load_tile(w_scale2_gate, banks=banks).reshape(experts, 2)
    s2_down_ocm = load_tile(w_scale2_down, banks=banks).reshape(experts, 1)
    sel_flat = selected_ids.reshape(-1)
    rw_flat = route_weights.reshape(-1)

    for k_i in range(top_k):
        ea = exp_acts[k_i]
        k_t = ax.dsl.full((1,), ax.int32, k_i)
        expert = gather_rows(sel_flat, k_t, dim=0, banks=banks).reshape(1)
        rw = gather_rows(rw_flat, k_t, dim=0, banks=banks).reshape(1, 1)
        gu_s2 = gather_rows(s2_gate_ocm, expert, dim=0, banks=banks)
        g_s2 = gu_s2[:, 0:1]
        u_s2 = gu_s2[:, 1:2]
        d_s2 = gather_rows(s2_down_ocm, expert, dim=0, banks=banks)

        gu = load_tile(w_gate_4d[:, :, cs, :], index=expert, banks=banks)
        gu_s = load_tile(s_gate_4d[:, :, cs, :], index=expert, banks=banks)
        g_w = gu[0:1].reshape(channels, hidden)
        u_w = gu[1:2].reshape(channels, hidden)
        g_s = gu_s[0:1].reshape(channels, hidden // 32)
        u_s = gu_s[1:2].reshape(channels, hidden // 32)

        g_fp32 = ax.dsl.matmul(x_norm, g_w, w_scale=g_s, transposed=True, output_dtype=ax.fp32)
        u_fp32 = ax.dsl.matmul(x_norm, u_w, w_scale=u_s, transposed=True, output_dtype=ax.fp32)
        g = ax.dsl.mul(g_fp32, g_s2, output_dtype=ax.bf16)
        u = ax.dsl.mul(u_fp32, u_s2, output_dtype=ax.bf16)
        ax.dsl.mul(ax.dsl.silu(g, output_dtype=ax.bf16), u, output_dtype=ax.bf16, r=ea[:, cs])
        axd.pub(ea)
        axd.sub(ea)

        d_w = load_tile(w_down[:, hs, :], index=expert, banks=banks)
        d_s = load_tile(w_scale_down[:, hs, :], index=expert, banks=banks)
        d_fp32 = ax.dsl.matmul(ea, d_w, w_scale=d_s, transposed=True, output_dtype=ax.fp32)
        d_out = ax.dsl.mul(d_fp32, d_s2, output_dtype=ax.bf16)
        weighted = ax.dsl.mul(d_out, rw, output_dtype=ax.fp32)
        routed_acc = ax.dsl.add(routed_acc, weighted, output_dtype=ax.fp32)

    y_bf16 = ax.dsl.add(ax.dsl.cast(routed_acc, dtype=ax.bf16), sh_bf16, output_dtype=ax.bf16)
    out_bf16 = ax.dsl.add(x_local, y_bf16, output_dtype=ax.bf16) if add_residual else y_bf16
    if output_ax.memory_type == ax.MemoryType.DDR:
        store_tile(r=output_ax[:, hs], x=out_bf16, banks=banks)
    else:
        ax.dsl.move(out_bf16, r=output_ax[:, hs])
    return output_ax


def _prefill_moe_nvfp8(
    x,
    *,
    input_norm_w,
    w_route,
    w_shared_expert_mlp_gate, w_scale_shared_expert_mlp_gate, w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up, w_scale_shared_expert_mlp_up, w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down, w_scale_shared_expert_mlp_down, w_scale2_shared_expert_mlp_down,
    w_gate, w_scale_gate, w_scale2_gate,
    w_down, w_scale_down, w_scale2_down,
    output_ax,
    top_k,
    num_experts,
    norm_eps,
    add_residual,
    banks=None,
):
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, hidden = x.shape
    width = hidden // core_num
    hs = slice(core_id * width, (core_id + 1) * width)

    experts, _, intermediate = w_down.shape
    assert experts == num_experts
    channels = intermediate // core_num
    cs = slice(core_id * channels, (core_id + 1) * channels)

    e_per_core = num_experts // core_num
    es = slice(core_id * e_per_core, (core_id + 1) * e_per_core)
    w_norm_local = load_tile(input_norm_w[hs], banks=banks)
    w_route_local = load_tile(w_route[es], banks=banks)
    s2_gate_ocm = load_tile(w_scale2_gate, banks=banks).reshape(experts, 2)
    s2_down_ocm = load_tile(w_scale2_down, banks=banks).reshape(experts, 1)

    token_map = ax.dsl.create_tensor((num_experts, tokens), ax.uint8, ax.MemoryType.SHARED_OCM, name="moe_nv8_tmap")
    weight_map = ax.dsl.create_tensor((num_experts, tokens), ax.fp32, ax.MemoryType.SHARED_OCM, name="moe_nv8_wmap")
    accumulated = ax.dsl.create_tensor((tokens + 1, width), ax.fp32, ax.MemoryType.OCM, name="moe_nv8_acc")

    zero_u8 = ax.dsl.zeros((1,), ax.uint8)
    zero_f32 = ax.dsl.zeros((1,), ax.fp32)
    ax.dsl.expand(zero_u8, shape=(e_per_core, tokens), r=token_map[es])
    ax.dsl.expand(zero_f32, shape=(e_per_core, tokens), r=weight_map[es])
    axd.pub(token_map)
    axd.pub(weight_map)
    axd.sub(token_map)
    axd.sub(weight_map)
    ax.dsl.expand(zero_f32, shape=(tokens + 1, width), r=accumulated)

    prep_tile = 128 if tokens % 128 == 0 else min(tokens, 64)
    route_tile = prep_tile // core_num
    ts = slice(core_id * route_tile, (core_id + 1) * route_tile)
    route_membership = ax.dsl.full((top_k * route_tile,), ax.uint8, 1)
    token_stride = ax.dsl.full((1,), ax.int32, tokens)

    for t0 in range(0, tokens, prep_tile):
        t1 = t0 + prep_tile
        t_sl = slice(t0, t1)
        x_local = load_tile(x[t_sl, hs], banks=banks)
        x_norm = _rmsnorm_4core(x_local, w_norm_local, hidden, norm_eps, core_id, core_num, f"moe_nv8_p{t0}")
        store_tile(r=output_ax[t_sl, hs], x=x_norm[:, hs], banks=banks)

        r_logits = ax.dsl.create_tensor(
            (prep_tile, num_experts), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_nv8_rl_{t0}"
        )
        ax.dsl.matmul(x_norm, w_route_local, transposed=True, output_dtype=ax.fp32, r=r_logits[:, es])
        axd.pub(r_logits)
        axd.sub(r_logits)

        probs = ax.dsl.softmax(r_logits[ts], dim=-1, output_dtype=ax.fp32)
        vals, ids = ax.dsl.topk(probs, k=top_k, dim=-1)
        row_ids = ax.dsl.from_numpy(np.arange(t0 + core_id * route_tile, t0 + (core_id + 1) * route_tile, dtype=np.int32))
        locs = ax.dsl.transpose(ids * token_stride + row_ids.reshape(-1, 1), perm=(1, 0)).reshape(-1)
        vals_t = ax.dsl.transpose(vals, perm=(1, 0)).reshape(-1)
        ax.dsl.scatter(vals_t, locs, dim=0, r=weight_map.reshape(-1))
        ax.dsl.scatter(route_membership, locs, dim=0, r=token_map.reshape(-1))

    axd.pub(token_map)
    axd.pub(weight_map)
    axd.pub(output_ax)
    axd.sub(token_map)
    axd.sub(weight_map)
    axd.sub(output_ax)

    row_tile = min(tokens, 64)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    tile_i32 = ax.dsl.full((1,), ax.int32, row_tile)
    sentinel = ax.dsl.full((row_tile,), ax.int32, tokens)
    offsets = ax.dsl.from_numpy(np.arange(row_tile, dtype=np.int32))
    max_idx = ax.dsl.full((row_tile,), ax.int32, tokens)

    counts = ax.dsl.sum(token_map, dim=1, output_dtype=ax.int32)
    counts_padded = ax.dsl.concat(counts, ax.dsl.zeros((1,), ax.int32), dim=0)
    active_ids, active_count = ax.dsl.nonzero(counts_padded)
    active_stop = ax.dsl.cast(active_count, dtype=ax.int32)
    local_input = output_ax[:, hs]

    shared_input = ax.dsl.create_tensor((row_tile, hidden), ax.bf16, ax.MemoryType.SHARED_OCM, name="moe_nv8_sh_in")
    activated = ax.dsl.create_tensor((row_tile, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM, name="moe_nv8_sh_act")
    epoch = ax.dsl.create_tensor((core_num, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name="moe_nv8_epoch")

    expert_loop_idx = ax.dsl.zeros((1,), ax.int32)
    token_loop_idx = ax.dsl.zeros((1,), ax.int32)
    w_gate_4d = w_gate.reshape(experts, 2, intermediate, hidden)
    s_gate_4d = w_scale_gate.reshape(experts, 2, intermediate, hidden // 32)

    def chunk_body(chunk_idx, indices, count, weight_row, total, g_w, u_w, d_w, g_s, u_s, d_s, g_s2, u_s2, d_s2):
        slots = ax.dsl.minimum(chunk_idx * tile_i32 + offsets, max_idx)
        raw = gather_rows(indices.reshape(tokens + 1), slots, dim=0, banks=banks)
        active = ax.dsl.minimum(
            ax.dsl.maximum(ax.dsl.sub(count, slots, output_dtype=ax.int32), zero),
            one,
        )
        selected = raw * active
        rows = selected + sentinel * (one - active)
        w_tok = gather_rows(weight_row.reshape(tokens), selected, dim=0, banks=banks)
        w_tok = ax.dsl.mul(w_tok, ax.dsl.cast(active, dtype=ax.fp32), output_dtype=ax.fp32).reshape(-1, 1)

        gather_rows(local_input, selected, dim=0, r=shared_input[:, hs], banks=banks)
        axd.pub(shared_input)
        axd.sub(shared_input)

        g = _nvfp8_linear_ocm(shared_input, g_w, g_s, g_s2, ic_tile=640, output_dtype=ax.bf16)
        u = _nvfp8_linear_ocm(shared_input, u_w, u_s, u_s2, ic_tile=640, output_dtype=ax.bf16)
        ax.dsl.mul(ax.dsl.silu(g, output_dtype=ax.bf16), u, output_dtype=ax.bf16, r=activated[:, cs])
        axd.pub(activated)
        axd.sub(activated)

        eo = _nvfp8_linear_ocm(activated, d_w, d_s, d_s2, ic_tile=448, output_dtype=ax.bf16)
        res = ax.dsl.mul(eo, w_tok, output_dtype=ax.fp32)
        ax.dsl.index_add(res, rows, dim=0, r=total)

        ax.dsl.move(res[0:1, 0:1], r=epoch[core_id : core_id + 1])
        axd.pub(epoch)
        axd.sub(epoch)
        return (indices, count, weight_row, total, g_w, u_w, d_w, g_s, u_s, d_s, g_s2, u_s2, d_s2)

    def expert_body(expert_idx, total):
        expert = gather_rows(active_ids, expert_idx, dim=0, banks=banks).reshape(1)
        row_u8 = gather_rows(token_map, expert, dim=0, banks=banks)
        row_u8_pad = ax.dsl.concat(row_u8, ax.dsl.zeros((1, 1), ax.uint8), dim=1)
        indices, count = ax.dsl.nonzero(row_u8_pad)
        count = ax.dsl.cast(count, dtype=ax.int32).reshape(1)
        weight_row = gather_rows(weight_map, expert, dim=0, banks=banks)

        gu_s2 = gather_rows(s2_gate_ocm, expert, dim=0, banks=banks)
        g_s2 = gu_s2[:, 0:1]
        u_s2 = gu_s2[:, 1:2]
        d_s2 = gather_rows(s2_down_ocm, expert, dim=0, banks=banks)

        gu = load_tile(w_gate_4d[:, :, cs, :], index=expert, banks=banks)
        gu_s = load_tile(s_gate_4d[:, :, cs, :], index=expert, banks=banks)
        g_w = gu[0:1].reshape(channels, hidden)
        u_w = gu[1:2].reshape(channels, hidden)
        g_s = gu_s[0:1].reshape(channels, hidden // 32)
        u_s = gu_s[1:2].reshape(channels, hidden // 32)
        d_w = load_tile(w_down[:, hs, :], index=expert, banks=banks)
        d_s = load_tile(w_scale_down[:, hs, :], index=expert, banks=banks)

        stop = ax.dsl.cast(ax.dsl.ceil(ax.dsl.div(count, tile_i32, output_dtype=ax.fp32)), dtype=ax.int32)
        total = ax.dsl.range(
            token_loop_idx, zero, stop, one, chunk_body,
            indices, count, weight_row, total, g_w, u_w, d_w, g_s, u_s, d_s, g_s2, u_s2, d_s2,
            unroll_factor=1,
        )[3]
        return (total,)

    (accumulated,) = ax.dsl.range(
        expert_loop_idx, zero, active_stop, one, expert_body, accumulated, unroll_factor=1
    )

    for t0 in range(0, tokens, prep_tile):
        t1 = t0 + prep_tile
        t_sl = slice(t0, t1)
        xn_sh = ax.dsl.create_tensor(
            (prep_tile, hidden), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"moe_nv8_s3_{t0}"
        )
        load_tile(output_ax[t_sl, hs], r=xn_sh[:, hs], banks=banks)
        axd.pub(xn_sh)
        axd.sub(xn_sh)

        sh_bf16 = _nvfp8_shared_mlp_tile(
            xn_sh,
            w_shared_expert_mlp_gate, w_scale_shared_expert_mlp_gate, w_scale2_shared_expert_mlp_gate,
            w_shared_expert_mlp_up, w_scale_shared_expert_mlp_up, w_scale2_shared_expert_mlp_up,
            w_shared_expert_mlp_down, w_scale_shared_expert_mlp_down, w_scale2_shared_expert_mlp_down,
            core_id, core_num, banks=banks, name_prefix=f"moe_nv8_pre_sh_{t0}",
        )
        routed_bf16 = ax.dsl.cast(accumulated[t_sl], dtype=ax.bf16)
        y_bf16 = ax.dsl.add(routed_bf16, sh_bf16, output_dtype=ax.bf16)
        if add_residual:
            x_local = load_tile(x[t_sl, hs], banks=banks)
            out_bf16 = ax.dsl.add(x_local, y_bf16, output_dtype=ax.bf16)
        else:
            out_bf16 = y_bf16
        store_tile(out_bf16, r=output_ax[t_sl, hs], banks=banks)

    return output_ax


def moe_experts_nvfp8(
    x,
    *,
    input_norm_w,
    w_route,
    w_shared_expert_mlp_gate, w_scale_shared_expert_mlp_gate, w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up, w_scale_shared_expert_mlp_up, w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down, w_scale_shared_expert_mlp_down, w_scale2_shared_expert_mlp_down,
    w_gate, w_scale_gate, w_scale2_gate,
    w_down, w_scale_down, w_scale2_down,
    output_ax,
    top_k=6,
    num_experts=64,
    norm_eps=1e-6,
    add_residual=True,
    banks=None,
):
    x2 = x.reshape(-1, x.shape[-1])
    tokens = x2.shape[0]
    kw = dict(
        input_norm_w=input_norm_w,
        w_route=w_route,
        w_shared_expert_mlp_gate=w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate=w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate=w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up=w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up=w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up=w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down=w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down=w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down=w_scale2_shared_expert_mlp_down,
        w_gate=w_gate, w_scale_gate=w_scale_gate, w_scale2_gate=w_scale2_gate,
        w_down=w_down, w_scale_down=w_scale_down, w_scale2_down=w_scale2_down,
        output_ax=output_ax.reshape(tokens, x2.shape[-1]),
        top_k=top_k,
        num_experts=num_experts,
        norm_eps=norm_eps,
        add_residual=add_residual,
        banks=banks,
    )
    if tokens == 1:
        return _decode_moe_nvfp8(x2, **kw)
    return _prefill_moe_nvfp8(x2, **kw)
