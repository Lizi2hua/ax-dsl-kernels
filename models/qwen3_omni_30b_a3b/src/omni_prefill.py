"""Omni 4K prefill derived from Babelfish and the q3vl30 post-residual path."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.attention.flash_attn import prefill_attention
from ax_kernels.models.common.lm_head import rmsnorm_gemm
from ax_kernels.models.weights import block_layer, block_stages
from ax_kernels.moe.m_qwen3 import moe_experts
from babelfish_text_kernel import _argmax_rows, _topk_chunks


def _attention(
    current, attn, kv, rows, position_ids, indptr, indices,
    cache_location, activation, banks, cos, sin, valid_tokens, post,
):
    common = dict(
        position_ids=position_ids,
        paged_kv_cache=kv,
        indptr=indptr,
        indices=indices,
        cache_location=cache_location,
        x_norm_w=attn["w_norm_attn"],
        w_q=attn["w_q"], w_scale_q=attn["w_scale_q"], w_scale2_q=attn["w_scale2_q"], w_zeropoint_q=attn["w_zeropoint_q"],
        q_norm_w=attn["w_norm_q"],
        w_k=attn["w_k"], w_scale_k=attn["w_scale_k"], w_scale2_k=attn["w_scale2_k"], w_zeropoint_k=attn["w_zeropoint_k"],
        k_norm_w=attn["w_norm_k"],
        w_v=attn["w_v"], w_scale_v=attn["w_scale_v"], w_scale2_v=attn["w_scale2_v"], w_zeropoint_v=attn["w_zeropoint_v"],
        w_o=attn["w_o"], w_scale_o=attn["w_scale_o"], w_scale2_o=attn["w_scale2_o"], w_zeropoint_o=attn["w_zeropoint_o"],
        cos=cos, sin=sin,
        output=activation.reshape(1, rows, current.shape[-1]),
        has_mrope=False,
        partial_rotary_factor=1.0,
        attn_output_gate=False,
        apply_qk_norm=True,
        banks=banks,
    )
    prefill_attention(
        current.reshape(1, rows, current.shape[-1]),
        valid_tokens=valid_tokens,
        post_residual_addition=post,
        kv_write_page_cursor=None,
        kv_page_out=None,
        **common,
    )


def forward_omni_prefill(
    x,
    position_ids,
    indptr,
    indices,
    last_page_len,
    cache_location,
    output,
    head_x,
    head_rows,
    head_run,
    head_logits,
    head_ids,
    head_topk_v,
    head_topk_i,
    head_vmax,
    head_sumexp,
    cos,
    sin,
    layouts,
    valid_tokens,
    deepstack,
    weights,
):
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    rows, hidden_dim = x.shape
    assert rows > 0 and rows <= 4096 and rows % 256 == 0 and x.shape == output.shape and len(layouts) == 1
    assert deepstack.shape == (3, rows, hidden_dim) and valid_tokens is not None
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)

    current = x
    for gi, layout in enumerate(layouts):
        stages = block_stages(layout, weights)
        blocks = stages[0][1]["w_q"].shape[0]
        assert blocks == 6
        for bi in range(blocks):
            layer_index = ax.dsl.full((1,), ax.int32, bi)
            (_, attn, mlp), banks = block_layer(stages[0], layer_index, input_banks)
            kv = weights[f"g{gi}_kv{bi}"]
            post = deepstack[bi - 1:bi].reshape(1, rows, hidden_dim) if 1 <= bi <= 3 else None
            _attention(
                current, attn, kv, rows, position_ids, indptr, indices,
                cache_location, output, banks, cos, sin, valid_tokens, post,
            )
            axd.pub(output)
            axd.sub(output)
            moe_experts(output, output_ax=current, banks=banks, **mlp)
            axd.pub(current)
            axd.sub(current)

    ax.dsl.move(current[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    hr = head_x.shape[0]
    tile_m = min(hr, 8)

    def head_body():
        idx = ax.dsl.load(head_rows)
        ax.dsl.index_select(output, idx, dim=0, r=head_x)
        axd.pub(head_x)
        axd.sub(head_x)
        rmsnorm_gemm(
            head_x,
            norm_weight=weights["head_norm"],
            b_t=weights["head_w"],
            b_scale=weights["head_s"],
            b_scale2=weights["head_s2"],
            bias=None,
            output=head_logits,
            normalized_ddr=head_x,
            eps=1e-6,
            tile_size=(tile_m, 256, tile_m),
        )
        axd.pub(head_logits)
        axd.sub(head_logits)
        _argmax_rows(head_logits, head_ids)
        _topk_chunks(
            head_logits[hr - 1 : hr],
            head_topk_v[0:1],
            head_topk_i[0:1],
            head_vmax[0:1],
            head_sumexp[0:1],
        )

    # All groups update the residual and KV. Only the final requested group publishes logits.
    # The same scalar controls the loop on every core, including the head barriers.
    head_stop = ax.dsl.load(head_run)
    head_index = ax.dsl.zeros((1,), ax.int32)
    head_state = ax.dsl.zeros((1,), ax.int32)
    head_zero = ax.dsl.zeros((1,), ax.int32)
    head_one = ax.dsl.full((1,), ax.int32, 1)

    def head_step(_, state):
        head_body()
        return (state,)

    ax.dsl.range(head_index, head_zero, head_stop, head_one, head_step, head_state, unroll_factor=1)
    return output


def create_omni_kernel(
    weight_names: list[str],
    wrapper_dir: Path,
    func_name: str,
    *,
    run_mode=ax.RunMode.CRUN,
    enable_cache: bool = True,
    cache_path: Path | None = None,
    dump_path: Path | None = None,
):
    """Generate a static-signature wrapper module compatible with ax.builder AST inspection."""
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    fixed = [
        "x", "position_ids", "indptr", "indices", "last_page_len", "cache_location",
        "output", "head_x", "head_rows", "head_run", "head_logits", "head_ids",
        "head_topk_v", "head_topk_i", "head_vmax", "head_sumexp",
        "cos", "sin", "layouts", "valid_tokens", "deepstack",
    ]
    kw_params = [f"    {n}=None," for n in weight_names]
    kw_dict = [f'        "{n}": {n},' for n in weight_names]
    src = "\n".join([
        "from omni_prefill import forward_omni_prefill",
        "",
        f"def {func_name}(",
        *[f"    {p}," for p in fixed],
        "    *,",
        *kw_params,
        "):",
        "    _weights = {",
        *kw_dict,
        "    }",
        "    output = forward_omni_prefill(",
        "        x, position_ids, indptr, indices, last_page_len, cache_location,",
        "        output, head_x, head_rows, head_run, head_logits, head_ids,",
        "        head_topk_v, head_topk_i, head_vmax, head_sumexp,",
        "        cos, sin, layouts, valid_tokens, deepstack, _weights,",
        "    )",
        "    return output",
        "",
    ])
    mod_path = wrapper_dir / f"_gen_{func_name}.py"
    mod_path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"_gen_{func_name}", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, func_name)
    kwargs = dict(run_mode=run_mode, enable_cache=enable_cache)
    if cache_path is not None:
        kwargs["cache_path"] = cache_path
    if dump_path is not None:
        kwargs["dump_path"] = dump_path
    return ax.builder(**kwargs)(fn)
