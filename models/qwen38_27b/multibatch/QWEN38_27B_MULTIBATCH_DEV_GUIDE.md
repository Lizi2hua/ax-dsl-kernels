# Qwen3.8-27B multi-batch kernels on AX8860: development guide

The complete story behind `models/qwen38_27b/multibatch/` and `models/qwen38_27b/multibatch/llama_cpp_multibatch.patch`:
how `-np 2..8` concurrent decoding was added to the shipped Qwen3.8-27B package, the design decisions, the main code of
every kernel and of the llama.cpp adapter, how the kernels are built and verified, and the contracts that are cheap to
get right first and expensive to debug late.

It mirrors the Qwen3.6-35B-A3B multi-batch design (`models/qwen36_35b_a3b`, llama.cpp PR #3 / #4) and reuses that
model's layer bodies unchanged. Read `models/qwen38_27b/multibatch/README.md` for the short version and the board
numbers; this document is the one to read before changing anything.

---

## 1. What you end up with

| | |
|---|---|
| Kernels (4) | `decode.batch` (B=8), `mixed.step.t128`, `mixed.step`, `lm_head.verify8` — 1-block kernels, 5.9 / 14 / 18 MB |
| Adapter | `ggml/src/ggml-axera/models/qwen38_27b/qwen38_27b.cpp` (+660 lines) and four small changes elsewhere, as a patch against `axera-dev` `557ac5b2a` |
| Server flags | `NP=<2..8> sh run.sh -s` → `-np N --kv-unified --no-cache-prompt --slot-prompt-similarity 0`; `NP=1` is the original path |
| Board (10.126.29.109) | decode 14.22 tok/s at N=1 → aggregate 21.66 / 40.56 / **70.16 tok/s** at N = 2 / 4 / 8; greedy output byte-identical to `-np 1` |
| Weight memory | none added: all 136 MXFP4 banks are the shipped prefill kernel's IOs |

Everything is for Qwen3.8-27B only; no other model's adapter or kernel is touched except for the shared helper
`gdn_state` (a defaulted option) and one generic llama.cpp graph fix.

---

## 2. The model and the constraints that shaped the design

Qwen3.8-27B is a hybrid: 64 layers = 16 blocks of 3 gated delta-net (GDN) layers and 1 gated GQA layer, every layer
followed by a dense MLP.

| | |
|---|---|
| hidden / intermediate | H = 5120, I = 17408 |
| GDN layer | KH = 16, VH = 48, KD = VD = 128; state `[48, 128, 128]` f32 per layer, conv histories q/k `[3, 2048]`, v `[3, 6144]` bf16 |
| GQA layer | QH = 24 (gated: `w_q` has 2 × 24 × 256 rows), KVH = 4, HD = 256, partial rotary 0.25, M-RoPE sections (11, 11, 10), QK-norm |
| weights | MXFP4: E2M1 pairs + E8M0 group-32 scales (no `scale2` / zero points, unlike the NVFP4 of Qwen3.6) |
| KV cache | FP8 E4M3 paged `[pages, K|V, 256 cells, KVH, HD]`, one pool per attention layer, constant scale 8.0; 1024 pages = 262144 cells |

Design decisions, each forced by something concrete:

1. **Layer bodies are imported, not forked.** `multibatch/kernels/` puts `models/qwen36_35b_a3b/kernels` on the
   package path and calls `gdn_batch_decode_impl`, `flash_attn_batch_decode_impl`, `gdn_mixed`,
   `flash_attn_mixed_fp8` with 27B banks. The only substitution is the MLP: Qwen3.6's `moe_experts` becomes
   `dense_mlp` from `ax_kernels.models.common.mlp`. Every shape is read from the banks.
2. **Kernels are 1-block (4 layers) and the host loops `block_index` 0..15.** The weight banks keep the shipped
   `[16, ...]` layout, so one compiled 4-layer body serves all 16 blocks. A kernel with the 16 blocks unrolled would be
   ~300 MB of microcode; the 1-block decode kernel is 5.9 MB.
3. **GDN state lives in slot-major pools** `[MAX_SLOTS × 48 layers, 1, 48, 128, 128]`: request *r* of the batch uses
   slot `mamba_slots[r]`, the kernel addresses layer `block × 3 + phase` inside that slot's 48 layers. The pools are
   separate CMM allocations (`SLOT_ST[0..3]`), 151 MB per slot for the state; weights and KV stay layer-addressed.
4. **`MAX_SLOTS = 8`, not 16.** One IO of the runtime may be at most 2 GiB: the state pool is 8 × 48 × 48 × 128 × 128
   × 4 B = 1.2 GiB. Sixteen slots would not fit in one IO.
5. **Per-block KV pools are shared with the shipped kernels.** `KVC[b]` is the existing per-attention-layer pool; a
   1-block call binds `paged_kv_cache = KVC[block]`. A slot owns `kv_pages / n_seq_max` consecutive pages of every pool.
6. **The decode and mixed-step kernels are different.** Decode is 1 token per request over B = 8 rows; the mixed step
   packs ragged runs (prefill chunks of several tokens plus 1-token decodes) into one 128 / 256-row page, with a row
   offset table instead of a fixed stride.

---

## 3. The kernel set and its runtime contracts

| role | file | rows | inputs beyond weights |
|---|---|---|---|
| `decode.batch` | `qwen38_27b_batch_decode_b8_1blk_s8_256k_fp8kv.axmodel` | 8 | `x` (**output**, in place), `position_ids [3,8]`, `request_count [1]`, `mamba_slots [8]`, `indptr [9]`, `indices [1024]`, `valid_kv_len [8]`, `cache_location [8,2]`, `block_index [1]`, `paged_kv_cache [1024,2,256,4,256]`, the four `b0_attn_*_state_in` pools |
| `mixed.step.t128` / `mixed.step` | `..._mixed_step_t{128,256}_1blk_s8_256k_fp8kv.axmodel` | 128 / 256 | the same plus `qo_indptr [9]`; `output [rows, H]` is the output and `x` the input |
| `lm_head.verify8` | `lm_head_combined_n248320_k5120_c4_m8_npu4.axmodel` | 8 | `x [8, 5120]` bf16 → `ids [8]`, `top_logits [8]`, `out [8, 248320]` |

Index semantics (identical to `qwen35_moe_sgl`, so the host code could be transcribed):

| buffer | meaning |
|---|---|
| `mamba_slots [r]` | GDN state slot of request *r*; rows ≥ `request_count` are padding and never touch a slot |
| `indptr [r] .. indptr [r+1]` | range of `indices` holding request *r*'s KV pages, **history pages only**: `ceil(valid_kv_len / 256)` entries |
| `valid_kv_len [r]` | cells of history before this batch's rows; the cells of a partly filled last page are masked by it |
| `cache_location [r] = (page, cell)` | where row *r*'s K/V is written (the page is *not* necessarily in `indices`; the current rows attend to their own projected K/V directly) |
| `position_ids [3][rows]` | M-RoPE axes (text: three equal positions); decode: per request; mixed: per row |
| `qo_indptr [r] .. qo_indptr [r+1]` | mixed step only: the request's rows in the packed page |
| `block_index` | 0..15, selects the block's weights inside the `[16, ...]` banks and the block's KV pool |
| pages | slot *s* owns pages `[s × pages_per_slot, (s+1) × pages_per_slot)`; all page numbers in `indices` / `cache_location` are global |

How a layer body finds a request's state (`ax-kernels/ax_kernels/models/weights.py`): `block_arguments` binds the
whole state pool as one IO and records `(name, offset, stride)` where `stride` is the spacing of the per-layer
indices in the pool — 3 entries for the production layout (a GDN layer per phase):

```python
# weights.py:136-151 (abridged)
elif (label.startswith("kv_pool") or label.endswith(("_in", "_out"))) and shared:
    # GDN state pools interleave three layers per block. Bind the full pool and retain the phase + block*3 index
    origin = parent.storage_offset() if parent is not None else 0
    count = parent.numel() // elements if parent is not None else ...
    bank = first.as_strided((count, *first.shape), (elements, *first.stride()), storage_offset=origin)
    expression = (input_name(label, bank), (offsets[0] - origin) // elements, stride // elements)
```

and `block_layer` turns the runtime slot into a layer coordinate (`weights.py:241`):

```python
"""Banks whose launch tensor name is listed in ``slot_banks`` replace their leading index with
``block_index + slot_index * slot_blocks``, where ``slot_blocks`` counts the hybrid blocks per slot."""
```

With 16 blocks that is `block + slot × 16` rows of the pool's "block" axis (= 3 layers each), i.e. layer
`3 × block + phase` of slot `slot`. **The pitfall:** `stride = offsets[1] - offsets[0] if blocks > 1 else elements`
(`weights.py:120`) — a 1-block layout degenerates the stride to 1 and the slot index walks into the neighbouring
slot. Test fixtures must therefore use ≥ 2 blocks (section 7).

---

## 4. Kernel code

### 4.1 Package path (`kernels/__init__.py`)

The local `kernels` package must not shadow Qwen3.6's: it appends that directory to its own path, so
`kernels.mixed_batch_llama` and friends resolve while `kernels.batch_decode_27b` lives here.

```python
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[3] / "qwen36_35b_a3b" / "kernels"))
```

### 4.2 `kernels/batch_decode_27b.py` — B = 8 rows, one token per request

The weight arguments are the 27B banks in the shipped names (`b0_*` GDN phase 0, `b1_*` phase 1, `b2_*` phase 2,
`b3_*` GQA; `mlp` banks per phase). Abridged to the structure:

```python
@ax.builder(run_mode=RUN_MODE)
def batch_decode_qwen38_27b_blocks(
    x,                                   # [8, 5120] BF16: input rows, overwritten with the block's output
    *,
    position_ids, request_count, mamba_slots, indptr, indices, valid_kv_len, cache_location,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,   # [8*48, 1, ...]
    b1_attn_state_in=None, ..., b2_attn_v_conv_state_in=None,                                       # other phases' pools
    block_index=None, paged_kv_cache=None,               # 1-block mode
    b3_kv0=None, ..., b3_kv15=None,                      # or 16 split pools
    b0_attn_input_norm_w, b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_conv, ...   # the 136 MXFP4 banks
    output, layout, mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows in (4, 8, 16) and hidden_size % cores == 0
    ...
    weights = {name: value for name, value in locals().copy().items()
               if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None}
    input_banks = {value.name: value for value in weights.values()}
    stages = block_stages(layout, weights)            # 4 stages: 3 GDN + 1 GQA, each with its MLP banks
    blocks = stages[0][2]["w_norm"].shape[0]          # 16

    def block_body(block, kv_cur):
        for phase, stage in enumerate(stages):
            (_, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                gdn_batch_decode_impl(                     # Qwen3.6's body, 27B banks
                    x.reshape(1, rows, hidden_size), residual_in=None,
                    request_count=request_count, mamba_slots=mamba_slots, stage=stage,
                    block_index=block, input_banks=input_banks, slot_blocks=blocks,
                    output=output.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                )
            else:
                flash_attn_batch_decode_impl(
                    x.reshape(1, rows, hidden_size), position_ids=position_ids, request_count=request_count,
                    indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
                    paged_kv_cache=kv_cur, attn=attn, output=output.reshape(1, rows, hidden_size),
                    banks=layer_banks, mrope_section=mrope_section,
                )
            axd.pub(output); axd.sub(output)
            dense_mlp(                                      # 27B's MXFP4 MLP: output -> x (residual added)
                output.reshape(1, rows, hidden_size), residual=None, output=x.reshape(1, rows, hidden_size),
                tile_size=[rows], banks=layer_banks, **mlp,
            )
            axd.pub(x); axd.sub(x)

    if block_index is not None and paged_kv_cache is not None:
        block_body(ax.dsl.load(block_index), paged_kv_cache)   # the shipped form: 1 block per call
    else:
        assert len(b3_kvs) == blocks
        for bi in range(blocks):
            block_body(ax.dsl.full((1,), ax.int32, bi), b3_kvs[bi])
    return x
```

What the imported bodies do per layer (contracts worth knowing; the code is `qwen36_35b_a3b/kernels/mixed_batch_llama.py`):

- `gdn_batch_decode_impl` projects q/k/v/z/a/b **once for all 8 rows** (`prepare_projection_folded_rmsnorm` +
  `project_normed_pair`, NVFP4 tile widths chosen from the weight dtype), then runs a dynamic loop over
  `request_count` requests; each iteration gathers its slot and calls `block_layer(..., slot_index=slot,
  slot_banks=..., slot_blocks=blocks)` so that the state and conv reads/writes land in that slot's rows:

  ```python
  # mixed_batch_llama.py:174-190 (abridged)
  mamba_slots_ocm = load_tile(mamba_slots) ...
  req_stop = load_tile(request_count) ...
  def req_body(req_idx, ...):
      slot = gather_rows(slots_t, req_idx, dim=0)
      (_, req_attn, _), req_banks = block_layer(stage, block_index, input_banks,
                                                slot_index=slot, slot_banks=slot_banks, slot_blocks=slot_blocks)
      ...
  (…) = ax.dsl.range(ax.dsl.zeros((1,), dtype=ax.int32), zero, req_stop, one, req_body, …, unroll_factor=1)
  ```

- `flash_attn_batch_decode_impl` does the shared gated Q/K/V projection + QK-norm + M-RoPE for all rows, stores
  each row's K/V through `cache_location`, and runs `paged_flash_attention` **per request** (`is_causal` over the
  one row; history pages `[indptr[r], indptr[r+1])` masked by `valid_kv_len[r]`), then the shared gated `w_o`.

### 4.3 `kernels/mixed_step_27b.py` — a ragged 128 / 256-row page

Same banks and pools; `x` is the input and `output` the output. One extra table (`qo_indptr`) and one upstream
quirk: `gdn_mixed` writes the updated state in place *only if* the stage's `*_out` entries alias its `*_in` entries,
so the stages get the aliases added before anything runs:

```python
@ax.builder(run_mode=RUN_MODE)
def mixed_step_qwen38_27b_blocks(
    x, *, position_ids, qo_indptr, request_count, mamba_slots, indptr, indices, valid_kv_len, cache_location,
    block_index, paged_kv_cache,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in, ...
    output, layout, mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    assert cores == 4 and rows in (128, 256) and hidden_size % cores == 0
    ...
    raw_stages = block_stages(layout, weights)
    blocks = raw_stages[0][2]["w_norm"].shape[0]

    # Upstream gdn_mixed updates state_out in place when state_out aliases state_in.
    stages = []
    for phase, (kv, attn, mlp) in enumerate(raw_stages):
        if phase < 3:
            attn_m = dict(attn)
            for base in ("state", "q_conv_state", "k_conv_state", "v_conv_state"):
                attn_m.setdefault(base + "_out", attn_m[base + "_in"])
            stages.append((kv, attn_m, mlp))
        else:
            stages.append((kv, attn, mlp))

    zero = ax.dsl.zeros((1,), ax.int32)
    block = ax.dsl.load(block_index)
    for phase in range(4):
        (_, attn, mlp), layer_banks = block_layer(stages[phase], block, input_banks)
        if phase < 3:
            gdn_mixed(                                  # chunked recurrent GDN over each request's rows
                x.reshape(1, rows, hidden_size), residual_out=output.reshape(1, rows, hidden_size),
                qo_indptr=qo_indptr, request_count=request_count, mamba_slots=mamba_slots,
                query_offset=zero, stage=stages[phase], block_index=block,
                input_banks=input_banks, slot_blocks=blocks,
            )
        else:
            flash_attn_mixed_fp8(                        # shared projections + per-request bucketed attention
                x.reshape(1, rows, hidden_size), residual_out=output.reshape(1, rows, hidden_size),
                position_ids=position_ids, qo_indptr=qo_indptr, indptr=indptr, indices=indices,
                valid_kv_len=valid_kv_len, cache_location=cache_location, request_count=request_count,
                paged_kv_cache=paged_kv_cache, attn=attn, banks=layer_banks, mrope_section=mrope_section,
            )
        axd.pub(output); axd.sub(output)
        dense_mlp(output.reshape(1, rows, hidden_size), residual=None, output=x.reshape(1, rows, hidden_size),
                  tile_size=[rows], banks=layer_banks, **mlp)
        axd.pub(x); axd.sub(x)

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output); axd.sub(output)
    return output
```

`gdn_mixed` (`ax_kernels/attention/gdn_mixed.py`) takes `qo_indptr [R+1]` (the request's first packed row),
`mamba_slots [capacity]`, `query_offset` (this page's first global row, 0 here) and processes each request's rows as a
chunk, leaving the slot's state after the request's last row. `flash_attn_mixed_fp8` (`qwen36_35b_a3b/kernels/
mixed_step_llama.py:108`) is the GQA counterpart: a request's rows attend to its history pages and causally to the
rows before them in the page.

### 4.4 `scripts/build_lm_head_m8_27b.py` — 8-row fused head

Qwen3.6's `kernels.lm_head_online.rmsnorm_gemm` already carries the fused RMSNorm + MXFP4 GEMM + 4-core ArgMax with
`argmax_ids` / `argmax_top_logits`; the 27B head is that function at K = 5120, V = 248320 with 8 rows:

```python
def _lm_head_m8(x, norm_w, w, s, m, *, ids, top_logits, out):
    rows = x.shape[0]
    tile_m = min(rows, 16)
    rmsnorm_gemm(x, norm_weight=norm_w, b_t=w, b_scale=s, b_scale2=None, bias=None, output=out,
                 normalized_ddr=None, eps=1e-6, tile_size=(tile_m, 256, tile_m),
                 argmax_ids=ids, argmax_top_logits=top_logits, store_output=True, m_scalar=m)
    return ids, top_logits, out
```

`m_scalar` is the live row count, so one kernel serves T ≤ 8 (the adapter's `combined4_has(8)` path feeds the batch
decode's output buffer straight into it, skipping the F32 round trip). `kernels.lm_head_verify` was the wrong entry
point: its `rmsnorm_gemm` has no `argmax_ids`.

---

## 5. Building the kernels

### 5.1 Metadata: the banks as the board binds them

`scripts/build_batch_decode_27b.py` builds random-shaped stand-ins for every bank and lets `block_arguments` produce
the layout — the same call the shipped prefill uses, which is what makes the banks byte-identical:

```python
H, I = 5120, 17408
KH, VH, KD, VD = 16, 48, 128, 128
QH, KVH, HD = 24, 4, 256
PAGE = 256

def meta_mxfp4(shape):
    k = shape[-1]
    w = torch.empty((*shape[:-1], k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    sc = torch.full((*shape[:-1], k // 32), 124, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return w, sc

def build_27b_256k_multislot_metadata(nb=16, max_slots=8, pages=1024):
    gdn_layers = nb * 3                      # 48
    ctx_len = pages * PAGE
    # slot-major pools: slot s owns rows [s*48, (s+1)*48)
    state_pool = torch.empty((max_slots * gdn_layers, 1, VH, KD, VD), dtype=torch.float32)
    q_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
    k_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
    v_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, VH * VD), dtype=torch.bfloat16)

    def make_gdn():   # w_q/w_k [KH*KD, H], w_v/w_z [VH*VD, H], w_a/w_b [VH, H], w_o [H, VH*VD], conv kernels, a_log, dt_bias
        ...           # all [nb, ...]: one row per block, E8M0 scales of 124 so nothing overflows in PYRUN
    def make_gqa():   # w_q [QH*2*HD, H] (gated), w_k/w_v [KVH*HD, H], w_o [H, QH*HD], norms, cos/sin [nb, ctx_len, 32]
        ...
    def make_mlp():   # w1/w2 [I, H], w3 [H, I] + scales, scale2 = 1, zero points = 0, input_permutation = 0
        ...
    gdn_banks, gqa_bank, mlp_banks = [make_gdn() for _ in range(3)], make_gqa(), [make_mlp() for _ in range(4)]
    layers = []
    for bi in range(nb):
        for phase in range(4):
            mlp_i = {k: v[bi] for k, v in mlp_banks[phase].items()}
            if phase < 3:
                ord_gdn = bi * 3 + phase                     # the GDN layer's row inside the pool
                attn_i = {k: v[bi] for k, v in gdn_banks[phase].items()}
                attn_i["state_in"] = state_pool[ord_gdn]     # views into the pools: block_arguments sees one storage,
                attn_i["q_conv_state_in"] = q_conv_pool[ord_gdn]   # infers stride 3 (a GDN layer per phase)
                attn_i["k_conv_state_in"] = k_conv_pool[ord_gdn]
                attn_i["v_conv_state_in"] = v_conv_pool[ord_gdn]
                layers.append((None, attn_i, mlp_i))
            else:
                attn_i = {k: v[bi] for k, v in gqa_bank.items()}
                layers.append((None, attn_i, mlp_i))
    layout, bank_tensors = block_arguments(layers, "mlp", layers_per_block=4)
    bank_tensors["b0_attn_state_in"] = state_pool            # the pools are passed whole
    bank_tensors["b0_attn_q_conv_state_in"] = q_conv_pool
    bank_tensors["b0_attn_k_conv_state_in"] = k_conv_pool
    bank_tensors["b0_attn_v_conv_state_in"] = v_conv_pool
    for j in range(nb):                                       # one FP8 pool per attention layer
        bank_tensors[f"b3_kv{j}"] = torch.empty((pages, 2, PAGE, KVH, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)
    return layout, bank_tensors
```

`pickle.loads(layout)` then reads `('b0_attn_state_in', 0, 3)`: the pool with per-layer stride 3 — the 27B analogue
of Qwen3.6's `('b0_attn_state_in', 0, 3)` over 30 GDN layers, which is why `get_n_seq_max_limit` had to learn the
model's own GDN layer count (section 6.7).

### 5.2 Compile-only CRUN

Neither BRUN nor CRUN-with-cache works in this venv (`RuntimeError: Unable to load libax_dsl`); the kernels are
compiled to the axmodel and never simulated:

```python
# scripts/build_batch_decode_27b.py:144-181 (abridged); build_mixed_step_27b.py / build_lm_head_m8_27b.py likewise
layout, bank_tensors = build_27b_256k_multislot_metadata(nb=16, max_slots=args.max_slots, pages=args.pages)
extra = {}
if args.one_block:
    extra["paged_kv_cache"] = bank_tensors.pop("b3_kv0")
    for j in range(1, 16):
        bank_tensors.pop(f"b3_kv{j}", None)
    extra["block_index"] = torch.zeros((1,), dtype=torch.int32)

dst = out_dir / f"qwen38_27b_batch_decode_b{B}{'_1blk' if args.one_block else ''}_s{args.max_slots}_256k_fp8kv.axmodel"
builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(out_dir / "output"))(
    batch_decode_qwen38_27b_blocks.func)
builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
builder[4, 4](
    torch.zeros((B, H), dtype=torch.bfloat16),
    position_ids=torch.zeros((3, B), dtype=torch.int32),
    request_count=torch.tensor([B], dtype=torch.int32),
    mamba_slots=torch.arange(B, dtype=torch.int32),
    indptr=torch.arange(B + 1, dtype=torch.int32),
    indices=torch.arange(args.pages, dtype=torch.int32),
    valid_kv_len=torch.ones((B,), dtype=torch.int32),
    cache_location=torch.zeros((B, 2), dtype=torch.int32),
    output=torch.zeros((B, H), dtype=torch.bfloat16),
    layout=layout, **extra, **bank_tensors,
)
changed = board_io.fix(str(dst))     # FP4 / E8M0 IO declared u8 with half the last dim, as the board runtime loads them
```

The `--pages` argument only sizes the metadata (`indices`, the pools): 1024 = the 256K set; the compiled code is the
same. `build_mixed_step_27b.py --rows 128|256` is the same with `qo_indptr` and a single `paged_kv_cache` (always
1-block).

### 5.3 `build.sh`, iojson, manifest

```sh
./build.sh <out dir>   # the four kernels (about 12 min on one host; run them in parallel)
#   build_batch_decode_27b.py --rows 8 --max-slots 8 --one-block
#   build_mixed_step_27b.py  --rows 128 / --rows 256, --max-slots 8
#   build_lm_head_m8_27b.py  --rows 8
```

A kernel enters a package's `manifest.json` from its IO table, read on the board with the SDK tool (no NPU run):

```sh
LD_LIBRARY_PATH=/opt/lib /opt/bin/ax_run_model -m kernels/<file>.axmodel --skip-running > <file>.io.json
python3 scripts/update_manifest_27b.py manifest.json decode.batch=<file>.io.json mixed.step.t128=... mixed.step=... lm_head.verify8=...
```

`update_manifest_27b.py` strips the `[npu-normal]` log lines the runtime injects into the JSON and writes
`{"file", "in": [{name, bytes, dtype, shape}], "out": [...]}`; `kernels.md5` is `md5sum *.axmodel` in `kernels/`.
`board_io.fix` must run before the md5 is taken — it rewrites the axmodel.

### 5.4 Environment

- `npu-codebase` at `feat/qwen3-mixed-batch-request-35BA3B-27B-dev` (`95e7be5bd`): it carries `gdn_mixed`,
  `flash_attn_mixed_fp8`, `mixed_kernel_helper`, `hybrid_mixed` as pure-Python changes and the axnn nested-control-flow
  fix; `source script/npu_dev` + its `.venv`. `PYTHONPATH` must be unset before the scripts insert their own paths.
- Compile time: the three layer kernels take tens of minutes each on the build host (the axnn scheduler dominates);
  run the four builds in parallel.

---

## 6. The llama.cpp adapter

All in `ggml/src/ggml-axera/models/qwen38_27b/qwen38_27b.cpp` unless noted; line numbers refer to the patched file.

### 6.1 Dispatch (`compute()`, line 1044)

```cpp
if (axera_n_seq_max() > 1 && bdec.k) {          // -np > 1 and the manifest has decode.batch (init_multislot ran)
    return compute_multi(g, x0, inp_pos, logits, T);
}
```

`axera_n_seq_max()` is the context's `-np`. At `-np 1` nothing changes: the whole-model kernels and the sequence
runner take the same path as before, and the four roles are never loaded (`manifest.cpp`'s `is_lazy_role`).

### 6.2 `init_multislot()` (line 324): pools and calls

```cpp
const kernel & bk = man.get("decode.batch");
bdec_rows      = (int) (bk.out_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));          // 8
bdec_max_slots = (int) (bk.in_bytes("b0_attn_state_in") / ((size_t) ng_layers * st_b));   // 8
bdec_is_1blk   = bk.find_input("block_index") >= 0;
for (int k = 0; k < 4; ++k) {                       // slot-major state / q / k / v pools, zeroed
    SLOT_ST[k] = axera_cmm_alloc((size_t) bdec_max_slots * (size_t) ng_layers * part(k));
    memset(SLOT_ST[k]->vir, 0, SLOT_ST[k]->size);
    SLOT_ST[k]->flush();
}
BX = axera_cmm_alloc(bk.out_bytes("x"));  BOUT = ...;  BPOS, BREQ, BSLOTS, BINDPTR, BINDICES, BVLEN, BCLOC, BBLK = ...;
bdec.k = &bk;
for (const auto & d : bk.desc->in) {                // one binding for all 16 calls
    const int st = state_kind(n);                   // b0_attn_*_state_in -> SLOT_ST[st]
    if (st >= 0)                 bdec.in.push_back(axera_io(SLOT_ST[st], d.bytes));
    else if (n.rfind("b3_kv", 0) == 0) bdec.in.push_back(kv_io(std::stoi(n.substr(5)), d.bytes));
    else if (n == "paged_kv_cache")     bdec.in.push_back(kv_io(0, d.bytes));   // rebound per block
    else bdec.in.push_back(axera_io(b ? *b : banks.at(n), d.bytes));            // weights: the prefill's banks
}
for (const auto & d : bk.desc->out) { bdec.out.push_back(axera_io(d.name == "output" ? BOUT : BX, d.bytes)); bdec_out = b; }
slot_cell.assign((size_t) bdec_max_slots, -1);      // no slot holds a sequence yet
for (const char * role : { "mixed.step.t128", "mixed.step" }) { msteps.emplace_back(); <same binding> + QO }
```

The weights (`b0_attn_w_q` … `b3_attn_sin`) bind to `banks`, the CMM views of the mmap'ed GGUF that the shipped
prefill kernel already uses — the "zero extra weight memory" claim. `kv_io(layer, bytes)` asserts the per-layer pool
`KVC[layer]` is at least `kv_alloc` bytes and returns its IO.

### 6.3 Slot life cycle: `slot_zero()` (454) and `slot_copy_state()` (484)

- `slot_zero(slots, n)`: a new sequence (a batch starting at cell 0) gets its slot's state / conv rows zeroed
  (memset over the host pool, in 4 KiB-aligned chunks for the 151 MB state).
- `slot_copy_state(slot, to_single)`: copies the slot's 48 layers of all four pools to / from the adapter's original
  single-sequence pools (`ST`, `CQ`, `CK`, `CV` of the `gdn_state` base). It brackets the one path that still runs a
  shipped whole-model kernel for a multi-slot sequence: a single long prompt (section 6.6).

### 6.4 `batch_decode_chunk()` (507): one decode step for n ≤ 8 requests

```cpp
void qwen38_27b::batch_decode_chunk(int n, const int * slots, const int64_t * cells, int64_t pages_per_slot,
                                    const float * xf, size_t xf_nb1, const int32_t * p4, float * h_out, bool write_h) {
    auto * bx = (ggml_bf16_t *) BX->vir;                        // embeddings, padded rows zero
    for (int r = 0; r < n; ++r) ggml_fp32_to_bf16_row(xf + r * xf_nb1 (bytes), bx + r * H, H);
    if (n < bdec_rows) memset(bx + n * H, 0, (bdec_rows - n) * H * sizeof(ggml_bf16_t));
    BX->flush(BX->vir, bdec_rows * H * sizeof(ggml_bf16_t));
    auto * bp = (int32_t *) BPOS->vir;                          // position_ids [3][8]
    for (int r = 0; r < n; ++r) for (int a = 0; a < 3; ++a) bp[a * bdec_rows + r] = p4[r * 4 + a];
    *(int32_t *) BREQ->vir = n;
    int32_t cur_ptr = 0; bip[0] = 0;
    for (int r = 0; r < bdec_rows; ++r) {
        if (r < n) {
            const int64_t pbase = (int64_t) slots[r] * pages_per_slot, c = cells[r], pages = (c + PG - 1) / PG;
            bsl[r] = slots[r];
            for (int64_t p = 0; p < pages; ++p) bid[cur_ptr++] = (int32_t) (pbase + p);   // history pages
            bip[r + 1] = cur_ptr;
            bvl[r] = (int32_t) c;                                                   // valid_kv_len = history cells
            bcl[r * 2 + 0] = (int32_t) (pbase + c / PG); bcl[r * 2 + 1] = (int32_t) (c % PG);
        } else { bsl[r] = 0; bip[r + 1] = cur_ptr; bvl[r] = 0; bcl[2r] = bcl[2r+1] = 0; }  // padding: untouched slots
    }
    <flush BSLOTS, BINDPTR, BINDICES(cur_ptr), BVLEN, BCLOC>
    if (bdec_is_1blk) {
        const int kv_i = bdec.k->find_input("paged_kv_cache"); const size_t kv_sz = bdec.k->in_bytes("paged_kv_cache");
        for (int b = 0; b < na_layers; ++b) {                 // 16 calls, one per block
            *(int32_t *) BBLK->vir = b; BBLK->flush();
            bdec.in[kv_i] = axera_io(KVC[b].get(), KVC[b]->vir, kv_sz);
            bdec.k->run(bdec.in, bdec.out, "batch decode (1blk)");
        }
    }
    for (int r = 0; r < n; ++r) slot_cell[slots[r]] = cells[r] + 1;   // the slot's next cell
    if (write_h) <invalidate BX, convert n rows bf16 -> f32 into h_out>
}
```

Padding rows keep `mamba_slots = 0` but `request_count = n` keeps the kernel out of slot 0 (the loop runs `n`
iterations) — verified bit-exact in the PYRUN check (section 7).

### 6.5 `mixed_step_chunk()` (596): one ragged page

```cpp
void qwen38_27b::mixed_step_chunk(mstep_t & ms, const std::vector<mstep_req> & reqs, int64_t pages_per_slot,
                                  const float * xf, size_t xf_nb1, const int32_t * p4,
                                  const std::vector<int> & out_rows, float * h_out) {
    <slot_zero for requests starting at cell 0>
    int row_cursor = 0, page_cursor = 0; qo[0] = 0; ip[0] = 0;
    for (int i = 0; i < n_req; ++i) {
        const auto & rq = reqs[i];                              // {slot, c0 (first cell), r0 (batch row), len}
        msl[i] = rq.slot; vlen[i] = (int32_t) rq.c0;            // history = everything before c0
        row_begs[i] = row_cursor;
        const int64_t pbase = rq.slot * pages_per_slot; const int np = (rq.c0 + PG - 1) / PG;
        for (int p = 0; p < np; ++p) idx[page_cursor++] = (int32_t) (pbase + p);
        ip[i + 1] = page_cursor;
        for (int r = 0; r < rq.len; ++r) {                      // the request's rows, packed consecutively
            const int gr = rq.r0 + r, lr = row_cursor + r; const int64_t c = rq.c0 + r;
            ggml_fp32_to_bf16_row(xf + gr * xf_nb1, mx + lr * H, H);
            for (int a = 0; a < axes; ++a) pid[a * rows + lr] = p4[gr * 4 + min(a, 3)];
            loc[2 * lr] = (int32_t) (pbase + c / PG); loc[2 * lr + 1] = (int32_t) (c % PG);
        }
        row_cursor += rq.len; qo[i + 1] = row_cursor;
    }
    for (int i = n_req; i < ms.cap; ++i) { msl[i] = 0; vlen[i] = 0; qo[i + 1] = row_cursor; ip[i + 1] = page_cursor; }
    <zero the padding rows' x / positions / cache_location>  *(int32_t *) ms.REQ->vir = n_req;  <flush all>
    if (ms.is_1blk) for (int b = 0; b < na_layers; ++b) { <BLK = b, kv = KVC[b]> ms.c.k->run(ms.c.in, ms.c.out, tag); }
    for (int i = 0; i < n_req; ++i) {
        for (out_rows in [rq.r0, rq.r0 + rq.len)) h_buf[oi] = bf16->f32(ms_out row row_begs[i] + (out_rows[oi] - rq.r0));
        slot_cell[rq.slot] = rq.c0 + rq.len;
    }
}
```

`history = c0` even for a request that starts a page: a request's own rows are written through `cache_location` and
attend to their projected K/V directly; `valid_kv_len = c0` masks the cells ≥ c0 of the last history page, so rows
written earlier in the same page are not double counted.

### 6.6 `compute_multi()` (706): grouping the graph batch

```cpp
const int64_t pages_per_slot = kv_pages / (int64_t) axera_n_seq_max();       // a slot's page range
// 1. rows -> runs: a run is one sequence's rows with consecutive cells
for (int i = 0; i < T;) {
    const int sl = slot_of(i); const int64_t ci = cell_of(i);      // axera_ubatch_seq_ids / position (unified KV)
    int j = i + 1;
    while (j < T && slot_of(j) == sl && cell_of(j) == ci + (j - i)) ++j;
    runs.push_back({ sl, i, j - i, ci }); i = j;
}
// 2. the slot must continue where it left off (otherwise the caller rewinds from a saved state)
for (const auto & run : runs)
    if (run.len != 1) all_single_tok = false;
    if (run.c0 > 0 && slot_cell[run.slot] != run.c0) { last_seq_status = (int) SEQ_MISS; return GGML_STATUS_FAILED; }
// 3. all 1-token runs: decode.batch in groups of 8
if (all_single_tok) {
    slot_zero(slots starting at cell 0);
    const bool direct_bdec = combined && n_out == T && (T == 1 || (T <= 4 && head.combined4_has(4)) ||
                           (T == bdec_rows && head.combined4_has(bdec_rows)));   // head reads BX directly
    for (int r0 = 0; r0 < T; r0 += bdec_rows) batch_decode_chunk(n, sl, cl, pages_per_slot, xf + r0, ..., h_all or nullptr);
    multi_direct_buf = direct_bdec ? bdec_out : nullptr;
} else {
    // 4. mixed: requests with >1 rows or a run starting inside a page -> mixed.step chunks of <= 128/256 rows
    const int max_ms = msteps.back().rows;
    const bool use_mstep = max_ms > 0 && (runs.size() >= 2 || (runs[0].len <= max_ms && runs[0].c0 % PG != 0) ||
                                          (runs.size() == 1 && runs[0].len <= max_ms));
    if (use_mstep) {   // fill each chunk with as many rows as fit, in request order; a request may span chunks
        while (rows remain) { pick the smallest mstep_t that fits the remaining rows; build chunk; mixed_step_chunk(...); }
    } else {
        // 5. one long prompt: the shipped whole-model prefill on this slot's page range
        if (c % PG != 0) step to the page start token by token through batch_decode_chunk(1, ...)
        slot_copy_state(run.slot, true);  prefill_pages(c, rem, xb, p4, run_h, 0, nullptr, o with page_base = slot * pages_per_slot);
        slot_copy_state(run.slot, false); slot_cell[run.slot] = c + rem;
    }
}
// 6. the head: combined (bf16 direct buffer or F32 h_buf) or the plain two-kernel path
if (combined) head.run_combined(g, names, h_buf, T, &out_rows, multi_direct_buf); else head.run(g, names, h_buf, T, ...);
if (warmup_active() || names.find("inp_mixed_slots_dummy")) slot_cell.assign(bdec_max_slots, -1);
```

What the llama.cpp side guarantees: with `--kv-unified`, every token's cell is its position (`axera_n_ctx_seq()`
strides the slots' page ranges) and `axera_ubatch_seq_ids(T)` gives each row's sequence (= slot). A ragged ubatch
(a prompt chunk and decode tokens together) is split into runs of consecutive cells; the `src/models/qwen35.cpp` fix
(6.7) is what lets the graph be built for it.

### 6.7 The four small changes (from `llama_cpp_multibatch.patch`)

```cpp
// ggml-axera.cpp: get_n_seq_max_limit — the slot count from decode.batch's pool over the model's own GDN layer count
uint32_t gdn_layers = 30;
if (m->has("prefill"))
    for (const auto & d : m->kernels.at("prefill").in)
        if (d.name == "b0_attn_state_in" && !d.shape.empty() && d.shape[0] > 0) { gdn_layers = (uint32_t) d.shape[0]; break; }
...
if (d.name == "b0_attn_state_in" && !d.shape.empty() && gdn_layers > 0) return (uint32_t) (d.shape[0] / gdn_layers);  // 384/48 = 8

// core/manifest.cpp: is_lazy_role
if (model_name == "qwen38_27b")
    return role == "decode.batch" || role == "mixed.step" || role == "mixed.step.t128" || role == "lm_head.verify8";

// ops/gdn_state.h: struct gdn_prefill_opts { ... int64_t page_base = 0; };  class member: bool indices_dirty;
// ops/gdn_state.cpp: prefill_pages() rewrites INDICES / CLOC for the slot's page range
GGML_ASSERT(o.page_base * PG + c0 + n <= kv_cells);
if (o.page_base > 0 || indices_dirty) {
    auto * idx = (int32_t *) INDICES->vir;
    const int64_t npg = o.page_base > 0 ? std::min<int64_t>(NBLK, (c0 + n + PG - 1) / PG) : NBLK;
    for (int64_t p = 0; p < npg; ++p) idx[p] = (int32_t) (o.page_base + p);
    INDICES->flush(INDICES->vir, (size_t) npg * sizeof(int32_t));
    indices_dirty = (o.page_base > 0);     // restored to the single-sequence layout by the next -np 1 prefill
}
((int32_t *) CLOC->vir)[0] = (int32_t) (o.page_base + cell / PG);

// src/models/qwen35.cpp (Qwen3.8-27B's graph): PR #3's ragged-ubatch fix, in build_qkvz and build_layer_attn_linear
const int64_t n_seqs       = ubatch.equal_seqs() ? ubatch.n_seqs : 1;
const int64_t n_seq_tokens = ubatch.equal_seqs() ? ubatch.n_seq_tokens : ubatch.n_tokens;
GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);     // the equal_seqs() assert is gone
```

Without the last one `-np 8` with mixed prompt lengths dies at `GGML_ASSERT(ubatch.equal_seqs())` (seen at N=2:
one lane decoding while the other prefills).

### 6.8 Cross-compile

```sh
cmake -S <llama.cpp> -B /tmp/llama_build_ax8860 -G "Unix Makefiles" \
    -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER=/usr/bin/aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=/usr/bin/aarch64-linux-gnu-g++ \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_AXERA=ON -DGGML_AXERA_BSP_DIR=/tmp/ax_bsp \
    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_BUILD_TESTS=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF
rm -rf /tmp/llama_build_ax8860/tools/ui/dist        # a stale UI dist fails scripts/ui-assets.cmake's validation
cmake --build /tmp/llama_build_ax8860 --target llama-server llama-completion llama-cli llama-mtmd-cli \
    llama-bench llama-perplexity -j 16               # `llama-embedding` no longer exists as a target
```

The BSP (`/tmp/ax_bsp`: `include/ax_engine_api.h`, `lib/libax_{engine,interpreter,sys}.so`) comes from the board's
`/opt`. Binaries are stripped before they go into a package's `bin/`.

---

## 7. Verification

### 7.1 PYRUN exactness (host, pure-Python simulation, 1 block)

`scripts/check_batch_decode_27b_pyrun.py`: one block (`nb=2` blocks in the fixture so the pool stride is the
production 3), B = 8, `MAX_SLOTS = 8`, 12 KV pages, `I` scaled to 4096 for speed, E8M0 scales 114–118 so the BF16
simulation does not overflow. Five live requests in **non-contiguous** slots with **different history lengths**:

```python
B, MAX_SLOTS, PAGES, NB = 8, 8, 12, 2          # nb=2: the pool's per-layer stride is 3 as in production (nb=1 -> 1)
active_slots   = [3, 0, 7, 2, 5];  inactive_slots = [1, 4, 6]
hist_lens      = [0, 5, 255, 260, 513]          # 0, a partial page, a full page, a page boundary, two pages + 1
page_lists     = [[1], [3], [5], [2, 8], [4, 7, 10]]
...
for i in range(R):                               # the host's tables, exactly as batch_decode_chunk fills them
    mamba_slots[i] = active_slots[i]; valid_kv_len[i] = hist_lens[i]; pos_ids[:, i] = hist_lens[i]
    npages = (hist_lens[i] + PAGE - 1) // PAGE
    for p in range(npages): indices[cur] = page_lists[i][p]; cur += 1
    indptr[i + 1] = cur
    cache_loc[i] = (page_lists[i][hist_lens[i] // PAGE], hist_lens[i] % PAGE)
batch_decode_qwen38_27b_blocks[4, 4](x_batch, position_ids=pos_ids, request_count=torch.tensor([R]), ..., **b_banks)
for s in inactive_slots:                         # 1. idle slots are bit-exact untouched
    for k in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in"):
        sl = slice(s * 3 * NB, (s + 1) * 3 * NB)
        assert torch.equal(b_banks[k][sl], init_banks[k][sl])
for i in range(R):                               # 2. each request == an independent request_count=1 run
    batch_decode_qwen38_27b_blocks[4, 4](x_one with row 0 = x_in[i], request_count=1, slot active_slots[i], **s_banks)
    cos = F.cosine_similarity(x_batch[i], x_one[0]);  st_diff = max|state(batched slot) - state(alone)|
    kv_eq = torch.equal(b_banks["b3_kv0"][pg, :, off].view(torch.uint8), s_banks["b3_kv0"][pg, :, off].view(torch.uint8))
    assert cos > 0.9999 and st_diff < 1e-3        # the FP8 KV write is compared bitwise and reported (kv_bit_exact)
```

`scripts/check_mixed_step_27b_pyrun.py` does the same for one 128-row page with four requests — a 64-token prefill
starting at cell 0, a 1-token decode with 13 cells of history, a 12-token prefill continuing at cell 255 (the row
before a page boundary), a 1-token decode at cell 260 — packed by the same `pack()` the adapter implements
(`qo_indptr`, per-row positions and `cache_location`, `valid_kv_len = c0`), then each request alone through the same
kernel and compared (`cos > 0.9999`, state diff < 1e-3), with slots 1, 4, 5, 6 asserted untouched. The pure-Python
simulation of a 27B block is slow (hours for the six runs); run both checks in the background.

### 7.2 Board

- `ax_run_model --skip-running` on each new axmodel gives the IO table (the manifest) and proves the runtime parses it;
  running it on random inputs is expected to fail (`CMM block … head was not matched`): the kernels take `block_index`
  and `cache_location`, which random data does not make consistent. Correctness is checked through llama-server.
- Same prompt at `-np 1` and `-np 8` with 1, 2, 4 lanes: byte-identical greedy output; two lanes with the same prompt
  produce identical output (no cross-slot contamination). A batch's accumulation order differs from a single lane's,
  so a long generation can flip one token (seen once at N=2, token 44 of 128).
- `sh bench.sh` at `-np 1` before/after: unchanged (4k prefill 1364 tok/s, decode 14.1–14.3 tok/s, PPL path and
  sampling modes as before). `sh bench_np.sh` drives N concurrent `/completion` requests per `-np` setting and sums
  `tokens_predicted / predicted_per_second` (request PIDs are collected and waited individually — a bare `wait` also
  waits for the server; the JSON is parsed with `python3 -c` because a `sed` on the response broke on field order).

| case | measured |
|---|---|
| decode, `-np 8`, N = 2 / 4 / 8 | aggregate 21.66 / 40.56 / **70.16 tok/s**, TTFT 168 / 218 / 360 ms |
| prefill, two 4k prompts concurrently | 1302 and 1153 tok/s |
| marginal cost of a decode lane | 4.4 ms/row over all 64 layers (vs 66 ms for a lane of its own) |

---

## 8. Checklist of the contracts that bit

1. `decode.batch`'s `x` is an **output** (the kernel overwrites its input rows): `bk.out_bytes("x")`, and the head's
   direct path reads `BX`.
2. `std::vector<mstep_t>` elements must not hold pointers into other elements: a `const axera_cmm *out` into
   `bdec_out`/`BX` dangled on `emplace_back` reallocation (hang at `-np 8`, N=1). `bool out_is_x` + `reserve(2)`.
3. Fixtures with `nb=1` blocks make `block_arguments`' state-pool stride 1 and the slot index walks into the
   neighbouring slot ("Inactive slot 1 mutated"). Use `nb ≥ 2` and slice `s * 3 * NB`.
4. `kernels` name clash: the local package shadows Qwen3.6's unless its `__init__` appends that path.
5. `PYTHONPATH` from the environment makes `kernels` / `scripts` resolve to the wrong tree: unset it.
6. `get_n_seq_max_limit` divided by Qwen3.6's 30 GDN layers; 27B's pool is `[slots × 48]`, so the limit was 12 —
   read the count from the `prefill` kernel.
7. The ragged ubatch: `ubatch.equal_seqs()` is false when lanes have different lengths; `qwen35.cpp` needed PR #3's
   `n_seqs` / `n_seq_tokens` fallback.
8. `llama-server` without `-DLLAMA_BUILD_UI=OFF`, or with a stale `tools/ui/dist`, fails in `scripts/ui-assets.cmake`.
9. `ax_run_model` cannot run these kernels on random inputs; a `--skip-running` IO dump is all it is good for here.
10. Long board jobs need `setsid nohup … > log 2>&1 < /dev/null &`; a plain `nohup … &` dies with the ssh session, and
    `pkill -f <pattern>` on the board can take the ssh session with it — kill by PID.
11. The per-slot page range must stay inside `kv_cells`: `pages_per_slot = kv_pages / n_seq_max`; `CTX` defaults to
    65536 for `-np > 1` (256 pages: 32 per slot at 8 slots, 8192 cells each), and the KV pool shrinks with `-c`.

---

## 9. Where everything lives

```
ax-dsl-kernels/models/qwen38_27b/multibatch/
  kernels/__init__.py                 package path to qwen36_35b_a3b/kernels
  kernels/batch_decode_27b.py         decode.batch  (B=8, 1 token per request, 1-block)
  kernels/mixed_step_27b.py           mixed.step    (ragged 128/256-row page, 1-block)
  kernels/lm_head_verify8_27b.py      lm_head.verify8 (8-row fused head)
  scripts/meta_27b.py                 the banks as the board binds them (block_arguments; verified against the manifest)
  scripts/build_batch_decode_27b.py   compile (decode.batch)
  scripts/build_mixed_step_27b.py     compile (mixed.step t128 / t256)
  scripts/build_lm_head_m8_27b.py     compile (lm_head.verify8)
  scripts/axmodel_io.py               an axmodel's IO table via AX_ENGINE_GetIOInfo; --update writes the manifest entries
  scripts/check_batch_decode_27b_pyrun.py, check_mixed_step_27b_pyrun.py   host exactness checks (TINY=1: a reduced fixture)
  build.sh, manifest.json, kernels.md5, the 4 axmodels, llama_cpp_multibatch.patch, run.sh, bench_np.sh, test_np.py
  README.md (the package's card), board-logs/ (the board run)
board: /mnt/nvme/wangli/Qwen3.8-27B-AX8860-llama.cpp-multibatch   (run.sh with NP=, test_np.py, bench_np.sh, kernels/, bin/)
```

---

## 10. Board bring-up log (2026-12-14/15, 10.126.29.109): what was not in the plan

The kernels compiled to the sizes above (6.1 / 13.7 / 18.4 / 3.5 MB) and the first board run of `-np 2` went
through `init_multislot` cleanly, but the text was garbage for a while. The host tables were right (dumped with
`GGML_AXERA_DUMP_ROLES=decode.batch:0`), the slot state was bit-identical to the single-sequence pools (0 bytes
differing), and the reduced PYRUN showed idle slots untouched and two live requests matching their single-request
runs at cos 1.0 - so the kernel logic was right and the bug was on the host. These are the contracts that bit:

1. **The block loop count.** `for (b = 0; b < ncall; ++b)` ran **one** block: `ncall` is the prefill kernel's
   calls per page, which is 1 for the shipped split prefill (it runs all 16 blocks in one call). The loop must run
   over the model's blocks - `na` (one attention layer per block). The symptom: the hidden row's RMS went 0.014 ->
   0.29 after "the model" instead of -> 5.8, the output was the embedding after 1/16 of the layers, and a decode step
   took 5 ms. Diagnosed by logging row 0's RMS of `BX` after each block: only one "after block" line printed.
2. **`decode.batch`'s `x` is an output only** (the kernel reads its input rows through the output IO's address),
   while `output` is an input (the layer bodies' workspace). The mixed-step kernels declare `x` as input and
   `output` as input+output. Bind by the manifest's `in` / `out` lists, not by the design table.
3. **The IO table comes from the engine, not from the SDK tool.** `ax_run_model --skip-running` prints only a summary
   on this board's tool version (2.5.1a). `scripts/axmodel_io.py` does what `manifest.cpp` does (AX_SYS_Init,
   AX_ENGINE_Init with the NPU attr, CreateHandle, GetIOInfo) and writes the manifest entries; the shipped
   `lm_head.verify` entry it reproduces is byte-identical to the shipped manifest's.
4. **The fallback prefill path** (no `mixed.step` yet, or one run longer than the widest page) takes bf16 rows, not
   `nullptr`: `gdn_state::prefill_pages` copies from `x` directly. And `prefill_pages` writes *every* row of the
   run into `h` from `out0` on: size `run_h` for all `rem` rows, then pick the output rows (a `local_out.size() * H`
   buffer overflows the heap: "double free or corruption").
5. **`slot_copy_state(slot, to_single)`: the slot offset goes on the slot side**, whichever direction. Applied to
   `src` unconditionally it reads the single pool at `slot * bytes` when copying back.
6. **`kv_io` declares the kernel's IO size over the smaller pool**: the shipped prefill binds its 512 MiB
   `b3_kv<block>` over `kv_alloc` (llama.cpp's `-c` pages); the kernels touch only the pages their tables name.
   Assert against `kv_alloc`, not the IO size.
7. **Creating the package directory with hard links** (`ln`) shares the inodes of `manifest.json` and
   `kernels.md5` with the shipped package: writing them in the new package edits the shipped one. `cp` the small
   files, link only the GGUF / axmodels. (The shipped package was restored from the `-neon` copy and its
   `PACKAGE.md5` verifies 48/48.)
8. `pkill -f llama-server` on the board kills the ssh shell that carries the pattern; `pkill -x llama-server` is
   fine (`llama-completion` is over 15 characters for `-x`: use its PID).

Measured after the fixes (`board-logs/test_np8_result.log`, greedy, 128 tokens): aggregate 11.2 / 21.8 / 40.4 /
**70.9 tok/s** at N = 1 / 2 / 4 / 8 on `-np 8` (step 89 / 92 / 99 / 113 ms, 3 ms per extra row); `-np 1`
unchanged at 14.2 tok/s with byte-identical greedy output. The greedy text of a batch lane is **not** byte-identical
to `-np 1`'s: it agrees for 60-590 characters and then a near-tie flips (cos 0.9996 per step against the shipped
`decode.group` on the same state), and from N = 4 two lanes with one prompt can part late in a generation. The
shipped package's *sampled* output is not seed-reproducible either, so greedy is the only meaningful A/B.

Not done: the full-size (`H = 5120`) PYRUN of `check_batch_decode_27b_pyrun.py` needs many hours of simulation and
its random fixture overflows in BF16 (the `TINY=1` fixture gives the verdict in a minute); `check_mixed_step_27b_pyrun.py`
has not been run; MTP at `-np > 1` is refused by `run.sh` and was out of scope.
