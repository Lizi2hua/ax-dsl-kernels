"""Compile Roofline Full-BF16 LLM kernels: prefill64 (tail), verify8 (12-layer speculative verify), prefill1024 (fast)."""
import os, shutil, sys, time
from pathlib import Path
import torch

os.environ["USVG_SKIP_UNUSED_HEAD_POST"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import axnn.dsl as ax
from build_llm_bf16 import (
    H, VOCAB, MAX_CTX, DEFAULT_CONTEXT_PAGES, HEADROOM_PAGES, MOE_LAYERS,
    CHUNK_N, CHUNK_TOP, HEAD_ROWS_PREFILL,
    make_layouts_bf16_random, head_weights_bf16_random, rope_tables,
    create_unlimited_svg_kernel, enable_nonzero_padding,
)


def compile_one(out: Path, tag: str, rows: int, moe_groups: int, hr: int, pages: int):
    rng = torch.Generator().manual_seed(20261221)
    lay, bank_weights = make_layouts_bf16_random(moe_groups, pages, rng)
    weights = dict(head_weights_bf16_random(rng))
    weights.update(bank_weights)
    cos, sin = rope_tables(MAX_CTX)
    if rows > 256:
        enable_nonzero_padding()
    cache_dir = out / f"cache_bf16_{tag}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kernel = create_unlimited_svg_kernel(
        sorted(weights.keys()),
        wrapper_dir=cache_dir,
        func_name=f"forward_unlimited_svg_bf16_{tag}",
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=cache_dir,
        dump_path=out / f"artifacts_bf16_{tag}",
    )
    x = (torch.randn(rows, H, generator=rng) * 0.03).bfloat16()
    output = torch.empty_like(x)
    pos = torch.arange(rows, dtype=torch.int32)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(pages, dtype=torch.int32)
    last = torch.tensor([rows], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    vt = torch.tensor([rows], dtype=torch.int32)
    head_rows = torch.arange(rows - hr, rows, dtype=torch.int32) if rows > hr else torch.arange(hr, dtype=torch.int32)
    head_run = torch.ones((1,), dtype=torch.int32)
    layer0_run = torch.ones((1,), dtype=torch.int32)
    head_x = torch.empty((hr, H), dtype=torch.bfloat16)
    head_logits = torch.empty((hr, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((hr,), dtype=torch.int32)
    topk_v = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.float32)
    topk_i = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.int32)
    vmax = torch.empty((1,), dtype=torch.float32)
    sumexp = torch.empty((1,), dtype=torch.float32)

    t0 = time.time()
    print(f"[{tag}] compiling rows={rows} moe_groups={moe_groups} hr={hr} pages={pages} ...", flush=True)
    args = (
        x, pos, indptr, indices, last, loc, output,
        head_x, head_rows, head_run, layer0_run, head_logits, head_ids,
        topk_v, topk_i, vmax, sumexp, cos, sin, lay, vt,
    )
    compiled = Path(kernel[4, 4].compile(*args, **weights))
    dest = out / f"unlimited_svg_{tag}.axmodel"
    shutil.copyfile(compiled, dest)
    print(f"[{tag}] DONE in {time.time()-t0:.1f}s -> {dest} ({dest.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    ax.init(chip_num=1)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out_llm_bf16_roofline"
    out.mkdir(parents=True, exist_ok=True)
    pages = DEFAULT_CONTEXT_PAGES + HEADROOM_PAGES  # 132
    compile_one(out, "prefill64", 64, 1, HEAD_ROWS_PREFILL, pages)
    compile_one(out, "verify8", 8, MOE_LAYERS, 8, pages)
    compile_one(out, "prefill1024", 1024, 1, HEAD_ROWS_PREFILL, pages)
