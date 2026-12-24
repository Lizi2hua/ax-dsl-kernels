"""Compile the unified ViT with runtime weight inputs (supports 512, 1024, or 1536 patches)."""
import os
from pathlib import Path

import torch
import axnn.dsl as ax


def compile_vit(folder, patches=1536):
    os.environ["VIT_N"] = str(patches)
    import q3vl30_vit as V
    from q3vl30_vit_full import ORDER, vit_full

    N, H, F, OUT, CORES = V.N, V.H, V.F, V.OUT, V.CORES
    HD, CP, BC, QB, MERGE = V.HD, V.CP, V.BC, V.QB, V.MERGE
    L = V.VC["depth"]
    G = MERGE * MERGE
    HC = H // CORES
    rng = torch.Generator().manual_seed(20261120)

    def rnd(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=rng) * 0.02).to(dtype)

    stacked = lambda shape: rnd((L,) + shape)  # noqa: E731
    dstack = lambda shape: rnd((3,) + shape)  # noqa: E731
    a = {
        "px": rnd((N, CP)),
        "pos": rnd((N, H)),
        "cos": rnd((N, HD // 2)),
        "sin": rnd((N, HD // 2)),
        "kmask": torch.zeros((N // BC, QB, BC), dtype=torch.bfloat16),
        "nblk": torch.tensor([N // BC], dtype=torch.int32),
        "w_patch": rnd((H, CP)),
        "b_patch": rnd((H,)),
        "ln1_w": stacked((H,)),
        "ln1_b": stacked((H,)),
        "w_qkv": stacked((3 * H, H)),
        "b_qkv": stacked((3 * H,)),
        "w_o": stacked((H, H)),
        "b_o": stacked((H,)),
        "ln2_w": stacked((H,)),
        "ln2_b": stacked((H,)),
        "w_up": stacked((F, H)),
        "b_up": stacked((F,)),
        "w_down": stacked((H, F)),
        "b_down": stacked((H,)),
        "post_w": rnd((H,)),
        "post_b": rnd((H,)),
        "w0": rnd((G * H, G * H)),
        "b0": rnd((G * H,)),
        "w2": rnd((OUT, G * H)),
        "b2": rnd((OUT,)),
        "ds_post_w": dstack((G * H,)),
        "ds_post_b": dstack((G * H,)),
        "ds_w0": dstack((G * H, G * H)),
        "ds_b0": dstack((G * H,)),
        "ds_w2": dstack((OUT, G * H)),
        "ds_b2": dstack((OUT,)),
        "xr": torch.zeros((CORES, N, H), dtype=torch.bfloat16),
        "qo": torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
        "ko": torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
        "vo": torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
        "ao": torch.zeros((CORES, N, HC), dtype=torch.bfloat16),
        "out": torch.zeros((N // G, OUT * 4), dtype=torch.float32),
        "xo": torch.zeros((N, H), dtype=torch.bfloat16),
    }

    ax.init(chip_num=1)
    kernel = ax.builder(
        run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=folder / "cache", dump_path=folder / "graph"
    )(vit_full)
    return Path(kernel[CORES, CORES].compile(*[a[name] for name in ORDER]))
