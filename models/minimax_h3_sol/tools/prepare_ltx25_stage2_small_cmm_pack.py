#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline packer for Stage 2 LTX-2.5 shared + per-block small weights -> CMM pack."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from sgl_kernel_axera.ltx25.pingpong_loader import (
    build_ltx25_small_cmm_pack,
    default_ltx25_small_cmm_pack_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Pack LTX-2.5 Stage 2 shared.pt + 48 blocks' non-FP8 small tensors "
            "(with weight_scale pre-cast to BF16) into a 64B-aligned h3_layout_v1 CMM pack."
        )
    )
    parser.add_argument(
        "payload_dir",
        type=Path,
        help="Path to LTX-2.5 FP8 payload directory (containing meta.json, shared.pt, blocks/)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .st path (default: <payload_dir>/small_weights.bf16scale.cmm.st)",
    )
    args = parser.parse_args()

    dst = args.output or default_ltx25_small_cmm_pack_path(args.payload_dir)
    t0 = time.perf_counter()
    out = build_ltx25_small_cmm_pack(args.payload_dir, dst)
    elapsed = time.perf_counter() - t0
    size_mib = out.stat().st_size / (1024 * 1024)
    print(f"Wrote {out} ({size_mib:.2f} MiB) in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
