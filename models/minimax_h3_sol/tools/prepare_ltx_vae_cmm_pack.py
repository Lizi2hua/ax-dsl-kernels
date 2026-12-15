"""Build a 64B-aligned BF16 CMM pack for the LTX-2.5 Video VAE decoder.

The resulting ``h3_layout_v1`` pack file is read directly from disk into AX8860
CMM (via ``cmm_weights.load_pack_into`` / ``load_pack``) during Stage 3 decode,
eliminating per-tensor CPU staging and ``safe_open`` overhead.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sglang.multimodal_gen.runtime.models.adapter.ltx25_memory import (
    build_ltx_vae_cmm_pack,
    default_vae_cmm_pack_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to source LTX Video VAE safetensors checkpoint.",
    )
    parser.add_argument(
        "--output",
        default=None,
        type=Path,
        help="Output .st pack path (default: <input_stem>.bf16.cmm.st next to input).",
    )
    args = parser.parse_args()
    out_path = args.output or default_vae_cmm_pack_path(args.input)
    written = build_ltx_vae_cmm_pack(args.input, out_path, dtype=torch.bfloat16)
    size_mib = written.stat().st_size / (1024 * 1024)
    print(f"Prepared LTX VAE BF16 CMM pack: {written} ({size_mib:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
