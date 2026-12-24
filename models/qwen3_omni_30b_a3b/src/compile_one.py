"""Compile a single profile in a fresh interpreter to isolate DSL globals and operator variants."""

import shutil
import sys
from pathlib import Path


def compile_one(role, rows, heads):
    from config import PAGES, load_config

    load_config()
    folder = Path.cwd()
    if role == "vit" or role.startswith("vit_"):
        from vision import compile_vit

        return compile_vit(folder, patches=rows)
    if role == "audio.enc":
        from audio import compile_audio

        return compile_audio(folder)
    if role == "decode":
        from omni_batch_decode import compile_decode1_online

        return compile_decode1_online(folder, PAGES)
    if role.startswith("decode.batch"):
        from omni_batch_decode import compile_batch_decode

        return compile_batch_decode(folder, PAGES, rows, store_logits=True)
    from text import compile_prefill

    return compile_prefill(folder, rows, heads)


if __name__ == "__main__":
    role, rows, heads, name = sys.argv[1:]
    # Put the per-profile patches ahead of both src/ and site-packages.
    sys.path.insert(0, str(Path.cwd() / "overlay"))
    import ax_kernels

    if Path(ax_kernels.__file__).resolve().parent != Path.cwd() / "overlay" / "ax_kernels":
        raise RuntimeError("expected the private ax_kernels copy")
    binary = compile_one(role, int(rows), int(heads))
    shutil.copyfile(binary, name)
    print(f"Compiled {role} from {binary.name}")
