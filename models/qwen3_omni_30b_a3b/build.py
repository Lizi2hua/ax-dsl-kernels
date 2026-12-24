"""Build the 16 Qwen3-Omni Thinker (NP=128, multi-bucket decode, multi-res ViT) graphs."""

import argparse
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from verify import HERE, MANIFEST, check_graph, sha256, verify

AX_KERNELS = "ax_kernels-0.1.0-py3-none-any.whl"
AXNN = "axnn-9.0-cp313-cp313-linux_x86_64.whl"
WHEELS = {
    AX_KERNELS: "12c0686077345dd2998b28cb1f44e2db07331a8ce533a61855db16173b0f8e99",
    AXNN: "219b9938ce427569ac11c3aa9f2779462b8d7087b59eff3b776aed4e013e3be2",
}
# Workspace rows, logit rows and the exact patches applied in order.
PROFILES = {
    "prefill": (4096, 256, ["ordered", "prefill"]),
    "prefill_tiny": (256, 1, ["ordered", "prefill_tiny"]),
    "prefill_512": (512, 1, ["ordered", "split"]),
    "prefill_small": (1024, 1, ["ordered", "split"]),
    "prefill_1280": (1280, 1, ["ordered", "split"]),
    "prefill_medium": (1536, 1, ["ordered", "split"]),
    "prefill_2048": (2048, 1, ["ordered", "split"]),
    "prefill_last": (4096, 1, ["ordered", "split"]),
    "decode": (1, 1, ["decode"]),
    "decode.batch4": (4, 4, ["decode"]),
    "decode.batch": (8, 8, ["decode"]),
    "decode.batch16": (16, 16, ["decode"]),
    "audio.enc": (800, 0, []),
    "vit": (1536, 0, []),
    "vit_512": (512, 0, []),
    "vit_1024": (1024, 0, []),
}


def check_toolchain(wheels):
    for name, digest in WHEELS.items():
        if sha256(wheels / name) != digest:
            raise ValueError(f"wrong wheel: {name}")
    if sys.version_info[:2] != (3, 13) or metadata.version("axnn") != "9.0":
        raise RuntimeError("install the supplied axnn wheel in a Python 3.13 environment")
    # Multiple internal toolchains can have the same package version.
    dist = metadata.distribution("axnn")
    with zipfile.ZipFile(wheels / AXNN) as archive:
        for name in archive.namelist():
            if name.startswith("axnn/") and not name.endswith("/"):
                if dist.locate_file(name).read_bytes() != archive.read(name):
                    raise ValueError(f"installed axnn differs from the pinned wheel: {name}")


def prepare(wheel, dest, role):
    if sha256(wheel) != WHEELS[AX_KERNELS]:
        raise ValueError("unexpected ax_kernels wheel")
    dest.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("ax_kernels/"):
                archive.extract(name, dest)
    if role.startswith("prefill"):
        shutil.copyfile(HERE / "src/omni_prefill.py", dest / "omni_prefill.py")
    elif role.startswith("decode"):
        shutil.copyfile(HERE / "src/omni_batch_decode.py", dest / "omni_batch_decode.py")
    for name in PROFILES[role][2]:
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", HERE / "patches" / (name + ".patch")],
            cwd=dest,
            check=True,
        )


def build(wheels, out, roles):
    check_toolchain(wheels)
    out.mkdir(parents=True, exist_ok=False)
    kernels = out / "kernels"
    kernels.mkdir()
    env = dict(os.environ, DISABLE_BF16_NMC="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name in ("PYTHONPATH", "PYTHONOPTIMIZE", "VIT_L", "VIT_N"):
        env.pop(name, None)
    for role in roles:
        rows, heads, _ = PROFILES[role]
        work = out / "work" / role.replace(".", "_")
        prepare(wheels / AX_KERNELS, work / "overlay", role)
        filename = MANIFEST["kernels"][role]["file"]
        print(f"Building {role} -> {filename}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", HERE / "src/compile_one.py", role, str(rows), str(heads), filename],
            env=env,
            cwd=work,
            check=True,
        )
        check_graph(work / filename, role)
        (work / filename).rename(kernels / filename)
    if set(roles) == set(PROFILES):
        shutil.copyfile(HERE / "manifest.json", kernels / "manifest.json")
        verify(kernels, release=False)
    with (kernels / "graph.sha256").open("x") as stream:
        for path in sorted(kernels.iterdir()):
            if path.name != "graph.sha256":
                print(sha256(path), path.name, sep="  ", file=stream)
    print("Output:", kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", help="a new directory")
    parser.add_argument("--wheels", type=Path, help="directory containing the two pinned wheels")
    parser.add_argument("--role", choices=PROFILES, help="only build one profile for development")
    parser.add_argument("--dry-run", action="store_true", help="show profiles without loading the SDK")
    args = parser.parse_args()
    roles = [args.role] if args.role else list(PROFILES)
    if args.dry_run:
        for role in roles:
            rows, heads, patches = PROFILES[role]
            print(role, MANIFEST["kernels"][role]["file"], rows, heads, *patches)
        return
    if args.out is None or args.wheels is None:
        parser.error("provide OUT and --wheels DIR")
    build(args.wheels.resolve(), args.out.resolve(), roles)


if __name__ == "__main__":
    main()
