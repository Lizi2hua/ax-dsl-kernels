"""Compile the optional four-core AX8860 Talker and Code2Wav graphs offline."""

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from verify import HERE, LAYOUTS, PROFILES, check_graph, local_layout, release_digests, sha256, verify

WHEELS = {
    "axnn-9.0-cp313-cp313-linux_x86_64.whl": "219b9938ce427569ac11c3aa9f2779462b8d7087b59eff3b776aed4e013e3be2",
    "ax_kernels-0.1.0-py3-none-any.whl": "12c0686077345dd2998b28cb1f44e2db07331a8ce533a61855db16173b0f8e99",
}


def check_toolchain(wheels):
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("use the Python 3.13 toolchain with the pinned wheels")
    for filename, digest in WHEELS.items():
        path = wheels / filename
        if sha256(path) != digest:
            raise ValueError(f"wrong wheel digest for {filename}")
        # The same package version may identify different internal builds.
        package = filename.split("-")[0]
        dist = metadata.distribution(package)
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.startswith(package + "/") and not name.endswith("/"):
                    if dist.locate_file(name).read_bytes() != archive.read(name):
                        raise ValueError(f"installed package differs from the pinned wheel at {name}")


def build(out, wheels, roles):
    if out.exists():
        raise FileExistsError(f"output already exists at {out}")
    check_toolchain(wheels)
    out.mkdir(parents=True)
    speech = out / "speech"
    for role in roles:
        work = out / "work" / role
        work.mkdir(parents=True)
        path = speech / (role + ".axmodel")
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Compiling {role}", flush=True)
        # A new interpreter and empty cache per role keep single and full builds comparable.
        subprocess.run(
            [sys.executable, "-B", "-u", HERE / "src/compile_one.py", role, path], cwd=work, check=True
        )
        check_graph(path, PROFILES[role])
        identity = "original bytes" if sha256(path) == PROFILES[role]["sha256"] else "different bytes"
        print(f"PASS {role} ABI, {identity}", flush=True)
    if len(roles) == len(PROFILES):
        for group in LAYOUTS:
            folder = speech / group
            (folder / "layout.json").write_text(json.dumps(local_layout(folder), indent=2) + "\n")
        verify(speech, release=False)
    with (out / "graph.sha256").open("x") as stream:
        for path in sorted(speech.glob("*/*")):
            print(sha256(path), path.relative_to(speech), file=stream, sep="  ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", help="a new output directory")
    parser.add_argument("--wheels", type=Path, help="directory containing the pinned development wheels")
    parser.add_argument("--role", choices=PROFILES, help="compile one graph only")
    parser.add_argument(
        "--dry-run", action="store_true", help="list selected AXModels without importing AXNN"
    )
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization:
        parser.error("run through build.sh to set PYTHONHASHSEED=0 before startup")
    release_digests()
    roles = [args.role] if args.role else list(PROFILES)
    if args.dry_run:
        for role in roles:
            print(role + ".axmodel")
        return
    if args.out is None or args.wheels is None:
        parser.error("provide --wheels DIR and a fresh output path")
    build(args.out.resolve(), args.wheels.resolve(), roles)


if __name__ == "__main__":
    main()
