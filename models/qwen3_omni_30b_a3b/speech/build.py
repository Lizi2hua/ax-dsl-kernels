"""Cold-build the M17 speech graphs on an offline development host."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from verify import GRAPHS, HERE, contract, sha256, verify


def build(out, roles):
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization or not __debug__:
        raise RuntimeError("start the compiler with build.sh")
    for package in ("axnn", "ax-kernels", "torch", "onnx"):
        print(package, version(package), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    speech = out / "speech"
    for layout in sorted({Path(GRAPHS[role]).with_name("layout.json") for role in roles}):
        (speech / layout).parent.mkdir(parents=True)
        shutil.copyfile(HERE / layout, speech / layout)
    for role in roles:
        work = out / "work" / role
        work.mkdir(parents=True)
        target = speech / GRAPHS[role]
        print(f"Building {GRAPHS[role]}", flush=True)
        start = time.monotonic()
        subprocess.run([sys.executable, "-Bu", HERE / "compile_one.py", role], cwd=work, check=True)
        (work / target.name).rename(target)
        print(f"Built {GRAPHS[role]} in {time.monotonic() - start:.2f} s", flush=True)
    with (out / "rebuild.sha256").open("x") as stream:
        for path in sorted(speech.glob("*/*")):
            print(sha256(path), path.relative_to(speech), sep="  ", file=stream)
    verify(speech, roles=roles)
    print("Output", speech)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, help="new build directory")
    parser.add_argument("--role", choices=GRAPHS, help="build one graph for development")
    parser.add_argument(
        "--dry-run", action="store_true", help="list selected graphs without importing the SDK"
    )
    args = parser.parse_args()
    selected = [args.role] if args.role else list(GRAPHS)
    specs = contract()
    if args.dry_run:
        for role in selected:
            print(role, GRAPHS[role], len(specs[role]["inputs"]), len(specs[role]["outputs"]))
    elif args.out is None:
        parser.error("provide a new output directory")
    else:
        build(args.out.absolute(), selected)
