#!/usr/bin/env python3
"""Compile Wave-9 P6 2-Stream Hardware-Pipelined NeuLink C2C Communication Kernels.

Compiles 16 standalone NeuLink C2C kernels (4 ranks x 4 ops):
  1. neulink_ag_even_c256_t2048_r{0..3}: 2-stream split-half AllGather on [2048, 5120] BF16
     (chunk_rows=256, 2 rounds, 0 adds, self-resetting odd_s2_a/b=0).
  2. sp4_c2c_shift_56_2s_r{0..3}: 2-stream self-resetting C2C shift for 56-row SWA KV carry.
  3. sp4_c2c_ag_320k_2s_r{0..3}: 2-stream self-resetting C2C AllGather for 128-row KV buffer.
  4. sp4_c2c_r3_to_r0_280_2s_r{0..3}: 2-stream self-resetting C2C 1-hop r3->r0 KV publish (280 rows).

Entry & Exit signal invariant on every C2C KV call: even_* == 0, odd_* == 2 (or 0 on L0),
so subsequent mid_x_ag / AllReduce calls observe clean zeroed even signals with zero host resets.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.common import publish
from models.deepseek_v4_1_flash.kernels.neulink_fused_opt import PAIRS_01_23, PAIRS_03_12
from models.deepseek_v4_1_flash.kernels.supergraph_opt import install_supergraph_neulink_hook
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
from models.deepseek_v4_1_flash.tools import compile_p2_layer_fused_aot as cp2


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _emit_chunked_put(tensor, peer: int, chunk_rows: int = 256):
    n = tensor.shape[0]
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        sub = tensor[r0:r1, :]
        ax.parallel.shmem_put(dst=sub, src=sub, pe=peer)


def _handshake_put_and_reset(peer: int, rank: int, sig_e, sig_o, put_fn=None):
    """Self-resetting 2-phase barrier: Phase 1 (even 0->1->2, reset odd=0, optional put) + Phase 2 (odd 0->1->2, reset even=0)."""
    ax.parallel.shmem_signal_update(sig_e, 1, ax.SigOp.SET, peer)
    ax.parallel.signal_wait(sig_e, 1)
    ax.parallel.shmem_signal_update(sig_o, 0, ax.SigOp.SET, rank)
    if put_fn is not None:
        put_fn(peer)
    ax.parallel.shmem_signal_update(sig_e, 2, ax.SigOp.SET, peer)
    ax.parallel.signal_wait(sig_e, 2)

    ax.parallel.shmem_signal_update(sig_o, 1, ax.SigOp.SET, peer)
    ax.parallel.signal_wait(sig_o, 1)
    ax.parallel.shmem_signal_update(sig_e, 0, ax.SigOp.SET, rank)
    ax.parallel.shmem_signal_update(sig_o, 2, ax.SigOp.SET, peer)
    ax.parallel.signal_wait(sig_o, 2)


def compile_ag_c256_one(out_dir_str: str, rank: int) -> tuple[str, dict]:
    """2-Stream Split-Half AllGather on [2048, 5120] BF16 (chunk_rows=256)."""
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"neulink_ag_even_c256_t2048_r{rank}.axmodel"
    dst = out_dir / fname
    pt_dst = out_dir / f"{fname}.patch_table.txt"
    key = f"k=neulink_add_even_r{rank}|T=2048"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"w9_p6_ag_r{rank}_") as td:
        ax.init(chip_num=4, chip_id=rank)
        dump = Path(td) / "dump"

        @ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)
        def sp4_allgather_2048_c256(
            partial,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id: int = 0,
        ):
            publish(partial)
            q_lo = [partial[i * 512 : i * 512 + 256, :] for i in range(4)]
            q_hi = [partial[i * 512 + 256 : (i + 1) * 512, :] for i in range(4)]

            if ax.program_id(0) == 0:
                st_b, st_a = ax.parallel.stream(), ax.parallel.stream()
                p1 = PAIRS_01_23[chip_id]
                p2 = PAIRS_03_12[chip_id]

                with st_a:
                    anchor_a = q_lo[chip_id][0:1, :16]
                    ax.parallel.shmem_put(dst=anchor_a, src=anchor_a, pe=chip_id)
                    ax.parallel.shmem_signal_update(even_s1_a, 1, ax.SigOp.SET, p1)
                    ax.parallel.signal_wait(even_s1_a, 1)
                    ax.parallel.shmem_signal_update(odd_s1_a, 0, ax.SigOp.SET, chip_id)
                    _emit_chunked_put(q_lo[chip_id], p1, 256)
                    ax.parallel.shmem_signal_update(even_s1_a, 2, ax.SigOp.SET, p1)
                    ax.parallel.signal_wait(even_s1_a, 2)

                    ax.parallel.shmem_signal_update(even_s2_a, 1, ax.SigOp.SET, p2)
                    ax.parallel.signal_wait(even_s2_a, 1)
                    ax.parallel.shmem_signal_update(odd_s2_a, 0, ax.SigOp.SET, chip_id)
                    for qi in ((0, 1) if chip_id in (0, 1) else (2, 3)):
                        _emit_chunked_put(q_lo[qi], p2, 256)
                    ax.parallel.shmem_signal_update(even_s2_a, 2, ax.SigOp.SET, p2)
                    ax.parallel.signal_wait(even_s2_a, 2)

                with st_b:
                    anchor_b = q_hi[chip_id][0:1, :16]
                    ax.parallel.shmem_put(dst=anchor_b, src=anchor_b, pe=chip_id)
                    ax.parallel.shmem_signal_update(even_s1_b, 1, ax.SigOp.SET, p1)
                    ax.parallel.signal_wait(even_s1_b, 1)
                    ax.parallel.shmem_signal_update(odd_s1_b, 0, ax.SigOp.SET, chip_id)
                    _emit_chunked_put(q_hi[chip_id], p1, 256)
                    ax.parallel.shmem_signal_update(even_s1_b, 2, ax.SigOp.SET, p1)
                    ax.parallel.signal_wait(even_s1_b, 2)

                    ax.parallel.shmem_signal_update(even_s2_b, 1, ax.SigOp.SET, p2)
                    ax.parallel.signal_wait(even_s2_b, 1)
                    ax.parallel.shmem_signal_update(odd_s2_b, 0, ax.SigOp.SET, chip_id)
                    for qi in ((0, 1) if chip_id in (0, 1) else (2, 3)):
                        _emit_chunked_put(q_hi[qi], p2, 256)
                    ax.parallel.shmem_signal_update(even_s2_b, 2, ax.SigOp.SET, p2)
                    ax.parallel.signal_wait(even_s2_b, 2)

            return partial

        sp4_allgather_2048_c256[4, 4]
        call_kw = {
            "partial": torch.empty((2048, 5120), dtype=torch.bfloat16),
            "chip_id": rank,
            **cfa.make_signal_descriptors(),
        }
        asm_orig, backend = sp4_allgather_2048_c256._compile_neulink_brun((), call_kw)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_dst)

    sec = round(time.perf_counter() - t0, 1)
    return key, {
        "filename": fname,
        "patch_table": pt_dst.name,
        "patch_sites": sites,
        "neulink_fused": True,
        "neulink_parity": "even",
        "neulink_sym_slot": "attn",
        "bytes": dst.stat().st_size,
        "sha256": _sha256(dst),
        "sec": sec,
    }


def compile_c2c_2stream_one(out_dir_str: str, kind: str, rank: int) -> tuple[str, dict]:
    """2-Stream Self-Resetting Pure C2C KV collective (shift / ag320 / r3r0)."""
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "shift":
        rows, fname, key = 56, f"sp4_c2c_shift_56_2s_r{rank}.axmodel", f"k=sp4_c2c_shift_r{rank}|prec=nvfp4|T=56"
    elif kind == "ag320":
        rows, fname, key = 128, f"sp4_c2c_ag_320k_2s_r{rank}.axmodel", f"k=sp4_c2c_ag_320k_r{rank}|prec=nvfp4|T=128"
    else:
        rows, fname, key = 280, f"sp4_c2c_r3_to_r0_280_2s_r{rank}.axmodel", f"k=sp4_c2c_r3_to_r0_r{rank}|prec=nvfp4|T=280"
    dst = out_dir / fname
    pt_dst = out_dir / f"{fname}.patch_table.txt"
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"c2c2s_{kind}_r{rank}_") as td:
        ax.init(chip_num=4, chip_id=rank)
        dump = Path(td) / "dump"

        @ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)
        def c2c_2stream_kernel(
            partial,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id: int = 0,
        ):
            publish(partial)
            if kind == "ag320":
                q, h = 32, 16
                q_lo = [partial[i * q : i * q + h, :] for i in range(4)]
                q_hi = [partial[i * q + h : (i + 1) * q, :] for i in range(4)]
            elif kind == "shift":
                q, h = 14, 7
                q_lo = [partial[i * q : i * q + h, :] for i in range(4)]
                q_hi = [partial[i * q + h : (i + 1) * q, :] for i in range(4)]
            else:
                lo_all = partial[0:140, :]
                hi_all = partial[140:280, :]

            if ax.program_id(0) != 0:
                return partial

            st_b, st_a = ax.parallel.stream(), ax.parallel.stream()
            p01 = PAIRS_01_23[chip_id]
            p03 = PAIRS_03_12[chip_id]

            with st_a:
                anc_a = q_lo[chip_id][0:1, :16] if kind != "r3r0" else lo_all[0:1, :16]
                ax.parallel.shmem_put(dst=anc_a, src=anc_a, pe=chip_id)
                if kind == "ag320":
                    _handshake_put_and_reset(p01, chip_id, even_s1_a, odd_s1_a, lambda p: _emit_chunked_put(q_lo[chip_id], p, 16))
                    _handshake_put_and_reset(p03, chip_id, even_s2_a, odd_s2_a, lambda p: [_emit_chunked_put(q_lo[qi], p, 16) for qi in ((0, 1) if chip_id in (0, 1) else (2, 3))])
                elif kind == "shift":
                    _handshake_put_and_reset(p01, chip_id, even_s1_a, odd_s1_a, (lambda p: _emit_chunked_put(q_lo[chip_id], p, 7)) if chip_id in (0, 2) else None)
                    _handshake_put_and_reset(p03, chip_id, even_s2_a, odd_s2_a, (lambda p: _emit_chunked_put(q_lo[1], p, 7)) if chip_id == 1 else None)
                else:
                    _handshake_put_and_reset(p01, chip_id, even_s1_a, odd_s1_a, None)
                    _handshake_put_and_reset(p03, chip_id, even_s2_a, odd_s2_a, (lambda p: _emit_chunked_put(lo_all, p, 70)) if chip_id == 3 else None)

            with st_b:
                anc_b = q_hi[chip_id][0:1, :16] if kind != "r3r0" else hi_all[0:1, :16]
                ax.parallel.shmem_put(dst=anc_b, src=anc_b, pe=chip_id)
                if kind == "ag320":
                    _handshake_put_and_reset(p01, chip_id, even_s1_b, odd_s1_b, lambda p: _emit_chunked_put(q_hi[chip_id], p, 16))
                    _handshake_put_and_reset(p03, chip_id, even_s2_b, odd_s2_b, lambda p: [_emit_chunked_put(q_hi[qi], p, 16) for qi in ((0, 1) if chip_id in (0, 1) else (2, 3))])
                elif kind == "shift":
                    _handshake_put_and_reset(p01, chip_id, even_s1_b, odd_s1_b, (lambda p: _emit_chunked_put(q_hi[chip_id], p, 7)) if chip_id in (0, 2) else None)
                    _handshake_put_and_reset(p03, chip_id, even_s2_b, odd_s2_b, (lambda p: _emit_chunked_put(q_hi[1], p, 7)) if chip_id == 1 else None)
                else:
                    _handshake_put_and_reset(p01, chip_id, even_s1_b, odd_s1_b, None)
                    _handshake_put_and_reset(p03, chip_id, even_s2_b, odd_s2_b, (lambda p: _emit_chunked_put(hi_all, p, 70)) if chip_id == 3 else None)

            return partial

        c2c_2stream_kernel[4, 4]
        call_kw = {
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "chip_id": rank,
            **cfa.make_signal_descriptors(),
        }
        asm_orig, backend = c2c_2stream_kernel._compile_neulink_brun((), call_kw)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_dst)

    sec = round(time.perf_counter() - t0, 1)
    return key, {
        "filename": fname,
        "patch_table": pt_dst.name,
        "patch_sites": sites,
        "neulink_fused": True,
        "neulink_parity": "even",
        "neulink_sym_slot": "attn",
        "bytes": dst.stat().st_size,
        "sha256": _sha256(dst),
        "sec": sec,
    }


def main():
    ap = argparse.ArgumentParser(description="Compile Wave-9 P6 2-stream C2C AllGather & KV communication kernels.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    t0 = time.perf_counter()
    tasks = []
    for r in range(4):
        tasks.append((f"ag_c256_r{r}", compile_ag_c256_one, (args.out_dir, r)))
        tasks.append((f"shift56_2s_r{r}", compile_c2c_2stream_one, (args.out_dir, "shift", r)))
        tasks.append((f"ag128_2s_r{r}",   compile_c2c_2stream_one, (args.out_dir, "ag320", r)))
        tasks.append((f"r3r0_280_2s_r{r}", compile_c2c_2stream_one, (args.out_dir, "r3r0", r)))

    entries = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fn, *fargs): tag for (tag, fn, fargs) in tasks}
        for fut in as_completed(futs):
            tag = futs[fut]
            k, ent = fut.result()
            entries[k] = ent
            fn, sz, sites, sec = ent["filename"], ent["bytes"] / 1e6, ent["patch_sites"], ent["sec"]
            print(f"[PASS {tag:16s}] {fn} ({sz:.2f}MB, sites={sites}, {sec}s)", flush=True)

    out_j = Path(args.out_dir) / "w9_p6_comm.json"
    out_j.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    print(f"ALL {len(entries)} P6 2-STREAM COMM KERNELS DONE in {time.perf_counter()-t0:.1f}s -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
