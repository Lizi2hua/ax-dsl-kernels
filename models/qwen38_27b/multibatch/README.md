# Qwen3.8-27B on AX8860 with multi-concurrency (`-np 2..8`)

The shipped Qwen3.8-27B package (MXFP4, llama.cpp + ggml-axera) with **N concurrent decoding lanes** added:
`NP=2..8 sh run.sh -s` starts an OpenAI-compatible server in which up to 8 requests decode together, one token
each per step, through a fused multi-request kernel. `NP=1` (the default) is the original single-sequence path,
unchanged: none of the new kernels is loaded and no number moves.

The design mirrors the Qwen3.6-35B-A3B multi-batch work (`ax-dsl-kernels models/qwen36_35b_a3b`, llama.cpp PR #3):
the layer bodies are that model's kernels, imported and fed the 27B's MXFP4 banks; the MLP is the 27B's dense
SwiGLU. `QWEN38_27B_MULTIBATCH_DEV_GUIDE.md` (in this directory) is the document to read before changing anything.

## What is in the package

| | |
|---|---|
| `kernels/qwen38_27b_batch_decode_b8_1blk_s8_256k_fp8kv.axmodel` | role `decode.batch`: 8 requests × 1 token, one 4-layer block per call (6.1 MB) |
| `kernels/qwen38_27b_mixed_step_t128_1blk_s8_256k_fp8kv.axmodel` | role `mixed.step.t128`: a ragged 128-row page of prefill chunks + 1-token decodes (13.7 MB) |
| `kernels/qwen38_27b_mixed_step_t256_1blk_s8_256k_fp8kv.axmodel` | role `mixed.step`: the 256-row page (18.4 MB) |
| `kernels/lm_head_combined_n248320_k5120_c4_m8_npu4.axmodel` | role `lm_head.verify8`: the 8-row fused RMSNorm + MXFP4 head + ArgMax (3.5 MB) |
| `kernels/manifest.json` | the shipped manifest plus the four roles' IO tables |
| `bin/` | llama-server / completion / cli / mtmd-cli / bench / perplexity, built from `axera-dev` `557ac5b2a` + `llama_cpp_multibatch.patch` |
| `run.sh` | `NP=<2..8>` for the multi-lane server; the shipped modes otherwise |
| `bench.sh` | the shipped single-sequence benchmark (unchanged) |
| `bench_np.sh`, `test_np.py` | multi-lane throughput / correctness (`--images N`: N concurrent requests with an image each) |
| `test_images.py`, `test-images/` | the concurrent image check on its own (synthetic shapes / text; the package's `bus.jpg` when present) |
| `axmodel_io.py` | an axmodel's IO table through the engine's own `AX_ENGINE_GetIOInfo` (the manifest's source: the SDK tool's `--skip-running` prints only a summary on this board's tool version) |

Everything else (the GGUF, the mmproj, the other kernels, the prompts) is the shipped package's.

## Running

```sh
NP=8 sh run.sh -s 8080          # 8 lanes; CTX defaults to 65536 (8192 cells per lane)
NP=2 sh run.sh -s               # 2 lanes, 32768 cells each; image input works on every lane (OpenAI /v1/chat/completions)
sh run.sh -s                    # the original -np 1 server (prompt cache, MTP=1 allowed)
```

The multi-lane server adds `-np N --kv-unified --no-cache-prompt --slot-prompt-similarity 0`: with the unified KV
every token's cell is its position (a lane owns `kv_pages / N` consecutive pages of every per-layer pool), the
prompt cache is off (a lane must not resume inside another lane's pages), and lanes with similar prompts are not
split across sequences. `MTP=1` is refused at `NP > 1`: the MTP catch-up assumes one sequence.

## Memory

No weight memory is added: all 136 MXFP4 banks of the new kernels are the shipped prefill kernel's IOs, bound to
the same CMM views of the GGUF. The per-lane recurrent state is new: slot-major pools
`[8 × 48 GDN layers][1][48][128][128]` f32 (+ conv histories), 1.15 GiB for 8 lanes. `MAX_SLOTS = 8` because one
IO of the runtime is at most 2 GiB and the state pool alone is 1.2 GiB at 8 slots.

## Results (10.126.29.109, 2026-12-15)

`test_np.py` on the package (`board-logs/test_np8_result.log`): greedy, 128 tokens per lane, against the `-np 1`
references taken with the same binary.

| lanes N (at `-np 8`) | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| aggregate decode | 11.2 tok/s | 21.8 tok/s | 40.4 tok/s | **70.9 tok/s** |
| step (N rows) | 89 ms | 92 ms | 99 ms | 113 ms |
| marginal cost of a lane | | 2.8 ms/row | 3.3 ms/row | 3.4 ms/row |

`-np 1` with this binary: 14.2-14.4 tok/s, and its greedy output is byte-identical to the shipped package's
(the `-np 1` path loads none of the new kernels). A single lane at `-np 8` runs the 8-row kernel and is 22 % slower
than at `-np 1` (the kernel does the full 8-row projection work regardless of the live request count): use `-np 1`
for one lane, `-np N` for N lanes.

Correctness (`board-logs/test_np8_result.log`):
- every lane's output is coherent and on its own prompt; a lane never reads another lane's state or pages (idle
  slots stay bit-exact in the host PYRUN check; the per-step hidden row matches the shipped `decode.group` at
  cos 0.9996 on the same state);
- the greedy text is **not** byte-identical to the `-np 1` references: it agrees for 60-590 characters, then a
  near-tie token flips (a batch lane's accumulation order differs from a single lane's: the batched matmul reduces
  over rows 8 at a time, the single-sequence kernel over 1). From N = 4 on, two lanes with the same prompt can also
  diverge from each other late in a generation for the same reason (the NPU's matmul rounds per row position).
  This is the batched-inference non-determinism, not a state mix-up; `test_np.py` reports the common prefix per lane.
- the shipped package's sampled output is not seed-reproducible either (two runs of the shipped binary with the
  same seed differ), so only the greedy path is a meaningful A/B.

## Building

```sh
sh build.sh <out dir>          # the four kernels (CRUN, tens of minutes each: run in parallel, PAR=1)
```
Then on the board: `LD_LIBRARY_PATH=/opt/lib python3 axmodel_io.py --update kernels/manifest.json
decode.batch=kernels/<file> mixed.step.t128=... mixed.step=... lm_head.verify8=...`, and
`md5sum *.axmodel > kernels.md5` in `kernels/` (after `board_io.fix`, which rewrites the axmodel).

The builds are deterministic for the mixed-step pages (`mixed.step t128 / t256` come out byte-identical to the
shipped ones from a clean checkout of this branch); `decode.batch` and `lm_head.verify8` differ from the shipped
files by a few dozen bytes of embedded metadata only (same board tests). Two environment notes for a clean
checkout: (1) `axnn`'s exporter asks git whether the `npu-codebase` checkout is dirty; when its `.git/lfs/tmp`
is not writable for the building user (git-lfs's clean filter then fails and `Repo.is_dirty()` raises
`GitCommandError`), disable the filter for the build process only:
`GIT_CONFIG_PARAMETERS="'filter.lfs.clean=' 'filter.lfs.process=' 'filter.lfs.required=false' 'filter.lfs.smudge='" sh build.sh <out>`
(2) a smoke check before the long compiles: `python3 -c "import sys; sys.path[:0]=['.','..']; from scripts.meta_27b
import build_27b_256k_multislot_metadata as b; b(nb=1, max_slots=8, pages=16)"` builds one block's metadata.

llama.cpp: `git apply llama_cpp_multibatch.patch` on `axera-dev` `557ac5b2a`, then the cross-compile of the
shipped README (BSP from the board's `/opt`).
