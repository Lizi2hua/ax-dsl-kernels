# Qwen3-Omni M17 speech graphs for AX8860

M17 is the default speech path. This directory builds the three four-core NPU
graphs used by the Talker and Code Predictor. The Thinker, host sampling and
CPU Code2Wav decoder are separate components. Text remains the benchmark
scope. The optional M19 experiments have their own build and validation.

| Role | File relative to the model's `speech/` | Inputs | Outputs | Function |
|---|---|---:|---:|---|
| `2048` | `m14/2048.axmodel` | 20 | 7 | `m14/talker.py` · `decode` |
| `head` | `m14/head.axmodel` | 3 | 2 | `m14/talker.py` · `final_head` |
| `step` | `cp/step.axmodel` | 18 | 3 | `cp/predictor.py` · `cp_step` |

## Build on Linux x86-64

Use Bash and a prepared Python environment with AXNN, its native DSL extension,
ax-kernels and their dependencies installed. The reference environment used
Python 3.13.15, axnn 9.0, ax-kernels 0.1.0, PyTorch 2.13.0+cpu, NumPy 2.5.0,
ml_dtypes 0.5.4, ONNX 1.21.0 and protobuf 6.33.6. CRUN also uses the matching
AX8860 cmodel. Compilation takes only the files in this directory and the
installed packages. It requires no model weights, toolchain checkout, wheel
archives, device or network access.

Run from this source directory. Choose a new `NEW_OUTPUT` outside the model and
source trees. The dry run lists the selected profiles using the standard library.

~~~sh
export PYTHON="$(command -v python3)"
bash build.sh --dry-run
bash build.sh "$NEW_OUTPUT"
"$PYTHON" -B verify.py "$NEW_OUTPUT/speech"
cmp graph.sha256 "$NEW_OUTPUT/rebuild.sha256"
~~~

`build.sh` sets `PYTHONHASHSEED=0` before interpreter startup, clears Python
path overrides and disables bytecode output. It sets `DISABLE_BF16_NMC=1`,
`ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1` and one thread for OpenMP, OpenBLAS and
MKL. Each graph starts in a fresh interpreter with a new cache and dump path
under `work/<role>/`. The builder checks the function signature against the
layout, allocates contiguous CPU tensors for metadata and calls
`builder[4, 4].compile(...)` for a single AX8860 in NPU4 mode with MLIR and
cache reuse disabled. The compile call never launches inference.

A complete build writes the following tree under `NEW_OUTPUT`. The separate
`rebuild.sha256` contains hashes relative to the generated `speech/` directory.

~~~text
speech/
  m14/2048.axmodel
  m14/head.axmodel
  m14/layout.json
  cp/step.axmodel
  cp/layout.json
rebuild.sha256
work/
~~~

For a single graph, use `bash build.sh --role head "$NEW_SINGLE_OUTPUT"` with
another new directory. The selected graph and its group layout must pass the
same checks. The standalone verifier expects the full set.

## Verify the model offline

Set `MODEL` to the extracted model directory. This check needs Python and ONNX.

~~~sh
"$PYTHON" -B verify.py "$MODEL/speech"
~~~

`graph.sha256` in this **source** directory pins the three board-tested AXModels
and both original layouts. The verifier checks the graph set under `m14/` and
`cp/`, all five digests and ordered ONNX input and output names, shapes, types
and byte counts. It leaves external tensor data unopened. For diagnosis,
`--abi-only` skips graph digests while retaining both layout checks. A changed
binary fails the normal build and release check even if its ABI matches.
Keep the measured files in the model package. A different build needs separate
device acceptance.

## Runtime bindings

- The Talker runs the same block with 20 different parameter banks per row.
  Its two KV groups have 2,047 past slots each. The last attention slot holds
  the current row. The host masks unused history and writes the returned K/V
  into the next free slot. Core pairs share a KV group. Six of 128 routed
  experts and a sigmoid-gated shared expert contribute to the residual. The
  separate head emits 1,024 normalized values and 3,072 semantic logits.
- `m14/layout.json` retains the original 512-row probe and case metadata for
  byte identity. M17 always uses the 2,048-row block. The model supplies
  `m14/weights/00.bin` through `19.bin` and `m14/weights/head.bin`. Each block
  packs inputs starting at index 5 and the head starts at index 1. Together
  they occupy 6,334,717,952 bytes.
- One predictor step covers five layers. Each frame starts with fresh K/V.
  Position 0 seeds it from the Talker hidden row. Positions 1 through 15
  use the semantic embedding and then residual feedback. Select head
  `max(0, position - 1)` and discard the seed logits. Each K/V input has
  `5 × 8 × 15` rows of width 128. The current slot is 15. The model supplies
  `cp/params.bin` and `cp/controls.bin` at the offsets in `cp/layout.json`.
- `projection.py` splits each FP32 activation into a BF16 high row and a BF16
  remainder, applies the same runtime BF16 matrix to both and adds the FP32
  projections. Output and down projections use four input-channel strips.
  Each core publishes its partial row before all cores sum in core order.
  RMSNorm uses epsilon `1e-6`. Activations, KV and attention reductions use FP32.

## Offline tests

Run in the installed development environment. Set both test variables to cover
release verification and a new temporary cold build. The numerical checks use
seed 1313, random weights and an independent dense PyTorch reference. They
exercise the first position, two consecutive KV updates and the last valid
position with synthetic history. Routing indices must agree exactly. Each
floating row must have cosine similarity above 0.999 and relative L2 error
below 0.05. CRUN checks its fresh AXModel digests before replaying more rows.

~~~sh
unset PYTHONPATH PYTHONOPTIMIZE
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DISABLE_BF16_NMC=1 ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1
export OMNI_SPEECH="$MODEL/speech" OMNI_SPEECH_REBUILD=1
"$PYTHON" -B -m unittest discover -s tests -v
"$PYTHON" -B tests/check_numerics.py PYRUN
"$PYTHON" -B tests/check_numerics.py CRUN
~~~

## Offline results

Two clean builds, including one from a relocated source tree, reproduced the
three M17 AXModels and both layouts byte for byte. The sums of the three
per-graph compile times were 60.64 s and 62.79 s on the development host.
The standalone head build also matched. All 13 package tests passed with both
optional checks enabled. The numerical checks covered the head, Talker
positions 0, 1, 2 and 2,047, and predictor positions 0, 1, 2 and 15.

| Mode | Passed | Minimum row cosine | Maximum row relative L2 |
|---|---:|---:|---:|
| PyRun | 9/9 | 0.99999982 | 5.50e-6 |
| CRUN | 9/9 | 0.99999982 | 1.29e-5 |

All routing indices agreed. The three CRUN cache entries matched the measured
SHA-256 values. These offline checks cover graph identity and synthetic
numerics. They do not measure device performance or end-to-end speech quality.
