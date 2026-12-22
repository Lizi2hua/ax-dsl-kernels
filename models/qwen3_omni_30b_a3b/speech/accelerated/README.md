# Qwen3-Omni-30B-A3B-Instruct | Accelerated speech for AX8860

**M17 is the default speech path. M19 is an opt-in experiment. The strict
M18 FP32 verdict is HOLD.** Text remains the performance reporting scope.

This directory builds the eight M18 batched Talker prefill graphs and the
fifteen M19 Code2Wav graphs for one four-core AX8860. The speech runtime
opens `batch/` and `wave/` directly under the model's `speech/` directory.
Keep the three base graphs and common speech weights from the matching M17
package. All learned parameters are runtime inputs. The build uses only
shapes and dtypes and requires no checkpoint, audio, device or network.

## Graphs and bindings

| Directory | Graph stems | Operation |
|---|---|---|
| `batch/` | `qkv` | RMS normalization, projections, per-head normalization and rotary embedding |
| `batch/` | `attention128`, `attention512`, `attention1024`, `attention2048` | Causal attention over two FP32 KV groups and 16 query heads |
| `batch/` | `post` | Output projection, residual, shared expert and four-way FP32 vector router |
| `batch/` | `expert`, `combine` | Four expert slots per launch and weighted reconstruction in route order |
| `wave/` | `attn`, `expand`, `shrink`, `subpixel`, `up`, `down`, `stem` | Fixed dense projections |
| `wave/` | `up8`, `up5`, `up4`, `up3` | Packed upsampling projections |
| `wave/` | `res1`, `res2`, `res3`, `res4` | SnakeBeta, seven-tap causal convolution, SnakeBeta, pointwise projection and residual |

`batch/layout.json` and `wave/layout.json` are the original runtime contracts.
Each graph has an ordered list of inputs and outputs with names, shapes,
ONNX dtypes, sizes in bytes and a graph SHA-256. The runtime appends
`.axmodel` to the graph stem. Preserve every relative path and binding order.

The Talker starts with empty KV and accepts 1 to 2,047 prefix rows. It uses
64-row tiles and the smallest attention width covering the tile end. The
host masks future keys, schedules six of 128 experts per valid row into
32-row slots, and copies only valid KV rows for decode. `post` ranks logits
before the six-way softmax. Talker projections split FP32 activations into
three BF16 terms. Wave projections use two terms. Both accumulate in FP32.
Each wave residual takes 54 raw history rows and runtime gather indices
for dilation 1, 3 or 9. The host discards padded rows before updating history.

## Build offline on Linux x86-64

Use a prepared Python 3.13 environment with both wheels installed from NPU
toolchain revision `f52e6c1c2fda555c0fa763215a4bd5955f164fdf`. Keep the original
archives available. The builder checks both archive digests and the installed
package files. The reference environment used Python 3.13.15, PyTorch
2.13.0+cpu, NumPy 2.5.0, ml_dtypes 0.5.4, ONNX 1.21.0 and protobuf 6.33.6.

| Wheel | SHA-256 |
|---|---|
| `axnn-9.0-cp313-cp313-linux_x86_64.whl` | `219b9938ce427569ac11c3aa9f2779462b8d7087b59eff3b776aed4e013e3be2` |
| `ax_kernels-0.1.0-py3-none-any.whl` | `12c0686077345dd2998b28cb1f44e2db07331a8ce533a61855db16173b0f8e99` |

Initialize the toolchain and run from this source directory. Set `PYTHON`
to the prepared interpreter, `WHEELS` to the wheel directory and `NEW_OUTPUT`
to a path that does not exist. The dry run only needs Python and Bash.

~~~sh
export PYTHON WHEELS
bash build.sh --dry-run
bash build.sh --wheels "$WHEELS" "$NEW_OUTPUT"
"$PYTHON" -B verify.py --abi-only "$NEW_OUTPUT/speech"
"$PYTHON" -B verify.py "$NEW_OUTPUT/speech"
src=$(pwd -P)
(cd "$NEW_OUTPUT/speech" && sha256sum -c "$src/rebuild.sha256")
~~~

Use a fresh path for a single graph. This checks its ABI and writes no
partial layout.

~~~sh
bash build.sh --role batch/post --wheels "$WHEELS" "$NEW_SINGLE_OUTPUT"
~~~

`build.sh` sets `PYTHONHASHSEED=0` before Python starts, removes inherited
Python import overrides and pins `DISABLE_BF16_NMC=1` and
`ENABLE_CROSS_BLOCK_IDMA_PREFETCH=1`. Each role uses a new interpreter,
its own `work/` directory and `kernel[4, 4].compile()`. A full build writes
`speech/batch/` and `speech/wave/` with digests for the newly produced files.
`$NEW_OUTPUT/graph.sha256` is relative to `$NEW_OUTPUT/speech`.

## Verification and tests

`verify.py` checks the original `graph.sha256` from this **source directory**.
It reads the ONNX input and output tables, node bindings, output descriptors
and inline program without loading external data. `--abi-only` allows different
graph bytes with matching local layout digests. It still checks the original
geometry, graph inventory, names, order, shapes, types and byte counts.
A successful ABI check alone cannot establish numerical equivalence.

Set `OMNI_SPEECH` to the original model's `speech/` directory. The tests use
private copies for mutation cases. Set both variables to run all nine tests.
The numerical checks use fresh scratch directories and write per-graph
`scores.json` files. CRUN requires the toolchain's AX8860 simulator.

~~~sh
export OMNI_SPEECH="$MODEL/speech" OMNI_WHEELS="$WHEELS"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH PYTHONOPTIMIZE
"$PYTHON" -B verify.py "$OMNI_SPEECH"
"$PYTHON" -B -m unittest discover -s tests -v
"$PYTHON" -B tests/numerics.py PYRUN "$NEW_PYRUN"
"$PYTHON" -B tests/numerics.py CRUN "$NEW_CRUN"
~~~

Both numerical commands accept `--role`. Each uses four programs with seeded,
nonzero weights and independent PyTorch references. The tests cover masked
attention tails, expert selection and probabilities, gather boundaries,
zero output rows for padded dense inputs and all three residual dilations.
The original per-row gates are cosine above 0.999 and relative L2 below 0.05
for Talker, cosine above 0.99999 and relative L2 below 0.001 for Code2Wav.
Zero reference rows must match exactly in the waveform tests.

## Source identity and offline results

The two DSL files are frozen byte-for-byte. `src/schedule18.py` supplies only
the three geometry constants imported by the Talker graph. The standard
`ax_kernels.utils` package supplies the original linear and rotary helpers.

| Source | SHA-256 |
|---|---|
| `src/kernel18.py` | `b48564c7abfca3e8a96607909f8cbc664091ffb99b9dd820534bcd1648e622f4` |
| `src/wave_kernel.py` | `9000b2a78cf091961672bba0dce02bcd8caf6a59c4cafae230f5a2e3f9d999c4` |

All nine interface and build tests passed. Two full, empty-cache builds,
including one from a relocated source tree, reproduced all 25 original
files with **zero differing bytes** across 2,187,024 bytes per build. This
covers 8 Talker graphs (55 inputs, 16 outputs), 15 Code2Wav graphs (62 inputs,
15 outputs) and both layouts. All 23 CRUN cache models also matched the
originals byte for byte. The independent offline record in `rebuild.sha256`
therefore matches `graph.sha256` for this toolchain. All 23 profiles passed
both seeded numerical tests.

| Graphs | Mode | Seed range | Worst row relative L2 | Lowest row cosine |
|---|---|---|---:|---:|
| 8 Talker | PYRUN | 18000–18007 | 9.006201e-7 | 0.999999761581 |
| 8 Talker | CRUN | 18000–18007 | 3.926101e-6 | 0.999999701977 |
| 15 Code2Wav | PYRUN | 19000–19014 | 3.303396e-6 | 0.999999999995 |
| 15 Code2Wav | CRUN | 19000–19014 | 3.614245e-6 | 0.999999999994 |

**Strict FP32 HOLD remains in force.** The historical joint prefix had four
changed routes in PYRUN and failed the numerical gate. On fixed state, PYRUN
and CRUN each differed from the FP32 reference by one Top-6 expert set. The
separate FP64 comparison matched all 35,920 routing decisions, and all 2,288
host acoustic IDs matched through EOS. Those checks supported a hardware
trial only. The offline graph tests do not repeat full-prefix acceptance,
live synthesis, speech quality checks or device timing. Keep M17 as the
default and preserve the original measured artifacts.
