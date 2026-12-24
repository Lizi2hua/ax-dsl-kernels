# Qwen3-Omni-30B-A3B-Instruct on AX8860

The 16 Thinker AXDSL graphs target a single four-core AX8860P / AX8860, a
128-page (32,768-position) unified BF16 KV pool (`-np 1..16`), online-argmax
decode (`B=1/4/8/16`), fine-grained Prefill widths (`256..4096`), and
multi-resolution ViT (`512/1024/1536` patches). The matching llama.cpp change
set uses the `qwen3_omni_moe` manifest and the `moe_gqa`, `qwen3_asr` and
`q3vl30` adapters. The Thinker generates text. This directory holds the graph
sources, configuration, per-profile operator changes, the runtime contract and
release digests. The model distribution supplies the compiled graphs and both
GGUFs. All neural network weights are runtime inputs. Compilation only needs
shaped tensors.

The full distribution contains **42 compiled graphs**. Each source family
has a separate build and a strict verifier. Start in this directory.

| Source | Target under the model root | Graphs | Use |
|---|---|---:|---|
| This directory | `kernels/` | 16 | Thinker (8 Prefill + 4 Decode), audio and 3-bucket vision |
| [Speech](speech/README.md) | `speech/m14/`, `speech/cp/` | 3 | Talker and Code Predictor |
| [Accelerated speech](speech/accelerated/README.md) | `speech/batch/`, `speech/wave/` | 23 | Optional batched Talker and NPU Code2Wav |

The default speech mode uses CPU Code2Wav. The accelerated mode remains
experimental because the original strict FP32 routing comparison is open.
The matching llama.cpp patch contains the driver, capture hook and speech
weight exporter. The model package supplies all layouts and weights.

## Thinker profiles and bindings

| Role | Workspace | Head rows | Use |
|---|---|---|---|
| `prefill_tiny` | 256 × 2048 | 1 | Final-position requests up to 256 rows |
| `prefill_512` | 512 × 2048 | 1 | Final-position requests up to 512 rows (audio / image prompts) |
| `prefill_small` | 1024 × 2048 | 1 | Final-position requests up to 1024 rows |
| `prefill_1280` | 1280 × 2048 | 1 | Final-position requests up to 1280 rows |
| `prefill_medium` | 1536 × 2048 | 1 | Final-position requests up to 1536 rows |
| `prefill_2048` | 2048 × 2048 | 1 | Final-position requests up to 2048 rows (tri-modal prompts) |
| `prefill_last` | 4096 × 2048 | 1 | Longer final-position requests up to 4096 rows |
| `prefill` | 4096 × 2048 | 256 | General profile for multiple output positions |
| `decode` | 1 × 2048 | 1 | All 48 layers in one step with OCM online-argmax LM head |
| `decode.batch4` | 4 × 2048 | 4 | Multi-slot online-argmax batch decode (2..4 active slots, lazy-loaded) |
| `decode.batch` | 8 × 2048 | 8 | Multi-slot online-argmax batch decode (5..8 active slots, lazy-loaded) |
| `decode.batch16` | 16 × 2048 | 16 | Multi-slot online-argmax batch decode (9..16 active slots, lazy-loaded) |
| `audio.enc` | 800 × 128 mel | — | Padded 128 × 2048 output, key and convolution masks |
| `vit_512` | 512 × 768 patches | — | 128 × 8192 merged features (small images) |
| `vit_1024` | 1024 × 768 patches | — | 256 × 8192 merged features (medium images) |
| `vit` | 1536 × 768 patches | — | 384 × 8192 merged features plus 1536 × 1152 hidden states |

Prefill runs one six-layer group eight times. Each call takes the main hidden
state and three DeepStack planes. The vision tower exposes layers 8, 16 and
24. The head-row count describes the `head_x` / LM head batch size. The primary
output keeps the full workspace shape. The runtime selects widths after
including any replayed prefix of a partially used KV page. A 256-row page holds
two KV planes for four heads of width 128. Each cache binding has 128 pages
(32,768 positions) shared across up to 16 concurrent slots under `--kv-unified`.
All four decode profiles (`B=1/4/8/16`) compute greedy `(head_ids, head_vmax / head_top_vals)`
online in OCM while still writing `head_logits` for non-greedy fallback.

`manifest.json` specifies the exact order, names, shapes, dtypes and byte counts
of all bindings. Route changes, tensor reordering or a new graph set require a
matching runtime review. `graph.sha256` covers the eight shipped graphs and the
manifest. `rebuild.sha256` records a clean offline compilation with the pinned
Python hash seed. `kernels.md5` is provided for compatibility with this repository's
other model folders.

## Build on Linux x86-64

Use a prepared NPU toolchain environment, Bash, GNU patch, Python 3.13 and
these two wheel files from toolchain revision
`f52e6c1c2fda555c0fa763215a4bd5955f164fdf`. Install the matching AXNN package
and its runtime dependencies in the development environment. The builder checks
both archives and the installed AXNN files. No development wheel is needed on
the inference device.

| Wheel | SHA-256 |
|---|---|
| `axnn-9.0-cp313-cp313-linux_x86_64.whl` | `219b9938ce427569ac11c3aa9f2779462b8d7087b59eff3b776aed4e013e3be2` |
| `ax_kernels-0.1.0-py3-none-any.whl` | `12c0686077345dd2998b28cb1f44e2db07331a8ce533a61855db16173b0f8e99` |

The reference environment used Python 3.13.15, PyTorch 2.13.0+cpu, NumPy
2.5.0, ml_dtypes 0.5.4, ONNX 1.21.0 and protobuf 6.33.6. Initialize the NPU
toolchain, then run from this model directory. Use a fresh directory for each
build. The dry run only lists profiles and requires no SDK.

~~~sh
export PYTHON=/path/to/venv/bin/python
export WHEELS=/path/to/wheels
bash build.sh --dry-run
src=$(pwd -P)
bash build.sh --wheels "$WHEELS" "$NEW_OUTPUT"
"$PYTHON" -B verify.py --abi-only "$NEW_OUTPUT/kernels"
(cd "$NEW_OUTPUT/kernels" && sha256sum -c "$src/rebuild.sha256")
~~~

For one profile, use a different output directory.

~~~sh
bash build.sh --role prefill_small --wheels "$WHEELS" "$NEW_SINGLE_OUTPUT"
~~~

Use `build.sh` as the build entry point. It sets `PYTHONHASHSEED=0` before
starting the interpreter. This fixes Python hash iteration order during graph
compilation. In the 1,024-row control, the original source and two separate
compilations of this model produced identical bytes at seed 0. Changing only
the seed to 1 changed the generated microcode even though the input and output
bindings and the DSL cache key stayed the same. Always compare artifact digests
when recording a build.

Each profile starts a fresh interpreter. The builder extracts the pinned
`ax_kernels` wheel into `work/<role>/overlay`. The Prefill profiles apply the
ordered accumulation change before their width-specific change. The three
split profiles split the MoE projection by rows. Decode uses a separate
ordered projection implementation. The audio and vision builds use the
unmodified operator wheel. These changes never modify shared site-packages.
The model-local code includes the six-layer bank implementation derived from
Babelfish and the vision implementation derived from Qwen3-VL. The config,
DeepStack, audio, scheduling and weights correspond to Qwen3-Omni.

Only a full build writes a complete `kernels/manifest.json`. The output
`graph.sha256` describes newly built bytes. The verifier takes its expected
release hashes from **this source directory**. Use `--abi-only` to inspect
I/O when intentionally evaluating changed graphs. A matching interface alone
cannot establish numerical equivalence or latency.

Keep the two checksum lists separate. `verify.py` without flags always checks
against the original `graph.sha256`. It deliberately rejects a different
microcode stream, including a newer local rebuild. `rebuild.sha256` is an
offline build reference for the pinned environment. It does not identify a
board-tested replacement for the original graphs. Never substitute a rebuilt
graph in the measured model without fresh device validation.

## Verify the distributed model without a board

~~~sh
export OMNI_WHEELS="$WHEELS"
export OMNI_KERNELS="$MODEL/kernels"
"$PYTHON" -B verify.py "$OMNI_KERNELS"
"$PYTHON" -B -m unittest discover -s tests -v
~~~

Set both variables to exercise all tests. The verifier reads the embedded
ONNX I/O tables without loading external weights or opening the NPU. Check
`cfg/config.json` and `src/config.py` before changing shapes. Keep the complete
kernel directory with the matching two GGUFs and patched runtime for board
validation.

## Check the integrated graph set

Use the interpreter prepared above and the extracted model directory.

~~~sh
"$PYTHON" -B verify.py "$MODEL/kernels"
"$PYTHON" -B speech/verify.py "$MODEL/speech"
"$PYTHON" -B speech/accelerated/verify.py "$MODEL/speech"
~~~

The fixed-seed rebuild matched all 26 speech graphs and four of the eight
Thinker graphs byte for byte. All 34 binding checks passed. The general
Prefill stream and the 1,024, 1,536 and 4,096 final-position streams differ
from their shipped versions. The original board files remain in the package.
