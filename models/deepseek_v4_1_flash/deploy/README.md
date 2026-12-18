# DeepSeek-V4.1-Flash 4-Chip AX8860 Strict-AOT Deployment Bundle

Production 4-chip AX8860 SPMD (`rank 0..3`) Strict-AOT inference engine and OpenAI-compatible HTTP/SSE server for DeepSeek-V4.1-Flash.

## Architecture Overview

1. **4-Chip SPMD Persistent-KV Engine (`dsv41_4chip_engine.py`)**:
   - Spawns 4 dedicated OS worker processes (`rank 0..3`, `torch_axera`, `libdsv41_cpp_exec.so` + AXCCL ring AllReduce).
   - Enforces `--strict-aot` (`AOTManifest` + `enforce_strict_aot`) so **zero online compilation** occurs at runtime across all 40 backbone layers and the TP4 LM-Head.
   - **Exact `with_prev=True` mHC Residual Wiring**:
     - Before `L00`, initializes `prev_branch = 0`, `prev_post = 0`, `prev_comb = I_4`, and `incoming_pre = [1, 0, 0, 0]`, making `L00`'s fused `residual_tile` (`mix_streams`) an exact bit-level identity (`sc == res`).
     - Across `L01..L39`, passes `incoming_pre = npre_m`, `prev_branch = ar_recv` (4-card AllReduced MoE partial from layer `l - 1`), `prev_post = msc["post"]`, and `prev_comb = msc["comb"]`.
     - After `L39` MoE + AllReduce, applies the exact final mHC post-mix `residual_final = einsum("sji,sjd->sid", comb, res) + post * ar_recv` before feeding `(residual_final, npre_m)` into TP4 `dsv41_final_mhc_lm_head_c4`.
   - **Zero-Copy Shared KV & Even-Aligned Pair Commit (`rows=4`)**:
     - `reuse` and `reindex` layers share device storage pointers with their `kv_source` (`packed_cache_views(..., native=True)`) and `selection_source` (`selected` / `blocks`).
     - Maintaining an even step base (`base % 2 == 0`) ensures `ratio=2` layers (`L02/L08/L14`) always receive `ends = [1, 3]` and compute compressed pairs directly from live rows without depending on un-staged `carry` buffers when `verify_carry=None` in the precompiled AOT pack.
   - **Global TP4 ArgMax**: Reduces 4 ranks × 4 cores (16 shard winners) across the 129,280-token vocabulary with only 128 bytes/rank D2H transfer per step.

2. **OpenAI-Compatible HTTP/SSE Server (`dsv41_openai_server.py`)**:
   - Exposes `GET /health`, `GET /metrics`, `GET /v1/models`, `POST /v1/completions` (JSON + SSE), and `POST /v1/chat/completions` (JSON + SSE with DeepSeek chat prompt formatting).
   - Uses FastAPI + Uvicorn when installed, with a zero-dependency standard-library `ThreadingHTTPServer` fallback for minimal board Python environments.
   - Handles `SIGTERM`/`SIGINT` cleanly by calling `dsv41_cpp_finalize()` across all 4 workers so 4-card CMM returns to baseline.

## Configuration (`DSV41_*` Environment Variables)

| Variable | Description | Default |
|---|---|---|
| `DSV41_CHECKPOINT` | Read-only DeepSeek-V4.1-Flash safetensors directory | *(required for real NPU)* |
| `DSV41_CACHE_DIR` | Precompiled `.compiled.axmodel` directory | *(required for real NPU)* |
| `DSV41_AOT_MANIFEST` | `aot_manifest_native.json` with SHA256 checksums | *(required for preflight)* |
| `DSV41_CPP_SO` | Path to compiled `libdsv41_cpp_exec.so` | `libdsv41_cpp_exec.so` |
| `DSV41_S2_PLAN` | Optional 40L S2 hot-expert replication plan JSON | *(unset)* |
| `DSV41_N_HOT` | Number of S2 hot experts replicated (`0` or `32`) | `0` |
| `DSV41_PRECISION` | Weight precision (`native` or `mxfp4`) | `native` |
| `DSV41_ROWS` | Default step bucket width | `16` |
| `DSV41_BUCKETS` | Comma-separated active AOT step buckets | `8,16,32` |
| `DSV41_CONTEXT_LEN` | Fixed KV pool capacity (`4096`, `16384`, `65536`, ...) | `4096` |
| `DSV41_DSPARK` | Enable 3-layer DSpark speculative decoding (`1` / `0`) | `1` |
| `DSV41_PREFIX_CACHE` | Enable exact multi-turn Prefix KV Cache reuse (`1` / `0`) | `1` |
| `DSV41_SKIP_STALE_DSPARK_PREFILL` | Skip out-of-window DSpark CPU KV updates during long prefill (`1` / `0`) | `1` |
| `DSV41_STRICT_AOT` | Enforce Strict-AOT guard (`1` = fail-fast on cache miss) | `1` |
| `DSV41_HOST` / `DSV41_PORT` | HTTP server bind address and port | `0.0.0.0` / `8000` |
| `DSV41_PYTHON` | Python interpreter used by operational scripts | `python3` |
| `DSV41_TMP_DIR` | Temporary directory for barriers, PID, and logs | `/tmp/dsv41_deploy` |
| `DSV41_MOCK_ENGINE` | Set to `1` for CPU mock backend (CI/smoke without NPU) | `0` |

## Code Hygiene Audit

```sh
sh audit_code_format.sh --mode source --dir .
```

## Quickstart

### 1. Preflight Verification (4-Card Health + 250/250 AOT SHA256)

```bash
export DSV41_CHECKPOINT="<path-to-checkpoint>"
export DSV41_CACHE_DIR="<path-to-aot-cache>"
export DSV41_AOT_MANIFEST="<path-to-aot-manifest.json>"
export DSV41_CPP_SO="<path-to-libdsv41_cpp_exec.so>"

bash preflight_check.sh
```

### 2. Start & Stop Server

```bash
# Start in background (runs preflight_check.sh and waits for /health ready=true)
bash start_server.sh

# Smoke test all HTTP & SSE endpoints
python3 smoke_test_deploy.py --base-url http://127.0.0.1:8000 --max-tokens 16

# Graceful shutdown + 4-card CMM baseline verification
bash stop_server.sh
```

### 3. Direct CLI Board Smoke Test (No HTTP Server)

```bash
python3 -m models.deepseek_v4_1_flash.deploy.dsv41_4chip_engine \
    --strict-aot \
    --prompt "The capital of France is" \
    --max-new-tokens 32
```

### 4. Local CPU Mock Mode (No NPU Required)

```bash
bash start_server.sh --mock-engine
python3 smoke_test_deploy.py --base-url http://127.0.0.1:8000 --max-tokens 12
DSV41_SKIP_SMI=1 bash stop_server.sh
```
