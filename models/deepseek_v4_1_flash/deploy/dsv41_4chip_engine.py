#!/usr/bin/env python3
"""Production 4-Chip AX8860 Strict-AOT Persistent-KV Autoregressive Engine
for DeepSeek-V4.1-Flash.

Architecture & Numerical Invariants:
  1. 4-Chip SPMD Execution (`rank 0..3`, `torch_axera`, `libdsv41_cpp_exec.so` + AXCCL):
     - One OS worker process per AX8860 card (`multiprocessing.get_context("spawn")`).
     - Strict-AOT guard (`AOTManifest` + `enforce_strict_aot`) guarantees ZERO online
       compilation at runtime across all 40 layers + TP4 LM-Head.
  2. Exact `with_prev=True` mHC Residual Pipeline across L00..L39 + Post-L39 Tail:
     - Every layer's `attention_opt` and `moe_opt` in the 250-model E2E AOT pack is
       compiled with `with_prev=True` (`residual_tile` + `mix_streams`):
         residual_out = (einsum("sji,sjd->sid", prev_comb, residual)
                         + prev_post[:, :, None] * prev_branch[:, None, :]).bfloat16()
     - Before L00: initialize `res = h_init.unsqueeze(1).repeat(1, 4, 1)`,
       `npre_m = [1, 0, 0, 0]`, `ar_recv = 0`, `msc["post"] = 0`, `msc["comb"] = I_4`.
       Then L00 `attention_opt` evaluates `residual_tile` as an exact bit-level identity
       (`sc == res`) and reads `incoming_pre = [1, 0, 0, 0]`.
     - On L01..L39: `attention_opt` reads `incoming_pre = npre_m`, `prev_branch = ar_recv`
       (4-card AXCCL AllReduced MoE output from layer `l - 1`), `prev_post = msc["post"]`,
       `prev_comb = msc["comb"]`, and writes `h_l` into `sc`.
     - After L39 MoE + AllReduce: apply the exact final mHC post-mix
       `residual_final = apply_mhc_post(res, ar_recv, msc["post"], msc["comb"])` BEFORE
       invoking TP4 `dsv41_final_mhc_lm_head_c4` (with `incoming_pre = npre_m`).
  3. Zero-Recompile Persistent-KV Cache, Tri-Bucket Routing & Exact Prefix Reuse:
     - Shared `main`/`main_scale` (`packed_cache_views(..., 16, native=True)`),
       `index`/`index_scale` (`native=True`), `blocks` (L20 -> L24/28/32/36), and
       `selected` (source -> reuse layers) share identical device storage pointers.
     - Fixed tri-bucket step widths (`T=8 / T=16 / T=32`) keep `positions`, `slots`,
       `ends`, `ccos`, `csin`, `valid_lengths`, and `block_counts` tensor shapes 100%
       invariant across every prefill chunk and decode/verify step.
     - Keeping the active step base even (`base % 2 == 0`) ensures `ratio=2` layers
       (`L02/L08/L14`) always compute compressed pairs directly from live rows without
       carry rollback.
     - Exact multi-turn Prefix KV Cache reuse (`DSV41_PREFIX_CACHE=1`, fallback `0`)
       reuses committed even-aligned KV prefix `P_even` iff `last_written_max_pos - P_even < 128`,
       guaranteeing size-256 `swa` ring slots `[P_even - 127 .. P_even - 1] % 256` were
       never overwritten.
     - Out-of-window DSpark prefill skip (`DSV41_SKIP_STALE_DSPARK_PREFILL=1`, fallback `0`)
       skips CPU `update_dspark_window_kv_cpu` for prefill chunks strictly earlier than
       `len(prompt_ids) - 128` that would be evicted from the 128-token DSpark ring buffer.
  4. Global TP4 ArgMax:
     - Each rank computes `local_max_val: FP32[rows, 4]` and `local_argmax: I32[rows, 4]`
       via `dsv41_final_mhc_lm_head_c4` (`out_logits=None`, `vocab_offset=rank * 32320`).
     - Coordinator gathers all 4 ranks (4 x 4 = 16 core winners, 128 B/rank) and selects
       the exact global argmax across all 129,280 vocabulary tokens.

All paths and runtime options are parameterized via CLI arguments or `DSV41_*` env vars.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.deepseek_v4_1_flash.tools.aot_runtime import (
    AOTManifest,
    build_valid_mask,
    enforce_strict_aot,
)

HIDDEN_SIZE = 5120
MHC_STREAMS = 4
VOCAB_SHARD_SIZE = 32320
DEFAULT_WORLD_SIZE = 4
DEFAULT_NUM_LAYERS = 40
DEFAULT_STEP_ROWS = 16
DSPARK_BLOCK_SIZE = 5
DSPARK_MTP_ROWS = 8
DSPARK_WINDOW_SIZE = 128
DSPARK_NOISE_TOKEN_ID = 128799
SWA_RING_SIZE = 256
SWA_WINDOW_SIZE = 128
DEFAULT_BOS_TOKEN_ID = 0
DEFAULT_EOS_TOKEN_ID = 1


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else None


@dataclass
class EngineConfig:
    """Runtime configuration for DeepSeek-V4.1-Flash 4-chip AX8860 deployment."""

    checkpoint: Path | None = None
    cache_dir: Path | None = None
    aot_manifest: Path | None = None
    cpp_so: Path = Path("libdsv41_cpp_exec.so")
    tmp_dir: Path | None = None
    s2_plan: Path | None = None
    precision: str = "native"
    world_size: int = DEFAULT_WORLD_SIZE
    n_layers: int = DEFAULT_NUM_LAYERS
    rows: int = DEFAULT_STEP_ROWS
    buckets: tuple[int, ...] = (8, 16, 32)
    context_len: int = 4096
    n_hot: int = 0
    proj_slab: int = 256
    strict_aot: bool = True
    use_c2f: bool = False
    enable_dspark: bool = True
    prefix_cache: bool = True
    skip_stale_dspark_prefill: bool = True
    lm_head_fmt: str = "bf16"
    enable_ngram_draft: bool = True
    enable_tree_spec: bool = False
    enable_conf_prune: bool = True
    conf_high_thresh: float = 0.85
    conf_low_thresh: float = 0.12
    margin_high_thresh: float = 2.5
    model_id: str = "deepseek-v4.1-flash"
    mock_engine: bool = False
    tag: str = "dsv41_deploy"

    @classmethod
    def from_env(cls) -> "EngineConfig":
        """Construct configuration from `DSV41_*` environment variables."""
        cpp_so_env = os.environ.get("DSV41_CPP_SO", "libdsv41_cpp_exec.so").strip()
        return cls(
            checkpoint=_env_path("DSV41_CHECKPOINT"),
            cache_dir=_env_path("DSV41_CACHE_DIR"),
            aot_manifest=_env_path("DSV41_AOT_MANIFEST"),
            cpp_so=Path(cpp_so_env) if cpp_so_env else Path("libdsv41_cpp_exec.so"),
            tmp_dir=_env_path("DSV41_TMP_DIR"),
            s2_plan=_env_path("DSV41_S2_PLAN"),
            precision=os.environ.get("DSV41_PRECISION", "native").strip(),
            world_size=int(os.environ.get("DSV41_WORLD_SIZE", str(DEFAULT_WORLD_SIZE))),
            n_layers=int(os.environ.get("DSV41_N_LAYERS", str(DEFAULT_NUM_LAYERS))),
            rows=int(os.environ.get("DSV41_ROWS", str(DEFAULT_STEP_ROWS))),
            buckets=tuple(
                sorted({int(x.strip()) for x in os.environ.get("DSV41_BUCKETS", "8,16,32").split(",") if x.strip()})
            ),
            context_len=int(os.environ.get("DSV41_CONTEXT_LEN", "4096")),
            n_hot=int(os.environ.get("DSV41_N_HOT", "0")),
            proj_slab=int(os.environ.get("DSV41_PROJ_SLAB", "256")),
            strict_aot=_env_bool("DSV41_STRICT_AOT", default=True),
            use_c2f=_env_bool("DSV41_USE_C2F", default=False),
            enable_dspark=_env_bool("DSV41_DSPARK", default=True),
            prefix_cache=_env_bool("DSV41_PREFIX_CACHE", default=True),
            skip_stale_dspark_prefill=_env_bool("DSV41_SKIP_STALE_DSPARK_PREFILL", default=True),
            lm_head_fmt=os.environ.get("DSV41_LM_HEAD_FMT", "bf16").strip().lower(),
            enable_ngram_draft=_env_bool("DSV41_NGRAM_DRAFT", default=True),
            enable_tree_spec=_env_bool("DSV41_TREE_SPEC", default=False),
            enable_conf_prune=_env_bool("DSV41_CONF_PRUNE", default=True),
            conf_high_thresh=float(os.environ.get("DSV41_CONF_HIGH", "0.85")),
            conf_low_thresh=float(os.environ.get("DSV41_CONF_LOW", "0.12")),
            margin_high_thresh=float(os.environ.get("DSV41_MARGIN_HIGH", "2.5")),
            model_id=os.environ.get("DSV41_MODEL_ID", "deepseek-v4.1-flash").strip(),
            mock_engine=_env_bool("DSV41_MOCK_ENGINE", default=False),
            tag=os.environ.get("DSV41_RUN_TAG", "dsv41_deploy").strip(),
        )


@dataclass
class GenerationChunk:
    """Single incremental token event emitted during autoregressive generation."""

    token_id: int
    text: str
    index: int
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0


@dataclass
class GenerationResult:
    """Completed generation output with latency and throughput metrics."""

    prompt_tokens: int
    completion_tokens: int
    token_ids: list[int]
    text: str
    finish_reason: str
    prefill_s: float
    decode_s: float
    total_s: float

    @property
    def decode_tok_s(self) -> float:
        if self.completion_tokens <= 1 or self.decode_s <= 0.0:
            return (self.completion_tokens / self.total_s) if self.total_s > 0.0 else 0.0
        return (self.completion_tokens - 1) / self.decode_s


# ---------------------------------------------------------------------------
# Pure mHC, TP4 ArgMax, and Persistent-KV Metadata Primitives
# ---------------------------------------------------------------------------


def init_l00_mhc_state(
    rows: int,
    hidden: int = HIDDEN_SIZE,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact L00 `with_prev=True` identity inputs and initial `incoming_pre`.

    With `prev_branch = 0`, `prev_post = 0`, and `prev_comb = I_4`, the fused
    `residual_tile` (`mix_streams`) inside `attention_opt` evaluates to:
        residual_out = (einsum("sji,sjd->sid", I_4, residual) + 0).bfloat16()
                     == residual
    preserving bit-exact identity on layer 0 without compiling a separate
    `with_prev=False` kernel variant.

    Returns:
        (prev_branch, prev_post, prev_comb, incoming_pre)
          - prev_branch:  BF16[rows, hidden] (all zeros)
          - prev_post:    FP32[rows, 4]      (all zeros)
          - prev_comb:    FP32[rows, 4, 4]   (per-row 4x4 identity matrix)
          - incoming_pre: FP32[rows, 4]      ([1, 0, 0, 0] per row)
    """
    prev_branch = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    prev_post = torch.zeros((rows, MHC_STREAMS), dtype=torch.float32)
    prev_comb = (
        torch.eye(MHC_STREAMS, dtype=torch.float32)
        .unsqueeze(0)
        .expand(rows, MHC_STREAMS, MHC_STREAMS)
        .contiguous()
    )
    incoming_pre = torch.zeros((rows, MHC_STREAMS), dtype=torch.float32)
    incoming_pre[:, 0] = 1.0
    if device is not None:
        return (
            prev_branch.to(device),
            prev_post.to(device),
            prev_comb.to(device),
            incoming_pre.to(device),
        )
    return prev_branch, prev_post, prev_comb, incoming_pre


def apply_mhc_post(
    residual: torch.Tensor,
    branch: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Apply exact mHC post-mix matching `common.mix_streams` and official `model.py`.

    Inputs:
      residual: BF16[T, 4, D]
      branch:   BF16[T, D]
      post:     FP32[T, 4]
      comb:     FP32[T, 4, 4]
    Returns:
      BF16[T, 4, D] rounded once from FP32 at the residual boundary.
    """
    mixed = torch.einsum("sji,sjd->sid", comb.float(), residual.float())
    scaled = post.float().unsqueeze(-1) * branch.float().unsqueeze(1)
    return (mixed + scaled).bfloat16()


def reduce_tp4_argmax(
    rank_max_vals: Sequence[torch.Tensor],
    rank_argmax_ids: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Globally reduce TP4 per-core max values and global vocab indices across ranks 0..3.

    Inputs:
      rank_max_vals:   sequence of 4 tensors of shape FP32[T, 4]
      rank_argmax_ids: sequence of 4 tensors of shape I32[T, 4]
    Returns:
      global_token_ids: I32[T] exact global argmax across all 129,280 vocab entries.
    """
    if len(rank_max_vals) != len(rank_argmax_ids) or len(rank_max_vals) == 0:
        raise ValueError("rank_max_vals and rank_argmax_ids must be non-empty and equal length")
    vals = torch.cat([t.float().reshape(t.shape[0], -1) for t in rank_max_vals], dim=1)
    ids = torch.cat([t.to(torch.int32).reshape(t.shape[0], -1) for t in rank_argmax_ids], dim=1)
    best_col = vals.argmax(dim=1)
    row_idx = torch.arange(vals.shape[0], device=vals.device)
    return ids[row_idx, best_col].to(torch.int32)


def kv_capacity_for_layer(context_len: int, rows: int, ratio: int) -> int:
    """Compute fixed compressed-KV pool capacity matching `cache_operands`."""
    if ratio <= 0:
        return 0
    compressed = (context_len + rows) // ratio
    return 1 << max(3, (compressed - 1).bit_length())


def build_layer_step_metadata(
    prefix: int,
    rows: int,
    ratio: int,
    capacity: int | None = None,
) -> dict[str, torch.Tensor | None]:
    """Compute step metadata tensors using `ax_kernels.deepseek_v4_1_flash_c4.cache.step_metadata`.

    Keeping `rows` (e.g. 4) and `capacity` fixed guarantees every metadata tensor shape
    (`positions`, `cos`, `sin`, `slots`, `ends`, `ccos`, `csin`, `valid_lengths`,
    `block_counts`) stays 100% invariant as `prefix` advances from 0 to `context_len`.
    """
    from ax_kernels.deepseek_v4_1_flash_c4.benchmark import rotary
    from ax_kernels.deepseek_v4_1_flash_c4.cache import step_metadata

    pos, slots, ends = step_metadata(prefix, rows, ratio, capacity=capacity)
    cos, sin = rotary(pos, ratio)
    ccos, csin = (
        rotary(pos[ends.long()] + 1 - ratio, ratio)
        if (ends is not None and ratio > 0)
        else (None, None)
    )
    valid_lengths = ((pos + 1) // ratio).to(torch.int32) if ratio > 0 else None
    block_counts = (
        ((valid_lengths + 7) // 8).clamp(max=2048).to(torch.int32)
        if valid_lengths is not None
        else None
    )
    return {
        "positions": pos,
        "cos": cos,
        "sin": sin,
        "slots": slots,
        "ends": ends,
        "ccos": ccos,
        "csin": csin,
        "valid_lengths": valid_lengths,
        "block_counts": block_counts,
    }


def build_tree_layer_step_metadata_fast(
    prefix: int,
    logical_positions: Sequence[int],
    main_linear_len: int,
    ratio: int,
    capacity: int | None,
    cos_tbl: dict[int, torch.Tensor],
    sin_tbl: dict[int, torch.Tensor],
) -> dict[str, torch.Tensor | None]:
    """Build step metadata for T=16 Tree Verify (logical-depth RoPE + collision-free main KV)."""
    from ax_kernels.deepseek_v4_1_flash_c4.cache import step_metadata

    rows = len(logical_positions)
    lin_pos, slots, ends = step_metadata(prefix, rows, ratio, capacity=capacity)
    pos = torch.tensor(logical_positions, dtype=torch.int32)
    pos_l = pos.long().clamp(min=0, max=cos_tbl[ratio].shape[0] - 1)
    cos = cos_tbl[ratio][pos_l]
    sin = sin_tbl[ratio][pos_l]
    if ends is not None and ratio > 0:
        cpos = (lin_pos[ends.long()] + 1 - ratio).clamp(min=0).long()
        ccos = cos_tbl[ratio][cpos]
        csin = sin_tbl[ratio][cpos]
    else:
        ccos, csin = None, None
    if ratio > 0:
        valid_lengths = ((pos + 1) // ratio).to(torch.int32)
        # Clamp secondary branch rows (>= main_linear_len) to committed prefix // ratio
        # so they never read main-chain compressed pairs from the same verify step.
        if main_linear_len < rows:
            valid_lengths[main_linear_len:] = int(prefix // ratio)
        block_counts = ((valid_lengths + 7) // 8).clamp(max=2048).to(torch.int32)
    else:
        valid_lengths = None
        block_counts = None
    return {
        "positions": pos,
        "cos": cos,
        "sin": sin,
        "slots": slots,
        "ends": ends,
        "ccos": ccos,
        "csin": csin,
        "valid_lengths": valid_lengths,
        "block_counts": block_counts,
    }


def precompute_rope_tables(
    max_pos: int,
    ratios: Sequence[int] = (0, 1, 2),
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Precompute RoPE (cos, sin) lookup tables once at startup for zero-math per-step updates."""
    from ax_kernels.deepseek_v4_1_flash_c4.benchmark import rotary

    pos_all = torch.arange(max_pos, dtype=torch.int32)
    cos_tbl: dict[int, torch.Tensor] = {}
    sin_tbl: dict[int, torch.Tensor] = {}
    for r in ratios:
        c, s = rotary(pos_all, r)
        cos_tbl[r] = c.contiguous()
        sin_tbl[r] = s.contiguous()
    return cos_tbl, sin_tbl


def build_layer_step_metadata_fast(
    prefix: int,
    rows: int,
    ratio: int,
    capacity: int | None,
    cos_tbl: dict[int, torch.Tensor],
    sin_tbl: dict[int, torch.Tensor],
) -> dict[str, torch.Tensor | None]:
    """Fast step metadata using precomputed RoPE tables (zero trig ops per step)."""
    from ax_kernels.deepseek_v4_1_flash_c4.cache import step_metadata

    pos, slots, ends = step_metadata(prefix, rows, ratio, capacity=capacity)
    pos_l = pos.long()
    cos = cos_tbl[ratio][pos_l]
    sin = sin_tbl[ratio][pos_l]
    if ends is not None and ratio > 0:
        cpos = (pos[ends.long()] + 1 - ratio).clamp(min=0).long()
        ccos = cos_tbl[ratio][cpos]
        csin = sin_tbl[ratio][cpos]
    else:
        ccos, csin = None, None
    valid_lengths = ((pos + 1) // ratio).to(torch.int32) if ratio > 0 else None
    block_counts = (
        ((valid_lengths + 7) // 8).clamp(max=2048).to(torch.int32)
        if valid_lengths is not None
        else None
    )
    return {
        "positions": pos,
        "cos": cos,
        "sin": sin,
        "slots": slots,
        "ends": ends,
        "ccos": ccos,
        "csin": csin,
        "valid_lengths": valid_lengths,
        "block_counts": block_counts,
    }


def build_tree_layer_step_metadata_fast(
    prefix: int,
    logical_positions: Sequence[int],
    main_linear_len: int,
    ratio: int,
    capacity: int | None,
    cos_tbl: dict[int, torch.Tensor],
    sin_tbl: dict[int, torch.Tensor],
) -> dict[str, torch.Tensor | None]:
    """Build step metadata for T=16 Tree Verify (logical-depth RoPE + collision-free main KV)."""
    from ax_kernels.deepseek_v4_1_flash_c4.cache import step_metadata

    rows = len(logical_positions)
    lin_pos, slots, ends = step_metadata(prefix, rows, ratio, capacity=capacity)
    pos = torch.tensor(logical_positions, dtype=torch.int32)
    pos_l = pos.long().clamp(min=0, max=cos_tbl[ratio].shape[0] - 1)
    cos = cos_tbl[ratio][pos_l]
    sin = sin_tbl[ratio][pos_l]
    if ends is not None and ratio > 0:
        cpos = (lin_pos[ends.long()] + 1 - ratio).clamp(min=0).long()
        ccos = cos_tbl[ratio][cpos]
        csin = sin_tbl[ratio][cpos]
    else:
        ccos, csin = None, None
    if ratio > 0:
        valid_lengths = ((pos + 1) // ratio).to(torch.int32)
        # Clamp secondary branch rows (>= main_linear_len) to committed prefix // ratio
        # so they never read main-chain compressed pairs from the same verify step.
        if main_linear_len < rows:
            valid_lengths[main_linear_len:] = int(prefix // ratio)
        block_counts = ((valid_lengths + 7) // 8).clamp(max=2048).to(torch.int32)
    else:
        valid_lengths = None
        block_counts = None
    return {
        "positions": pos,
        "cos": cos,
        "sin": sin,
        "slots": slots,
        "ends": ends,
        "ccos": ccos,
        "csin": csin,
        "valid_lengths": valid_lengths,
        "block_counts": block_counts,
    }


@dataclass
class StepPlan:
    """One fixed-bucket (`T=8`, `T=16`, or `T=32`) forward step descriptor."""

    prefix: int
    token_ids: list[int]
    valid_count: int
    read_row: int
    commit_advance: int
    remaining_tail: list[int]
    bucket_rows: int = DEFAULT_STEP_ROWS


class MultiStepKVSchedule:
    """Even-aligned multi-bucket persistent-KV step scheduler (`T=8 / T=16 / T=32`).

    Maintains `base % 2 == 0` at every forward call so `ratio=2` layers always compute
    compressed KV pairs directly without carry rollback. All buckets (`T=8/16/32`) share
    identical on-chip KV pool geometry and automatically route by active token count:
      - 1..8 tokens   -> T=8  (lowest latency single-user decode & DSpark verify)
      - 9..16 tokens  -> T=16 (medium prefill tail / low-concurrency verify)
      - 17..32 tokens -> T=32 (fast long-prompt prefill / high-concurrency verify)
    """

    def __init__(
        self,
        *,
        rows: int = DEFAULT_STEP_ROWS,
        buckets: Sequence[int] | None = None,
        context_len: int = 4096,
    ) -> None:
        raw_buckets = sorted({int(b) for b in (buckets if buckets else (rows,)) if int(b) > 0})
        if not raw_buckets or any(b < 2 or b % 2 != 0 for b in raw_buckets):
            raise ValueError(f"buckets must be positive even integers, got {raw_buckets}")
        self.buckets: tuple[int, ...] = tuple(raw_buckets)
        self.rows: int = self.buckets[-1]
        self.min_bucket: int = self.buckets[0]
        self.context_len = context_len
        self.base = 0
        self.tail: list[int] = []

    def reset(self, *, base: int = 0) -> None:
        if base < 0 or base % 2 != 0:
            raise ValueError(f"base must be a non-negative even integer, got {base}")
        self.base = int(base)
        self.tail = []

    def select_bucket(self, needed: int) -> int:
        """Select the smallest precompiled bucket `>= needed` (or largest bucket)."""
        for b in self.buckets:
            if needed <= b:
                return b
        return self.buckets[-1]

    def _largest_fitting_bucket(self, max_span: int) -> int:
        fitting = [b for b in self.buckets if b <= max_span]
        if not fitting:
            return self.min_bucket
        return fitting[-1]

    def _pad_tokens(self, tokens: Sequence[int], bucket_rows: int) -> list[int]:
        if not tokens:
            raise ValueError("tokens must be non-empty")
        padded = list(tokens)
        pad_id = padded[-1]
        while len(padded) < bucket_rows:
            padded.append(pad_id)
        return padded

    def plan_prefill(
        self,
        prompt_ids: Sequence[int],
        *,
        start_prefix: int = 0,
    ) -> list[StepPlan]:
        """Split a prompt (or suffix starting at even `start_prefix`) into even-aligned steps."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if start_prefix < 0 or start_prefix % 2 != 0:
            raise ValueError(f"start_prefix must be a non-negative even integer, got {start_prefix}")
        total_len = start_prefix + len(prompt_ids)
        if total_len + 1 > self.context_len:
            raise ValueError(
                f"Prompt length {total_len} exceeds context capacity {self.context_len}"
            )
        plans: list[StepPlan] = []
        rel_idx = 0
        n = len(prompt_ids)
        max_b = self.buckets[-1]
        while rel_idx < n:
            abs_prefix = start_prefix + rel_idx
            rem_ctx = self.context_len - abs_prefix
            rem_prompt = n - rel_idx
            cap_b = min(max_b, self._largest_fitting_bucket(rem_ctx))
            if cap_b > 32 and (rem_prompt - cap_b) < 128:
                cap_b = 32
            chunk = list(prompt_ids[rel_idx : rel_idx + cap_b])
            k = len(chunk)
            b_rows = self.select_bucket(k)
            if b_rows > 32 and (rem_prompt - b_rows) < 128:
                b_rows = min(b_rows, 32)
            if abs_prefix + b_rows > self.context_len:
                raise ValueError(
                    f"Prefill step at prefix={abs_prefix} with bucket={b_rows} "
                    f"exceeds context_len={self.context_len}"
                )
            commit = (k // 2) * 2
            rem_tail = chunk[commit:]
            plans.append(
                StepPlan(
                    prefix=abs_prefix,
                    token_ids=self._pad_tokens(chunk, b_rows),
                    valid_count=k,
                    read_row=k - 1,
                    commit_advance=commit,
                    remaining_tail=rem_tail,
                    bucket_rows=b_rows,
                )
            )
            rel_idx += k
        return plans

    def apply_prefill_final(self, last_plan: StepPlan, next_token: int) -> None:
        """Update scheduler state after the final prefill step emits `next_token`."""
        self.base = last_plan.prefix + last_plan.commit_advance
        assert self.base % 2 == 0
        self.tail = list(last_plan.remaining_tail) + [int(next_token)]

    def can_decode_step(self) -> bool:
        return (self.base + self.min_bucket) <= self.context_len

    def next_decode_plan(self) -> StepPlan:
        """Build the next even-aligned decode step in the tightest bucket (`T=8`)."""
        if not (1 <= len(self.tail) <= 2):
            raise RuntimeError(f"Unexpected decode tail length {len(self.tail)}; expected 1 or 2")
        assert self.base % 2 == 0
        k = len(self.tail)
        b_rows = self.select_bucket(k)
        commit = 2 if k == 2 else 0
        rem_tail: list[int] = [] if k == 2 else list(self.tail)
        return StepPlan(
            prefix=self.base,
            token_ids=self._pad_tokens(self.tail, b_rows),
            valid_count=k,
            read_row=k - 1,
            commit_advance=commit,
            remaining_tail=rem_tail,
            bucket_rows=b_rows,
        )

    def apply_decode_step(self, plan: StepPlan, next_token: int) -> None:
        """Advance even-aligned KV base if pair completed, and queue `next_token`."""
        self.base = plan.prefix + plan.commit_advance
        assert self.base % 2 == 0
        self.tail = list(plan.remaining_tail) + [int(next_token)]

    def plan_verify_step(self, draft_tokens: Sequence[int]) -> tuple[StepPlan, int, int]:
        """Build an even-aligned speculative verify step `[tail..., draft_tokens...]` using tightest bucket (`T=8/16/32`)."""
        if not (1 <= len(self.tail) <= self.rows - 1):
            raise RuntimeError(f"Unexpected verify tail length {len(self.tail)}; expected 1..{self.rows - 1}")
        assert self.base % 2 == 0
        anchor_row = len(self.tail) - 1
        want_total = len(self.tail) + len(draft_tokens)
        b_rows = self.select_bucket(want_total)
        # Ensure base + b_rows fits within context_len; fall back to smaller bucket if near EOF
        while (self.base + b_rows) > self.context_len and b_rows > self.min_bucket:
            smaller = [b for b in self.buckets if b < b_rows]
            b_rows = smaller[-1]
        max_avail = min(
            len(draft_tokens),
            b_rows - len(self.tail),
            max(0, self.context_len - (self.base + len(self.tail))),
        )
        seq = list(self.tail) + [int(t) for t in draft_tokens[:max_avail]]
        plan = StepPlan(
            prefix=self.base,
            token_ids=self._pad_tokens(seq, b_rows),
            valid_count=len(seq),
            read_row=anchor_row,
            commit_advance=0,
            remaining_tail=[],
            bucket_rows=b_rows,
        )
        return plan, anchor_row, max_avail

    def apply_verify_step(self, accepted_drafts: Sequence[int], bonus_token: int) -> None:
        """Commit `self.tail + accepted_drafts` with even-aligned `base % 2 == 0` and queue `bonus_token`."""
        committed = list(self.tail) + [int(t) for t in accepted_drafts]
        commit = (len(committed) // 2) * 2
        self.base = self.base + commit
        assert self.base % 2 == 0
        self.tail = committed[commit:] + [int(bonus_token)]

    def apply_tree_verify_step(
        self,
        linear_prefix_tokens: Sequence[int],
        branch_accepted_tokens: Sequence[int],
        bonus_token: int,
    ) -> int:
        """Advance even-aligned KV base after a Tree Verify step; returns newly committed even count.

        - Main-chain win (`branch_accepted_tokens` empty): commits all even pairs of `linear_prefix_tokens`
          in-place with 0 extra carry (identical to `apply_verify_step`).
        - Secondary-branch win: commits even pairs strictly inside `linear_prefix_tokens` (already written
          in linear slots), and carries `[uncommitted_linear_tail..., branch_accepted_tokens..., bonus_token]`
          to be committed automatically as the linear head of the very next verify step.
        """
        assert self.base % 2 == 0
        lin = [int(t) for t in linear_prefix_tokens]
        commit = (len(lin) // 2) * 2
        self.base = self.base + commit
        assert self.base % 2 == 0
        self.tail = lin[commit:] + [int(t) for t in branch_accepted_tokens] + [int(bonus_token)]
        return commit


class NgramPromptLookupDrafter:
    """P0: Zero-NPU CPU Prompt-Lookup / N-gram suffix drafter (100% lossless).

    Searches the token history (prompt + emitted tokens) most-recent-first for the longest
    suffix matching `[..., anchor_token]` of length in `[min_match, max_ngram]`. When found
    with >= `min_drafts` continuation tokens, returns up to `max_drafts` draft tokens so the
    engine skips the 3-layer MTP NPU pass while keeping `mtp_win_kv` synchronized.
    """

    def __init__(
        self,
        *,
        min_match: int = 4,
        max_ngram: int = 6,
        min_drafts: int = 4,
        max_drafts: int = 12,
    ) -> None:
        self.min_match = max(2, int(min_match))
        self.max_ngram = max(self.min_match, int(max_ngram))
        self.min_drafts = max(1, int(min_drafts))
        self.max_drafts = max(self.min_drafts, int(max_drafts))
        self.history: list[int] = []
        self.hits: int = 0
        self.emitted_tokens: int = 0

    def reset(self, prompt_tokens: Sequence[int]) -> None:
        self.history = [int(t) for t in prompt_tokens]

    def append(self, tokens: Sequence[int]) -> None:
        self.history.extend(int(t) for t in tokens)

    def propose(self, max_budget: int | None = None) -> list[int] | None:
        hist = self.history
        n_hist = len(hist)
        limit = self.max_drafts if max_budget is None else min(self.max_drafts, int(max_budget))
        if n_hist < self.min_match + 1 or limit < self.min_drafts:
            return None
        max_n = min(self.max_ngram, n_hist - 1)
        for n in range(max_n, self.min_match - 1, -1):
            needle = hist[n_hist - n :]
            last_tok = needle[-1]
            # Search backwards so the most recent matching context wins.
            for end_idx in range(n_hist - 2, n - 2, -1):
                if hist[end_idx] != last_tok:
                    continue
                start_idx = end_idx - n + 1
                if hist[start_idx : end_idx + 1] == needle:
                    avail = (n_hist - 1) - end_idx
                    if avail >= self.min_drafts:
                        take = min(limit, avail)
                        return list(hist[end_idx + 1 : end_idx + 1 + take])
        return None


@dataclass
class TreeVerifyPlan:
    """Fixed-T (`T=16`) Tree-Speculative verify layout with exact ancestor mask."""

    prefix: int
    bucket_rows: int
    token_ids: list[int]
    logical_positions: list[int]
    tree_mask: list[list[int]]
    valid_count: int
    anchor_row: int
    main_linear_len: int
    node_parents: list[int]      # row -> parent row (-1 for row 0)
    node_children: dict[int, list[int]]  # row -> ordered child rows (main-chain child first)


def build_tree_verify_plan(
    *,
    prefix: int,
    tail: Sequence[int],
    tree_tokens: Sequence[int],
    tree_parents: Sequence[int],
    tree_depths: Sequence[int],
    bucket_rows: int = 16,
    context_len: int = 4096,
) -> TreeVerifyPlan:
    """Pack `[tail..., tree_tokens...]` into a `bucket_rows` TreeVerifyPlan.

    Row layout:
      - `0 .. anchor_row`: linear committed tail ending at `anchor_row = len(tail) - 1`.
      - `anchor_row + 1 .. main_linear_len - 1`: contiguous main chain (`parent == row - 1`).
      - `main_linear_len .. valid_count - 1`: secondary Top-2 tree branches.
      - `valid_count .. bucket_rows - 1`: inactive pad rows (attend only to self).
    """
    assert prefix % 2 == 0
    t_len = len(tail)
    anchor_row = t_len - 1
    assert 1 <= t_len < bucket_rows
    max_draft_rows = min(len(tree_tokens), bucket_rows - t_len)

    # Filter out any node whose logical depth exceeds context_len - 1 or whose parent was dropped.
    # Input tree_parents uses 0=anchor, 1..K=1-based index into tree_tokens.
    old_to_row: dict[int, int] = {0: anchor_row}
    token_ids: list[int] = [int(t) for t in tail]
    logical_positions: list[int] = [prefix + i for i in range(t_len)]
    node_parents: list[int] = [i - 1 for i in range(t_len)]
    node_children: dict[int, list[int]] = {i: [] for i in range(bucket_rows)}
    for i in range(1, t_len):
        node_children[i - 1].append(i)

    main_linear_len = t_len
    still_linear = True
    for idx in range(max_draft_rows):
        p_old = int(tree_parents[idx])
        depth = int(tree_depths[idx])
        if p_old not in old_to_row:
            continue
        lpos = prefix + anchor_row + depth
        if lpos >= context_len:
            continue
        p_row = old_to_row[p_old]
        row = len(token_ids)
        token_ids.append(int(tree_tokens[idx]))
        logical_positions.append(lpos)
        node_parents.append(p_row)
        node_children[p_row].append(row)
        old_to_row[idx + 1] = row
        if still_linear and p_row == row - 1 and lpos == prefix + row:
            main_linear_len = row + 1
        else:
            still_linear = False

    valid_count = len(token_ids)
    # Build exact [bucket_rows, bucket_rows] uint8 ancestor mask (1 iff col is ancestor of row or col == row)
    tree_mask = [[0] * bucket_rows for _ in range(bucket_rows)]
    for r in range(valid_count):
        cur = r
        while cur >= 0:
            tree_mask[r][cur] = 1
            cur = node_parents[cur]
    for r in range(valid_count, bucket_rows):
        token_ids.append(0)
        logical_positions.append(min(context_len - 1, prefix + r))
        node_parents.append(-1)
        tree_mask[r][r] = 1

    return TreeVerifyPlan(
        prefix=prefix,
        bucket_rows=bucket_rows,
        token_ids=token_ids,
        logical_positions=logical_positions,
        tree_mask=tree_mask,
        valid_count=valid_count,
        anchor_row=anchor_row,
        main_linear_len=main_linear_len,
        node_parents=node_parents,
        node_children=node_children,
    )


def resolve_tree_verify_outcome(
    plan: TreeVerifyPlan,
    step_tokens: Sequence[int] | torch.Tensor,
    max_accept_drafts: int,
) -> tuple[list[int], int, list[int], bool, int]:
    """Walk the verified draft tree greedily from `anchor_row`.

    Returns:
      (accepted_drafts, bonus_token, accepted_rows, is_branch_win, linear_commit_len)
      - `accepted_rows`: exact row indices `[anchor_row, r_1, ..., r_k]` for gathering `main_x`.
      - `is_branch_win`: True iff at least one accepted draft came from a secondary branch (`row >= main_linear_len`).
      - `linear_commit_len`: number of contiguous linear prefix rows `[0..linear_commit_len-1]`
        already committed in linear KV slots before any secondary branch diverged.
    """
    toks = [int(x) for x in (step_tokens.tolist() if isinstance(step_tokens, torch.Tensor) else step_tokens)]
    cur_row = plan.anchor_row
    bonus_token = toks[cur_row]
    accepted_drafts: list[int] = []
    accepted_rows: list[int] = [cur_row]
    is_branch_win = False
    linear_commit_len = plan.anchor_row + 1

    while len(accepted_drafts) < max_accept_drafts:
        matched_child: int | None = None
        for child_row in plan.node_children.get(cur_row, ()):
            if plan.token_ids[child_row] == bonus_token:
                matched_child = child_row
                break
        if matched_child is None:
            break
        accepted_drafts.append(bonus_token)
        accepted_rows.append(matched_child)
        if not is_branch_win and matched_child < plan.main_linear_len and matched_child == cur_row + 1:
            linear_commit_len = matched_child + 1
        else:
            is_branch_win = True
        cur_row = matched_child
        bonus_token = toks[cur_row]

    return accepted_drafts, bonus_token, accepted_rows, is_branch_win, linear_commit_len


def compute_dspark_confidence_scores(
    mtp_res_cpu: torch.Tensor,
    mtp_ar_cpu: torch.Tensor,
    mtp_post_cpu: torch.Tensor,
    mtp_comb_cpu: torch.Tensor,
    mtp_npre_cpu: torch.Tensor,
    markov_embed_f32: torch.Tensor,
    conf_proj_f32: torch.Tensor,
    prev_tokens: Sequence[int],
) -> list[float]:
    """Compute exact official `DSparkConfidenceHead` probabilities in (0, 1) for draft positions 0..K-1."""
    k = len(prev_tokens)
    if k <= 0:
        return []
    # Official model.py:1144-1155: apply final mHC post-mix -> hc_pre -> concat([x, markov_embed]) -> proj -> sigmoid
    res_f = mtp_res_cpu[:k].float()
    comb_f = mtp_comb_cpu[:k].float()
    post_f = mtp_post_cpu[:k].float()
    ar_f = mtp_ar_cpu[:k].float()
    mixed = torch.einsum("sji,sjd->sid", comb_f, res_f) + post_f.unsqueeze(-1) * ar_f.unsqueeze(1)
    pre_f = mtp_npre_cpu[:k].float()
    x_pre = (mixed * pre_f.unsqueeze(-1)).sum(dim=1)  # [k, 5120]
    m_emb = markov_embed_f32[torch.tensor(prev_tokens, dtype=torch.long)]  # [k, 256]
    feat = torch.cat([x_pre, m_emb], dim=-1)  # [k, 5376]
    logits = torch.matmul(feat, conf_proj_f32.t()).squeeze(-1)
    return [round(float(v), 4) for v in torch.sigmoid(logits).tolist()]


def decide_tree_vs_linear(
    conf_probs: Sequence[float],
    margins: Sequence[float],
    *,
    enable_tree_spec: bool,
    enable_conf_prune: bool,
    conf_high_thresh: float = 0.85,
    conf_low_thresh: float = 0.12,
    margin_high_thresh: float = 2.5,
) -> bool:
    """P2 Adaptive Gate: decide whether to run T=16 Tree Verify (True) or fast T=8 linear (False)."""
    if not enable_tree_spec:
        return False
    if not enable_conf_prune or not conf_probs:
        return True
    # High confidence on leading 3 positions -> main chain already near-certain -> fast T=8 linear
    lead_c = conf_probs[: min(3, len(conf_probs))]
    lead_m = margins[: min(3, len(margins))] if margins else []
    if all(c >= conf_high_thresh for c in lead_c) and (not lead_m or all(m >= margin_high_thresh for m in lead_m)):
        return False
    # Very low confidence at step 0 -> hopeless draft -> avoid paying T=16 overhead
    if conf_probs[0] < conf_low_thresh and (not margins or margins[0] < 0.15):
        return False
    return True


@dataclass
class PrefixMatchResult:
    """Decision returned once per request for exact Prefix KV Cache reuse."""

    hit: bool
    prefix_len: int
    invalidate_mtp_lo: int = 0
    invalidate_mtp_hi: int = 0


def should_update_dspark_prefill_chunk(
    plan: StepPlan,
    prompt_len: int,
    *,
    skip_stale: bool = True,
    window_size: int = DSPARK_WINDOW_SIZE,
) -> bool:
    """Return True iff `plan` overlaps the final `window_size` tokens of `prompt_len`."""
    if not skip_stale:
        return True
    return (plan.prefix + plan.valid_count) > (prompt_len - window_size)


class PrefixKVCacheState:
    """Exact multi-turn Prefix KV Cache state tracker for 4-chip persistent KV.

    Mathematical exactness invariants:
      1. `cached_tokens` stores the exact token IDs committed into all 40 layers'
         persistent KV (`swa`, `main`, `index`), always even-aligned
         (`len(cached_tokens) == schedule.base`, `len(cached_tokens) % 2 == 0`).
      2. `last_written_max_pos` records the highest absolute position ever written
         to the size-256 `swa` ring buffer (including padded/rejected verify rows).
         It never shrinks across partial resets until a full `RESET` clears `swa`.
      3. For a new request `prompt_ids`:
           LCP = common_prefix(cached_tokens, prompt_ids)
           P_even = ((min(LCP, len(prompt_ids) - 1)) // 2) * 2
         Reuse is allowed IF AND ONLY IF:
           - `enabled` is True
           - `P_even > 0`
           - `last_written_max_pos - P_even < SWA_WINDOW_SIZE` (128), guaranteeing
             `swa` ring slots `[P_even - 127 .. P_even - 1] % 256` were never
             overwritten by later tokens from any previous turn.
    """

    def __init__(self, *, swa_window_size: int = SWA_WINDOW_SIZE) -> None:
        self.swa_window_size = int(swa_window_size)
        self.cached_tokens: list[int] = []
        self.last_written_max_pos: int = -1
        self.cached_mtp_pos: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.reused_tokens_total: int = 0

    def reset_all(self) -> None:
        self.cached_tokens.clear()
        self.last_written_max_pos = -1
        self.cached_mtp_pos = 0

    @staticmethod
    def common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
        limit = min(len(a), len(b))
        idx = 0
        while idx < limit and a[idx] == b[idx]:
            idx += 1
        return idx

    def match(
        self,
        prompt_ids: Sequence[int],
        *,
        enabled: bool = True,
        max_prefix: int | None = None,
    ) -> PrefixMatchResult:
        if not enabled or not self.cached_tokens or len(prompt_ids) <= 1:
            self.misses += 1
            return PrefixMatchResult(hit=False, prefix_len=0)

        lcp = self.common_prefix_len(self.cached_tokens, prompt_ids)
        cap = min(lcp, len(prompt_ids) - 1)
        if max_prefix is not None:
            cap = min(cap, max(0, int(max_prefix)))
        p_even = (cap // 2) * 2

        if p_even > 0 and (self.last_written_max_pos - p_even) < self.swa_window_size:
            self.hits += 1
            self.reused_tokens_total += p_even
            lo = min(p_even, self.cached_mtp_pos)
            hi = max(p_even, self.cached_mtp_pos)
            return PrefixMatchResult(
                hit=True,
                prefix_len=p_even,
                invalidate_mtp_lo=lo,
                invalidate_mtp_hi=hi,
            )

        self.misses += 1
        return PrefixMatchResult(hit=False, prefix_len=0)

    def apply_hit(self, p_even: int) -> None:
        """Truncate tracked KV state to the reused even prefix `[0 .. p_even)`."""
        if p_even < 0 or p_even % 2 != 0 or p_even > len(self.cached_tokens):
            raise ValueError(f"Invalid p_even={p_even} for cached_tokens len={len(self.cached_tokens)}")
        del self.cached_tokens[p_even:]
        self.cached_mtp_pos = p_even

    def record_step_write(self, prefix: int, bucket_rows: int) -> None:
        """Record that a forward step wrote `swa` slots `[prefix .. prefix + bucket_rows - 1]`."""
        step_max = int(prefix) + int(bucket_rows) - 1
        if step_max > self.last_written_max_pos:
            self.last_written_max_pos = step_max

    def record_committed_tokens(self, start_pos: int, tokens: Sequence[int]) -> None:
        """Record tokens committed into both `ratio=1` and `ratio=2` persistent KV."""
        if not tokens:
            return
        if start_pos != len(self.cached_tokens):
            raise RuntimeError(
                f"Non-contiguous KV commit: start_pos={start_pos} != cached={len(self.cached_tokens)}"
            )
        self.cached_tokens.extend(int(t) for t in tokens)

    def record_mtp_commit(self, end_pos: int) -> None:
        """Record highest exclusive position committed to DSpark `mtp_win_kv`."""
        if int(end_pos) > self.cached_mtp_pos:
            self.cached_mtp_pos = int(end_pos)


class StagedKVManager:
    """Explicit staged verification-buffer KV manager using `step_metadata` + `commit_verified`.

    Wraps `ax_kernels.deepseek_v4_1_flash_c4.cache.{step_metadata, verification_buffers,
    commit_verified}` for kernels compiled with explicit `verify_swa`/`verify_carry` staging.
    """

    def __init__(
        self,
        layer: int,
        *,
        rows: int = 4,
        context_len: int = 4096,
        hidden: int = HIDDEN_SIZE,
    ) -> None:
        from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
        from ax_kernels.deepseek_v4_1_flash_c4.cache import verification_buffers
        from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer

        self.layer = layer
        self.spec = describe_layer(layer)
        self.rows = rows
        self.context_len = context_len
        self.capacity = kv_capacity_for_layer(context_len, rows, self.spec.ratio) if self.spec.ratio > 0 else None
        self.prefix = 0
        self.state = cache_operands(layer, context_len if self.spec.ratio > 0 else 0, rows)
        # Re-initialize positions at prefix=0 while retaining fixed capacity
        self.prepare_step(0)
        self.staged = verification_buffers(
            self.state,
            {"norm": torch.empty((hidden,), dtype=torch.bfloat16)},
            main_rows=rows,
        )

    def prepare_step(self, prefix: int) -> dict[str, Any]:
        """Update `positions`, `slots`, `ends`, RoPE, and `valid_lengths` in-place for `prefix`."""
        meta = build_layer_step_metadata(prefix, self.rows, self.spec.ratio, capacity=self.capacity)
        for key in ("positions", "cos", "sin", "slots", "ends", "ccos", "csin", "valid_lengths", "block_counts"):
            if meta[key] is not None and self.state.get(key) is not None:
                self.state[key].copy_(meta[key])
            else:
                self.state[key] = meta[key]
        self.prefix = prefix
        return self.state

    def commit(self, accepted: int) -> int:
        """Commit `accepted` verified rows into persistent `swa` and `carry`, advancing `prefix`."""
        from ax_kernels.deepseek_v4_1_flash_c4.cache import commit_verified

        commit_verified(self.state, self.staged, accepted)
        self.prefix += accepted
        return self.prefix


# ---------------------------------------------------------------------------
# Lazy Embedding & Tokenizer Helpers
# ---------------------------------------------------------------------------


class LazySafetensorsEmbedding:
    """Zero-copy row-sliced embedding loader reading `embed.weight` via `safetensors.safe_open`."""

    def __init__(self, checkpoint_dir: Path) -> None:
        from safetensors import safe_open

        index_path = checkpoint_dir / "model.safetensors.index.json"
        w_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_path = checkpoint_dir / w_map["embed.weight"]
        self._handle = safe_open(str(shard_path), framework="pt")
        self._slice = self._handle.get_slice("embed.weight")

    def lookup(self, token_ids: Sequence[int]) -> torch.Tensor:
        """Return `BF16[len(token_ids), 5120]` embedding rows."""
        return torch.stack([self._slice[int(i)] for i in token_ids], dim=0).bfloat16().contiguous()


class TokenizerAdapter:
    """Thin wrapper over HuggingFace `tokenizers.Tokenizer` + checkpoint `config.json`."""

    def __init__(self, checkpoint_dir: Path | None) -> None:
        self.bos_token_id = DEFAULT_BOS_TOKEN_ID
        self.eos_token_ids: set[int] = {DEFAULT_EOS_TOKEN_ID}
        self._tok = None
        if checkpoint_dir is not None:
            cfg_path = checkpoint_dir / "config.json"
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                tcfg = cfg.get("text_config", cfg)
                if isinstance(tcfg.get("bos_token_id"), int):
                    self.bos_token_id = int(tcfg["bos_token_id"])
                eos_val = tcfg.get("eos_token_id")
                if isinstance(eos_val, int):
                    self.eos_token_ids = {int(eos_val)}
                elif isinstance(eos_val, list):
                    self.eos_token_ids = {int(x) for x in eos_val}
            tok_path = checkpoint_dir / "tokenizer.json"
            if tok_path.is_file():
                from tokenizers import Tokenizer

                self._tok = Tokenizer.from_file(str(tok_path))

    def encode(self, text: str, *, add_bos: bool = True) -> list[int]:
        if self._tok is not None:
            ids = list(self._tok.encode(text).ids)
            if add_bos and (not ids or ids[0] != self.bos_token_id):
                ids = [self.bos_token_id] + ids
            return ids
        # Deterministic byte-level fallback for mock/test environments without tokenizer.json
        raw = [b + 16 for b in text.encode("utf-8")]
        return ([self.bos_token_id] + raw) if add_bos else raw

    def decode(self, token_ids: Sequence[int]) -> str:
        if self._tok is not None:
            return self._tok.decode(list(token_ids), skip_special_tokens=True)
        out = bytearray()
        for tid in token_ids:
            val = int(tid) - 16
            if 0 <= val <= 255:
                out.append(val)
        return out.decode("utf-8", errors="replace")


class IncrementalTextDecoder:
    """Incremental UTF-8-safe + stop-sequence streaming decoder.

    Holds back:
      1. Trailing U+FFFD replacement characters caused by incomplete multi-byte UTF-8
         sequences (3-byte CJK / 4-byte Emoji split across BPE tokens).
      2. Trailing substrings that are proper prefixes of any configured stop sequence,
         so multi-token stop sequences never leak partial text into SSE streams while
         normal non-matching text streams with zero holdback latency.
    """

    def __init__(
        self,
        tokenizer: TokenizerAdapter,
        stop_seqs: Sequence[str] = (),
    ) -> None:
        self._tokenizer = tokenizer
        self._stop_seqs = [s for s in stop_seqs if s]
        self.token_ids: list[int] = []
        self._prev_decoded: str = ""

    def _stop_prefix_holdback(self, text: str) -> int:
        hold = 0
        for seq in self._stop_seqs:
            max_k = min(len(text), len(seq) - 1)
            for k in range(max_k, hold, -1):
                if text.endswith(seq[:k]):
                    hold = k
                    break
        return hold

    def push(self, token_id: int) -> tuple[str, str | None]:
        if token_id in self._tokenizer.eos_token_ids:
            return self.flush(), "stop"
        self.token_ids.append(int(token_id))
        full_text = self._tokenizer.decode(self.token_ids)
        safe_text = full_text.rstrip("\ufffd")
        for seq in self._stop_seqs:
            idx = safe_text.find(seq)
            if idx != -1:
                delta = safe_text[len(self._prev_decoded) : idx]
                self._prev_decoded = safe_text[:idx]
                return delta, "stop"
        hold = self._stop_prefix_holdback(safe_text) if self._stop_seqs else 0
        emit_end = len(safe_text) - hold
        if emit_end > len(self._prev_decoded):
            delta = safe_text[len(self._prev_decoded) : emit_end]
            self._prev_decoded = safe_text[:emit_end]
        else:
            delta = ""
        return delta, None

    def flush(self) -> str:
        """Flush any held-back non-stop suffix at generation end (EOS / max_tokens)."""
        if not self.token_ids:
            return ""
        safe_text = self._tokenizer.decode(self.token_ids).rstrip("\ufffd")
        if len(safe_text) > len(self._prev_decoded):
            delta = safe_text[len(self._prev_decoded) :]
            self._prev_decoded = safe_text
            return delta
        return ""


# ---------------------------------------------------------------------------
# 4-Chip AX8860 SPMD Worker Process
# ---------------------------------------------------------------------------


def _resolve_rank_cache_dir(cache_dir: Path, rank: int) -> Path:
    sub = cache_dir / f"r{rank}"
    return sub if sub.is_dir() else cache_dir


def _spmd_rank_worker(
    rank: int,
    cfg_dict: dict[str, Any],
    cmd_conn,
    ready_queue,
) -> None:
    """Dedicated OS process owning AX8860 device `rank` (`0..3`) and AXCCL communicator.

    v2 Tri-Bucket + Full Step-2 Down-Sinking:
      - Up to 3 main buckets (e.g. T=32, T=16, T=8) mapped to C++ slots (0, 2, 3), sharing
        100% of 40-layer weights and persistent KV cache pools!
      - Slot 1: Real 3-layer DSpark MTP (T=8) with fused-mHC MTP Head tail + C++ AVX2/SHM 5-step Markov.
      - Each main bucket registers fused-mHC LM-Head (Tail 0) and NPU `dspark_main_proj_c4` (Tail 1, via D2D taps).
      - Shared per-ratio device metadata buffers + precomputed RoPE tables (260 -> ~19 H2D copies/step).
    """
    lib = None
    try:
        import ctypes
        import torch_axera  # noqa: F401
        import axnn.dsl as ax
        from axnn.dsl.device_npu.session import _load_axcl
        from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
        from ax_kernels.deepseek_v4_1_flash_c4.cache import packed_cache_views
        from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint
        from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
        from models.deepseek_v4_1_flash.kernels.attention_opt import (
            attention_opt,
            dsv41_coarse_to_fine_indexer_64k_c4,
        )
        from models.deepseek_v4_1_flash.kernels.attention_tree_opt import attention_tree_opt
        from models.deepseek_v4_1_flash.kernels.dspark_mtp_opt import (
            dspark_main_proj_c4,
            dspark_mtp_attn_c4,
            update_dspark_window_kv_cpu,
        )
        from models.deepseek_v4_1_flash.kernels.lm_head_opt import dsv41_final_mhc_lm_head_c4
        from models.deepseek_v4_1_flash.kernels.moe_opt import build_s2_expert_remap_lut, moe_opt
        from models.deepseek_v4_1_flash.kernels.weights_native import (
            bind_attn_native,
            bind_lm_head_tp4,
            bind_moe_mxfp4,
            bind_moe_native,
            bind_moe_native_hot_replicas,
            bind_mtp_attn_native,
            bind_mtp_aux_native,
            bind_mtp_moe_native,
        )
        from models.deepseek_v4_1_flash.tools.bench_real_weights_day1 import (
            _barrier_file,
            _load_cpp_lib,
            _patch_dynamic_ld_compat,
            _register_captured_kernel,
            _to_dev,
        )

        _patch_dynamic_ld_compat()
        world = int(cfg_dict["world_size"])
        n_layers = int(cfg_dict["n_layers"])
        rows = int(cfg_dict["rows"])
        raw_buckets = cfg_dict.get("buckets") or [rows]
        active_buckets = sorted({int(b) for b in raw_buckets if int(b) > 0}, reverse=True)
        if not active_buckets:
            active_buckets = [rows]
        if len(active_buckets) > 6:
            raise ValueError(f"At most 6 main buckets supported (slots 0/2/3/5/6/7), got {active_buckets}")
        max_bucket = active_buckets[0]
        context_len = int(cfg_dict["context_len"])
        precision = str(cfg_dict["precision"])
        n_hot = int(cfg_dict["n_hot"])
        proj_slab = int(cfg_dict["proj_slab"])
        strict_aot = bool(cfg_dict["strict_aot"])
        use_c2f = bool(cfg_dict["use_c2f"]) and context_len >= 65536
        enable_dspark = bool(cfg_dict.get("enable_dspark", True)) and (max_bucket >= 8)
        enable_tree_spec = bool(cfg_dict.get("enable_tree_spec", False)) and enable_dspark and (16 in active_buckets)
        lm_head_fmt = str(cfg_dict.get("lm_head_fmt", "bf16")).strip().lower()
        checkpoint = Path(cfg_dict["checkpoint"])
        cache_dir = Path(cfg_dict["cache_dir"])
        tmp_dir = Path(cfg_dict["tmp_dir"])
        cpp_so = Path(cfg_dict["cpp_so"])
        aot_manifest = Path(cfg_dict["aot_manifest"]) if cfg_dict["aot_manifest"] else None
        s2_plan_path = Path(cfg_dict["s2_plan"]) if cfg_dict["s2_plan"] else None
        tag = str(cfg_dict["tag"])

        dev = f"axera:{rank}"
        torch.axera.set_device(rank)

        rank_cache = _resolve_rank_cache_dir(cache_dir, rank)
        rank_tmp = tmp_dir / f"r{rank}"
        rank_tmp.mkdir(parents=True, exist_ok=True)

        bkw = dict(
            run_mode=ax.RunMode.BRUN,
            enable_cache=True,
            check=ax.Check.NO_CHECK,
            cache_path=str(rank_cache),
            dump_path=str(rank_tmp),
        )
        attn_fn = ax.builder(**bkw)(attention_opt.func)
        attn_fn[4, 4]
        attn_tree_fn = ax.builder(**bkw)(attention_tree_opt.func)
        attn_tree_fn[4, 4]
        moe_fn = ax.builder(**bkw)(moe_opt.func)
        moe_fn[4, 4]
        lmh_fn = ax.builder(**bkw)(dsv41_final_mhc_lm_head_c4.func)
        lmh_fn[4, 4]
        c2f_fn = ax.builder(**bkw)(dsv41_coarse_to_fine_indexer_64k_c4.func)
        c2f_fn[4, 4]
        mtp_attn_fn = ax.builder(**bkw)(dspark_mtp_attn_c4.func)
        mtp_attn_fn[4, 4]
        mtp_moe_fn = ax.builder(**bkw)(moe_opt.func)
        mtp_moe_fn[4, 4]
        mtp_head_fn = ax.builder(**bkw)(dsv41_final_mhc_lm_head_c4.func)
        mtp_head_fn[4, 4]
        main_proj_fn = ax.builder(**bkw)(dspark_main_proj_c4.func)
        main_proj_fn[4, 4]

        aot_count = 0
        if strict_aot:
            allowed = None
            if aot_manifest is not None:
                manifest = AOTManifest.load(aot_manifest)
                aot_count = len(manifest.entries)
                allowed = manifest.allowed_filenames()
            for fn in (attn_fn, attn_tree_fn, moe_fn, lmh_fn, c2f_fn, mtp_attn_fn, mtp_moe_fn, mtp_head_fn, main_proj_fn):
                enforce_strict_aot(fn, allowed_filenames=allowed)

        torch.set_num_threads(max(1, (os.cpu_count() or 8) // max(world, 1)))
        t_load0 = time.perf_counter()
        ckpt = Checkpoint(checkpoint)
        embed_loader = LazySafetensorsEmbedding(checkpoint)
        s2_plan = json.loads(s2_plan_path.read_text()) if (s2_plan_path and n_hot > 0) else None

        # Precompute RoPE tables once for all ratios {0, 1, 2}
        rope_cos_tbl, rope_sin_tbl = precompute_rope_tables(context_len + max_bucket + 64, (0, 1, 2))

        layers_w: list[tuple[int, dict, dict, list[int] | None]] = []
        for li in range(n_layers):
            if precision == "native":
                aw = _to_dev(bind_attn_native(ckpt, li, rank, verify=True), dev)
            else:
                aw = _to_dev(ckpt.bind_layer(li, rank, branch="attention", verify=True), dev)
            hot_ids = None
            if s2_plan is not None:
                hot_ids = s2_plan["layers"][str(li)]["plans"][f"n_hot_{n_hot}"]["hot_expert_ids"]
                mw = _to_dev(
                    bind_moe_native_hot_replicas(ckpt, li, rank=rank, hot_expert_ids=hot_ids),
                    dev,
                )
            elif precision == "native":
                mw = _to_dev(bind_moe_native(ckpt, li, rank=rank), dev)
            else:
                mw = _to_dev(bind_moe_mxfp4(ckpt, li, rank=rank), dev)
            layers_w.append((li, aw, mw, hot_ids))
            if rank == 0:
                print(f"[dsv41 rank0] loaded layer {li + 1}/{n_layers} ({time.perf_counter() - t_load0:.1f}s)", flush=True)

        lm_w = _to_dev(bind_lm_head_tp4(ckpt, rank=rank, tp_size=world, fmt=lm_head_fmt), dev)
        mtp_stages_w: list[tuple[dict, dict]] = []
        mtp_aux: dict[str, Any] = {}
        main_proj_w_dev = None
        main_proj_s_dev = None
        main_norm_dev = None
        mtp_norm_dev = None
        if enable_dspark:
            t_mtp0 = time.perf_counter()
            for s in range(3):
                maw = _to_dev(bind_mtp_attn_native(ckpt, s), dev)
                mmw = _to_dev(bind_mtp_moe_native(ckpt, s, rank=rank), dev)
                mtp_stages_w.append((maw, mmw))
            mtp_aux = bind_mtp_aux_native(ckpt, rank=rank, tp_size=world)
            mtp_norm_dev = mtp_aux["mtp_norm_bf16"].to(dev)
            mp_w_cpu, mp_s_cpu = mtp_aux["main_proj_fp8"]
            main_proj_w_dev = mp_w_cpu.to(dev)
            main_proj_s_dev = mp_s_cpu.to(dev)
            main_norm_dev = mtp_aux["main_norm_bf16"].to(dev)
            if rank == 0:
                print(f"[dsv41 rank0] loaded 3 DSpark MTP stages + NPU main_proj ({time.perf_counter() - t_mtp0:.1f}s)", flush=True)
        torch.axera.synchronize(rank)
        loaded_weights_s = time.perf_counter() - t_load0

        # Allocate shared persistent KV cache pools ONCE across all 40 layers (100% shared across T=8/16/32!)
        layer_specs = [describe_layer(li) for li in range(n_layers)]
        used_ratios = sorted({spec.ratio for spec in layer_specs})
        shared_kv_by_layer: list[dict[str, Any]] = []
        kv_source_bufs: dict[int, tuple[torch.Tensor, ...]] = {}
        for li, spec in enumerate(layer_specs):
            st_cpu = cache_operands(li, context_len, max_bucket)
            kv_entry: dict[str, Any] = {
                "swa": st_cpu["swa"].to(dev),
                "swa_scale": st_cpu["swa_scale"].to(dev),
                "carry": st_cpu["carry"].to(dev) if st_cpu.get("carry") is not None else None,
            }
            if spec.mode in ("full", "publish"):
                m_dev = st_cpu["main"].to(dev)
                ms_dev = st_cpu["main_scale"].to(dev)
                i_dev = st_cpu["index"].to(dev)
                is_dev = st_cpu["index_scale"].to(dev)
                kv_source_bufs[li] = (m_dev, ms_dev, i_dev, is_dev)
                kv_entry["main"] = m_dev
                kv_entry["main_scale"] = ms_dev
                kv_entry["index"] = i_dev
                kv_entry["index_scale"] = is_dev
            elif spec.mode == "reindex":
                src_m, src_ms, src_i, src_is = kv_source_bufs[spec.kv_source]
                kv_entry["main"], kv_entry["main_scale"] = packed_cache_views(src_m, src_ms, 16, native=True)
                kv_entry["index"], kv_entry["index_scale"] = packed_cache_views(src_i, src_is, 32, native=True)
            elif spec.mode == "reuse":
                src_m, src_ms, _, _ = kv_source_bufs[spec.kv_source]
                kv_entry["main"], kv_entry["main_scale"] = packed_cache_views(src_m, src_ms, 16, native=True)
            shared_kv_by_layer.append(kv_entry)

        tap_layers = (37, 38, 39) if n_layers >= 40 else (max(0, n_layers - 3), max(0, n_layers - 2), max(0, n_layers - 1))
        unique_tap_layers = sorted(set(tap_layers))

        META_KEYS = ("positions", "cos", "sin", "slots", "ends", "ccos", "csin", "valid_lengths", "block_counts")
        n_pages = context_len // 64

        def _build_bucket(b_rows: int, slot_id: int, *, tree_mode: bool = False) -> dict[str, Any]:
            res_b = torch.zeros((b_rows, MHC_STREAMS, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
            sc_b = torch.empty_like(res_b)
            l00_b, l00_p, l00_c, l00_pre = init_l00_mhc_state(b_rows, HIDDEN_SIZE)
            npre_a_b = torch.empty((b_rows, MHC_STREAMS), dtype=torch.float32, device=dev)
            npre_m_b = l00_pre.to(dev)
            valid_b = torch.ones((b_rows,), dtype=torch.uint8, device=dev)
            tree_mask_b = torch.tril(torch.ones((b_rows, b_rows), dtype=torch.uint8)).to(dev) if tree_mode else None
            asc_b = {
                "partial": torch.empty((b_rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev),
                "post": torch.empty((b_rows, MHC_STREAMS), dtype=torch.float32, device=dev),
                "comb": torch.empty((b_rows, MHC_STREAMS, MHC_STREAMS), dtype=torch.float32, device=dev),
            }
            msc_b: dict[str, Any] = {
                "partial": torch.empty((b_rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev),
                "post": l00_p.to(dev),
                "comb": l00_c.to(dev),
            }
            if b_rows > 32:
                msc_b["tmp_x"] = torch.empty((b_rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
            ar_recv_b = l00_b.to(dev)
            mv_b = torch.empty((b_rows, 4), dtype=torch.float32, device=dev)
            mi_b = torch.empty((b_rows, 4), dtype=torch.int32, device=dev)

            c2f_q_b = torch.zeros((b_rows, 128), dtype=torch.bfloat16, device=dev) if use_c2f else None
            c2f_ck_b = torch.zeros((n_pages, 128), dtype=torch.bfloat16, device=dev) if use_c2f else None
            c2f_fk_b = torch.zeros((n_pages, 64, 128), dtype=torch.bfloat16, device=dev) if use_c2f else None
            c2f_tp_b = torch.empty((b_rows, 256), dtype=torch.int32, device=dev) if use_c2f else None
            c2f_tt_b = torch.empty((b_rows, 512), dtype=torch.int32, device=dev) if use_c2f else None
            c2f_vp_b = torch.full((b_rows,), n_pages, dtype=torch.int32, device=dev) if use_c2f else None

            # Shared per-ratio device metadata buffers (eliminates 240+ redundant H2D copies/step!)
            meta_dev_by_ratio: dict[int, dict[str, torch.Tensor]] = {}
            cap_by_ratio: dict[int, int | None] = {}
            for r in used_ratios:
                cap_r = kv_capacity_for_layer(context_len, b_rows, r) if r > 0 else None
                cap_by_ratio[r] = cap_r
                init_meta = build_layer_step_metadata_fast(0, b_rows, r, cap_r, rope_cos_tbl, rope_sin_tbl)
                meta_dev_by_ratio[r] = {k: v.to(dev) for k, v in init_meta.items() if v is not None}

            sel_source_b: dict[int, torch.Tensor] = {}
            blk_source_b: dict[int, torch.Tensor] = {}
            scratch_reset_tensors: list[torch.Tensor] = []
            captured_b: list[tuple[Any, tuple[Any, Any], tuple[Any, Any], int, int, int]] = []

            for li, aw, mw, hot_ids in layers_w:
                spec = layer_specs[li]
                st_cpu = cache_operands(li, context_len, b_rows)
                kv_entry = shared_kv_by_layer[li]
                meta_r = meta_dev_by_ratio[spec.ratio]
                st: dict[str, Any] = {}
                for k, v in st_cpu.items():
                    if k in kv_entry:
                        st[k] = kv_entry[k]
                    elif k in META_KEYS:
                        st[k] = meta_r[k] if (v is not None and k in meta_r) else None
                    elif isinstance(v, torch.Tensor):
                        t_d = v.to(dev)
                        st[k] = t_d
                        if k in ("selected", "blocks"):
                            scratch_reset_tensors.append(t_d)
                    else:
                        st[k] = v

                if spec.mode in ("full", "publish"):
                    sel_source_b[li] = st["selected"]
                    if st.get("blocks") is not None:
                        blk_source_b[li] = st["blocks"]
                elif spec.mode == "reindex":
                    st["blocks"] = blk_source_b[spec.kv_source]
                    sel_source_b[li] = st["selected"]
                elif spec.mode == "reuse":
                    st["selected"] = sel_source_b[spec.selection_source]

                lut_b = None
                if hot_ids is not None:
                    lut_b = torch.from_numpy(
                        build_s2_expert_remap_lut(
                            b_rows, 96, rank, hot_ids, replica_world=world, assign_mode="expert", compact_1d=True
                        )
                    ).to(dev)

                use_presel = use_c2f and spec.mode in ("full", "publish", "reindex")
                pre_cap = None
                if use_presel:
                    mid_p, io_p, _ = c2f_fn.compile_and_execute_by_brun(
                        (),
                        dict(
                            q_idx=c2f_q_b,
                            coarse_k=c2f_ck_b,
                            fine_k=c2f_fk_b,
                            top_pages_out=c2f_tp_b,
                            top_tokens_out=st.get("selected", c2f_tt_b),
                            valid_pages=c2f_vp_b,
                        ),
                        execute=False,
                    )
                    pre_cap = (mid_p, io_p)

                if tree_mode:
                    a_kw = {
                        **aw,
                        **st,
                        **asc_b,
                        "residual": res_b,
                        "incoming_pre": npre_m_b,
                        "tree_mask": tree_mask_b,
                        "next_pre": npre_a_b,
                        "prev_branch": ar_recv_b,
                        "prev_post": msc_b["post"],
                        "prev_comb": msc_b["comb"],
                        "residual_out": sc_b,
                        "opt_prefetch_proj": True,
                        "opt_proj_slab": proj_slab,
                    }
                    mid_a, io_a, _ = attn_tree_fn.compile_and_execute_by_brun((), a_kw, execute=False)
                else:
                    a_kw = {
                        **aw,
                        **st,
                        **asc_b,
                        "residual": res_b,
                        "incoming_pre": npre_m_b,
                        "next_pre": npre_a_b,
                        "prev_branch": ar_recv_b,
                        "prev_post": msc_b["post"],
                        "prev_comb": msc_b["comb"],
                        "residual_out": sc_b,
                        "query_start": 0,
                        "target_verify": True,
                        "opt_prefetch_q_all_index": True,
                        "opt_shard_index": True,
                        "opt_share_verify_index": False,
                        "opt_preselected": use_presel,
                        "opt_prefetch_proj": True,
                        "opt_proj_slab": proj_slab,
                    }
                    mid_a, io_a, _ = attn_fn.compile_and_execute_by_brun((), a_kw, execute=False)

                m_kw = {
                    **mw,
                    **msc_b,
                    "residual": sc_b,
                    "incoming_pre": npre_a_b,
                    "valid": valid_b,
                    "next_pre": npre_m_b,
                    "prev_branch": asc_b["partial"],
                    "prev_post": asc_b["post"],
                    "prev_comb": asc_b["comb"],
                    "residual_out": res_b,
                    "rank": rank,
                    "expert_remap_lut": lut_b,
                    "opt_k_prefetch_routed": False,
                    "opt_tiled_mhc": False,
                }
                mid_m, io_m, _ = moe_fn.compile_and_execute_by_brun((), m_kw, execute=False)
                captured_b.append(
                    (pre_cap, (mid_a, io_a), (mid_m, io_m), msc_b["partial"].data_ptr(), ar_recv_b.data_ptr(), b_rows * HIDDEN_SIZE)
                )

            # Prefill-only mega-buckets (b_rows > 32) never emit logits or DSpark taps -> skip LM-Head & main_proj!
            tail_caps: list[tuple[Any, Any]] = []
            tap_dev_b: dict[int, torch.Tensor] = {}
            main_x_dev_b = None
            if b_rows <= 32:
                # Tail 0: Fused-mHC TP4 LM-Head (zero CPU apply_mhc_post round-trip!)
                lmh_kw_b = dict(
                    residual=res_b,
                    incoming_pre=npre_m_b,
                    norm_weight=lm_w["norm_weight"],
                    head_weight=lm_w["head_weight"],
                    head_scale=lm_w["head_scale"],
                    out_logits=None,
                    local_max_val=mv_b,
                    local_argmax=mi_b,
                    vocab_offset=rank * VOCAB_SHARD_SIZE,
                    prev_branch=ar_recv_b,
                    prev_post=msc_b["post"],
                    prev_comb=msc_b["comb"],
                )
                mid_lm, io_lm, _ = lmh_fn.compile_and_execute_by_brun((), lmh_kw_b, execute=False)
                tail_caps = [(mid_lm, io_lm)]

                # Tail 1: NPU DSpark 3-layer tap mean-pool + MXFP8 main_proj + RMSNorm (on-chip D2D taps!)
                if enable_dspark:
                    for tl in unique_tap_layers:
                        tap_dev_b[tl] = torch.zeros((b_rows, MHC_STREAMS, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
                    main_x_dev_b = torch.empty((b_rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
                    mp_kw = dict(
                        tap0=tap_dev_b[tap_layers[0]],
                        tap1=tap_dev_b[tap_layers[1]],
                        tap2=tap_dev_b[tap_layers[2]],
                        w_proj=main_proj_w_dev,
                        s_proj=main_proj_s_dev,
                        norm_w=main_norm_dev,
                        out_main_x=main_x_dev_b,
                    )
                    mid_mp, io_mp, _ = main_proj_fn.compile_and_execute_by_brun((), mp_kw, execute=False)
                    tail_caps.append((mid_mp, io_mp))

            return {
                "rows": b_rows,
                "slot": slot_id,
                "res": res_b,
                "sc": sc_b,
                "l00_pre": l00_pre,
                "l00_comb": l00_c,
                "npre_a": npre_a_b,
                "npre_m": npre_m_b,
                "valid": valid_b,
                "tree_mask": tree_mask_b,
                "asc": asc_b,
                "msc": msc_b,
                "ar_recv": ar_recv_b,
                "mv": mv_b,
                "mi": mi_b,
                "c2f_vp": c2f_vp_b,
                "meta_dev": meta_dev_by_ratio,
                "cap_by_ratio": cap_by_ratio,
                "scratch_reset": scratch_reset_tensors,
                "captured": captured_b,
                "tails": tail_caps,
                "tap_dev": tap_dev_b,
                "main_x_dev": main_x_dev_b,
            }

        # Map up to 3 main buckets to C++ slots (0, 2, 3); slot 1 = DSpark MTP; slot 4 = optional T=16 Tree Verify!
        MAIN_SLOTS = (0, 2, 3, 5, 6, 7)
        buckets: dict[int, dict[str, Any]] = {}
        for idx_b, b_rows in enumerate(active_buckets):
            buckets[b_rows] = _build_bucket(b_rows, MAIN_SLOTS[idx_b])
        tree_bucket: dict[str, Any] | None = _build_bucket(16, 4, tree_mode=True) if enable_tree_spec else None

        # DSpark MTP persistent buffers & AOT capture (slot 1, with fused-mHC MTP Head tail!)
        mtp_captured: list[tuple[tuple[Any, Any], tuple[Any, Any], int, int, int]] = []
        mtp_head_cap: tuple[Any, Any] | None = None
        mtp_win_kv_cpu: list[torch.Tensor] = []
        mtp_win_val_cpu: list[torch.Tensor] = []
        mtp_win_kv_dev: list[torch.Tensor] = []
        mtp_win_val_dev: list[torch.Tensor] = []
        out_drafts_i32 = torch.empty((DSPARK_BLOCK_SIZE,), dtype=torch.int32)
        if enable_dspark:
            mtp_res = torch.zeros((DSPARK_MTP_ROWS, MHC_STREAMS, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)
            mtp_sc = torch.empty_like(mtp_res)
            mtp_l00_b, mtp_l00_p, mtp_l00_c, mtp_l00_pre = init_l00_mhc_state(DSPARK_MTP_ROWS, HIDDEN_SIZE)
            mtp_npre_a = torch.empty((DSPARK_MTP_ROWS, MHC_STREAMS), dtype=torch.float32, device=dev)
            mtp_npre_m = mtp_l00_pre.to(dev)
            mtp_valid = torch.tensor(
                [1 if i < DSPARK_BLOCK_SIZE else 0 for i in range(DSPARK_MTP_ROWS)],
                dtype=torch.uint8,
                device=dev,
            )
            mtp_cos = torch.ones((DSPARK_MTP_ROWS, 32), dtype=torch.float32, device=dev)
            mtp_sin = torch.zeros((DSPARK_MTP_ROWS, 32), dtype=torch.float32, device=dev)
            mtp_asc = {
                "partial": torch.empty((DSPARK_MTP_ROWS, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev),
                "post": torch.empty((DSPARK_MTP_ROWS, MHC_STREAMS), dtype=torch.float32, device=dev),
                "comb": torch.empty((DSPARK_MTP_ROWS, MHC_STREAMS, MHC_STREAMS), dtype=torch.float32, device=dev),
            }
            mtp_msc = {
                "partial": torch.empty((DSPARK_MTP_ROWS, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev),
                "post": mtp_l00_p.to(dev),
                "comb": mtp_l00_c.to(dev),
            }
            mtp_ar_recv = mtp_l00_b.to(dev)
            mtp_logits_out = torch.empty((DSPARK_MTP_ROWS, VOCAB_SHARD_SIZE), dtype=torch.bfloat16, device=dev)
            for s in range(3):
                wk_c = torch.zeros((128, 512), dtype=torch.bfloat16)
                wv_c = torch.zeros((128,), dtype=torch.uint8)
                wk_d = wk_c.to(dev)
                wv_d = wv_c.to(dev)
                mtp_win_kv_cpu.append(wk_c)
                mtp_win_val_cpu.append(wv_c)
                mtp_win_kv_dev.append(wk_d)
                mtp_win_val_dev.append(wv_d)
                maw, mmw = mtp_stages_w[s]
                ma_kw = {
                    **maw,
                    "residual": mtp_res,
                    "incoming_pre": mtp_npre_m,
                    "cos": mtp_cos,
                    "sin": mtp_sin,
                    "window_kv": wk_d,
                    "window_valid": wv_d,
                    **mtp_asc,
                    "next_pre": mtp_npre_a,
                    "prev_branch": mtp_ar_recv,
                    "prev_post": mtp_msc["post"],
                    "prev_comb": mtp_msc["comb"],
                    "residual_out": mtp_sc,
                }
                mid_ma, io_ma, _ = mtp_attn_fn.compile_and_execute_by_brun((), ma_kw, execute=False)
                mm_kw = {
                    **mmw,
                    **mtp_msc,
                    "residual": mtp_sc,
                    "incoming_pre": mtp_npre_a,
                    "valid": mtp_valid,
                    "next_pre": mtp_npre_m,
                    "prev_branch": mtp_asc["partial"],
                    "prev_post": mtp_asc["post"],
                    "prev_comb": mtp_asc["comb"],
                    "residual_out": mtp_res,
                    "rank": rank,
                    "top_k": 3,
                    "expert_remap_lut": None,
                    "opt_k_prefetch_routed": False,
                    "opt_tiled_mhc": False,
                }
                mid_mm, io_mm, _ = mtp_moe_fn.compile_and_execute_by_brun((), mm_kw, execute=False)
                mtp_captured.append(
                    ((mid_ma, io_ma), (mid_mm, io_mm), mtp_msc["partial"].data_ptr(), mtp_ar_recv.data_ptr(), DSPARK_MTP_ROWS * HIDDEN_SIZE)
                )
            mtp_head_kw = dict(
                residual=mtp_res,
                incoming_pre=mtp_npre_m,
                norm_weight=mtp_norm_dev,
                head_weight=lm_w["head_weight"],
                head_scale=lm_w["head_scale"],
                out_logits=mtp_logits_out,
                local_max_val=None,
                local_argmax=None,
                vocab_offset=rank * VOCAB_SHARD_SIZE,
                prev_branch=mtp_ar_recv,
                prev_post=mtp_msc["post"],
                prev_comb=mtp_msc["comb"],
            )
            mid_mh, io_mh, _ = mtp_head_fn.compile_and_execute_by_brun((), mtp_head_kw, execute=False)
            mtp_head_cap = (mid_mh, io_mh)

        # Mandatory 4-rank barrier AFTER AOT capture and BEFORE AXCCL init
        _barrier_file(tmp_dir / "barriers", f"pre_init_{tag}", rank, world)

        _, rt = _load_axcl()
        lib = _load_cpp_lib(cpp_so)
        lib.dsv41_cpp_alloc_slot_layers.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.dsv41_cpp_alloc_slot_layers.restype = ctypes.c_int
        lib.dsv41_cpp_register_tap.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        lib.dsv41_cpp_register_tap.restype = ctypes.c_int
        lib.dsv41_cpp_markov_draft.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        lib.dsv41_cpp_markov_draft.restype = ctypes.c_int
        has_tree_markov = hasattr(lib, "dsv41_cpp_markov_draft_tree")
        if has_tree_markov:
            lib.dsv41_cpp_markov_draft_tree.argtypes = [
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            lib.dsv41_cpp_markov_draft_tree.restype = ctypes.c_int
        has_last_ms = hasattr(lib, "dsv41_cpp_get_last_run_ms")
        if has_last_ms:
            lib.dsv41_cpp_get_last_run_ms.argtypes = []
            lib.dsv41_cpp_get_last_run_ms.restype = ctypes.c_double
        has_run_ex = hasattr(lib, "dsv41_cpp_run_serial_c1_ex")
        if has_run_ex:
            lib.dsv41_cpp_run_serial_c1_ex.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.dsv41_cpp_run_serial_c1_ex.restype = ctypes.c_int
        out_tree_toks_i32 = torch.empty((16,), dtype=torch.int32)
        out_tree_parents_i32 = torch.empty((16,), dtype=torch.int32)
        out_tree_depths_i32 = torch.empty((16,), dtype=torch.int32)
        out_margins_f32 = torch.empty((DSPARK_BLOCK_SIZE,), dtype=torch.float32)
        out_num_nodes_i32 = torch.zeros((1,), dtype=torch.int32)

        root_file = str(tmp_dir / f"axccl_root_{tag}.bin").encode("utf-8")
        cur_stream = int(torch.accelerator.current_stream(rank).native_handle)
        rc = lib.dsv41_cpp_init(rank, world, root_file, 0, cur_stream)
        if rc != 0:
            raise RuntimeError(f"dsv41_cpp_init failed on rank {rank}: rc={rc}")

        all_main_buckets = list(buckets.values()) + ([tree_bucket] if tree_bucket is not None else [])
        for bk in all_main_buckets:
            sid = bk["slot"]
            if lib.dsv41_cpp_alloc_slot_layers(sid, n_layers) != 0:
                raise RuntimeError(f"dsv41_cpp_alloc_slot_layers({sid}) failed on rank {rank}")
            for li, (pre_cap, (mid_a, io_a), (mid_m, io_m), send_p, recv_p, cnt) in enumerate(bk["captured"]):
                if pre_cap is not None:
                    _register_captured_kernel(lib, rt, sid, li, 2, pre_cap[0], pre_cap[1])
                _register_captured_kernel(lib, rt, sid, li, 0, mid_a, io_a)
                _register_captured_kernel(lib, rt, sid, li, 1, mid_m, io_m)
                if lib.dsv41_cpp_register_ar(sid, li, int(send_p), int(recv_p), int(cnt)) != 0:
                    raise RuntimeError(f"dsv41_cpp_register_ar(slot={sid}) failed on rank {rank} layer {li}")
                if enable_dspark and li in bk["tap_dev"]:
                    tbuf = bk["tap_dev"][li]
                    nbytes = int(tbuf.numel() * tbuf.element_size())
                    if lib.dsv41_cpp_register_tap(sid, li, int(bk["sc"].data_ptr()), int(tbuf.data_ptr()), nbytes, 1) != 0:
                        raise RuntimeError(f"dsv41_cpp_register_tap(slot={sid}) failed on rank {rank} layer {li}")
            for mid_t, io_t in bk["tails"]:
                _register_captured_kernel(lib, rt, sid, 0, 3, mid_t, io_t)

        if enable_dspark:
            if lib.dsv41_cpp_alloc_slot_layers(1, 3) != 0:
                raise RuntimeError(f"dsv41_cpp_alloc_slot_layers(1) failed on rank {rank}")
            for s, ((mid_ma, io_ma), (mid_mm, io_mm), send_p, recv_p, cnt) in enumerate(mtp_captured):
                _register_captured_kernel(lib, rt, 1, s, 0, mid_ma, io_ma)
                _register_captured_kernel(lib, rt, 1, s, 1, mid_mm, io_mm)
                if lib.dsv41_cpp_register_ar(1, s, int(send_p), int(recv_p), int(cnt)) != 0:
                    raise RuntimeError(f"dsv41_cpp_register_ar(slot=1) failed on rank {rank} stage {s}")
            assert mtp_head_cap is not None
            _register_captured_kernel(lib, rt, 1, 0, 3, mtp_head_cap[0], mtp_head_cap[1])

        ready_queue.put(
            {
                "rank": rank,
                "ok": True,
                "loaded_weights_s": round(loaded_weights_s, 3),
                "aot_models": aot_count,
            }
        )

        last_bk: dict[str, Any] = buckets[max_bucket]
        # Serve commands until SHUTDOWN
        while True:
            msg = cmd_conn.recv()
            op = msg[0]
            if op == "SHUTDOWN":
                cmd_conn.send({"ok": True})
                break
            if op == "RESET":
                for kv_entry in shared_kv_by_layer:
                    kv_entry["swa"].zero_()
                    kv_entry["swa_scale"].fill_(127)
                    if kv_entry.get("carry") is not None:
                        kv_entry["carry"].zero_()
                for bk in all_main_buckets:
                    for t_s in bk["scratch_reset"]:
                        t_s.fill_(-1)
                if enable_dspark:
                    for s in range(3):
                        mtp_win_kv_cpu[s].zero_()
                        mtp_win_val_cpu[s].zero_()
                        mtp_win_kv_dev[s].zero_()
                        mtp_win_val_dev[s].zero_()
                torch.axera.synchronize(rank)
                cmd_conn.send({"ok": True})
                continue
            if op == "PARTIAL_RESET":
                _, inv_lo, inv_hi = msg
                for kv_entry in shared_kv_by_layer:
                    if kv_entry.get("carry") is not None:
                        kv_entry["carry"].zero_()
                for bk in all_main_buckets:
                    for t_s in bk["scratch_reset"]:
                        t_s.fill_(-1)
                if enable_dspark:
                    lo = int(inv_lo)
                    hi = int(inv_hi)
                    if hi - lo >= DSPARK_WINDOW_SIZE:
                        for s in range(3):
                            mtp_win_val_cpu[s].zero_()
                            mtp_win_val_dev[s].zero_()
                    elif hi > lo:
                        for s in range(3):
                            for pos in range(lo, hi):
                                mtp_win_val_cpu[s][pos % DSPARK_WINDOW_SIZE] = 0
                            mtp_win_val_dev[s].copy_(mtp_win_val_cpu[s])
                torch.axera.synchronize(rank)
                cmd_conn.send({"ok": True})
                continue
            if op == "COMMIT_AND_DRAFT":
                row_start, accept_count, accept_start_pos, anchor_token, anchor_pos, do_draft = msg[1:7]
                accept_rows = msg[7] if len(msg) > 7 else None
                max_tree_nodes = msg[8] if len(msg) > 8 else DSPARK_BLOCK_SIZE
                if not enable_dspark:
                    cmd_conn.send({"ok": True})
                    continue
                if accept_rows is not None and len(accept_rows) > 0:
                    idx_t = torch.tensor(accept_rows, dtype=torch.long)
                    main_x = last_bk["main_x_dev"].cpu()[idx_t].float()
                    for s in range(3):
                        update_dspark_window_kv_cpu(
                            main_x,
                            mtp_aux["stage_wkv_cpu"][s],
                            mtp_aux["stage_kvn_cpu"][s],
                            mtp_win_kv_cpu[s],
                            mtp_win_val_cpu[s],
                            int(accept_start_pos),
                        )
                        mtp_win_kv_dev[s].copy_(mtp_win_kv_cpu[s])
                        mtp_win_val_dev[s].copy_(mtp_win_val_cpu[s])
                elif accept_count > 0:
                    # main_x was already computed on NPU by Tail 1 (dspark_main_proj_c4); copy tiny [T, 5120] BF16 D2H
                    main_x = last_bk["main_x_dev"].cpu()[row_start : row_start + accept_count].float()
                    for s in range(3):
                        update_dspark_window_kv_cpu(
                            main_x,
                            mtp_aux["stage_wkv_cpu"][s],
                            mtp_aux["stage_kvn_cpu"][s],
                            mtp_win_kv_cpu[s],
                            mtp_win_val_cpu[s],
                            int(accept_start_pos),
                        )
                        mtp_win_kv_dev[s].copy_(mtp_win_kv_cpu[s])
                        mtp_win_val_dev[s].copy_(mtp_win_val_cpu[s])
                if not do_draft:
                    cmd_conn.send({"ok": True})
                    continue
                t_d0 = time.perf_counter()
                draft_ids = [int(anchor_token)] + [DSPARK_NOISE_TOKEN_ID] * (DSPARK_MTP_ROWS - 1)
                mtp_res.copy_(embed_loader.lookup(draft_ids).unsqueeze(1).repeat(1, MHC_STREAMS, 1))
                mtp_npre_m.copy_(mtp_l00_pre)
                mtp_ar_recv.zero_()
                mtp_msc["post"].zero_()
                mtp_msc["comb"].copy_(mtp_l00_c)
                a_pos = int(anchor_pos)
                mtp_cos.copy_(rope_cos_tbl[0][a_pos : a_pos + DSPARK_MTP_ROWS])
                mtp_sin.copy_(rope_sin_tbl[0][a_pos : a_pos + DSPARK_MTP_ROWS])
                # Single C++ call runs mtp.0/1/2 + fused-mHC mtp_head!
                torch.axera.synchronize(rank)
                rc_m = lib.dsv41_cpp_run_serial_c1(1)
                if rc_m != 0:
                    raise RuntimeError(f"dsv41_cpp_run_serial_c1(slot=1) failed on rank {rank}: rc={rc_m}")
                mtp_npu_ms = float(lib.dsv41_cpp_get_last_run_ms()) if has_last_ms else 0.0
                m_emb_tbl = mtp_aux["markov_embed_f32"]
                m_head_w = mtp_aux["markov_head_shard_f32"]
                want_tree = int(max_tree_nodes) > DSPARK_BLOCK_SIZE and has_tree_markov
                if want_tree or has_tree_markov:
                    n_req = int(max_tree_nodes) if want_tree else DSPARK_BLOCK_SIZE
                    rc_mk = lib.dsv41_cpp_markov_draft_tree(
                        int(mtp_logits_out.data_ptr()),
                        int(m_emb_tbl.data_ptr()),
                        int(m_head_w.data_ptr()),
                        VOCAB_SHARD_SIZE,
                        int(m_emb_tbl.shape[1]),
                        rank * VOCAB_SHARD_SIZE,
                        int(anchor_token),
                        DSPARK_BLOCK_SIZE,
                        n_req,
                        int(out_tree_toks_i32.data_ptr()),
                        int(out_tree_parents_i32.data_ptr()),
                        int(out_tree_depths_i32.data_ptr()),
                        int(out_margins_f32.data_ptr()),
                        int(out_num_nodes_i32.data_ptr()),
                    )
                    if rc_mk != 0:
                        raise RuntimeError(f"dsv41_cpp_markov_draft_tree failed on rank {rank}: rc={rc_mk}")
                    if rank == 0:
                        n_out = int(out_num_nodes_i32[0].item())
                        t_toks = out_tree_toks_i32[:n_out].tolist()
                        main_drafts = t_toks[:DSPARK_BLOCK_SIZE]
                        conf_probs: list[float] = []
                        conf_w = mtp_aux.get("conf_proj_fp32")
                        if conf_w is not None and enable_tree_spec:
                            prev_seq = [int(anchor_token)] + main_drafts[: DSPARK_BLOCK_SIZE - 1]
                            conf_probs = compute_dspark_confidence_scores(
                                mtp_res[:DSPARK_BLOCK_SIZE].cpu(),
                                mtp_ar_recv[:DSPARK_BLOCK_SIZE].cpu(),
                                mtp_msc["post"][:DSPARK_BLOCK_SIZE].cpu(),
                                mtp_msc["comb"][:DSPARK_BLOCK_SIZE].cpu(),
                                mtp_npre_m[:DSPARK_BLOCK_SIZE].cpu(),
                                m_emb_tbl,
                                conf_w,
                                prev_seq,
                            )
                        cmd_conn.send(
                            {
                                "ok": True,
                                "drafts": main_drafts,
                                "tree_tokens": t_toks,
                                "tree_parents": out_tree_parents_i32[:n_out].tolist(),
                                "tree_depths": out_tree_depths_i32[:n_out].tolist(),
                                "margins": [round(float(x), 3) for x in out_margins_f32[:DSPARK_BLOCK_SIZE].tolist()],
                                "conf_probs": conf_probs,
                                "draft_ms": round((time.perf_counter() - t_d0) * 1000.0, 2),
                                "mtp_npu_ms": round(mtp_npu_ms, 2),
                            }
                        )
                    else:
                        cmd_conn.send({"ok": True})
                    continue

                rc_mk = lib.dsv41_cpp_markov_draft(
                    int(mtp_logits_out.data_ptr()),
                    int(m_emb_tbl.data_ptr()),
                    int(m_head_w.data_ptr()),
                    VOCAB_SHARD_SIZE,
                    int(m_emb_tbl.shape[1]),
                    rank * VOCAB_SHARD_SIZE,
                    int(anchor_token),
                    DSPARK_BLOCK_SIZE,
                    int(out_drafts_i32.data_ptr()),
                )
                if rc_mk != 0:
                    raise RuntimeError(f"dsv41_cpp_markov_draft failed on rank {rank}: rc={rc_mk}")
                if rank == 0:
                    cmd_conn.send(
                        {
                            "ok": True,
                            "drafts": out_drafts_i32.tolist(),
                            "draft_ms": round((time.perf_counter() - t_d0) * 1000.0, 2),
                            "mtp_npu_ms": round(mtp_npu_ms, 2),
                        }
                    )
                else:
                    cmd_conn.send({"ok": True})
                continue
            if op == "STEP_TREE":
                _, token_ids, prefix, logical_positions, tree_mask_list, valid_count, main_linear_len = msg
                assert tree_bucket is not None
                bk = tree_bucket
                last_bk = bk
                b_rows = bk["rows"]

                h_init = embed_loader.lookup(token_ids)
                bk["res"].copy_(h_init.unsqueeze(1).repeat(1, MHC_STREAMS, 1))
                bk["npre_m"].copy_(bk["l00_pre"])
                bk["ar_recv"].zero_()
                bk["msc"]["post"].zero_()
                bk["msc"]["comb"].copy_(bk["l00_comb"])
                bk["valid"].copy_(build_valid_mask(b_rows, valid_count))
                bk["tree_mask"].copy_(torch.tensor(tree_mask_list, dtype=torch.uint8))

                for r in used_ratios:
                    meta = build_tree_layer_step_metadata_fast(
                        prefix, logical_positions, int(main_linear_len), r, bk["cap_by_ratio"][r], rope_cos_tbl, rope_sin_tbl
                    )
                    m_dev = bk["meta_dev"][r]
                    for k, dev_t in m_dev.items():
                        src_t = meta.get(k)
                        if src_t is not None:
                            dev_t.copy_(src_t)

                torch.axera.synchronize(rank)
                rc = lib.dsv41_cpp_run_serial_c1(bk["slot"])
                if rc != 0:
                    raise RuntimeError(f"dsv41_cpp_run_serial_c1(slot={bk['slot']}) failed on rank {rank}: rc={rc}")
                cmd_conn.send(
                    {
                        "ok": True,
                        "local_max_val": bk["mv"].cpu().numpy(),
                        "local_argmax": bk["mi"].cpu().numpy(),
                        "step_ms": round(float(lib.dsv41_cpp_get_last_run_ms()), 2) if has_last_ms else 0.0,
                    }
                )
                continue
            if op == "STEP":
                _, token_ids, prefix, valid_count, bucket_rows = msg[:5]
                tail_mask = int(msg[5]) if len(msg) > 5 else 3
                b_rows = int(bucket_rows) if int(bucket_rows) in buckets else max_bucket
                bk = buckets[b_rows]
                last_bk = bk

                h_init = embed_loader.lookup(token_ids)
                bk["res"].copy_(h_init.unsqueeze(1).repeat(1, MHC_STREAMS, 1))
                bk["npre_m"].copy_(bk["l00_pre"])
                bk["ar_recv"].zero_()
                bk["msc"]["post"].zero_()
                bk["msc"]["comb"].copy_(bk["l00_comb"])
                bk["valid"].copy_(build_valid_mask(b_rows, valid_count))

                # Update ONLY shared per-ratio device metadata (3 ratio groups -> ~19 H2D copies instead of 260!)
                for r in used_ratios:
                    meta = build_layer_step_metadata_fast(
                        prefix, b_rows, r, bk["cap_by_ratio"][r], rope_cos_tbl, rope_sin_tbl
                    )
                    m_dev = bk["meta_dev"][r]
                    for k, dev_t in m_dev.items():
                        src_t = meta.get(k)
                        if src_t is not None:
                            dev_t.copy_(src_t)
                if use_c2f and bk["c2f_vp"] is not None:
                    n_valid_pages = max(1, (prefix + b_rows + 63) // 64)
                    bk["c2f_vp"].fill_(min(n_valid_pages, n_pages))

                # Single C++ call runs all 40 layers + selective tails (skip LM-Head/Tap on intermediate prefill chunks!)
                torch.axera.synchronize(rank)
                if has_run_ex:
                    rc = lib.dsv41_cpp_run_serial_c1_ex(bk["slot"], tail_mask)
                else:
                    rc = lib.dsv41_cpp_run_serial_c1(bk["slot"])
                if rc != 0:
                    raise RuntimeError(f"dsv41_cpp_run_serial_c1(slot={bk['slot']}, tail_mask={tail_mask}) failed on rank {rank}: rc={rc}")

                need_lmh = (tail_mask & 1) != 0
                cmd_conn.send(
                    {
                        "ok": True,
                        "local_max_val": bk["mv"].cpu().numpy() if need_lmh else None,
                        "local_argmax": bk["mi"].cpu().numpy() if need_lmh else None,
                        "step_ms": round(float(lib.dsv41_cpp_get_last_run_ms()), 2) if has_last_ms else 0.0,
                    }
                )
                continue
            raise ValueError(f"Unknown worker command: {op}")

    except BaseException as exc:  # noqa: BLE001
        err_payload = {"rank": rank, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            ready_queue.put(err_payload)
        except Exception:
            pass
        try:
            cmd_conn.send(err_payload)
        except Exception:
            pass
    finally:
        if lib is not None:
            try:
                lib.dsv41_cpp_finalize()
            except Exception:
                pass
        try:
            cmd_conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Engine Base, Real 4-Chip Coordinator, and CPU Mock Backend
# ---------------------------------------------------------------------------


class DSV41EngineBase:
    """Common autoregressive generation interface implemented by real and mock engines."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.start_time = time.monotonic()
        self.loaded_weights_s: float = 0.0
        self.aot_models: int = 0
        self.ready: bool = False
        self.dspark_verify_steps: int = 0
        self.dspark_emitted_tokens: int = 0
        self.ngram_hits: int = 0
        self.ngram_emitted_tokens: int = 0
        self.tree_steps: int = 0
        self.tree_branch_wins: int = 0
        self.tree_extra_accepted_tokens: int = 0
        self.conf_sum: float = 0.0
        self.conf_samples: int = 0
        self.verify_ms_sum: float = 0.0
        self.verify_ms_cnt: int = 0
        self.draft_ms_sum: float = 0.0
        self.draft_ms_cnt: int = 0
        self.mtp_npu_ms_sum: float = 0.0
        self._prefix_cache = PrefixKVCacheState()
        self._ngram = NgramPromptLookupDrafter()
        self.tokenizer = TokenizerAdapter(config.checkpoint)

    @property
    def spec_boost_stats(self) -> dict[str, Any]:
        return {
            "ngram_enabled": bool(self.config.enable_ngram_draft),
            "ngram_hits": self.ngram_hits,
            "ngram_emitted_tokens": self.ngram_emitted_tokens,
            "tree_enabled": bool(self.config.enable_tree_spec),
            "tree_steps": self.tree_steps,
            "tree_branch_wins": self.tree_branch_wins,
            "tree_extra_accepted_tokens": self.tree_extra_accepted_tokens,
            "conf_prune_enabled": bool(self.config.enable_conf_prune),
            "conf_avg_score": round(self.conf_sum / self.conf_samples, 4) if self.conf_samples > 0 else 0.0,
            "avg_verify_ms": round(self.verify_ms_sum / self.verify_ms_cnt, 2) if self.verify_ms_cnt > 0 else 0.0,
            "avg_draft_ms": round(self.draft_ms_sum / self.draft_ms_cnt, 2) if self.draft_ms_cnt > 0 else 0.0,
            "avg_mtp_npu_ms": round(self.mtp_npu_ms_sum / self.draft_ms_cnt, 2) if self.draft_ms_cnt > 0 else 0.0,
            "lm_head_fmt": self.config.lm_head_fmt,
        }

    @property
    def dspark_avg_accept_len(self) -> float:
        if self.dspark_verify_steps <= 0:
            return 0.0
        return round(self.dspark_emitted_tokens / self.dspark_verify_steps, 2)

    @property
    def prefix_cache_stats(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.config.prefix_cache),
            "hits": self._prefix_cache.hits,
            "misses": self._prefix_cache.misses,
            "reused_tokens": self._prefix_cache.reused_tokens_total,
            "cached_len": len(self._prefix_cache.cached_tokens),
        }

    def health_info(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.ready else "starting",
            "model": self.config.model_id,
            "world_size": self.config.world_size,
            "rows": self.config.rows,
            "buckets": list(self.config.buckets),
            "dspark": bool(self.config.enable_dspark and self.config.rows >= 8),
            "dspark_avg_accept_len": self.dspark_avg_accept_len,
            "prefix_cache": bool(self.config.prefix_cache),
            "ngram_draft": bool(self.config.enable_ngram_draft),
            "tree_spec": bool(self.config.enable_tree_spec),
            "conf_prune": bool(self.config.enable_conf_prune),
            "lm_head_fmt": self.config.lm_head_fmt,
            "strict_aot": self.config.strict_aot,
            "aot_models": self.aot_models,
            "uptime_s": round(time.monotonic() - self.start_time, 2),
            "ready": self.ready,
        }

    def stream_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        stop: Sequence[str] | None = None,
    ) -> Iterator[GenerationChunk]:
        raise NotImplementedError

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        stop: Sequence[str] | None = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        prompt_tokens = 0
        token_ids: list[int] = []
        pieces: list[str] = []
        finish_reason = "length"
        first_token_t: float | None = None

        for chunk in self.stream_generate(
            prompt, max_new_tokens=max_new_tokens, temperature=temperature, stop=stop
        ):
            prompt_tokens = chunk.prompt_tokens
            if chunk.token_id >= 0:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                token_ids.append(chunk.token_id)
                pieces.append(chunk.text)
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason

        t_end = time.perf_counter()
        prefill_s = (first_token_t - t0) if first_token_t is not None else (t_end - t0)
        decode_s = (t_end - first_token_t) if first_token_t is not None else 0.0
        return GenerationResult(
            prompt_tokens=prompt_tokens,
            completion_tokens=len(token_ids),
            token_ids=token_ids,
            text="".join(pieces),
            finish_reason=finish_reason,
            prefill_s=round(prefill_s, 4),
            decode_s=round(decode_s, 4),
            total_s=round(t_end - t0, 4),
        )

    def shutdown(self) -> None:
        self.ready = False


class DSV41FourChipEngine(DSV41EngineBase):
    """Real 4-chip AX8860 Strict-AOT Persistent-KV SPMD inference engine."""

    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        if config.checkpoint is None or not config.checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {config.checkpoint}")
        if config.cache_dir is None or not config.cache_dir.is_dir():
            raise FileNotFoundError(f"AOT cache directory not found: {config.cache_dir}")
        if config.strict_aot and config.aot_manifest is not None:
            manifest = AOTManifest.load(config.aot_manifest)
            self.aot_models = len(manifest.entries)

        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if config.tmp_dir is None:
            self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="dsv41_spmd_")
            self._tmp_dir = Path(self._temp_dir_obj.name)
        else:
            self._tmp_dir = config.tmp_dir
            self._tmp_dir.mkdir(parents=True, exist_ok=True)

        self._schedule = MultiStepKVSchedule(rows=config.rows, buckets=config.buckets, context_len=config.context_len)
        self._procs: list[mp.Process] = []
        self._conns: list[Any] = []
        self._closed = False
        self._start_workers()

    def _start_workers(self) -> None:
        ctx = mp.get_context("spawn")
        ready_q = ctx.Queue()
        cfg_dict = {
            "world_size": self.config.world_size,
            "n_layers": self.config.n_layers,
            "rows": self.config.rows,
            "buckets": list(self.config.buckets),
            "context_len": self.config.context_len,
            "precision": self.config.precision,
            "n_hot": self.config.n_hot,
            "proj_slab": self.config.proj_slab,
            "strict_aot": self.config.strict_aot,
            "use_c2f": self.config.use_c2f,
            "enable_dspark": self.config.enable_dspark,
            "enable_tree_spec": self.config.enable_tree_spec,
            "lm_head_fmt": self.config.lm_head_fmt,
            "checkpoint": str(self.config.checkpoint),
            "cache_dir": str(self.config.cache_dir),
            "tmp_dir": str(self._tmp_dir),
            "cpp_so": str(self.config.cpp_so),
            "aot_manifest": str(self.config.aot_manifest) if self.config.aot_manifest else None,
            "s2_plan": str(self.config.s2_plan) if self.config.s2_plan else None,
            "tag": f"{self.config.tag}_{os.getpid()}",
        }

        for r in range(self.config.world_size):
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_spmd_rank_worker,
                args=(r, cfg_dict, child_conn, ready_q),
                name=f"dsv41_rank_{r}",
            )
            proc.start()
            child_conn.close()
            self._procs.append(proc)
            self._conns.append(parent_conn)

        load_times: list[float] = []
        for _ in range(self.config.world_size):
            msg = ready_q.get(timeout=900.0)
            if not msg.get("ok"):
                self.shutdown()
                raise RuntimeError(f"Worker rank {msg.get('rank')} failed startup: {msg.get('error')}")
            load_times.append(float(msg.get("loaded_weights_s", 0.0)))
            if msg.get("aot_models", 0) > self.aot_models:
                self.aot_models = int(msg["aot_models"])

        self.loaded_weights_s = round(max(load_times) if load_times else 0.0, 3)
        self.ready = True

    def _broadcast_reset(self) -> None:
        for conn in self._conns:
            conn.send(("RESET",))
        for r, conn in enumerate(self._conns):
            reply = conn.recv()
            if not reply.get("ok"):
                raise RuntimeError(f"Rank {r} RESET failed: {reply.get('error')}")

    def _broadcast_partial_reset(self, inv_lo: int, inv_hi: int) -> None:
        for conn in self._conns:
            conn.send(("PARTIAL_RESET", int(inv_lo), int(inv_hi)))
        for r, conn in enumerate(self._conns):
            reply = conn.recv()
            if not reply.get("ok"):
                raise RuntimeError(f"Rank {r} PARTIAL_RESET failed: {reply.get('error')}")

    def _run_step(
        self,
        token_ids: list[int],
        prefix: int,
        valid_count: int,
        *,
        bucket_rows: int | None = None,
        tail_mask: int = 3,
        record_decode_ms: bool = True,
    ) -> torch.Tensor | None:
        b_rows = self._schedule.rows if bucket_rows is None else int(bucket_rows)
        tmask = int(tail_mask)
        payload = (
            ("STEP", token_ids, int(prefix), int(valid_count), b_rows)
            if tmask == 3
            else ("STEP", token_ids, int(prefix), int(valid_count), b_rows, tmask)
        )
        for conn in self._conns:
            conn.send(payload)
        need_lmh = (tmask & 1) != 0
        vals: list[torch.Tensor] = []
        ids: list[torch.Tensor] = []
        step_ms_r0 = 0.0
        for r, conn in enumerate(self._conns):
            reply = conn.recv()
            if not reply.get("ok"):
                raise RuntimeError(f"Rank {r} STEP failed: {reply.get('error')}")
            if need_lmh:
                vals.append(torch.from_numpy(reply["local_max_val"]))
                ids.append(torch.from_numpy(reply["local_argmax"]))
            if r == 0:
                step_ms_r0 = float(reply.get("step_ms", 0.0))
        if record_decode_ms and step_ms_r0 > 0.0:
            self.verify_ms_sum += step_ms_r0
            self.verify_ms_cnt += 1
        return reduce_tp4_argmax(vals, ids) if need_lmh else None

    def _run_tree_step(self, tplan: TreeVerifyPlan) -> torch.Tensor:
        for conn in self._conns:
            conn.send(
                (
                    "STEP_TREE",
                    tplan.token_ids,
                    int(tplan.prefix),
                    tplan.logical_positions,
                    tplan.tree_mask,
                    int(tplan.valid_count),
                    int(tplan.main_linear_len),
                )
            )
        vals: list[torch.Tensor] = []
        ids: list[torch.Tensor] = []
        step_ms_r0 = 0.0
        for r, conn in enumerate(self._conns):
            reply = conn.recv()
            if not reply.get("ok"):
                raise RuntimeError(f"Rank {r} STEP_TREE failed: {reply.get('error')}")
            vals.append(torch.from_numpy(reply["local_max_val"]))
            ids.append(torch.from_numpy(reply["local_argmax"]))
            if r == 0:
                step_ms_r0 = float(reply.get("step_ms", 0.0))
        if step_ms_r0 > 0.0:
            self.verify_ms_sum += step_ms_r0
            self.verify_ms_cnt += 1
        return reduce_tp4_argmax(vals, ids)

    def _commit_and_draft(
        self,
        *,
        row_start: int,
        accept_count: int,
        accept_start_pos: int,
        anchor_token: int,
        anchor_pos: int,
        do_draft: bool,
        accept_rows: Sequence[int] | None = None,
        max_tree_nodes: int = DSPARK_BLOCK_SIZE,
    ) -> dict[str, Any]:
        if accept_rows is None and int(max_tree_nodes) <= DSPARK_BLOCK_SIZE:
            payload: tuple[Any, ...] = (
                "COMMIT_AND_DRAFT",
                int(row_start),
                int(accept_count),
                int(accept_start_pos),
                int(anchor_token),
                int(anchor_pos),
                bool(do_draft),
            )
        else:
            payload = (
                "COMMIT_AND_DRAFT",
                int(row_start),
                int(accept_count),
                int(accept_start_pos),
                int(anchor_token),
                int(anchor_pos),
                bool(do_draft),
                [int(x) for x in accept_rows] if accept_rows is not None else None,
                int(max_tree_nodes),
            )
        for conn in self._conns:
            conn.send(payload)
        info: dict[str, Any] = {"drafts": [], "tree_tokens": [], "tree_parents": [], "tree_depths": [], "margins": [], "conf_probs": []}
        for r, conn in enumerate(self._conns):
            reply = conn.recv()
            if not reply.get("ok"):
                raise RuntimeError(f"Rank {r} COMMIT_AND_DRAFT failed: {reply.get('error')}")
            if r == 0 and do_draft:
                info["drafts"] = [int(x) for x in reply.get("drafts", [])]
                info["tree_tokens"] = [int(x) for x in reply.get("tree_tokens", info["drafts"])]
                info["tree_parents"] = [int(x) for x in reply.get("tree_parents", list(range(len(info["drafts"]))))]
                info["tree_depths"] = [int(x) for x in reply.get("tree_depths", list(range(1, len(info["drafts"]) + 1)))]
                info["margins"] = [float(x) for x in reply.get("margins", [])]
                info["conf_probs"] = [float(x) for x in reply.get("conf_probs", [])]
                d_ms = float(reply.get("draft_ms", 0.0))
                m_ms = float(reply.get("mtp_npu_ms", 0.0))
                if d_ms > 0.0:
                    self.draft_ms_sum += d_ms
                    self.mtp_npu_ms_sum += m_ms
                    self.draft_ms_cnt += 1
                if info["conf_probs"]:
                    self.conf_sum += sum(info["conf_probs"]) / len(info["conf_probs"])
                    self.conf_samples += 1
        return info

    def stream_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        stop: Sequence[str] | None = None,
    ) -> Iterator[GenerationChunk]:
        if not self.ready:
            raise RuntimeError("Engine is not ready")
        if max_new_tokens <= 0:
            return
        # Note: greedy TP4 on-chip Top-1 argmax is used when temperature == 0 (strict-AOT 250-pack).
        _ = temperature
        stop_seqs = [s for s in (stop or ()) if s]

        prompt_ids = self.tokenizer.encode(prompt, add_bos=True)
        max_prompt = max(1, self.config.context_len - self._schedule.rows)
        if len(prompt_ids) > max_prompt:
            prompt_ids = [prompt_ids[0]] + prompt_ids[-(max_prompt - 1) :]
        prompt_tokens = len(prompt_ids)

        max_reusable = max(0, self.config.context_len - self._schedule.min_bucket)
        match = self._prefix_cache.match(
            prompt_ids,
            enabled=self.config.prefix_cache,
            max_prefix=max_reusable,
        )
        try:
            if match.hit:
                p_even = match.prefix_len
                self._schedule.reset(base=p_even)
                self._broadcast_partial_reset(match.invalidate_mtp_lo, match.invalidate_mtp_hi)
                self._prefix_cache.apply_hit(p_even)
                plans = self._schedule.plan_prefill(prompt_ids[p_even:], start_prefix=p_even)
            else:
                self._schedule.reset()
                self._broadcast_reset()
                self._prefix_cache.reset_all()
                plans = self._schedule.plan_prefill(prompt_ids, start_prefix=0)

            t0 = time.perf_counter()
            use_dspark = bool(self.config.enable_dspark and self._schedule.rows >= 8)
            step_tokens: torch.Tensor | None = None
            for pi, plan in enumerate(plans):
                is_last_chunk = pi == (len(plans) - 1)
                need_dspark_chunk = (
                    use_dspark
                    and (
                        is_last_chunk
                        or should_update_dspark_prefill_chunk(
                            plan,
                            prompt_tokens,
                            skip_stale=self.config.skip_stale_dspark_prefill,
                        )
                    )
                )
                chunk_tail_mask = (1 if is_last_chunk else 0) | (2 if need_dspark_chunk else 0)
                step_tokens = self._run_step(
                    plan.token_ids,
                    plan.prefix,
                    plan.valid_count,
                    bucket_rows=plan.bucket_rows,
                    tail_mask=chunk_tail_mask,
                    record_decode_ms=False,
                )
                self._prefix_cache.record_step_write(plan.prefix, plan.bucket_rows)
                if plan.commit_advance > 0:
                    self._prefix_cache.record_committed_tokens(
                        plan.prefix, plan.token_ids[: plan.commit_advance]
                    )
                if not is_last_chunk and need_dspark_chunk:
                    self._commit_and_draft(
                        row_start=0,
                        accept_count=plan.valid_count,
                        accept_start_pos=plan.prefix,
                        anchor_token=0,
                        anchor_pos=0,
                        do_draft=False,
                    )
                    self._prefix_cache.record_mtp_commit(plan.prefix + plan.valid_count)

            last_plan = plans[-1]
            next_tok = int(step_tokens[last_plan.read_row].item())
            self._schedule.apply_prefill_final(last_plan, next_tok)

            decoder = IncrementalTextDecoder(self.tokenizer, stop_seqs)

            # Emit first token from prefill
            emitted_count = 0
            delta, stop_reason = decoder.push(next_tok)
            if stop_reason is not None:
                yield GenerationChunk(
                    token_id=-1 if not delta else next_tok,
                    text=delta,
                    index=0,
                    finish_reason="stop",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=len(decoder.token_ids),
                    elapsed_s=round(time.perf_counter() - t0, 4),
                )
                return
            emitted_count = 1
            if max_new_tokens == 1:
                delta += decoder.flush()
            yield GenerationChunk(
                token_id=next_tok,
                text=delta,
                index=0,
                finish_reason="length" if max_new_tokens == 1 else None,
                prompt_tokens=prompt_tokens,
                completion_tokens=len(decoder.token_ids),
                elapsed_s=round(time.perf_counter() - t0, 4),
            )
            if max_new_tokens == 1:
                return

            if not use_dspark:
                for step_idx in range(1, max_new_tokens):
                    if not self._schedule.can_decode_step():
                        yield GenerationChunk(
                            token_id=-1,
                            text=decoder.flush(),
                            index=step_idx,
                            finish_reason="length",
                            prompt_tokens=prompt_tokens,
                            completion_tokens=len(decoder.token_ids),
                            elapsed_s=round(time.perf_counter() - t0, 4),
                        )
                        return
                    dplan = self._schedule.next_decode_plan()
                    step_tokens = self._run_step(
                        dplan.token_ids, dplan.prefix, dplan.valid_count, bucket_rows=dplan.bucket_rows
                    )
                    self._prefix_cache.record_step_write(dplan.prefix, dplan.bucket_rows)
                    if dplan.commit_advance > 0:
                        self._prefix_cache.record_committed_tokens(
                            dplan.prefix, dplan.token_ids[: dplan.commit_advance]
                        )
                    next_tok = int(step_tokens[dplan.read_row].item())
                    self._schedule.apply_decode_step(dplan, next_tok)
                    delta, stop_reason = decoder.push(next_tok)
                    if stop_reason is not None:
                        yield GenerationChunk(
                            token_id=-1 if not delta else next_tok,
                            text=delta,
                            index=step_idx,
                            finish_reason="stop",
                            prompt_tokens=prompt_tokens,
                            completion_tokens=len(decoder.token_ids),
                            elapsed_s=round(time.perf_counter() - t0, 4),
                        )
                        return
                    is_last = step_idx == (max_new_tokens - 1)
                    if is_last:
                        delta += decoder.flush()
                    yield GenerationChunk(
                        token_id=next_tok,
                        text=delta,
                        index=step_idx,
                        finish_reason="length" if is_last else None,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=len(decoder.token_ids),
                        elapsed_s=round(time.perf_counter() - t0, 4),
                    )
                return

            # Real 3-layer DSpark + P0 N-gram + P1 Tree + P2 Confidence speculative decode loop
            if not hasattr(self, "_ngram"):
                self._ngram = NgramPromptLookupDrafter()
                self.ngram_hits = 0
                self.ngram_emitted_tokens = 0
                self.tree_steps = 0
                self.tree_branch_wins = 0
                self.tree_extra_accepted_tokens = 0
                self.conf_sum = 0.0
                self.conf_samples = 0
                self.verify_ms_sum = 0.0
                self.verify_ms_cnt = 0
                self.draft_ms_sum = 0.0
                self.draft_ms_cnt = 0
                self.mtp_npu_ms_sum = 0.0
            self._ngram.reset(prompt_ids)
            self._ngram.append([next_tok])
            anchor_token = next_tok
            anchor_pos = prompt_tokens
            tree_enabled = bool(self.config.enable_tree_spec and (16 in self.config.buckets))
            max_tree_req = 14 if tree_enabled else DSPARK_BLOCK_SIZE

            def _next_draft_bundle(
                *,
                row_start: int,
                accept_count: int,
                accept_start_pos: int,
                anc_tok: int,
                anc_pos: int,
                accept_rows: Sequence[int] | None,
                rem_budget: int,
            ) -> tuple[dict[str, Any], bool]:
                # P0: Try zero-NPU Prompt-Lookup / N-gram first (skips 3L MTP while still syncing window_kv!)
                ngram_cap = min(12, max(0, rem_budget - 1), max(0, 16 - len(self._schedule.tail)))
                ngram_hit = (
                    self._ngram.propose(max_budget=ngram_cap)
                    if (self.config.enable_ngram_draft and ngram_cap >= self._ngram.min_drafts)
                    else None
                )
                if ngram_hit is not None:
                    self._commit_and_draft(
                        row_start=row_start,
                        accept_count=accept_count,
                        accept_start_pos=accept_start_pos,
                        anchor_token=anc_tok,
                        anchor_pos=anc_pos,
                        do_draft=False,
                        accept_rows=accept_rows,
                    )
                    self.ngram_hits += 1
                    return {"drafts": ngram_hit, "tree_tokens": [], "tree_parents": [], "tree_depths": [], "margins": [], "conf_probs": []}, True
                info = self._commit_and_draft(
                    row_start=row_start,
                    accept_count=accept_count,
                    accept_start_pos=accept_start_pos,
                    anchor_token=anc_tok,
                    anchor_pos=anc_pos,
                    do_draft=True,
                    accept_rows=accept_rows,
                    max_tree_nodes=max_tree_req,
                )
                return info, False

            draft_info, is_ngram_round = _next_draft_bundle(
                row_start=0,
                accept_count=last_plan.valid_count,
                accept_start_pos=last_plan.prefix,
                anc_tok=anchor_token,
                anc_pos=anchor_pos,
                accept_rows=None,
                rem_budget=max_new_tokens - emitted_count,
            )
            self._prefix_cache.record_mtp_commit(last_plan.prefix + last_plan.valid_count)

            while emitted_count < max_new_tokens:
                if not self._schedule.can_decode_step():
                    yield GenerationChunk(
                        token_id=-1,
                        text=decoder.flush(),
                        index=emitted_count,
                        finish_reason="length",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=len(decoder.token_ids),
                        elapsed_s=round(time.perf_counter() - t0, 4),
                    )
                    return

                rem_budget = max_new_tokens - emitted_count
                use_tree_now = (
                    (not is_ngram_round)
                    and tree_enabled
                    and len(draft_info.get("tree_tokens", [])) > DSPARK_BLOCK_SIZE
                    and len(self._schedule.tail) <= 10
                    and (self._schedule.base + 16) <= self.config.context_len
                    and decide_tree_vs_linear(
                        draft_info.get("conf_probs", []),
                        draft_info.get("margins", []),
                        enable_tree_spec=tree_enabled,
                        enable_conf_prune=self.config.enable_conf_prune,
                        conf_high_thresh=self.config.conf_high_thresh,
                        conf_low_thresh=self.config.conf_low_thresh,
                        margin_high_thresh=self.config.margin_high_thresh,
                    )
                )

                if use_tree_now:
                    tplan = build_tree_verify_plan(
                        prefix=self._schedule.base,
                        tail=self._schedule.tail,
                        tree_tokens=draft_info["tree_tokens"],
                        tree_parents=draft_info["tree_parents"],
                        tree_depths=draft_info["tree_depths"],
                        bucket_rows=16,
                        context_len=self.config.context_len,
                    )
                    step_tokens = self._run_tree_step(tplan)
                    self._prefix_cache.record_step_write(tplan.prefix, tplan.bucket_rows)
                    accepted_drafts, bonus_token, accepted_rows, is_branch_win, lin_commit_len = resolve_tree_verify_outcome(
                        tplan, step_tokens, max(0, rem_budget - 1)
                    )
                    self.tree_steps += 1
                    if is_branch_win:
                        self.tree_branch_wins += 1
                        branch_offset = max(0, lin_commit_len - (tplan.anchor_row + 1))
                        self.tree_extra_accepted_tokens += max(0, len(accepted_drafts) - branch_offset)
                    batch_emitted = accepted_drafts + [bonus_token]
                    self.dspark_verify_steps += 1
                    self.dspark_emitted_tokens += len(batch_emitted)

                    anchor_row = tplan.anchor_row
                    accept_count = len(accepted_drafts) + 1
                    accept_start_pos = tplan.prefix + anchor_row
                    lin_toks = tplan.token_ids[:lin_commit_len]
                    branch_toks = [tplan.token_ids[r] for r in accepted_rows if r >= lin_commit_len]
                    commit_n = self._schedule.apply_tree_verify_step(lin_toks, branch_toks, bonus_token)
                    if commit_n > 0:
                        self._prefix_cache.record_committed_tokens(tplan.prefix, lin_toks[:commit_n])
                    next_accept_rows: Sequence[int] | None = accepted_rows
                else:
                    cand_drafts = draft_info["drafts"][: max(0, rem_budget - 1)]
                    vplan, anchor_row, n_drafts = self._schedule.plan_verify_step(cand_drafts)
                    step_tokens = self._run_step(
                        vplan.token_ids, vplan.prefix, vplan.valid_count, bucket_rows=vplan.bucket_rows
                    )
                    self._prefix_cache.record_step_write(vplan.prefix, vplan.bucket_rows)

                    accepted_drafts = []
                    bonus_token = int(step_tokens[anchor_row].item())
                    for di in range(n_drafts):
                        if bonus_token == cand_drafts[di]:
                            accepted_drafts.append(cand_drafts[di])
                            bonus_token = int(step_tokens[anchor_row + 1 + di].item())
                        else:
                            break

                    batch_emitted = accepted_drafts + [bonus_token]
                    self.dspark_verify_steps += 1
                    self.dspark_emitted_tokens += len(batch_emitted)
                    if is_ngram_round:
                        self.ngram_emitted_tokens += len(batch_emitted)

                    accept_count = len(accepted_drafts) + 1
                    accept_start_pos = vplan.prefix + anchor_row
                    committed_before = list(self._schedule.tail) + accepted_drafts
                    commit_n = (len(committed_before) // 2) * 2
                    if commit_n > 0:
                        self._prefix_cache.record_committed_tokens(
                            vplan.prefix, committed_before[:commit_n]
                        )
                    self._schedule.apply_verify_step(accepted_drafts, bonus_token)
                    next_accept_rows = None

                self._ngram.append(batch_emitted)
                stopped = False
                for tok_id in batch_emitted:
                    delta, stop_reason = decoder.push(tok_id)
                    if stop_reason is not None:
                        yield GenerationChunk(
                            token_id=-1 if not delta else tok_id,
                            text=delta,
                            index=emitted_count,
                            finish_reason="stop",
                            prompt_tokens=prompt_tokens,
                            completion_tokens=len(decoder.token_ids),
                            elapsed_s=round(time.perf_counter() - t0, 4),
                        )
                        stopped = True
                        break
                    emitted_count += 1
                    is_last = emitted_count >= max_new_tokens
                    if is_last:
                        delta += decoder.flush()
                    yield GenerationChunk(
                        token_id=tok_id,
                        text=delta,
                        index=emitted_count - 1,
                        finish_reason="length" if is_last else None,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=len(decoder.token_ids),
                        elapsed_s=round(time.perf_counter() - t0, 4),
                    )
                    if is_last:
                        stopped = True
                        break
                if stopped:
                    return

                anchor_token = bonus_token
                anchor_pos = accept_start_pos + accept_count
                draft_info, is_ngram_round = _next_draft_bundle(
                    row_start=anchor_row,
                    accept_count=accept_count,
                    accept_start_pos=accept_start_pos,
                    anc_tok=anchor_token,
                    anc_pos=anchor_pos,
                    accept_rows=next_accept_rows,
                    rem_budget=max_new_tokens - emitted_count,
                )
                self._prefix_cache.record_mtp_commit(accept_start_pos + accept_count)
        except Exception:
            self._prefix_cache.reset_all()
            raise

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.ready = False
        for conn in self._conns:
            try:
                conn.send(("SHUTDOWN",))
            except Exception:
                pass
        for conn in self._conns:
            try:
                if conn.poll(10.0):
                    conn.recv()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=15.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
        self._procs.clear()
        self._conns.clear()
        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None


class MockDSV41Engine(DSV41EngineBase):
    """Deterministic CPU mock backend for CI & unit tests without AX8860 hardware."""

    DEFAULT_TOKENS = (
        "DeepSeek", "-", "V4.1", "-", "Flash", " ", "4", "-", "chip", " ",
        "AX8860", " ", "Strict", "-", "AOT", " ", "response", ".",
    )

    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        mock_tokens: Sequence[str] | None = None,
        mock_token_ids: Sequence[int] | None = None,
    ) -> None:
        cfg = config or EngineConfig(mock_engine=True)
        super().__init__(cfg)
        self._mock_tokens = tuple(mock_tokens) if mock_tokens is not None else self.DEFAULT_TOKENS
        self._mock_token_ids = tuple(int(t) for t in mock_token_ids) if mock_token_ids is not None else None
        self.loaded_weights_s = 0.01
        self.aot_models = 250 if cfg.strict_aot else 0
        self.ready = True

    def stream_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        stop: Sequence[str] | None = None,
    ) -> Iterator[GenerationChunk]:
        if not self.ready:
            raise RuntimeError("Mock engine has been shut down")
        if max_new_tokens <= 0:
            return
        _ = temperature
        stop_seqs = [s for s in (stop or ()) if s]
        prompt_tokens = max(1, len(prompt.split()))
        t0 = time.perf_counter()

        if self._mock_token_ids is not None:
            decoder = IncrementalTextDecoder(self.tokenizer, stop_seqs)
            count = min(max_new_tokens, len(self._mock_token_ids))
            for idx in range(count):
                tok_id = self._mock_token_ids[idx]
                delta, stop_reason = decoder.push(tok_id)
                if stop_reason is not None:
                    yield GenerationChunk(
                        token_id=-1 if not delta else tok_id,
                        text=delta,
                        index=idx,
                        finish_reason="stop",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=len(decoder.token_ids),
                        elapsed_s=round(time.perf_counter() - t0, 4),
                    )
                    return
                is_last = idx == (count - 1)
                if is_last:
                    delta += decoder.flush()
                reason = ("stop" if count < max_new_tokens else "length") if is_last else None
                yield GenerationChunk(
                    token_id=tok_id,
                    text=delta,
                    index=idx,
                    finish_reason=reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=len(decoder.token_ids),
                    elapsed_s=round(time.perf_counter() - t0, 4),
                )
            return

        accumulated = ""
        count = min(max_new_tokens, len(self._mock_tokens))
        for idx in range(count):
            piece = self._mock_tokens[idx]
            candidate = accumulated + piece
            hit_stop = False
            for seq in stop_seqs:
                if seq in candidate:
                    cut = candidate.index(seq)
                    delta = candidate[:cut][len(accumulated) :]
                    yield GenerationChunk(
                        token_id=1000 + idx,
                        text=delta,
                        index=idx,
                        finish_reason="stop",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=idx + (1 if delta else 0),
                        elapsed_s=round(time.perf_counter() - t0, 4),
                    )
                    hit_stop = True
                    break
            if hit_stop:
                return
            accumulated = candidate
            is_last = idx == (count - 1)
            reason = ("stop" if count < max_new_tokens else "length") if is_last else None
            yield GenerationChunk(
                token_id=1000 + idx,
                text=piece,
                index=idx,
                finish_reason=reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=idx + 1,
                elapsed_s=round(time.perf_counter() - t0, 4),
            )


def build_engine(config: EngineConfig) -> DSV41EngineBase:
    """Factory creating either `MockDSV41Engine` or real `DSV41FourChipEngine`."""
    if config.mock_engine:
        return MockDSV41Engine(config)
    return DSV41FourChipEngine(config)


def add_engine_cli_args(parser: argparse.ArgumentParser) -> None:
    """Attach standardized `DSV41_*`-backed engine CLI flags to an `ArgumentParser`."""
    env_cfg = EngineConfig.from_env()
    parser.add_argument("--checkpoint", type=Path, default=env_cfg.checkpoint, help="Checkpoint dir (DSV41_CHECKPOINT)")
    parser.add_argument("--cache-dir", type=Path, default=env_cfg.cache_dir, help="AOT cache dir (DSV41_CACHE_DIR)")
    parser.add_argument("--aot-manifest", type=Path, default=env_cfg.aot_manifest, help="AOT manifest JSON (DSV41_AOT_MANIFEST)")
    parser.add_argument("--cpp-so", type=Path, default=env_cfg.cpp_so, help="Path to libdsv41_cpp_exec.so (DSV41_CPP_SO)")
    parser.add_argument("--tmp-dir", type=Path, default=env_cfg.tmp_dir, help="Temp/barrier dir (DSV41_TMP_DIR)")
    parser.add_argument("--s2-plan", type=Path, default=env_cfg.s2_plan, help="Optional S2 hot-expert plan JSON (DSV41_S2_PLAN)")
    parser.add_argument("--precision", choices=("native", "mxfp4"), default=env_cfg.precision)
    parser.add_argument("--world-size", type=int, default=env_cfg.world_size)
    parser.add_argument("--n-layers", type=int, default=env_cfg.n_layers)
    parser.add_argument("--rows", type=int, default=env_cfg.rows)
    parser.add_argument("--buckets", type=str, default=",".join(str(b) for b in env_cfg.buckets), help="Comma-separated AOT buckets (DSV41_BUCKETS, e.g. 8,16,32)")
    parser.add_argument("--context-len", type=int, default=env_cfg.context_len)
    parser.add_argument("--n-hot", type=int, default=env_cfg.n_hot)
    parser.add_argument("--proj-slab", type=int, default=env_cfg.proj_slab)
    parser.add_argument("--strict-aot", action="store_true", default=env_cfg.strict_aot)
    parser.add_argument("--no-strict-aot", dest="strict_aot", action="store_false")
    parser.add_argument("--use-c2f", action="store_true", default=env_cfg.use_c2f)
    parser.add_argument("--dspark", dest="enable_dspark", action="store_true", default=env_cfg.enable_dspark)
    parser.add_argument("--no-dspark", dest="enable_dspark", action="store_false")
    parser.add_argument("--prefix-cache", dest="prefix_cache", action="store_true", default=env_cfg.prefix_cache)
    parser.add_argument("--no-prefix-cache", dest="prefix_cache", action="store_false")
    parser.add_argument(
        "--skip-stale-dspark-prefill",
        dest="skip_stale_dspark_prefill",
        action="store_true",
        default=env_cfg.skip_stale_dspark_prefill,
    )
    parser.add_argument(
        "--no-skip-stale-dspark-prefill",
        dest="skip_stale_dspark_prefill",
        action="store_false",
    )
    parser.add_argument("--model-id", type=str, default=env_cfg.model_id)
    parser.add_argument("--mock-engine", action="store_true", default=env_cfg.mock_engine)
    parser.add_argument("--tag", type=str, default=env_cfg.tag)


def config_from_args(args: argparse.Namespace) -> EngineConfig:
    env_cfg = EngineConfig.from_env()
    return EngineConfig(
        checkpoint=args.checkpoint,
        cache_dir=args.cache_dir,
        aot_manifest=args.aot_manifest,
        cpp_so=args.cpp_so,
        tmp_dir=args.tmp_dir,
        s2_plan=args.s2_plan,
        precision=args.precision,
        world_size=args.world_size,
        n_layers=args.n_layers,
        rows=args.rows,
        buckets=tuple(sorted({int(x.strip()) for x in str(args.buckets).split(",") if x.strip()})),
        context_len=args.context_len,
        n_hot=args.n_hot,
        proj_slab=args.proj_slab,
        strict_aot=args.strict_aot,
        use_c2f=args.use_c2f,
        enable_dspark=args.enable_dspark,
        prefix_cache=args.prefix_cache,
        skip_stale_dspark_prefill=args.skip_stale_dspark_prefill,
        lm_head_fmt=env_cfg.lm_head_fmt,
        enable_ngram_draft=env_cfg.enable_ngram_draft,
        enable_tree_spec=env_cfg.enable_tree_spec,
        enable_conf_prune=env_cfg.enable_conf_prune,
        conf_high_thresh=env_cfg.conf_high_thresh,
        conf_low_thresh=env_cfg.conf_low_thresh,
        margin_high_thresh=env_cfg.margin_high_thresh,
        model_id=args.model_id,
        mock_engine=args.mock_engine,
        tag=args.tag,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone CLI for DeepSeek-V4.1-Flash 4-Chip AX8860 Strict-AOT Engine"
    )
    add_engine_cli_args(parser)
    parser.add_argument("--prompt", type=str, required=True, help="Input prompt text")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy TP4 argmax)")
    parser.add_argument("--stream", action="store_true", help="Stream tokens as they are generated")
    args = parser.parse_args()

    engine = build_engine(config_from_args(args))
    try:
        if args.stream:
            for chunk in engine.stream_generate(
                args.prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature
            ):
                if chunk.text:
                    print(chunk.text, end="", flush=True)
            print("", flush=True)
        else:
            res = engine.generate(
                args.prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature
            )
            print(
                json.dumps(
                    {
                        "model": engine.config.model_id,
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "finish_reason": res.finish_reason,
                        "prefill_s": res.prefill_s,
                        "decode_s": res.decode_s,
                        "total_s": res.total_s,
                        "decode_tok_s": round(res.decode_tok_s, 2),
                        "dspark": bool(engine.config.enable_dspark and engine.config.rows >= 8),
                        "dspark_avg_accept_len": engine.dspark_avg_accept_len,
                        "text": res.text,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
