# SPDX-License-Identifier: Apache-2.0
"""Host runner for the Qwen3-VL ViT (MiniMax H3 text encoder) DSL kernels.

Owns everything the kernels deliberately do not: the ``visual.*`` checkpoint
extraction, the folded conv3d weight reshape, the bilinear pos-embed
interpolation, the vision RoPE tables, buffer allocation, and the
27-block + 4-merger launch sequence. Mirrors the stock
``minimax_h3_video_vae`` runner's contract:

* ``warmup()`` stages every weight and buffer onto the target device once
  (BRUN needs device tensors; CRUN/PYRUN on the host keeps them on CPU).
* ``encode(pixel_values)`` runs the whole tower and returns the main merger
  output ``[1008, 5120]`` plus the three deepstack outputs ``[1008, 5120]``
  each, matching the four axmodel stages' contract in the TE driver.

Weights stay resident across ``encode`` calls; ``clear`` frees them.
"""

import os

import torch

import axnn.dsl as ax

from .qwen_vit_kernels import minimax_h3_qwen_vit_attn_out
from .qwen_vit_kernels import minimax_h3_qwen_vit_attn_proj
from .qwen_vit_kernels import minimax_h3_qwen_vit_embed
from .qwen_vit_kernels import minimax_h3_qwen_vit_merger
from .qwen_vit_kernels import minimax_h3_qwen_vit_mlp
from .workload import CORE_COUNT
from .workload import DEEPSTACK_LAYERS
from .workload import DEPTH
from .workload import HEAD_DIM
from .workload import HEADS
from .workload import HIDDEN
from .workload import INTERMEDIATE
from .workload import JOINED
from .workload import MERGE
from .workload import OUT_HIDDEN
from .workload import PATCH_PIXELS


def bilinear_pos_embed(pos_embed_weight, grid_thw):
    """Host-side bilinear interpolation of the learned pos-embed table.

    Vendored from the text-encoder reference implementation (``axmodels_hub/
    minimax_h3_text_encoder/h3_vision_model.py``): the checkpoint table is a
    ``[2304, hidden]`` learned 48x48 grid; positions are bilinearly resampled
    to the recording grid in merge-block order.
    """
    pos_table = 2304  # 48 x 48 learned position grid
    num_grid_per_side = int(pos_table**0.5)
    _, height, width = grid_thw
    height_positions = torch.linspace(0, num_grid_per_side - 1, height)
    width_positions = torch.linspace(0, num_grid_per_side - 1, width)
    height_floor = height_positions.int()
    width_floor = width_positions.int()
    height_ceil = (height_floor + 1).clip(max=num_grid_per_side - 1)
    width_ceil = (width_floor + 1).clip(max=num_grid_per_side - 1)
    height_fraction = height_positions - height_floor
    width_fraction = width_positions - width_floor
    base_height = height_floor * num_grid_per_side
    base_height_ceil = height_ceil * num_grid_per_side
    corner_indices = (
        (base_height[:, None] + width_floor[None]).flatten(),
        (base_height[:, None] + width_ceil[None]).flatten(),
        (base_height_ceil[:, None] + width_floor[None]).flatten(),
        (base_height_ceil[:, None] + width_ceil[None]).flatten(),
    )
    corner_weights = (
        ((1 - height_fraction)[:, None] * (1 - width_fraction)[None]).flatten(),
        ((1 - height_fraction)[:, None] * width_fraction[None]).flatten(),
        (height_fraction[:, None] * (1 - width_fraction)[None]).flatten(),
        (height_fraction[:, None] * width_fraction[None]).flatten(),
    )
    height_order = torch.arange(height).view(height // MERGE, MERGE)
    width_order = torch.arange(width).view(width // MERGE, MERGE)
    merge_order = (height_order[:, :, None, None] * width + width_order[None, None, :, :]).transpose(1, 2).flatten()
    indices = torch.stack([ci[merge_order] for ci in corner_indices])
    weights = torch.stack([cw[merge_order] for cw in corner_weights])
    return (pos_embed_weight[indices] * weights[:, :, None]).sum(0)


def vision_rotary_tables(grid_thw):
    """Host-side cos/sin tables ``[patches, head_dim]`` for the vision RoPE.

    Vendored from the reference implementation. The DSL ``rope`` helper takes
    the half width (``head_dim // 2``), so the runner slices the duplicated
    tables to ``[:, :head_dim // 2]``.
    """
    _, height, width = grid_thw
    dim = HEAD_DIM // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    positions = torch.arange(max(height, width), dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # [max_hw, dim/2]

    merged_h = height // MERGE
    merged_w = width // MERGE
    block_rows = torch.arange(merged_h)
    block_cols = torch.arange(merged_w)
    intra = torch.arange(MERGE)
    rows = (
        (block_rows[:, None, None, None] * MERGE + intra[None, None, :, None])
        .expand(merged_h, merged_w, MERGE, MERGE)
        .reshape(-1)
    )
    cols = (
        (block_cols[None, :, None, None] * MERGE + intra[None, None, None, :])
        .expand(merged_h, merged_w, MERGE, MERGE)
        .reshape(-1)
    )
    position_ids = torch.stack((rows, cols), dim=-1)  # [patches, 2] merge order

    rotary = angles[position_ids]  # [patches, 2, dim/2]
    rotary = rotary.flatten(1)
    rotary = torch.cat((rotary, rotary), dim=-1)  # [patches, head_dim]
    return rotary.cos(), rotary.sin()


def extract_visual_state_dict(checkpoint):
    """Pull the ``visual.*`` tensors out of the TE nvfp4 checkpoint.

    Accepts a ``ComfyNvFp4Checkpoint`` (uses its ``visual_state_dict``) or any
    mapping that already holds name -> tensor with the ``visual.`` prefix.
    """
    if hasattr(checkpoint, "visual_state_dict"):
        return dict(checkpoint.visual_state_dict())
    return {
        k[len("visual.") :]: v
        for k, v in checkpoint.items()
        if k.startswith("visual.") and not k.endswith(".comfy_quant")
    }


class Qwen3VLDSLVisionRunner:
    """Run the 27-block Qwen3-VL vision tower on the AX8860 DSL kernels."""

    def __init__(self, visual_state_dict, grid_thw=(1, 48, 84), core_num=CORE_COUNT, *, prepared=None):
        self.grid_thw = tuple(grid_thw)
        self.core_num = core_num
        self.device = torch.device("cpu")  # resolved on first encode/warmup
        self._staged = False
        self._prep_dropped = False
        self._tensors = {}
        self._blocks = []
        if prepared is None:
            self._prep_host(visual_state_dict)
        else:
            self._tensors = prepared
            self.device = prepared["embed_weight"].device
            self._prep_dropped = self._staged = True

    # ---- host-side weight preparation ----

    def _prep_host(self, sd):
        def tensor(name):
            if name not in sd:
                raise KeyError(f"visual checkpoint is missing {name!r}")
            return sd[name].float()

        def gemm(name):
            return tensor(name).to(torch.bfloat16).contiguous()

        def norm(name):
            return tensor(name).contiguous()

        self.embed_weight = gemm("patch_embed.proj.weight").reshape(HIDDEN, PATCH_PIXELS)
        self.embed_bias = gemm("patch_embed.proj.bias")
        self.pos_embeds = bilinear_pos_embed(tensor("pos_embed.weight").to(torch.bfloat16), self.grid_thw).contiguous()
        cos, sin = vision_rotary_tables(self.grid_thw)
        # rope() consumes the half width; the reference tables duplicate it.
        self.cos = cos[:, : HEAD_DIM // 2].contiguous()
        self.sin = sin[:, : HEAD_DIM // 2].contiguous()
        self.merger = {
            "norm_weight": norm("merger.norm.weight"),
            "norm_bias": norm("merger.norm.bias"),
            "fc1_weight": gemm("merger.linear_fc1.weight"),
            "fc1_bias": gemm("merger.linear_fc1.bias"),
            "fc2_weight": gemm("merger.linear_fc2.weight"),
            "fc2_bias": gemm("merger.linear_fc2.bias"),
        }
        self.deepstack = []
        for i in range(len(DEEPSTACK_LAYERS)):
            self.deepstack.append(
                {
                    "norm_weight": norm(f"deepstack_merger_list.{i}.norm.weight"),
                    "norm_bias": norm(f"deepstack_merger_list.{i}.norm.bias"),
                    "fc1_weight": gemm(f"deepstack_merger_list.{i}.linear_fc1.weight"),
                    "fc1_bias": gemm(f"deepstack_merger_list.{i}.linear_fc1.bias"),
                    "fc2_weight": gemm(f"deepstack_merger_list.{i}.linear_fc2.weight"),
                    "fc2_bias": gemm(f"deepstack_merger_list.{i}.linear_fc2.bias"),
                }
            )
        for layer in range(DEPTH):
            prefix = f"blocks.{layer}"
            self._blocks.append(
                {
                    "norm1_weight": norm(f"{prefix}.norm1.weight"),
                    "norm1_bias": norm(f"{prefix}.norm1.bias"),
                    "qkv_weight": gemm(f"{prefix}.attn.qkv.weight"),
                    "qkv_bias": gemm(f"{prefix}.attn.qkv.bias"),
                    "out_weight": gemm(f"{prefix}.attn.proj.weight"),
                    "out_bias": gemm(f"{prefix}.attn.proj.bias"),
                    "norm2_weight": norm(f"{prefix}.norm2.weight"),
                    "norm2_bias": norm(f"{prefix}.norm2.bias"),
                    "fc1_weight": gemm(f"{prefix}.mlp.linear_fc1.weight"),
                    "fc1_bias": gemm(f"{prefix}.mlp.linear_fc1.bias"),
                    "fc2_weight": gemm(f"{prefix}.mlp.linear_fc2.weight"),
                    "fc2_bias": gemm(f"{prefix}.mlp.linear_fc2.bias"),
                }
            )
        if len(self._blocks) != DEPTH:
            raise ValueError(f"expected {DEPTH} blocks, found {len(self._blocks)}")

    # ---- device staging ----

    def _to_dev(self, value):
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {k: self._to_dev(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self._to_dev(v) for v in value)
        return value

    def warmup(self, device="axera") -> None:
        """Resolve the device and stage weights once (idempotent).

        Workspaces are sized by ``_ensure_buffers`` on the first encode (the
        kernels derive their tile geometry from the buffer shapes, so the
        buffers must match the active token count exactly).
        """
        if self._staged:
            return
        if self._prep_dropped:
            raise RuntimeError(
                "host prep tensors were dropped after the first warmup; "
                "re-construct Qwen3VLDSLVisionRunner or restage(prepared) "
                "with a fresh pack to stage again"
            )
        self.device = torch.device(device)
        t = self._tensors
        t["pos_embeds"] = self.pos_embeds.to(torch.bfloat16).contiguous().to(self.device)
        t["cos"] = self.cos.to(torch.bfloat16).contiguous().to(self.device)
        t["sin"] = self.sin.to(torch.bfloat16).contiguous().to(self.device)
        t["embed_weight"] = self.embed_weight.to(self.device)
        t["embed_bias"] = self.embed_bias.to(self.device)
        # gemm() weights are already BF16, norm() parameters stay FP32.
        t["merger"] = self._to_dev(self.merger)
        t["deepstack"] = self._to_dev(self.deepstack)
        t["blocks"] = self._to_dev(self._blocks)
        self._staged = True
        # The host prep tensors (~1.4 GB bf16/fp32 for the 27-block tower) are
        # dead once staged: encode() reads only ``self._tensors``. Drop them so
        # the scheduler process does not carry the mirror for its lifetime.
        # After this a clear() cannot be followed by warmup() -- re-construct
        # the runner instead (serving never clears the ViT).
        self.embed_weight = self.embed_bias = None
        self.pos_embeds = self.cos = self.sin = None
        self.merger = self.deepstack = None
        self._blocks = []
        self._prep_dropped = True

    def _ensure_buffers(self, seq_len) -> None:
        """(Re)allocate the per-encode workspaces for ``seq_len`` tokens."""
        if getattr(self, "seq_len", None) == seq_len:
            return
        self.seq_len = seq_len
        merged = seq_len // (MERGE * MERGE)
        self.hidden_a = torch.zeros((1, seq_len, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self.hidden_b = torch.zeros_like(self.hidden_a)
        self.q_all = torch.zeros((HEADS, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
        self.k_all = torch.zeros_like(self.q_all)
        self.v_all = torch.zeros_like(self.q_all)
        self.merger_out = torch.zeros((1, merged, OUT_HIDDEN), dtype=torch.bfloat16, device=self.device)
        self.deep_outs = [
            torch.zeros((1, merged, OUT_HIDDEN), dtype=torch.bfloat16, device=self.device) for _ in DEEPSTACK_LAYERS
        ]

    def clear(self) -> None:
        self._tensors = {}
        self._staged = False

    def restage(self, prepared) -> None:
        """Adopt a freshly prepared weight tree after :meth:`clear`.

        Staged serving clears the runner at the TE phase exit, and the cleared
        tree's arena slices were rewound with it -- the only safe way back is
        a new ``load_pack_into`` result (or a new runner instance); re-warming
        the old prepared dict would silently read overwritten memory.
        """
        self._tensors = prepared
        self.device = prepared["embed_weight"].device
        self._prep_dropped = self._staged = True

    # ---- forward ----

    @torch.no_grad()
    def encode(self, pixel_values):
        """Run the tower; ``pixel_values`` is ``[1, S, 1536]`` BF16 on the device.

        Returns ``(merger, deepstack)`` with merger ``[1, 1008, 5120]`` and
        deepstack a list of three ``[1, 1008, 5120]`` BF16 device tensors.
        """
        if not self._staged:
            self.warmup(device=str(pixel_values.device))
        self._ensure_buffers(pixel_values.shape[1])
        t = self._tensors
        sync_every = os.environ.get("H3_VIT_SYNC_EVERY") == "1"
        if sync_every:
            import torch_axera

            synchronize = torch.axera.synchronize
        minimax_h3_qwen_vit_embed[self.core_num](
            pixel_values,
            t["embed_weight"],
            t["embed_bias"],
            t["pos_embeds"],
            self.hidden_a,
        )
        if sync_every:
            synchronize()
        deep_index = 0
        for layer, block in enumerate(t["blocks"]):
            if sync_every:
                synchronize()
            minimax_h3_qwen_vit_attn_proj[self.core_num](
                self.hidden_a,
                self.q_all,
                self.k_all,
                self.v_all,
                t["cos"],
                t["sin"],
                block["norm1_weight"],
                block["norm1_bias"],
                block["qkv_weight"],
                block["qkv_bias"],
            )
            minimax_h3_qwen_vit_attn_out[self.core_num](
                self.hidden_a,
                self.hidden_b,
                self.q_all,
                self.k_all,
                self.v_all,
                block["out_weight"],
                block["out_bias"],
            )
            minimax_h3_qwen_vit_mlp[self.core_num](
                self.hidden_b,
                self.hidden_a,
                block["norm2_weight"],
                block["norm2_bias"],
                block["fc1_weight"],
                block["fc1_bias"],
                block["fc2_weight"],
                block["fc2_bias"],
            )
            if layer in DEEPSTACK_LAYERS:
                ds = t["deepstack"][deep_index]
                minimax_h3_qwen_vit_merger[self.core_num](
                    self.hidden_a,
                    ds["norm_weight"],
                    ds["norm_bias"],
                    ds["fc1_weight"],
                    ds["fc1_bias"],
                    ds["fc2_weight"],
                    ds["fc2_bias"],
                    self.deep_outs[deep_index],
                    True,
                )
                deep_index += 1
        m = t["merger"]
        minimax_h3_qwen_vit_merger[self.core_num](
            self.hidden_a,
            m["norm_weight"],
            m["norm_bias"],
            m["fc1_weight"],
            m["fc1_bias"],
            m["fc2_weight"],
            m["fc2_bias"],
            self.merger_out,
            False,
        )
        return self.merger_out, self.deep_outs
