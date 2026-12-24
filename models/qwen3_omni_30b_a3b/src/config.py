"""Dimensions shared by the four-core Qwen3-Omni kernels."""

import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "cfg"
MODEL = "qwen3_omni_moe"
CONTEXT = 32768
PAGE = 256
# 128-page (32,768-position) unified BF16 KV pool supporting single-sequence or up to 16 concurrent slots.
PAGES = CONTEXT // PAGE


def check_config(config):
    if config.get("model_type") != MODEL:
        raise ValueError("model_type must be qwen3_omni_moe")
    text = config["thinker_config"]["text_config"]
    required = {
        "model_type": "qwen3_omni_moe_text",
        "hidden_size": 2048,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "attention_bias": False,
        "use_qk_norm": True,
        "use_sliding_window": False,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
        "norm_topk_prob": True,
        "shared_expert_intermediate_size": 0,
        "mlp_only_layers": [],
        "decoder_sparse_step": 1,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "vocab_size": 152064,
        "tie_word_embeddings": False,
        "rope_theta": 1000000,
    }
    rope = {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"}
    vision = {
        "depth": 27,
        "hidden_size": 1152,
        "num_heads": 16,
        "intermediate_size": 4304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "deepstack_visual_indexes": [8, 16, 24],
        "hidden_act": "gelu_pytorch_tanh",
    }
    audio = {
        "num_mel_bins": 128,
        "n_window": 50,
        "downsample_hidden_size": 480,
        "d_model": 1280,
        "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120,
        "encoder_layers": 32,
        "output_dim": 2048,
    }
    thinker = config["thinker_config"]
    for values, expected in (
        (text, required),
        (text["rope_scaling"], rope),
        (thinker["vision_config"], vision),
        (thinker["audio_config"], audio),
    ):
        for field, value in expected.items():
            if values.get(field) != value:
                raise ValueError(f"{field}: expected {value}, got {values.get(field)}")
    if text["max_position_embeddings"] < CONTEXT:
        raise ValueError("max_position_embeddings below requested context")


def load_config():
    config = json.loads((CONFIG_DIR / "config.json").read_text())
    check_config(config)
    return config["thinker_config"]
