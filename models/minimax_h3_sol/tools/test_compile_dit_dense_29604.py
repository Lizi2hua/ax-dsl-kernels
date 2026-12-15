"""Check the low-resolution host fixtures against the decoder's two launch ABIs."""
import torch

import compile_dit_fp8block_host as compiler
from axnn.dsl.builder_ import KernelBuilder


def test_dense_29604_precompile_abi(tmp_path, monkeypatch):
    calls = []

    def record(builder, *args):
        calls.append((builder.func.__name__, args))

    monkeypatch.setattr(KernelBuilder, "__call__", record)
    with torch.device("meta"):
        compiler._compile_stream_entries(
            tmp_path,
            29604,
            3,
            compiler._block_fixtures(),
            compiler._lora_fixtures(),
            kv_chunks=60,
            dense_29604_only=True,
        )
    (attention, attn_args), (mlp, mlp_args) = calls
    assert attention == "attention_29604"
    assert attn_args[0].shape == (4, 512, 14, 128)
    assert attn_args[1].shape == (4, 14, 30720, 128)
    assert attn_args[17].shape == (128, 7168)
    assert mlp == "minimax_h3_dit_stream_mlp_kernel"
    assert mlp_args[14] is False
    assert mlp_args[15].shape == (128, 5376)
    assert mlp_args[18].shape == (128, 14336)
    assert mlp_args[17] is mlp_args[20]
    assert mlp_args[17].shape == (1,) and mlp_args[17].dtype == torch.float32
