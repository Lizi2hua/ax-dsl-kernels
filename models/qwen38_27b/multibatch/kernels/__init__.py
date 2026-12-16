"""Qwen3.8-27B multi-batch kernels (decode.batch, mixed.step): the layer bodies are Qwen3.6-35B-A3B's.

The local ``kernels`` package must not shadow ``models/qwen36_35b_a3b/kernels``: ``gdn_batch_decode_impl``,
``flash_attn_batch_decode_impl``, ``flash_attn_mixed_fp8`` and the ``gdn_verify`` / ``flash_attn_fp8`` libraries
are imported from there (appended to this package's path), while ``batch_decode_27b`` / ``mixed_step_27b`` live here.
"""
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[3] / "qwen36_35b_a3b" / "kernels"))
