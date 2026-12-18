"""Production 4-chip AX8860 Strict-AOT deployment & OpenAI-compatible serving bundle
for DeepSeek-V4.1-Flash.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_ENGINE_EXPORTS = {
    "DSV41EngineBase",
    "DSV41FourChipEngine",
    "EngineConfig",
    "GenerationChunk",
    "GenerationResult",
    "IncrementalTextDecoder",
    "MockDSV41Engine",
    "MultiStepKVSchedule",
    "PrefixKVCacheState",
    "PrefixMatchResult",
    "StagedKVManager",
    "apply_mhc_post",
    "build_layer_step_metadata",
    "init_l00_mhc_state",
    "kv_capacity_for_layer",
    "reduce_tp4_argmax",
    "should_update_dspark_prefill_chunk",
}
_SERVER_EXPORTS = {
    "OpenAIService",
    "create_app",
    "create_test_client",
    "format_deepseek_chat_prompt",
}

__all__ = sorted(_ENGINE_EXPORTS | _SERVER_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _ENGINE_EXPORTS:
        mod = import_module("models.deepseek_v4_1_flash.deploy.dsv41_4chip_engine")
        return getattr(mod, name)
    if name in _SERVER_EXPORTS:
        mod = import_module("models.deepseek_v4_1_flash.deploy.dsv41_openai_server")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
