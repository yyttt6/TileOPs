"""Register the TileOPs architecture without changing native checkpoint defaults."""

from importlib.metadata import version

from tileops_vllm.registry import create_model_adapter, register_model_adapter, resolve_adapter_cls

__all__ = ["create_model_adapter", "register", "register_model_adapter", "resolve_adapter_cls"]


def register() -> None:
    """Load the implementation lazily in workers that select this architecture."""
    from vllm import ModelRegistry

    if version("vllm").split("+")[0] != "0.35.0":
        raise RuntimeError("tileops-vllm requires vLLM 0.35.0")
    ModelRegistry.register_model(
        "TileOpsQwen3_8ForCausalLM", "tileops_vllm.models.qwen3_8:TileOpsQwen3_8ForCausalLM"
    )
    for name in ("TileOpsQwen2ForCausalLM", "TileOpsQwen3ForCausalLM"):
        ModelRegistry.register_model(name, f"tileops_vllm.models.qwen:{name}")
