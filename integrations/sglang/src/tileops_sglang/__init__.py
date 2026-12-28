"""SGLang plugin for TileOPs on Ascend."""

__all__ = ["register"]


def register() -> None:
    """Register both models, aborting startup if registration fails."""
    import sglang

    if sglang.__version__ != "1.0.1":
        raise SystemExit(f"tileops-sglang requires SGLang 1.0.1, got {sglang.__version__}")
    try:
        from sglang.srt.models.registry import ModelRegistry
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        ModelRegistry.register("tileops_sglang.models", overwrite=True, strict=True)
        from tileops_sglang.models.qwen import EntryClass

        for model in EntryClass:
            if ModelRegistry.models.get(model.__name__) is not model:
                raise RuntimeError(f"Failed to register {model.__name__}")
        HookRegistry.register(
            "sglang.srt.managers.tokenizer_manager.TokenizerManager._validate_one_request",
            _check_request,
            HookType.BEFORE,
        )
    except Exception as exc:
        raise SystemExit(f"TileOPs model registration failed: {exc!r}") from exc


def _check_request(manager, obj, *args, **kwargs) -> None:
    """Reject unsupported Qwen inputs before they reach the scheduler."""
    architectures = manager.model_config.hf_config.architectures or ()
    if not {"Qwen2ForCausalLM", "Qwen3ForCausalLM"}.intersection(architectures):
        return
    if getattr(obj, "input_embeds", None) is not None:
        raise ValueError("TileOPs Qwen requires token IDs")
    prefix = getattr(obj, "bidir_prefix_len", None)
    if prefix is not None and prefix >= 0:
        raise ValueError("TileOPs Qwen requires causal attention")
    if getattr(obj, "return_logprob", False):
        raise ValueError("TileOPs Qwen only returns next-token logits")
