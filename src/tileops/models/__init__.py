"""Construct a model for a backend, or import a concrete model from its subpackage."""

from __future__ import annotations

from importlib import import_module
from typing import Any

import torch

from tileops.backend import (
    BackendError,
    Target,
    register_model,
    registered_model,
    select_target,
)

__all__ = ["create_model", "register_model", "resolve_model_cls"]

# Keep model modules lazy. A distribution may ship just one decoder.
_BUILTINS = {
    "deepseek_v4_flash": "DeepseekV4FlashForCausalLM",
    "glm5_next": "Glm5NextForCausalLM",
    "qwen3_5_moe": "Qwen3_5MoEForCausalLM",
    "qwen3_8": "Qwen3_8ForCausalLM",
    "qwen3_8_flash_next": "Qwen3_8FlashNextForCausalLM",
}


def resolve_model_cls(
    architecture: str, *, device: torch.device | str, target: Target = None
) -> type:
    """Select a model class without constructing layers or loading weights.

    The explicit target, process default and device detector have the same precedence
    as for ops. An external target must opt into each architecture, even to reuse a
    built-in class. Importing a concrete model directly bypasses this factory.
    """
    selected = select_target(target, torch.device(device))
    if isinstance(selected, str):
        ref = registered_model(architecture, selected)
        if isinstance(ref, type):
            return ref
        module, name = ref.split(":")
    else:
        if architecture not in _BUILTINS:
            raise BackendError(f"No built-in model for architecture {architecture!r}")
        module, name = f"tileops.models.{architecture}", _BUILTINS[architecture]
    cls = getattr(import_module(module), name, None)
    if not isinstance(cls, type):
        raise BackendError(f"{module}:{name} does not name a model class")
    return cls


def create_model(
    architecture: str,
    config: Any,
    *,
    device: torch.device | str,
    target: Target = None,
    **options: Any,
) -> Any:
    """Instantiate the selected class with its own config and constructor options.

    ``target`` selects just the model class. Ops inside it keep their own dispatch.
    """
    cls = resolve_model_cls(architecture, device=device, target=target)
    return cls(config, device=device, **options)
