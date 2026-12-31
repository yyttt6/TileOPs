"""Resolve the engine adapter and its decoder for the same architecture and target."""

from __future__ import annotations

from functools import cache
from importlib.metadata import entry_points
from threading import RLock
from typing import TYPE_CHECKING

import torch
from torch import nn

from tileops.backend import BUILTIN, BackendError, Target, select_target
from tileops.models import resolve_model_cls

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_GROUP = "tileops_vllm.adapters"
_LOCK = RLock()
_ADAPTERS: dict[tuple[str, str], type[nn.Module]] = {}


@cache
def _installed():
    # Read metadata only. A CUDA worker need not import an NPU adapter.
    return entry_points(group=_GROUP)


def register_model_adapter(architecture: str, target: str, adapter_cls: type[nn.Module]) -> None:
    """Register an adapter in this process. Installed packages can declare an entry point."""
    if not isinstance(target, str) or not target or not architecture:
        raise BackendError("Expected an architecture and an external backend name")
    if not isinstance(adapter_cls, type) or not issubclass(adapter_cls, nn.Module):
        raise BackendError("Expected an nn.Module adapter class")
    key = architecture, target
    with _LOCK:
        if key in _ADAPTERS or _installed().select(name=f"{architecture}.{target}"):
            raise BackendError(f"Duplicate vLLM adapter for {key!r}")
        _ADAPTERS[key] = adapter_cls


def resolve_adapter_cls(
    architecture: str, *, device: torch.device | str, target: Target = None
) -> type[nn.Module]:
    """Find the class before construction, including for vLLM's hybrid cache queries."""
    selected = select_target(target, torch.device(device))
    if selected is None or selected is BUILTIN:
        if architecture != "qwen3_8" or torch.device(device).type != "cuda":
            raise BackendError(f"No built-in vLLM adapter for {architecture!r} on {device}")
        from tileops_vllm.models.nvidia import NvidiaQwenAdapter

        return NvidiaQwenAdapter

    key = architecture, selected
    with _LOCK:
        adapter = _ADAPTERS.get(key)
    if adapter is not None:
        return adapter
    entries = _installed().select(name=f"{architecture}.{selected}")
    if not entries:
        raise BackendError(f"No vLLM adapter for {key!r} in {_GROUP}")
    if len(entries) > 1:
        raise BackendError(f"Duplicate vLLM adapter for {key!r}")
    (entry,) = entries
    cls = entry.load()
    if not isinstance(cls, type) or not issubclass(cls, nn.Module):
        raise BackendError(f"{entry.value} must be an nn.Module adapter class")
    return cls


def create_model_adapter(
    architecture: str,
    vllm_config: VllmConfig,
    *,
    device: torch.device | str,
    prefix: str = "",
    target: Target = None,
) -> nn.Module:
    """Pass the selected decoder class to the adapter that reads the engine configuration."""
    device = torch.device(device)
    selected = select_target(target, device)
    if selected is None:
        selected = BUILTIN
    adapter_cls = resolve_adapter_cls(architecture, device=device, target=selected)
    model_cls = resolve_model_cls(architecture, device=device, target=selected)
    return adapter_cls(model_cls=model_cls, vllm_config=vllm_config, device=device, prefix=prefix)
