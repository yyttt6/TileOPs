"""The vLLM architecture delegates cache queries and execution to the selected backend."""

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import IsHybrid, SupportsMRoPE
from vllm.platforms import current_platform

from tileops_vllm.registry import create_model_adapter, resolve_adapter_cls

__all__ = ["TileOpsQwen3_8ForCausalLM"]

_ARCHITECTURE = "qwen3_8"


class TileOpsQwen3_8ForCausalLM(nn.Module, IsHybrid, SupportsMRoPE):
    """Keep vLLM's registered architecture stable across devices."""

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        adapter = resolve_adapter_cls(_ARCHITECTURE, device=vllm_config.device_config.device)
        return adapter.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        adapter = resolve_adapter_cls(_ARCHITECTURE, device=vllm_config.device_config.device)
        return adapter.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        # This vLLM class method receives no VllmConfig.
        adapter = resolve_adapter_cls(_ARCHITECTURE, device=current_platform.device_type)
        return adapter.get_mamba_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.adapter = create_model_adapter(
            _ARCHITECTURE, vllm_config, device=vllm_config.device_config.device, prefix=prefix
        )

    def load_weights(self, weights):
        return self.adapter.load_weights(weights)

    def get_mrope_input_positions(self, input_tokens, mm_features):
        return self.adapter.get_mrope_input_positions(input_tokens, mm_features)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.adapter.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        return self.adapter(
            input_ids,
            positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.adapter.compute_logits(hidden_states)
