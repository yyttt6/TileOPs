"""Dense text Qwen models supplied by external backends."""

from torch import nn

from tileops_vllm.registry import create_model_adapter


class _DenseQwen(nn.Module):
    architecture: str

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__()
        if vllm_config.model_config.hf_text_config.model_type != self.architecture:
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        self.adapter = create_model_adapter(
            self.architecture, vllm_config, device=vllm_config.device_config.device, prefix=prefix
        )

    def load_weights(self, weights):
        return self.adapter.load_weights(weights)

    def embed_input_ids(self, input_ids):
        return self.adapter.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        return self.adapter(
            input_ids,
            positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states):
        return self.adapter.compute_logits(hidden_states)


class TileOpsQwen2ForCausalLM(_DenseQwen):
    architecture = "qwen2"


class TileOpsQwen3ForCausalLM(_DenseQwen):
    architecture = "qwen3"
