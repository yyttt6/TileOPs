"""Add dense Qwen to the Ascend target registered by tileops-ascend."""

from tileops.models import register_model

for architecture in ("qwen2", "qwen3"):
    register_model(architecture, "ascend950", "tileops_ascend_vllm.model:QwenForCausalLM")
