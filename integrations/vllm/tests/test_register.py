"""Check the plugin entry point and architecture isolation."""

from importlib.metadata import distribution

import pytest
from vllm import ModelRegistry

import tileops_vllm


def test_register_preserves_native_model():
    native = "Qwen3_5ForConditionalGeneration"
    original = ModelRegistry.models[native]
    (entry,) = [
        ep for ep in distribution("tileops-vllm").entry_points if ep.group == "vllm.general_plugins"
    ]
    entry.load()()
    assert ModelRegistry.models[native] is original
    from tileops_vllm.models.qwen3_8 import TileOpsQwen3_8ForCausalLM

    cls = ModelRegistry.models["TileOpsQwen3_8ForCausalLM"].load_model_cls()
    assert cls is TileOpsQwen3_8ForCausalLM


def test_other_vllm_version(monkeypatch):
    monkeypatch.setattr(tileops_vllm, "version", lambda name: "0.34.0")
    with pytest.raises(RuntimeError, match="0.35.0"):
        tileops_vllm.register()


@pytest.mark.parametrize("family", ["Qwen2", "Qwen3"])
def test_dense_qwen_uses_external_adapter(monkeypatch, family):
    from types import SimpleNamespace

    import torch
    from torch import nn

    from tileops_vllm.models import qwen

    native = family + "ForCausalLM"
    original = ModelRegistry.models[native]
    tileops_vllm.register()
    assert ModelRegistry.models[native] is original
    wrapper = ModelRegistry.models["TileOps" + native].load_model_cls()
    cfg = SimpleNamespace(
        device_config=SimpleNamespace(device=torch.device("cpu")),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=family.lower())),
    )

    def create(architecture, config, *, device, prefix):
        assert architecture == family.lower()
        assert config is cfg and device == cfg.device_config.device and prefix == "p"
        return nn.Identity()

    monkeypatch.setattr(qwen, "create_model_adapter", create)
    assert isinstance(wrapper(vllm_config=cfg, prefix="p").adapter, nn.Identity)
    cfg.model_config.hf_text_config.model_type = "mismatch"
    with pytest.raises(ValueError, match="checkpoint"):
        wrapper(vllm_config=cfg)
