"""Model and adapter discovery in a worker with no accelerator or checkpoint."""

import os
import subprocess
import sys

import pytest
from torch import nn

from tileops.backend import BackendError
from tileops_vllm import register_model_adapter, registry, resolve_adapter_cls


def test_direct_adapter_registration(monkeypatch):
    monkeypatch.setattr(registry, "_ADAPTERS", {})
    monkeypatch.setattr(registry, "select_target", lambda target, device: "test_cpu")
    register_model_adapter("example", "test_cpu", nn.Identity)
    assert resolve_adapter_cls("example", device="cpu") is nn.Identity
    with pytest.raises(BackendError, match="Duplicate"):
        register_model_adapter("example", "test_cpu", nn.Module)
    with pytest.raises(BackendError, match="other.*test_cpu"):
        resolve_adapter_cls("other", device="cpu")


def test_config_free_cache_query_and_forward_use_the_same_plugin(tmp_path):
    """A new worker must discover both entry points before any model has been built."""
    info = tmp_path / "example_cpu-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: example-cpu\nVersion: 1\n")
    (info / "entry_points.txt").write_text(
        "[tileops.backends]\ntest_cpu = example_backend\n"
        "[tileops_vllm.adapters]\nqwen3_8.test_cpu = example_adapter:Adapter\n"
        "unrelated.test_cpu = nonexistent_adapter:Unused\n"
    )
    (tmp_path / "example_backend.py").write_text(
        """from tileops.backend import register_detector
from tileops.models import register_model
register_detector("test_cpu", lambda device: device.type == "cpu")
register_model("qwen3_8", "test_cpu", "example_decoder:Decoder")
"""
    )
    (tmp_path / "example_decoder.py").write_text(
        """class Decoder:
    def __init__(self, config, device, prefix):
        self.prefix, self.device = prefix, device
    def __call__(self, tokens):
        return tokens + 1
"""
    )
    (tmp_path / "example_adapter.py").write_text(
        """from torch import nn
class Adapter(nn.Module):
    @classmethod
    def get_mamba_state_shape_from_config(cls, config):
        return ((2, 4),)
    @classmethod
    def get_mamba_state_dtype_from_config(cls, config):
        return ("test",)
    @classmethod
    def get_mamba_state_copy_func(cls):
        return ("copy",)
    def __init__(self, *, model_cls, vllm_config, device, prefix):
        super().__init__()
        self.model = model_cls(vllm_config.model_config, device, prefix)
    def forward(self, input_ids, positions, **kwargs):
        return self.model(input_ids)
    def compute_logits(self, hidden_states):
        return hidden_states * 2
"""
    )
    code = """
import sys
from types import SimpleNamespace as NS
import torch
from tileops_vllm.models import qwen3_8
from tileops_vllm.models.qwen3_8 import TileOpsQwen3_8ForCausalLM as Wrapper

qwen3_8.current_platform = NS(device_type="cpu")
cfg = NS(device_config=NS(device=torch.device("cpu:0")), model_config=NS())
assert Wrapper.get_mamba_state_copy_func() == ("copy",)
assert Wrapper.get_mamba_state_shape_from_config(cfg) == ((2, 4),)
assert Wrapper.get_mamba_state_dtype_from_config(cfg) == ("test",)
assert "example_decoder" not in sys.modules
model = Wrapper(vllm_config=cfg, prefix="decoder")
assert model.adapter.model.prefix == "decoder"
assert model.adapter.model.device == cfg.device_config.device
assert model.compute_logits(model(torch.tensor([7]), None)).item() == 16
assert "tileops_vllm.models.nvidia" not in sys.modules
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), *sys.path])
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
