"""Run in a fresh process with this distribution installed and the plugin enabled."""

import os
from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest
import sglang
import tileops_sglang
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.plugins import load_plugins


def test_installed_plugin_registers_without_external_package():
    assert not os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE")
    entries = entry_points(group="sglang.srt.plugins", name="tileops")
    assert [ep.value for ep in entries] == ["tileops_sglang:register"]
    load_plugins()
    from tileops_sglang.models.qwen import EntryClass

    for cls in EntryClass:
        assert ModelRegistry.resolve_model_cls([cls.__name__])[0] is cls


def test_unsupported_version_stops_loading(monkeypatch):
    monkeypatch.setattr(sglang, "__version__", "0.0.0")
    with pytest.raises(SystemExit, match="1.0.1"):
        tileops_sglang.register()


@pytest.mark.parametrize(
    "request_fields", [{"input_embeds": [[1]]}, {"bidir_prefix_len": 1}, {"return_logprob": True}]
)
def test_incompatible_requests_rejected_only_for_tileops(request_fields):
    config = SimpleNamespace(architectures=["Qwen2ForCausalLM"])
    manager = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    tileops_sglang._check_request(manager, SimpleNamespace())
    with pytest.raises(ValueError, match="TileOPs"):
        tileops_sglang._check_request(manager, SimpleNamespace(**request_fields))
    config.architectures = ["OtherModel"]
    tileops_sglang._check_request(manager, SimpleNamespace(**request_fields))
