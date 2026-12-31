"""Exercise cache addressing without a checkpoint or device."""

from types import SimpleNamespace

import pytest
import torch
from tileops_ascend_vllm import adapter
from tileops_ascend_vllm.step import AttentionState


def test_physical_rows_and_slot_reuse():
    blocks = torch.tensor([2, 0, 3], dtype=torch.int32)
    rows = adapter.token_rows(blocks, 5, 2)
    assert rows.tolist() == [4, 5, 0, 1, 6]
    cache = torch.full((4, 2, 2, 1, 1), -1.0)
    k, v = cache.unbind(1)
    values = torch.arange(5.0).view(5, 1, 1)
    prefill = AttentionState(k, v, rows[:4], rows[:4])
    prefill.update(values[:4], -values[:4])
    decode = AttentionState(k, v, rows, rows[4:])
    keys, vals = decode.update(values[4:], -values[4:])
    torch.testing.assert_close(keys, values)
    torch.testing.assert_close(vals, -values)
    assert k[1, 0].item() == k[1, 1].item() == k[3, 1].item() == -1
    reused = AttentionState(k, v, rows[:1], rows[:1])
    assert reused.update(values[4:], -values[4:])[0].item() == 4


def test_dry_run_and_rejected_slots(monkeypatch):
    model = adapter.AscendQwenAdapter.__new__(adapter.AscendQwenAdapter)
    torch.nn.Module.__init__(model)
    model.model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8, num_key_value_heads=1),
        max_seq_len=16,
        dim=2,
        _lm_head=torch.zeros(1),
    )
    cache = torch.full((2, 3, 2, 1, 2), -1, dtype=torch.bfloat16)
    model.layers = {"layer": SimpleNamespace(kv_cache=cache)}
    ctx = SimpleNamespace(attn_metadata=None)
    monkeypatch.setattr(adapter, "get_forward_context", lambda: ctx)
    ids = torch.tensor([1])
    assert model(ids, ids).shape == (1, 8)
    ctx.attn_metadata = {
        "layer": SimpleNamespace(
            num_actual_tokens=1,
            seq_lens_list=[1],
            block_tables=torch.tensor([[2]]),
            slot_mapping=torch.tensor([-1]),
        )
    }
    with pytest.raises(ValueError, match="slots"):
        model(ids, ids)
    assert (cache == -1).all()
