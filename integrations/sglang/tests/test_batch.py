"""Check physical KV addressing across calls without a running server."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from tileops_sglang import batch


def _batch(mode, length, slots):
    return SimpleNamespace(
        forward_mode=mode,
        batch_size=1,
        bidir_blocks=None,
        positions=torch.arange(length - len(slots), length),
        seq_lens=torch.tensor([length]),
        input_ids=torch.zeros(len(slots), dtype=torch.long),
        req_pool_indices=torch.tensor([1]),
        out_cache_loc=torch.tensor(slots, dtype=torch.int32),
    )


@pytest.mark.parametrize("page_size", [1, 4])
def test_noncontiguous_extend_then_decode(monkeypatch, page_size):
    shape = (16 // page_size, page_size, 2, 4) if page_size > 1 else (16, 2, 4)
    keys, values = torch.zeros(2, 2, *shape, dtype=torch.bfloat16)
    pool = SimpleNamespace(
        page_size=page_size, get_key_buffer=keys.__getitem__, get_value_buffer=values.__getitem__
    )
    requests = SimpleNamespace(
        req_to_token=torch.tensor([[1, 2, 3, 4], [9, 3, 12, 5]], dtype=torch.int32)
    )
    monkeypatch.setattr(batch, "get_token_to_kv_pool", lambda: pool)
    monkeypatch.setattr(batch, "get_req_to_token_pool", lambda: requests)
    rope = (torch.empty(1), torch.empty(1))
    step, states = batch.dense_step(_batch(ForwardMode.EXTEND, 2, [9, 3]), 2, rope)
    assert not step.decode and step.cache_length == 2 and step.cos_sin is rope
    assert states[1].k_cache.data_ptr() == keys[1].data_ptr()
    assert states[1].v_cache.data_ptr() == values[1].data_ptr()
    rows = torch.arange(24, dtype=torch.bfloat16).view(3, 2, 4)
    states[1].update(rows[:2], -rows[:2])
    assert torch.equal(keys[1].view(-1, 2, 4)[3], rows[1])
    assert not keys[0].any() and not values[0].any()
    # A framework-side change must be visible on decode, including across page boundaries.
    keys[1].view(-1, 2, 4)[9].fill_(42)
    step, states = batch.dense_step(_batch(ForwardMode.DECODE, 3, [12]), 2, rope)
    assert step.decode and step.positions.tolist() == [2]
    assert states[1].block_table.tolist() == [9, 3, 12]
    k, v = states[1].update(rows[2:], -rows[2:])
    assert torch.equal(v, -rows)
    rows[0].fill_(42)
    assert torch.equal(k, rows)
    assert not keys[1].view(-1, 2, 4)[0].any()


def test_refuse_unsupported_mode_before_pool_access():
    with pytest.raises(ValueError, match="TARGET_VERIFY"):
        batch.dense_step(_batch(ForwardMode.TARGET_VERIFY, 1, [2]), 1, None)


def test_refuse_unexpected_pool_layout():
    with pytest.raises(ValueError, match="BF16"):
        batch._rows(torch.zeros(16, 2, 4))
    with pytest.raises(RuntimeError):
        batch._rows(torch.zeros(4, 3, 2, 4, dtype=torch.bfloat16).transpose(0, 1))
