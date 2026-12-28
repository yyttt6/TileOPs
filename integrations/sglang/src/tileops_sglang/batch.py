"""Translate SGLang's dense text batch and paged NPU pool to TileOPs views."""

import logging

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import get_req_to_token_pool, get_token_to_kv_pool

from tileops.models._components.step import AttentionState, Step


def _rows(buffer):
    if buffer.dtype != torch.bfloat16 or buffer.ndim not in (3, 4):
        raise ValueError("Expected BF16 KV rows or paged NHD buffers")
    # view() must fail on an incompatible layout. A reshape copy would drop writes.
    return buffer.view(-1, *buffer.shape[-2:])


def dense_step(batch: ForwardBatch, layers: int, cos_sin) -> tuple[Step, list[AttentionState]]:
    mode = batch.forward_mode
    if batch.batch_size != 1 or mode not in (ForwardMode.EXTEND, ForwardMode.DECODE):
        raise ValueError(f"Expected one EXTEND or DECODE request, got {mode.name}")
    if batch.bidir_blocks is not None:
        raise ValueError("TileOPs Qwen requires causal attention")
    length = int(batch.seq_lens[0].item())
    step = Step(batch.positions, length, mode == ForwardMode.DECODE, cos_sin)
    pool, requests = get_token_to_kv_pool(), get_req_to_token_pool()
    # req_to_token holds physical token rows even when a page spans several rows.
    table = requests.req_to_token[batch.req_pool_indices, :length].flatten().long()
    slots = batch.out_cache_loc.long()
    if slots.shape != batch.input_ids.shape or table.numel() != length:
        raise ValueError("Inconsistent SGLang KV indices")
    states = [
        AttentionState(_rows(pool.get_key_buffer(i)), _rows(pool.get_value_buffer(i)), table, slots)
        for i in range(layers)
    ]
    if not step.decode:
        logging.getLogger(__name__).info(
            "TileOPs pool=%s page_size=%d layers=%d", type(pool).__name__, pool.page_size, layers
        )
    return step, states
