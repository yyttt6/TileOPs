"""PyTorch comparison for sparse blocks at the ends of packed KV requests."""

import torch

from benchmarks.api import Implementation
from benchmarks.ascend.fla_toolkit import fla_toolkit
from benchmarks.baselines import baseline_module


def selected_blocks(workload):
    """Gather by logical positions. Unused slots and rows past a tail are masked."""
    bs = workload.block_size

    def gather(q, k, v, blocks, counts, q_ptr, tokens, kv_ptr=None):
        kv_ptr = q_ptr if kv_ptr is None else kv_ptr
        group = k.shape[1]
        replicas = q.shape[1] // group
        scale = workload.scale if workload.scale is not None else k.size(-1) ** -0.5
        req = tokens[:, 0].long()
        begin = kv_ptr.index_select(0, req).long()
        length = kv_ptr.index_select(0, req + 1).long() - begin
        if workload.is_causal:
            qlen = q_ptr.index_select(0, req + 1).long() - q_ptr.index_select(0, req).long()
            length = length - qlen + tokens[:, 1].long() + 1
        heads = torch.arange(group, device=q.device).view(1, group, 1)
        offsets = torch.arange(bs, device=q.device)
        choices = torch.arange(blocks.size(-1), device=q.device)
        parts = []
        for start in range(0, len(q), 32):
            sl = slice(start, start + 32)
            positions = blocks[sl].long().unsqueeze(-1) * bs + offsets
            live = (choices < counts[sl].unsqueeze(-1)).unsqueeze(-1)
            valid = (live & (positions >= 0) & (positions < length[sl, None, None, None])).flatten(
                2
            )
            bank = (positions.flatten(2) + begin[sl, None, None]).masked_fill(~valid, 0)
            rows = (bank * group + heads).flatten()
            keys = k.flatten(0, 1).index_select(0, rows).unflatten(0, bank.shape).float()
            values = v.flatten(0, 1).index_select(0, rows).unflatten(0, bank.shape).float()
            query = q[sl].unflatten(1, (group, replicas)).float() * scale
            scores = query @ keys.transpose(-2, -1)
            weights = (
                scores.masked_fill(~valid.unsqueeze(2), -torch.inf).softmax(-1).nan_to_num(0.0)
            )
            parts.append((weights @ values).flatten(1, 2).to(q.dtype))
        return torch.cat(parts) if parts else q.new_empty(0, q.size(1), v.size(2))

    return gather


def comparisons(case):
    from benchmarks.ops.bench_nsa import _fla_nsa_fwd

    result = {
        "torch-ref": Implementation(case.reference),
        "torch-gather": Implementation(selected_blocks(case.workload)),
    }
    k = case.inputs[1]
    # FLA parallel_nsa_fwd checks NK == 1. The non-Hopper path caps BK
    # at 128, even though its assertion message refers to 256.
    if k.size(-1) > 128:
        module = baseline_module("fla.ops.nsa.parallel", "fla")
        if k.size(-1) > 256 or not module.check_shared_mem("hopper", k.device.index):
            return result
    fn = _fla_nsa_fwd(case.workload)
    if fn is not None:
        result["fla"] = fla_toolkit(Implementation(fn))
    return result
