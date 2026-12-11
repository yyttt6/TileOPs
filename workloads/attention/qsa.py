"""Workload and independent FP32 reference for QSAFwdOp."""

import torch

from workloads.workload_base import CallWorkload

__all__ = ["QSAWorkload", "qsa_torch_device"]

_NUM_HEADS = 24
_NUM_KV_HEADS = 2
_GROUP_SIZE = _NUM_HEADS // _NUM_KV_HEADS
_HEAD_DIM = 256
_SCALE = 0.0625
_CHUNK_ROWS = 32


def qsa_torch_device(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """On-device PyTorch QSA comparator operating on the logical packed TND contract.

    Executes index validation/masking, gather, FP32 QK/softmax/PV and empty-row zeroing
    entirely on ``q.device`` so device-time benchmarks measure real NPU/GPU compute.
    """
    total_q = q.shape[0]
    width = indices.shape[1]
    output = torch.empty((total_q, _NUM_HEADS, _HEAD_DIM), device=q.device, dtype=torch.float32)
    for start in range(0, total_q, _CHUNK_ROWS):
        stop = min(start + _CHUNK_ROWS, total_q)
        rows = stop - start
        idx_chunk = indices[start:stop]
        valid = idx_chunk >= 0
        safe = idx_chunk.clamp_min(0).long().reshape(-1)
        k_sel = k.index_select(0, safe).view(rows, width, _NUM_KV_HEADS, _HEAD_DIM).float()
        v_sel = v.index_select(0, safe).view(rows, width, _NUM_KV_HEADS, _HEAD_DIM).float()
        q_chunk = q[start:stop].float().view(rows, _NUM_KV_HEADS, _GROUP_SIZE, _HEAD_DIM)
        scores = torch.matmul(q_chunk, k_sel.permute(0, 2, 3, 1)) * _SCALE
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        probs = scores.softmax(dim=-1).nan_to_num(0.0)
        out_chunk = torch.matmul(probs, v_sel.permute(0, 2, 1, 3))
        output[start:stop] = out_chunk.reshape(rows, _NUM_HEADS, _HEAD_DIM)
    return output.to(q.dtype).contiguous()


class QSAWorkload(CallWorkload):
    """Independent FP32 reference for QSAFwdOp over logical packed TND inputs."""

    def gen_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Materialize on CPU first so hosts without full OPP random kernels still copy cleanly.
        tensors = self.call.materialize("cpu")
        return tuple(
            tensors[name].to(self.device)
            if isinstance(tensors[name], torch.Tensor)
            else tensors[name]
            for name in self.call.signature.inputs
        )

    def ref_program(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        out_device = q.device
        q_cpu = q.detach().cpu()
        k_cpu = k.detach().cpu()
        v_cpu = v.detach().cpu()
        idx_cpu = indices.detach().cpu()
        total_q = q_cpu.shape[0]
        width = idx_cpu.shape[1]
        output = torch.empty((total_q, _NUM_HEADS, _HEAD_DIM), dtype=torch.float32)
        for start in range(0, total_q, _CHUNK_ROWS):
            stop = min(start + _CHUNK_ROWS, total_q)
            rows = stop - start
            idx_chunk = idx_cpu[start:stop]
            valid = idx_chunk >= 0
            safe = idx_chunk.clamp_min(0).long().reshape(-1)
            k_sel = k_cpu.index_select(0, safe).view(rows, width, _NUM_KV_HEADS, _HEAD_DIM).float()
            v_sel = v_cpu.index_select(0, safe).view(rows, width, _NUM_KV_HEADS, _HEAD_DIM).float()
            q_chunk = q_cpu[start:stop].float().view(rows, _NUM_KV_HEADS, _GROUP_SIZE, _HEAD_DIM)
            scores = torch.matmul(q_chunk, k_sel.permute(0, 2, 3, 1)) * _SCALE
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
            probs = scores.softmax(dim=-1).nan_to_num(0.0)
            out_chunk = torch.matmul(probs, v_sel.permute(0, 2, 1, 3))
            output[start:stop] = out_chunk.reshape(rows, _NUM_HEADS, _HEAD_DIM)
        return output.to(q.dtype).to(out_device)

    def verification(self, *inputs):
        from workloads.numerics import Exact

        return Exact(rtol=1e-2, atol=1e-2)
