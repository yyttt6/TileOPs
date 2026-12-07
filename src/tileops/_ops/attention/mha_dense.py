"""Noncausal dense attention for one head."""

from typing import ClassVar, Mapping

import torch

from tileops._kernels.attention.call_spec import DenseMHACall, DenseMHAFwdInterface
from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op


class DenseMHAFwdOp(Op):
    """Single-head noncausal attention with BF16 inputs and FP32 output."""

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "dense_mha": DenseMHAFwdInterface,
    }

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Attend from [S_q, 128] to [S_kv, 128], with S_kv a positive multiple of 128."""
        return self.kernel_for("dense_mha", lambda: DenseMHACall(device=q.device))(q, k, v)
