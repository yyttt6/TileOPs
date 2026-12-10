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
        """Compute noncausal scaled dot-product attention for a single head.

        Args:
            q: BF16 queries of shape ``[S_q, 128]``, with ``S_q > 0``.
            k: BF16 keys of shape ``[S_kv, 128]``, with ``S_kv`` a positive multiple of 128.
            v: BF16 values of shape ``[S_kv, 128]``, one per key.

        Returns:
            FP32 attention output of shape ``[S_q, 128]``, one row per query.
        """
        return self.kernel_for("dense_mha", lambda: DenseMHACall(device=q.device))(q, k, v)
