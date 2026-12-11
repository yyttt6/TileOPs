from typing import ClassVar, Mapping

import torch

from tileops._kernels.attention.call_spec import QSACall, QSAFwdInterface
from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops._perf.profile import tensor_core_roof
from tileops.backend import Target

__all__ = ["QSAFwdOp"]


class QSAFwdOp(Op):
    """Sparse forward attention for Qwen3.8-Flash-Next on Ascend 950.

    Q, K and V are contiguous BF16 tensors in packed TND layout with 24 query
    heads, 2 KV heads (GQA ratio 12) and head dimension 256. Each query row
    attends to the global KV positions named in ``indices`` (up to 512 4-token
    blocks plus 0 to 3 tail tokens, right-padded with ``-1`` to 2176 slots),
    shared across both KV heads. The softmax scale is fixed at ``1 / 16`` and
    an empty selection row returns zeros.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "qsa_fwd": QSAFwdInterface,
    }

    def __init__(self, *, target: Target = None) -> None:
        """Build the op. Shapes are taken dynamically on each call.

        Args:
            target: Kernel selection target. By default, dispatch from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """Attend each query row to the KV positions listed in ``indices``.

        Args:
            q: BF16 query tensor with shape ``[T, 24, 256]``.
            k: BF16 key pool with shape ``[S_kv, 2, 256]``.
            v: BF16 value pool with shape ``[S_kv, 2, 256]``.
            indices: INT32 global KV row indices with shape ``[T, 2176]``, padded
                with ``-1`` for inactive slots.

        Returns:
            Contiguous BF16 output tensor with shape ``[T, 24, 256]``.
        """
        kernel = self.kernel_for(
            "qsa_fwd",
            lambda: QSACall(dtype=q.dtype, device=q.device),
        )
        return kernel(q, k, v, indices)

    def roof_key(self) -> str:
        """FLOPs are QK and PV matmul contractions; priced on tensor cores."""
        return tensor_core_roof(self.last_call.tensors["q"][1])
