"""Grouped INT8 GEMM with SwiGLU and dynamic output quantization."""

from typing import ClassVar, Mapping

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._kernels.moe.call_spec import MGroupedSwiGLUQuantCall, MGroupedSwiGLUQuantFwdInterface
from tileops._ops.op_base import Op
from tileops._perf.profile import tensor_core_roof
from tileops.backend import Target

__all__ = ["MoEGroupedGEMMSwiGLUQuantFwdOp"]


class MoEGroupedGEMMSwiGLUQuantFwdOp(Op):
    """Project contiguous expert rows, apply SwiGLU, then quantize each row.

    The caller supplies nondecreasing exclusive group ends with the last end equal
    to M. Repeated ends denote empty experts. The routing stays on the device and
    can change between calls without recompiling the projection.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "grouped_swiglu_quant": MGroupedSwiGLUQuantFwdInterface,
    }

    def __init__(self, *, target: Target = None) -> None:
        """Construct a dynamically routed expert projection.

        Args:
            target: Backend name, or None to infer it from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        x_scale: torch.Tensor,
        group_ends: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the gate to the first half of each dequantized projection.

        Args:
            x: INT8 activations [M, K], packed by expert.
            weight: INT8 gate and up weights [E, K, N].
            weight_scale: FP32 per-expert channel scales [E, N].
            x_scale: FP32 token scales [M].
            group_ends: INT32 cumulative token counts [E] on the input device.

        Returns:
            INT8 nearest-even rounded outputs [M, N/2] and FP32 scales [M].
            The scale is the absolute row maximum divided by 127. A zero row
            has zero codes and zero scale.
        """
        kernel = self.kernel_for(
            "grouped_swiglu_quant",
            lambda: MGroupedSwiGLUQuantCall(
                device=x.device,
                m=x.shape[0],
                k=x.shape[1],
                n=weight.shape[2],
                experts=weight.shape[0],
            ),
        )
        return kernel(x, weight, weight_scale, x_scale, group_ends)

    def roof_key(self) -> str:
        """Price the projection at the INT8 matrix peak."""
        return tensor_core_roof(torch.int8)
