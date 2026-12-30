"""Ascend backend for dynamically routed quantized experts."""

import torch

from tileops._kernels.ascend.moe.grouped_gemm_swiglu_quant import make_kernel
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.moe.call_spec import MGroupedSwiGLUQuantCall, MGroupedSwiGLUQuantFwdInterface
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendGroupedSwiGLUQuantKernel"]


class AscendGroupedSwiGLUQuantKernel(Kernel, MGroupedSwiGLUQuantFwdInterface):
    """Specialize on tensor extents and read group boundaries during execution."""

    devices = frozenset({"npu"})

    def __init__(self, call: MGroupedSwiGLUQuantCall):
        super().__init__(device_index=call.device.index)
        props = torch.npu.get_device_properties(call.device.index)
        self._run = make_kernel(
            call.m, call.k, call.n, call.experts, props.cube_core_num, props.vector_core_num
        )

    def forward(self, x, weight, weight_scale, x_scale, group_ends):
        return self._run(x, weight, weight_scale, x_scale, group_ends)


register_kernel_type("MoEGroupedGEMMSwiGLUQuantFwdOp", "ascend", AscendGroupedSwiGLUQuantKernel)
