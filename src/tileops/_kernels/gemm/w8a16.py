"""Ascend W8A16 kernel, loaded lazily for other backend installations."""

from tileops._kernels.gemm.call_spec import BMMW8A16FwdInterface
from tileops._kernels.kernel_base import Kernel


class BMMW8A16Kernel(Kernel, BMMW8A16FwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, a, b, scale, out=None):
        from tileops._kernels.ascend.gemm.w8a16 import project

        value = project(a.contiguous(), b, scale)
        return value if out is None else out.copy_(value)
