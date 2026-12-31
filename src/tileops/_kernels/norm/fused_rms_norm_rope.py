"""Device-specific execution of FusedRMSNormRoPEFwdOp."""

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.norm.call_spec import FusedRMSNormRoPEFwdInterface


class FusedRMSNormRoPEKernel(Kernel, FusedRMSNormRoPEFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, x, weight, cos, sin, seqlen_offsets):
        from tileops._kernels.ascend.attention.rotary_rows import prepare_rows

        return prepare_rows(x, weight, cos, sin, seqlen_offsets, self.call)
