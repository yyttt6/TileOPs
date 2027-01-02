"""Device-specific execution of FP8LightningIndexQueryFwdOp."""

from tileops._kernels.attention.call_spec import FP8LightningIndexQueryFwdInterface
from tileops._kernels.kernel_base import Kernel


class FP8LightningIndexQueryKernel(Kernel, FP8LightningIndexQueryFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, q, weights, cos, sin, seqlen_offsets):
        from tileops._kernels.ascend.attention.rotary_rows import index_query

        return index_query(q, weights, cos, sin, seqlen_offsets, self.call)
