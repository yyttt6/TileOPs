"""Combine native residual, pre-mixing and normalization stages."""

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.sequence_modeling.hyper_connection.call_spec import (
    HyperConnectionPostPreFwdInterface,
)


class HyperConnectionPostPreKernel(Kernel, HyperConnectionPostPreFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        from tileops._kernels.ascend.sequence_modeling.hyper_connection import (
            AscendHyperConnectionPostKernel,
            AscendHyperConnectionPreKernel,
        )

        super().__init__(device_index=call.device.index)
        self.call = call
        self.post = AscendHyperConnectionPostKernel(call)
        self.pre = AscendHyperConnectionPreKernel(call)
        self.pre.post_pre_dtype = self.dtype_to_str(call.mix_dtype)

    def forward(
        self, x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight
    ):
        from tileops._kernels.ascend.norm.rms_norm import build

        y = self.post(x, residual, post_layer_mix, comb_res_mix)
        post, comb, layer = self.pre(y, fn, hc_scale, hc_base)
        if layer.numel():
            d = self.call.c
            rms = build(layer.numel() // d, d, "bfloat16", self.call.norm_eps, True)
            layer = rms(layer.view(-1, d), norm_weight).view_as(layer)
        return y, post.to(self.call.mix_dtype), comb.to(self.call.mix_dtype), layer
