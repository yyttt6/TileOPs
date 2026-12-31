"""Fused BF16 stream mixing and residual injection on Ascend."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.sequence_modeling.gated_stream_mean import GatedStreamMeanFwdInterface
from tileops._kernels.sequence_modeling.residual_stream_inject import (
    ResidualStreamInjectFwdInterface,
)
from tileops.backend._registry import register_kernel_type


@lru_cache(maxsize=64)
def _mean(tokens, streams, hidden, width):
    tiles = (hidden + width - 1) // width
    tasks = tokens * tiles
    grid = min(64, tasks)

    @T.prim_func
    def main(
        logits: T.Tensor((tokens, streams, hidden), "bfloat16"),
        values: T.Tensor((tokens, streams, hidden), "bfloat16"),
        out: T.Tensor((tokens, hidden), "bfloat16"),
    ):
        with T.Kernel(grid) as block:
            for task in T.serial(block, tasks, grid):
                token = task // tiles
                start = task % tiles * width
                with T.SimtVF(threads=128):
                    for j in T.Parallel(width):
                        if start + j < hidden:
                            total = T.alloc_local((1,), "float32")
                            total[0] = 0.0
                            for s in T.serial(streams):
                                x = T.cast(logits[token, s, start + j], "float32")
                                gate = T.cast(1.0 / (1.0 + T.exp(-x)), "bfloat16")
                                y = T.cast(values[token, s, start + j], "float32")
                                prod = T.cast(T.cast(gate, "float32") * y, "bfloat16")
                                total[0] += T.cast(prod, "float32")
                            out[token, start + j] = T.cast(total[0] / streams, "bfloat16")

    return tilelang.compile(main, target="ascend", out_idx=[2])


@lru_cache(maxsize=64)
def _inject(tokens, streams, hidden, width):
    tiles = (hidden + width - 1) // width
    tasks = tokens * tiles
    grid = min(64, tasks)

    @T.prim_func
    def main(
        residual: T.Tensor((tokens, streams, hidden), "bfloat16"),
        branch: T.Tensor((tokens, hidden), "bfloat16"),
        injection: T.Tensor((tokens, streams, 1), "bfloat16"),
        out: T.Tensor((tokens, streams, hidden), "bfloat16"),
    ):
        with T.Kernel(grid) as block:
            for task in T.serial(block, tasks, grid):
                token = task // tiles
                start = task % tiles * width
                with T.SimtVF(threads=128):
                    for j in T.Parallel(width):
                        if start + j < hidden:
                            x = T.cast(branch[token, start + j], "float32")
                            for s in T.serial(streams):
                                scale = T.cast(injection[token, s, 0], "float32")
                                # Round before adding to prevent contraction into an FP32 FMA.
                                bits = T.reinterpret(x * scale, "uint32")
                                bias = T.uint32(32767) + ((bits >> 16) & T.uint32(1))
                                rounded = (bits + bias) & T.uint32(4294901760)
                                update = T.reinterpret(rounded, "float32")
                                old = T.cast(residual[token, s, start + j], "float32")
                                out[token, s, start + j] = T.cast(old + update, "bfloat16")

    return tilelang.compile(main, target="ascend", out_idx=[3])


@lru_cache(maxsize=32)
def _four_stream(tokens, hidden, width, inject):
    """Reuse a contiguous branch panel across four updates in the unified buffer."""
    tiles = hidden // width
    grid = min(tokens * tiles, 64)
    bf = "bfloat16"

    @T.prim_func
    def main(
        data: T.Tensor((tokens, 4, hidden), bf),
        source: T.Tensor((tokens, hidden) if inject else (tokens, 4, hidden), bf),
        scales: T.Tensor((tokens, 4, 1), bf) if inject else None,
        output: T.Tensor((tokens, 4, hidden) if inject else (tokens, hidden), bf),
    ):
        with T.Kernel(grid) as core:
            a = T.alloc_shared((4, width), bf)
            b = T.alloc_shared((width,) if inject else (4, width), bf)
            y = T.alloc_shared((4, width) if inject else (width,), bf)
            weights = T.alloc_shared((16,), bf)
            for step in T.Pipelined(T.ceildiv(tokens * tiles, grid), num_stages=2):
                task = step * grid + core
                if task < tokens * tiles:
                    t = task // tiles
                    start = task % tiles * width
                    T.copy(data[t, :, start : start + width], a)
                    if inject:
                        T.copy(source[t, start : start + width], b)
                        T.copy(scales[t, :, 0], weights[:4])
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            for s in range(4):
                                scale = T.simd.vcvt(
                                    T.simd.vld(weights[s], dist="BRC_B16"), "float32", part=0
                                )
                                for i in range(width // 64):
                                    x = T.simd.vcvt(
                                        T.simd.vld(b[i * 64], dist="UNPK_B16"), "float32", part=0
                                    )
                                    old = T.simd.vcvt(
                                        T.simd.vld(a[s, i * 64], dist="UNPK_B16"), "float32", part=0
                                    )
                                    update = T.simd.vcvt(T.simd.vmul(x, scale, mask), bf, part=0)
                                    out = T.simd.vadd(
                                        old, T.simd.vcvt(update, "float32", part=0), mask
                                    )
                                    T.simd.vsts(
                                        y[s, i * 64], T.simd.vcvt(out, bf), mask, dist="PK_B32"
                                    )
                        T.copy(y, output[t, :, start : start + width])
                    else:
                        T.copy(source[t, :, start : start + width], b)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            one = T.simd.vdup(1.0, "float32")
                            for i in range(width // 64):
                                total = T.alloc_var("float32x64")
                                total = T.simd.vdup(0.0, "float32")
                                for s in T.unroll(4):
                                    l = T.simd.vcvt(
                                        T.simd.vld(a[s, i * 64], dist="UNPK_B16"), "float32", part=0
                                    )
                                    v = T.simd.vcvt(
                                        T.simd.vld(b[s, i * 64], dist="UNPK_B16"), "float32", part=0
                                    )
                                    z = T.simd.vexp(T.simd.vmuls(l, -1.0, mask), mask)
                                    gate = T.simd.vdiv(
                                        one, T.simd.vadds(z, 1.0, mask), mask, precision="ftz_true"
                                    )
                                    rounded = T.simd.vcvt(
                                        T.simd.vcvt(gate, bf, part=0), "float32", part=0
                                    )
                                    product = T.simd.vcvt(T.simd.vmul(rounded, v, mask), bf, part=0)
                                    total = T.simd.vadd(
                                        total, T.simd.vcvt(product, "float32", part=0), mask
                                    )
                                out = T.simd.vmuls(total, 0.25, mask)
                                T.simd.vsts(y[i * 64], T.simd.vcvt(out, bf), mask, dist="PK_B32")
                        T.copy(y, output[t, start : start + width])

    return tilelang.compile(main, target="ascend", out_idx=[-1])


def _width(hidden):
    return 2560 if hidden == 2560 else 256


class AscendGatedStreamMeanKernel(Kernel, GatedStreamMeanFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, logits, values):
        t, s, d = logits.shape
        width = _width(d)
        if s == 4 and d % width == 0:
            return _four_stream(t, d, width, False)(logits, values)
        return _mean(t, s, d, width)(logits, values)


class AscendResidualStreamInjectKernel(Kernel, ResidualStreamInjectFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, residual, branch, injection):
        t, s, d = residual.shape
        width = _width(d)
        if s == 4 and d % width == 0:
            return _four_stream(t, d, width, True)(residual, branch, injection)
        return _inject(t, s, d, width)(residual, branch, injection)


register_kernel_type("GatedStreamMeanFwdOp", "ascend", AscendGatedStreamMeanKernel)
register_kernel_type("ResidualStreamInjectFwdOp", "ascend", AscendResidualStreamInjectKernel)
