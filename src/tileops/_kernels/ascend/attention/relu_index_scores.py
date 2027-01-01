"""Ascend BF16 index scores with an FP32 rectifier and live key windows."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.ascend.gemm.dense_product import contract as _contract
from tileops._kernels.attention.call_spec import ReLUIndexScoresFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


@functools.lru_cache(maxsize=32)
def _combine(rows, heads, keys, weighted):
    width = 128
    tiles = (keys + width - 1) // width
    jobs = rows * tiles
    blocks = min(64, jobs)

    @T.prim_func
    def main(
        products: T.Tensor((rows, heads, keys), "float32"),
        starts: T.Tensor((rows,), "int32"),
        ends: T.Tensor((rows,), "int32"),
        weights: T.Tensor((rows, heads), "float32") if weighted else None,
        out: T.Tensor((rows, keys), "float32"),
    ):
        with T.Kernel(blocks) as core:
            for task in T.serial(core, jobs, blocks):
                row = task // tiles
                start = task % tiles * width
                with T.SimtVF(threads=128):
                    for lane in T.Parallel(width):
                        key = start + lane
                        if key < keys:
                            if key >= starts[row] and key < ends[row]:
                                acc = T.alloc_local((1,), "float32")
                                acc[0] = 0.0
                                for head in T.serial(heads):
                                    val = T.max(products[row, head, key], 0.0)
                                    if weighted:
                                        acc[0] += val * weights[row, head]
                                    else:
                                        acc[0] += val
                                out[row, key] = acc[0]
                            else:
                                out[row, key] = -T.infinity("float32")

    return tilelang.compile(main, target="ascend", out_idx=[-1])


def _tiles(m, n):
    if m == 4 and n in (1024, 1032):
        return 16, 64, 64
    if m <= 32:
        return (16 if m <= 16 else 32), (256 if n >= 8192 else 128), 128
    if n <= 128 and m <= 2048:
        return 64, 128, 128
    return (128, 256, 64) if n >= 1024 else (128, 128, 128)


class AscendReLUIndexScoresKernel(Kernel, ReLUIndexScoresFwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call):
        if call.dim % 16 or call.dim <= 0:
            return "requires a positive head width divisible by 16"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, q, k, starts, ends, head_weights=None):
        b, s, h, d = q.shape
        n = k.shape[1]
        if not b or not s or not n:
            return q.new_empty((b, s, n), dtype=torch.float32)
        bm, bn, bk = _tiles(s * h, n)
        bk = next(z for z in (bk, 64, 32, 16) if d % z == 0)
        scores = _contract(b, s * h, n, d, bm, bn, bk)(q.view(b, s * h, d), k)
        args = (scores.view(b * s, h, n), starts.view(-1), ends.view(-1))
        if head_weights is not None:
            args = (*args, head_weights.view(b * s, h))
        if (b, s, h, d, n, head_weights is not None) in (
            (1, 2048, 4, 128, 512, False),
            (1, 4096, 4, 128, 1024, False),
            (1, 4096, 32, 128, 1024, True),
        ):
            reduce = _sum_heads(b * s, h, n, head_weights is not None, 512)
        else:
            reduce = _combine(b * s, h, n, head_weights is not None)
        return reduce(*args).view(b, s, n)


register_kernel_type("ReLUIndexScoresFwdOp", "ascend", AscendReLUIndexScoresKernel)


@functools.lru_cache(maxsize=16)
def _sum_heads(rows, heads, keys, weighted, width):
    assert keys % width == 0 and rows % 64 == 0 and heads in (4, 32)
    tiles = keys // width

    @T.prim_func
    def main(
        products: T.Tensor((rows, heads, keys), "float32"),
        starts: T.Tensor((rows,), "int32"),
        ends: T.Tensor((rows,), "int32"),
        weights: T.Tensor((rows, heads), "float32") if weighted else None,
        out: T.Tensor((rows, keys), "float32"),
    ):
        with T.Kernel(64) as core:
            x = T.alloc_shared((heads, width), "float32")
            result = T.alloc_shared((width,), "float32")
            w = T.alloc_shared((heads,), "float32")
            T.annotate_buffer_versions({x: 2, result: 2, w: 2})
            for t in T.Pipelined((rows * tiles) // 64, num_stages=2):
                job = t * 64 + core
                row = job // tiles
                start = job % tiles * width
                T.copy(products[row, :, start : start + width], x)
                if weighted:
                    T.copy(weights[row, :], w)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    zero = T.simd.vdup(T.float32(0), "float32", mask)
                    for part in T.serial(width // 64):
                        acc = T.simd.alloc_local(1, "float32")
                        acc[0] = zero
                        for h in T.serial(heads):
                            rectified = T.simd.vmax(T.simd.vld(x[h, part * 64]), zero, mask)
                            if weighted:
                                value = T.simd.vmul(
                                    rectified, T.simd.vld(w[h], dist="BRC_B32"), mask
                                )
                                acc[0] = T.simd.vadd(acc[0], value, mask)
                            else:
                                acc[0] = T.simd.vadd(acc[0], rectified, mask)
                        T.simd.vsts(result[part * 64], acc[0], mask)
                with T.SimtVF(threads=128):
                    for lane in T.Parallel(width):
                        if start + lane < starts[row] or start + lane >= ends[row]:
                            result[lane] = -T.infinity("float32")
                T.copy(result, out[row, start : start + width])

    return tilelang.compile(main, target="ascend", out_idx=[-1])
