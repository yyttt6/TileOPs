"""Ascend BF16 index scores with an FP32 rectifier and live key windows."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.attention.call_spec import ReLUIndexScoresFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


@functools.lru_cache(maxsize=32)
def _contract(batch, m, n, k, bm, bn, bk):
    mad = min(64, bk)
    mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
    jobs = batch * mt * nt
    grid = min(32, jobs)
    dtype = "bfloat16"

    @T.prim_func
    def main(
        a: T.Tensor((batch, m, k), dtype),
        b: T.Tensor((batch, n, k), dtype),
        output: T.Tensor((batch, m, n), "float32"),
    ):
        with T.Kernel(grid) as bx:
            lhs = T.alloc_l1((bm, bk), dtype)
            rhs = T.alloc_l1((bn, bk), dtype)
            l0a = T.alloc_l0a((bm, mad), dtype)
            l0b = T.alloc_l0b((bn, mad), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({lhs: 2, rhs: 2, l0a: 2, l0b: 2})
            for wave in T.serial(T.ceildiv(jobs, grid)):
                task = wave * grid + bx
                if task < jobs:
                    bi = task // (mt * nt)
                    row = (task // nt % mt) * bm
                    col = task % nt * bn
                    rows, cols = T.min(bm, m - row), T.min(bn, n - col)
                    for step in T.Pipelined(k // bk, num_stages=2):
                        first = step * bk
                        T.copy(a[bi, row : row + rows, first : first + bk], lhs[:rows, :])
                        T.copy(b[bi, col : col + cols, first : first + bk], rhs[:cols, :])
                        for part in T.serial(bk // mad):
                            base = part * mad
                            T.copy(lhs[:rows, base : base + mad], l0a[:rows, :])
                            T.copy(rhs[:cols, base : base + mad], l0b[:cols, :])
                            T.gemm(
                                l0a[:rows, :],
                                l0b[:cols, :],
                                acc[:rows, :cols],
                                transpose_B=True,
                                clear_accum=(step == 0 and part == 0),
                            )
                    T.copy(
                        acc[:rows, :cols],
                        output[bi, row : row + rows, col : col + cols],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[2])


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
        reduce = _combine(b * s, h, n, head_weights is not None)
        return reduce(*args).view(b, s, n)


register_kernel_type("ReLUIndexScoresFwdOp", "ascend", AscendReLUIndexScoresKernel)
