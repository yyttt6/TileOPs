"""Batched block-scaled products with one FP32 partial per K group."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T


@lru_cache(maxsize=32)
def _expand(rows, k, chunk):
    jobs = rows * (k // chunk)
    grid = min(64, jobs)

    @T.prim_func
    def main(
        weight: T.Tensor((rows, k), "float8_e4m3fn"),
        expanded: T.Tensor((rows, k), "bfloat16"),
    ):
        with T.Kernel(grid) as bx:
            x = T.alloc_shared((chunk,), "float8_e4m3fn")
            y = T.alloc_shared((chunk,), "bfloat16")
            for step in T.Pipelined(T.ceildiv(jobs, grid), num_stages=2):
                task = step * grid + bx
                if task < jobs:
                    row = task // (k // chunk)
                    first = task % (k // chunk) * chunk
                    T.copy(weight[row, first : first + chunk], x)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for i in range(chunk // 64):
                            codes = T.simd.vld(x[i * 64], "UNPK4_B8")
                            wide = T.simd.vcvt(codes, "float32", mask, part=0)
                            bf = T.simd.vcvt(wide, "bfloat16", mask, sat=False)
                            T.simd.vsts(y[i * 64], bf, mask, "PK_B32")
                    T.copy(y, expanded[row, first : first + chunk])

    return tilelang.compile(main, target="ascend", out_idx=[1])


@lru_cache(maxsize=64)
def _blocks(batch, m, n, k, bm, bn):
    mt = (m + bm - 1) // bm
    nt = (n + bn - 1) // bn
    groups = k // 128
    jobs = batch * mt * nt
    grid = min(32, jobs)

    @T.prim_func
    def main(
        act: T.Tensor((batch, m, k), "bfloat16"),
        weight: T.Tensor((batch, n, k), "bfloat16"),
        partial: T.Tensor((batch, m, groups, n), "float32"),
    ):
        with T.Kernel(grid) as bx:
            a = T.alloc_l1((bm, 128), "bfloat16")
            b = T.alloc_l1((bn, 128), "bfloat16")
            lhs = T.alloc_l0a((bm, 64), "bfloat16")
            rhs = T.alloc_l0b((bn, 64), "bfloat16")
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({a: 2, b: 2, lhs: 2, rhs: 2})
            for task in T.serial(bx, jobs, grid):
                bi = task // (nt * mt)
                row = task // nt % mt * bm
                col = task % nt * bn
                nr = T.min(m - row, bm)
                nc = T.min(n - col, bn)
                for group in T.Pipelined(groups, num_stages=2):
                    start = group * 128
                    T.copy(act[bi, row : row + nr, start : start + 128], a[:nr, :])
                    T.copy(weight[bi, col : col + nc, start : start + 128], b[:nc, :])
                    for half in T.serial(2):
                        T.copy(a[:nr, half * 64 : half * 64 + 64], lhs[:nr, :])
                        T.copy(b[:nc, half * 64 : half * 64 + 64], rhs[:nc, :])
                        T.gemm(
                            lhs[:nr, :],
                            rhs[:nc, :],
                            acc[:nr, :nc],
                            transpose_B=True,
                            clear_accum=half == 0,
                        )
                    T.copy(acc[:nr, :nc], partial[bi, row : row + nr, group, col : col + nc])

    return tilelang.compile(main, target="ascend", out_idx=[2])


@lru_cache(maxsize=32)
def _reduce(batch, m, n, groups):
    nt = (n + 127) // 128
    jobs = batch * m * nt
    grid = min(64, jobs)

    @T.prim_func
    def main(
        partial: T.Tensor((batch, m, groups, n), "float32"),
        scales: T.Tensor((batch, nt, groups), "float32"),
        output: T.Tensor((batch, m, n), "bfloat16"),
    ):
        with T.Kernel(grid) as core:
            for task in T.serial(core, jobs, grid):
                bi = task // (m * nt)
                row = task // nt % m
                tile = task % nt
                with T.SimtVF(threads=128):
                    for lane in T.Parallel(128):
                        col = tile * 128 + lane
                        if col < n:
                            total = T.alloc_local((1,), "float32")
                            total[0] = 0
                            for g in T.serial(groups):
                                total[0] += partial[bi, row, g, col] * scales[bi, tile, g]
                            output[bi, row, col] = T.cast(total[0], "bfloat16")

    return tilelang.compile(main, target="ascend", out_idx=[2])


def _schedule(m):
    return (16 if m <= 16 else 64), (128 if m == 40 else 256)


def project(a, b, scale):
    batch, m, k = a.shape
    n = b.shape[1]
    if not batch or not m or not n or not k:
        return a.new_zeros((batch, m, n))
    bm, bn = _schedule(m)
    chunk = next(z for z in (4096, 2048, 1024, 512, 256, 128) if k % z == 0)
    # Every E4M3 value has an exact BF16 representation. Keep the block
    # scale in FP32 and apply it to the corresponding 128-term dot product.
    w = _expand(batch * n, k, chunk)(b.view(batch * n, k))
    partial = _blocks(batch, m, n, k, bm, bn)(a, w.view_as(b))
    return _reduce(batch, m, n, k // 128)(partial, scale)
