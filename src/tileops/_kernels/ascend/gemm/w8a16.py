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


_REDUCE_ROWS = {40: 4, 64: 4}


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
    if (batch, n, k) == (8, 1024, 4096) and m in _REDUCE_ROWS:
        return _block_sum(batch, m, n, k // 128, _REDUCE_ROWS[m])(partial, scale)
    return _reduce(batch, m, n, k // 128)(partial, scale)


@lru_cache(maxsize=16)
def _block_sum(batch, m, n, groups, step):
    tiles = n // 128
    chunks = m // step
    jobs = batch * tiles * chunks
    assert m % step == n % 128 == jobs % 64 == 0

    @T.prim_func
    def main(
        x: T.Tensor((batch, m, groups, n), "float32"),
        scales: T.Tensor((batch, tiles, groups), "float32"),
        out: T.Tensor((batch, m, n), "bfloat16"),
    ):
        with T.Kernel(64) as core:
            data = T.alloc_shared((step, groups, 128), "float32")
            weight = T.alloc_shared((groups,), "float32")
            y = T.alloc_shared((step, 128), "bfloat16")
            T.annotate_buffer_versions({data: 2, weight: 2, y: 2})
            for t in T.Pipelined(jobs // 64, num_stages=2):
                job = t * 64 + core
                start = (job % tiles) * 128
                row = (job // tiles % chunks) * step
                bi = job // (tiles * chunks)
                T.copy(x[bi, row : row + step, :, start : start + 128], data)
                T.copy(scales[bi, job % tiles, :], weight)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for r in T.serial(step):
                        left = T.simd.alloc_local(1, "float32")
                        right = T.simd.alloc_local(1, "float32")
                        left[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        right[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        for g in T.serial(groups):
                            scale = T.simd.vld(weight[g], dist="BRC_B32")
                            left[0] = T.simd.vadd(
                                left[0], T.simd.vmul(T.simd.vld(data[r, g, 0]), scale, mask), mask
                            )
                            right[0] = T.simd.vadd(
                                right[0], T.simd.vmul(T.simd.vld(data[r, g, 64]), scale, mask), mask
                            )
                        T.simd.vsts(
                            y[r, 0],
                            T.simd.vcvt(left[0], "bfloat16", round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                        T.simd.vsts(
                            y[r, 64],
                            T.simd.vcvt(right[0], "bfloat16", round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                T.copy(y, out[bi, row : row + step, start : start + 128])

    return tilelang.compile(main, target="ascend", out_idx=[2])
