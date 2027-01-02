"""Common NT product with an FP32 accumulator and output."""

import functools

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=32)
def contract(batch, m, n, k, bm, bn, bk, dtype="bfloat16"):
    mad = min(64, bk)
    mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
    jobs = batch * mt * nt
    grid = min(32, jobs)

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
