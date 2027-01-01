"""Shape-specific Cube pipelines for BF16 projections."""

import functools

import tilelang
import tilelang.ascend.language as T


def project(c, a, b, bias, family, tiles):
    """Run only a schedule registered for the exact shape, layout and epilogue."""
    if family == "direct":
        return _pipeline(c.m, c.n, c.k, c.trans_a, c.trans_b, *tiles, "bfloat16")(a, b)
    raise ValueError(f"Unknown projection schedule {family}")


@functools.lru_cache(maxsize=64)
def _pipeline(m, n, k, ta, tb, bm, bn, bk, stages, out_dtype):
    mt = (m + bm - 1) // bm
    nt = n // bn
    nk = k // bk
    grid = min(32, mt * nt)
    left_shape = (k, m) if ta else (m, k)
    right_shape = (n, k) if tb else (k, n)
    assert (
        n % bn == 0 and k % bk == 0 and 2 * (bm + bn) * bk * stages <= 524288 and bm * bn <= 65536
    )
    dtype = "bfloat16"

    @T.prim_func
    def main(
        a: T.Tensor(left_shape, dtype),
        b: T.Tensor(right_shape, dtype),
        y: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(grid) as core:
            left = T.alloc_l1((bm, bk), dtype)
            right = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({left: stages, right: stages})
            for task in T.Persistent([mt * nt], grid, core):
                row = task // nt * bm
                col = task % nt * bn
                count = T.min(m - row, bm)
                for step in T.Pipelined(nk, num_stages=stages):
                    start = step * bk
                    if ta:
                        T.copy(
                            a[start : start + bk, row : row + count],
                            left[:count, :],
                            transpose=True,
                        )
                    else:
                        T.copy(a[row : row + count, start : start + bk], left[:count, :])
                    if tb:
                        if m <= 128:
                            T.copy(
                                b[col : col + bn, start : start + bk],
                                right,
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                        else:
                            T.copy(b[col : col + bn, start : start + bk], right)
                    else:
                        T.copy(b[start : start + bk, col : col + bn], right, transpose=True)
                    T.gemm(
                        left,
                        right,
                        acc,
                        transpose_B=True,
                        clear_accum=step == 0,
                        unit_flag_ctrl=T.Select(step == nk - 1, 3, 2),
                    )
                T.copy(acc[:count, :], y[row : row + count, col : col + bn], unit_flag_ctrl=3)

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )
