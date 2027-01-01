"""Shape-specific Cube pipelines for BF16 projections."""

import functools

import tilelang
import tilelang.ascend.language as T


def project(c, a, b, bias, family, tiles):
    """Run only a schedule registered for the exact shape, layout and epilogue."""
    if family == "direct":
        return _pipeline(c.m, c.n, c.k, c.trans_a, c.trans_b, *tiles, "bfloat16")(a, b)
    if family == "bias":
        return _qkv_bias(c.m, *tiles)(a, b, bias)
    if family == "swizzled":
        return _persistent_nt(c.m, c.n, c.k, *tiles, "bfloat16")(a, b)
    if family == "column":
        return _pipeline(c.m, c.n, c.k, c.trans_a, c.trans_b, *tiles[:4], "bfloat16", tiles[4])(
            a, b
        )
    raise ValueError(f"Unknown projection schedule {family}")


@functools.lru_cache(maxsize=64)
def _pipeline(m, n, k, ta, tb, bm, bn, bk, stages, out_dtype, column_stride=0):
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
                if column_stride:
                    cell = task // 32 * 32 + task * column_stride % 32
                    row = cell % mt * bm
                    col = cell // mt * bn
                else:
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


@functools.lru_cache(maxsize=8)
def _qkv_bias(m, bm, bk, stages):
    n, k, bn = 4608, 3584, 144
    vm = bm // 2
    nr = max(1, m // bm)
    dt = "bfloat16"

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dt),
        B: T.Tensor((n, k), dt),
        Bias: T.Tensor((n,), dt),
        D: T.Tensor((m, n), dt),
    ):
        with T.MixedKernel(32, sids=2) as (core, sid):
            lhs = T.alloc_l1((bm, bk), dt)
            rhs = T.alloc_l1((bn, bk), dt)
            acc = T.alloc_l0c((bm, bn), "float32")
            values = T.alloc_shared((vm, bn), "float32")
            offset = T.alloc_shared((bn,), dt)
            output = T.alloc_shared((vm, bn), dt)
            T.annotate_buffer_versions(
                {lhs: stages, rhs: stages, acc: 1, values: 1, offset: 1, output: 1}
            )
            col = core * bn
            T.copy(Bias[col : col + bn], offset)
            for row_tile in T.serial(nr):
                row = row_tile * bm
                for z in T.Pipelined(k // bk, num_stages=stages):
                    start = z * bk
                    if m == 1:
                        T.copy(A[:, start : start + bk], lhs[:1, :])
                    else:
                        T.copy(A[row : row + bm, start : start + bk], lhs)
                    T.copy(B[col : col + bn, start : start + bk], rhs)
                    T.gemm(lhs, rhs, acc, transpose_B=True, clear_accum=z == 0)
                T.dual_copy(acc, values)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    edge = T.simd.update_mask(16, 32)
                    for j in T.unroll(3, explicit=True):
                        off = T.min(j * 64, 80)
                        bias = T.simd.vcvt(
                            T.simd.vld(offset[off], "UNPK_B16"), "float32", mask, part=0
                        )
                        for r in T.serial(vm):
                            val = T.simd.vadd(T.simd.vld(values[r, off]), bias, mask)
                            if j == 1:
                                T.simd.vsts(
                                    output[r, off],
                                    T.simd.vcvt(val, dt, round="ROUND_R", sat=False, part=0),
                                    edge,
                                    dist="PK_B32",
                                )
                            else:
                                T.simd.vsts(
                                    output[r, off],
                                    T.simd.vcvt(val, dt, round="ROUND_R", sat=False, part=0),
                                    mask,
                                    dist="PK_B32",
                                )
                if m == 1:
                    if sid == 0:
                        T.copy(output[:1, :], D[:1, col : col + bn])
                else:
                    base = row + sid * vm
                    T.copy(output, D[base : base + vm, col : col + bn])

    return tilelang.compile(
        main, target="ascend", out_idx=[3], pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=32)
def _persistent_nt(m, n, k, bm, bn, bk, stages, out):
    from tileops._kernels.ascend.gemm.persistent import swizzled_persistent

    return tilelang.compile(
        swizzled_persistent.build(m, n, k, True, "bfloat16", bm, bn, bk, stages, out_dtype=out),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )
