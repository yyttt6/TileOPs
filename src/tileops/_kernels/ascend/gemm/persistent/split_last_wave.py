"""Distribute a short final wave over 32 of the 36 Cube cores."""

import tilelang.ascend.language as T


def build(m: int, n: int, k: int, dtype: str, out_dtype: str | None = None):
    """Run complete 256-square tiles, then partition the remaining output rectangles.

    Four tiles remain on the 4096-wide projection and sixteen on the 7168-wide
    projections. Each core in the last wave owns one 128x64 or 128x256 output
    respectively, with the full reduction. No atomics or temporary GM output.
    """
    result_dtype = out_dtype or dtype
    cores, window = 36, 4
    bm, bn, bk = 256, 256, 128
    if m != 4096 or n not in (4096, 7168) or k <= 0 or k % bk:
        raise ValueError("split last wave requires the aligned 4096-row projections")
    if dtype not in ("bfloat16", "float16"):
        raise ValueError("split last wave requires 16-bit floats")
    mt, nt, kt = m // bm, n // bn, k // bk
    waves, left = divmod(mt * nt, cores)
    col_parts = 4 if left == 4 else 1
    tail_m, tail_n = bm // 2, bn // col_parts
    tail_jobs = left * 2 * col_parts

    # The two sets of L1 allocations coexist. Each needs its own NZ pitch.
    # Main + tail uses 480 KiB (4096) or 448 KiB (7168). A single FP32
    # accumulator occupies all of L0C. The tail reuses it with a compact view.
    stages = 3 if tail_n == 64 else 2

    @T.macro
    def compute(A, B, D, acc, i, j, h, w, versions):
        a = T.alloc_l1((h, bk), dtype)
        b = T.alloc_l1((w, bk), dtype)
        T.annotate_buffer_versions({a: versions, b: versions})
        for z in T.Pipelined(kt, num_stages=versions):
            T.copy(A[i : i + h, z * bk : (z + 1) * bk], a)
            T.copy(B[j : j + w, z * bk : (z + 1) * bk], b)
            T.gemm(
                a,
                b,
                acc[0:h, 0:w],
                transpose_B=True,
                clear_accum=z == 0,
                unit_flag_ctrl=T.Select(z == kt - 1, 3, 2),
            )
        T.copy(acc[0:h, 0:w], D[i : i + h, j : j + w], unit_flag_ctrl=3)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dtype), B: T.Tensor((n, k), dtype), D: T.Tensor((m, n), result_dtype)
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(cores) as bx:
            acc = T.alloc_l0c((bm, bn), "float32")
            for t in T.serial(waves):
                idx = t * cores + bx
                row = idx // (nt * window)
                mi = (row * window + idx % window) * bm
                col = idx // window % nt
                ni = T.Select(row % 2 == 0, col, nt - 1 - col) * bn
                compute(A, B, D, acc, mi, ni, bm, bn, stages)
            if bx < tail_jobs:
                # The last four-row window walks N backwards on both shapes.
                tail = waves * cores + bx // (2 * col_parts)
                ti = (mt - window + tail % window) * bm + (bx // col_parts % 2) * tail_m
                tj = (nt - 1 - tail // window % nt) * bn + (bx % col_parts) * tail_n
                compute(A, B, D, acc, ti, tj, tail_m, tail_n, 2)

    return main
