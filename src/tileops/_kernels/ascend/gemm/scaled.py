"""Ascend mixed Cube/Vector GEMM with FP32 row and column scaling."""

import functools

import tilelang
import tilelang.ascend.language as T


def scaled_program(
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    per_token: bool,
    per_channel: bool,
    operand: str,
    tile_m: int,
    tile_k: int,
    stages: int,
    blocks: int = 36,
    unit_flags: bool = False,
    has_bias: bool = False,
    tile_n: int = 256,
    split_tail: bool = False,
):
    """Hand the accumulator to two vector cores without an intermediate GM tensor.

    Each vector core scales half the columns. Inputs are either INT8
    with INT32 accumulation or E4M3FN with FP32 accumulation. In both cases
    apply the two scales in FP32 in token, then channel order. Add the
    optional bias in FP32 before the single conversion to the output dtype.
    """
    if operand not in ("int8", "float8_e4m3fn") or tile_m not in (16, 64, 128, 208, 256):
        raise ValueError("invalid mixed GEMM operand or row tile")
    if tile_n not in (128, 160, 192, 224, 256) or min(m, n, k, stages) <= 0 or tile_k != 256:
        raise ValueError("invalid mixed GEMM tile geometry")
    prefix = k % tile_k
    if prefix and (prefix != 128 or k < tile_k or tile_n != 256 or not unit_flags):
        raise ValueError("the optional K prefix must be a complete 128-element MAD")
    if tile_n != 160 and n % tile_n:
        raise ValueError("the wide epilogue requires complete column tiles")
    if has_bias and tile_n != 256:
        raise ValueError("bias requires 256 columns")
    if 0 < n % tile_n <= tile_n // 2:
        raise ValueError("both vector cores must have at least one active column")
    if (tile_m + tile_n) * (tile_k * stages + prefix) > 512 * 1024:
        raise ValueError("mixed GEMM operands exceed L1 capacity")
    acc_dtype = "int32" if operand == "int8" else "float32"
    vm, vn = tile_m, tile_n // 2
    m_tiles = -(-m // tile_m)
    has_tail = m % tile_m != 0
    n_tiles = -(-n // tile_n)
    has_col_tail = n % tile_n != 0
    second = vn - 64
    k_tiles = k // tile_k
    out_tiles = m_tiles * n_tiles
    # Both 448 tiles on 36 cores and 176 tiles on 32 cores leave
    # sixteen tiles in the last wave.
    # Give the two halves of each rectangle to independent cores.
    limit = out_tiles // blocks * blocks
    if split_tail and (
        operand != "float8_e4m3fn"
        or tile_m != 256
        or tile_n not in (192, 256)
        or has_tail
        or has_col_tail
        or prefix
        or not unit_flags
        or (out_tiles - limit) * 2 > blocks
    ):
        raise ValueError("split tail needs complete FP8 tiles and two cores per final tile")
    jobs = limit + 2 * (out_tiles - limit) if split_tail else out_tiles
    window = min(4, m_tiles)
    # Reserve just the last (possibly partial) window. A wider tail would
    # reverse the column order partway through a window and skip outputs.
    main_row = (m_tiles - 1) // window
    tail_window = m_tiles - main_row * window
    scale_a_shape = (m, 1) if per_token else (1, 1)
    scale_b_shape = (1, n) if per_channel else (1, 1)

    @T.macro
    def swizzle(tile_idx):
        m_tile = T.alloc_var("int32")
        n_tile = T.alloc_var("int32")
        row_idx = tile_idx // n_tiles // window
        if row_idx < main_row:
            m_tile = row_idx * window + tile_idx % window
            n_tile = tile_idx // window % n_tiles
        else:
            tail_idx = tile_idx - main_row * window * n_tiles
            m_tile = main_row * window + tail_idx % tail_window
            n_tile = tail_idx // tail_window % n_tiles
        if row_idx % 2 != 0:
            n_tile = n_tiles - 1 - n_tile
        return (m_tile, n_tile)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), operand),
        B: T.Tensor((n, k), operand),
        ScaleA: T.Tensor(scale_a_shape, "float32"),
        ScaleB: T.Tensor(scale_b_shape, "float32"),
        Bias: T.Tensor((n,), out_dtype) if has_bias else None,
        D: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((tile_m, tile_k), operand)
            b_l1 = T.alloc_l1((tile_n, tile_k), operand)
            if prefix:
                prefix_a = T.alloc_l1((tile_m, prefix), operand)
                prefix_b = T.alloc_l1((tile_n, prefix), operand)
            if split_tail:
                ax = T.alloc_l0a((tile_m, 128), operand)
                bx0 = T.alloc_l0b((tile_n, 128), operand)
                T.annotate_buffer_versions({ax: 2, bx0: 2})
            acc = T.alloc_l0c((tile_m, tile_n), acc_dtype)
            val_ub = T.alloc_shared((vm, vn), acc_dtype)
            out_ub = T.alloc_shared((vm, vn), out_dtype)
            sa_ub = T.alloc_shared((vm if per_token else 1,), "float32")
            sb_ub = T.alloc_shared((vn if per_channel else 1,), "float32")
            if has_bias:
                bias = T.alloc_shared((vn,), out_dtype)
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages})
            for tile_idx in T.Persistent([jobs], blocks, bx):
                if split_tail:
                    idx = T.Select(tile_idx < limit, tile_idx, limit + (tile_idx - limit) // 2)
                    m_start = (idx // n_tiles) * tile_m + T.Select(
                        tile_idx < limit, 0, tile_idx % 2 * 128
                    )
                    n_start = idx % n_tiles * tile_n
                    # The mutable scalar makes the L0 layout follow the MAD height.
                    live = T.alloc_var("int32", init=tile_m)
                    if tile_idx >= limit:
                        live = 128
                    T.assume(live >= 128 and live <= tile_m)
                    T.assume(m_start >= 0 and m_start + live <= m)
                    for z in T.Pipelined(k_tiles, num_stages=stages):
                        lo = z * tile_k
                        T.copy(A[m_start : m_start + live, lo : lo + tile_k], a_l1[:live, :])
                        T.copy(B[n_start : n_start + tile_n, lo : lo + tile_k], b_l1)
                        for j in range(tile_k // 128):
                            T.copy(a_l1[:live, j * 128 : j * 128 + 128], ax[:live, :])
                            T.copy(b_l1[:, j * 128 : j * 128 + 128], bx0)
                            T.gemm(
                                ax[:live, :],
                                bx0,
                                acc[:live, :],
                                transpose_B=True,
                                clear_accum=z == 0 and j == 0,
                                unit_flag_ctrl=T.Select(
                                    z == k_tiles - 1 and j == tile_k // 128 - 1, 3, 2
                                ),
                            )
                    T.dual_copy(acc[:live, :], val_ub[:live, :], unit_flag_ctrl=3)
                else:
                    m_tile, n_tile = swizzle(tile_idx)
                    m_start = m_tile * tile_m
                    n_start = n_tile * tile_n
                    # Keep the physical L1 and L0C pitch constant. Restrict both
                    # the producer and the vector drain to the live M rows.
                    live = T.min(m - m_start, vm) if has_tail else vm
                    if has_tail:
                        T.assume(live >= 1 and live <= vm)
                    width = T.min(tile_n, n - n_start) if has_col_tail else tile_n
                    if has_col_tail:
                        T.assume(width > 0 and width <= tile_n)
                    if prefix:
                        # Separate L1 buffers leave the full-depth ring free to rotate.
                        T.copy(A[m_start : m_start + live, :prefix], prefix_a[:live, :])
                        T.copy(B[n_start : n_start + tile_n, :prefix], prefix_b)
                        T.gemm(
                            prefix_a,
                            prefix_b,
                            acc,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=2,
                        )
                    for ki in T.Pipelined(
                        k_tiles, num_stages=stages, annotations={"enable_offset": True}
                    ):
                        start = prefix + ki * tile_k
                        with T.Stage(0), T.Task():
                            T.copy(
                                A[m_start : m_start + live, start : start + tile_k], a_l1[:live, :]
                            )
                            T.copy(
                                B[n_start : n_start + width, start : start + tile_k],
                                b_l1[:width, :],
                            )
                        with T.Stage(1), T.Task():
                            T.gemm(
                                a_l1,
                                b_l1,
                                acc,
                                transpose_B=True,
                                clear_accum=False if prefix else ki == 0,
                                unit_flag_ctrl=T.Select(ki == k_tiles - 1, 3, 2)
                                if unit_flags
                                else None,
                            )
                    T.dual_copy(acc, val_ub, unit_flag_ctrl=3 if unit_flags else None)
                col_start = n_start + sid * vn
                if per_token:
                    T.copy(ScaleA[m_start : m_start + live, 0], sa_ub[:live])
                else:
                    T.copy(ScaleA[0:1, 0], sa_ub)
                cols = T.min(vn, n - col_start) if has_col_tail else vn
                if has_col_tail:
                    T.assume(cols > 0 and cols <= vn)
                if per_channel:
                    T.copy(ScaleB[0, col_start : col_start + cols], sb_ub[:cols])
                else:
                    T.copy(ScaleB[0, 0:1], sb_ub)
                if has_bias:
                    T.copy(Bias[col_start : col_start + vn], bias)
                with T.SimdVF():
                    if has_bias:
                        shift0 = T.simd.vcvt(T.simd.vld(bias[0], "UNPK_B16"), "float32")
                        shift1 = T.simd.vcvt(T.simd.vld(bias[64], "UNPK_B16"), "float32")
                    mask = T.simd.pset(32)
                    # End the second 64-lane load at the physical row boundary.
                    # Only store the non-overlapping prefix from the first load.
                    if vn == 64:
                        first_mask = mask
                    elif vn == 80:
                        first_mask = T.simd.pset(32, "PAT_VL16")
                    elif vn < 128:
                        first_mask = T.simd.update_mask(second, 32)
                    else:
                        first_mask = mask
                    if per_channel:
                        sb0 = T.simd.vld(sb_ub[0])
                        if vn > 64:
                            sb1 = T.simd.vld(sb_ub[second])
                    else:
                        sb0 = T.simd.vld(sb_ub[0], "BRC_B32")
                        sb1 = sb0
                    if not per_token:
                        sa_const = T.simd.vld(sa_ub[0], "BRC_B32")
                    for r in T.serial(live):
                        sa = T.simd.vld(sa_ub[r], "BRC_B32") if per_token else sa_const
                        v0 = T.simd.vld(val_ub[r, 0])
                        if operand == "int8":
                            v0 = T.simd.vcvt(v0, "float32")
                        v0 = T.simd.vmul(T.simd.vmul(v0, sa, mask), sb0, mask)
                        if has_bias:
                            v0 = T.simd.vadd(v0, shift0, mask)
                        T.simd.vsts(
                            out_ub[r, 0], T.simd.vcvt(v0, out_dtype), first_mask, dist="PK_B32"
                        )
                        if vn > 64:
                            v1 = T.simd.vld(val_ub[r, second])
                            if operand == "int8":
                                v1 = T.simd.vcvt(v1, "float32")
                            v1 = T.simd.vmul(T.simd.vmul(v1, sa, mask), sb1, mask)
                            if has_bias:
                                v1 = T.simd.vadd(v1, shift1, mask)
                            T.simd.vsts(
                                out_ub[r, second], T.simd.vcvt(v1, out_dtype), mask, dist="PK_B32"
                            )
                T.copy(
                    out_ub[:live, :cols], D[m_start : m_start + live, col_start : col_start + cols]
                )

    return main


# Row and column tiles for FP8 products with one scale per tensor.
TENSOR_SCALE_TILES = {
    (128, 2112, 7168): (128, 192),
    (128, 7168, 2048): (128, 224),
    (4096, 2112, 7168): (256, 192),
    (4096, 7168, 2048): (256, 256),
}


def _two_panel_fp8_program(m: int, n: int, k: int):
    """Share each L1 weight tile between two full 128-row FP8 products."""
    bn = 192 if n == 2304 else 256
    bk, stages, window = 256, 4, 4
    fp8 = "float8_e4m3fn"
    mt, nt, kt = m // 256, n // bn, k // bk
    vn = bn // 2
    assert m % 256 == n % bn == k % bk == mt % window == mt * nt % 32 == 0
    assert (256 + bn) * bk * stages <= 512 * 1024
    assert 256 * vn * 6 + 4 * (256 + vn) <= 232 * 1024

    @T.macro
    def drain(value, sa, sb, y, offset):
        with T.SimdVF():
            mask = T.simd.pset(32)
            # The 96-column panel has overlapping vector loads. Commit
            # only the first 32 lanes of the first vector in that case.
            head = T.simd.pset(32, "PAT_VL32") if vn == 96 else mask
            sb0 = T.simd.vld(sb[0])
            sb1 = T.simd.vld(sb[vn - 64])
            for r in T.serial(128):
                gain = T.simd.vld(sa[offset + r], "BRC_B32")
                x0 = T.simd.vmul(T.simd.vmul(T.simd.vld(value[r, 0]), gain, mask), sb0, mask)
                x1 = T.simd.vmul(T.simd.vmul(T.simd.vld(value[r, vn - 64]), gain, mask), sb1, mask)
                T.simd.vsts(y[offset + r, 0], T.simd.vcvt(x0, "bfloat16"), head, "PK_B32")
                T.simd.vsts(y[offset + r, vn - 64], T.simd.vcvt(x1, "bfloat16"), mask, "PK_B32")

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        B: T.Tensor((n, k), fp8),
        SA: T.Tensor((m, 1), "float32"),
        SB: T.Tensor((1, n), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (bx, sid):
            a = T.alloc_l1((128, bk), fp8)
            a1 = T.alloc_l1((128, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            # The accumulators start 128 KiB apart, including on the
            # 192-column route. Only the first bn columns are live.
            c = T.alloc_l0c((128, 256), "float32")
            c1 = T.alloc_l0c((128, 256), "float32")
            v = T.alloc_shared((128, vn), "float32")
            v1 = T.alloc_shared((128, vn), "float32")
            y = T.alloc_shared((256, vn), "bfloat16")
            sa = T.alloc_shared((256,), "float32")
            sb = T.alloc_shared((vn,), "float32")
            T.annotate_buffer_versions(
                {a: stages, a1: stages, b: stages, c: 1, c1: 1, v: 1, v1: 1, sa: 1, sb: 1, y: 1}
            )
            for t in T.Persistent([mt * nt], 32, bx):
                row = (t // (nt * window) * window + t % window) * 256
                col = t // window % nt * bn
                start = col + sid * vn
                for z in T.Pipelined(kt, num_stages=stages, annotations={"enable_offset": True}):
                    lo = z * bk
                    with T.Stage(0), T.Task():
                        T.copy(A[row : row + 128, lo : lo + bk], a)
                        T.copy(A[row + 128 : row + 256, lo : lo + bk], a1)
                        T.copy(B[col : col + bn, lo : lo + bk], b)
                    with T.Stage(2), T.Task():
                        T.gemm(
                            a,
                            b,
                            c[:, :bn],
                            transpose_B=True,
                            clear_accum=z == 0,
                            unit_flag_ctrl=T.Select(z == kt - 1, 3, 2),
                        )
                        T.gemm(
                            a1,
                            b,
                            c1[:, :bn],
                            transpose_B=True,
                            clear_accum=z == 0,
                            unit_flag_ctrl=T.Select(z == kt - 1, 3, 2),
                        )
                # Transfer both panels to private vector buffers before
                # applying the live token and output channel scales.
                T.dual_copy(c1[:, :bn], v1, unit_flag_ctrl=3)
                T.dual_copy(c[:, :bn], v, unit_flag_ctrl=3)
                T.copy(SA[row : row + 256, 0], sa)
                T.copy(SB[0, start : start + vn], sb)
                drain(v, sa, sb, y, 0)
                drain(v1, sa, sb, y, 128)
                T.copy(y, D[row : row + 256, start : start + vn])

    return main


@functools.lru_cache(maxsize=64)
def scaled_fp8(m: int, n: int, k: int, out_dtype: str, row_column_scales: bool, blocks: int = 36):
    """Compile an aligned FP8 product with tensor or row/column scales."""
    if (
        blocks == 32
        and row_column_scales
        and out_dtype == "bfloat16"
        and (m, n, k) in {(4096, 2304, 7168), (4096, 7168, 2304)}
    ):
        return tilelang.compile(
            _two_panel_fp8_program(m, n, k),
            target="ascend",
            out_idx=-1,
            pass_configs={"tl.enable_fast_math": False},
        )
    if row_column_scales:
        split_tail = (blocks, m, n, k) == (36, 4096, 7168, 2304)
    else:
        split_tail = (blocks, m, n, k) in {(32, 4096, 2112, 7168), (36, 4096, 7168, 2048)}
    partial_rows = (
        blocks == 36
        and row_column_scales
        and (m, n, k)
        in {
            (1024, 7168, 18432),
            (4096, 8192, 28672),
        }
    )
    narrow_columns = blocks == 36 and row_column_scales and (m, n, k) == (4096, 7168, 18432)
    use_flags = (
        blocks == 32 or not row_column_scales or partial_rows or narrow_columns or split_tail
    )
    if row_column_scales:
        tile_m = 208 if partial_rows else 256
        # Twelve 192-column tiles fill six complete waves on the 32-core
        # projection. Nine 256-column tiles leave half a wave idle.
        if blocks == 32 and (m, n, k) == (4096, 2304, 7168):
            tile_n = 192
        else:
            tile_n = 160 if narrow_columns else 256
    else:
        tile_m, tile_n = TENSOR_SCALE_TILES[m, n, k]
    return tilelang.compile(
        scaled_program(
            m,
            n,
            k,
            out_dtype,
            row_column_scales,
            row_column_scales,
            "float8_e4m3fn",
            tile_m,
            256,
            4 if use_flags and not (split_tail and row_column_scales) else 3,
            blocks,
            unit_flags=use_flags,
            tile_n=tile_n,
            split_tail=split_tail,
        ),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )
