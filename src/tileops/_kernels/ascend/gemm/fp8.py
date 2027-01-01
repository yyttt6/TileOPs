"""Ascend 950 FP8 GEMM with per-tensor or arbitrary FP32 block scales.

Per-tensor scaling uses a native FP8 Cube product followed by a vector epilogue.
Block scaling combines native FP8 partial products in FP32 on the vector cores,
or folds both operands into FP16. The E8M0 slots cannot encode arbitrary FP32 scales.
One-row contractions stream the original operands and scales when their UB footprint fits,
avoiding both folded operands and the extra launches.
"""

import functools
import math
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.carver.arch.driver import get_num_cube_cores

import tileops.backend._registry
from tileops._kernels.ascend.gemm.scaled import TENSOR_SCALE_TILES, scaled_fp8
from tileops._kernels.gemm import GEMMFP8Call, GEMMFP8FwdInterface
from tileops._kernels.kernel_base import Kernel

__all__ = ["AscendGEMMFP8Kernel"]

_OPERAND = "float8_e4m3fn"
_ACC = "float32"
_OUT_DTYPE_NAMES = {torch.bfloat16: "bfloat16", torch.float16: "float16"}
_NUM_AIV_CORES = 64
_CAST_STAGES = 2


def _tiles(m: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """The tile ``(tile_m, tile_n, tile_k, stages, blocks)`` one call runs with.

    A 256-deep K stage with two operand versions is what this GEMM wants at every row
    count, so the row tile is what gives: it grows with the call up to the 256 rows the
    L0C budget allows, and shrinks by 64 rows when the L1 operand budget cannot hold the
    deeper stage at 256. Row tiles below that stay narrow so a short call does not
    compute rows it has no tokens for. The column tile prefers 224, which splits 7168
    into exactly 32 tiles — one per Cube core.
    """
    tile_m = 16 if m <= 16 else 64 if m <= 64 else 128 if m <= 256 else 256
    tile_n = next(d for d in (224, 256, 128, *range(240, 15, -16)) if n % d == 0)
    tile_k = 256 if k % 256 == 0 else 128
    while tile_m > 16 and (tile_m + tile_n) * tile_k * 2 > 512 * 1024:
        tile_m -= 64
    return tile_m, tile_n, tile_k, 2, 32


def _fp8_program(
    m: int, n: int, k: int, tile_m: int, tile_n: int, tile_k: int, stages: int, blocks: int
):
    """Build one ``D = A @ B.T`` in FP32 over ``float8_e4m3fn`` operands.

    One persistent block per Cube core walks the output tiles; each tile stages its
    operands through L1 and hands 64-deep MAD slices to the cube.
    """
    mad_k = 64  # one MAD step: two L0 versions of a 128-row FP8 operand take 16 KiB
    k_tiles = -(-k // tile_k)
    if k % tile_k or tile_k % mad_k or n % tile_n:
        raise ValueError(f"this schedule requires whole K and N tiles, got n={n}, k={k}")
    if (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")
    if 4 * max(tile_m, tile_n) * mad_k > 64 * 1024:
        raise ValueError("two L0 versions exceed the 64 KiB per-operand capacity")

    @T.prim_func
    def main(
        A: T.Tensor((m, k), _OPERAND),
        B: T.Tensor((n, k), _OPERAND),
        D: T.Tensor((m, n), _ACC),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), _OPERAND)
            b_l1 = T.alloc_l1((tile_n, tile_k), _OPERAND)
            a_l0 = T.alloc_l0a((tile_m, mad_k), _OPERAND)
            b_l0 = T.alloc_l0b((tile_n, mad_k), _OPERAND)
            acc = T.alloc_l0c((tile_m, tile_n), _ACC)
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages, a_l0: 2, b_l0: 2})
            sched = T.AscendTileScheduler(
                block_m=tile_m,
                block_n=tile_n,
                num_cores=blocks,
                shape_m=m,
                shape_n=n,
            )
            sched.init(bx)
            while sched.valid():
                m_start, n_start, rows, cols = sched.tile()
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    T.copy(
                        A[m_start : m_start + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k]
                    )
                    T.copy(
                        B[n_start : n_start + cols, start : start + tile_k], b_l1[0:cols, 0:tile_k]
                    )
                    for m_slice in range(tile_k // mad_k):
                        k_slice = m_slice * mad_k
                        T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                        T.copy(b_l1[0:cols, k_slice : k_slice + mad_k], b_l0[0:cols, 0:mad_k])
                        T.gemm(
                            a_l0[0:rows, 0:mad_k],
                            b_l0[0:cols, 0:mad_k],
                            acc[0:rows, 0:cols],
                            transpose_B=True,
                            clear_accum=ki == 0 and m_slice == 0,
                        )
                T.copy(acc[0:rows, 0:cols], D[m_start : m_start + rows, n_start : n_start + cols])
                sched.next_block()

    return main


def _scale_cast_program(m: int, n: int, out_dtype: str, has_bias: bool, has_scale: bool = True):
    """Build the epilogue pass: ``out = cast(x * scale_a * scale_b (+ bias))``.

    The multiplies and the bias add happen in FP32, so the one cast to ``out_dtype``
    is the only rounding after the accumulator. One vector core takes a row at a time
    in column tiles, so the row buffers stay small however wide the output is. The
    scaled path passes both per-tensor scales; the block-scale path has already folded
    its grid into the operands and only adds the bias.
    """
    # Row buffers cost 10 bytes per column (double-buffered FP32 in, out-dtype out).
    ub_budget = 176 * 1024
    tile_n = n if 10 * n <= ub_budget else None
    if tile_n is None:
        cap = ub_budget // 10
        divisors = [d for d in range(128, min(n, cap) + 1, 128) if n % d == 0]
        if not divisors:
            raise ValueError(f"this epilogue cannot hold N={n}: its row is too wide")
        tile_n = divisors[-1]
    threads = min(1024, tile_n)

    @T.prim_func
    def main(
        X: T.Tensor((m, n), _ACC),
        ScaleA: T.Tensor((1, 1), "float32") if has_scale else None,
        ScaleB: T.Tensor((1, 1), "float32") if has_scale else None,
        Bias: T.Tensor((n,), out_dtype) if has_bias else None,
        Y: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(_NUM_AIV_CORES) as core:
            for row in T.Persistent([m], _NUM_AIV_CORES, core, num_stages=_CAST_STAGES):
                x_ub = T.alloc_shared((tile_n,), _ACC)
                out_ub = T.alloc_shared((tile_n,), out_dtype)
                T.annotate_buffer_versions({x_ub: _CAST_STAGES, out_ub: _CAST_STAGES})
                for col in T.serial(n // tile_n):
                    T.copy(X[row, col * tile_n : (col + 1) * tile_n], x_ub)
                    with T.SimtVF(threads=threads):
                        for j in T.Parallel(tile_n):
                            value = x_ub[j]
                            if has_scale:
                                value = value * ScaleA[0, 0] * ScaleB[0, 0]
                            if has_bias:
                                value = value + T.Cast("float32", Bias[col * tile_n + j])
                            out_ub[j] = T.Cast(out_dtype, value)
                    T.copy(out_ub, Y[row, col * tile_n : (col + 1) * tile_n])

    return main


def _fold_program(rows: int, k: int, scale_rows: int, block_rows: int):
    """Build the operand fold: ``y = fp16(x * scale[row // block_rows, k // 128])``.

    The reference multiplies each FP8 operand by its scale grid in FP32 and contracts
    the products. This pass does the same multiply in FP16 — the operand has four
    significand bits, so the folded value loses nothing the tolerance can see — and
    feeds the 16-bit product below, because an arbitrary float32 block scale has no
    place in the Cube's E8M0 scale slots.
    """
    chunk = max(c for c in range(128, min(k, 2048) + 1, 128) if k % c == 0)
    chunks = k // chunk
    groups = chunk // 128
    tile_rows = min(4, rows)
    # Short rows otherwise pay a DMA/VF handoff for very little payload. Batch
    # them only when both operand versions fit and each AIV still gets a pipeline.
    batched_rows = 32
    scale_rows_per_tile = batched_rows if block_rows == 1 else 1
    staged_bytes = 3 * batched_rows * chunk + 4 * scale_rows_per_tile * groups
    if (
        _CAST_STAGES * staged_bytes <= 176 * 1024
        and -(-rows // batched_rows) * chunks >= _NUM_AIV_CORES * _CAST_STAGES
    ):
        tile_rows = batched_rows
    if block_rows > 1:
        tile_rows = math.gcd(tile_rows, block_rows)
    scale_tile_rows = tile_rows if block_rows == 1 else 1

    @T.prim_func
    def main(
        X: T.Tensor((rows, k), _OPERAND),
        S: T.Tensor((scale_rows, k // 128), "float32"),
        Y: T.Tensor((rows, k), "float16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(_NUM_AIV_CORES) as core:
            for item in T.Persistent(
                [T.ceildiv(rows, tile_rows) * chunks],
                _NUM_AIV_CORES,
                core,
                num_stages=_CAST_STAGES,
            ):
                row = (item // chunks) * tile_rows
                col = item % chunks
                valid = T.min(tile_rows, rows - row)
                scale_row = row // block_rows
                valid_scales = valid if block_rows == 1 else 1
                x_ub = T.alloc_shared((tile_rows, chunk), _OPERAND)
                s_ub = T.alloc_shared((scale_tile_rows, groups), "float32")
                out_ub = T.alloc_shared((tile_rows, chunk), "float16")
                T.annotate_buffer_versions(
                    {x_ub: _CAST_STAGES, s_ub: _CAST_STAGES, out_ub: _CAST_STAGES}
                )
                T.copy(X[row : row + valid, col * chunk : (col + 1) * chunk], x_ub[:valid, :])
                T.copy(
                    S[scale_row : scale_row + valid_scales, col * groups : (col + 1) * groups],
                    s_ub[:valid_scales, :],
                )
                # Broadcast each scale once per group. Keep the existing FP16 scale
                # rounding; changing its precision is separate from this schedule.
                with T.SimdVF():
                    full = T.simd.pset(32)
                    for r in T.serial(tile_rows):
                        for g in T.serial(groups):
                            scale = T.simd.vld(s_ub[r // block_rows, g], "BRC_B32")
                            rounded = T.simd.vcvt(scale, "float16", full, sat=False)
                            factor = T.simd.vcvt(rounded, "float32", full, part=0)
                            for part in T.serial(2):
                                offset = g * 128 + part * 64
                                raw = T.simd.vld(x_ub[r, offset], "UNPK4_B8")
                                value = T.simd.vcvt(raw, "float32", full, part=0)
                                product = T.simd.vmul(value, factor, full)
                                narrowed = T.simd.vcvt(product, "float16", full, sat=False)
                                T.simd.vsts(out_ub[r, offset], narrowed, full, "PK_B32")
                T.copy(out_ub[:valid, :], Y[row : row + valid, col * chunk : (col + 1) * chunk])

    return main


def _gemm16_swizzled_program(
    m: int,
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
    out_dtype: str = _ACC,
):
    """Build one swizzled L1-direct ``D = A @ B.T`` over ``float16`` operands."""
    m_tiles = m // tile_m
    n_tiles = n // tile_n
    k_tiles = k // tile_k
    out_tiles = m_tiles * n_tiles
    window = min(4, m_tiles)
    # Reserve just the last (possibly partial) window. A wider tail would
    # reverse the column order partway through a window and skip outputs.
    main_row = (m_tiles - 1) // window
    tail_window = m_tiles - main_row * window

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
        A: T.Tensor((m, k), "float16"),
        B: T.Tensor((n, k), "float16"),
        D: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            acc = T.alloc_l0c((tile_m, tile_n), _ACC)
            a_l1 = T.alloc_l1((tile_m, tile_k), "float16")
            b_l1 = T.alloc_l1((tile_n, tile_k), "float16")
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages})
            for tile_idx in T.Persistent([out_tiles], blocks, bx):
                m_tile, n_tile = swizzle(tile_idx)
                for kt in T.Pipelined(k_tiles, num_stages=stages):
                    T.copy(
                        A[
                            m_tile * tile_m : (m_tile + 1) * tile_m,
                            kt * tile_k : (kt + 1) * tile_k,
                        ],
                        a_l1,
                    )
                    T.copy(
                        B[
                            n_tile * tile_n : (n_tile + 1) * tile_n,
                            kt * tile_k : (kt + 1) * tile_k,
                        ],
                        b_l1,
                    )
                    T.gemm(
                        a_l1,
                        b_l1,
                        acc,
                        transpose_B=True,
                        clear_accum=kt == 0,
                        unit_flag_ctrl=T.Select(kt == k_tiles - 1, 3, 2),
                    )
                T.copy(acc, D[m_tile * tile_m, n_tile * tile_n], unit_flag_ctrl=3)

    return main


def _gemm16_program(
    m: int,
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
    out_dtype: str = _ACC,
):
    """Build one ``D = A @ B.T`` over ``float16`` operands.

    ``out_dtype`` is what the fixpipe writes. ``float32`` keeps the accumulator's own
    precision for an epilogue to read back; anything else makes the fixpipe convert on the
    way out, which drops the whole FP32 round trip through GM and the second launch with it.
    The Cube's fixpipe already has that conversion (``F322BF16``/``F322F16``), so this costs
    no extra hardware.
    """
    mad_k = 64  # one MAD step: two L0 versions of a 128-row FP16 operand take 32 KiB
    k_tiles = -(-k // tile_k)
    if k % tile_k or tile_k % mad_k or n % tile_n:
        raise ValueError(f"this schedule requires whole K and N tiles, got n={n}, k={k}")
    if (tile_m + tile_n) * tile_k * 2 * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")
    if 4 * max(tile_m, tile_n) * mad_k > 64 * 1024:
        raise ValueError("two L0 versions exceed the 64 KiB per-operand capacity")

    @T.prim_func
    def main(
        A: T.Tensor((m, k), "float16"),
        B: T.Tensor((n, k), "float16"),
        D: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(blocks) as bx:
            a_l1 = T.alloc_l1((tile_m, tile_k), "float16")
            b_l1 = T.alloc_l1((tile_n, tile_k), "float16")
            a_l0 = T.alloc_l0a((tile_m, mad_k), "float16")
            b_l0 = T.alloc_l0b((tile_n, mad_k), "float16")
            acc = T.alloc_l0c((tile_m, tile_n), _ACC)
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages, a_l0: 2, b_l0: 2})
            sched = T.AscendTileScheduler(
                block_m=tile_m,
                block_n=tile_n,
                num_cores=blocks,
                shape_m=m,
                shape_n=n,
            )
            sched.init(bx)
            while sched.valid():
                m_start, n_start, rows, cols = sched.tile()
                for ki in T.Pipelined(k_tiles, num_stages=stages):
                    start = ki * tile_k
                    T.copy(
                        A[m_start : m_start + rows, start : start + tile_k], a_l1[0:rows, 0:tile_k]
                    )
                    T.copy(
                        B[n_start : n_start + cols, start : start + tile_k], b_l1[0:cols, 0:tile_k]
                    )
                    for m_slice in range(tile_k // mad_k):
                        k_slice = m_slice * mad_k
                        T.copy(a_l1[0:rows, k_slice : k_slice + mad_k], a_l0[0:rows, 0:mad_k])
                        T.copy(b_l1[0:cols, k_slice : k_slice + mad_k], b_l0[0:cols, 0:mad_k])
                        T.gemm(
                            a_l0[0:rows, 0:mad_k],
                            b_l0[0:cols, 0:mad_k],
                            acc[0:rows, 0:cols],
                            transpose_B=True,
                            clear_accum=ki == 0 and m_slice == 0,
                        )
                T.copy(acc[0:rows, 0:cols], D[m_start : m_start + rows, n_start : n_start + cols])
                sched.next_block()

    return main


def _gemv_tile(n: int, k: int, per_tensor: bool, per_row: bool) -> Optional[int]:
    """Largest row tile fitting both operand versions and the resident activation."""
    columns = 1 if per_tensor else k // 128
    for tile_n in (16, 8, 4, 2, 1):
        scale_rows = tile_n if per_row else 1
        staged = tile_n * k + 4 * scale_rows * columns + 8 * tile_n
        if n % tile_n == 0 and _CAST_STAGES * staged + k + 4 * columns <= 176 * 1024:
            return tile_n
    return None


def _gemv_program(n, k, scale_a_shape, scale_b_shape, out_dtype, has_bias, tile_n):
    """One-row contraction with arbitrary FP32 scales, without folded GM operands."""
    groups = k // 128
    per_tensor = scale_a_shape == (1, 1) and scale_b_shape == (1, 1)
    per_row = scale_b_shape[0] == n
    maximum = _gemv_tile(n, k, per_tensor, per_row)
    if (
        k <= 0
        or k % 128
        or tile_n <= 0
        or n % tile_n
        or 128 % tile_n
        or maximum is None
        or tile_n > maximum
    ):
        raise ValueError("single-row tile violates scale boundaries or UB capacity")
    scale_rows = tile_n if per_row else 1
    scale_columns = 1 if per_tensor else groups

    @T.prim_func
    def main(
        A: T.Tensor((1, k), _OPERAND),
        B: T.Tensor((n, k), _OPERAND),
        SA: T.Tensor(scale_a_shape, "float32"),
        SB: T.Tensor(scale_b_shape, "float32"),
        Bias: T.Tensor((n,), out_dtype) if has_bias else None,
        D: T.Tensor((1, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(_NUM_AIV_CORES) as core:
            a = T.alloc_shared((k,), _OPERAND)
            sa = T.alloc_shared((scale_columns,), "float32")
            T.copy(A[0, :], a)
            T.copy(SA[0, :], sa)
            for task in T.Persistent([n // tile_n], _NUM_AIV_CORES, core, num_stages=_CAST_STAGES):
                first = task * tile_n
                b = T.alloc_shared((tile_n, k), _OPERAND)
                sb = T.alloc_shared((scale_rows, scale_columns), "float32")
                sums = T.alloc_shared((tile_n,), "float32")
                out = T.alloc_shared((tile_n,), out_dtype)
                bias = T.alloc_shared((tile_n,), out_dtype)
                T.annotate_buffer_versions(
                    {
                        b: _CAST_STAGES,
                        sb: _CAST_STAGES,
                        sums: _CAST_STAGES,
                        out: _CAST_STAGES,
                        bias: _CAST_STAGES,
                    }
                )
                T.copy(B[first : first + tile_n, :], b)
                scale_first = 0 if per_tensor else first if per_row else first // 128
                T.copy(SB[scale_first : scale_first + scale_rows, :], sb)
                if has_bias:
                    T.copy(Bias[first : first + tile_n], bias)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    one = T.simd.pset(32, "PAT_VL1")
                    for row in T.serial(tile_n):
                        acc = T.alloc_var("float32x64", init=T.simd.vdup(T.float32(0), "float32"))
                        sr = row if per_row else 0
                        for group in T.serial(groups):
                            scale_col = 0 if per_tensor else group
                            factor_a = T.simd.vld(sa[scale_col], "BRC_B32")
                            factor_b = T.simd.vld(sb[sr, scale_col], "BRC_B32")
                            for part in T.unroll(2):
                                offset = group * 128 + part * 64
                                wide_a = T.simd.vcvt(
                                    T.simd.vld(a[offset], "UNPK4_B8"), "float32", full, part=0
                                )
                                wide_b = T.simd.vcvt(
                                    T.simd.vld(b[row, offset], "UNPK4_B8"), "float32", full, part=0
                                )
                                product = T.simd.vmul(
                                    T.simd.vmul(wide_a, factor_a, full),
                                    T.simd.vmul(wide_b, factor_b, full),
                                    full,
                                )
                                acc = T.simd.vadd(acc, product, full)
                        # Packed narrow stores cannot address arbitrary row offsets.
                        T.simd.vsts(sums[row], T.simd.vcadd(acc, full), one, "ONEPT_B32")
                with T.SimtVF(threads=32):
                    for row in T.Parallel(tile_n):
                        value = sums[row]
                        if has_bias:
                            value = value + T.Cast("float32", bias[row])
                        out[row] = T.Cast(out_dtype, value)
                T.copy(out, D[0, first : first + tile_n])

    return main


@functools.lru_cache(maxsize=256)
def _make_gemv(n, k, scale_a_shape, scale_b_shape, out_dtype, has_bias, tile_n):
    return tilelang.compile(
        _gemv_program(n, k, scale_a_shape, scale_b_shape, out_dtype, has_bias, tile_n),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


@functools.lru_cache(maxsize=256)
def _make_fold(rows: int, k: int, scale_rows: int, block_rows: int):
    """Compile the operand fold for one operand shape and scale grid."""
    return tilelang.compile(
        _fold_program(rows, k, scale_rows, block_rows),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


@functools.lru_cache(maxsize=256)
def _make_gemm16(m: int, n: int, k: int, out_dtype: str = _ACC, cube_cores: int = 32):
    """Compile the FP16 product serving ``(m, n, k)`` for the block-scale path."""
    # Scales have already been applied to both operands. Keep the FP16
    # contraction and narrow the FP32 accumulator directly to the output type.
    if cube_cores == 36 and out_dtype == "bfloat16":
        from tileops._kernels.ascend.gemm.persistent import tuned_36

        if (m, n, k) in tuned_36.FOLDED_SHAPES:
            return tuned_36.compile_kernel(m, n, k, True, "float16", out_dtype=out_dtype)
    tile_m, tile_n, tile_k, stages, blocks = _tiles(m, n, k)
    if m >= 256 and m % 256 == 0 and k % 256 == 0 and any(n % d == 0 for d in (256, 224, 192, 128)):
        # Prefer tile_n that gives exact whole waves on 32 Cube cores and fits 512 KiB L1.
        tile_m_s = 256
        tile_n_s = next(d for d in (256, 224, 192, 128) if n % d == 0)
        tile_k_s = 256
        stages_s = 2
        if (tile_m_s + tile_n_s) * tile_k_s * 2 * stages_s <= 512 * 1024:
            return tilelang.compile(
                _gemm16_swizzled_program(
                    m, n, k, tile_m_s, tile_n_s, tile_k_s, stages_s, blocks, out_dtype
                ),
                target="ascend",
                out_idx=-1,
                pass_configs={"tl.enable_fast_math": False},
            )
    # Sixteen-bit operands double the L1 footprint, so the K stage halves to 128 when needed.
    tile_k = 128 if k % 128 == 0 else tile_k
    while tile_m > 16 and (tile_m + tile_n) * tile_k * 2 * stages > 512 * 1024:
        tile_m -= 64
    return tilelang.compile(
        _gemm16_program(m, n, k, tile_m, tile_n, tile_k, stages, blocks, out_dtype),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


@functools.lru_cache(maxsize=16)
def _transpose_scales(n: int, groups: int, vectors: int = 72):
    """Make one vector of FP32 factors contiguous for each group of 128 K values."""
    width = 128
    jobs = -(-n // width)
    cores = min(jobs, vectors)
    # Round up to both vector halves, so an inactive half can read a valid
    # zero tile. No padding is introduced in A, B, or the actual output.
    padded = -(-n // 256) * 256

    @T.prim_func
    def transpose(
        src: T.Tensor((n, groups), "float32"), dst: T.Tensor((groups, padded), "float32")
    ):
        with T.Kernel(cores) as bx:
            x = T.alloc_shared((width, groups), "float32")
            y = T.alloc_shared((groups, width), "float32")
            for t in T.Persistent([padded // width], cores, bx):
                first = t * width
                if first < n:
                    count = T.min(width, n - first)
                    T.copy(src[first : first + count, :], x[:count, :])
                with T.SimtVF(threads=256):
                    for r, g in T.Parallel(width, groups):
                        if first + r < n:
                            y[g, r] = x[r, g]
                        else:
                            y[g, r] = 0.0
                T.copy(y, dst[:, first : first + width])

    return tilelang.compile(transpose, target="ascend", out_idx=[1])


# Per-row scale grids with full 64-column vectors.
# The longest grid needs eight extra FP32 words to spread gathers over UB banks.
# The scale transform depends on N and K only. The 128-row variants
# reuse exactly the same compiled transposes as their 4096-row peers.
_VECTOR_SCALES = {
    (128, 576, 7168): 0,
    (128, 2112, 7168): 0,
    (4096, 576, 7168): 0,
    (4096, 2112, 7168): 0,
    (128, 24576, 1536): 0,
    (128, 32768, 512): 0,
    (128, 7168, 16384): 8,
    (128, 4096, 7168): 0,
    (4096, 7168, 16384): 8,
    (4096, 4096, 7168): 0,
    (4096, 24576, 1536): 0,
    (4096, 32768, 512): 0,
}


# These N × K/128 scale grids reuse the same 64 × 8 transpose.
# Each gather reads eight contiguous FP32 values from eight rows.
# Three deinterleave stages then give one vector for each K group.
_BLOCK_GRID_WIDTH = {(576, 56): 64, (4096, 56): 64, (7168, 128): 128, (2112, 56): 64}


@T.macro
def _transpose_scale_blocks(x, y, width: int, groups: int, pitch: int):
    assert width % 64 == 0 and groups % 8 == 0 and pitch >= groups and pitch % 8 == 0
    with T.SimdVF():
        mask = T.simd.pset(32)
        ids = T.simd.vci(T.int32(0), "int32")
        offsets = T.reinterpret(T.simd.vmuls(ids, T.int32(pitch * 4), mask), "uint32x64")
        for j in tuple(range(width // 64)):
            for block in T.serial(groups // 8):
                x0 = T.simd.vgatherb(x[j * 64 + 0, block * 8], offsets, mask)
                x1 = T.simd.vgatherb(x[j * 64 + 8, block * 8], offsets, mask)
                x2 = T.simd.vgatherb(x[j * 64 + 16, block * 8], offsets, mask)
                x3 = T.simd.vgatherb(x[j * 64 + 24, block * 8], offsets, mask)
                x4 = T.simd.vgatherb(x[j * 64 + 32, block * 8], offsets, mask)
                x5 = T.simd.vgatherb(x[j * 64 + 40, block * 8], offsets, mask)
                x6 = T.simd.vgatherb(x[j * 64 + 48, block * 8], offsets, mask)
                x7 = T.simd.vgatherb(x[j * 64 + 56, block * 8], offsets, mask)
                a0, a1 = T.simd.vdintlv(x0, x1)
                a2, a3 = T.simd.vdintlv(x2, x3)
                a4, a5 = T.simd.vdintlv(x4, x5)
                a6, a7 = T.simd.vdintlv(x6, x7)
                b0, b2 = T.simd.vdintlv(a0, a2)
                b1, b3 = T.simd.vdintlv(a1, a3)
                b4, b6 = T.simd.vdintlv(a4, a6)
                b5, b7 = T.simd.vdintlv(a5, a7)
                p0, p4 = T.simd.vdintlv(b0, b4)
                p1, p5 = T.simd.vdintlv(b1, b5)
                p2, p6 = T.simd.vdintlv(b2, b6)
                p3, p7 = T.simd.vdintlv(b3, b7)
                T.simd.vsts(y[block * 8 + 0, j * 64], p0, mask)
                T.simd.vsts(y[block * 8 + 1, j * 64], p1, mask)
                T.simd.vsts(y[block * 8 + 2, j * 64], p2, mask)
                T.simd.vsts(y[block * 8 + 3, j * 64], p3, mask)
                T.simd.vsts(y[block * 8 + 4, j * 64], p4, mask)
                T.simd.vsts(y[block * 8 + 5, j * 64], p5, mask)
                T.simd.vsts(y[block * 8 + 6, j * 64], p6, mask)
                T.simd.vsts(y[block * 8 + 7, j * 64], p7, mask)


@functools.lru_cache(maxsize=8)
def _blocked_scale_grid(n: int, groups: int, pad: int):
    """Gather one block per eight K groups and zero any wholly padded column tiles."""
    width = _BLOCK_GRID_WIDTH[n, groups]
    padded = -(-n // 256) * 256
    pitch = groups + pad
    assert n % width == padded % width == 0 and padded // width <= 64
    assert n == padded or width == 64
    assert width * (pitch + groups) * 4 <= 232 * 1024

    @T.prim_func
    def transpose(
        src: T.Tensor((n, groups), "float32"), dst: T.Tensor((groups, padded), "float32")
    ):
        with T.Kernel(padded // width) as bx:
            x = T.alloc_shared((width, pitch), "float32")
            y = T.alloc_shared((groups, width), "float32")
            first = bx * width
            if first < n:
                T.copy(src[first : first + width, :], x[:, :groups])
                _transpose_scale_blocks(x, y, width, groups, pitch)
            else:
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    zero = T.simd.vdup(0.0, "float32", mask)
                    for row in T.serial(groups):
                        T.simd.vsts(y[row, 0], zero, mask)
            T.copy(y, dst[:, first : first + width])

    return tilelang.compile(
        transpose, target="ascend", out_idx=[1], pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=8)
def _vector_scale_grid(n: int, groups: int, pad: int):
    """Transpose the per-row FP32 factors in vectors of 64 output columns."""
    # Only whole vectors are read from the input. If N is not a multiple
    # of 256, extra AIVs write zero scale vectors to the padded columns.
    # Short K allows up to eight vectors per group in a single AIV.
    padded = -(-n // 256) * 256
    width = 64 if padded != n else max(128, n // 64)
    assert n % width == 0 and width % 64 == 0
    assert padded // width <= 64 and groups % 4 == 0
    pitch = groups + pad
    assert width * (groups + pitch) * 4 <= 232 * 1024
    shape = (groups, padded)

    @T.prim_func
    def transpose(src: T.Tensor((n, groups), "float32"), dst: T.Tensor(shape, "float32")):
        with T.Kernel(padded // width) as bx:
            x = T.alloc_shared((width, pitch), "float32")
            y = T.alloc_shared((groups, width), "float32")
            first = bx * width
            if first < n:
                T.copy(src[first : first + width, :], x[:, :groups])
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    stride = T.simd.vmuls(T.simd.vci(T.int32(0), "int32"), T.int32(pitch), mask)
                    for g in T.serial(groups):
                        for j in tuple(range(width // 64)):
                            ix = T.reinterpret(
                                T.simd.vadds(stride, T.cast(g + j * 64 * pitch, "int32"), mask),
                                "uint32x64",
                            )
                            val = T.simd.vgather2(x[0, 0], ix, mask)
                            T.simd.vsts(y[g, j * 64], val, mask)
            else:
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    zero = T.simd.vdup(0.0, "float32", mask)
                    for g in T.serial(groups):
                        T.simd.vsts(y[g, 0], zero, mask)
            T.copy(y, dst[:, first : first + width])

    return tilelang.compile(
        transpose, target="ascend", out_idx=[1], pass_configs={"tl.enable_fast_math": False}
    )


_ROW_GRIDS = {
    (4096, 2112, 7168),
    (4096, 7168, 2048),
    (4096, 4096, 7168),
    (4096, 7168, 16384),
    (4096, 24576, 1536),
    (4096, 576, 7168),
    (4096, 32768, 512),
}


# With only 128 tokens, split M on narrow projections to use more of
# the 32-core grid. Wider projections already expose enough N tiles.
_DECODE_HEIGHT = {
    (2112, 7168): 64,
    (7168, 2048): 128,
    (4096, 7168): 64,
    (7168, 16384): 128,
    (24576, 1536): 128,
    (576, 7168): 32,
    (32768, 512): 128,
}


# The scale layout changes how much vector work can overlap the next
# Cube transfer. Select the two-group pipeline separately for each layout.
# N width, M tiles per window, L1 stages and scale groups per DMA.
# The two AIVs own disjoint halves of the rows. A width of 192 covers
# the 2112- and 576-column projections in eleven and three tiles.
# Both have 56 K groups. The 4096-row projection with per-column scales
# fits the entire grid in UB and uses it across all 28 K256 transfers.
_ROW_SPLIT = {
    (128, 2112, 7168, True): (192, 1, 4, 28),
    (128, 576, 7168, True): (192, 1, 4, 28),
    (128, 576, 7168, False): (192, 1, 4, 28),
    (4096, 576, 7168, True): (192, 4, 4, 56),
    (4096, 576, 7168, False): (192, 4, 4, 28),
}


@T.macro
def _load_product(a_l1, b_l1, left, right, product, values, part: int):
    T.copy(a_l1[:, part * 128 : (part + 1) * 128], left)
    T.copy(b_l1[:, part * 128 : (part + 1) * 128], right)
    T.gemm(left, right, product, transpose_B=True, clear_accum=True)
    T.dual_copy(product, values)


def _column_swizzle(m_tiles: int, n_tiles: int, window: int):
    # Reserve just the last (possibly partial) window. A wider tail would
    # reverse the column order partway through a window and skip outputs.
    main_row = (m_tiles - 1) // window
    tail_window = m_tiles - main_row * window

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

    return swizzle


# One L0A pair feeds two adjacent 128-column blocks. The four L0C
# tiles hold the Cartesian product of two K groups and two N blocks.
# The two parameters are scale columns per transfer and row tiles
# per window. Every K group uses both activation halves exactly once.
_SHARED_ACTIVATION = {
    (4096, 2112, 7168): (14, 8),
    (128, 7168, 16384): (16, 1),
    (128, 4096, 7168): (28, 1),
    (128, 24576, 1536): (12, 1),
    (128, 32768, 512): (4, 1),
    (4096, 32768, 512): (4, 4),
    (4096, 7168, 2048): (16, 4),
    (4096, 7168, 16384): (16, 4),
    (4096, 4096, 7168): (14, 4),
    (4096, 24576, 1536): (12, 4),
}


def _shared_schedule(m: int, n: int, k: int, per_row: bool):
    """Return the number of K scales, window height and Cube/Fixpipe unit flag."""
    groups, window = _SHARED_ACTIVATION[m, n, k]
    if not per_row and (m, n, k) == (4096, 2112, 7168):
        return 28, 16, None
    if not per_row and (m, n, k) == (4096, 7168, 16384):
        # A wider window keeps more rows on the same B panel. Each MAD
        # produces a complete, independently scaled 128-column partial.
        return groups, 16, 3
    return groups, window, None


def _scale_buffers(m: int, n: int, k: int, per_row: bool) -> tuple[int, int, int]:
    """Return scale slots, output slots and row strips per output panel."""
    # Queue the next two scale grids while
    # the vector pipe consumes the current ones. The two column panels
    # reuse one BF16 drain after MTE3 has finished writing the first.
    if per_row and (m, n, k) in {(4096, 2112, 7168), (4096, 4096, 7168)}:
        return 2, 1, 1
    if per_row and (m, n, k) == (4096, 7168, 16384):
        # Two sets of 16 groups need 40 KiB. Drain 32 rows at a
        # time so the output occupies 8 KiB alongside the FP32 buffers.
        return 2, 1, 2
    return 1, 2, 1


def _pair_fusion(m: int, n: int, k: int, per_row: bool) -> tuple[bool, bool]:
    """Choose whether to fold zeroing and conversion into K-pair processing."""
    if (m, n, k) == (4096, 32768, 512):
        return True, True
    if (m, n, k) == (4096, 7168, 2048) and not per_row:
        return True, False
    if (m, n, k) == (4096, 24576, 1536):
        return not per_row, per_row
    return False, False


# Store the two K128 products of one column panel side by side in L0C.
# A single Fixpipe transfer preserves both FP32 values for the vector core.
_PAIRED_TRANSFERS = {(4096, 32768, 512, False)}


def _shared_activation_program(m: int, n: int, k: int, out_dtype: str, per_row: bool):
    """Reuse both activation groups before loading the next pair."""
    tile_m = _DECODE_HEIGHT[n, k] if m == 128 else 128
    tile_n, tile_k, stages = 256, 256, 4
    blocks, vm, vn = 32, tile_m // 2, 128
    m_tiles, n_tiles, k_tiles = m // tile_m, -(-n // tile_n), k // 128
    out_tiles = m_tiles * n_tiles
    step = 4
    paired = (m, n, k, per_row) in _PAIRED_TRANSFERS
    parts = 1 if paired else 2
    pitch = 256 if paired else 128
    offset = 128 if paired else 0
    if paired:
        assert tile_m == 128
    sa_k, window, flag = _shared_schedule(m, n, k, per_row)
    assert sa_k % 2 == 0
    tail = n % tile_n
    assert m % tile_m == k % (128 * sa_k) == 0
    assert tail == 0 or (n == 2112 and tail == 64)
    bshape = (k_tiles, n_tiles * tile_n) if per_row else (-(-n // 128), k_tiles)
    sub = (sa_k, 256) if per_row else (2, k_tiles)
    sa_groups = k_tiles // sa_k
    scale_slots, output_slots, strips = _scale_buffers(m, n, k, per_row)
    drain_rows = vm // strips
    swizzle = _column_swizzle(m_tiles, n_tiles, window)

    # A fused drain needs both 128-column output panels at full height.
    fuse_zero, fuse_store = _pair_fusion(m, n, k, per_row)
    if fuse_zero or fuse_store:
        assert sa_groups == 1 and sa_k >= 4 and not tail and output_slots == 2 and strips == 1
    if fuse_zero and fuse_store:
        assert sa_k == 4

    @T.macro
    def reduce_pair(
        acc_ub, out_ub, sa_ub, sb_ub, left, right, sg, group, unit: int, first: bool, last: bool
    ):
        with T.SimdVF():
            mask = T.simd.pset(32)
            if per_row:
                f0 = T.simd.vld(sb_ub[group * 2, unit * 128])
                f1 = T.simd.vld(sb_ub[group * 2 + 1, unit * 128])
                f2 = T.simd.vld(sb_ub[group * 2, unit * 128 + 64])
                f3 = T.simd.vld(sb_ub[group * 2 + 1, unit * 128 + 64])
            else:
                f0 = T.simd.vld(sb_ub[unit, sg * sa_k + group * 2], "BRC_B32")
                f1 = T.simd.vld(sb_ub[unit, sg * sa_k + group * 2 + 1], "BRC_B32")
                f2 = f0
                f3 = f1
            # Accumulate the two partials in K order and
            # round each output only once after the last group.
            total = T.simd.alloc_local(2, "float32")
            for r in T.serial(vm):
                for h in (0, 1):
                    if first:
                        total[h] = T.simd.vdup(0.0, "float32", mask)
                    else:
                        total[h] = T.simd.vld(acc_ub[unit, r, h * 64])
                for j in (0, 1):
                    idx = group * 2 + j
                    scale = T.simd.vld(sa_ub[r, idx], "BRC_B32")
                    for h in (0, 1):
                        gain = T.simd.vmul(scale, (f0, f1, f2, f3)[2 * h + j], mask)
                        T.simd.vmula(
                            total[h],
                            T.simd.vld((left, right)[j][r, j * offset + h * 64]),
                            gain,
                            mask,
                        )
                for h in (0, 1):
                    if last:
                        T.simd.vsts(
                            out_ub[unit, r, h * 64],
                            T.simd.vcvt(total[h], out_dtype),
                            mask,
                            dist="PK_B32",
                        )
                    else:
                        T.simd.vsts(acc_ub[unit, r, h * 64], total[h], mask)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), _OPERAND),
        B: T.Tensor((n, k), _OPERAND),
        SA: T.Tensor((m, k_tiles), "float32"),
        SB: T.Tensor(bshape, "float32"),
        D: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((tile_m, tile_k), _OPERAND)
            b_l1 = T.alloc_l1((tile_n, tile_k), _OPERAND)
            ax = [T.alloc_l0a((tile_m, 128), _OPERAND) for _ in range(2)]
            bx0 = [T.alloc_l0b((128, 128), _OPERAND) for _ in range(step)]
            part_l0c = [T.alloc_l0c((tile_m, pitch), _ACC) for _ in range(2 * parts)]
            part_ub = [T.alloc_shared((vm, pitch), _ACC) for _ in range(2 * parts)]
            acc_ub = T.alloc_shared((2, vm, vn), _ACC)
            out_ub = T.alloc_shared((output_slots, drain_rows, vn), out_dtype)
            sa_ub = T.alloc_shared((vm, sa_k), "float32")
            sb_ub = T.alloc_shared(sub, "float32")
            versions = {
                a_l1: stages,
                b_l1: stages,
                acc_ub: 1,
                sa_ub: scale_slots,
                sb_ub: scale_slots,
                out_ub: 1,
            }
            for buf in ax:
                versions[buf] = 1
            for buf in bx0:
                versions[buf] = 1
            for buf in part_l0c:
                versions[buf] = 1
            for buf in part_ub:
                versions[buf] = 1
            T.annotate_buffer_versions(versions)
            for tile_idx in T.Persistent([out_tiles], blocks, bx):
                m_tile, n_tile = swizzle(tile_idx)
                T.assume(m_tile >= 0 and m_tile < m_tiles)
                T.assume(n_tile >= 0 and n_tile < n_tiles)
                m_start = m_tile * tile_m
                # Keep the final 256-column read inside B. Its first
                # 192 columns overlap earlier tiles and are discarded.
                n_start = T.min(n - tile_n, n_tile * tile_n) if tail else n_tile * tile_n
                # Each AIV consumes half the rows of both column panels.
                # A row scale now serves two vectors per partial product.
                row = m_start + sid * vm
                col_start = n_start
                # Only the final 64 columns of the second scale block
                # are stored in this tile. Their group is ceil(N/128)-1.
                n_blk = T.min(-(-n // 128) - 2, 2 * n_tile) if tail else 2 * n_tile
                if not per_row:
                    T.copy(SB[n_blk : n_blk + 2, :], sb_ub)
                if not fuse_zero:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        zero = T.simd.vdup(0.0, "float32", full)
                        for r in T.serial(vm):
                            T.simd.vsts(acc_ub[0, r, 0], zero, full)
                            T.simd.vsts(acc_ub[1, r, 0], zero, full)
                            T.simd.vsts(acc_ub[0, r, 64], zero, full)
                            T.simd.vsts(acc_ub[1, r, 64], zero, full)
                for sg in (
                    T.Pipelined(sa_groups, num_stages=2)
                    if scale_slots == 2
                    else T.serial(sa_groups)
                ):
                    if per_row:
                        T.copy(SB[sg * sa_k : (sg + 1) * sa_k, col_start : col_start + 256], sb_ub)
                    T.copy(SA[row : row + vm, sg * sa_k : (sg + 1) * sa_k], sa_ub)
                    for group in T.Pipelined(sa_k // 2, num_stages=stages):
                        lo = (sg * sa_k + group * 2) * 128
                        T.copy(A[m_start : m_start + tile_m, lo : lo + tile_k], a_l1)
                        T.copy(B[n_start : n_start + tile_n, lo : lo + tile_k], b_l1)
                        # Hold two K groups in L0A across both N panels.
                        for unit in (0, 1):
                            for j in (0, 1):
                                u = unit * 2 + j
                                if unit == 0:
                                    T.copy(a_l1[:, j * 128 : (j + 1) * 128], ax[j])
                                T.copy(
                                    b_l1[unit * 128 : (unit + 1) * 128, j * 128 : (j + 1) * 128],
                                    bx0[u],
                                )
                                if paired:
                                    # Each 128-column NZ panel occupies 128*128 floats.
                                    # Both MADs clear their disjoint outputs. Wait for
                                    # both before transferring the full 256 columns.
                                    T.evaluate(
                                        T.call_intrin(
                                            "void",
                                            tilelang.tvm.ir.Op.get("tl.ascend_mad"),
                                            T.access_ptr(
                                                part_l0c[unit][0, j * 128], "w", extent=128 * 128
                                            ),
                                            T.access_ptr(ax[j], "r"),
                                            T.access_ptr(bx0[u], "r"),
                                            128,
                                            128,
                                            128,
                                            0,
                                            1,
                                            0,
                                            T.bool(True),
                                        )
                                    )
                                else:
                                    T.gemm(
                                        ax[j],
                                        bx0[u],
                                        part_l0c[u],
                                        transpose_B=True,
                                        clear_accum=True,
                                        unit_flag_ctrl=flag,
                                    )
                                    T.dual_copy(part_l0c[u], part_ub[u], unit_flag_ctrl=flag)
                            if paired:
                                T.dual_copy(part_l0c[unit], part_ub[unit])
                            if fuse_zero:
                                if group == 0:
                                    reduce_pair(
                                        acc_ub,
                                        out_ub,
                                        sa_ub,
                                        sb_ub,
                                        part_ub[unit * parts],
                                        part_ub[(unit + 1) * parts - 1],
                                        sg,
                                        group,
                                        unit,
                                        True,
                                        False,
                                    )
                                else:
                                    reduce_pair(
                                        acc_ub,
                                        out_ub,
                                        sa_ub,
                                        sb_ub,
                                        part_ub[unit * parts],
                                        part_ub[(unit + 1) * parts - 1],
                                        sg,
                                        group,
                                        unit,
                                        False,
                                        fuse_store,
                                    )
                            elif fuse_store:
                                if group == sa_k // 2 - 1:
                                    reduce_pair(
                                        acc_ub,
                                        out_ub,
                                        sa_ub,
                                        sb_ub,
                                        part_ub[unit * parts],
                                        part_ub[(unit + 1) * parts - 1],
                                        sg,
                                        group,
                                        unit,
                                        False,
                                        True,
                                    )
                                else:
                                    reduce_pair(
                                        acc_ub,
                                        out_ub,
                                        sa_ub,
                                        sb_ub,
                                        part_ub[unit * parts],
                                        part_ub[(unit + 1) * parts - 1],
                                        sg,
                                        group,
                                        unit,
                                        False,
                                        False,
                                    )
                            else:
                                reduce_pair(
                                    acc_ub,
                                    out_ub,
                                    sa_ub,
                                    sb_ub,
                                    part_ub[unit * parts],
                                    part_ub[(unit + 1) * parts - 1],
                                    sg,
                                    group,
                                    unit,
                                    False,
                                    False,
                                )
                if fuse_store:
                    for unit in (0, 1):
                        c = col_start + unit * 128
                        T.copy(out_ub[unit, :, :], D[row : row + vm, c : c + vn])
                else:
                    for unit in (0, 1):
                        for strip in tuple(range(strips)):
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                for r in T.serial(drain_rows):
                                    for h in (0, 1):
                                        T.simd.vsts(
                                            out_ub[unit % output_slots, r, h * 64],
                                            T.simd.vcvt(
                                                T.simd.vld(
                                                    acc_ub[unit, strip * drain_rows + r, h * 64]
                                                ),
                                                out_dtype,
                                            ),
                                            mask,
                                            dist="PK_B32",
                                        )
                            c = col_start + unit * 128
                            r0 = row + strip * drain_rows
                            if tail:
                                if n_tile < n_tiles - 1:
                                    T.copy(
                                        out_ub[unit % output_slots, :, :],
                                        D[r0 : r0 + drain_rows, c : c + vn],
                                    )
                                else:
                                    if unit == 1:
                                        T.copy(
                                            out_ub[unit % output_slots, :, vn - tail : vn],
                                            D[r0 : r0 + drain_rows, n - tail : n],
                                        )
                            else:
                                T.copy(
                                    out_ub[unit % output_slots, :, :],
                                    D[r0 : r0 + drain_rows, c : c + vn],
                                )

    return main


# Each K128 product needs its own scale. Consume three or four products
# together so that the running FP32 sum crosses UB just once per group.
# Values give the number of products, scale span, and row traversal window.
_MULTI_PRODUCT = {
    (128, 2112, 7168, False): (4, 56, 1),
    (128, 2112, 7168, True): (4, 56, 1),
    (128, 4096, 7168, True): (4, 56, 1),
    (128, 4096, 7168, False): (4, 56, 1),
    (128, 24576, 1536, True): (3, 12, 1),
    (128, 7168, 2048, True): (4, 16, 1),
    (128, 7168, 2048, False): (4, 16, 1),
    (4096, 7168, 2048, True): (4, 16, 32),
    (4096, 7168, 2048, False): (4, 16, 32),
    (4096, 2112, 7168, True): (4, 56, 32),
    (4096, 2112, 7168, False): (4, 56, 8),
    (4096, 4096, 7168, True): (4, 56, 32),
    (4096, 7168, 16384, True): (4, 64, 32),
    (4096, 4096, 7168, False): (4, 56, 8),
    (4096, 24576, 1536, True): (3, 12, 32),
    (4096, 24576, 1536, False): (3, 12, 32),
    (4096, 7168, 16384, False): (4, 32, 32),
}


# Each core owns one row tile. Consecutive cores in a group start
# at the same column. The second value counts distinct starting columns.
_COLUMN_ROTATIONS = {
    (4096, 24576, 1536, True): (1, 4),
    (4096, 2112, 7168, True): (1, 2),
    (4096, 4096, 7168, True): (8, 4),
    (4096, 7168, 16384, True): (16, 2),
    (4096, 7168, 16384, False): (1, 4),
}


def _multi_product_program(
    m: int, n: int, k: int, out_dtype: str, per_row: bool, transpose_a: bool = False
):
    """Process a 128-column panel with two vector cores sharing its rows."""
    inline_sb = _inline_weight_scales(m, n, k, 32, per_row, out_dtype)
    step, sa_k, window = _MULTI_PRODUCT[m, n, k, per_row]
    # A transposed activation grid makes four 256-byte reads per
    # K512 update. The two slots hold consecutive four-row windows.
    if transpose_a:
        assert per_row and (m, n, k) == (4096, 7168, 16384) and step == 4
        sa_k = k // 128
    # Decode reuses one activation tile per core. Divide 56 or 192
    # column tiles evenly into groups of two or six, respectively.
    # For 2112 columns, core 16 re-reads columns 1984..2047 and
    # stores only the final 64. The other 16 cores each own 128 columns.
    tail_decode = (m, n, k) == (128, 2112, 7168)
    single_tile = tail_decode or (m, n, k) == (128, 4096, 7168)
    decode = m == 128 and not single_tile
    contiguous = per_row
    blocks = 17 if tail_decode else 28 if decode and k == 2048 else 32
    tile_m, tile_n, tile_k = 128, 128, step * 128
    stages = 3 if tail_decode and not per_row else 4
    vm, vn = 64, 128
    k_tiles = k // 128
    m_tiles = m // tile_m
    n_tiles = -(-n // tile_n)
    tail = n % tile_n
    out_tiles = m_tiles * n_tiles
    sa_groups = k_tiles // sa_k
    bshape = (
        (n, k_tiles)
        if inline_sb
        else (k_tiles, -(-n // 256) * 256)
        if per_row
        else (n_tiles, k_tiles)
    )
    # Across long reductions, stage only the four weight scale rows
    # consumed by this update. Prefetch the following group independently.
    # A 56-row weight scale table also exceeds the space left after
    # allocating the six partials, even though all activation scales fit.
    stream_scales = per_row and sa_k > 16
    # With 32 tiles in a window each core owns 128 rows throughout.
    # Load their 56 FP32 scales once for the whole column traversal.
    keep_sa = m == 4096 and k == 7168 and window == 32
    refresh_sa = m == 4096 and k == 7168 and window < 32
    if keep_sa:
        assert m_tiles == blocks and sa_groups == 1 and not transpose_a
    fuse_store = keep_sa or tail_decode or ((transpose_a or not stream_scales) and not single_tile)
    fuse_zero = sa_groups == 1 and fuse_store
    # Each core keeps all 128 rows of A across the column traversal.
    # Four weight slots plus A occupy 384 KiB at K1536 and 512 KiB at K2048.
    resident = k in (1536, 2048)
    if single_tile:
        # Each core handles one column panel and all 56 activation scales.
        # The accumulator stays FP32 until the last of the 14 K512 steps.
        assert n_tiles == blocks and m_tiles == sa_groups == 1 and step == 4
    visits = n_tiles // blocks if decode else n_tiles
    if resident:
        assert sa_groups == 1 and not tail
        if decode:
            assert window == m_tiles == 1 and n_tiles == visits * blocks and visits in (2, 6)
        else:
            assert window == blocks == m_tiles
    a_width = k if resident else tile_k
    a_slots = 1 if resident else stages
    sb_slots = 2 if stream_scales or resident else 1
    sb_rows = step if stream_scales else sa_k
    sub = (vn, 16) if inline_sb else (sb_rows, vn) if per_row else (1, k_tiles)
    assert n % 256 == 0 or (n == 2112 and tail == 64)
    assert m % tile_m == k_tiles % sa_k == sa_k % step == 0
    assert tile_m * a_width * a_slots + tile_n * tile_k * stages <= 524288
    # Six partials, one running sum and two scale tables per vector core.
    # The in-place path reuses the sum for output after each row's final read.
    # Alternate two K4096 activation-scale windows on the long block-scaled
    # path. Each window holds 32 FP32 scales per row for eight K512 updates.
    overlap_sa = (m, n, k, per_row) == (4096, 7168, 16384, False)
    if overlap_sa:
        assert sa_k == 32 and sa_groups == 4 and not transpose_a
    sa_slots = 2 if transpose_a or overlap_sa else 1
    sa_shape = (step, vm) if transpose_a else (vm, sa_k)
    # Each scale slot starts at a 32-byte boundary. A block scale
    # vector with twelve floats therefore has a sixteen-float stride.
    sb_stride = -(-(sub[0] * sub[1]) // 8) * 8
    assert (
        7 * vm * vn * 4 + 4 * (sa_slots * sa_shape[0] * sa_shape[1] + sb_slots * sb_stride)
        <= 244 * 1024
    )
    assert step in (3, 4) and (sa_k // step) % 2 == 0
    rotation = _COLUMN_ROTATIONS.get((m, n, k, per_row))
    rotate_columns = rotation is not None
    if rotate_columns:
        group_size, starts = rotation
        assert m_tiles == blocks == window and n_tiles >= starts
        assert not decode and not single_tile
    swizzle = _column_swizzle(m_tiles, n_tiles, window)

    paired_load = (m, n, k) in ((4096, 7168, 2048),)

    @T.macro
    def transpose_weight_tile(sb_ub):
        # Each half contains 64 rows of 16 values. Read all 16 vectors
        # before writing to the same addresses. After four shuffles
        # each vector holds one K group's 64 consecutive channel scales.
        with T.SimdVF():
            mask = T.simd.pset(32)
            for chunk in T.serial(2):
                if paired_load:
                    # Each paired load separates consecutive even and odd scales.
                    z0_0, z0_1 = T.simd.vld2(sb_ub[chunk * 64 + 0, 0], "DINTLV_B32")
                    z0_2, z0_3 = T.simd.vld2(sb_ub[chunk * 64 + 8, 0], "DINTLV_B32")
                    z0_4, z0_5 = T.simd.vld2(sb_ub[chunk * 64 + 16, 0], "DINTLV_B32")
                    z0_6, z0_7 = T.simd.vld2(sb_ub[chunk * 64 + 24, 0], "DINTLV_B32")
                    z0_8, z0_9 = T.simd.vld2(sb_ub[chunk * 64 + 32, 0], "DINTLV_B32")
                    z0_10, z0_11 = T.simd.vld2(sb_ub[chunk * 64 + 40, 0], "DINTLV_B32")
                    z0_12, z0_13 = T.simd.vld2(sb_ub[chunk * 64 + 48, 0], "DINTLV_B32")
                    z0_14, z0_15 = T.simd.vld2(sb_ub[chunk * 64 + 56, 0], "DINTLV_B32")
                else:
                    x0 = T.simd.vld(sb_ub[chunk * 64, 0])
                    x1 = T.simd.vld(sb_ub[chunk * 64 + 4, 0])
                    x2 = T.simd.vld(sb_ub[chunk * 64 + 8, 0])
                    x3 = T.simd.vld(sb_ub[chunk * 64 + 12, 0])
                    x4 = T.simd.vld(sb_ub[chunk * 64 + 16, 0])
                    x5 = T.simd.vld(sb_ub[chunk * 64 + 20, 0])
                    x6 = T.simd.vld(sb_ub[chunk * 64 + 24, 0])
                    x7 = T.simd.vld(sb_ub[chunk * 64 + 28, 0])
                    x8 = T.simd.vld(sb_ub[chunk * 64 + 32, 0])
                    x9 = T.simd.vld(sb_ub[chunk * 64 + 36, 0])
                    x10 = T.simd.vld(sb_ub[chunk * 64 + 40, 0])
                    x11 = T.simd.vld(sb_ub[chunk * 64 + 44, 0])
                    x12 = T.simd.vld(sb_ub[chunk * 64 + 48, 0])
                    x13 = T.simd.vld(sb_ub[chunk * 64 + 52, 0])
                    x14 = T.simd.vld(sb_ub[chunk * 64 + 56, 0])
                    x15 = T.simd.vld(sb_ub[chunk * 64 + 60, 0])
                    # Separate scales at distance 1.
                    z0_0, z0_1 = T.simd.vdintlv(x0, x1)
                    z0_2, z0_3 = T.simd.vdintlv(x2, x3)
                    z0_4, z0_5 = T.simd.vdintlv(x4, x5)
                    z0_6, z0_7 = T.simd.vdintlv(x6, x7)
                    z0_8, z0_9 = T.simd.vdintlv(x8, x9)
                    z0_10, z0_11 = T.simd.vdintlv(x10, x11)
                    z0_12, z0_13 = T.simd.vdintlv(x12, x13)
                    z0_14, z0_15 = T.simd.vdintlv(x14, x15)
                # Separate scales at distance 2.
                z1_0, z1_2 = T.simd.vdintlv(z0_0, z0_2)
                z1_1, z1_3 = T.simd.vdintlv(z0_1, z0_3)
                z1_4, z1_6 = T.simd.vdintlv(z0_4, z0_6)
                z1_5, z1_7 = T.simd.vdintlv(z0_5, z0_7)
                z1_8, z1_10 = T.simd.vdintlv(z0_8, z0_10)
                z1_9, z1_11 = T.simd.vdintlv(z0_9, z0_11)
                z1_12, z1_14 = T.simd.vdintlv(z0_12, z0_14)
                z1_13, z1_15 = T.simd.vdintlv(z0_13, z0_15)
                # Separate scales at distance 4.
                z2_0, z2_4 = T.simd.vdintlv(z1_0, z1_4)
                z2_1, z2_5 = T.simd.vdintlv(z1_1, z1_5)
                z2_2, z2_6 = T.simd.vdintlv(z1_2, z1_6)
                z2_3, z2_7 = T.simd.vdintlv(z1_3, z1_7)
                z2_8, z2_12 = T.simd.vdintlv(z1_8, z1_12)
                z2_9, z2_13 = T.simd.vdintlv(z1_9, z1_13)
                z2_10, z2_14 = T.simd.vdintlv(z1_10, z1_14)
                z2_11, z2_15 = T.simd.vdintlv(z1_11, z1_15)
                # Separate scales at distance 8.
                z3_0, z3_8 = T.simd.vdintlv(z2_0, z2_8)
                z3_1, z3_9 = T.simd.vdintlv(z2_1, z2_9)
                z3_2, z3_10 = T.simd.vdintlv(z2_2, z2_10)
                z3_3, z3_11 = T.simd.vdintlv(z2_3, z2_11)
                z3_4, z3_12 = T.simd.vdintlv(z2_4, z2_12)
                z3_5, z3_13 = T.simd.vdintlv(z2_5, z2_13)
                z3_6, z3_14 = T.simd.vdintlv(z2_6, z2_14)
                z3_7, z3_15 = T.simd.vdintlv(z2_7, z2_15)
                T.simd.vsts(sb_ub[chunk * 64, 0], z3_0, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 4, 0], z3_1, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 8, 0], z3_2, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 12, 0], z3_3, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 16, 0], z3_4, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 20, 0], z3_5, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 24, 0], z3_6, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 28, 0], z3_7, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 32, 0], z3_8, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 36, 0], z3_9, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 40, 0], z3_10, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 44, 0], z3_11, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 48, 0], z3_12, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 52, 0], z3_13, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 56, 0], z3_14, mask)
                T.simd.vsts(sb_ub[chunk * 64 + 60, 0], z3_15, mask)

    @T.macro
    def update(acc_ub, out_ub, sa_ub, sb_ub, parts, sg, group, init, commit):
        with T.SimdVF():
            mask = T.simd.pset(32)
            weights = T.simd.alloc_local(2 * step, "float32")
            total = T.simd.alloc_local(2, "float32")
            for j in tuple(range(step)):
                idx = group * step + j
                for h in (0, 1):
                    if inline_sb:
                        weights[j * 2 + h] = T.simd.vld(sb_ub[h * 64 + idx * 4, 0])
                    elif per_row:
                        weights[j * 2 + h] = T.simd.vld(sb_ub[j if stream_scales else idx, h * 64])
                    else:
                        weights[j * 2 + h] = T.simd.vld(sb_ub[0, sg * sa_k + idx], "BRC_B32")
            for r in T.serial(vm):
                for h in (0, 1):
                    if init:
                        total[h] = T.simd.vdup(0.0, "float32", mask)
                    else:
                        total[h] = T.simd.vld(acc_ub[r, h * 64])
                for j in tuple(range(step)):
                    if transpose_a:
                        scale = T.simd.vld(sa_ub[j, r], "BRC_B32")
                    else:
                        scale = T.simd.vld(sa_ub[r, group * step + j], "BRC_B32")
                    for h in (0, 1):
                        gain = T.simd.vmul(scale, weights[j * 2 + h], mask)
                        if (decode and k == 2048) or (tail_decode and not per_row):
                            # Preserve the original decoder's separate FP32 multiply and add.
                            partial = T.simd.vmul(T.simd.vld(parts[j][r, h * 64]), gain, mask)
                            if init and j == 0:
                                total[h] = partial
                            else:
                                total[h] = T.simd.vadd(total[h], partial, mask)
                        else:
                            T.simd.vmula(total[h], T.simd.vld(parts[j][r, h * 64]), gain, mask)
                for h in (0, 1):
                    if commit:
                        T.simd.vsts(
                            out_ub[r, h * 64], T.simd.vcvt(total[h], out_dtype), mask, dist="PK_B32"
                        )
                    else:
                        T.simd.vsts(acc_ub[r, h * 64], total[h], mask)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), _OPERAND),
        B: T.Tensor((n, k), _OPERAND),
        SA: T.Tensor((k_tiles, m) if transpose_a else (m, k_tiles), "float32"),
        SB: T.Tensor(bshape, "float32"),
        D: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((tile_m, a_width), _OPERAND)
            b_l1 = T.alloc_l1((tile_n, tile_k), _OPERAND)
            ax = [T.alloc_l0a((tile_m, 128), _OPERAND) for _ in range(step)]
            bx0 = [T.alloc_l0b((vn, 128), _OPERAND) for _ in range(step)]
            part_l0c = [T.alloc_l0c((tile_m, vn), _ACC) for _ in range(step)]
            part_ub = [T.alloc_shared((vm, vn), _ACC) for _ in range(step)]
            acc_ub = T.alloc_shared((vm, vn), _ACC)
            out_ub = T.view(acc_ub, (vm, 2 * vn), dtype=out_dtype)
            sa_ub = T.alloc_shared(sa_shape, "float32")
            sb_ub = T.alloc_shared(sub, "float32")
            versions = {a_l1: a_slots, b_l1: stages, acc_ub: 1, sa_ub: sa_slots, sb_ub: sb_slots}
            for buf in ax:
                versions[buf] = 1
            for buf in bx0:
                versions[buf] = 1
            for buf in part_l0c:
                versions[buf] = 1
            # In the four-product schedule, FIX can start the next two
            # writes while V consumes this group. The last two wait for
            # both vector cores before overwriting the single-bank slots.
            for idx, buf in enumerate(part_ub):
                versions[buf] = 2 if step == 3 or idx < 2 else 1
            T.annotate_buffer_versions(versions)
            if resident:
                base = 0 if decode else bx * tile_m
                T.copy(A[base : base + tile_m, :], a_l1)
            if resident or keep_sa:
                first_row = (0 if decode else bx * tile_m) + sid * vm
                T.copy(SA[first_row : first_row + vm, :], sa_ub)
            for t in (
                T.Pipelined(visits, num_stages=2)
                if resident
                else T.serial(1)
                if tail_decode
                else T.Persistent([out_tiles], blocks, bx)
            ):
                if decode:
                    m_tile = 0
                    n_tile = bx * visits + t if contiguous else t * blocks + bx
                elif rotate_columns:
                    # Use the same shifted column for the weights, their
                    # scales and the final write, including any short tail.
                    m_tile = bx
                    shift = bx // group_size
                    if group_size * starts < blocks:
                        shift = shift % starts
                    # A resident kernel loops over columns directly.
                    # The persistent index also includes the core number.
                    shifted = (t if resident else t // blocks) + shift
                    n_tile = T.Select(shifted < n_tiles, shifted, shifted - n_tiles)
                    T.assume(n_tile >= 0 and n_tile < n_tiles)
                elif resident:
                    m_tile, n_tile = bx, t * (blocks // window) + bx // window
                elif single_tile:
                    m_tile, n_tile = 0, bx
                else:
                    m_tile, n_tile = swizzle(t)
                    T.assume(m_tile >= 0 and m_tile < m_tiles)
                    T.assume(n_tile >= 0 and n_tile < n_tiles)
                m_start = m_tile * tile_m
                # Shift the final read left to stay inside B. Only columns
                # 64..127 of that tile belong to the final scale block.
                n_start = T.min(n - tile_n, n_tile * tile_n) if tail else n_tile * tile_n
                row = m_start + sid * vm
                col_start = n_start
                n_blk = n_tile
                if not per_row:
                    T.copy(SB[n_blk : n_blk + 1, :], sb_ub)
                if not fuse_zero:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        zero = T.simd.vdup(0.0, "float32", full)
                        for r in T.serial(vm):
                            for h in (0, 1):
                                T.simd.vsts(acc_ub[r, h * 64], zero, full)
                for sg in (
                    T.Pipelined(sa_groups, num_stages=2) if overlap_sa else T.serial(sa_groups)
                ):
                    if inline_sb:
                        # With K1536, only 12 columns are live. The shuffle
                        # keeps the other four separate and update skips them.
                        T.copy(SB[col_start : col_start + 128, :], sb_ub[:, :k_tiles])
                        transpose_weight_tile(sb_ub)
                    elif per_row and not stream_scales:
                        T.copy(SB[sg * sa_k : (sg + 1) * sa_k, col_start : col_start + 128], sb_ub)
                    if not keep_sa and not resident and not transpose_a:
                        # Persistent indices advance by one wave. Only the first
                        # visit in a row window needs to refresh its scales.
                        if refresh_sa:
                            if t % (n_tiles * window) < blocks:
                                T.copy(SA[row : row + vm, sg * sa_k : (sg + 1) * sa_k], sa_ub)
                        else:
                            T.copy(SA[row : row + vm, sg * sa_k : (sg + 1) * sa_k], sa_ub)
                    for group in T.Pipelined(
                        sa_k // step, num_stages=stages, annotations={"enable_offset": True}
                    ):
                        lo = (sg * sa_k + group * step) * 128
                        with T.Stage(0), T.Task():
                            if not resident:
                                T.copy(A[m_start : m_start + tile_m, lo : lo + tile_k], a_l1)
                            T.copy(B[n_start : n_start + tile_n, lo : lo + tile_k], b_l1)
                        if transpose_a:
                            with T.Stage(2), T.Task():
                                T.copy(SA[group * step : (group + 1) * step, row : row + vm], sa_ub)
                        if stream_scales:
                            with T.Stage(2), T.Task():
                                start = sg * sa_k + group * step
                                T.copy(SB[start : start + step, col_start : col_start + vn], sb_ub)
                        with T.Stage(2):
                            for j in tuple(range(step)):
                                left_col = (lo if resident else 0) + j * 128
                                T.copy(a_l1[:, left_col : left_col + 128], ax[j])
                                T.copy(b_l1[:, j * 128 : (j + 1) * 128], bx0[j])
                                T.gemm(
                                    ax[j], bx0[j], part_l0c[j], transpose_B=True, clear_accum=True
                                )
                                T.dual_copy(part_l0c[j], part_ub[j])
                        with T.Stage(3):
                            if fuse_store:
                                if fuse_zero and sg == 0 and group == 0:
                                    update(
                                        acc_ub,
                                        out_ub,
                                        sa_ub,
                                        sb_ub,
                                        part_ub,
                                        sg,
                                        group,
                                        True,
                                        False,
                                    )
                                elif sg == sa_groups - 1 and group == sa_k // step - 1:
                                    update(
                                        acc_ub,
                                        out_ub,
                                        sa_ub,
                                        sb_ub,
                                        part_ub,
                                        sg,
                                        group,
                                        False,
                                        True,
                                    )
                                else:
                                    update(
                                        acc_ub,
                                        out_ub,
                                        sa_ub,
                                        sb_ub,
                                        part_ub,
                                        sg,
                                        group,
                                        False,
                                        False,
                                    )
                            else:
                                update(
                                    acc_ub,
                                    out_ub,
                                    sa_ub,
                                    sb_ub,
                                    part_ub,
                                    sg,
                                    group,
                                    False,
                                    False,
                                )
                if not fuse_store:
                    # Consume both FP32 vectors before narrowing into the same row.
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for r in T.serial(vm):
                            v0 = T.simd.vld(acc_ub[r, 0])
                            v1 = T.simd.vld(acc_ub[r, 64])
                            T.simd.vsts(
                                out_ub[r, 0], T.simd.vcvt(v0, out_dtype), mask, dist="PK_B32"
                            )
                            T.simd.vsts(
                                out_ub[r, 64], T.simd.vcvt(v1, out_dtype), mask, dist="PK_B32"
                            )
                if tail and n_tile == n_tiles - 1:
                    T.copy(out_ub[:, vn - tail : vn], D[row : row + vm, n - tail : n])
                else:
                    T.copy(out_ub[:, :vn], D[row : row + vm, col_start : col_start + vn])

    return main


_RESIDENT_K512 = {True: 8, False: 4}


def _inline_weight_scales(
    m: int, n: int, k: int, cubes: int, per_row: bool, out_dtype: str
) -> bool:
    """Only the resident BF16 kernel reads per-row weights in their original layout."""
    return (
        cubes == 32
        and per_row
        and out_dtype == "bfloat16"
        and (m, n, k)
        in (
            (4096, 32768, 512),
            (4096, 7168, 2048),
            (128, 32768, 512),
            (128, 7168, 2048),
            (128, 24576, 1536),
        )
    )


def _resident_k512_program(per: bool, m: int = 4096):
    """Keep a K512 activation tile in L1, reducing four products in registers."""
    n, k = 32768, 512
    bm, bn, depth = 128, 128, 4
    window = 1 if m == 128 else _RESIDENT_K512[per]
    aiv_rows = bm // 2
    fp8 = _OPERAND
    groups = n if per else n // bn
    st = bn if per else n // bn
    nr, nc = m // bm, n // bn
    assert nr % window == 0 and 32 % window == 0
    assert (bm + bn * depth) * k <= 524288 and bm * bn * 4 * 4 <= 262144
    assert aiv_rows * bn * (24 + 4) + (aiv_rows + (2 * st if per else st)) * 4 * 4 <= 244 * 1024
    keep_left = per or m == 128

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        B: T.Tensor((n, k), fp8),
        SA: T.Tensor((m, 4), "float32"),
        SB: T.Tensor((groups, 4), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, k), fp8)
            b = T.alloc_l1((bn, k), fp8)
            left = [T.alloc_l0a((bm, 128), fp8) for _ in range(4)]
            right = [T.alloc_l0b((bn, 128), fp8) for _ in range(4)]
            acc = [T.alloc_l0c((bm, bn), "float32") for _ in range(4)]
            part = [T.alloc_shared((aiv_rows, bn), "float32") for _ in range(4)]
            sa = T.alloc_shared((aiv_rows, 4), "float32")
            sb = T.alloc_shared((st, 4), "float32")
            out = T.alloc_shared((aiv_rows, bn), "bfloat16")
            versions = {a: 1, b: depth, sa: 1, sb: 2 if per else 1, out: 2}
            # FIX can fill the next two partials while the vector cores
            # finish the current group. The last two slots are single buffered.
            for idx in tuple(range(4)):
                versions[left[idx]] = 1
                versions[right[idx]] = 1
                versions[acc[idx]] = 1
                versions[part[idx]] = 2 if idx < 2 else 1
            T.annotate_buffer_versions(versions)
            # A and its row scales stay live across all columns assigned
            # to this core in the current row window.
            if not per:
                T.copy(SB, sb)
            for slab in T.serial(nr // window):
                row = (slab * window + core % window) * bm + sid * aiv_rows
                r = (slab * window + core % window) * bm
                T.copy(A[r : r + bm, :], a)
                if keep_left:
                    for j in (0, 1, 2, 3):
                        T.copy(a[:, j * 128 : (j + 1) * 128], left[j])
                T.copy(SA[row : row + aiv_rows, :], sa)
                for t in T.Pipelined(nc * window // 32, num_stages=depth):
                    ci = t * (32 // window) + core // window
                    c = ci * bn
                    T.copy(B[c : c + bn, :], b)
                    if per:
                        T.copy(SB[c : c + 128, :], sb)
                    for j in (0, 1, 2, 3):
                        if not keep_left:
                            T.copy(a[:, j * 128 : (j + 1) * 128], left[j])
                        T.copy(b[:, j * 128 : (j + 1) * 128], right[j])
                        T.gemm(left[j], right[j], acc[j], transpose_B=True, clear_accum=True)
                        T.dual_copy(acc[j], part[j])
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        factors = T.simd.alloc_local(8, "float32")
                        total = T.simd.alloc_local(2, "float32")
                        # Read 64 consecutive four-scale rows per half. Two
                        # deinterleaves separate even and odd K groups, then
                        # recover one 64-column vector for each K128 product.
                        if per:
                            for h in (0, 1):
                                x0 = T.simd.vld(sb[h * 64, 0])
                                x1 = T.simd.vld(sb[h * 64 + 16, 0])
                                x2 = T.simd.vld(sb[h * 64 + 32, 0])
                                x3 = T.simd.vld(sb[h * 64 + 48, 0])
                                e0, o0 = T.simd.vdintlv(x0, x1)
                                e1, o1 = T.simd.vdintlv(x2, x3)
                                w0, w2 = T.simd.vdintlv(e0, e1)
                                w1, w3 = T.simd.vdintlv(o0, o1)
                                factors[h] = w0
                                factors[2 + h] = w1
                                factors[4 + h] = w2
                                factors[6 + h] = w3
                        else:
                            for j in (0, 1, 2, 3):
                                for h in (0, 1):
                                    factors[j * 2 + h] = T.simd.vld(sb[ci, j], "BRC_B32")
                        for l in T.serial(aiv_rows):
                            for h in (0, 1):
                                total[h] = T.simd.vdup(0.0, "float32", mask)
                            for j in (0, 1, 2, 3):
                                scale = T.simd.vld(sa[l, j], "BRC_B32")
                                for h in (0, 1):
                                    gain = T.simd.vmul(scale, factors[j * 2 + h], mask)
                                    T.simd.vmula(
                                        total[h], T.simd.vld(part[j][l, h * 64]), gain, mask
                                    )
                            for h in (0, 1):
                                T.simd.vsts(
                                    out[l, h * 64],
                                    T.simd.vcvt(total[h], "bfloat16"),
                                    mask,
                                    dist="PK_B32",
                                )
                    T.copy(out, D[row : row + aiv_rows, c : c + bn])

    return main


def _fp8_block_mixed_program(
    m: int, n: int, k: int, out_dtype: str, blocks: int = 32, per_row: bool = False
):
    """Pipelined native-FP8 Cube + Vector block-scaled accumulation (no FP16 fold)."""
    if blocks == 32 and out_dtype == "bfloat16" and (n, k) == (32768, 512) and m in (128, 4096):
        return _resident_k512_program(per_row, m)
    tail_decode = (m, n, k) == (128, 2112, 7168)
    supported = out_dtype == "bfloat16" or (tail_decode and per_row and out_dtype == "float16")
    if blocks == 32 and supported and (m, n, k, per_row) in _MULTI_PRODUCT:
        return _multi_product_program(m, n, k, out_dtype, per_row)
    if blocks == 32 and (m, n, k) in _SHARED_ACTIVATION:
        return _shared_activation_program(m, n, k, out_dtype, per_row)
    tile_m = _DECODE_HEIGHT[n, k] if m == 128 and blocks == 32 else 128
    m_tiles = m // tile_m
    k_tiles = k // 128
    grid = (m, n, k, per_row)
    paired = blocks == 32 and grid in _ROW_SPLIT
    step = 2
    if paired:
        # Both halves of each 256-element K transfer have independent
        # scales. The vector cores accumulate them in increasing K order.
        tile_n, window, stages, sa_k = _ROW_SPLIT[grid]
        tile_k = 256
        vm, vn = tile_m // 2, tile_n
        assert k_tiles % sa_k == sa_k % 2 == n % tile_n == m % tile_m == 0
    else:
        tile_n, tile_k, stages = 256, 128, 3
        vm, vn = tile_m, tile_n // 2
        window = min(4, m_tiles)
        chunks = (16, 12, 8, 4) if per_row else (12, 8, 4, 2, 1)
        sa_k = next(d for d in chunks if k_tiles % d == 0)
    n_tiles = (n + tile_n - 1) // tile_n
    sb_rows = (n + 127) // 128
    out_tiles = m_tiles * n_tiles
    # The scale transpose pads to 256 columns even for a 192-column tile.
    bshape = (k_tiles, -(-n // 256) * 256) if per_row else (sb_rows, k_tiles)
    sub = (sa_k, vn) if per_row else (2, k_tiles) if paired else (k_tiles,)
    sa_groups = k_tiles // sa_k

    swizzle = _column_swizzle(m_tiles, n_tiles, window)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), _OPERAND),
        B: T.Tensor((n, k), _OPERAND),
        SA: T.Tensor((m, k_tiles), "float32"),
        SB: T.Tensor(bshape, "float32"),
        D: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            a_l1 = T.alloc_l1((tile_m, tile_k), _OPERAND)
            b_l1 = T.alloc_l1((tile_n, tile_k), _OPERAND)
            if paired:
                ax = [T.alloc_l0a((tile_m, 128), _OPERAND) for _ in range(step)]
                bx0 = [T.alloc_l0b((tile_n, 128), _OPERAND) for _ in range(step)]
                partials = [T.alloc_l0c((tile_m, tile_n), _ACC) for _ in range(step)]
                values = [T.alloc_shared((vm, vn), _ACC) for _ in range(step)]
            else:
                part_l0c = T.alloc_l0c((tile_m, tile_n), _ACC)
                part_ub = T.alloc_shared((vm, vn), _ACC)
            acc_ub = T.alloc_shared((vm, vn), _ACC)
            out_ub = T.alloc_shared((vm, vn), out_dtype)
            sa_ub = T.alloc_shared((vm, sa_k), "float32")
            sb_ub = T.alloc_shared(sub, "float32")
            if paired:
                versions = {a_l1: stages, b_l1: stages, acc_ub: 1, sa_ub: 1, sb_ub: 1, out_ub: 1}
                for buf in ax:
                    versions[buf] = 1
                for buf in bx0:
                    versions[buf] = 1
                for buf in partials:
                    versions[buf] = 1
                for buf in values:
                    versions[buf] = 1
                T.annotate_buffer_versions(versions)
            else:
                T.annotate_buffer_versions({a_l1: stages, b_l1: stages})
            for tile_idx in T.Persistent([out_tiles], blocks, bx):
                m_tile, n_tile = swizzle(tile_idx)
                if paired:
                    T.assume(m_tile >= 0 and m_tile < m_tiles)
                    T.assume(n_tile >= 0 and n_tile < n_tiles)
                m_start = m_tile * tile_m
                n_start = n_tile * tile_n
                n_cols = T.min(tile_n, n - n_start)
                row = m_start + sid * vm if paired else m_start
                col_start = n_start if paired else n_start + sid * vn
                sid_cols = T.max(0, T.min(vn, n - col_start))
                if not per_row:
                    if paired and tile_n == 192:
                        # A tile starts at offset 0 or 64 in a 128-column block.
                        first = n_start // 128
                        T.copy(SB[first, :], sb_ub[0, :])
                        T.copy(SB[T.min(first + 1, sb_rows - 1), :], sb_ub[1, :])
                    elif paired:
                        T.copy(SB[n_tile * 2 : n_tile * 2 + 2, :], sb_ub)
                    else:
                        n_blk = T.min(sb_rows - 1, n_tile * 2 + sid)
                        T.copy(SB[n_blk, :], sb_ub)
                if paired:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        zero = T.simd.vdup(0.0, "float32", full)
                        for r in T.serial(vm):
                            for lane in tuple(range(vn // 64)):
                                T.simd.vsts(acc_ub[r, lane * 64], zero, full)
                for sg in T.serial(sa_groups):
                    if per_row:
                        T.copy(SB[sg * sa_k : (sg + 1) * sa_k, col_start : col_start + vn], sb_ub)
                    T.copy(SA[row : row + vm, sg * sa_k : (sg + 1) * sa_k], sa_ub)
                    if paired:
                        for group in T.Pipelined(sa_k // step, num_stages=stages):
                            lo = (sg * sa_k + group * step) * 128
                            T.copy(A[m_start : m_start + tile_m, lo : lo + tile_k], a_l1)
                            T.copy(B[n_start : n_start + tile_n, lo : lo + tile_k], b_l1)
                            for j in (0, 1):
                                lk = group * 2 + j
                                ki = sg * sa_k + lk
                                _load_product(a_l1, b_l1, ax[j], bx0[j], partials[j], values[j], j)
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    if per_row:
                                        s0 = T.simd.vld(sb_ub[lk, 0])
                                        s1 = T.simd.vld(sb_ub[lk, 64])
                                        s2 = T.simd.vld(sb_ub[lk, 128])
                                        s3 = T.simd.vld(sb_ub[lk, 192]) if vn == 256 else s2
                                    else:
                                        s0 = T.simd.vld(sb_ub[0, ki], "BRC_B32")
                                        # The second vector uses the next scale on
                                        # odd 192-column tiles.
                                        s1 = (
                                            T.simd.vld(sb_ub[(n_start // 64) % 2, ki], "BRC_B32")
                                            if vn == 192
                                            else s0
                                        )
                                        s2 = T.simd.vld(sb_ub[1, ki], "BRC_B32")
                                        s3 = s2
                                    reg = T.simd.alloc_local(4, "float32")
                                    for r in T.serial(vm):
                                        sa = T.simd.vld(sa_ub[r, lk], "BRC_B32")
                                        for lane in tuple(range(vn // 64)):
                                            reg[lane] = T.simd.vld(acc_ub[r, lane * 64])
                                            factor = T.simd.vmul(sa, (s0, s1, s2, s3)[lane], mask)
                                            T.simd.vmula(
                                                reg[lane],
                                                T.simd.vld(values[j][r, lane * 64]),
                                                factor,
                                                mask,
                                            )
                                            T.simd.vsts(acc_ub[r, lane * 64], reg[lane], mask)
                    else:
                        for lk in T.Pipelined(
                            sa_k, num_stages=stages, annotations={"enable_offset": True}
                        ):
                            ki = sg * sa_k + lk
                            k_start = ki * 128
                            with T.Stage(0), T.Task():
                                T.copy(A[m_start : m_start + tile_m, k_start : k_start + 128], a_l1)
                                T.copy(
                                    B[n_start : n_start + n_cols, k_start : k_start + 128],
                                    b_l1[:n_cols, :],
                                )
                            with T.Stage(1), T.Task():
                                T.gemm(a_l1, b_l1, part_l0c, transpose_B=True, clear_accum=True)
                            with T.Stage(2):
                                T.dual_copy(part_l0c, part_ub)
                                if sid_cols > 0:
                                    with T.SimdVF():
                                        mask = T.simd.pset(32)
                                        if per_row:
                                            s0 = T.simd.vld(sb_ub[lk, 0])
                                            s1 = T.simd.vld(sb_ub[lk, 64])
                                        else:
                                            sb_v = T.simd.vld(sb_ub[ki], dist="BRC_B32")
                                        for r in T.serial(vm):
                                            if per_row:
                                                factor = T.simd.vld(sa_ub[r, lk], dist="BRC_B32")
                                                p0 = T.simd.vmul(
                                                    T.simd.vld(part_ub[r, 0]),
                                                    T.simd.vmul(factor, s0, mask),
                                                    mask,
                                                )
                                                p1 = T.simd.vmul(
                                                    T.simd.vld(part_ub[r, 64]),
                                                    T.simd.vmul(factor, s1, mask),
                                                    mask,
                                                )
                                            else:
                                                s = T.simd.vmul(
                                                    T.simd.vld(sa_ub[r, lk], dist="BRC_B32"),
                                                    sb_v,
                                                    mask,
                                                )
                                                p0 = T.simd.vmul(T.simd.vld(part_ub[r, 0]), s, mask)
                                                p1 = T.simd.vmul(
                                                    T.simd.vld(part_ub[r, 64]), s, mask
                                                )
                                            if ki == 0:
                                                T.simd.vsts(acc_ub[r, 0], p0, mask)
                                                T.simd.vsts(acc_ub[r, 64], p1, mask)
                                            else:
                                                T.simd.vsts(
                                                    acc_ub[r, 0],
                                                    T.simd.vadd(T.simd.vld(acc_ub[r, 0]), p0, mask),
                                                    mask,
                                                )
                                                T.simd.vsts(
                                                    acc_ub[r, 64],
                                                    T.simd.vadd(
                                                        T.simd.vld(acc_ub[r, 64]), p1, mask
                                                    ),
                                                    mask,
                                                )
                if paired:
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for r in T.serial(vm):
                            for lane in tuple(range(vn // 64)):
                                T.simd.vsts(
                                    out_ub[r, lane * 64],
                                    T.simd.vcvt(T.simd.vld(acc_ub[r, lane * 64]), out_dtype),
                                    mask,
                                    dist="PK_B32",
                                )
                    T.copy(out_ub, D[row : row + vm, col_start : col_start + vn])
                elif sid_cols > 0:
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for r in T.serial(vm):
                            T.simd.vsts(
                                out_ub[r, 0],
                                T.simd.vcvt(T.simd.vld(acc_ub[r, 0]), out_dtype),
                                mask,
                                dist="PK_B32",
                            )
                            T.simd.vsts(
                                out_ub[r, 64],
                                T.simd.vcvt(T.simd.vld(acc_ub[r, 64]), out_dtype),
                                mask,
                                dist="PK_B32",
                            )
                    T.copy(
                        out_ub[:, :sid_cols],
                        D[m_start : m_start + vm, col_start : col_start + sid_cols],
                    )

    return main


def _use_activation_grid(m: int, n: int, k: int, cubes: int, per_row: bool, out_dtype: str) -> bool:
    return (m, n, k, cubes, per_row, out_dtype) == (4096, 7168, 16384, 32, True, "bfloat16")


@functools.lru_cache(maxsize=1)
def _joint_scale_grid():
    """Transpose both long-K FP32 scale tables with one vector launch."""
    width = 192
    m, n, groups = 4096, 7168, 128
    pitch = 152
    left = (m + width - 1) // width
    right = (n + width - 1) // width
    assert left + right == 60 and 4 * width * (pitch + groups) <= 232 * 1024

    @T.prim_func
    def transpose(
        A: T.Tensor((m, groups), "float32"),
        B: T.Tensor((n, groups), "float32"),
        Y: T.Tensor((groups, m), "float32"),
        Z: T.Tensor((groups, n), "float32"),
    ):
        with T.Kernel(left + right) as bx:
            x = T.alloc_shared((width, pitch), "float32")
            y = T.alloc_shared((groups, width), "float32")
            # Each source ends in a 64-row tile. T.copy clips both GM
            # transfers independently. Unused UB lanes never reach GM.
            if bx < left:
                T.copy(A[bx * width : (bx + 1) * width, :], x[:, :groups])
            else:
                T.copy(B[(bx - left) * width : (bx - left + 1) * width, :], x[:, :groups])
            _transpose_scale_blocks(x, y, width, groups, pitch)
            if bx < left:
                T.copy(y, Y[:, bx * width : (bx + 1) * width])
            else:
                T.copy(y, Z[:, (bx - left) * width : (bx - left + 1) * width])

    return tilelang.compile(
        transpose, target="ascend", out_idx=[2, 3], pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=256)
def _make_fp8_block_mixed(
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    blocks: int = 32,
    per_row: bool = False,
    transpose_a: bool = False,
):
    if transpose_a:
        assert blocks == 32 and out_dtype == "bfloat16"
        program = _multi_product_program(m, n, k, out_dtype, per_row, transpose_a=True)
    else:
        program = _fp8_block_mixed_program(m, n, k, out_dtype, blocks, per_row)
    return tilelang.compile(
        program,
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


_TENSOR_DECODE_TILE = (96, 512)


@functools.lru_cache(maxsize=4)
def _make_tensor_decode(out_dtype: str, has_bias: bool):
    """Assign a complete 96-column strip to each of 22 Cube cores."""
    bm, n, k = 128, 2112, 7168
    bn, bk = _TENSOR_DECODE_TILE
    blocks = n // bn
    vm = bm // 2
    fp8 = "float8_e4m3fn"

    @T.prim_func
    def main(
        A: T.Tensor((bm, k), fp8),
        B: T.Tensor((n, k), fp8),
        ScaleA: T.Tensor((1, 1), "float32"),
        ScaleB: T.Tensor((1, 1), "float32"),
        Bias: T.Tensor((n,), out_dtype) if has_bias else None,
        D: T.Tensor((bm, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            c = T.alloc_l0c((bm, bn), "float32")
            v = T.alloc_shared((vm, bn), "float32")
            out = T.alloc_shared((vm, bn), out_dtype)
            sa = T.alloc_shared((1,), "float32")
            sb = T.alloc_shared((1,), "float32")
            versions = {a: 4, b: 4, c: 1, v: 1, out: 1, sa: 1, sb: 1}
            if has_bias:
                bias = T.alloc_shared((bn,), out_dtype)
                versions[bias] = 1
            T.annotate_buffer_versions(versions)
            col = core * bn
            row = sid * vm
            T.copy(ScaleA[0, :], sa)
            T.copy(ScaleB[0, :], sb)
            if has_bias:
                T.copy(Bias[col : col + bn], bias)
            for z in T.Pipelined(k // bk, num_stages=4, annotations={"enable_offset": True}):
                with T.Stage(0):
                    T.copy(A[:, z * bk : (z + 1) * bk], a)
                    T.copy(B[col : col + bn, z * bk : (z + 1) * bk], b)
                with T.Stage(2):
                    T.gemm(a, b, c, transpose_B=True, clear_accum=z == 0)
            T.dual_copy(c, v)
            with T.SimdVF():
                mask = T.simd.pset(32)
                head = T.simd.update_mask(bn - 64, 32)
                fa = T.simd.vld(sa[0], "BRC_B32")
                fb = T.simd.vld(sb[0], "BRC_B32")
                for h in (0, 1):
                    off = h * (bn - 64)
                    # Store the first 32 lanes, then all 64 lanes starting at column 32.
                    for r in T.serial(vm):
                        if has_bias:
                            value = T.simd.alloc_local(1, "float32")
                            value[0] = T.simd.vcvt(
                                T.simd.vld(bias[off], "UNPK_B16"), "float32", mask, part=0
                            )
                            partial = T.simd.vmul(T.simd.vld(v[r, off]), fa, mask)
                            T.simd.vmula(value[0], partial, fb, mask)
                        else:
                            value = T.simd.vmul(
                                T.simd.vmul(T.simd.vld(v[r, off]), fa, mask), fb, mask
                            )
                        T.simd.vsts(
                            out[r, off],
                            T.simd.vcvt(value[0] if has_bias else value, out_dtype),
                            head if h == 0 else mask,
                            dist="PK_B32",
                        )
            T.copy(out, D[row : row + vm, col : col + bn])

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=256)
def _make_gemm(m: int, n: int, k: int):
    """Compile the FP8 GEMM serving ``(m, n, k)``."""
    tile_m, tile_n, tile_k, stages, blocks = _tiles(m, n, k)
    return tilelang.compile(
        _fp8_program(m, n, k, tile_m, tile_n, tile_k, stages, blocks),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


@functools.lru_cache(maxsize=256)
def _make_epilogue(m: int, n: int, out_dtype: str, has_bias: bool, has_scale: bool = True):
    """Compile the scale, bias and cast pass for ``(m, n)`` and its output side."""
    return tilelang.compile(
        _scale_cast_program(m, n, out_dtype, has_bias, has_scale),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


_SPLIT_TILES = {
    (8, 4096, 512, (8, 4), (32, 4)): (16, 128, 128),
    (8, 4096, 12288, (8, 96), (32, 96)): (16, 128, 128),
    (16, 1280, 8192, (1, 1), (1, 1)): (16, 128, 128),
    (16, 4096, 4096, (16, 32), (32, 32)): (16, 128, 128),
    (512, 512, 4096, (512, 32), (4, 32)): (128, 128, 128),
    (512, 1024, 4096, (512, 32), (8, 32)): (128, 256, 64),
}


@functools.lru_cache(maxsize=32)
def _split_product(m, n, k, tile, per_tensor):
    # Per-tensor scaling follows the FP8 product. For block scales the
    # separate input folds feed the 16-bit product with a fused final cast.
    args = (m, n, k, *tile, 2, 32)
    program = _fp8_program(*args) if per_tensor else _gemm16_program(*args, "bfloat16")
    return tilelang.compile(
        program, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


class AscendGEMMFP8Kernel(Kernel, GEMMFP8FwdInterface):
    """FP8 NT matmul on the Ascend 950 matrix unit.

    Per-tensor scaling runs after a native FP8 product. For supported block
    grids, the vector cores combine native 128-wide products with FP32 scales.
    Other grids and biased calls fold the two scaled operands into FP16.
    A one-row contraction streams the original FP8 operands on the vector unit when
    the resident activation and staged weight rows fit UB, avoiding intermediate operands.
    """

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: GEMMFP8Call) -> Optional[str]:
        if call.dtype != torch.float8_e4m3fn:
            return "requires float8_e4m3fn operands"
        if call.out_dtype not in _OUT_DTYPE_NAMES:
            return "requires a float16 or bfloat16 output"
        if call.k <= 0 or call.k % 128 or call.n % 16:
            return f"requires positive K divisible by 128 and N divisible by 16, got n={call.n}, k={call.k}"
        return super().refusal(call)

    def __init__(self, call: GEMMFP8Call):
        device_index = call.device.index
        super().__init__(device_index=device_index)
        name = torch.npu.get_device_name(device_index)
        if "Ascend950" not in name:
            raise RuntimeError(f"These FP8 schedules require Ascend 950, got {name}")
        cubes = get_num_cube_cores(device_id=device_index or 0)
        if cubes < 32:
            raise RuntimeError("These FP8 schedules require at least 32 Cube cores")
        out_dtype = _OUT_DTYPE_NAMES[call.out_dtype]
        per_tensor = tuple(call.scale_a_shape) == (1, 1) and tuple(call.scale_b_shape) == (1, 1)
        self._per_tensor = per_tensor
        self._scale_grid = None
        self._joint_grid = None
        key = call.m, call.n, call.k, tuple(call.scale_a_shape), tuple(call.scale_b_shape)
        tile = _SPLIT_TILES.get(key)
        if cubes == 32 and not call.has_bias and out_dtype == "bfloat16" and tile is not None:
            self._single_row = False
            self._block_mixed = False
            self._gemm = _split_product(call.m, call.n, call.k, tile, per_tensor)
            if per_tensor:
                self._epilogue = _make_epilogue(call.m, call.n, out_dtype, False)
            else:
                self._fold_a = _make_fold(call.m, call.k, call.m, 1)
                self._fold_b = _make_fold(call.n, call.k, (call.n + 127) // 128, 128)
                self._fused_cast = True
                self._epilogue = None
            return
        tile_n = (
            _gemv_tile(call.n, call.k, per_tensor, call.scale_b_shape[0] == call.n)
            if call.m == 1
            else None
        )
        self._single_row = tile_n is not None
        if self._single_row:
            self._gemv = _make_gemv(
                call.n,
                call.k,
                call.scale_a_shape,
                call.scale_b_shape,
                out_dtype,
                call.has_bias,
                tile_n,
            )
            return
        if per_tensor:
            if (
                cubes == 32
                and (call.m, call.n, call.k) == (128, 2112, 7168)
                and (not call.has_bias or out_dtype == "bfloat16")
            ):
                self._block_mixed = True
                self._gemm = _make_tensor_decode(out_dtype, call.has_bias)
                return
            self._block_mixed = (
                cubes in (32, 36)
                and not call.has_bias
                and (call.m, call.n, call.k) in TENSOR_SCALE_TILES
            )
            if self._block_mixed:
                self._gemm = scaled_fp8(call.m, call.n, call.k, out_dtype, False, cubes)
                return
            self._gemm = _make_gemm(call.m, call.n, call.k)
            self._epilogue = _make_epilogue(call.m, call.n, out_dtype, call.has_bias)
            return
        k_tiles = call.k // 128
        sb_rows = (call.n + 127) // 128
        small = cubes == 32 and call.m == 128 and (call.n, call.k) in _DECODE_HEIGHT
        row_scales = tuple(call.scale_b_shape) == (call.n, k_tiles)
        jobs = (call.m // 128) * ((call.n + 255) // 256)
        if row_scales:
            eligible = small or (cubes in (32, 36) and (call.m, call.n, call.k) in _ROW_GRIDS)
        else:
            eligible = tuple(call.scale_b_shape) == (sb_rows, k_tiles) and (
                small
                or (
                    call.m >= 256
                    and call.m % 128 == 0
                    and call.n >= 256
                    and call.k % 128 == 0
                    and k_tiles <= 256
                    and jobs >= 32
                )
            )
        self._block_mixed = (
            eligible and not call.has_bias and tuple(call.scale_a_shape) == (call.m, k_tiles)
        )
        if self._block_mixed:
            transpose_a = _use_activation_grid(call.m, call.n, call.k, cubes, row_scales, out_dtype)
            if transpose_a:
                self._joint_grid = _joint_scale_grid()
            elif row_scales and not _inline_weight_scales(
                call.m, call.n, call.k, cubes, row_scales, out_dtype
            ):
                shape = call.m, call.n, call.k
                if cubes == 32 and shape in _VECTOR_SCALES:
                    # The short 576-column decode uses the original single-element gather.
                    if (call.n, k_tiles) in _BLOCK_GRID_WIDTH and shape != (128, 576, 7168):
                        self._scale_grid = _blocked_scale_grid(
                            call.n, k_tiles, _VECTOR_SCALES[shape]
                        )
                    else:
                        self._scale_grid = _vector_scale_grid(
                            call.n, k_tiles, _VECTOR_SCALES[shape]
                        )
                else:
                    self._scale_grid = _transpose_scales(call.n, k_tiles, 2 * cubes)
            blocks = 36 if cubes == 36 and (row_scales or -(-jobs // 36) < -(-jobs // 32)) else 32
            self._gemm = _make_fp8_block_mixed(
                call.m, call.n, call.k, out_dtype, blocks, row_scales, transpose_a
            )
            self._epilogue = None
            return
        self._fold_a = _make_fold(
            call.m,
            call.k,
            call.scale_a_shape[0],
            1 if call.scale_a_shape[0] == call.m else call.m,
        )
        self._fold_b = _make_fold(
            call.n,
            call.k,
            call.scale_b_shape[0],
            1 if call.scale_b_shape[0] == call.n else 128,
        )
        # Without a bias there is nothing left for an epilogue to do once the fixpipe casts
        # the accumulator, so the product writes the call's dtype directly and the FP32
        # accumulator never reaches GM. With a bias the epilogue still runs.
        self._fused_cast = not call.has_bias
        self._gemm = _make_gemm16(
            call.m, call.n, call.k, out_dtype if self._fused_cast else _ACC, cubes
        )
        self._epilogue = (
            None
            if self._fused_cast
            else _make_epilogue(call.m, call.n, out_dtype, True, has_scale=False)
        )

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._single_row:
            if bias is None:
                return self._gemv(a, b, scale_a, scale_b)
            return self._gemv(a, b, scale_a, scale_b, bias)
        if self._block_mixed:
            if self._joint_grid is not None:
                scale_a, scale_b = self._joint_grid(scale_a, scale_b)
            elif self._scale_grid is not None:
                scale_b = self._scale_grid(scale_b)
            if bias is not None:
                return self._gemm(a, b, scale_a, scale_b, bias)
            return self._gemm(a, b, scale_a, scale_b)
        if not self._per_tensor:
            a = self._fold_a(a, scale_a)
            b = self._fold_b(b, scale_b)
        out = self._gemm(a, b)
        if self._per_tensor:
            if bias is None:
                return self._epilogue(out, scale_a, scale_b)
            return self._epilogue(out, scale_a, scale_b, bias)
        if self._fused_cast:
            return out
        return self._epilogue(out, bias)


tileops.backend._registry.register_kernel_type("GEMMFP8FwdOp", "ascend", AscendGEMMFP8Kernel)
