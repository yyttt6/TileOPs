"""Ascend 950 INT8 GEMM: INT8 operands, INT32 accumulation, row and column scales.

The fixpipe can apply a scalar dequantization factor as the accumulator drains.
Aligned prefill calls also support row and column scales via a mixed Cube/Vector
kernel. The portable NT schedule handles partial tiles and other core counts
in one mixed launch. The two-launch fallback serves aligned shapes on the
original 32- and 36-core schedules.
"""

import functools
from typing import NamedTuple, Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.carver.arch.driver import get_num_cube_cores

import tileops.backend
from tileops._csrc import csrc_include
from tileops._kernels.ascend.gemm._int8_nt import make_quantized, nt_compilation
from tileops._kernels.ascend.gemm.scaled import scaled_program
from tileops._kernels.gemm.call_spec import GEMMINT8W8A8Call, GEMMINT8W8A8FwdInterface
from tileops._kernels.kernel_base import Compilation, Kernel
from tileops.backend._ascend_int8_toolchain import supports_int8_fixpipe_dequant

__all__ = ["AscendGEMMINT8Kernel"]

_OPERAND = "int8"
_ACC = "int32"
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
    tile_n = 224 if n % 224 == 0 else 256 if n % 256 == 0 else 128
    tile_k = 256 if k % 256 == 0 else 128
    # Two operand versions of 1-byte INT8 cost (rows + columns) * tile_k * stages bytes in L1.
    while tile_m > 16 and (tile_m + tile_n) * tile_k * 2 > 512 * 1024:
        tile_m -= 64
    return tile_m, tile_n, tile_k, 2, 32


@functools.lru_cache(maxsize=256)
def _fused_program(
    m: int,
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    stages: int,
    blocks: int,
    out_dtype: str,
):
    """Build the INT8 product with both scales applied by the fixpipe that drains it.

    One launch: the cube accumulates the exact INT32 product and the fixpipe dequantizes
    it to ``out_dtype`` on the way to GM, so the INT32 never reaches GM. Only the operator's
    single scalar form goes through here; see the module docstring for why.

    Raises:
        ValueError: A tile does not divide the shape, or exceeds an on-chip budget, or
            ``out_dtype`` is not the bfloat16 the fixpipe helper implements.
    """
    mad_k = 64
    k_tiles = -(-k // tile_k)
    if out_dtype != "bfloat16":
        raise ValueError(f"the fused path writes bfloat16, got {out_dtype}")
    if k % tile_k or tile_k % mad_k or n % tile_n or m % tile_m:
        raise ValueError(f"the fused path needs whole M, N and K tiles, got m={m}, n={n}, k={k}")
    if (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("INT32 accumulator exceeds the 256 KiB L0C capacity")

    @T.prim_func
    def main(
        A: T.Tensor((m, k), _OPERAND),
        B: T.Tensor((n, k), _OPERAND),
        ScaleA: T.Tensor((1, 1), "float32"),
        ScaleB: T.Tensor((1, 1), "float32"),
        D: T.Tensor((m, n), out_dtype),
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
                # The fixpipe drains L0C on a different pipe than the MMA fills it on.
                # TileLang brackets a call_extern with PIPE_M -> PIPE_S sync, which does not
                # order the fixpipe, so a late drain would read the previous tile's
                # accumulator. Barrier both sides.
                T.ascend_pipe_barrier("PIPE_ALL")
                T.call_extern(
                    "handle",
                    "tileops::l0c_to_bf16_dequant",
                    T.address_of(D[m_start, n_start]),
                    T.address_of(acc[0, 0]),
                    tile_n,
                    tile_m,
                    n,
                    T.address_of(ScaleA[0, 0]),
                    T.address_of(ScaleB[0, 0]),
                )
                T.ascend_pipe_barrier("PIPE_ALL")
                sched.next_block()

    return main


@functools.lru_cache(maxsize=256)
def _gemm_program(
    m: int, n: int, k: int, tile_m: int, tile_n: int, tile_k: int, stages: int, blocks: int
):
    """Build the INT8 product: one persistent block per Cube core, FP32-sized INT32 output.

    The accumulator is INT32 and every partial sum is an exact integer, so the only
    rounding in the whole op happens once, in the scale pass.
    """
    mad_k = 64  # one MAD step: two L0 versions of a 128-row INT8 operand take 16 KiB
    k_tiles = -(-k // tile_k)
    if k % tile_k or tile_k % mad_k or n % tile_n:
        raise ValueError(f"this schedule requires whole K and N tiles, got n={n}, k={k}")
    if (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("INT32 accumulator exceeds the 256 KiB L0C capacity")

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


@functools.lru_cache(maxsize=256)
def _scale_program(
    m: int, n: int, out_dtype: str, has_bias: bool, per_token: bool, per_channel: bool
):
    """Build the scale pass: ``out = cast(x * scale_a * scale_b + bias)``.

    The two multiplies and the bias add happen in FP32 in the reference's order, so the
    one rounding to ``out_dtype`` is the only rounding after the exact INT32 product.
    The INT32-to-FP32 widening runs on the vector unit: a scalar ``Cast`` between those
    two types is a bit reinterpretation in this backend, not a conversion.
    One vector core takes a row at a time in column tiles, so the row buffers stay small
    however wide the output is.
    """
    scale_a_shape = (m, 1) if per_token else (1, 1)
    scale_b_shape = (1, n) if per_channel else (1, 1)
    # Row buffers cost 12 bytes per column (double-buffered INT32 in, out-dtype out) on
    # top of the resident scales, so a wide output is walked in column tiles: the widest
    # divisor of N that keeps the pass inside the vector unit's 192 KiB.
    ub_budget = 176 * 1024
    resident = (4 * n if per_channel else 0) + (4 * n if has_bias else 0)
    tile_n = n if resident + 16 * n <= ub_budget else None
    if tile_n is None:
        cap = (ub_budget - resident) // 12
        divisors = [d for d in range(128, min(n, cap) + 1, 128) if n % d == 0]
        if not divisors:
            raise ValueError(f"this scale pass cannot hold N={n}: its resident rows are too wide")
        tile_n = divisors[-1]
    threads = min(1024, n)

    @T.prim_func
    def main(
        X: T.Tensor((m, n), _ACC),
        ScaleA: T.Tensor(scale_a_shape, "float32"),
        ScaleB: T.Tensor(scale_b_shape, "float32"),
        Bias: T.Tensor((n,), out_dtype) if has_bias else None,
        Y: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(_NUM_AIV_CORES) as core:
            if per_channel:
                channel_ub = T.alloc_shared((n,), "float32")
                T.copy(ScaleB[0, 0:n], channel_ub)
            else:
                sb_ub = T.alloc_shared((1, 1), "float32")
                T.copy(ScaleB[0:1, 0:1], sb_ub)
            if has_bias:
                # The bias is added in FP32, so it is widened once per block.
                bias_ub = T.alloc_shared((n,), "float32")
                with T.SimtVF(threads=threads):
                    for j in T.Parallel(n):
                        bias_ub[j] = T.Cast("float32", Bias[j])
            for row in T.Persistent([m], _NUM_AIV_CORES, core, num_stages=_CAST_STAGES):
                x_ub = T.alloc_shared((tile_n,), _ACC)
                out_ub = T.alloc_shared((tile_n,), out_dtype)
                sa_ub = T.alloc_shared((1, 1), "float32")
                T.annotate_buffer_versions({x_ub: _CAST_STAGES, out_ub: _CAST_STAGES})
                sa_row = row if per_token else 0
                T.copy(ScaleA[sa_row : sa_row + 1, 0:1], sa_ub)
                for col in T.serial(n // tile_n):
                    T.copy(X[row, col * tile_n : (col + 1) * tile_n], x_ub)
                    with T.SimdVF():
                        sa = T.simd.vld(sa_ub[0, 0], "BRC_B32")
                        if not per_channel:
                            sb = T.simd.vld(sb_ub[0, 0], "BRC_B32")
                        for j in T.serial(tile_n // 64):
                            base = j * 64
                            value = T.simd.vcvt(T.simd.vld(x_ub[base]), "float32")
                            value = T.simd.vmul(value, sa)
                            if per_channel:
                                value = T.simd.vmul(
                                    value, T.simd.vld(channel_ub[col * tile_n + base])
                                )
                            else:
                                value = T.simd.vmul(value, sb)
                            if has_bias:
                                value = T.simd.vadd(value, T.simd.vld(bias_ub[col * tile_n + base]))
                            T.simd.vsts(out_ub[base], T.simd.vcvt(value, out_dtype), dist="PK_B32")
                    T.copy(out_ub, Y[row, col * tile_n : (col + 1) * tile_n])

    return main


def _fusable(m: int, n: int, k: int) -> bool:
    """Whether ``(m, n, k)`` is whole tiles under the schedule ``_tiles`` picks.

    The fused path drains the accumulator with a hand-written C call that takes whole
    tiles, so it cannot serve a call whose M, N or K leaves a remainder.
    """
    tile_m, tile_n, tile_k, _, _ = _tiles(m, n, k)
    return m % tile_m == 0 and n % tile_n == 0 and k % tile_k == 0


def _use_fixpipe(m, n, k, out_dtype, *, per_token, per_channel, has_bias):
    return (
        not per_token
        and not per_channel
        and not has_bias
        and out_dtype == "bfloat16"
        and _fusable(m, n, k)
        and supports_int8_fixpipe_dequant()
    )


_QKV_SHAPE = (128, 10240, 8192)


@functools.lru_cache(maxsize=1)
def _qkv_program():
    """One 320-column tile per core, with two K transfers in flight."""
    m, n, k = _QKV_SHAPE
    bn, bk, depth = 320, 256, 4
    assert (m + bn) * bk * depth <= 524288 and k % bk == 0 and n == bn * 32 and m * bn * 4 <= 262144

    @T.prim_func
    def main(
        A: T.Tensor((m, k), "int8"),
        B: T.Tensor((n, k), "int8"),
        ScaleA: T.Tensor((1, 1), "float32"),
        ScaleB: T.Tensor((1, 1), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(32) as core:
            a = T.alloc_l1((m, bk), "int8")
            b = T.alloc_l1((bn, bk), "int8")
            acc = T.alloc_l0c((m, bn), "int32")
            T.annotate_buffer_versions({a: depth, b: depth, acc: 1})
            col = core * bn
            for ki in T.Pipelined(k // bk, num_stages=depth, annotations={"enable_offset": True}):
                lo = ki * bk
                with T.Stage(0), T.Task():
                    T.copy(A[:, lo : lo + bk], a)
                    T.copy(B[col : col + bn, lo : lo + bk], b, l2_cache_ctrl="NOTALLOC_KEEP")
                with T.Stage(2), T.Task():
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=ki == 0)
            # The external Fixpipe helper needs the same full barriers as
            # the scheduler-based INT32 path above.
            T.ascend_pipe_barrier("PIPE_ALL")
            T.call_extern(
                "handle",
                "tileops::l0c_to_bf16_dequant",
                T.address_of(D[0, col]),
                T.address_of(acc[0, 0]),
                bn,
                m,
                n,
                T.address_of(ScaleA[0, 0]),
                T.address_of(ScaleB[0, 0]),
            )
            T.ascend_pipe_barrier("PIPE_ALL")

    return main


def _fused_compilation(m: int, n: int, k: int, out_dtype: str, cores: int = 36) -> Compilation:
    tile_m, tile_n, tile_k, stages, blocks = _tiles(m, n, k)
    if (m, n, k) == _QKV_SHAPE:
        # The scalar-scale fixpipe needs no vector epilogue. Widening
        # the tile fits all 32 column blocks in a single wave.
        tile_n, stages = 320, 4
    return Compilation(
        _qkv_program()
        if cores == 32 and (m, n, k) == _QKV_SHAPE and out_dtype == "bfloat16"
        else _fused_program(m, n, k, tile_m, tile_n, tile_k, stages, blocks, out_dtype),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
        compile_flags=csrc_include("ascend_int8_dequant.h"),
    )


# M tile, K tile, L1 stages and unit flags. At M=4096 a 208-row
# tile shortens the last wave for N=4096 and 3584. K=29568 uses an
# initial 128-wide MAD followed by 115 full 256-wide steps.
_MIXED_36 = {
    (4096, 6144, 4096): (256, 256, 3, False),
    (4096, 4096, 14336): (208, 256, 4, True),
    (4096, 28672, 4096): (256, 256, 3, False),
    (4096, 10240, 8192): (256, 256, 3, False),
    (4096, 8192, 28672): (256, 256, 3, False),
    (4096, 3584, 18944): (208, 256, 4, True),
    (4096, 4608, 3584): (256, 256, 4, True),
    (4096, 8192, 29568): (256, 256, 3, True),
}


def _tuned_prefill(m, n, k, out_dtype, per_token, per_channel, has_bias):
    return (
        (m, n, k) in _MIXED_36
        and out_dtype == "bfloat16"
        and per_token
        and per_channel
        and has_bias == ((n, k) == (4608, 3584))
    )


# N tiles for small batches on the 32-Cube device. The two vector
# cores receive at least one complete FP32 register of columns each.
_DECODE_COLUMNS = {
    (6144, 4096): 192,
    (4096, 14336): 128,
    (28672, 4096): 224,
    (10240, 8192): 160,
    (8192, 28672): 256,
    (4608, 3584): 256,
    (3584, 18944): 128,
    (8192, 29568): 256,
}


def _decode_columns(m, n, k, per_token, per_channel, has_bias):
    if m not in (1, 64, 128) or not (per_token or per_channel):
        return None
    if has_bias and (n, k) != (4608, 3584):
        return None
    return _DECODE_COLUMNS.get((n, k))


class _WeightStream(NamedTuple):
    """K width, L1 depth and independent UB buffer counts."""

    bk: int
    l1_slots: int
    raw_slots: int
    nz_slots: int
    keep_activation: bool


_WEIGHT_STREAMS = {
    (64, 6144, 4096, "bfloat16"): _WeightStream(256, 5, 3, 2, True),
    (128, 6144, 4096, "bfloat16"): _WeightStream(256, 4, 2, 2, False),
    (1, 4096, 14336, "bfloat16"): _WeightStream(512, 5, 3, 2, True),
    (64, 4096, 14336, "bfloat16"): _WeightStream(512, 4, 2, 2, False),
    (1, 10240, 8192, "bfloat16"): _WeightStream(256, 4, 2, 1, False),
    (64, 10240, 8192, "bfloat16"): _WeightStream(256, 4, 2, 1, False),
    (1, 8192, 28672, "bfloat16"): _WeightStream(512, 3, 2, 1, False),
    (64, 8192, 28672, "bfloat16"): _WeightStream(256, 4, 3, 2, True),
    (1, 3584, 18944, "bfloat16"): _WeightStream(512, 5, 3, 2, True),
    (64, 3584, 18944, "bfloat16"): _WeightStream(512, 4, 2, 2, False),
    (1, 8192, 29568, "bfloat16"): _WeightStream(384, 4, 2, 2, False),
    (64, 8192, 29568, "bfloat16"): _WeightStream(384, 4, 2, 1, True),
    (64, 4096, 14336, "float16"): _WeightStream(512, 3, 2, 1, True),
}


def _streamed_product(m: int, n: int, k: int, out_dtype: str, schedule: _WeightStream):
    """Load A on the Cube and interleave signed weight bytes on the vector cores."""
    bk, d, dr, dn, keep_activation = schedule
    ah = "NORMAL_LV" if keep_activation else None
    # The 3584-column grid uses 28 full 128-column tiles. All
    # other grids have exactly one full tile per physical Cube.
    cores = 28 if n == 3584 else 32
    bn = n // cores
    bm = max(16, m)
    vn = bn // 2
    # Retain full vector loads in UB and trim the final store to the
    # number of columns produced by the corresponding half of Fixpipe.
    pitch = (vn + 63) // 64 * 64
    assert bn in (128, 192, 256, 320) and n == bn * cores and k % bk == 0 and bk in (256, 384, 512)
    assert d >= 2 and 1 <= dr <= d and 1 <= dn <= d
    assert (bm + bn) * bk * d <= 524288 and bm * bn * 4 <= 262144
    assert bk * (dr * vn + dn * (vn + 1)) + bm * pitch * 6 + 4 * (bm + pitch) <= 232 * 1024

    @T.prim_func
    def main(
        A: T.Tensor((m, k), "int8"),
        B: T.Tensor((n, k), "int8"),
        ScaleA: T.Tensor((m, 1), "float32"),
        ScaleB: T.Tensor((1, n), "float32"),
        D: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(cores, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), "int8")
            b = T.alloc_l1((bn, bk), "int8")
            acc = T.alloc_l0c((bm, bn), "int32")
            # The two vector cores own disjoint halves of the weight tile.
            # One guard row in each 32-byte NZ plane is skipped by the DMA.
            raw = T.alloc_shared((vn, bk), "int8")
            nz = T.alloc_shared((bk // 32, vn + 1, 32), "int8")
            val = T.alloc_shared((bm, pitch), "int32")
            out = T.alloc_shared((bm, pitch), out_dtype)
            sa = T.alloc_shared((bm,), "float32")
            sb = T.alloc_shared((pitch,), "float32")
            T.annotate_buffer_versions(
                {a: d, b: d, raw: dr, nz: dn, acc: 1, val: 1, out: 1, sa: 1, sb: 1}
            )
            start = core * bn + sid * vn
            for z in T.Pipelined(k // bk, num_stages=d):
                lo = z * bk
                T.copy(A[:, lo : lo + bk], a[:m, :], l2_cache_ctrl=ah)
                T.copy(B[start : start + vn, lo : lo + bk], raw, l2_cache_ctrl="NOTALLOC_KEEP")
                with T.SimdVF():
                    full = T.simd.pset(8, "PAT_ALL")
                    # K384 consists of a masked 128-byte prefix and
                    # a full 256-byte vector anchored to the right edge.
                    if bk == 384:
                        first = T.simd.update_mask(128, 8)
                    for r in T.serial(vn):
                        if bk == 384:
                            T.simd.vsstb(
                                T.simd.vld(raw[r, 0], "NORM_B8"), nz[0, r, 0], (vn + 1) << 16, first
                            )
                            T.simd.vsstb(
                                T.simd.vld(raw[r, 128], "NORM_B8"),
                                nz[4, r, 0],
                                (vn + 1) << 16,
                                full,
                            )
                        else:
                            for j in tuple(range(bk // 256)):
                                T.simd.vsstb(
                                    T.simd.vld(raw[r, j * 256], "NORM_B8"),
                                    nz[j * 8, r, 0],
                                    (vn + 1) << 16,
                                    full,
                                )
                # The helper counts pairs of bytes. The transfer does
                # not convert the signed INT8 values to floating point.
                T.evaluate(
                    T.call_intrin(
                        "void",
                        tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                        T.access_ptr(b[sid * vn, 0], "w"),
                        T.access_ptr(nz, "r"),
                        vn,
                        bk // 2,
                        bn,
                        "half",
                    )
                )
                T.gemm(
                    a,
                    b,
                    acc,
                    transpose_B=True,
                    clear_accum=z == 0,
                    unit_flag_ctrl=T.Select(z == k // bk - 1, 3, 2),
                )
            T.dual_copy(acc, val[:, :vn], unit_flag_ctrl=3)
            T.copy(ScaleA[:, 0], sa[:m])
            T.copy(ScaleB[0, start : start + vn], sb[:vn])
            with T.SimdVF():
                mask = T.simd.pset(32)
                if pitch != vn:
                    tail = T.simd.update_mask(vn % 64, 32)
                for j in tuple(range(pitch // 64)):
                    shift = j * 64
                    gain = T.simd.vld(sb[shift])
                    for r in T.serial(m):
                        x = T.simd.vcvt(T.simd.vld(val[r, shift]), "float32")
                        token = T.simd.vld(sa[r], "BRC_B32")
                        result = T.simd.vmul(T.simd.vmul(x, token, mask), gain, mask)
                        T.simd.vsts(
                            out[r, shift],
                            T.simd.vcvt(result, out_dtype),
                            tail if pitch != vn and j == pitch // 64 - 1 else mask,
                            dist="PK_B32",
                        )
            T.copy(out[:m, :vn], D[:, start : start + vn])

    return main


@functools.lru_cache(maxsize=256)
def _mixed_scaled_program(m, n, k, out_dtype, per_token, per_channel, blocks=32, has_bias=False):
    columns = _decode_columns(m, n, k, per_token, per_channel, has_bias) if blocks == 32 else None
    if columns:
        rows, depth, stages, flags = max(16, m), 256, 4, True
        tile = _WEIGHT_STREAMS.get((m, n, k, out_dtype))
        if tile and per_token and per_channel and not has_bias:
            return _streamed_product(m, n, k, out_dtype, tile)
    elif blocks == 36:
        rows, depth, stages, flags = _MIXED_36[m, n, k]
    elif blocks == 32 and _tuned_prefill(m, n, k, out_dtype, per_token, per_channel, has_bias):
        # Sixteen M tiles times an even N tile count fill the 32-core
        # grid. Reserve a separate 128-wide K prefix where required.
        rows, depth, stages, flags = 256, 256, (3 if k % 256 else 4), True
    else:
        rows, depth, stages, flags = 128, 256, 3, False
    return scaled_program(
        m,
        n,
        k,
        out_dtype,
        per_token,
        per_channel,
        _OPERAND,
        rows,
        depth,
        stages,
        blocks,
        unit_flags=flags,
        has_bias=has_bias,
        tile_n=columns or 256,
    )


def _use_mixed_scaled(m, n, k, out_dtype, *, per_token, per_channel, has_bias):
    return (
        not has_bias
        and (per_token or per_channel)
        and out_dtype in ("bfloat16", "float16")
        and m >= 256
        and m % 128 == 0
        and n >= 256
        and n % 256 == 0
        and k >= 256
        and k % 256 == 0
        and (m // 128) * (n // 256) >= 32
    )


@functools.lru_cache(maxsize=256)
def _make_mixed_scaled(
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    per_token: bool,
    per_channel: bool,
    blocks: int = 32,
    has_bias: bool = False,
):
    return tilelang.compile(
        _mixed_scaled_program(m, n, k, out_dtype, per_token, per_channel, blocks, has_bias),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


@functools.lru_cache(maxsize=256)
def _make_fused(m: int, n: int, k: int, out_dtype: str, cores: int = 36):
    """Compile the fixpipe-dequantizing INT8 product serving ``(m, n, k)``."""
    return _fused_compilation(m, n, k, out_dtype, cores).build()


@functools.lru_cache(maxsize=256)
def _make_gemm(m: int, n: int, k: int):
    """Compile the INT8 product serving ``(m, n, k)``."""
    tile_m, tile_n, tile_k, stages, blocks = _tiles(m, n, k)
    return tilelang.compile(
        _gemm_program(m, n, k, tile_m, tile_n, tile_k, stages, blocks),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


@functools.lru_cache(maxsize=256)
def _make_scale(m: int, n: int, out_dtype: str, has_bias: bool, per_token: bool, per_channel: bool):
    """Compile the scale pass for one output side."""
    return tilelang.compile(
        _scale_program(m, n, out_dtype, has_bias, per_token, per_channel),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


def _requires_partial_tiles(n: int, k: int) -> bool:
    """The original schedules assume complete K panels and N tiles."""
    return k % 128 != 0 or n % 128 != 0 and n % 224 != 0


class AscendGEMMINT8Kernel(Kernel, GEMMINT8W8A8FwdInterface):
    """INT8 NT matmul on the Ascend 950 matrix unit, dequantized by row and column scales.

    The product is exact in INT32 and the epilogue runs in FP32 in the reference's order,
    so the result differs from the reference only by the order of the two scale
    multiplies and the bias add, which can move one result across a single rounding
    boundary of the output dtype.

    ``a`` is ``(M, K)`` and ``b`` is ``(N, K)`` in ``int8``; ``scale_a`` is ``(M, 1)`` or
    ``(1, 1)`` and ``scale_b`` is ``(1, N)`` or ``(1, 1)``.
    """

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: GEMMINT8W8A8Call) -> Optional[str]:
        if call.out_dtype not in (torch.bfloat16, torch.float16):
            return "requires a float16 or bfloat16 output"
        if call.m <= 0 or call.n <= 0 or call.k <= 0:
            return f"requires positive extents, got m={call.m}, n={call.n}, k={call.k}"
        return super().refusal(call)

    @classmethod
    def compilations(cls, tensors, params):
        """Describe the existing runtime paths without constructing tensors or kernels."""
        (m, k), _ = tensors["a"]
        (n, _), _ = tensors["b"]
        per_token = tuple(tensors["a_scale"][0]) == (m, 1)
        per_channel = tuple(tensors["b_scale"][0]) == (1, n)
        has_bias = tensors.get("bias") is not None
        out_dtype = params.get("out_dtype", "bfloat16")
        if out_dtype not in ("bfloat16", "float16") or min(m, n, k) <= 0:
            return ()
        if _requires_partial_tiles(n, k):
            return tuple(
                nt_compilation(
                    m,
                    n,
                    k,
                    out_dtype,
                    per_token,
                    per_channel,
                    out_dtype if has_bias else None,
                    cores,
                )[0]
                for cores in (28, 32, 36)
            )
        if _use_fixpipe(
            m, n, k, out_dtype, per_token=per_token, per_channel=per_channel, has_bias=has_bias
        ):
            original = _fused_compilation(m, n, k, out_dtype)
            if (m, n, k) == _QKV_SHAPE:
                return original, _fused_compilation(m, n, k, out_dtype, 32)
            return (original,)
        # Precompilation has no board context. Include the original route
        # and, when eligible, the tuned single-launch program.
        mixed = _use_mixed_scaled(
            m, n, k, out_dtype, per_token=per_token, per_channel=per_channel, has_bias=has_bias
        )
        if mixed:
            programs = (
                _mixed_scaled_program(m, n, k, out_dtype, per_token, per_channel, 32, False),
            )
        else:
            tile_m, tile_n, tile_k, stages, blocks = _tiles(m, n, k)
            programs = (
                _gemm_program(m, n, k, tile_m, tile_n, tile_k, stages, blocks),
                _scale_program(m, n, out_dtype, has_bias, per_token, per_channel),
            )
        if _decode_columns(m, n, k, per_token, per_channel, has_bias):
            programs += (
                _mixed_scaled_program(m, n, k, out_dtype, per_token, per_channel, 32, has_bias),
            )
        if _tuned_prefill(m, n, k, out_dtype, per_token, per_channel, has_bias):
            if not mixed:
                programs += (
                    _mixed_scaled_program(m, n, k, out_dtype, per_token, per_channel, 32, has_bias),
                )
            programs += (
                _mixed_scaled_program(m, n, k, out_dtype, per_token, per_channel, 36, has_bias),
            )
        return tuple(
            Compilation(p, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False})
            for p in programs
        )

    def __init__(self, call: GEMMINT8W8A8Call):
        device_index = call.device.index
        super().__init__(device_index=device_index)
        name = torch.npu.get_device_name(device_index)
        if "Ascend950" not in name:
            raise RuntimeError(f"These INT8 schedules require Ascend 950, got {name}")
        cubes = get_num_cube_cores(device_id=device_index or 0)
        out_dtype = "bfloat16" if call.out_dtype == torch.bfloat16 else "float16"
        self._nt = None
        if cubes not in (32, 36) or _requires_partial_tiles(call.n, call.k):
            props = torch.npu.get_device_properties(device_index)
            self._nt = make_quantized(
                call.m,
                call.n,
                call.k,
                out_dtype,
                call.per_token,
                call.per_channel,
                out_dtype if call.has_bias else None,
                min(cubes, props.vector_core_num // 2),
            )
            return
        # One launch when a single scalar per operand carries both scales and no bias
        # rides along: the fixpipe can fold that scalar pair, and nothing else.
        self._fused = _use_fixpipe(
            call.m,
            call.n,
            call.k,
            out_dtype,
            per_token=call.per_token,
            per_channel=call.per_channel,
            has_bias=call.has_bias,
        )
        tuned = cubes in (32, 36) and _tuned_prefill(
            call.m, call.n, call.k, out_dtype, call.per_token, call.per_channel, call.has_bias
        )
        decode = (
            cubes == 32
            and _decode_columns(
                call.m, call.n, call.k, call.per_token, call.per_channel, call.has_bias
            )
            is not None
        )
        self._mixed_scaled = (
            tuned
            or decode
            or (
                not self._fused
                and _use_mixed_scaled(
                    call.m,
                    call.n,
                    call.k,
                    out_dtype,
                    per_token=call.per_token,
                    per_channel=call.per_channel,
                    has_bias=call.has_bias,
                )
            )
        )
        if self._fused:
            self._gemm = _make_fused(call.m, call.n, call.k, out_dtype, cubes)
        elif self._mixed_scaled:
            blocks = cubes if tuned else 32
            self._gemm = _make_mixed_scaled(
                call.m,
                call.n,
                call.k,
                out_dtype,
                call.per_token,
                call.per_channel,
                blocks,
                call.has_bias,
            )
        else:
            self._gemm = _make_gemm(call.m, call.n, call.k)
        self._scale = (
            None
            if (self._fused or self._mixed_scaled)
            else _make_scale(
                call.m, call.n, out_dtype, call.has_bias, call.per_token, call.per_channel
            )
        )

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._nt is not None:
            return self._nt(a, b, scale_a, scale_b, bias)
        if self._mixed_scaled and bias is not None:
            return self._gemm(a, b, scale_a, scale_b, bias)
        if self._fused or self._mixed_scaled:
            return self._gemm(a, b, scale_a, scale_b)
        acc = self._gemm(a, b)
        if bias is None:
            return self._scale(acc, scale_a, scale_b)
        return self._scale(acc, scale_a, scale_b, bias)


tileops.backend._registry.register_kernel_type("GEMMINT8W8A8FwdOp", "ascend", AscendGEMMINT8Kernel)
