"""Ascend 950 W4A16 GEMM over the public Marlin-packed unsigned INT4 weight.

Disjoint AIV producers unpack directly into compact NZ tiles while the Cube contracts
the preceding tile. Group metadata stays resident when its complete grid fits UB.
Contractions whose whole K tile fits on chip restore weight order in that launch;
otherwise the cheaper activation operand is permuted once before the fused product.
"""

import functools
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.carver.arch.driver import get_num_cube_cores
from tilelang.layout import make_ascend_compact_nz_layout

import tileops.backend._registry
from tileops._kernels.ascend.gemm import w4a16_resident
from tileops._kernels.gemm import (
    GEMMW4A16Call,
    GEMMW4A16FwdInterface,
    W4A16RepackCall,
    W4A16RepackFwdInterface,
)
from tileops._kernels.kernel_base import Kernel

__all__ = ["AscendGEMMW4A16Kernel", "AscendW4A16RepackKernel"]

_FP16 = "float16"
_NUM_AIV_CORES = 64
_CAST_STAGES = 2
_UB_BUDGET = 176 * 1024

# The 9582 reports 248 KiB per vector core. Reserve 16 KiB for
# alignment and compiler temporaries on the measured schedules only.
_UB_9582 = 232 * 1024
# Measured paired-K schedules. Changing M/N tiling does not change the
# weight layout or require an extra activation permutation.
_FUSED_TILES_9582 = {
    (1, 768, 4096): (16, 128, 256, 3, 32),
    (8, 1280, 5120): (16, 128, 256, 3, 32),
    (8, 1280, 8192): (16, 128, 256, 3, 32),
    (8, 10240, 8192): (16, 128, 256, 2, 32),
    (16, 768, 4096): (16, 128, 256, 3, 32),
    (16, 1280, 5120): (16, 128, 256, 3, 32),
    (16, 1280, 8192): (16, 128, 256, 3, 32),
    (16, 10240, 8192): (16, 128, 256, 2, 32),
    (32, 768, 4096): (16, 128, 256, 3, 32),
    (32, 1280, 5120): (32, 128, 256, 3, 32),
    (32, 1280, 8192): (32, 128, 256, 3, 32),
    (32, 2112, 7168): (32, 96, 256, 3, 32),
    (32, 10240, 8192): (32, 128, 256, 2, 32),
    (40, 768, 4096): (64, 128, 256, 3, 32),
    (64, 1280, 5120): (64, 128, 256, 3, 32),
    (64, 1280, 8192): (64, 128, 256, 3, 32),
    (64, 2112, 7168): (64, 96, 256, 3, 32),
    (64, 10240, 8192): (64, 128, 256, 2, 32),
}
_STAGES_9582 = {
    (128, 4096, 14336): 4,
}


def _permute_index() -> list[int]:
    """The original K position of each unpacked slot in one 128-value group."""
    order = []
    for slot in range(128):
        word, remainder = divmod(slot, 8)
        column, lane = word % 4, word // 4
        pair, half = remainder % 4, remainder // 4
        order.append(32 * column + 8 * pair + 2 * lane + half)
    return order


# Tune producer width and pipeline depth together on the 36-core part.
# Each configuration preserves the paired K=256 weight packing.
_TUNED_36 = {
    (1, 8192, 8192): (16, 128, 256, 4, 36),
    (2, 8192, 8192): (16, 128, 256, 4, 36),
    (8, 8192, 8192): (16, 128, 256, 4, 36),
    (1, 8192, 81920): (16, 128, 256, 4, 36),
    (32, 8192, 8192): (64, 128, 256, 4, 36),
    (1, 4096, 14336): (16, 128, 256, 4, 36),
    (128, 5120, 25600): (128, 160, 256, 3, 36),
    (1, 1024, 8192): (16, 32, 256, 4, 36),
}


def _tiles(m: int, n: int, k: int, cube_cores: int = 32) -> tuple[int, int, int, int, int]:
    """Widest complete column atom that fills the fixed grid within L1/L0C."""
    if min(m, n, k) <= 0 or n % 16 or k % 128:
        raise ValueError("requires positive dimensions, N divisible by 16, and K divisible by 128")
    if cube_cores == 36 and (m, n, k) in _TUNED_36:
        return _TUNED_36[m, n, k]
    blocks = 32
    tile_m = 16 if m <= 16 else 64 if m <= 64 else 128 if m <= 256 else 256
    while tile_m > 16 and -(-m // tile_m) * (n // 16) < blocks:
        tile_m //= 2
    row_tiles = -(-m // tile_m)
    tile_n = 16
    for candidate in range(min(256, n), 15, -16):
        if n % candidate == 0 and row_tiles * (n // candidate) >= blocks:
            tile_n = candidate
            break
    tile_k = 256 if k % 256 == 0 and _tile_k_fits(m, tile_m, tile_n, k, _CAST_STAGES, 256) else 128
    if k >= 512 and k % 256 == 0 and tile_k == 128:
        # The paired nibble layout needs whole 256-value K tiles; narrow the column
        # atom over the same legal candidates the search above used.
        for candidate in range(min(256, n), 15, -16):
            if n % candidate:
                continue
            if _tile_k_fits(m, tile_m, candidate, k, _CAST_STAGES, 256):
                tile_n, tile_k = candidate, 256
                break
    stages = _CAST_STAGES
    if tile_k == 256 and _tile_k_fits(m, tile_m, tile_n, k, stages + 1, tile_k):
        stages += 1
    return tile_m, tile_n, tile_k, stages, blocks


def _producer_rows(tile_n: int) -> tuple[int, int]:
    count = 2 if tile_n % 32 == 0 else 1
    return count, tile_n // count


def _metadata_resident(
    tile_n: int, k: int, stages: int, tile_k: int = 128, budget: int = _UB_BUDGET
) -> bool:
    """Whether the full metadata grid fits beside both staged packed/NZ tiles."""
    _, rows = _producer_rows(tile_n)
    packed_columns = tile_k // 2
    packed_rows = rows + (256 - packed_columns) // packed_columns
    staged = stages * (packed_rows * packed_columns + 2 * (rows + 1) * tile_k)
    return staged + 3 * rows * (k // 128) + 512 <= budget


def _tile_k_fits(m: int, tile_m: int, tile_n: int, k: int, stages: int, tile_k: int) -> bool:
    """Mirror the fused program's capacity checks for one candidate K tile."""
    _, producer_n = _producer_rows(tile_n)
    resident = _metadata_resident(tile_n, k, stages, tile_k)
    packed_columns = tile_k // 2
    packed_rows = producer_n + (256 - packed_columns) // packed_columns
    scale_columns = k // 128 if resident else (2 if tile_k == 256 else 1)
    metadata_versions = 1 if resident else stages
    ub_bytes = stages * (packed_rows * packed_columns + 2 * (producer_n + 1) * tile_k)
    ub_bytes += metadata_versions * 3 * producer_n * scale_columns + 512
    if ub_bytes > _UB_BUDGET:
        return False
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        return False
    return 4 * tile_m * tile_n <= 256 * 1024


def _permute_program(m: int, k: int):
    """Permute the activation by the packed stream's group-local K order."""
    chunk = 4096
    while chunk > 128 and k % chunk:
        chunk //= 2
    chunks = k // chunk

    @T.prim_func
    def main(
        A: T.Tensor((m, k), _FP16), Order: T.Tensor((128,), "uint16"), A2: T.Tensor((m, k), _FP16)
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(_NUM_AIV_CORES) as core:
            order = T.alloc_shared((128,), "uint16")
            T.copy(Order, order)
            for item in T.Persistent([m * chunks], _NUM_AIV_CORES, core, num_stages=_CAST_STAGES):
                row = item // chunks
                col = item % chunks * chunk
                x = T.alloc_shared((chunk,), _FP16)
                out = T.alloc_shared((chunk,), _FP16)
                T.annotate_buffer_versions({x: _CAST_STAGES, out: _CAST_STAGES})
                T.copy(A[row, col : col + chunk], x)
                with T.SimdVF():
                    index = T.simd.vld(order[0], "NORM_B16")
                    for group in T.serial(chunk // 128):
                        value = T.simd.vgather2(x[group * 128], index)
                        T.simd.vsts(out[group * 128], value, dist="NORM_B16")
                T.copy(out, A2[row, col : col + chunk])

    return main


@T.macro
def _dequantize_paired(stream, scale, zero, weight, row, col, part: int, producer_n: int):
    mask_all = T.simd.pset(8, "PAT_ALL")
    mask16 = T.simd.pset(16, "PAT_VL128")
    value = T.simd.vcvt(T.reinterpret(stream, "int8x256"), _FP16, mask_all, part=part)
    offset = T.simd.vcvt(T.simd.vld(zero[row, col], "BRC_B8"), _FP16, mask_all, part=0)
    value = T.simd.vsub(value, offset, mask16)
    factor = T.simd.vld(scale[row, col], "BRC_B16")
    T.simd.vsstb(
        T.simd.vmul(value, factor, mask16),
        weight[row, part * 128],
        (producer_n + 1) << 16,
        mask16,
    )


# One column tile per core. Each weight byte carries two adjacent groups.
_SECTION_TILES = {
    (1, 1024, 8192),
    (1, 4096, 14336),
    (1, 7168, 20480),
    (1, 8192, 8192),
    (1, 8192, 16384),
    (1, 8192, 81920),
    (2, 8192, 8192),
    (8, 8192, 8192),
    (32, 8192, 8192),
    (128, 5120, 25600),
}


_COLUMN_PAIR = (128, 8192, 8192)


def _first_column_tile(block):
    # Interleave four groups of eight cores. Each core also owns the
    # corresponding tile in the second half of its 16-tile group.
    core = block * 9 % 32
    return core // 8 * 16 + core % 8


def _paired_columns():
    """Feed two 128-column output tiles from a single L0A load per K slice."""
    m, n, k = _COLUMN_PAIR
    stages, ub_stages = 4, 2
    step = 64
    gap = 8
    bn = n // 64
    vn = bn // 2
    bk = 128
    steps = k // bk
    assert 2 * m * step * 2 <= 65536 and 2 * bn * 128 * 2 <= 65536
    assert n == bn * 64 and bn % 32 == 0 and k % 256 == 0
    assert ((m + 2 * bn) * stages) * bk * 2 <= 524288
    assert 2 * (3 * (vn + 1) * bk * ub_stages + 3 * vn * steps) <= 220 * 1024

    @T.prim_func
    def main(
        A: T.Tensor((m, k), "float16"),
        W: T.Tensor((n, k // 2), "uint8"),
        S: T.Tensor((n, k // 128), "float16"),
        Z: T.Tensor((n, k // 128), "uint8"),
        D: T.Tensor((m, n), "float16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (bx, sid):
            a = T.alloc_l1((m, bk), "float16")
            b = [T.alloc_l1((bn, bk), "float16") for _ in range(2)]
            # The unit flag for each output tile belongs to its own
            # 128 KiB bank. Only the first 128 rows of each bank are live.
            acc = T.alloc_l0c((2, 256, 128), "float32")
            packed = [T.alloc_shared((vn + 1, bk), "uint8") for _ in range(2)]
            scale = [T.alloc_shared((vn, steps), "float16") for _ in range(2)]
            zero = [T.alloc_shared((vn, steps), "uint8") for _ in range(2)]
            w = [T.alloc_shared((vn + 1, bk), "float16") for _ in range(2)]
            left = T.alloc_l0a((m, step), "float16")
            right = [T.alloc_l0b((bn, step), "float16") for _ in range(2)]
            versions = {a: stages, acc: 1, left: 2, right[0]: 2, right[1]: 2}
            for j in (0, 1):
                T.annotate_layout({w[j]: make_ascend_compact_nz_layout(w[j])})
                versions[b[j]] = stages
                versions[packed[j]] = ub_stages
                versions[scale[j]] = 1
                versions[zero[j]] = 1
                versions[w[j]] = ub_stages
            T.annotate_buffer_versions(versions)
            col = _first_column_tile(bx) * bn
            for j in (0, 1):
                start = col + sid * vn + j * bn * gap
                T.copy(S[start : start + vn, :], scale[j])
                T.copy(Z[start : start + vn, :], zero[j])
            for z in T.Pipelined(steps, num_stages=stages):
                lo = z * bk
                # Consecutive K groups occupy opposite nibbles of one
                # packed tile. Apply each group's scale and zero point.
                offset = z // 2 * bk
                T.copy(A[:, lo : lo + bk], a, l2_cache_ctrl="NORMAL_FV")
                for j in (0, 1):
                    start = col + sid * vn + j * bn * gap
                    T.copy(
                        W[start : start + vn, offset : offset + bk],
                        packed[j][:vn, :],
                        l2_cache_ctrl="NORMAL_FV",
                    )
                    with T.SimdVF():
                        all8 = T.simd.pset(8, "PAT_ALL")
                        all16 = T.simd.pset(16, "PAT_ALL")
                        fifteen = T.simd.vdup(T.uint8(15), "uint8")
                        for r in T.serial(vn):
                            x = T.simd.vld(packed[j][r, 0], "UNPK_B8")
                            nibble = T.simd.vand(
                                T.simd.vshrs(x, T.cast((z % 2) * 4, "uint8"), all8), fifteen, all8
                            )
                            q = T.simd.vcvt(nibble, "float16", all8, part=0)
                            zp = T.simd.vcvt(
                                T.simd.vld(zero[j][r, z], "BRC_B8"), "float16", all8, part=0
                            )
                            sf = T.simd.vld(scale[j][r, z], "BRC_B16")
                            value = T.simd.vmul(T.simd.vsub(q, zp, all16), sf, all16)
                            T.simd.vsstb(value, w[j][r, 0], (vn + 1) << 16, all16)
                    T.copy(w[j][:vn, :], b[j][sid * vn : (sid + 1) * vn, :])
                for sub in T.serial(bk // step):
                    begin = sub * step
                    flag = T.Select(z == steps - 1 and sub == bk // step - 1, 3, 2)
                    # Keep the left operand live while the two B panels
                    # feed their respective accumulator banks.
                    T.copy(a[:, begin : begin + step], left)
                    for j in (0, 1):
                        T.copy(b[j][:, begin : begin + step], right[j])
                        T.gemm(
                            left,
                            right[j],
                            acc[j, :m, :bn],
                            transpose_B=True,
                            clear_accum=z == 0 and sub == 0,
                            unit_flag_ctrl=flag,
                        )
            for j in (1, 0):
                T.copy(
                    acc[j, :m, :bn],
                    D[:, col + j * bn * gap : col + j * bn * gap + bn],
                    unit_flag_ctrl=3,
                    l2_cache_ctrl="NORMAL_FV",
                )

    return main


# L1 K256 slots, then independent L0A and L0B K64 slots.
_PAIRED_K = {(128, 4096, 14336): (4, 2), (128, 5120, 25600): (3, 3)}


_JOINT_K_UNPACK = (128, 5120, 25600)


def _paired_k_product(m: int, n: int, k: int):
    """Read one activation slice and both packed K128 groups per K256 step.

    The two NZ panels occupy disjoint L1 storage. Each stream has a
    separate scale and zero point. Four K64 products update the same
    FP32 accumulator in increasing K order before the next step.
    """
    depth, local_depth = _PAIRED_K[m, n, k]
    joint = (m, n, k) == _JOINT_K_UNPACK
    bn = n // 32
    perm = 13
    vn = bn // 2
    assert (m + bn) * 256 * 2 * depth <= 524288
    assert max(m, bn) * 64 * local_depth * 2 <= 65536
    assert 3 * vn * (k // 128) + (vn + 1) * 128 * 5 * depth <= 224 * 1024

    @T.prim_func
    def main(
        A: T.Tensor((m, k), "float16"),
        W: T.Tensor((n, k // 2), "uint8"),
        S: T.Tensor((n, k // 128), "float16"),
        Z: T.Tensor((n, k // 128), "uint8"),
        D: T.Tensor((m, n), "float16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (bx, sid):
            a = T.alloc_l1((m, 256), "float16")
            b = [T.alloc_l1((bn, 128), "float16") for _ in range(2)]
            acc = T.alloc_l0c((m, bn), "float32")
            al = T.alloc_l0a((m, 64), "float16")
            bl = T.alloc_l0b((bn, 64), "float16")
            packed = T.alloc_shared((vn + 1, 128), "uint8")
            scale = T.alloc_shared((vn, k // 128), "float16")
            zero = T.alloc_shared((vn, k // 128), "uint8")
            w = [T.alloc_shared((vn + 1, 128), "float16") for _ in range(2)]
            T.annotate_layout(
                {
                    w[0]: make_ascend_compact_nz_layout(w[0]),
                    w[1]: make_ascend_compact_nz_layout(w[1]),
                }
            )
            T.annotate_buffer_versions(
                {
                    a: depth,
                    b[0]: depth,
                    b[1]: depth,
                    packed: depth,
                    w[0]: depth,
                    w[1]: depth,
                    scale: 1,
                    zero: 1,
                    al: local_depth,
                    bl: local_depth,
                    acc: 1,
                }
            )
            col = bx * perm % 32 * bn
            start = col + sid * vn
            T.copy(S[start : start + vn, :], scale)
            T.copy(Z[start : start + vn, :], zero)
            for z in T.Pipelined(k // 256, num_stages=depth):
                T.copy(A[:, z * 256 : (z + 1) * 256], a, l2_cache_ctrl="NORMAL_LV")
                T.copy(
                    W[start : start + vn, z * 128 : (z + 1) * 128],
                    packed[:vn, :],
                    l2_cache_ctrl="NOTALLOC_KEEP",
                )
                if joint:
                    # The two K128 panels are consumed together. Reuse the
                    # packed weight load and take one byte per group from
                    # the same 16-bit zero-point broadcast.
                    words = T.view(zero, (vn, k // 256), dtype="uint16")
                    with T.SimdVF():
                        all8 = T.simd.pset(8)
                        all16 = T.simd.pset(16)
                        fifteen = T.simd.vdup(T.uint8(15), "uint8")
                        for row in T.serial(vn):
                            x = T.simd.vld(packed[row, 0], "UNPK_B8")
                            pair_zero = T.simd.vld(words[row, z], "BRC_B16")
                            for part in (0, 1):
                                raw = (
                                    T.simd.vand(x, fifteen, all8)
                                    if part == 0
                                    else T.simd.vshrs(x, 4, all8)
                                )
                                off = T.simd.vcvt(
                                    T.reinterpret(pair_zero, "uint8x256"),
                                    "float16",
                                    all8,
                                    part=part,
                                )
                                delta = T.simd.vsub(
                                    T.simd.vcvt(raw, "float16", all8, part=0), off, all16
                                )
                                sf = T.simd.vld(scale[row, z * 2 + part], "BRC_B16")
                                T.simd.vsstb(
                                    T.simd.vmul(delta, sf, all16),
                                    w[part][row, 0],
                                    (vn + 1) << 16,
                                    all16,
                                )
                for part in (0, 1):
                    if not joint:
                        with T.SimdVF():
                            all8 = T.simd.pset(8)
                            all16 = T.simd.pset(16)
                            fifteen = T.simd.vdup(T.uint8(15), "uint8")
                            for row in T.serial(vn):
                                x = T.simd.vld(packed[row, 0], "UNPK_B8")
                                raw = (
                                    T.simd.vand(x, fifteen, all8)
                                    if part == 0
                                    else T.simd.vshrs(x, 4, all8)
                                )
                                zp = T.simd.vld(zero[row, z * 2 + part], "BRC_B8")
                                delta = T.simd.vsub(
                                    T.simd.vcvt(raw, "float16", all8, part=0),
                                    T.simd.vcvt(zp, "float16", all8, part=0),
                                    all16,
                                )
                                sf = T.simd.vld(scale[row, z * 2 + part], "BRC_B16")
                                T.simd.vsstb(
                                    T.simd.vmul(delta, sf, all16),
                                    w[part][row, 0],
                                    (vn + 1) << 16,
                                    all16,
                                )
                    T.copy(w[part][:vn, :], b[part][sid * vn : (sid + 1) * vn, :])
                    for j in T.serial(2):
                        T.copy(a[:, part * 128 + j * 64 : part * 128 + (j + 1) * 64], al)
                        T.copy(b[part][:, j * 64 : (j + 1) * 64], bl)
                        T.gemm(
                            al,
                            bl,
                            acc,
                            transpose_B=True,
                            clear_accum=(z == 0 and j == 0) if part == 0 else False,
                        )
            T.copy(acc, D[:, col : col + bn], l2_cache_ctrl="NOTALLOC_CI")

    return main


def _section_schedule(m: int, k: int):
    """Return K step, scale columns, L1 depth and UB depth."""
    if m == 128:
        return 128, k // 128, 5, 3
    if (m, k) == (1, 14336):
        return 256, 112, 3, 2
    return 256, 64 if k % 8192 == 0 else 32, 3, 2


# Read two consecutive pairs of K128 groups per packed weight DMA.
_WIDE_WEIGHT_READS = {
    (1, 8192, 8192),
    (2, 8192, 8192),
    (8, 8192, 8192),
    (1, 8192, 16384),
    (1, 7168, 20480),
    (1, 8192, 81920),
}


@T.macro
def _unpack_section(packed, scale, zero, w, z, packed_col, vn: int, bk: int, full: bool):
    # Paired packing stores one group per nibble. UNPK_B8
    # puts each source byte in an even lane, so both groups
    # can be converted directly from the same lane positions.
    with T.SimdVF():
        all8 = T.simd.pset(8, "PAT_ALL")
        all16 = T.simd.pset(16, "PAT_ALL")
        fifteen = T.simd.vdup(T.uint8(15), "uint8")
        for row in T.serial(vn):
            x = T.simd.vld(packed[row, packed_col], "UNPK_B8")
            if full:
                shift = T.cast((z % 2) * 4, "uint8")
                nibble = T.simd.vand(T.simd.vshrs(x, shift, all8), fifteen, all8)
            else:
                low = T.simd.vand(x, fifteen, all8)
                high = T.simd.vshrs(x, 4, all8)
            for part in (0,) if full else (0, 1):
                v = nibble if full else (low if part == 0 else high)
                group = z * (bk // 128) + part
                zp = T.simd.vld(zero[row, group], "BRC_B8")
                q = T.simd.vcvt(v, "float16", all8, part=0)
                offset = T.simd.vcvt(zp, "float16", all8, part=0)
                delta = T.simd.vsub(q, offset, all16)
                sf = T.simd.vld(scale[row, group], "BRC_B16")
                value = T.simd.vmul(delta, sf, all16)
                T.simd.vsstb(value, w[row, part * 128], (vn + 1) << 16, all16)


_ZERO_WORDS = {
    (1, 8192, 8192),
    (2, 8192, 8192),
    (8, 8192, 8192),
    (1, 8192, 16384),
    (1, 7168, 20480),
    (1, 8192, 81920),
}
# Each buffered window supplies 32 groups of scales and zero points.
# The packed and decoded weights alternate independently of these slots.
_PREFETCH_META = {(1, 8192, 16384): 3, (1, 8192, 81920): 2}
_FULL_META = {(1, 7168, 20480)}


@T.macro
def _unpack_zero_pairs(packed, scale, zero, w, z, packed_col, vn: int, span: int, packets: int = 1):
    # A single 16-bit broadcast provides zero points for both K128 groups.
    # Select the even and odd bytes before FP16 subtraction.
    words = T.view(zero, (vn, span // 2), dtype="uint16")
    with T.SimdVF():
        all8 = T.simd.pset(8)
        all16 = T.simd.pset(16)
        fifteen = T.simd.vdup(T.uint8(15), "uint8")
        for row in T.serial(vn):
            for j in tuple(range(packets)):
                x = T.simd.vld(packed[row, packed_col + j * 128], "UNPK_B8")
                zp = T.simd.vld(words[row, z * packets + j], "BRC_B16")
                for part in (0, 1):
                    nib = T.simd.vand(x, fifteen, all8) if part == 0 else T.simd.vshrs(x, 4, all8)
                    qf = T.simd.vcvt(nib, "float16", all8, part=0)
                    off = T.simd.vcvt(T.reinterpret(zp, "uint8x256"), "float16", all8, part=part)
                    delta = T.simd.vsub(qf, off, all16)
                    sf = T.simd.vld(scale[row, 2 * (z * packets + j) + part], "BRC_B16")
                    value = T.simd.vmul(delta, sf, all16)
                    T.simd.vsstb(value, w[row, (2 * j + part) * 128], (vn + 1) << 16, all16)


_W4_K512_DEPTH = {(1, 4096, 14336): 3, (1, 1024, 8192): 2}


def _decode_sections(m: int, n: int, k: int):
    """Use one or both nibbles of a paired transfer at each Cube step."""
    bm = -(-m // 16) * 16
    bn = n // 32
    bk, slab, stages, ub_stages = _section_schedule(m, k)
    use_k512 = (m, n, k) in _W4_K512_DEPTH
    if use_k512:
        bk, slab, stages = 512, k // 128, _W4_K512_DEPTH[m, n, k]
    ahead = (m, n, k) in _PREFETCH_META
    levels = _PREFETCH_META.get((m, n, k), 1)
    if ahead:
        slab = 32
        assert (m, n, k) in _WIDE_WEIGHT_READS and levels <= k // (128 * slab)
    if (m, n, k) in _FULL_META:
        slab = k // 128 if n == 7168 else 128
    full = m == 128
    wide = (m, n, k) in _WIDE_WEIGHT_READS
    packed_cols = 256 if wide or use_k512 else 128
    if wide:
        assert m in (1, 2, 8) and bk == 256 and slab % 4 == 0 and ub_stages == 2
    assert n == 32 * bn and k % (128 * slab) == 0
    assert (bm + bn) * bk * 2 * stages <= 524288
    vn = bn // 2
    # Check the measured 9582 schedule independently of the portable fallback.
    usage = (vn + 1) * (packed_cols + 2 * bk) * ub_stages + 3 * slab * vn * levels
    assert usage + 512 <= (244 if ahead or (m, n, k) in _FULL_META else 224) * 1024

    @T.prim_func
    def main(
        A: T.Tensor((m, k), "float16"),
        W: T.Tensor((n, k // 2), "uint8"),
        S: T.Tensor((n, k // 128), "float16"),
        Z: T.Tensor((n, k // 128), "uint8"),
        D: T.Tensor((m, n), "float16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (bx, sid):
            a = T.alloc_l1((bm, bk), "float16")
            b = T.alloc_l1((bn, bk), "float16")
            acc = T.alloc_l0c((bm, bn), "float32")
            packed = T.alloc_shared((vn + 1, packed_cols), "uint8")
            scale = T.alloc_shared((vn, slab), "float16")
            zero = T.alloc_shared((vn, slab), "uint8")
            w = T.alloc_shared((vn + 1, bk), "float16")
            T.annotate_layout({w: make_ascend_compact_nz_layout(w)})
            versions = {
                a: stages,
                b: stages,
                w: ub_stages,
                packed: ub_stages,
                scale: levels,
                zero: levels,
                acc: 1,
            }
            if full:
                # Pipeline two 64-wide inner steps independently of the
                # activation and weight transfers from global memory.
                al = T.alloc_l0a((bm, 64), "float16")
                bl = T.alloc_l0b((bn, 64), "float16")
                versions[al] = 2
                versions[bl] = 2
            T.annotate_buffer_versions(versions)
            for t in T.Persistent([n // bn], 32, bx):
                col = (t * 13 % 32 if full else t) * bn
                start = col + sid * vn
                # Keep one accumulator across all sections. The scale column
                # index restarts at zero only inside the private UB tile.
                for section in (
                    T.Pipelined(k // (128 * slab), num_stages=levels)
                    if ahead
                    else T.serial(k // (128 * slab))
                ):
                    first = section * slab
                    T.copy(S[start : start + vn, first : first + slab], scale)
                    T.copy(Z[start : start + vn, first : first + slab], zero)
                    if use_k512:
                        for z in T.Pipelined(slab // 4, num_stages=stages):
                            T.copy(A[:, z * bk : (z + 1) * bk], a[:m, :])
                            T.copy(
                                W[start : start + vn, z * 256 : (z + 1) * 256],
                                packed[:vn, :],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            _unpack_zero_pairs(packed, scale, zero, w, z, 0, vn, slab, 2)
                            T.copy(w[:vn, :], b[sid * vn : (sid + 1) * vn, :])
                            T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0)
                    elif wide:
                        # Keep the raw bytes until both halves have reached
                        # the vector pipe. L1 still rotates at each K256.
                        for chunk in T.Pipelined(slab // 4, num_stages=ub_stages):
                            offset = first * 64 + chunk * 256
                            T.copy(
                                W[start : start + vn, offset : offset + 256],
                                packed[:vn, :],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            for pair_id in T.Pipelined(2, num_stages=stages):
                                z = chunk * 2 + pair_id
                                lo = first * 128 + z * bk
                                T.copy(A[:, lo : lo + bk], a[:m, :])
                                if (m, n, k) in _ZERO_WORDS:
                                    _unpack_zero_pairs(
                                        packed, scale, zero, w, z, pair_id * 128, vn, slab
                                    )
                                else:
                                    _unpack_section(
                                        packed, scale, zero, w, z, pair_id * 128, vn, bk, full
                                    )
                                T.copy(w[:vn, :], b[sid * vn : (sid + 1) * vn, :])
                                T.gemm(a, b, acc, transpose_B=True, clear_accum=lo == 0)
                    else:
                        for z in T.Pipelined(slab * 128 // bk, num_stages=stages):
                            lo = first * 128 + z * bk
                            T.copy(
                                A[:, lo : lo + bk],
                                a[:m, :],
                                l2_cache_ctrl="NORMAL_LV" if full else None,
                            )
                            # A full 128-row tile consumes the low and high nibbles
                            # on successive iterations. Keep the paired bytes in L2
                            # for the second read and start Cube work one group earlier.
                            offset = lo // 256 * 128
                            T.copy(
                                W[start : start + vn, offset : offset + 128],
                                packed[:vn, :],
                                l2_cache_ctrl="NORMAL_LV" if full else "NOTALLOC_KEEP",
                            )
                            _unpack_section(packed, scale, zero, w, z, 0, vn, bk, full)
                            T.copy(w[:vn, :], b[sid * vn : (sid + 1) * vn, :])
                            if full:
                                for p in T.serial(bk // 64):
                                    T.copy(a[:, p * 64 : (p + 1) * 64], al)
                                    T.copy(b[:, p * 64 : (p + 1) * 64], bl)
                                    T.gemm(
                                        al,
                                        bl,
                                        acc,
                                        transpose_B=True,
                                        clear_accum=lo == 0 and p == 0,
                                        unit_flag_ctrl=T.Select(
                                            lo == k - bk and p == bk // 64 - 1, 3, 2
                                        ),
                                    )
                            else:
                                T.gemm(a, b, acc, transpose_B=True, clear_accum=lo == 0)
                # Clip the destination only, preserving the physical source pitch.
                T.copy(
                    acc,
                    D[:m, col : col + bn],
                    unit_flag_ctrl=3 if full else None,
                    l2_cache_ctrl="NOTALLOC_CI" if full else None,
                )

    return main


def _fused_program(m, n, k, tile_m, tile_n, tile_k, stages, blocks, budget=_UB_BUDGET):
    """Two-stage weight producer/Cube consumer, including persistent M/N tiles."""
    if min(m, n, k, tile_m, tile_n, stages, blocks) <= 0:
        raise ValueError("dimensions, tiles, stages and blocks must be positive")
    if tile_k not in (128, 256) or k % tile_k or n % tile_n or tile_n % 16:
        raise ValueError("requires whole 128-value quantization groups and 16-row NZ atoms")
    producer_count, producer_n = _producer_rows(tile_n)
    resident_metadata = _metadata_resident(tile_n, k, stages, tile_k, budget)
    packed_columns = tile_k // 2
    packed_rows = producer_n + (256 - packed_columns) // packed_columns
    scale_columns = k // 128 if resident_metadata else (2 if tile_k == 256 else 1)
    metadata_versions = 1 if resident_metadata else stages
    ub_bytes = stages * (packed_rows * packed_columns + 2 * (producer_n + 1) * tile_k)
    ub_bytes += metadata_versions * 3 * producer_n * scale_columns + 512
    if ub_bytes > budget:
        raise ValueError("versioned packed/NZ operands and metadata exceed UB capacity")
    if 2 * (tile_m + tile_n) * tile_k * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")
    mad_k = 64
    if 4 * max(tile_m, tile_n) * mad_k > 64 * 1024:
        raise ValueError("two L0 operand versions exceed the 64 KiB capacity")

    paired = k >= 512 and tile_k == 256

    @T.macro
    def dequantize(stream, scale, zero, weight, row, col, part: int):
        mask16 = T.simd.pset(16, "PAT_VL128")
        q = T.simd.vunpack(stream, part=part)
        z = T.simd.vunpack(T.simd.vld(zero[row, col], "BRC_B8"), part=0)
        centered = T.simd.vsub(q, z, mask16)
        signed = T.reinterpret(centered, "int16x128")
        factor = T.simd.vld(scale[row, col], "BRC_B16")
        value = T.simd.vmul(T.simd.vcvt(signed, _FP16, mask16), factor, mask16)
        T.simd.vsstb(value, weight[row, part * 128], (producer_n + 1) << 16, mask16)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), _FP16),
        P: T.Tensor((n, k // 2), "uint8"),
        S: T.Tensor((n, k // 128), _FP16),
        Z: T.Tensor((n, k // 128), "uint8"),
        D: T.Tensor((m, n), _FP16),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks) as (bx, sid):
            a_l1 = T.alloc_l1((tile_m, tile_k), _FP16)
            b_l1 = T.alloc_l1((tile_n, tile_k), _FP16)
            a_l0 = T.alloc_l0a((tile_m, mad_k), _FP16)
            b_l0 = T.alloc_l0b((tile_n, mad_k), _FP16)
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            # NORM_B8 reads 256 bytes even when only the first group lanes are used.
            packed = T.alloc_shared((packed_rows, packed_columns), "uint8")
            scale = T.alloc_shared((producer_n, scale_columns), _FP16)
            zero = T.alloc_shared((producer_n, scale_columns), "uint8")
            # The pinned release's compact-NZ copy requires one trailing gap row.
            weight = T.alloc_shared((producer_n + 1, tile_k), _FP16)
            T.annotate_layout({weight: make_ascend_compact_nz_layout(weight)})
            versions = {
                a_l1: stages,
                b_l1: stages,
                a_l0: 2,
                b_l0: 2,
                packed: stages,
                weight: stages,
                scale: metadata_versions,
                zero: metadata_versions,
            }
            T.annotate_buffer_versions(versions)
            scheduler = T.AscendTileScheduler(
                block_m=tile_m, block_n=tile_n, num_cores=blocks, shape_m=m, shape_n=n
            )
            scheduler.init(bx)
            while scheduler.valid():
                first_m, first_n, rows, cols = scheduler.tile()
                producer = first_n + sid * producer_n
                if resident_metadata and sid < producer_count:
                    T.copy(S[producer : producer + producer_n, :], scale)
                    T.copy(Z[producer : producer + producer_n, :], zero)
                for ki in T.Pipelined(k // tile_k, num_stages=stages):
                    start = ki * tile_k
                    T.copy(A[first_m : first_m + rows, start : start + tile_k], a_l1[:rows, :])
                    if sid < producer_count:
                        T.copy(
                            P[producer : producer + producer_n, start // 2 : (start + tile_k) // 2],
                            packed[:producer_n, :],
                        )
                        if not resident_metadata and tile_k == 256:
                            T.copy(S[producer : producer + producer_n, 2 * ki : 2 * ki + 2], scale)
                            T.copy(Z[producer : producer + producer_n, 2 * ki : 2 * ki + 2], zero)
                        elif not resident_metadata:
                            T.copy(S[producer : producer + producer_n, ki : ki + 1], scale)
                            T.copy(Z[producer : producer + producer_n, ki : ki + 1], zero)
                        with T.SimdVF():
                            mask8 = T.simd.pset(8, "PAT_VL128" if tile_k == 256 else "PAT_VL64")
                            fifteen = T.simd.vdup(T.uint8(15), "uint8")
                            for row in T.serial(producer_n):
                                col = ki * (tile_k // 128) if resident_metadata else 0
                                raw = T.simd.vld(packed[row, 0], "NORM_B8")
                                low = T.simd.vand(raw, fifteen, mask8)
                                high = T.simd.vshrs(raw, 4, mask8)
                                stream, _ = T.simd.vintlv(
                                    T.reinterpret(low, "uint8x256"),
                                    T.reinterpret(high, "uint8x256"),
                                )
                                if paired:
                                    _dequantize_paired(
                                        stream, scale, zero, weight, row, col, 0, producer_n
                                    )
                                    _dequantize_paired(
                                        stream, scale, zero, weight, row, col + 1, 1, producer_n
                                    )
                                else:
                                    dequantize(stream, scale, zero, weight, row, col, 0)
                                    if tile_k == 256:
                                        dequantize(stream, scale, zero, weight, row, col + 1, 1)
                        T.copy(
                            weight[:producer_n, :],
                            b_l1[sid * producer_n : (sid + 1) * producer_n, :],
                        )
                    for part in T.serial(tile_k // mad_k):
                        T.copy(a_l1[:rows, part * mad_k : (part + 1) * mad_k], a_l0[:rows, :])
                        T.copy(b_l1[:cols, part * mad_k : (part + 1) * mad_k], b_l0[:cols, :])
                        T.gemm(
                            a_l0[:rows, :],
                            b_l0[:cols, :],
                            acc[:rows, :cols],
                            transpose_B=True,
                            clear_accum=ki == 0 and part == 0,
                        )
                T.copy(acc[:rows, :cols], D[first_m : first_m + rows, first_n : first_n + cols])
                scheduler.next_block()

    return main


@functools.lru_cache(maxsize=256)
def _make_repack(n: int, packed_k: int):
    """Public row-major INT4 input to the paired order the GEMM reads."""
    if min(n, packed_k) <= 0 or packed_k % 64:
        raise ValueError("repack requires positive rows and whole 128-value K groups")
    chunk = max(c for c in range(64, min(4096, packed_k) + 1, 64) if packed_k % c == 0)
    chunks = packed_k // chunk

    @T.prim_func
    def main(W: T.Tensor((n, packed_k), "uint8"), P: T.Tensor((n, packed_k), "uint8")):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(_NUM_AIV_CORES) as core:
            for item in T.Persistent([n * chunks], _NUM_AIV_CORES, core, num_stages=_CAST_STAGES):
                row = item // chunks
                col = item % chunks * chunk
                source = T.alloc_shared((chunk,), "uint8")
                output = T.alloc_shared((chunk,), "uint8")
                T.annotate_buffer_versions({source: _CAST_STAGES, output: _CAST_STAGES})
                T.copy(W[row, col : col + chunk], source)
                with T.SimtVF(threads=256):
                    for j in T.Parallel(chunk):
                        slot = 2 * (j % 64)
                        word = slot // 8
                        remainder = slot % 8
                        origin = (
                            32 * (word % 4) + 8 * (remainder % 4) + 2 * (word // 4) + remainder // 4
                        )
                        group = j // 64 * 64
                        shift = 4 * (origin % 2)
                        lo = (source[group + origin // 2] >> shift) & 15
                        hi = (source[group + (origin + 8) // 2] >> shift) & 15
                        output[j] = lo | (hi << 4)
                T.copy(output, P[row, col : col + chunk])

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=256)
def _make_permute(m: int, k: int):
    return tilelang.compile(
        _permute_program(m, k),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


@functools.lru_cache(maxsize=256)
def _make_fused(m: int, n: int, k: int, cube_cores: int = 32, *, is_9582: bool = False):
    bm, bn, bk, stages, blocks = _tiles(m, n, k, cube_cores)
    tuned = is_9582 and cube_cores == 32
    if tuned and (m, n, k) == _COLUMN_PAIR:
        program = _paired_columns()
    elif tuned and (m, n, k) in _PAIRED_K:
        program = _paired_k_product(m, n, k)
    elif tuned and (m, n, k) in _SECTION_TILES:
        program = _decode_sections(m, n, k)
    else:
        budget = _UB_BUDGET
        if tuned and (m, n, k) in _FUSED_TILES_9582:
            bm, bn, bk, stages, blocks = _FUSED_TILES_9582[m, n, k]
        if tuned and (m, n, k) in _STAGES_9582:
            stages = _STAGES_9582[m, n, k]
            budget = _UB_9582
        program = _fused_program(m, n, k, bm, bn, bk, stages, blocks, budget)
    return tilelang.compile(
        program,
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


@functools.lru_cache(maxsize=256)
def _make_resident(m: int, n: int, k: int, tile_m: int, tile_n: int, blocks: int):
    return w4a16_resident.compile_kernel(m, n, k, tile_m, tile_n, blocks)


class AscendGEMMW4A16Kernel(Kernel, GEMMW4A16FwdInterface):
    """Public prepacked W4A16 contract, with resource-derived on-chip schedules."""

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: GEMMW4A16Call) -> Optional[str]:
        if call.group_size != 128:
            return f"requires a weight group of 128, got {call.group_size}"
        if call.dtype != torch.float16:
            return "requires float16 operands"
        if min(call.m, call.n, call.k) <= 0 or call.k % 128 or call.n % 16:
            return f"requires positive dimensions, K divisible by 128 and N divisible by 16, got m={call.m}, n={call.n}, k={call.k}"
        return super().refusal(call)

    def __init__(self, call: GEMMW4A16Call):
        device_index = call.device.index
        super().__init__(device_index=device_index)
        name = torch.npu.get_device_name(device_index)
        if "Ascend950" not in name:
            raise RuntimeError(f"These W4A16 schedules require Ascend 950, got {name}")
        cube_cores = get_num_cube_cores(device_id=device_index or 0)
        if cube_cores < 32:
            raise RuntimeError("These W4A16 schedules require at least 32 Cube cores")
        tile_m, tile_n, tile_k, _, blocks = _tiles(call.m, call.n, call.k, cube_cores)
        self._resident = w4a16_resident.fits(call.m, call.n, call.k, tile_m, tile_n) and not (
            call.k >= 512 and tile_k == 256
        )
        order = _permute_index()
        if self._resident:
            inverse = [0] * 128
            for slot, index in enumerate(order):
                inverse[index] = slot
            order = inverse
            self._gemm = _make_resident(call.m, call.n, call.k, tile_m, tile_n, blocks)
        else:
            if call.k >= 512 and tile_k == 256:
                self._permute = None
            else:
                self._permute = _make_permute(call.m, call.k)
            self._gemm = _make_fused(
                call.m, call.n, call.k, cube_cores, is_9582=name == "Ascend950DT_9582"
            )
        self._order = torch.tensor(order, dtype=torch.uint16, device=call.device)

    def forward(self, activation, packed_weight, weight_scale, weight_zero) -> torch.Tensor:
        if self._resident:
            return self._gemm(activation, packed_weight, weight_scale, weight_zero, self._order)
        if self._permute is not None:
            activation = self._permute(activation, self._order)
        return self._gemm(activation, packed_weight, weight_scale, weight_zero)


class AscendW4A16RepackKernel(Kernel, W4A16RepackFwdInterface):
    """The public one-time weight conversion paired with this backend's GEMM."""

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: W4A16RepackCall) -> Optional[str]:
        if min(call.n, call.packed_k) <= 0 or call.packed_k % 64:
            return "requires positive rows and whole 128-value K groups"
        return super().refusal(call)

    def __init__(self, call: W4A16RepackCall):
        super().__init__(device_index=call.device.index)
        self._paired = call.packed_k >= 256 and call.packed_k % 128 == 0
        if not self._paired:
            self._repack = _make_repack(call.n, call.packed_k)

    def forward(self, packed_weight: torch.Tensor) -> torch.Tensor:
        if not self._paired:
            return self._repack(packed_weight)
        n, packed_k = packed_weight.shape
        values = torch.empty(n, 2 * packed_k, dtype=torch.uint8, device=packed_weight.device)
        values[:, 0::2] = packed_weight & 0xF
        values[:, 1::2] = packed_weight >> 4
        grouped = values.view(n, packed_k // 128, 2, 128)
        return (grouped[:, :, 0, :] | (grouped[:, :, 1, :] << 4)).reshape(n, packed_k).contiguous()


tileops.backend._registry.register_kernel_type("GEMMW4A16FwdOp", "ascend", AscendGEMMW4A16Kernel)
tileops.backend._registry.register_kernel_type(
    "GEMMW4A16FwdOp", "ascend_repack", AscendW4A16RepackKernel
)
