"""Decode packed INT4 weights into FP8 in the vector cores feeding each Cube.

The two AIVs each own half of a column tile. They reuse the scale matrix
over K and scatter directly into a compact NZ buffer, avoiding a temporary
FP8 matrix in GM. Wider token batches can also use the same decoder for
the standalone weight conversion.
"""

import functools
from typing import NamedTuple

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.language import reshape

_FP8 = "float8_e4m3fn"

# N tile, K tile and maximum L1/UB pipeline depth.
_TILES = {
    (7168, 18432): (224, 256, 2),
    (7168, 2304): (224, 256, 3),
    (18432, 7168): (128, 512, 3),
    (2304, 7168): (64, 512, 4),
    (3584, 8192): (112, 256, 4),
    (8192, 3584): (128, 512, 3),
}


# 96, 224 and 64 column tiles respectively, all complete waves on
# the 32-core chip. The K=28672 scale grid consumes 42 KiB per AIV.
_TILES_32 = {
    (18432, 7168): (192, 256, 4),
    (28672, 8192): (128, 512, 4),
    (8192, 28672): (128, 512, 4),
}


# Ordered by column reuse. For a larger M, reduce N until one entire
# FP32 output rectangle fits in L0C. Keep only the unpack buffers in UB
# and apply activation/channel scales in the existing vector epilogue.
_MEDIUM_32 = {
    # For 577–592 rows, 80 columns fit three L1 slots in three waves.
    (7168, 18432): ((224, 256, 2), (112, 256, 4), (80, 256, 3)),
    (18432, 7168): ((192, 256, 3), (96, 256, 3)),
    (8192, 28672): ((128, 512, 2), (96, 256, 3)),
}


# Each of the 32 Cubes owns a full column tile. Drain each row
# panel before reusing L0C. Store the total panel count and L1 depth.
# The 577-row schedule uses two separate launches with fixed L0C pitches.
_SERIAL_PANELS = {
    (513, 7168, 18432): (3, 4),
    (576, 7168, 18432): (3, 4),
    (384, 7168, 18432): (2, 4),
    (129, 8192, 28672): (1, 4),
    (577, 7168, 18432): (3, 4),
    (513, 8192, 28672): (3, 4),
}

# Three 176-row panels per column wave. A single L0C tile is
# reused across all nine products on each of the 32 cores.
_ROLLING_PANELS = {(513, 18432, 7168): (176, 4, 3, 192)}


class _DirectSchedule(NamedTuple):
    """Independent buffering for Cube operands and packed vector inputs."""

    bn: int
    bk: int
    l1_slots: int
    packed_slots: int = 2
    compact: bool = False
    retain_activation: bool = False
    stream_weights: bool = False
    share_scales: bool = False


# Round only the Cube height. A split along M gives each AIV half
# of that height, including an eight-row tail when M is 16 modulo 32.
_MEDIUM_DIRECT = {
    (144, 7168, 18432): _DirectSchedule(224, 256, 4, compact=True, stream_weights=True),
    (272, 7168, 18432): _DirectSchedule(
        224, 256, 2, compact=True, stream_weights=True, share_scales=True
    ),
    (400, 7168, 18432): _DirectSchedule(112, 256, 3, retain_activation=True, stream_weights=True),
    (144, 8192, 28672): _DirectSchedule(256, 256, 2, compact=True, stream_weights=True),
    (272, 8192, 28672): _DirectSchedule(128, 256, 4, stream_weights=True),
    # At 192 columns, 96 tiles cover three full waves of 32 cores.
    # Compact the FP32 drain after both 64-element loads for each row.
    (272, 18432, 7168): _DirectSchedule(
        192, 256, 4, compact=True, retain_activation=True, stream_weights=True
    ),
}


def _medium_direct(m: int, n: int, k: int, cube_cores: int):
    if cube_cores == 32 and (m, n, k) not in _SERIAL_PANELS:
        # Keep a dedicated scale grid for these two-stripe transfers.
        # All table and conversion instructions are SIMD.
        if (m, n, k) in _WIDE_ROW_STRIPES:
            # Each core writes all columns of one panel, split between the AIVs by row.
            return _DirectSchedule(
                n // 32, 256, 4, compact=True, retain_activation=True, stream_weights=True
            )
        if (m, n, k) == (193, 8192, 28672):
            return _DirectSchedule(
                256, 256, 4, compact=True, retain_activation=True, stream_weights=True
            )
        if (m, n, k) == (385, 7168, 18432):
            return _DirectSchedule(112, 256, 4, retain_activation=True, stream_weights=True)
        return _MEDIUM_DIRECT.get(((m + 15) // 16 * 16, n, k))
    return None


def _row_panels(m: int, n: int, k: int, cube_cores: int):
    """Return the maximum panel height, L1 depth, panel count and column width."""
    if cube_cores != 32:
        return None
    # Repeat the 512-row rectangle on complete prefill grids. Each
    # of its two 256-row panels occupies a separate L0C bank.
    if (n, k) == (7168, 18432) and m in (512, 1024, 4096):
        return 256, 3, 2, 112
    if (m, n, k) in _SERIAL_PANELS:
        count, depth = _SERIAL_PANELS[m, n, k]
        return -(-m // (16 * count)) * 16, depth, count, n // 32
    return _ROLLING_PANELS.get((m, n, k))


def _split_drain(m: int, n: int, k: int, cube_cores: int) -> bool:
    """Use separate L0C banks when a full vector epilogue would exceed UB."""
    return (
        cube_cores == 32
        and m <= 256
        and (m, n, k) not in _WIDE_ROW_STRIPES
        and (((n, k) == (7168, 2304) and m > 128) or ((n, k) == (8192, 3584) and m > 192))
    )


def _reuse_scale_storage(m: int, n: int, k: int, cube_cores: int) -> bool:
    """All 32 tiles finish consuming scales before their own result is written."""
    return cube_cores == 32 and (n, k) == (7168, 18432) and m in (129, 192)


# These direct lookups use a contiguous E4M3 table. Building its
# 4096 products in registers avoids the temporary 16 KiB FP32 grid.
_REGISTER_TABLES = {(1, 2304, 7168)}


def _direct_scale_tile(m: int, n: int, k: int, cube_cores: int):
    """Tiles with an E4M3 byte per scale in UB, converted directly into register indices."""
    if cube_cores != 32:
        return None
    medium = _medium_direct(m, n, k, cube_cores)
    if medium:
        return medium.bn, medium.bk
    # Narrow TP8 up projections split the rows between the two AIVs.
    # The down projections can feed two aligned column panels per Cube.
    if 1 <= m <= 64 and (n, k) == (2304, 7168):
        return 96, 512
    if 1 <= m <= 64 and (n, k) == (3584, 8192):
        return 112, 512
    if 1 <= m <= 64 and (n, k) == (7168, 2304):
        return 256, 256
    if 65 <= m <= 128 and (n, k) == (7168, 2304):
        return 224, 256
    if 1 <= m <= 192 and (n, k) == (8192, 3584):
        return 256, 256
    if 129 <= m <= 144 and (n, k) == (18432, 7168):
        return 192, 256
    if m == 192 and (n, k) == (7168, 18432):
        return 224, 256
    return None


# Each entry fixes the column width and lists (maximum M, K step,
# L1 slots). The two packed buffers and two NZ buffers remain in UB
# even when the Cube reads ahead by three or four K steps.
_DECODE_TILES = {
    (7168, 18432): (224, ((16, 512, 2), (96, 512, 3), (128, 256, 4))),
    (18432, 7168): (192, ((80, 512, 3),)),
    (8192, 28672): (256, ((48, 512, 2), (80, 512, 3))),
    (28672, 8192): (224, ((64, 512, 3),)),
}


def _decode_tile(m: int, n: int, k: int, cube_cores: int):
    if cube_cores != 32 or m <= 0:
        return None
    bn, bands = _DECODE_TILES.get((n, k), (0, ()))
    for limit, bk, depth in bands:
        if m <= limit:
            return bn, bk, depth
    return None


# Number of leading activation rows per AIV. The two stripes occupy
# the first 2 * share rows in every NZ plane of the Cube's L1 slot.
_ACTIVATION_ROWS = {(385, 7168, 18432): 56, (257, 8192, 28672): 24}

# Initial K tiles to decode for the second wave, and whether a SIMD load
# decodes a pair of packed rows. All waves keep their scales in UB.
_WAVE_PREFIX = {
    (129, 18432, 7168): (5, False),
    (257, 18432, 7168): (5, False),
    (385, 7168, 18432): (4, False),
    (257, 8192, 28672): (4, False),
}

# First stripe height in the FP32 accumulator. Both transfers keep
# the original row pitch, including for the final partial output.
_WIDE_ROW_CUTS = {
    (128, 7168, 2304): 96,
    (129, 7168, 2304): 64,
    (160, 7168, 2304): 96,
    (161, 7168, 2304): 96,
    (192, 7168, 2304): 96,
    (193, 7168, 2304): 96,
    (256, 7168, 2304): 128,
    (97, 7168, 18432): 32,
    (128, 7168, 18432): 64,
    (129, 7168, 18432): 64,
    (192, 7168, 18432): 96,
    (193, 7168, 18432): 96,
    (256, 7168, 18432): 128,
    (257, 7168, 18432): 160,
    (129, 8192, 3584): 64,
    (256, 8192, 3584): 128,
}
_WIDE_ROW_STRIPES = frozenset(_WIDE_ROW_CUTS)
_STRIPES = {
    **{shape: (cut, 4) for shape, cut in _WIDE_ROW_CUTS.items()},
    (385, 7168, 18432): (176, 4),
    (193, 8192, 28672): (112, 4),
    (257, 8192, 28672): (128, 4),
    (129, 18432, 7168): (64, 4),
    (257, 18432, 7168): (144, 4),
}


def _two_output_stripes(m: int, n: int, k: int, cube_cores: int) -> bool:
    return cube_cores == 32 and (m, n, k) in _STRIPES


def config(m: int, n: int, k: int, cube_cores: int = 36):
    """Choose a weight tile and whether to apply the scales on chip."""
    direct = _direct_scale_tile(m, n, k, cube_cores)
    if direct:
        if _two_output_stripes(m, n, k, cube_cores):
            return direct[0], direct[1], _STRIPES[m, n, k][1], True
        medium = _medium_direct(m, n, k, cube_cores)
        return direct[0], direct[1], medium.l1_slots if medium else 2, True
    if _reuse_scale_storage(m, n, k, cube_cores):
        return 224, 256, 2, True
    if _split_drain(m, n, k, cube_cores):
        bn, bk, _ = _TILES_32[n, k] if (n, k) in _TILES_32 else _TILES[n, k]
        return bn, bk, 2, True
    decoded = _decode_tile(m, n, k, cube_cores)
    if decoded:
        return (*decoded, True)
    panels = _row_panels(m, n, k, cube_cores)
    if panels:
        return panels[3], 256, panels[1], True
    if not 1 <= m <= 592:
        return None
    if m > 256:
        choices = _MEDIUM_32.get((n, k), ()) if cube_cores == 32 else ()
    else:
        tile = _TILES.get((n, k))
        if cube_cores == 32:
            tile = _TILES_32.get((n, k), tile)
        choices = () if tile is None else (tile,)
    bm = -(-m // 16) * 16
    for bn, bk, max_stages in choices:
        if bm * bn * 4 > 256 * 1024:
            continue
        rows = bn // 2
        # The staged weight has one gap row in each 32-byte NZ plane.
        stage_bytes = rows * bk // 2 + (rows + 1) * bk
        metadata_bytes = rows * (k // 128) * 3
        epilogue_bytes = 6 * bm * rows + 4 * (m + rows)
        for drain in (True, False):
            # dual_copy splits the N tile into two multiples of 16.
            if drain and (bn % 32 or m > 256):
                continue
            for stages in range(max_stages, 1, -1):
                ub = metadata_bytes + stages * stage_bytes + (epilogue_bytes if drain else 0)
                if ub <= 176 * 1024 and stages * (bm + bn) * bk <= 512 * 1024:
                    return bn, bk, stages, drain
    return None


@T.macro
def build_weight_table(grid, table, striped: bool = False, direct: bool = False):
    assert not direct or striped
    # Each core rounds all 256 E4M3 scales times all 16 signed nibbles
    # once. The low three bits select a scale within a group of eight,
    # which spaces consecutive nibble codes across UB banks.
    # On the shorter row panels four threads share each scale.
    # Each warp covers eight scales and four consecutive nibble codes.
    with T.SimtVF(threads=1024 if striped else 256):
        for c in T.Parallel(1024 if striped else 256):
            code = c // 32 * 8 + c % 8 if striped else c
            mag = code % 128
            # Lift the biased exponent (7 -> 127) and three mantissa
            # bits into FP32. E4M3FN reserves magnitude 127 for NaN.
            bits = (120 + mag // 8) * (1 << 23) + (mag % 8) * (1 << 20)
            normal = T.reinterpret(T.cast(bits, "uint32"), "float32")
            nan = T.reinterpret(T.uint32(0x7FC00000), "float32")
            value = T.Select(
                mag == 127, nan, T.Select(mag < 8, T.cast(mag, "float32") * 0.001953125, normal)
            )
            factor = T.Select(code >= 128, -value, value)
            for h in T.serial(4 if striped else 16):
                q = h * 4 + c % 32 // 8 if striped else h
                if direct:
                    # Store one contiguous row of 16 codes per scale. Each
                    # thread handles every fourth code, avoiding an int2
                    # to float2 reinterpretation in the serial loop.
                    grid[code * 16 + q] = factor * T.cast((q + 8) % 16 - 8, "float32")
                else:
                    grid[(code // 8) * 128 + q * 8 + code % 8] = factor * T.cast(
                        (q + 8) % 16 - 8, "float32"
                    )
    with T.SimdVF():
        mask = T.simd.pset(32)
        for j in T.serial(64):
            code = T.simd.vcvt(T.simd.vld(grid[j * 64]), _FP8, mask)
            T.simd.vsts(table[64 * j], T.reinterpret(code, "uint32x64"), mask, "PK4_B32")


@T.macro
def weight_table_offsets(s, offsets, rows, cols):
    with T.SimtVF(threads=128):
        for r, c in T.Parallel(rows, cols):
            key = T.cast(T.reinterpret(s[r, c], "uint8"), "int32")
            offsets[r, c] = T.cast((key // 8) * 128 + key % 8, "uint16")


def _vector_grid(rows: int, cols: int) -> bool:
    """A complete set of vectors or a final vector aligned to a 32-byte block."""
    entries = rows * cols
    return entries >= 128 and entries % 32 == 0


@T.macro
def _vector_offsets(
    src, ofs, rows: int, cols: int, linear: bool = False, flat_buffer: bool = False
):
    # Each 128-byte load expands to 128 halfwords. Retain the low three
    # scale bits and shift bits 3..7 past the four-bit weight code.
    # A vector may cross a row boundary in the flat, contiguous grid.
    # For scale counts outside a multiple of 16, the compiler retains
    # a divide and a remainder for every vector in a 2-D store.
    flat_store = linear or cols % 16 != 0 or rows * cols % 128 != 0
    if flat_store:
        flat = ofs if flat_buffer else reshape(ofs, (rows * cols,))
    with T.SimdVF():
        valid = T.simd.pset(16, "PAT_ALL")
        high = T.simd.vdup(T.uint16(248), "uint16")
        low = T.simd.vdup(T.uint16(7), "uint16")
        ptr = T.simd.make_ubuf_ptr(T.access_ptr(src[0, 0], "r", extent=rows * cols), "uint8")
        for j in T.serial(rows * cols // 128):
            raw, ptr = T.simd.vld(ptr, "UNPK_B8", post_inc=128)
            v = T.reinterpret(raw, "uint16x128")
            hi = T.simd.vshls(T.simd.vand(v, high, valid), T.uint16(4), valid)
            value = T.simd.vor(hi, T.simd.vand(v, low, valid), valid)
            if flat_store:
                T.simd.vsts(flat[j * 128], value, valid, "NORM_B16")
            else:
                T.simd.vsts(ofs[j * 128 // cols, j * 128 % cols], value, valid, "NORM_B16")
        if rows * cols % 128:
            # In the 112 x 18 grid there are 96 entries left. Anchor the
            # last vector at the end of the allocation. Its first 32
            # entries exactly repeat the end of the preceding vector.
            base = rows * cols - 128
            tail = T.simd.make_ubuf_ptr(
                T.access_ptr(src[base // cols, base % cols], "r", extent=128), "uint8"
            )
            x, tail = T.simd.vld(tail, "UNPK_B8", post_inc=128)
            x16 = T.reinterpret(x, "uint16x128")
            hi = T.simd.vshls(T.simd.vand(x16, high, valid), T.uint16(4), valid)
            T.simd.vsts(
                flat[base], T.simd.vor(hi, T.simd.vand(x16, low, valid), valid), valid, "NORM_B16"
            )


@T.macro
def _register_lookup(x, offsets, table, y, rows, bk, first_scale, cols, direct=False, paired=False):
    # Build a register table for eight independent scales and all 16 nibble values.
    slab = 1024 // bk
    assert bk in (256, 512) and rows % slab == 0 and rows * cols < 65536
    if paired:
        # A single vector load covers two K256 rows or one K512 row.
        pairs = T.view(x, (rows * bk // 512, 256), dtype="uint8")
    with T.SimdVF():
        mask = T.simd.pset(16)
        store = T.simd.pset(8)
        lane = T.reinterpret(T.simd.vci(T.int16(0), "int16"), "uint16x128")
        if direct:
            q = T.simd.vand(lane, T.simd.vdup(T.uint16(15), "uint16"), mask)
        else:
            q = T.simd.vshls(
                T.simd.vand(lane, T.simd.vdup(T.uint16(15), "uint16"), mask), T.uint16(3), mask
            )
        scale = T.simd.vshrs(lane, T.uint16(4), mask)
        rr = T.simd.vshrs(lane, T.uint16(5 if bk == 256 else 6), mask)
        # Each 16-lane group selects a scale, then indexes the complete
        # signed INT4 alphabet. A K512 row contributes four scales.
        grid = T.simd.vadd(scale, T.simd.vmuls(rr, T.uint16(cols - bk // 128), mask), mask)
        if paired:
            # One scale for each group of 64 bytes. Replicate the
            # scale index in both halves of each 16-bit lane.
            section = T.simd.vmuls(T.simd.vshrs(lane, T.uint16(5), mask), T.uint16(0x1010), mask)
            fifteen = T.simd.vdup(T.uint8(15), "uint8")
        else:
            half = T.simd.vmuls(T.simd.vshrs(lane, T.uint16(6), mask), T.uint16(0x1010), mask)
            keep = T.simd.vdup(T.uint16(0x0F0F), "uint16")
        for block in T.serial(rows // slab):
            indices = T.simd.vadds(grid, T.cast(block * slab * cols + first_scale, "uint16"), mask)
            if direct:
                base = T.simd.vshls(
                    T.simd.vgather2(offsets[0, 0], indices, mask), T.uint16(4), mask
                )
            else:
                base = T.simd.vgather2(offsets[0, 0], indices, mask)
            values = T.simd.vpack(T.simd.vgather2(table[0], T.simd.vor(q, base, mask), mask))
            if paired:
                for j in (0, 1):
                    # One full load is two K256 rows or one K512 row.
                    raw = T.simd.vld(pairs[block * 2 + j, 0], "NORM_B8")
                    lo = T.simd.vand(raw, fifteen, store)
                    hi = T.simd.vshrs(raw, 4, store)
                    bias = T.reinterpret(
                        T.simd.vadds(section, T.uint16(j * 0x4040), mask), "uint8x256"
                    )
                    first = T.simd.vor(lo, bias, store)
                    second = T.simd.vor(hi, bias, store)
                    # Interleave indices before selecting bytes. This
                    # preserves the order of the two signed nibbles in K.
                    low, high = T.simd.vintlv(first, second)
                    p0 = T.simd.vselr(values, low)
                    p1 = T.simd.vselr(values, high)
                    r = block * slab + 2 * j // (bk // 256)
                    T.simd.vsstb(p0, y[0, r, 0], (rows + 1) << 16, store)
                    if bk == 256:
                        T.simd.vsstb(p1, y[0, r + 1, 0], (rows + 1) << 16, store)
                    else:
                        T.simd.vsstb(p1, y[8, r, 0], (rows + 1) << 16, store)
            else:
                for j in (0, 1, 2, 3):
                    r = block * slab + j // (bk // 256)
                    g = j % (bk // 256)
                    raw = T.simd.vld(x[r, g * 128], "UNPK_B8")
                    pair = T.reinterpret(raw, "uint16x128")
                    # Place both nibbles into consecutive bytes. The two
                    # 128-element output groups select adjacent 16-byte
                    # sections of the packed register table.
                    nibbles = T.simd.vand(
                        T.simd.vor(pair, T.simd.vshls(pair, T.uint16(4), mask), mask), keep, mask
                    )
                    index = T.simd.vor(
                        nibbles, T.simd.vadds(half, T.uint16(j * 0x2020), mask), mask
                    )
                    result = T.simd.vselr(values, T.reinterpret(index, "uint8x256"))
                    T.simd.vsstb(result, y[g * 8, r, 0], (rows + 1) << 16, store)


@T.macro
def lookup_pairs(x, offsets, table, y, rows, bk, first_scale, nz, flat_stride: int = 0):
    with T.SimdVF():
        store = T.simd.pset(8, "PAT_VL128")
        mask = T.simd.pset(16, "PAT_ALL")
        fifteen = T.simd.vdup(T.uint16(15), "uint16")
        for r in T.serial(rows):
            for g in T.serial(bk // 256):
                raw = T.simd.vld(x[r, g * 128], "UNPK_B8")
                pair = T.reinterpret(raw, "uint16x128")
                lo = T.simd.vand(pair, fifteen, mask)
                hi = T.simd.vand(T.simd.vshrs(pair, T.uint16(4), mask), fifteen, mask)
                x0, x1 = T.simd.vintlv(lo, hi)
                for part in (0, 1):
                    if flat_stride:
                        base = T.simd.vld(
                            offsets[r * flat_stride + first_scale + g * 2 + part], "BRC_B16"
                        )
                    else:
                        base = T.simd.vld(offsets[r, first_scale + g * 2 + part], "BRC_B16")
                    index = T.simd.vor(
                        T.simd.vshls(x0 if part == 0 else x1, T.uint16(3), mask), base, mask
                    )
                    code = T.simd.vpack(T.simd.vgather2(table[0], index))
                    if nz:
                        T.simd.vsstb(code, y[8 * g + 4 * part, r, 0], (rows + 1) << 16, store)
                    else:
                        T.simd.vsts(y[r, 256 * g + 128 * part], code, store, "NORM_B8")


@T.macro
def unpack_pairs(x, scale, y, rows, bk, first_scale, nz):
    # Each packed byte occupies the low half of a 16-bit lane. Arithmetic
    # shifts sign-extend the two nibbles. E4M3 times signed INT4 is exact
    # in FP16. Widen the product before rounding once to FP8.
    with T.SimdVF():
        store = T.simd.update_mask(64, 8)
        u16 = T.simd.pset(16, "PAT_ALL")
        u32 = T.simd.pset(32, "PAT_ALL")
        for r in T.serial(rows):
            for g in T.serial(bk // 256):
                raw = T.simd.vld(x[r, g * 128], "UNPK_B8")
                pair = T.reinterpret(raw, "int16x128")
                lo = T.simd.vshrs(T.simd.vshls(pair, T.int16(12), u16), T.int16(12), u16)
                hi = T.simd.vshrs(T.simd.vshls(pair, T.int16(8), u16), T.int16(12), u16)
                x0, x1 = T.simd.vintlv(lo, hi)
                for part in (0, 1):
                    raw16 = T.simd.vcvt(x0 if part == 0 else x1, "float16", u16)
                    v = T.simd.vmul(
                        raw16, T.simd.vld(scale[r, first_scale + g * 2 + part], "BRC_B16"), u16
                    )
                    f0 = T.simd.vcvt(v, "float32", u16, part=0)
                    f1 = T.simd.vcvt(v, "float32", u16, part=1)
                    a0 = T.simd.vcvt(f0, _FP8, u32)
                    a1 = T.simd.vcvt(f1, _FP8, u32)
                    y0, y1 = T.simd.vintlv(
                        T.reinterpret(a0, "uint32x64"), T.reinterpret(a1, "uint32x64")
                    )
                    if nz:
                        p0 = T.simd.vpack(T.simd.vpack(y0))
                        p1 = T.simd.vpack(T.simd.vpack(y1))
                        T.simd.vsstb(p0, y[8 * g + 4 * part, r, 0], (rows + 1) << 16, store)
                        T.simd.vsstb(p1, y[8 * g + 4 * part + 2, r, 0], (rows + 1) << 16, store)
                    else:
                        T.simd.vsts(y[r, 256 * g + 128 * part], y0, u32, "PK4_B32")
                        T.simd.vsts(y[r, 256 * g + 128 * part + 64], y1, u32, "PK4_B32")


def _panel_product(m, n, k, seg, stages, count, bn):
    """Share a weight tile across adjacent row panels and fuse their output scales."""
    bm, bk = seg * count, 256
    groups = max(1, m // bm)
    padded = groups * bm
    if groups > 1:
        assert m == padded and bm == 512 and n % (32 * bn) == 0
    partial = n % bn != 0
    # Complete 96-column tiles can gather the raw scale bytes
    # directly. Keep the clipped metadata path on partial columns.
    use_bytes = count == 3 and bn == 96 and not partial
    flags = count == 2
    cols = k // 128
    vn = bn // 2
    vm = seg // 2
    cores = 32
    fp8 = _FP8
    assert m <= padded and m > padded - vm and bn % 16 == k % bk == seg % 16 == 0
    assert (bm + bn) * bk * stages <= 512 * 1024
    assert count in (2, 3) and seg <= 256 and bm * bn * 4 <= 256 * 1024
    # Two 208 x 112 panels need an extra 16 KiB for setup. Borrow
    # the output buffer until the table has been converted to FP8.
    double = seg <= 208
    reuse_grid = seg == 208 and bn == 112
    if reuse_grid:
        assert 2 * vm * bn >= 4096
    unpack_stages = 2 if double else stages
    activation_policy = "NORMAL_LV" if double else None
    weight_policy = "NOTALLOC_KEEP" if double else None
    output_policy = "NORMAL_FV" if double else None
    assert _vector_grid(vn, cols)
    ub = (
        (4096 if reuse_grid else 20480)
        + vn * cols * (1 if use_bytes else 3)
        + unpack_stages * (vn * bk // 2 + (vn + 1) * bk)
        + vm * bn * (12 if double else 6)
        + 4 * (padded + bn)
    )
    assert ub <= (214 if groups > 1 or use_bytes else 224) * 1024

    @T.macro
    def drain(values, sa, sb, out, base, bank: int):
        with T.SimdVF():
            mask = T.simd.pset(32)
            # Two overlapping 64-column loads cover one row.
            # Write only the nonoverlapping prefix from the first.
            head = T.simd.update_mask(bn - 64, 32)
            s0 = T.simd.vld(sb[0])
            s1 = T.simd.vld(sb[bn - 64])
            for i in T.serial(vm):
                factor = T.simd.vld(sa[base + i], "BRC_B32")
                r0 = T.simd.vmul(
                    T.simd.vmul(
                        T.simd.vld(values[bank, i, 0] if double else values[i, 0]), factor, mask
                    ),
                    s0,
                    mask,
                )
                r1 = T.simd.vmul(
                    T.simd.vmul(
                        T.simd.vld(values[bank, i, bn - 64] if double else values[i, bn - 64]),
                        factor,
                        mask,
                    ),
                    s1,
                    mask,
                )
                T.simd.vsts(
                    out[bank, i, 0] if double else out[i, 0],
                    T.simd.vcvt(r0, "bfloat16"),
                    head,
                    "PK_B32",
                )
                T.simd.vsts(
                    out[bank, i, bn - 64] if double else out[i, bn - 64],
                    T.simd.vcvt(r1, "bfloat16"),
                    mask,
                    "PK_B32",
                )

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        W: T.Tensor((n, k // 2), "uint8"),
        GS: T.Tensor((n, cols), fp8),
        Ch: T.Tensor((n,), "float32"),
        Act: T.Tensor((m,), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(cores, sids=2) as (core, sid):
            a = T.alloc_l1((seg, bk) if flags else (count, seg, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            if flags:
                a1 = T.alloc_l1((seg, bk), fp8)
            # Use separate 128 KiB banks for a pair. Three panels use
            # compact L0C storage with explicit M/FIX synchronization.
            acc = T.alloc_l0c((2, 256, 128) if flags else (count, seg, bn), "float32")
            x = T.alloc_shared((vn, bk // 2), "uint8")
            s = T.alloc_shared((vn, cols), fp8)
            if not use_bytes:
                scale = T.alloc_shared((vn, cols), "uint16")
            y = T.alloc_shared((bk // 32, vn + 1, 32), "uint8")
            if not reuse_grid:
                grid = T.alloc_shared((4096,), "float32")
            table = T.alloc_shared((4096,), "uint8")
            # Put both halves in one allocation so equal-size buffers cannot
            # swap order between the host compiler and the on-device JIT.
            values = T.alloc_shared((2, vm, bn) if double else (vm, bn), "float32")
            out = T.alloc_shared((2, vm, bn) if double else (vm, bn), "bfloat16")
            sa = T.alloc_shared((padded,), "float32")
            sb = T.alloc_shared((bn,), "float32")
            versions = {
                a: stages,
                b: stages,
                x: unpack_stages,
                s: 1,
                y: unpack_stages,
                acc: 1,
                values: 1,
                out: 1,
                sa: 1,
                sb: 1,
            }
            if not use_bytes:
                versions[scale] = 1
            if flags:
                versions[a1] = stages
            T.annotate_buffer_versions(versions)
            if reuse_grid:
                grid = reshape(values, (2 * vm * bn,))
            build_weight_table(grid, table, double, use_bytes)
            T.copy(Act, sa[:m])
            for t in T.Persistent([groups * (-(-n // bn))], cores, core):
                if groups > 1:
                    first = t // (n // bn) * bm
                    col = t % (n // bn) * bn
                else:
                    first = 0
                    # A partial last wave must keep its original tile numbers.
                    col = (
                        (t // 32 * 32 + core * 5 % 32) * bn
                        if double and bn == 112 and not reuse_grid
                        else t * bn
                    )
                # An inactive AIV must still signal its L1 transfer. Give it
                # a valid source and discard its columns on the clipped store.
                start = (
                    T.Select(col + sid * vn >= n, 0, col + sid * vn) if partial else col + sid * vn
                )
                live = T.min(vn, n - start) if partial else vn
                T.copy(GS[start : start + live, :], s[:live, :])
                if use_bytes:
                    scale = T.view(s, (vn, cols), dtype="uint8")
                else:
                    _vector_offsets(s, scale, vn, cols)
                for z in T.Pipelined(k // bk, num_stages=stages):
                    lo = z * bk
                    if flags:
                        T.copy(
                            A[first : first + seg, lo : lo + bk], a, l2_cache_ctrl=activation_policy
                        )
                        if groups > 1:
                            T.copy(
                                A[first + seg : first + bm, lo : lo + bk],
                                a1,
                                l2_cache_ctrl=activation_policy,
                            )
                        else:
                            T.copy(
                                A[seg:, lo : lo + bk],
                                a1[: m - seg, :],
                                l2_cache_ctrl=activation_policy,
                            )
                    else:
                        for idx in (0, 1, 2):
                            length = min(seg, m - idx * seg)
                            T.copy(
                                A[idx * seg : idx * seg + length, lo : lo + bk],
                                a[idx, :length, :],
                                l2_cache_ctrl=activation_policy,
                            )
                    T.copy(
                        W[start : start + live, lo // 2 : (lo + bk) // 2],
                        x[:live, :],
                        l2_cache_ctrl=weight_policy,
                    )
                    if use_bytes:
                        _register_lookup(x, scale, table, y, vn, bk, z * (bk // 128), cols, True)
                    else:
                        lookup_pairs(x, scale, table, y, vn, bk, z * (bk // 128), True)
                    T.evaluate(
                        T.call_intrin(
                            "void",
                            tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                            T.access_ptr(b[sid * vn, 0], "w"),
                            T.access_ptr(y, "r"),
                            vn,
                            bk // 2,
                            bn,
                            "half",
                        )
                    )
                    if flags:
                        flag = T.Select(z == k // bk - 1, 3, 2)
                        T.gemm(
                            a,
                            b,
                            acc[0, :seg, :bn],
                            transpose_B=True,
                            clear_accum=z == 0,
                            unit_flag_ctrl=flag,
                        )
                        T.gemm(
                            a1,
                            b,
                            acc[1, :seg, :bn],
                            transpose_B=True,
                            clear_accum=z == 0,
                            unit_flag_ctrl=flag,
                        )
                    else:
                        for idx in (0, 1, 2):
                            T.gemm(
                                a[idx, :, :],
                                b,
                                acc[idx, :, :],
                                transpose_B=True,
                                clear_accum=z == 0,
                            )
                T.copy(Ch[col : col + bn], sb)
                # The third panel reuses the first UB slot after its transfer.
                # Clip the last partial panel at the destination.
                for j in (1, 0) if flags else (2, 1, 0):
                    row = first + j * seg + sid * vm
                    T.dual_copy(
                        acc[j, :seg, :bn],
                        values[j % 2, :, :] if double else values,
                        unit_flag_ctrl=3 if flags else None,
                    )
                    drain(values, sa, sb, out, row, j % 2)
                    T.copy(
                        out[j % 2, :, :] if double else out,
                        D[row : row + vm, col : col + bn],
                        l2_cache_ctrl=output_policy,
                    )

    return main


@T.macro
def _scale_wide_row(values, sa, sb, result, row, vm: int, width: int):
    # Load all four vectors before compacting FP32 into the same buffer.
    # For 224 columns the last two loads overlap by 32 lanes. Only the
    # first half of the third vector is stored in that case.
    with T.SimdVF():
        mask = T.simd.pset(32)
        prefix_mask = T.simd.update_mask(width - 192, 32)
        scale = T.simd.alloc_local(4, "float32")
        cast = T.simd.alloc_local(4, "float32")
        for j in (0, 1, 2, 3):
            x = (0, 64, 128, width - 64)[j]
            scale[j] = T.simd.vld(sb[x])
        for r in T.serial(vm):
            factor = T.simd.vld(sa[row + r], "BRC_B32")
            for j in (0, 1, 2, 3):
                x = (0, 64, 128, width - 64)[j]
                cast[j] = T.simd.vmul(
                    T.simd.vmul(T.simd.vld(values[r, x]), factor, mask), scale[j], mask
                )
            for j in (0, 1, 2, 3):
                x = (0, 64, 128, width - 64)[j]
                T.simd.vsts(
                    result[r, x],
                    T.simd.vcvt(cast[j], "bfloat16"),
                    prefix_mask if j == 2 else mask,
                    "PK_B32",
                )


@T.macro
def _scale_output(
    values, sa, sb, result, row, vm: int, width: int, compact: bool = False, base_col=0
):
    # Anchor full vectors to the right edge. Mask the first store
    # where the next vector overlaps it, including the 16-element
    # prefix before the two full vectors of a 144-column row.
    with T.SimdVF():
        mask = T.simd.pset(32)
        if width > 64:
            head = T.simd.update_mask(width - 128 if width == 144 else width - 64, 32)
            s1 = T.simd.vld(sb[base_col + width - 64])
        if width == 144:
            mid = T.simd.vld(sb[base_col + 16])
        s0 = T.simd.vld(sb[base_col])
        for i in T.serial(vm):
            fac = T.simd.vld(sa[row + i], "BRC_B32")
            p0 = T.simd.vmul(T.simd.vmul(T.simd.vld(values[i, 0]), fac, mask), s0, mask)
            if compact:
                # Both FP32 vectors are in registers before the first
                # BF16 store. Shorter output rows only reuse consumed data.
                last = T.simd.vld(values[i, width - 64])
            T.simd.vsts(
                result[i, 0], T.simd.vcvt(p0, "bfloat16"), head if width > 64 else mask, "PK_B32"
            )
            if width == 144:
                p = T.simd.vmul(T.simd.vmul(T.simd.vld(values[i, 16]), fac, mask), mid, mask)
                T.simd.vsts(result[i, 16], T.simd.vcvt(p, "bfloat16"), mask, "PK_B32")
            if width > 64:
                p1 = T.simd.vmul(
                    T.simd.vmul(last if compact else T.simd.vld(values[i, width - 64]), fac, mask),
                    s1,
                    mask,
                )
                T.simd.vsts(result[i, width - 64], T.simd.vcvt(p1, "bfloat16"), mask, "PK_B32")


@T.macro
def _direct_register_table(table):
    # Each of 64 FP32 lanes multiplies one of four E4M3 scales by
    # one of 16 signed nibbles. Convert directly into the compact
    # byte table, preserving the FP8 rounding boundary.
    with T.SimdVF():
        mask = T.simd.pset(32)
        lane = T.simd.vci(T.int32(0), "int32")
        group = T.simd.vshrs(lane, T.int32(4), mask)
        centered = T.simd.vand(
            T.simd.vadds(lane, T.int32(8), mask), T.simd.vdup(T.int32(15), "int32"), mask
        )
        q_signed = T.simd.vadds(centered, T.int32(-8), mask)
        q = T.simd.vcvt(q_signed, "float32", mask)
        for j in T.serial(64):
            code = T.simd.vadds(group, T.cast(j * 4, "int32"), mask)
            factor = T.simd.vcvt(T.reinterpret(code, "float8_e4m3fnx256"), "float32", mask, part=0)
            rounded = T.simd.vcvt(T.simd.vmul(factor, q, mask), _FP8, mask)
            T.simd.vsts(table[j * 64], T.reinterpret(rounded, "uint32x64"), mask, "PK4_B32")


# Row interval and hardware height for each launch. This covers 577
# useful rows in 592 matrix rows instead of three full 208-row tiles.
_ROW_SECTIONS = ((0, 384, 192), (384, 577, 208))

# Weight blocks to decode before storing the preceding row panel.
_PANEL_LEAD = {
    (513, 7168, 18432): 5,
    (576, 7168, 18432): 5,
    (384, 7168, 18432): 5,
    (513, 8192, 28672): 5,
}


def _rolling_product(m: int, n: int, k: int):
    """Overlap the next K prefix with writeback across column waves."""
    bm, depth, count, bn = _ROLLING_PANELS[m, n, k]
    lead = 5
    bk = 256
    assert count == 3 and n == 3 * 32 * bn and k // bk > lead
    fp8 = "float8_e4m3fn"
    rows, cols = bn // 2, k // 128
    assert bm % 16 == 0 and (count - 1) * bm < m <= count * bm and bm * bn <= 65536
    assert (bm + bn) * bk * depth <= 524288 and k % bk == 0
    assert (
        rows * (3 * cols + bk)
        + 4096
        + 2 * (rows + 1) * bk
        + 4 * (count * bm + 3 * rows + bm * rows)
        <= 244 * 1024
    )

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        W: T.Tensor((n, k // 2), "uint8"),
        GS: T.Tensor((n, cols), fp8),
        Ch: T.Tensor((n,), "float32"),
        Act: T.Tensor((m,), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            acc = T.alloc_l0c((bm, bn), "float32")
            x = T.alloc_shared((rows, bk // 2), "uint8")
            s = T.alloc_shared((3 * rows, cols), fp8)
            y = T.alloc_shared((bk // 32, rows + 1, 32), "uint8")
            table = T.alloc_shared((4096,), "uint8")
            first_rows = (bm // 32) * 16
            tail_rows = bm - first_rows
            panel_b = T.alloc_shared((first_rows, rows), "float32")
            panel_a = T.alloc_shared((tail_rows, rows), "float32")
            panels = [panel_b, panel_a]
            output_b = T.view(panel_b, (2 * first_rows, rows), dtype="bfloat16")
            output_a = T.view(panel_a, (2 * tail_rows, rows), dtype="bfloat16")
            outputs = [output_b, output_a]
            sa = T.alloc_shared((count * bm,), "float32")
            sb = T.alloc_shared((3 * rows,), "float32")
            T.annotate_buffer_versions(
                {
                    a: depth,
                    b: depth,
                    acc: 1,
                    x: 2,
                    y: 2,
                    s: 1,
                    panel_b: 1,
                    panel_a: 1,
                    table: 1,
                    sa: 1,
                    sb: 1,
                }
            )
            _direct_register_table(table)
            T.copy(Act[:], sa[:m])
            # Keep the scale grids for all three waves in UB. Each
            # subblock owns the same half of the columns in every wave.
            for step in (0, 1, 2):
                p = (step * 32 + core) * bn + sid * rows
                T.copy(Ch[p : p + rows], sb[step * rows : (step + 1) * rows])
                T.copy(GS[p : p + rows, :], s[step * rows : (step + 1) * rows, :])
            scale = T.view(s, (3 * rows, cols), dtype="uint8")
            # The first panel seeds the pipeline. In the steady loop,
            # issue five K blocks before draining the preceding panel.
            # The remaining blocks wait for both stores on MTE3 before
            # the next FIX transfer can overwrite the same two buffers.
            for phase in (0, 1):
                for idx in T.serial(1 if phase == 0 else 8):
                    t = 0 if phase == 0 else idx + 1
                    wave = t // 3
                    row = (t % 3) * bm
                    start = (wave * 32 + core) * bn + sid * rows
                    live = T.min(bm, m - row)
                    with T.Stage(0):
                        for chunk in (0,) if phase == 0 else (0, 1):
                            initial = 0 if chunk == 0 else lead
                            length = (
                                k // bk if phase == 0 else lead if chunk == 0 else k // bk - lead
                            )
                            for q in T.Pipelined(length, num_stages=depth):
                                z = q + initial
                                T.copy(
                                    A[row : row + live, z * bk : (z + 1) * bk],
                                    a[:live, :],
                                    l2_cache_ctrl="NORMAL_LV",
                                )
                                T.copy(
                                    W[start : start + rows, z * (bk // 2) : (z + 1) * (bk // 2)],
                                    x,
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                                _register_lookup(
                                    x,
                                    scale,
                                    table,
                                    y,
                                    rows,
                                    bk,
                                    wave * rows * cols + z * 2,
                                    cols,
                                    True,
                                    True,
                                )
                                T.evaluate(
                                    T.call_intrin(
                                        "void",
                                        tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                                        T.access_ptr(b[sid * rows, 0], "w"),
                                        T.access_ptr(y, "r"),
                                        rows,
                                        bk // 2,
                                        bn,
                                        "half",
                                    )
                                )
                                T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0)
                            if phase == 1 and chunk == 0:
                                prior = idx // 3
                                last = (idx % 3) * bm
                                col = (prior * 32 + core) * bn + sid * rows
                                for j in (0, 1):
                                    off = j * first_rows
                                    h = (first_rows, tail_rows)[j]
                                    _scale_output(
                                        panels[j],
                                        sa,
                                        sb,
                                        outputs[j],
                                        last + off,
                                        h,
                                        rows,
                                        True,
                                        prior * rows,
                                    )
                                    T.copy(
                                        outputs[j][:h, :],
                                        D[last + off : last + off + h, col : col + rows],
                                    )
                        for j in (0, 1):
                            off = j * first_rows
                            h = (first_rows, tail_rows)[j]
                            T.evaluate(
                                T.call_intrin(
                                    "void",
                                    tilelang.tvm.ir.Op.get("tl.ascend_copy_matrix_cc_to_ub"),
                                    T.access_ptr(panels[j], "w"),
                                    T.access_ptr(acc[off, 0], "r", extent=(bn - 16) * bm + h * 16),
                                    0,
                                    bn,
                                    h,
                                    rows,
                                    bm,
                                    2,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    1,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                )
                            )
            # The last panel has no successor to trigger its stores.
            for j in (0, 1):
                off = j * first_rows
                h = (first_rows, tail_rows)[j]
                col = (64 + core) * bn + sid * rows
                _scale_output(panels[j], sa, sb, outputs[j], 2 * bm + off, h, rows, True, 2 * rows)
                T.copy(outputs[j][:h, :], D[2 * bm + off : 2 * bm + off + h, col : col + rows])

    return main


def _section_product(m: int, n: int, k: int, bm: int, depth: int, origin: int, end: int, lead: int):
    """Use one fixed L0C pitch throughout a row interval."""
    fp8 = "float8_e4m3fn"
    bn, bk = n // 32, 256
    count = -(-(end - origin) // bm)
    if (m, n, k) in _PANEL_LEAD:
        assert (origin, end) == (0, m) and (count, depth) == _SERIAL_PANELS[m, n, k]
    else:
        assert (m, n, k) == (577, 7168, 18432) and (origin, end, bm) in _ROW_SECTIONS
    assert 0 < lead < k // bk
    rows, cols = bn // 2, k // 128
    assert bm % 16 == 0 and (count - 1) * bm < end - origin <= count * bm and bm * bn <= 65536
    assert (bm + bn) * bk * depth <= 524288 and k % bk == 0
    assert (
        rows * (cols + bk) + 4096 + 2 * (rows + 1) * bk + 4 * (count * bm + rows + bm * rows)
        <= 244 * 1024
    )

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        W: T.Tensor((n, k // 2), "uint8"),
        GS: T.Tensor((n, cols), fp8),
        Ch: T.Tensor((n,), "float32"),
        Act: T.Tensor((m,), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            acc = T.alloc_l0c((bm, bn), "float32")
            x = T.alloc_shared((rows, bk // 2), "uint8")
            s = T.alloc_shared((rows, cols), fp8)
            y = T.alloc_shared((bk // 32, rows + 1, 32), "uint8")
            table = T.alloc_shared((4096,), "uint8")
            # Split on an NZ row boundary so each piece signals independently.
            first_rows = (bm // 32) * 16
            tail_rows = bm - first_rows
            panel_b = T.alloc_shared((first_rows, rows), "float32")
            panel_a = T.alloc_shared((tail_rows, rows), "float32")
            panels = [panel_b, panel_a]
            output_b = T.view(panel_b, (2 * first_rows, rows), dtype="bfloat16")
            output_a = T.view(panel_a, (2 * tail_rows, rows), dtype="bfloat16")
            outputs = [output_b, output_a]
            sa = T.alloc_shared((count * bm,), "float32")
            sb = T.alloc_shared((rows,), "float32")
            T.annotate_buffer_versions(
                {
                    a: depth,
                    b: depth,
                    acc: 1,
                    x: 2,
                    y: 2,
                    s: 1,
                    panel_b: 1,
                    panel_a: 1,
                    table: 1,
                    sa: 1,
                    sb: 1,
                }
            )
            start = core * bn + sid * rows
            _direct_register_table(table)
            T.copy(Act[origin:end], sa[: end - origin])
            T.copy(Ch[start : start + rows], sb)
            T.copy(GS[start : start + rows, :], s)
            scale = T.view(s, (rows, cols), dtype="uint8")
            # Keep the head of each K loop ahead of the previous
            # panel's vector stores. The remaining handoffs on MTE3 must
            # complete before the next panel can overwrite the same UB.
            with T.Stage(0):
                for u in tuple(range(count)):
                    row = u * bm
                    live = bm if u < count - 1 else end - origin - row
                    for chunk in (0,) if u == 0 else (0, 1):
                        initial = 0 if chunk == 0 else lead
                        length = k // bk if u == 0 else lead if chunk == 0 else k // bk - lead
                        for q in T.Pipelined(length, num_stages=depth):
                            z = q + initial
                            T.copy(
                                A[origin + row : origin + row + live, z * bk : (z + 1) * bk],
                                a[:live, :],
                                l2_cache_ctrl="NORMAL_LV",
                            )
                            T.copy(
                                W[start : start + rows, z * (bk // 2) : (z + 1) * (bk // 2)],
                                x,
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            _register_lookup(x, scale, table, y, rows, bk, z * 2, cols, True, True)
                            T.evaluate(
                                T.call_intrin(
                                    "void",
                                    tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                                    T.access_ptr(b[sid * rows, 0], "w"),
                                    T.access_ptr(y, "r"),
                                    rows,
                                    bk // 2,
                                    bn,
                                    "half",
                                )
                            )
                            T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0)
                        if u > 0 and chunk == 0:
                            for j in (0, 1):
                                off = j * first_rows
                                h = (first_rows, tail_rows)[j]
                                _scale_output(
                                    panels[j], sa, sb, outputs[j], row - bm + off, h, rows, True
                                )
                                T.copy(
                                    outputs[j][:h, :],
                                    D[
                                        origin + row - bm + off : origin + row - bm + off + h,
                                        start : start + rows,
                                    ],
                                )
                    for j in (0, 1):
                        off = j * first_rows
                        h = (first_rows, tail_rows)[j]
                        T.evaluate(
                            T.call_intrin(
                                "void",
                                tilelang.tvm.ir.Op.get("tl.ascend_copy_matrix_cc_to_ub"),
                                T.access_ptr(panels[j], "w"),
                                T.access_ptr(acc[off, 0], "r", extent=(bn - 16) * bm + h * 16),
                                0,
                                bn,
                                h,
                                rows,
                                bm,
                                2,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                1,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                            )
                        )
                        if u == count - 1:
                            _scale_output(panels[j], sa, sb, outputs[j], row + off, h, rows, True)
                            T.copy(
                                outputs[j][:h, :],
                                D[
                                    origin + row + off : origin + row + off + h,
                                    start : start + rows,
                                ],
                            )

    return main


def _compile_sections(m: int, n: int, k: int, depth: int):
    programs = tuple(
        tilelang.compile(
            _section_product(m, n, k, bm, depth, origin, end, 5),
            target="ascend",
            out_idx=[],
            pass_configs={"tl.enable_fast_math": False, "tl.disable_shared_memory_reuse": True},
        )
        for origin, end, bm in _ROW_SECTIONS
    )

    def project(activation, weight, scales, channel, token):
        # Both launches write disjoint, contiguous rows of the same tensor.
        result = torch.empty((m, n), device=activation.device, dtype=torch.bfloat16)
        for program in programs:
            program(activation, weight, scales, channel, token, result)
        return result

    return project


def _serial_panel_product(m: int, n: int, k: int, bm: int, depth: int):
    """Keep the scales in UB until every row panel has been written back."""
    fp8 = "float8_e4m3fn"
    bn, bk = n // 32, 256
    count = -(-m // bm)
    rows, cols = bn // 2, k // 128
    assert bm % 16 == 0 and (count - 1) * bm < m <= count * bm and bm * bn <= 65536
    assert (bm + bn) * bk * depth <= 524288 and k % bk == 0
    assert (
        rows * (cols + bk) + 4096 + 2 * (rows + 1) * bk + 4 * (count * bm + rows + bm * rows)
        <= 244 * 1024
    )

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        W: T.Tensor((n, k // 2), "uint8"),
        GS: T.Tensor((n, cols), fp8),
        Ch: T.Tensor((n,), "float32"),
        Act: T.Tensor((m,), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            acc = T.alloc_l0c((bm, bn), "float32")
            x = T.alloc_shared((rows, bk // 2), "uint8")
            s = T.alloc_shared((rows, cols), fp8)
            y = T.alloc_shared((bk // 32, rows + 1, 32), "uint8")
            table = T.alloc_shared((4096,), "uint8")
            values = T.alloc_shared((bm, rows), "float32")
            result = T.view(values, (bm * 2, rows), dtype="bfloat16")
            sa = T.alloc_shared((count * bm,), "float32")
            sb = T.alloc_shared((rows,), "float32")
            T.annotate_buffer_versions(
                {a: depth, b: depth, acc: 1, x: 2, y: 2, s: 1, values: 1, table: 1, sa: 1, sb: 1}
            )
            start = core * bn + sid * rows
            _direct_register_table(table)
            T.copy(Act, sa[:m])
            T.copy(Ch[start : start + rows], sb)
            T.copy(GS[start : start + rows, :], s)
            scale = T.view(s, (rows, cols), dtype="uint8")
            # A full-height drain is safe on the last panel. Clip the
            # GM load and store to the remaining rows of the call.
            for u in T.serial(count):
                row = u * bm
                live = T.min(bm, m - row)
                T.assume(live > 0 and live <= bm and row + live <= m)
                for z in T.Pipelined(k // bk, num_stages=depth):
                    T.copy(
                        A[row : row + live, z * bk : (z + 1) * bk],
                        a[:live, :],
                        l2_cache_ctrl="NORMAL_LV",
                    )
                    T.copy(
                        W[start : start + rows, z * (bk // 2) : (z + 1) * (bk // 2)],
                        x,
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    _register_lookup(x, scale, table, y, rows, bk, z * 2, cols, True, True)
                    T.evaluate(
                        T.call_intrin(
                            "void",
                            tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                            T.access_ptr(b[sid * rows, 0], "w"),
                            T.access_ptr(y, "r"),
                            rows,
                            bk // 2,
                            bn,
                            "half",
                        )
                    )
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0)
                T.dual_copy(acc, values)
                _scale_output(values, sa, sb, result, row, bm, rows, True)
                T.copy(result[:live, :], D[row : row + live, start : start + rows])

    return main


def _decode_column_product(m: int, n: int, k: int, bm: int, bn: int, bk: int, depth: int):
    """Decode two or four K128 groups per step and drain one column tile per wave."""
    fp8 = "float8_e4m3fn"
    assert bk in (256, 512) and depth in (2, 3, 4)
    rows, cols = bn // 2, k // 128
    assert m <= bm < m + 16 and bm % 16 == 0 and n % (bn * 32) == 0
    assert (bm + bn) * bk * depth <= 524288 and k % bk == 0
    # After the last packed group has reached L1, the scale bytes
    # are no longer needed. In a single wave, the FP32 drain can reuse them.
    shared_scales = (n == 8192 and bm > 32) or (n == 7168 and bm > 64)
    capacity = max(bm, cols // 4) if shared_scales else bm
    if shared_scales:
        assert 32 * bn == n and capacity * 4 >= cols
    metadata = 0 if shared_scales else rows * cols
    assert (
        metadata + rows * bk + 4096 + 2 * (rows + 1) * bk + 4 * (bm + rows + capacity * rows)
        <= 244 * 1024
    )

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        W: T.Tensor((n, k // 2), "uint8"),
        GS: T.Tensor((n, cols), fp8),
        Ch: T.Tensor((n,), "float32"),
        Act: T.Tensor((m,), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            acc = T.alloc_l0c((bm, bn), "float32")
            x = T.alloc_shared((rows, bk // 2), "uint8")
            if not shared_scales:
                s = T.alloc_shared((rows, cols), fp8)
            y = T.alloc_shared((bk // 32, rows + 1, 32), "uint8")
            table = T.alloc_shared((4096,), "uint8")
            values = T.alloc_shared((capacity, rows), "float32")
            result = T.view(values, (capacity * 2, rows), dtype="bfloat16")
            sa = T.alloc_shared((bm,), "float32")
            sb = T.alloc_shared((rows,), "float32")
            versions = {a: depth, b: depth, acc: 1, x: 2, y: 2, values: 1, table: 1, sa: 1, sb: 1}
            if not shared_scales:
                versions[s] = 1
            T.annotate_buffer_versions(versions)
            _direct_register_table(table)
            T.copy(Act, sa[:m])
            if shared_scales:
                source = T.view(values, (1, capacity * rows * 4), dtype=fp8)
                flat = reshape(GS, (n * cols,))
                scale = T.view(source, (1, capacity * rows * 4), dtype="uint8")
            else:
                scale = T.view(s, (rows, cols), dtype="uint8")
            # Each vector core owns half a column tile. Reuse the
            # activation scales and 4096-byte table across all waves.
            for wave in T.serial(n // bn // 32):
                start = (core + wave * 32) * bn + sid * rows
                T.copy(Ch[start : start + rows], sb)
                if shared_scales:
                    T.copy(flat[start * cols : (start + rows) * cols], source[0, : rows * cols])
                else:
                    T.copy(GS[start : start + rows, :], s)
                for z in T.Pipelined(k // bk, num_stages=depth):
                    T.copy(A[:m, z * bk : (z + 1) * bk], a[:m, :], l2_cache_ctrl="NORMAL_LV")
                    T.copy(
                        W[start : start + rows, z * (bk // 2) : (z + 1) * (bk // 2)],
                        x,
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    _register_lookup(
                        x, scale, table, y, rows, bk, z * (bk // 128), cols, True, True
                    )
                    T.evaluate(
                        T.call_intrin(
                            "void",
                            tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                            T.access_ptr(b[sid * rows, 0], "w"),
                            T.access_ptr(y, "r"),
                            rows,
                            bk // 2,
                            bn,
                            "half",
                        )
                    )
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0)
                T.dual_copy(acc, values[:bm, :] if shared_scales else values)
                _scale_output(values, sa, sb, result, 0, bm, rows, True)
                T.copy(result[:m, :], D[:m, start : start + rows])

    return main


def _overlapped_product(
    m: int, n: int, k: int, bn: int, depth: int, split: int, lead: int, paired: bool
):
    """Overlap each BF16 output with the next column wave."""
    waves = 3 if bn == 192 else 2
    assert bn in (112, 128, 192) and n == waves * 32 * bn and k % 256 == 0
    share = _ACTIVATION_ROWS.get((m, n, k), 0)
    # When the AIVs also feed activations, reuse the two output stripes.
    # The MTE3 stores finish before the remaining input handoffs on that
    # pipe, which precede the next FIX write to the same UB addresses.
    full_first = waves == 2 and not share
    bm = -(-m // 16) * 16
    bk = 256
    rows = bn // 2
    cols = k // 128
    assert (bm + bn) * bk * depth <= 524288 and bm * bn * 4 <= 262144
    steps = k // bk
    split_rows = bn in (112, 192)
    width = bn if split_rows else rows
    vm = bm // 2 if split_rows else bm
    head_rows = split // 2 if split_rows else split
    tail_rows = vm - head_rows
    assert split % 16 == 0 and tail_rows > 16 and head_rows != tail_rows
    assert 0 < lead < steps and steps % depth == 0 and waves * rows * cols < 65536
    outputs = (2 if full_first else 1) * vm * width * 4
    meta = 4096 + waves * rows * cols + 4 * (bm + waves * width)
    if share:
        assert waves == 2 and 0 < 2 * share < m and share % 8 == 0
        # Double buffer the raw rows and the pitched NZ slabs.
        meta += 2 * (2 * share + 1) * bk
    assert outputs + meta + 2 * (rows * 128 + (rows + 1) * 256) <= 244 * 1024
    policy = "NORMAL_LV" if bn == 112 or (bn == 192 and m == 257) else None
    fp8 = "float8_e4m3fn"

    @T.macro
    def publish(acc, part, off, nr):
        # Keep complete 192-column rows for three full SIMD vectors per row.
        T.evaluate(
            T.call_intrin(
                "void",
                tilelang.tvm.ir.Op.get("tl.ascend_copy_matrix_cc_to_ub"),
                T.access_ptr(part, "w"),
                T.access_ptr(acc[off, 0], "r", extent=(bn - 16) * bm + nr * 16),
                0,
                bn,
                nr,
                width,
                bm,
                1 if split_rows else 2,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )

    @T.macro
    def drain(panel, dst, sa, channels, D, core, sid, j, off, h):
        r0 = off + sid * h if split_rows else off
        c0 = (core + j * 32) * bn if split_rows else (core + j * 32) * bn + sid * rows
        # Load the complete FP32 row before compressing it in place.
        if width == 192:
            with T.SimdVF():
                mask = T.simd.pset(32)
                f0 = T.simd.vld(channels[j * width])
                f1 = T.simd.vld(channels[j * width + 64])
                f2 = T.simd.vld(channels[j * width + 128])
                for u in T.serial(h):
                    fac = T.simd.vld(sa[r0 + u], "BRC_B32")
                    p0 = T.simd.vmul(T.simd.vmul(T.simd.vld(panel[u, 0]), fac, mask), f0, mask)
                    p1 = T.simd.vmul(T.simd.vmul(T.simd.vld(panel[u, 64]), fac, mask), f1, mask)
                    p2 = T.simd.vmul(T.simd.vmul(T.simd.vld(panel[u, 128]), fac, mask), f2, mask)
                    T.simd.vsts(dst[u, 0], T.simd.vcvt(p0, "bfloat16"), mask, "PK_B32")
                    T.simd.vsts(dst[u, 64], T.simd.vcvt(p1, "bfloat16"), mask, "PK_B32")
                    T.simd.vsts(dst[u, 128], T.simd.vcvt(p2, "bfloat16"), mask, "PK_B32")
        else:
            with T.SimdVF():
                mask = T.simd.pset(32)
                if width > 64:
                    head = T.simd.update_mask(width - 64, 32)
                f0 = T.simd.vld(channels[j * width])
                if width > 64:
                    f1 = T.simd.vld(channels[j * width + width - 64])
                for u in T.serial(h):
                    fac = T.simd.vld(sa[r0 + u], "BRC_B32")
                    p0 = T.simd.vmul(T.simd.vmul(T.simd.vld(panel[u, 0]), fac, mask), f0, mask)
                    if width > 64:
                        p1 = T.simd.vmul(
                            T.simd.vmul(T.simd.vld(panel[u, width - 64]), fac, mask), f1, mask
                        )
                    T.simd.vsts(
                        dst[u, 0],
                        T.simd.vcvt(p0, "bfloat16"),
                        head if width > 64 else mask,
                        "PK_B32",
                    )
                    if width > 64:
                        T.simd.vsts(dst[u, width - 64], T.simd.vcvt(p1, "bfloat16"), mask, "PK_B32")
        T.copy(dst[:h, :], D[r0 : r0 + h, c0 : c0 + width], l2_cache_ctrl="NORMAL_FV")

    # Preserve vector issue order across the K loops. Prepare
    # the next wave's leading weights before waiting on FIX.
    # Resume its reduction without clearing the partial sum.
    @T.macro
    def wave(
        phase: int,
        t,
        A,
        W,
        D,
        a,
        b,
        acc,
        x,
        y,
        scale,
        table,
        sa,
        channels,
        pieces,
        outputs_ub,
        core,
        sid,
        feed=None,
        raw=None,
        nz=None,
        panel=None,
        dst=None,
    ):
        begin = (core + t * 32) * bn + sid * rows
        for seq in (0,) if phase == 0 else (0, 1):
            first = 0 if seq == 0 else lead
            length = steps if phase == 0 else lead if seq == 0 else steps - lead
            for q in T.Pipelined(length, num_stages=depth):
                z = q + first
                if share:
                    T.copy(
                        A[2 * share :, z * bk : (z + 1) * bk],
                        a[2 * share : m, :],
                        l2_cache_ctrl=policy,
                    )
                    T.copy(
                        A[sid * share : (sid + 1) * share, z * bk : (z + 1) * bk],
                        feed,
                        l2_cache_ctrl=policy,
                    )
                else:
                    T.copy(A[:, z * bk : (z + 1) * bk], a[:m, :], l2_cache_ctrl=policy)
                T.copy(
                    W[begin : begin + rows, z * (bk // 2) : (z + 1) * (bk // 2)],
                    x,
                    l2_cache_ctrl="NOTALLOC_KEEP",
                )
                _register_lookup(
                    x,
                    scale,
                    table,
                    y,
                    rows,
                    bk,
                    z * 2 + t * rows * cols,
                    cols,
                    True,
                    paired,
                )
                T.evaluate(
                    T.call_intrin(
                        "void",
                        tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                        T.access_ptr(b[sid * rows, 0], "w"),
                        T.access_ptr(y, "r"),
                        rows,
                        bk // 2,
                        bn,
                        "half",
                    )
                )
                if share:
                    # Scatter each 256-byte row into eight 32-byte planes.
                    # The L1 write skips both the other AIV and the rows
                    # loaded by the Cube, maintaining the full bm pitch.
                    with T.SimdVF():
                        mask = T.simd.pset(8)
                        for rr in T.serial(share):
                            data = T.simd.vld(raw[rr, 0], "NORM_B8")
                            T.simd.vsstb(data, nz[0, rr, 0], (share + 1) << 16, mask)
                    T.evaluate(
                        T.call_intrin(
                            "void",
                            tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                            T.access_ptr(a[sid * share, 0], "w"),
                            T.access_ptr(nz, "r"),
                            share,
                            bk // 2,
                            bm,
                            "half",
                        )
                    )
                T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0)
            if phase > 0 and seq == 0:
                if full_first:
                    drain(panel, dst, sa, channels, D, core, sid, 0, 0, vm)
                else:
                    for j in (0, 1):
                        off = j * split
                        h = (head_rows, tail_rows)[j]
                        drain(
                            pieces[j],
                            outputs_ub[j],
                            sa,
                            channels,
                            D,
                            core,
                            sid,
                            t - 1,
                            off,
                            h,
                        )
        if full_first and phase == 0:
            publish(acc, panel, 0, bm)
        else:
            for j in (0, 1):
                off = j * split
                nr = (split, bm - split)[j]
                publish(acc, pieces[j], off, nr)
                if waves == 2 and phase == 1:
                    h = (head_rows, tail_rows)[j]
                    drain(pieces[j], outputs_ub[j], sa, channels, D, core, sid, t, off, h)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        W: T.Tensor((n, k // 2), "uint8"),
        GS: T.Tensor((n, cols), fp8),
        Ch: T.Tensor((n,), "float32"),
        Act: T.Tensor((m,), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            acc = T.alloc_l0c((bm, bn), "float32")
            if share:
                feed = T.alloc_shared((share, bk), fp8)
                raw = T.view(feed, (share, bk), dtype="uint8")
                nz = T.alloc_shared((bk // 32, share + 1, 32), "uint8")
            x = T.alloc_shared((rows, bk // 2), "uint8")
            s = T.alloc_shared((waves * rows, cols), fp8)
            y = T.alloc_shared((bk // 32, rows + 1, 32), "uint8")
            table = T.alloc_shared((4096,), "uint8")
            if full_first:
                panel = T.alloc_shared((vm, width), "float32")
                dst = T.view(panel, (vm * 2, width), dtype="bfloat16")
            panel_b = T.alloc_shared((head_rows, width), "float32")
            panel_a = T.alloc_shared((tail_rows, width), "float32")
            # Use distinct names for both BF16 views. The sequential UB
            # allocator sorts by name, including the names of these views.
            pieces = [panel_b, panel_a]
            output_b = T.view(panel_b, (2 * head_rows, width), dtype="bfloat16")
            output_a = T.view(panel_a, (2 * tail_rows, width), dtype="bfloat16")
            outputs_ub = [output_b, output_a]
            sa = T.alloc_shared((bm,), "float32")
            channels = T.alloc_shared((waves * width,), "float32")
            versions = {
                a: depth,
                b: depth,
                x: 2,
                y: 2,
                s: 1,
                acc: 1,
                channels: 1,
                sa: 1,
                panel_b: 1,
                panel_a: 1,
            }
            if share:
                versions[feed] = 2
                versions[nz] = 2
            if full_first:
                versions[panel] = 1
            T.annotate_buffer_versions(versions)
            _direct_register_table(table)
            T.copy(Act, sa[:m])
            for w in tuple(range(waves)):
                col = (core + w * 32) * bn
                start = col + sid * rows
                pos = col if split_rows else start
                T.copy(Ch[pos : pos + width], channels[w * width : (w + 1) * width])
                T.copy(GS[start : start + rows, :], s[w * rows : (w + 1) * rows, :])
            scale = T.view(s, (waves * rows, cols), dtype="uint8")
            if waves == 2:
                with T.Stage(0):
                    for t in (0, 1):
                        wave(
                            t,
                            t,
                            A,
                            W,
                            D,
                            a,
                            b,
                            acc,
                            x,
                            y,
                            scale,
                            table,
                            sa,
                            channels,
                            pieces,
                            outputs_ub,
                            core,
                            sid,
                            feed if share else None,
                            raw if share else None,
                            nz if share else None,
                            panel if full_first else None,
                            dst if full_first else None,
                        )
            else:
                for phase in (0, 1):
                    for idx in T.serial(1 if phase == 0 else 2):
                        with T.Stage(0):
                            wave(
                                phase,
                                0 if phase == 0 else idx + 1,
                                A,
                                W,
                                D,
                                a,
                                b,
                                acc,
                                x,
                                y,
                                scale,
                                table,
                                sa,
                                channels,
                                pieces,
                                outputs_ub,
                                core,
                                sid,
                            )
            if waves == 3:
                # Both loop iterations consume the preceding wave, leaving
                # the final pair of stripes for a separate epilogue.
                for j in (0, 1):
                    off = j * split
                    h = (head_rows, tail_rows)[j]
                    drain(pieces[j], outputs_ub[j], sa, channels, D, core, sid, 2, off, h)

    return main


def _prefetch_down_product(m: int, n: int, k: int):
    """Double-buffer the decoded weights and prefetch two packed tiles."""
    cut = _WIDE_ROW_CUTS[m, n, k]
    bn, bk, depth, lead = 224, 256, 4, 2
    # Eight activation slots allow MTE2 to reuse a slot only after
    # the corresponding MTE1 read. Keep four slots for decoded weights.
    a_slots = 8
    bm = m
    rows = bn // 2
    cols = k // 128
    heights = (cut, m - cut)
    va, vb = cut // 2, (m - cut) // 2
    assert n == 32 * bn and k == 72 * bk and m % 16 == 0
    assert (m * a_slots + bn * depth) * bk <= 524288 and m * bn * 4 <= 262144
    assert cut % 16 == 0 and min(va, vb) >= 16 and va * bn * 4 >= rows * cols
    # Three packed input slots permit two loads ahead of each lookup.
    # The NZ weight buffer alternates between two slots.
    ub = (
        (va + vb) * bn * 4 + 4096 + 4 * (m + bn) + (lead + 1) * rows * bk // 2 + 2 * (rows + 1) * bk
    )
    assert ub <= 244 * 1024
    fp8 = _FP8

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        W: T.Tensor((n, k // 2), "uint8"),
        GS: T.Tensor((n, cols), fp8),
        Ch: T.Tensor((n,), "float32"),
        Act: T.Tensor((m,), "float32"),
        D: T.Tensor((m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            acc = T.alloc_l0c((bm, bn), "float32")
            x = T.alloc_shared((rows, bk // 2), "uint8")
            y = T.alloc_shared((bk // 32, rows + 1, 32), "uint8")
            table = T.alloc_shared((4096,), "uint8")
            panel_b = T.alloc_shared((va, bn), "float32")
            panel_a = T.alloc_shared((vb, bn), "float32")
            panels_ub = [panel_b, panel_a]
            results_ub = [
                T.view(panel_b, (va * 2, bn), dtype="bfloat16"),
                T.view(panel_a, (vb * 2, bn), dtype="bfloat16"),
            ]
            sa = T.alloc_shared((bm,), "float32")
            sb = T.alloc_shared((bn,), "float32")
            T.annotate_buffer_versions(
                {a: a_slots, b: depth, x: lead + 1, y: 2, panel_b: 1, panel_a: 1}
            )
            # The first FP32 output stripe also holds group scales.
            # FIX writes it only after the last decoded tile reaches L1
            # and the final matrix product completes.
            flat = reshape(GS, (n * cols,))
            s = T.view(panel_b, (1, va * bn * 4), dtype=fp8)
            _direct_register_table(table)
            T.copy(Act, sa[:m])
            for t in T.Persistent([n // bn], 32, core):
                col = t * bn
                start = col + sid * rows
                T.copy(flat[start * cols : (start + rows) * cols], s[0, : rows * cols])
                scale = T.view(s, (1, va * bn * 4), dtype="uint8")
                T.copy(Ch[col : col + bn], sb)
                for z in T.Pipelined(
                    k // bk, num_stages=depth, annotations={"enable_offset": True}
                ):
                    # AIC and AIV each own one memory transfer task.
                    with T.Stage(0), T.Task():
                        T.copy(A[:, z * bk : (z + 1) * bk], a[:m, :], l2_cache_ctrl="NORMAL_LV")
                    with T.Stage(0), T.Task():
                        T.copy(
                            W[start : start + rows, z * (bk // 2) : (z + 1) * (bk // 2)],
                            x,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    with T.Stage(lead):
                        _register_lookup(x, scale, table, y, rows, bk, z * 2, cols, True, True)
                        T.evaluate(
                            T.call_intrin(
                                "void",
                                tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                                T.access_ptr(b[sid * rows, 0], "w"),
                                T.access_ptr(y, "r"),
                                rows,
                                bk // 2,
                                bn,
                                "half",
                            )
                        )
                        T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0)
                # Publish two independent stripes with the full NZ
                # accumulator pitch. Each AIV takes half of each stripe.
                for j in (0, 1):
                    offset = j * cut
                    seg = heights[j]
                    count = (va, vb)[j]
                    row = offset + sid * count
                    T.evaluate(
                        T.call_intrin(
                            "void",
                            tilelang.tvm.ir.Op.get("tl.ascend_copy_matrix_cc_to_ub"),
                            T.access_ptr(panels_ub[j], "w"),
                            T.access_ptr(acc[offset, 0], "r", extent=(bn - 16) * bm + seg * 16),
                            0,
                            bn,
                            seg,
                            bn,
                            bm,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        )
                    )
                    _scale_wide_row(panels_ub[j], sa, sb, results_ub[j], row, count, bn)
                    T.copy(
                        results_ub[j][:count, :],
                        D[row : row + count, col : col + bn],
                        l2_cache_ctrl="NORMAL_FV",
                    )

    return main


@functools.lru_cache(maxsize=128)
def compile_product(m: int, n: int, k: int, cube_cores: int = 36):
    if cube_cores == 32 and (m, n, k) == (128, 7168, 18432):
        return tilelang.compile(
            _prefetch_down_product(m, n, k),
            target="ascend",
            out_idx=-1,
            pass_configs={"tl.enable_fast_math": False, "tl.disable_shared_memory_reuse": True},
        )
    if cube_cores == 32 and (m, n, k) in _WAVE_PREFIX:
        lead, paired = _WAVE_PREFIX[m, n, k]
        split, depth = _STRIPES[m, n, k]
        bn, bk, slots, _ = config(m, n, k, cube_cores)
        assert bk == 256 and depth == slots
        return tilelang.compile(
            _overlapped_product(m, n, k, bn, depth, split, lead, paired),
            target="ascend",
            out_idx=-1,
            pass_configs={"tl.enable_fast_math": False, "tl.disable_shared_memory_reuse": True},
        )
    panels = _row_panels(m, n, k, cube_cores)
    decoded = _decode_tile(m, n, k, cube_cores)
    if cube_cores == 32 and (m, n, k) == (577, 7168, 18432):
        assert panels == (208, 4, 3, 224)
        return _compile_sections(m, n, k, panels[1])
    if (decoded and (m, n, k) not in _WIDE_ROW_STRIPES) or (panels and (m, n, k) in _SERIAL_PANELS):
        if decoded:
            row_tile = -(-m // 16) * 16
            program = _decode_column_product(m, n, k, row_tile, *decoded)
        elif (m, n, k) in _PANEL_LEAD:
            program = _section_product(m, n, k, panels[0], panels[1], 0, m, _PANEL_LEAD[m, n, k])
        else:
            program = _serial_panel_product(m, n, k, panels[0], panels[1])
        return tilelang.compile(
            program,
            target="ascend",
            out_idx=-1,
            pass_configs={"tl.enable_fast_math": False, "tl.disable_shared_memory_reuse": True},
        )
    if panels:
        return tilelang.compile(
            _rolling_product(m, n, k)
            if (m, n, k) in _ROLLING_PANELS
            else _panel_product(m, n, k, *panels),
            target="ascend",
            out_idx=-1,
            pass_configs={"tl.enable_fast_math": False, "tl.disable_shared_memory_reuse": True},
        )
    bn, bk, stages, drain = config(m, n, k, cube_cores)
    rows = bn // 2
    bm = -(-m // 16) * 16
    cols = k // 128
    output_dtype = "bfloat16" if drain else "float32"
    fp8 = "float8_e4m3fn"
    tiles = -(-n // bn)
    blocks = min(cube_cores, tiles)
    partial = n % bn != 0
    # Keep arithmetic unpacking on the 96-column tail. Its Cube work
    # already overlaps the vector conversion on the long-K projection.
    lookup = cube_cores == 32 and not (partial and bn == 96)
    vector_grid = lookup and not partial and _vector_grid(rows, cols)
    # These decode grids spend most of their time looking up packed
    # weights. Reuse one register table for four 256-value vectors.
    medium = _medium_direct(m, n, k, cube_cores)
    direct = _direct_scale_tile(m, n, k, cube_cores) is not None
    stripes = _two_output_stripes(m, n, k, cube_cores)
    register_table = stripes or (direct and (m, n, k) in _REGISTER_TABLES)
    register_lookup = direct or (
        lookup
        and m <= 64
        and (n, k) in ((7168, 18432), (18432, 7168), (8192, 28672), (28672, 8192))
    )
    halves = _split_drain(m, n, k, cube_cores)
    # The long reduction can hide the transfer from one decoded UB
    # tile behind Cube work. Keep two packed input buffers for MTE2.
    reuse_scales = not direct and _reuse_scale_storage(m, n, k, cube_cores)
    reuse_grid = reuse_scales or (halves and k in (18432, 28672))
    compact = reuse_scales and m > 144
    weight_stages = 1 if reuse_grid and not reuse_scales else stages
    wide_rows = stripes and (m, n, k) in _WIDE_ROW_STRIPES
    split_rows = wide_rows or (drain and cube_cores == 32 and bn in (96, 112))
    # At least one vector must fit each live row in UB. Short batches
    # on the large grids keep their token-count-bounded SIMT epilogue.
    simd = (
        drain
        and cube_cores == 32
        and (
            split_rows
            or halves
            or (rows >= 64 and (m >= 32 or k <= 3584 or (n, k) in ((28672, 8192), (18432, 7168))))
        )
    )
    if halves or (split_rows and not medium):
        bm = -(-m // 32) * 32
    vm = bm // 2 if halves or split_rows else bm
    width = bn if split_rows else rows
    if halves:
        assert vm <= 128 and bn <= 256 and vm < m <= 2 * vm
    if reuse_grid:
        assert vm * width >= 4096
    if reuse_scales:
        assert blocks == tiles and simd and vector_grid
        assert rows * cols % 128 == 0 and vm * width >= rows * cols
    packed_slots = stages
    if direct:
        assert not halves and not partial and drain and bn % 16 == 0 and bk in (256, 512)
        assert rows % 8 == 0 and 2 <= stages <= 4
        # Only L1 needs the full prefetch depth. Keep two decoded
        # buffers so the vector cores can fill the next NZ tile.
        weight_stages = 2
        packed_slots = medium.packed_slots if medium else 2
        assert bm * bn * 4 <= 262144 and (bm + bn) * bk * stages <= 524288
        assert (
            (width in (64, 96, 112, 128, 144) or wide_rows)
            and rows % (1024 // bk) == 0
            and rows * cols < 65536
        )
        simd = True
        # The table is ready before Fixpipe writes the only output
        # tile. With multiple waves the table must survive the drain.
        reuse_grid = tiles <= cube_cores and vm * width >= 4096
        compact = medium.compact if medium else reuse_grid and width in (96, 112, 128)
        if stripes:
            compact = width != 64
        # On the single-wave 272 x 224 tile, the last vector lookup
        # releases the FP32 output slot before Fixpipe overwrites it.
        reuse_scales = medium.share_scales if medium else False
        if reuse_scales:
            assert reuse_grid and compact and rows * cols <= vm * width * 4
        metadata = (4096 if reuse_grid or register_table else 20480) + (
            0 if reuse_scales else ((rows * cols + 31) // 32) * 32
        )
        outputs = vm * width * (4 if compact else 6) + 4 * (bm + width)
        buffers = packed_slots * rows * bk // 2 + weight_stages * (rows + 1) * bk
        assert buffers + metadata + outputs <= (244 if stripes else 214) * 1024
    elif simd:
        assert width in (64, 96, 112, 144)
        assert (bm + bn) * bk * stages <= 512 * 1024 and bm * bn * 4 <= 256 * 1024
        metadata = (2 if compact else 0 if reuse_scales else 3) * rows * cols
        epilogue = vm * width * (4 if compact else 6) + 4 * (bm + width)
        stage_bytes = stages * rows * bk // 2 + weight_stages * (rows + 1) * bk
        assert (4096 if reuse_grid else 20480) + metadata + stage_bytes + epilogue <= 224 * 1024
    stream_weights = k >= 18432 if direct else reuse_grid
    if medium:
        stream_weights = medium.stream_weights
    if stripes:
        stream_weights = True
    keep_activation = medium.retain_activation if medium else stripes and m == 192
    activation_policy = "NORMAL_LV" if keep_activation else None
    cut = _STRIPES[m, n, k][0] if stripes else 0
    first_rows = cut // 2 if split_rows else cut
    last_rows = vm - first_rows
    if stripes:
        assert (
            direct and not reuse_scales and bk == 256 and (width in (64, 96, 112, 128) or wide_rows)
        )
        assert cut % 16 == 0 and 0 < cut < m
        assert first_rows >= 16 and last_rows >= 16 and m > cut + (last_rows if split_rows else 0)
    if partial and drain:
        raise ValueError("the fused epilogue requires complete output columns")

    @T.prim_func
    def main(
        A: T.Tensor((m, k), fp8),
        W: T.Tensor((n, k // 2), "uint8"),
        GS: T.Tensor((n, cols), fp8),
        Ch: T.Tensor((n,), "float32") if drain else None,
        Act: T.Tensor((m,), "float32") if drain else None,
        D: T.Tensor((m, n), output_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2) as (core, sid):
            a = T.alloc_l1((vm if halves else bm, bk), fp8)
            if halves:
                a1 = T.alloc_l1((vm, bk), fp8)
            b = T.alloc_l1((bn, bk), fp8)
            # Both 128 KiB L0C banks share the same decoded B tile.
            acc = T.alloc_l0c((2, 128, 256) if halves else (bm, bn), "float32")
            x = T.alloc_shared((rows, bk // 2), "uint8")
            if not reuse_scales:
                s = T.alloc_shared((rows, cols), fp8)
                if not direct:
                    scale = T.alloc_shared((rows, cols), "uint16" if lookup else "float16")
            y = T.alloc_shared((bk // 32, rows + 1, 32), "uint8")
            versions = {a: stages, b: stages, x: packed_slots, y: weight_stages}
            if not reuse_scales:
                versions[s] = 1
                if not direct:
                    versions[scale] = 1
            if halves:
                versions[a1] = stages
                versions[acc] = 1
            T.annotate_buffer_versions(versions)
            if reuse_grid:
                table = T.alloc_shared((4096,), "uint8")
            elif register_table:
                table = T.alloc_shared((4096,), "uint8")
                _direct_register_table(table)
            elif lookup:
                # Include both lookup buffers in the UB budget above.
                grid = T.alloc_shared((4096,), "float32")
                table = T.alloc_shared((4096,), "uint8")
                build_weight_table(
                    grid, table, direct or (rows * cols < 4096 and bn != 224), direct
                )
            if drain:
                if stripes:
                    panel_b = T.alloc_shared((first_rows, width), "float32")
                    panel_a = T.alloc_shared((last_rows, width), "float32")
                    panels_ub = [panel_b, panel_a]
                    if compact:
                        results_ub = [
                            T.view(panel_b, (first_rows * 2, width), dtype="bfloat16"),
                            T.view(panel_a, (last_rows * 2, width), dtype="bfloat16"),
                        ]
                    else:
                        result_b = T.alloc_shared((first_rows, width), "bfloat16")
                        result_a = T.alloc_shared((last_rows, width), "bfloat16")
                        results_ub = [result_b, result_a]
                else:
                    values = T.alloc_shared((vm, width), "float32")
                    if compact:
                        result = T.view(values, (vm * 2, width), dtype="bfloat16")
                        if not direct:
                            scale = T.alloc_shared((rows * cols,), "uint16")
                    else:
                        result = T.alloc_shared((vm, width), "bfloat16")
                sa = T.alloc_shared((bm if simd else m,), "float32")
                sb = T.alloc_shared((width,), "float32")
                if reuse_grid:
                    # The conversion table is complete before the first
                    # weight lookup. Only then can Fixpipe write values.
                    if register_table:
                        _direct_register_table(table)
                    else:
                        grid = reshape(values, (vm * width,))
                        build_weight_table(grid, table, direct, direct)
                if not (direct and reuse_scales):
                    if simd:
                        T.copy(Act, sa[:m])
                    else:
                        T.copy(Act, sa)
            for t in T.Persistent([tiles], blocks, core):
                col = t * bn
                if partial:
                    # Keep the two AIVs on the same transfer schedule. An
                    # inactive half reads a valid slice, discarded on store.
                    start = T.Select(col + sid * rows >= n, 0, col + sid * rows)
                    count = T.min(rows, n - start)
                else:
                    start = col + sid * rows
                    count = rows
                if direct and reuse_scales:
                    T.copy(Act, sa[:m])
                if reuse_scales:
                    # Grid construction, input scales and the FP32 drain use
                    # the same storage in sequence. The offsets stay live
                    # until the last weight lookup, before the BF16 stores.
                    if not compact:
                        scale = T.view(result, (vm * width,), dtype="uint16")
                    s = T.view(values, (1, vm * width * 4), dtype=fp8)
                    flatgs = reshape(GS, (n * cols,))
                    T.copy(flatgs[start * cols : (start + count) * cols], s[0, : count * cols])
                else:
                    T.copy(GS[start : start + count, :], s[:count, :])
                if direct:
                    scale = T.view(
                        s, (1, vm * width * 4) if reuse_scales else (rows, cols), dtype="uint8"
                    )
                elif reuse_scales:
                    _vector_offsets(s, scale, rows, cols, True, True)
                elif vector_grid:
                    _vector_offsets(s, scale, rows, cols, reuse_grid)
                elif lookup:
                    weight_table_offsets(s, scale, rows, cols)
                else:
                    with T.SimtVF(threads=128):
                        for r, c in T.Parallel(rows, cols):
                            scale[r, c] = T.Cast("float16", s[r, c])
                for z in T.Pipelined(k // bk, num_stages=stages):
                    if halves:
                        T.copy(A[:vm, z * bk : (z + 1) * bk], a)
                        T.copy(A[vm:, z * bk : (z + 1) * bk], a1[: m - vm, :])
                    else:
                        T.copy(
                            A[:, z * bk : (z + 1) * bk], a[:m, :], l2_cache_ctrl=activation_policy
                        )
                    T.copy(
                        W[start : start + count, z * (bk // 2) : (z + 1) * (bk // 2)],
                        x[:count, :],
                        l2_cache_ctrl="NOTALLOC_KEEP" if stream_weights else None,
                    )
                    if register_lookup:
                        _register_lookup(
                            x,
                            scale,
                            table,
                            y,
                            rows,
                            bk,
                            z * (bk // 128),
                            cols,
                            direct,
                            stripes and (bn == 256 or (wide_rows and m != 257)),
                        )
                    elif lookup:
                        lookup_pairs(
                            x,
                            scale,
                            table,
                            y,
                            rows,
                            bk,
                            z * (bk // 128),
                            True,
                            cols if reuse_scales else 0,
                        )
                    else:
                        unpack_pairs(x, scale, y, rows, bk, z * (bk // 128), True)
                    # The post-copy intrinsic counts 16-bit units and emits
                    # a byte-preserving UB->L1 DMA. Each of the bk/32 bursts
                    # transfers one 32-byte C0 block per row, without a cast.
                    T.evaluate(
                        T.call_intrin(
                            "void",
                            tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                            T.access_ptr(b[sid * rows, 0], "w"),
                            T.access_ptr(y, "r"),
                            rows,
                            bk // 2,
                            bn,
                            "half",
                        )
                    )
                    flag = None if partial or stripes else T.Select(z == k // bk - 1, 3, 2)
                    if halves:
                        T.gemm(
                            a,
                            b,
                            acc[0, :vm, :bn],
                            transpose_B=True,
                            clear_accum=z == 0,
                            unit_flag_ctrl=flag,
                        )
                        T.gemm(
                            a1,
                            b,
                            acc[1, :vm, :bn],
                            transpose_B=True,
                            clear_accum=z == 0,
                            unit_flag_ctrl=flag,
                        )
                    else:
                        T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0, unit_flag_ctrl=flag)
                if direct and reuse_scales:
                    T.copy(Ch[start : start + width], sb)
                if stripes:
                    pos = col if split_rows else start
                    T.copy(Ch[pos : pos + width], sb)
                    # Each Fixpipe call publishes an independent buffer.
                    # In row-split mode the two AIVs own consecutive
                    # halves within each stripe and share the channels.
                    for j in (0, 1):
                        offset = j * cut
                        seg = (cut, bm - cut)[j]
                        height = (first_rows, last_rows)[j]
                        row = offset + sid * height if split_rows else offset
                        T.evaluate(
                            T.call_intrin(
                                "void",
                                tilelang.tvm.ir.Op.get("tl.ascend_copy_matrix_cc_to_ub"),
                                T.access_ptr(panels_ub[j], "w"),
                                T.access_ptr(acc[offset, 0], "r", extent=(bn - 16) * bm + seg * 16),
                                0,
                                bn,
                                seg,
                                width,
                                bm,
                                1 if split_rows else 2,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                1,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                            )
                        )
                        if wide_rows:
                            _scale_wide_row(panels_ub[j], sa, sb, results_ub[j], row, height, width)
                        else:
                            _scale_output(
                                panels_ub[j], sa, sb, results_ub[j], row, height, width, compact
                            )
                        T.copy(
                            results_ub[j][:height, :],
                            D[row : row + height, pos : pos + width],
                            l2_cache_ctrl="NORMAL_FV",
                        )
                elif simd:
                    for panel in (1, 0) if halves else (0,):
                        T.dual_copy(
                            acc[panel, :vm, :bn] if halves else acc, values, unit_flag_ctrl=3
                        )
                        row = sid * vm if split_rows else panel * vm
                        pos = col if split_rows else start
                        if not (direct and reuse_scales):
                            T.copy(Ch[pos : pos + width], sb)
                        _scale_output(values, sa, sb, result, row, vm, width, compact)
                        # Both AIVs participate in dual_copy. Only live rows
                        # of the last panel may be written to the output.
                        if row < m:
                            T.copy(
                                result[:vm, :] if compact else result,
                                D[row : row + vm, pos : pos + width],
                                l2_cache_ctrl="NORMAL_FV",
                            )
                elif drain:
                    T.dual_copy(acc, values, unit_flag_ctrl=3)
                    T.copy(Ch[start : start + rows], sb)
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(m, rows):
                            result[i, j] = T.Cast("bfloat16", values[i, j] * sa[i] * sb[j])
                    T.copy(result[:m, :], D[:, start : start + rows])
                else:
                    # The destination bound clips the last N tile. Use
                    # explicit M/FIX events when the drain is partial.
                    T.copy(acc[:m, :], D[:, col : col + bn], unit_flag_ctrl=None if partial else 3)

    # With several N tiles per core, MTE3 can still be draining the
    # previous output while the vector pipeline widens the next scales.
    # The UB budget above already includes both allocations separately.
    options = {"tl.enable_fast_math": False}
    # The lookup table also stays live through every K step.
    if lookup or tiles > blocks:
        options["tl.disable_shared_memory_reuse"] = True
    return tilelang.compile(main, target="ascend", out_idx=-1, pass_configs=options)
