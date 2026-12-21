"""E2M1 expert products with E8M0 or FP32 scales.

Each E2M1 code has an exact E4M3 representation. Cube applies E8M0
scales natively. The 32-core FP32 path instead scales each 32-wide partial
in the vector cores. The 36-core fallback expands both operands to FP32.
"""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout


@lru_cache(maxsize=4)
def repeat_activation_scales(rows: int, k: int):
    """Broadcast one E8M0 byte per 128 values to four adjacent 32-value groups."""
    cores = 64
    assert k % 128 == 0
    total = rows * (k // 128)
    span = total // cores
    assert span % 256 == total % cores == 0 and span * 5 <= 176 * 1024

    @T.prim_func
    def main(S: T.Tensor((total,), "uint8"), D: T.Tensor((total * 4,), "uint8")):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((span,), "uint8")
            y = T.alloc_shared((span * 4,), "uint8")
            T.copy(S[core * span : (core + 1) * span], x)
            with T.SimdVF():
                mask = T.simd.pset(8, "PAT_ALL")
                # Interleaving each vector with itself twice replicates bits
                # without converting the exponents through a floating type.
                for j in T.serial(span // 256):
                    a = T.simd.vld(x[j * 256], "NORM_B8")
                    a0, a1 = T.simd.vintlv(a, a)
                    b0, b1 = T.simd.vintlv(a0, a0)
                    b2, b3 = T.simd.vintlv(a1, a1)
                    T.simd.vsts(y[j * 1024], b0, mask, "NORM_B8")
                    T.simd.vsts(y[j * 1024 + 256], b1, mask, "NORM_B8")
                    T.simd.vsts(y[j * 1024 + 512], b2, mask, "NORM_B8")
                    T.simd.vsts(y[j * 1024 + 768], b3, mask, "NORM_B8")
            T.copy(y, D[core * span * 4 : (core + 1) * span * 4])

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


@T.macro
def _init_fp8_codes(table, register):
    # A byte indexes one pair of exactly representable E4M3 values.
    # Magnitude codes 0 and 1 encode zero and one half. Codes 2..7
    # advance by four E4M3 bit patterns per step, starting at one.
    with T.SimtVF(threads=256):
        for i in T.Parallel(256):
            lo = i % 8
            a = (i // 8 % 2) * 128 + T.Select(lo == 0, 0, T.Select(lo == 1, 48, 48 + lo * 4))
            if register:
                # Repeat the 16 E2M1 codes to fill one vector register.
                table[i] = T.cast(a, "uint8")
            else:
                hi = i // 16 % 8
                b = (i // 128) * 128 + T.Select(hi == 0, 0, T.Select(hi == 1, 48, 48 + hi * 4))
                table[i] = T.cast(a + 256 * b, "uint16")


def inline_activation_scales(rows: int, n: int, k: int, limit: int, cores: int) -> bool:
    """Read raw E8M0 bytes on supported 32-core expert grids."""
    if n != 4096 or k not in (2048, 4096) or cores != 32:
        return False
    if limit:
        return limit in (64, 256) and rows == 32 * limit
    return rows == 4096


@T.macro
def _expand_masked_tile(AS, original, expanded, row, sid, k, resident):
    # SF_K interleaves 16 rows. Both AIVs read the full row group
    # and supply disjoint halves of its scale columns to the Cube.
    T.copy(AS[row : row + 16, :], original)
    with T.SimdVF():
        mask = T.simd.pset(16)
        lane = T.reinterpret(T.simd.vci(T.int16(0), "int16"), "uint16x128")
        low = T.simd.vand(lane, T.simd.vdup(T.uint16(15), "uint16"), mask)
        group = T.simd.vshrs(lane, T.uint16(5), mask)
        base = T.simd.vadd(T.simd.vmuls(low, T.uint16(k // 128), mask), group, mask)
        for h in T.serial(k // 1024):
            if resident:
                ix = T.simd.vadds(base, T.cast(h * 4 + sid * (k // 256), "uint16"), mask)
            else:
                # Each vector covers two K512 slices. The second half
                # skips two input bytes supplied by the other AIV.
                ix = T.simd.vadds(base, T.cast(h * 8 + sid * 2, "uint16"), mask)
                ix = T.simd.vadd(
                    ix,
                    T.simd.vmuls(T.simd.vshrs(group, T.uint16(1), mask), T.uint16(2), mask),
                    mask,
                )
            codes = T.simd.vgather2(original[0, 0], ix, mask)
            word = T.simd.vor(codes, T.simd.vshls(codes, T.uint16(8), mask), mask)
            T.simd.vsts(expanded[h * 8, 0], word, mask, "NORM_B16")


@T.macro
def _copy_masked_scales(sa, expanded, sid, pitch, offset):
    # The L1 layout maps a column to 16 uint16 words. Each AIV
    # transfers pitch/2 columns in 32-byte bursts.
    T.evaluate(
        T.call_intrin(
            "void",
            tilelang.tvm.ir.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
            T.access_ptr(sa[0, sid * (pitch // 2)], "w", extent=8 * pitch),
            T.access_ptr(expanded[offset, 0], "r", extent=8 * pitch),
            0,
            1,
            pitch // 2,
            0,
            0,
        )
    )


@T.macro
def _expand_scale_tile(AS, original, expanded, row, sid, k):
    # An AIV handles 64 rows. In the L1 scale layout, consecutive
    # uint16 words hold pairs of exponent bytes for 16 different rows.
    T.copy(AS[row + sid * 64 : row + (sid + 1) * 64, :], original)
    with T.SimdVF():
        mask = T.simd.pset(16)
        lane = T.reinterpret(T.simd.vci(T.int16(0), "int16"), "uint16x128")
        low = T.simd.vand(lane, T.simd.vdup(T.uint16(15), "uint16"), mask)
        group = T.simd.vshrs(lane, T.uint16(5), mask)
        base = T.simd.vadd(T.simd.vmuls(low, T.uint16(k // 128), mask), group, mask)
        for block in T.serial(4):
            for h in T.serial(k // 512):
                # Lanes 0-15 and 16-31 select the same input bytes.
                # Duplicating each byte inside its word gives four copies.
                ix = T.simd.vadds(base, T.cast(block * (k // 8) + h * 4, "uint16"), mask)
                codes = T.simd.vgather2(original[0, 0], ix, mask)
                word = T.simd.vor(codes, T.simd.vshls(codes, T.uint16(8), mask), mask)
                T.simd.vsts(expanded[block, h * 8, 0], word, mask, "NORM_B16")


@T.macro
def _init_aligned_codes(table):
    # E2M1 magnitudes as E4M3 bytes. Repeat all sixteen signed
    # codes so a byte-wise register lookup can use either nibble.
    with T.SimdVF():
        full = T.simd.pset(32)
        codes0 = T.simd.vdup(T.uint32(0x3C383000), "uint32")
        codes1 = T.simd.vdup(T.uint32(0x4C484440), "uint32")
        neg = T.simd.vdup(T.uint32(0x80808080), "uint32")
        seq = T.reinterpret(T.simd.vci(T.int32(0), "int32"), "uint32x64")
        even = T.simd.vand(seq, T.simd.vdup(T.uint32(1), "uint32"), full)
        positive = T.simd.vand(seq, T.simd.vdup(T.uint32(2), "uint32"), full)
        mag = T.simd.vsel(codes0, codes1, T.simd.vcmps(even, T.uint32(0), full, op="eq"))
        data = T.simd.vsel(
            mag, T.simd.vor(mag, neg, full), T.simd.vcmps(positive, T.uint32(0), full, op="eq")
        )
        T.simd.vsts(table[0], data, full)


@T.macro
def _gather_weight_scales(raw_scales, packed, sb, sid, offset):
    # Each uint16 contains two E8M0 bytes. SF_K needs the 16 rows
    # of one scale column together, then the next scale column.
    with T.SimdVF():
        mask = T.simd.pset(16)
        lane = T.reinterpret(T.simd.vci(T.int16(0), "int16"), "uint16x128")
        rowid = T.simd.vand(lane, T.simd.vdup(T.uint16(15), "uint16"), mask)
        sfcol = T.simd.vshrs(lane, T.uint16(4), mask)
        base = T.simd.vadd(T.simd.vmuls(rowid, T.uint16(64), mask), sfcol, mask)
        for group in T.serial(8):
            index = T.simd.vadds(base, T.cast(group * 1024 + offset * 8, "uint16"), mask)
            data = T.simd.vgather2(raw_scales[0, 0], index, mask)
            T.simd.vsts(packed[group, 0], data, mask, "NORM_B16")
    T.evaluate(
        T.call_intrin(
            "void",
            tilelang.tvm.ir.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
            T.access_ptr(sb[sid * 128, 0], "w", extent=1024),
            T.access_ptr(packed[0, 0], "r", extent=1024),
            0,
            1,
            64,
            0,
            0,
        )
    )


@lru_cache(maxsize=16)
def product(e: int, rows: int, n: int, k: int, limit: int, cores: int = 36):
    """Each pair of vector cores decodes its own packed weight tile directly into L1."""
    bm = 16 if limit else 128
    register = cores == 32
    # The shortest masked down projection benefits from three narrow
    # transfers. Larger slabs use a pair of wider column tiles.
    wide = register and (limit, k) != (64, 2048)
    bn, stages = (256, 2) if wide else (128, 3)
    bk = 512
    # The 4K aligned projection revisits activation rows over sixteen
    # column tiles. Keep a third activation tile in L1 and stream the
    # packed weights without displacing these rows in L2.
    inline = inline_activation_scales(rows, n, k, limit, cores)
    short = inline and not limit
    masked = inline and limit > 0
    # For 4096-wide aligned inputs each vector core can stage all 128
    # weight scale rows and gather the eight K slices as the Cube runs.
    gather_weights = short and k == 4096
    window = 16 if gather_weights else 8 if short else 4
    # The 2048-wide reduction uses four slots for 256-element weights
    # and five for activations. The longer reduction favors 512-wide reads.
    paired_rows = short and k == 2048
    if paired_rows:
        bk, stages = 256, 4
    a_stages = (5 if paired_rows else 3) if short else stages
    col_stride = 5 if short else 1
    # Alternate between the two 128 KiB accumulator tiles while Fixpipe
    # writes out the preceding full tile. Masked rows use explicit events.
    double = register and not limit
    acc_shape = (2, bm, bn) if double else (bm, bn)
    assert (2 if double else 1) * bm * bn * 4 <= 256 * 1024
    sf = bk // 64
    # The masked 4096-wide reduction reuses a whole scale grid in L1
    # for eight input tiles. Each uint16 holds two E8M0 scale bytes.
    resident = register and limit > 0 and k == 4096
    pitch = k // 64 if resident else sf
    versions = 1 if resident else stages
    mt, nt = rows // bm, n // bn
    if limit:
        assert rows == e * limit
    else:
        assert rows % (window * bm) == 0
    af = "float8_e4m3fn"
    vn = bn // 2
    assert limit % bm == n % bn == k % bk == bk % 256 == 0
    assert (bm * a_stages + bn * stages) * bk + (bm + bn) * 2 * pitch * versions <= 524288
    # The packed bytes and expanded NZ planes live together in UB.
    ub = (vn * (bk // 2) + (vn + 1) * bk) * stages + (256 if register else 512)
    if short:
        blocks_per_row = cores // window
        waves = nt // blocks_per_row
        assert blocks_per_row * waves == nt and waves % 2 == 0
        ub += 64 * (k // 128) * 5
        assert ub <= 214 * 1024
    if masked:
        ub += 16 * (k // 128) * 3
        assert ub <= 214 * 1024
    assert ub <= (232 if register else 176) * 1024

    if gather_weights:
        assert vn == 128 and sf == 8 and stages == 2
        # SIMD only. The packed SF_K slice is double buffered.
        ub += 2 * vn * (k // 64 + stages * sf)
        assert ub <= 232 * 1024

    @T.macro
    def multiply(
        A,
        W,
        AS,
        BS,
        a,
        b,
        sa,
        sb,
        acc,
        table,
        x,
        y,
        g,
        row,
        col,
        start,
        sid,
        bank,
        expanded,
        raw_scales,
        packed,
    ):
        if resident:
            if masked:
                _copy_masked_scales(sa, expanded, sid, pitch, 0)
            else:
                T.copy(AS[row : row + bm, :], sa)
            T.copy(BS[g, col : col + bn, :], sb)
        for z in T.Pipelined(k // bk, num_stages=a_stages):
            T.copy(A[row : row + bm, z * bk : (z + 1) * bk], a)
            if not resident:
                if short:
                    # Four 16-row groups per AIV, with one 32-byte burst
                    # per scale column. Skip unused K columns between groups.
                    T.evaluate(
                        T.call_intrin(
                            "void",
                            tilelang.tvm.ir.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
                            T.access_ptr(sa[sid * 64, 0], "w", extent=64 * sf),
                            T.access_ptr(
                                expanded[0, z * sf, 0],
                                "r",
                                extent=3 * (k // 64) * 16 + sf * 16,
                            ),
                            0,
                            4,
                            sf,
                            k // 64 - sf,
                            0,
                        )
                    )
                elif masked:
                    _copy_masked_scales(sa, expanded, sid, sf, z * sf // 2)
                else:
                    T.copy(AS[row : row + bm, z * sf : (z + 1) * sf], sa)
                if gather_weights:
                    _gather_weight_scales(raw_scales, packed, sb, sid, z)
                else:
                    T.copy(BS[g, col : col + bn, z * sf : (z + 1) * sf], sb)
            T.copy(
                W[g, start : start + vn, z * (bk // 2) : (z + 1) * (bk // 2)],
                x,
                l2_cache_ctrl="NOTALLOC_KEEP" if short or (masked and k == 2048) else None,
            )
            if register:
                # Each 256-byte load holds either two consecutive 256-wide
                # weight rows or one 512-wide row. Scatter them into separate
                # rows or adjacent K planes after unpacking their nibbles.
                with T.SimdVF():
                    mask8 = T.simd.pset(8, "PAT_ALL")
                    if gather_weights:
                        codes = T.reinterpret(T.simd.vld(table[0]), "uint8x256")
                    else:
                        codes = T.simd.vld(table[0], "NORM_B8")
                    fifteen = T.simd.vdup(T.uint8(15), "uint8")
                    for r in T.serial(vn // 2 if paired_rows else vn):
                        raw = T.simd.vld(x[r * 2 if paired_rows else r, 0], "NORM_B8")
                        lo = T.simd.vselr(codes, T.simd.vand(raw, fifteen, mask8))
                        hi = T.simd.vselr(codes, T.simd.vshrs(raw, 4, mask8))
                        p0, p1 = T.simd.vintlv(lo, hi)
                        T.simd.vsstb(
                            p0,
                            y[0, r * 2 if paired_rows else r, 0],
                            (vn + 1) << 16,
                            mask8,
                        )
                        if paired_rows:
                            T.simd.vsstb(p1, y[0, r * 2 + 1, 0], (vn + 1) << 16, mask8)
                        else:
                            T.simd.vsstb(p1, y[8, r, 0], (vn + 1) << 16, mask8)
            else:
                with T.SimdVF():
                    u16 = T.simd.pset(16)
                    u8 = T.simd.pset(8)
                    mask = T.simd.vdup(T.uint16(255), "uint16")
                    for j in T.serial(vn * (bk // 256)):
                        r = j // (bk // 256)
                        h = j % (bk // 256)
                        raw = T.simd.vld(x[r, h * 128], "UNPK_B8")
                        ix = T.simd.vand(T.reinterpret(raw, "uint16x128"), mask, u16)
                        value = T.simd.vgather2(table[0], ix, u16)
                        T.simd.vsstb(
                            T.reinterpret(value, "uint8x256"),
                            y[h * 8, r, 0],
                            (vn + 1) << 16,
                            u8,
                        )
            # Each of the bk/32 planes has one padding row in
            # UB. The descriptor counts 16-bit words and emits
            # byte copies into the two halves of one NZ tile.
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
            T.gemm_blockscaled(
                a,
                b,
                acc[bank, :, :] if double else acc,
                sa[:, z * sf : (z + 1) * sf] if resident else sa,
                sb[:, z * sf : (z + 1) * sf] if resident else sb,
                transpose_B=True,
                clear_accum=z == 0,
                unit_flag_ctrl=None if limit else T.Select(z == k // bk - 1, 3, 2),
            )

    @T.prim_func
    def main(
        A: T.Tensor((rows, k), af),
        W: T.Tensor((e, n, k // 2), "uint8"),
        AS: T.Tensor((rows, k // 128), "uint8") if inline else T.Tensor((rows, k // 64), "uint16"),
        BS: T.Tensor((e, n, k // 64), "uint16"),
        meta: T.Tensor((e if limit else rows,), "int32"),
        D: T.Tensor((rows, n), "bfloat16"),
    ):
        with T.MixedKernel(cores, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), af)
            b = T.alloc_l1((bn, bk), af)
            sa = T.alloc_l1((bm, pitch), "uint16")
            sb = T.alloc_l1((bn, pitch), "uint16")
            acc = T.alloc_l0c(acc_shape, "float32")
            if gather_weights:
                table = T.alloc_shared((64,), "uint32")
            else:
                table = T.alloc_shared((256,), "uint8" if register else "uint16")
            if gather_weights:
                raw_scales = T.alloc_shared((vn, k // 64), "uint16")
                packed = T.alloc_shared((8, 128), "uint16")
            x = T.alloc_shared((vn, bk // 2), "uint8")
            y = T.alloc_shared((bk // 32, vn + 1, 32), "uint8")
            slots = {
                a: a_stages,
                b: stages,
                sa: versions,
                sb: versions,
                x: stages,
                y: stages,
                table: 1,
            }
            if inline:
                original = T.alloc_shared((16 if masked else 64, k // 128), "uint8")
                expanded = T.alloc_shared((k // 128, 16) if masked else (4, k // 64, 16), "uint16")
                slots[original] = 1
                slots[expanded] = 1
            if gather_weights:
                slots[raw_scales] = 1
                slots[packed] = stages
            T.annotate_buffer_versions(slots)
            if gather_weights:
                _init_aligned_codes(table)
            else:
                _init_fp8_codes(table, register)
            if limit:
                for task in T.Persistent([e * (n // bn)], cores, core):
                    g = task // (n // bn)
                    col = task % (n // bn) * bn
                    start = col + sid * vn
                    active = T.max(0, T.min(limit, meta[g]))
                    if active > 0:
                        for t in T.serial(T.ceildiv(active, bm)):
                            row = g * limit + t * bm
                            live = T.min(bm, active - t * bm)
                            T.assume(row >= 0 and row + bm <= rows and live >= 1 and live <= bm)
                            if masked:
                                _expand_masked_tile(AS, original, expanded, row, sid, k, resident)
                            multiply(
                                A,
                                W,
                                AS,
                                BS,
                                a,
                                b,
                                sa,
                                sb,
                                acc,
                                table,
                                x,
                                y,
                                g,
                                row,
                                col,
                                start,
                                sid,
                                0,
                                expanded if masked else None,
                                None,
                                None,
                            )
                            T.copy(acc, D[row : row + live, col : col + bn])
            elif short:
                # Keep the scale layout in UB across consecutive column tiles.
                # Aligned metadata is constant across each 128-row tile.
                for t in T.Persistent([mt * blocks_per_row], cores, core):
                    row = (t // cores * window + t % window) * bm
                    g = meta[row]
                    if g >= 0 and g < e:
                        T.assume(g >= 0 and g < e)
                        _expand_scale_tile(AS, original, expanded, row, sid, k)
                        for wave in T.serial(waves):
                            col = (core // window + wave * blocks_per_row) * col_stride % nt * bn
                            start = col + sid * vn
                            bank = wave % 2
                            if gather_weights:
                                T.copy(BS[g, start : start + vn, :], raw_scales)
                            multiply(
                                A,
                                W,
                                AS,
                                BS,
                                a,
                                b,
                                sa,
                                sb,
                                acc,
                                table,
                                x,
                                y,
                                g,
                                row,
                                col,
                                start,
                                sid,
                                bank,
                                expanded,
                                raw_scales if gather_weights else None,
                                packed if gather_weights else None,
                            )
                            T.copy(
                                acc[bank, :, :],
                                D[row : row + bm, col : col + bn],
                                unit_flag_ctrl=3,
                            )
            else:
                # Each aligned run uses one expert for at least 128 rows.
                # Adjacent cores visit the same column on consecutive row tiles.
                for task in T.Persistent([mt * nt], cores, core):
                    row = (task // (nt * window) * window + task % window) * bm
                    col = task // window % nt * bn
                    start = col + sid * vn
                    bank = task // cores % 2
                    g = meta[row]
                    if g >= 0 and g < e:
                        T.assume(g >= 0 and g < e)
                        multiply(
                            A,
                            W,
                            AS,
                            BS,
                            a,
                            b,
                            sa,
                            sb,
                            acc,
                            table,
                            x,
                            y,
                            g,
                            row,
                            col,
                            start,
                            sid,
                            bank,
                            None,
                            None,
                            None,
                        )
                        if double:
                            T.copy(
                                acc[bank, :, :],
                                D[row : row + bm, col : col + bn],
                                unit_flag_ctrl=3,
                            )
                        else:
                            T.copy(acc, D[row, col], unit_flag_ctrl=3)

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


@T.macro
def _scale_power(value, exponent, twice_bias, mask, magnitude=None):
    # For a normal scale with unbiased exponent e, extract the power
    # 2**floor(e/2) and a signed residual. The shift operates on the
    # magnitude bits before masking off the mantissa. Adding half the
    # FP32 bias restores a biased exponent. The two powers multiply
    # without overflow, even if multiplying the original scales would
    # overflow before the 32-term dot product enters the calculation.
    if magnitude is None:
        bits = T.reinterpret(T.simd.vabs(value, mask), "uint32x64")
    else:
        # Clear only the sign bit for exponent extraction. The residual
        # multiplication below still uses the original signed scale.
        bits = T.simd.vand(T.reinterpret(value, "uint32x64"), magnitude, mask)
    root = T.simd.vadds(T.simd.vshrs(bits, T.uint32(1), mask), T.uint32(0x1FC00000), mask)
    power = T.simd.vand(root, exponent, mask)
    inv = T.reinterpret(T.simd.vsub(twice_bias, power, mask), "float32x64")
    return power, inv


@T.macro
def _split_fp32_scale(value, exponent, twice_bias, mask):
    power, inv = _scale_power(value, exponent, twice_bias, mask)
    return T.reinterpret(power, "float32x64"), T.simd.vmul(value, inv, mask)


@lru_cache(maxsize=1)
def masked_block_product():
    """Contract unscaled E4M3 rows with exactly expanded E2M1 codes on 32 Cubes."""
    unroll = 4
    bm, bn, bk = 16, 128, 256
    e, m, n, k = 32, 256, 4096, 4096
    vn = bn // 2
    codes = "float8_e4m3fn"
    chunks, bundle, stages, pad = bk // 32, 8, 4, 8
    assert chunks == bundle and k % bk == 0 and vn == 64
    assert (bm + bn) * bk * stages <= 524288
    assert 2 * max(bm, bn) * bk <= 65536 and bm * bn * 4 * chunks <= 262144
    # A power-of-two ring restarts at the same slot for all 16-step
    # K sweeps, including those after empty or partly filled experts.
    # The scatter stride is in 32-byte blocks. Leave the same gap
    # at the end of each NZ plane in both UB slots. MTE3 skips it.
    nz_gap = 9
    raw_slots = 4
    unpack = 256 + raw_slots * vn * (bk // 2) + 2 * (vn + nz_gap) * bk
    # Start loading the next nonempty expert's weight scales while
    # the vector pipe finishes the current expert. Its rows all share
    # the same set of scale factors.
    scale_slots = 2
    scales = 4 * (scale_slots * vn * (k // 32 + pad) + 3 * bm * (k // 128))
    outputs = bm * vn * (8 * chunks + 6)
    assert unpack + scales + outputs <= 214 * 1024

    @T.macro
    def update(values, hi_a, lo_a, factors, running, dst, live, z, init, commit):
        # Each 128-wide activation group covers four K32 weight scales.
        # Keep the original FP32 operation order. The first and last steps
        # elide one pair of reads and writes of the running sums each.
        for base in tuple(range(0, chunks, bundle)):
            with T.SimdVF():
                mask = T.simd.pset(32)
                exponent = T.simd.vdup(T.uint32(0x7F800000), "uint32")
                twice_bias = T.simd.vdup(T.uint32(0x7F000000), "uint32")
                lower = T.simd.alloc_local(bundle, "float32")
                upper = T.simd.alloc_local(bundle, "float32")
                result = T.simd.alloc_local(1, "float32")
                # Each 32-byte block holds the eight scales for one channel.
                # vgatherb consumes the first eight byte offsets and returns
                # eight rows. Three deinterleaves turn 64 such rows into
                # eight vectors, one per successive K32 partial product.
                ids = T.simd.vci(T.int32(0), "int32")
                offsets = T.reinterpret(
                    T.simd.vmuls(ids, T.int32(4 * (k // 32 + pad)), mask), "uint32x64"
                )
                x0 = T.simd.vgatherb(factors[0, z * chunks], offsets, mask)
                x1 = T.simd.vgatherb(factors[8, z * chunks], offsets, mask)
                x2 = T.simd.vgatherb(factors[16, z * chunks], offsets, mask)
                x3 = T.simd.vgatherb(factors[24, z * chunks], offsets, mask)
                x4 = T.simd.vgatherb(factors[32, z * chunks], offsets, mask)
                x5 = T.simd.vgatherb(factors[40, z * chunks], offsets, mask)
                x6 = T.simd.vgatherb(factors[48, z * chunks], offsets, mask)
                x7 = T.simd.vgatherb(factors[56, z * chunks], offsets, mask)
                a0, a1 = T.simd.vdintlv(x0, x1)
                a2, a3 = T.simd.vdintlv(x2, x3)
                a4, a5 = T.simd.vdintlv(x4, x5)
                a6, a7 = T.simd.vdintlv(x6, x7)
                b0, b2 = T.simd.vdintlv(a0, a2)
                b1, b3 = T.simd.vdintlv(a1, a3)
                b4, b6 = T.simd.vdintlv(a4, a6)
                b5, b7 = T.simd.vdintlv(a5, a7)
                # Each deinterleave gives the scales of two groups four
                # positions apart. Split both immediately, then visit the
                # resulting pairs in the original K32 accumulation order.
                magnitude = T.simd.vdup(T.uint32(0x7FFFFFFF), "uint32")
                for pair in (0, 1, 2, 3):
                    first, second = T.simd.vdintlv((b0, b1, b2, b3)[pair], (b4, b5, b6, b7)[pair])
                    for half in (0, 1):
                        h = pair + half * 4
                        cv = (first, second)[half]
                        power, inv = _scale_power(cv, exponent, twice_bias, mask, magnitude)
                        upper[h] = T.reinterpret(power, "float32x64")
                        lower[h] = T.simd.vmul(cv, inv, mask)
                partial = T.simd.alloc_local(4, "float32")
                for r in T.serial(live):
                    if init:
                        result[0] = T.simd.vdup(0.0, "float32", mask)
                    else:
                        result[0] = T.simd.vld(running[r, 0])
                    # Keep the running sum in one register across both
                    # K128 groups. Each has its own activation scale.
                    for group in tuple(range(bundle // 4)):
                        a_low = T.simd.vld(lo_a[r, z * 2 + base // 4 + group], "BRC_B32")
                        a_high = T.simd.vld(hi_a[r, z * 2 + base // 4 + group], "BRC_B32")
                        # Issue the four independent loads together.
                        for lane in tuple(range(4)):
                            h = group * 4 + lane
                            partial[lane] = T.simd.vld(values[base + h][r, 0])
                        for lane in tuple(range(4)):
                            h = group * 4 + lane
                            val = T.simd.vmul(
                                T.simd.vmul(partial[lane], lower[h], mask),
                                a_low,
                                mask,
                            )
                            scale = T.simd.vmul(a_high, upper[h], mask)
                            T.simd.vmula(result[0], val, scale, mask)
                    if commit:
                        T.simd.vsts(
                            dst[r, 0], T.simd.vcvt(result[0], "bfloat16"), mask, dist="PK_B32"
                        )
                    else:
                        T.simd.vsts(running[r, 0], result[0], mask)

    @T.prim_func
    def main(
        A: T.Tensor((e, m, k), codes),
        SA: T.Tensor((e, m, k // 128), "float32"),
        W: T.Tensor((e, n, k // 2), "uint8"),
        SB: T.Tensor((e, n, k // 32), "float32"),
        sizes: T.Tensor((e,), "int32"),
        D: T.Tensor((e, m, n), "bfloat16"),
    ):
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), codes)
            b = T.alloc_l1((bn, bk), codes)
            left = T.alloc_l0a((bm, bk), codes)
            right = T.alloc_l0b((bn, bk), codes)
            part = [T.alloc_l0c((bm, bn), "float32") for _ in range(chunks)]
            values = [T.alloc_shared((bm, vn), "float32") for _ in range(chunks)]
            running = T.alloc_shared((bm, vn), "float32")
            dst = T.alloc_shared((bm, vn), "bfloat16")
            raw = T.alloc_shared((vn, bk // 2), "uint8")
            nz = T.alloc_shared((bk // 32, vn + nz_gap, 32), "uint8")
            table = T.alloc_shared((256,), "uint8")
            factors = T.alloc_shared((vn, k // 32 + pad), "float32")
            act = T.alloc_shared((bm, k // 128), "float32")
            hi_a = T.alloc_shared((bm, k // 128), "float32")
            lo_a = T.alloc_shared((bm, k // 128), "float32")
            versions = {
                hi_a: 1,
                lo_a: 1,
                a: stages,
                b: stages,
                raw: raw_slots,
                nz: 2,
                table: 1,
                act: 1,
                factors: scale_slots,
                running: 1,
                dst: 1,
            }
            versions[left] = 2
            versions[right] = 2
            for buf in part:
                versions[buf] = 1
            for buf in values:
                versions[buf] = 2
            T.annotate_buffer_versions(versions)
            word_table = T.view(table, (64,), dtype="uint32")
            _init_aligned_codes(word_table)
            for task in T.Persistent([e * (n // bn)], 32, core):
                g = task // (n // bn)
                col = task % (n // bn) * bn
                start = col + sid * vn
                active = T.max(0, T.min(m, sizes[g]))
                if active > 0:
                    # Space the starts of consecutive 32-byte scale blocks across UB banks.
                    T.copy(SB[g, start : start + vn, :], factors[:, : k // 32])
                    for t in T.serial(T.ceildiv(active, bm)):
                        row = t * bm
                        live = T.min(bm, active - row)
                        T.assume(live > 0 and live <= bm and row >= 0 and row + bm <= m)
                        T.copy(SA[g, row : row + live, :], act[:live, :])
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            exponent = T.simd.vdup(T.uint32(0x7F800000), "uint32")
                            twice_bias = T.simd.vdup(T.uint32(0x7F000000), "uint32")
                            # One 64-lane vector covers two activation scale rows.
                            # For odd counts, its unused half stays inside the tile.
                            for q in T.serial(T.ceildiv(live, 2)):
                                av = T.simd.vld(act[q * 2, 0])
                                high_a, low_a = _split_fp32_scale(av, exponent, twice_bias, mask)
                                T.simd.vsts(hi_a[q * 2, 0], high_a, mask)
                                T.simd.vsts(lo_a[q * 2, 0], low_a, mask)
                        for z in T.Pipelined(
                            k // bk,
                            num_stages=stages,
                            annotations={"enable_offset": True},
                        ):
                            with T.Stage(0), T.Task():
                                T.copy(
                                    A[g, row : row + live, z * bk : (z + 1) * bk],
                                    a[:live, :],
                                )
                            with T.Stage(0), T.Task():
                                T.copy(
                                    W[
                                        g,
                                        start : start + vn,
                                        z * (bk // 2) : (z + 1) * (bk // 2),
                                    ],
                                    raw,
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                            # A 256-byte load covers two rows of packed weights.
                            # Interleave the exact low/high E4M3 codes in K order.
                            with T.Stage(1):
                                with T.SimdVF():
                                    u8 = T.simd.pset(8)
                                    lookup = T.simd.vld(table[0], "NORM_B8")
                                    for i in T.serial(vn // (2 * unroll)):
                                        for j in tuple(range(unroll)):
                                            pair = i * unroll + j
                                            data = T.simd.vld(raw[2 * pair, 0], "NORM_B8")
                                            # The register table repeats every 16 codes, so
                                            # the high nibble does not affect the low lookup.
                                            high = T.simd.vshrs(data, 4, u8)
                                            low_codes = T.simd.vselr(lookup, data)
                                            high_codes = T.simd.vselr(lookup, high)
                                            first, second = T.simd.vintlv(low_codes, high_codes)
                                            T.simd.vsstb(
                                                first,
                                                nz[0, 2 * pair, 0],
                                                (vn + nz_gap) << 16,
                                                u8,
                                            )
                                            T.simd.vsstb(
                                                second,
                                                nz[0, 2 * pair + 1, 0],
                                                (vn + nz_gap) << 16,
                                                u8,
                                            )
                                # Each subblock owns 64 rows on every K32 plane.
                                # The L1 destination keeps the full 128-row pitch.
                                T.evaluate(
                                    T.call_intrin(
                                        "void",
                                        tilelang.tvm.ir.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
                                        T.access_ptr(
                                            b[sid * vn, 0],
                                            "w",
                                            extent=((bk // 32 - 1) * bn + vn) * 32,
                                        ),
                                        T.access_ptr(nz, "r", extent=(vn + nz_gap) * bk),
                                        0,
                                        bk // 32,
                                        vn,
                                        nz_gap,
                                        bn - vn,
                                    )
                                )
                            # Load the entire K tile before issuing any MAD.
                            # The K planes occupy bm*32 and bn*32 bytes in
                            # L0A and L0B. Each partial has its own L0C tile.
                            with T.Stage(2):
                                T.copy(a, left)
                                T.copy(b, right)
                                for base in tuple(range(0, chunks, bundle)):
                                    for j in tuple(range(bundle)):
                                        u = base + j
                                        T.evaluate(
                                            T.call_intrin(
                                                "void",
                                                tilelang.tvm.ir.Op.get("tl.ascend_mad"),
                                                T.access_ptr(part[u], "w"),
                                                T.access_ptr(left[0, u * 32], "r", extent=bm * 32),
                                                T.access_ptr(
                                                    right[0, u * 32],
                                                    "r",
                                                    extent=bn * 32,
                                                ),
                                                bm,
                                                32,
                                                bn,
                                                0,
                                                1,
                                                0,
                                                T.bool(True),
                                            )
                                        )
                                        T.dual_copy(part[u], values[u])
                            with T.Stage(3):
                                if z == 0:
                                    update(
                                        values,
                                        hi_a,
                                        lo_a,
                                        factors,
                                        running,
                                        dst,
                                        live,
                                        z,
                                        True,
                                        False,
                                    )
                                elif z == k // bk - 1:
                                    update(
                                        values,
                                        hi_a,
                                        lo_a,
                                        factors,
                                        running,
                                        dst,
                                        live,
                                        z,
                                        False,
                                        True,
                                    )
                                else:
                                    update(
                                        values,
                                        hi_a,
                                        lo_a,
                                        factors,
                                        running,
                                        dst,
                                        live,
                                        z,
                                        False,
                                        False,
                                    )
                        T.copy(dst[:live, :], D[g, row : row + live, start : start + vn])

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


@lru_cache(maxsize=2)
def masked_fp32_product(cores: int = 36):
    """Stream arbitrary FP32-scaled weights directly into the Cube input.

    Two vector cores each produce 64 columns. The extra UB row is the
    pitch gap used by the compact NZ scatter and its L1 transfer. Only
    the last tile's valid rows are copied to the caller's output.
    """
    bn, bk, stages = 128, 128, 3
    groups, m, n, k, bm = 32, 256, 4096, 4096, 16
    rows = bn // 2
    cols = k // 32

    @T.prim_func
    def main(
        A: T.Tensor((groups, m, k), "float32"),
        W: T.Tensor((groups, n, k // 2), "uint8"),
        S: T.Tensor((groups, n, cols), "float32"),
        sizes: T.Tensor((groups,), "int32"),
        D: T.Tensor((groups, m, n), "bfloat16"),
    ):
        with T.MixedKernel(cores, sids=2) as (bx, sid):
            a = T.alloc_l1((bm, bk), "float32")
            b = T.alloc_l1((bn, bk), "float32")
            acc = T.alloc_l0c((bm, bn), "float32")
            packed = T.alloc_shared((rows, bk // 2), "uint8")
            factor = T.alloc_shared((rows, cols), "float32")
            out = T.alloc_shared((rows + 1, bk), "float32")
            T.annotate_layout({out: make_ascend_compact_nz_layout(out)})
            T.annotate_buffer_versions(
                {a: stages, b: stages, packed: stages, factor: 1, out: stages}
            )
            # Replicate the sixteen E2M1 values to fill a SIMD register.
            # The nibble index below always selects one of the first sixteen.
            lut = T.alloc_shared((64,), "float32")
            with T.SimtVF(threads=64):
                for q in T.Parallel(64):
                    mag = q % 8
                    x = T.Select(
                        mag <= 4,
                        T.cast(mag, "float32") * 0.5,
                        T.Select(mag == 5, 3.0, T.Select(mag == 6, 4.0, 6.0)),
                    )
                    lut[q] = T.Select(q % 16 >= 8, -x, x)
            for task in T.Persistent([groups * (n // bn)], cores, bx):
                g = task // (n // bn)
                col = task % (n // bn) * bn
                start = col + sid * rows
                active = T.min(m, T.max(0, sizes[g]))
                if active > 0:
                    T.copy(S[g, start : start + rows, :], factor)
                    for t in T.serial(T.ceildiv(active, bm)):
                        firstrow = t * bm
                        live = T.min(bm, active - firstrow)
                        T.assume(live >= 1 and live <= bm)
                        T.assume(firstrow >= 0 and firstrow + bm <= m)
                        for z in T.Pipelined(k // bk, num_stages=stages):
                            T.copy(
                                A[g, firstrow : firstrow + live, z * bk : (z + 1) * bk],
                                a[:live, :],
                            )
                            T.copy(
                                W[
                                    g,
                                    start : start + rows,
                                    z * (bk // 2) : (z + 1) * (bk // 2),
                                ],
                                packed,
                            )
                            with T.SimdVF():
                                mask = T.simd.pset(32, "PAT_ALL")
                                first = T.simd.pset(32, "PAT_VL32")
                                nibble = T.simd.vdup(T.uint32(15), "uint32")
                                for r in T.serial(rows):
                                    x = T.simd.vld(packed[r, 0], "UNPK4_B8")
                                    q = T.reinterpret(x, "uint32x64")
                                    lo, hi = T.simd.vintlv(q, T.simd.vshrs(q, 4, mask))
                                    for part in (0, 1):
                                        word = lo if part == 0 else hi
                                        ix = T.simd.vand(word, nibble, mask)
                                        decoded = T.simd.vgather2(lut[0], ix, mask)
                                        scale = T.simd.vsel(
                                            T.simd.vld(factor[r, z * 4 + part * 2], "BRC_B32"),
                                            T.simd.vld(
                                                factor[r, z * 4 + part * 2 + 1],
                                                "BRC_B32",
                                            ),
                                            first,
                                        )
                                        T.simd.vsstb(
                                            T.simd.vmul(decoded, scale, mask),
                                            out[r, part * 64],
                                            (rows + 1) << 16,
                                            mask,
                                        )
                            T.copy(out[:rows, :], b[sid * rows : (sid + 1) * rows, :])
                            T.gemm(
                                a,
                                b,
                                acc,
                                transpose_B=True,
                                clear_accum=z == 0,
                                unit_flag_ctrl=T.Select(z == k // bk - 1, 3, 2),
                            )
                        T.copy(
                            acc[:live, :],
                            D[g, firstrow : firstrow + live, col : col + bn],
                            unit_flag_ctrl=3,
                        )

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


@lru_cache(maxsize=2)
def masked_fp32_activations(vectors: int = 72):
    """Apply per-128 FP32 scales to live rows, respecting the device counts."""
    groups, m, k = 32, 256, 4096

    @T.prim_func
    def main(
        A: T.Tensor((groups, m, k), "float8_e4m3fn"),
        scales: T.Tensor((groups, m, k // 128), "float32"),
        sizes: T.Tensor((groups,), "int32"),
        D: T.Tensor((groups, m, k), "float32"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(vectors) as bx:
            x = T.alloc_shared((k,), "float8_e4m3fn")
            s = T.alloc_shared((k // 128,), "float32")
            d = T.alloc_shared((k,), "float32")
            T.annotate_buffer_versions({x: 2, s: 2, d: 2})
            if vectors == 2 * groups:
                # Split each expert into even and odd rows. A flat row
                # walk would place all short experts on the same few cores.
                g = bx // 2
                first = bx % 2
                live = T.min(m, T.max(0, sizes[g]))
                iterations = T.max(0, (live + 1 - first) // 2)
                for t in T.Pipelined(iterations, num_stages=2):
                    row = first + t * 2
                    T.assume(row >= 0 and row < m)
                    T.copy(A[g, row, :], x)
                    T.copy(scales[g, row, :], s)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for section in T.serial(k // 128):
                            scale = T.simd.vld(s[section], "BRC_B32")
                            for part in (0, 1):
                                lo = section * 128 + part * 64
                                v = T.simd.vld(x[lo], "UNPK4_B8")
                                f = T.simd.vcvt(v, "float32", mask, part=0)
                                T.simd.vsts(d[lo], T.simd.vmul(f, scale, mask), mask)
                    T.copy(d, D[g, row, :])
            else:
                for task in T.Persistent([groups * m], vectors, bx, num_stages=2):
                    g = task // m
                    row = task % m
                    if row < sizes[g]:
                        T.copy(A[g, row, :], x)
                        T.copy(scales[g, row, :], s)
                        with T.SimtVF(threads=256):
                            for j in T.Parallel(k):
                                d[j] = T.Cast("float32", x[j]) * s[j // 128]
                        T.copy(d, D[g, row, :])

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )
