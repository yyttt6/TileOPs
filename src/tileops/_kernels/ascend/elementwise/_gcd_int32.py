"""Signed 32-bit GCD with a checked SIMD fast path and exact outlier repair."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from tileops._kernels.ascend.elementwise._gcd_simd import (
    _compact_tile,
    _lookup_pair,
    _reconstruct,
    _store_words,
)


@T.macro
def _load_words(x, y, index, invalid, count, m14, outside, m32, z32):
    amag = S.vabs(S.vld(x[index * 64]), m32)
    bmag = S.vabs(S.vld(y[index * 64]), m32)
    a = S.vand(amag, m14, m32)
    b = S.vand(bmag, m14, m32)
    err = S.vand(S.vor(amag, bmag, m32), outside, m32)
    live = S.update_mask(T.max(0, count - index * 64), width=32)
    invalid[0] = S.vor(invalid[0], S.vsel(err, z32, live), m32)
    return a, b


@T.macro
def _word_pair(pairs, left, right, m32):
    value, _high = S.vdintlv(T.reinterpret(left, "int16x128"), T.reinterpret(right, "int16x128"))
    signature, residual = _lookup_pair(pairs, left, right, m32)
    return value, signature, residual


@T.macro
def _narrow_tile(x, y, ax, pairs, aux, auxoff, flag, tile, count):
    with T.SimdVF():
        m = S.pset(16)
        zero = S.vdup(T.int16(0), "int16")
        one = S.vdup(T.int16(1), "int16")
        mask = S.vdup(T.int16(127), "int16")
        m9 = S.vdup(T.int16(511), "int16")
        m32 = S.pset(32)
        z32 = S.vdup(T.int32(0), "int32")
        invalid = S.alloc_local((1,), "int32")
        invalid[0] = T.reinterpret(S.vld(flag[0]), "int32x64")
        m14 = S.vdup(T.int32(16383), "int32")
        outside = S.vdup(T.int32(-16384), "int32")
        for chunk in T.serial(tile // 256):
            ai0, bi0 = _load_words(x, y, chunk * 4, invalid, count, m14, outside, m32, z32)
            aj0, bj0 = _load_words(x, y, chunk * 4 + 1, invalid, count, m14, outside, m32, z32)
            ai1, bi1 = _load_words(x, y, chunk * 4 + 2, invalid, count, m14, outside, m32, z32)
            aj1, bj1 = _load_words(x, y, chunk * 4 + 3, invalid, count, m14, outside, m32, z32)
            a0, sa0, ra0 = _word_pair(pairs, ai0, aj0, m32)
            a1, sa1, ra1 = _word_pair(pairs, ai1, aj1, m32)
            b0, sb0, rb0 = _word_pair(pairs, bi0, bj0, m32)
            b1, sb1, rb1 = _word_pair(pairs, bi1, bj1, m32)
            g0 = _reconstruct(
                aux, auxoff, a0, b0, sa0, ra0, sb0, rb0, m, zero, one, mask, m9, m9, False
            )
            _store_words(ax, chunk * 2, g0, zero, m)
            g1 = _reconstruct(
                aux, auxoff, a1, b1, sa1, ra1, sb1, rb1, m, zero, one, mask, m9, m9, False
            )
            _store_words(ax, chunk * 2 + 1, g1, zero, m)
        S.vsts(flag[0], T.reinterpret(invalid[0], "uint32x64"), m32, "NORM_B32")


@T.macro
def _repair_pair(Y, k, a, b):
    hi = T.alloc_local((1,), "uint32")
    lo = T.alloc_local((1,), "uint32")
    xf = T.alloc_local((1,), "float32")
    hi[0] = T.max(a, b)
    lo[0] = T.min(a, b)
    xf[0] = T.cast(hi[0], "float32")
    while lo[0] > T.uint32(1):
        yf = T.cast(lo[0], "float32")
        q = T.cast(xf[0] / yf + 0.5, "uint32")
        diff = hi[0] - q * lo[0]
        hi[0] = lo[0]
        xf[0] = yf
        lo[0] = T.min(diff, T.uint32(0) - diff)
    Y[k] = T.cast(T.Select(lo[0] == T.uint32(0), hi[0], lo[0]), "int32")


@T.macro
def _repair_dense(A, B, Y, n, bx, cores, tile, threads, blocks, limit):
    with T.SimtVF(threads=threads):
        lane = T.get_thread_binding()
        for r in T.serial(T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile) * blocks):
            offset = T.truncmod(r, blocks) * threads + lane
            k = (T.truncdiv(r, blocks) * cores + bx) * tile + offset
            if offset < tile and k < n:
                u = T.cast(A[k], "uint32")
                v = T.cast(B[k], "uint32")
                a = T.min(u, T.uint32(0) - u)
                b = T.min(v, T.uint32(0) - v)
                if a > T.uint32(limit) or b > T.uint32(limit):
                    _repair_pair(Y, k, a, b)


def _medium(n, cores):
    # Balance the last wave across all available vector cores.
    waves = (n + cores * 7424 - 1) // (cores * 7424)
    tile = (n + cores * waves * 256 - 1) // (cores * waves * 256) * 256
    # The SIMD tile need not be aligned to a SIMT block. Keep full
    # occupancy during wide-value repair and mask the last block.
    threads = 1024
    blocks = (tile + threads - 1) // threads

    @T.prim_func
    def short(
        A: T.Tensor((n,), "int32"),
        B: T.Tensor((n,), "int32"),
        L: T.Tensor((79088,), "int16"),
        Y: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            lut = T.alloc_shared((46288,), "int16")
            x = T.alloc_shared((tile,), "int32")
            y = T.alloc_shared((tile,), "int32")
            pairs = T.view(lut, shape=(23144,), dtype="int32")
            flag = T.alloc_shared((64,), "uint32")
            ax = T.view(x, shape=(tile * 2,), dtype="int16")
            T.copy(L[:32768], lut[:32768])
            T.copy(L[65568:79088], lut[32768:46288])
            with T.SimdVF():
                init_mask = S.pset(32)
                init_value = S.vdup(T.uint32(0), "uint32")
                S.vsts(flag[0], init_value, init_mask, "NORM_B32")
            T.annotate_buffer_versions({x: 2, y: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
            ):
                base = (it * cores + bx) * tile
                count = T.min(n - base, tile)
                T.copy(A[base : base + count], x[:count])
                T.copy(B[base : base + count], y[:count])
                _narrow_tile(x, y, ax, pairs, lut, 32768, flag, tile, count)
                T.copy(x[:count], Y[base : base + count])
            with T.SimdVF():
                m = S.pset(32)
                S.vsts(flag[0], S.vcmax(S.vld(flag[0]), m), m, "NORM_B32")
            if flag[0] != T.uint32(0):
                _repair_dense(A, B, Y, n, bx, cores, tile, threads, blocks, 16383)

    return tilelang.compile(short, target="ascend", out_idx=-1)


def _small32(n, cores):
    # Balance the last wave across all available vector cores.
    waves = (n + cores * 8192 - 1) // (cores * 8192)
    tile = (n + cores * waves * 256 - 1) // (cores * waves * 256) * 256
    # The SIMD tile need not be aligned to a SIMT block. Keep full
    # occupancy during wide-value repair and mask the last block.
    threads = 1024
    blocks = (tile + threads - 1) // threads

    @T.prim_func
    def short(
        A: T.Tensor((n,), "int32"),
        B: T.Tensor((n,), "int32"),
        M: T.Tensor((2560,), "int16"),
        Y: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            lut = T.alloc_shared((2560,), "int16")
            x = T.alloc_shared((tile,), "int32")
            y = T.alloc_shared((tile,), "int32")
            flag = T.alloc_shared((128,), "uint16")
            ax = T.view(x, shape=(tile * 2,), dtype="int16")
            by = T.view(y, shape=(tile * 2,), dtype="int16")
            T.copy(M, lut[:2560])
            with T.SimdVF():
                init_mask = S.pset(16)
                init_value = S.vdup(T.uint16(0), "uint16")
                S.vsts(flag[0], init_value, init_mask, "NORM_B16")
            T.annotate_buffer_versions({x: 2, y: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
            ):
                base = (it * cores + bx) * tile
                count = T.min(n - base, tile)
                T.copy(A[base : base + count], x[:count])
                T.copy(B[base : base + count], y[:count])
                _compact_tile(ax, by, lut, flag, tile, count, True)
                T.copy(x[:count], Y[base : base + count])
            with T.SimdVF():
                m = S.pset(16)
                S.vsts(flag[0], S.vcmax(S.vld(flag[0]), m), m, "NORM_B16")
            if flag[0] != T.uint16(0):
                _repair_dense(A, B, Y, n, bx, cores, tile, threads, blocks, 1023)

    return tilelang.compile(short, target="ascend", out_idx=-1)


def _large_dispatch(n, cores):
    large = n >= 2**24
    storage = 17160 if large else 768
    broad_tile = 4096
    limit = 512
    table = 65536 if large else 131072
    unroll = 4
    broad_threads = 1024
    auxoff = 0 if large else 32768
    # Use one shared pair of DMA buffers for both schedules.
    narrow_tile = 4096
    narrow_threads = 1024
    narrow_blocks = (narrow_tile + narrow_threads - 1) // narrow_threads

    @T.prim_func
    def select_large(
        A: T.Tensor((n,), "int32"),
        B: T.Tensor((n,), "int32"),
        WL: T.Tensor((147456,), "uint8"),
        R: T.Tensor((storage,), "int32"),
        L: T.Tensor((79088,), "int16"),
        Y: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            # Every core reads the same prefix solely to choose the cheaper
            # schedule. Both branches handle every value in the int32 range.
            broad_x = T.alloc_shared((broad_tile,), "int32")
            broad_y = T.alloc_shared((broad_tile,), "int32")
            broad_lut = T.alloc_shared((table,), "uint8")
            broad_transform = T.alloc_shared((16392 if large else 8,), "int32")
            broad_recip = T.alloc_shared((limit,), "int32")
            probe = T.alloc_shared((128,), "int32")
            choice = T.alloc_shared((128,), "uint32")
            T.copy(A[:64], probe[:64])
            T.copy(B[:64], probe[64:128])
            with T.SimdVF():
                mask2 = S.pset(32)
                aa = S.vabs(S.vld(probe[0]), mask2)
                bb = S.vabs(S.vld(probe[64]), mask2)
                bits = T.reinterpret(S.vor(aa, bb, mask2), "uint32x64")
                S.vsts(choice[0], S.vcmax(bits, mask2), mask2, "NORM_B32")
                rawbits = T.reinterpret(
                    S.vor(S.vld(probe[0]), S.vld(probe[64]), mask2), "uint32x64"
                )
                S.vsts(choice[64], S.vcmax(rawbits, mask2), mask2, "NORM_B32")
            # For a byte-valued prefix prefer the direct lookup if present.
            # A narrow prefix never suppresses the check on later outliers.
            if choice[0] <= T.uint32(16383) and (large or choice[64] > T.uint32(255)):
                narrow_lut = T.view(broad_lut, shape=(table // 2,), dtype="int16")
                narrow_pairs = T.view(broad_lut, shape=(table // 4,), dtype="int32")
                aux = T.view(
                    broad_transform if large else broad_lut,
                    shape=(32784 if large else table // 2,),
                    dtype="int16",
                )
                narrow_flag = T.alloc_shared((64,), "uint32")
                narrow_ax = T.view(broad_x, shape=(narrow_tile * 2,), dtype="int16")
                T.copy(L[:32768], narrow_lut[:32768])
                T.copy(L[65568:79088], aux[auxoff : auxoff + 13520])
                with T.SimdVF():
                    init_mask = S.pset(32)
                    init_value = S.vdup(T.uint32(0), "uint32")
                    S.vsts(narrow_flag[0], init_value, init_mask, "NORM_B32")
                T.annotate_buffer_versions({broad_x: 2, broad_y: 2})
                for it in T.Pipelined(
                    T.truncdiv(n - 1 - bx * narrow_tile + cores * narrow_tile, cores * narrow_tile),
                    num_stages=2,
                ):
                    base = (it * cores + bx) * narrow_tile
                    count = T.min(n - base, narrow_tile)
                    T.copy(A[base : base + count], broad_x[:count])
                    T.copy(B[base : base + count], broad_y[:count])
                    _narrow_tile(
                        broad_x,
                        broad_y,
                        narrow_ax,
                        narrow_pairs,
                        aux,
                        auxoff,
                        narrow_flag,
                        narrow_tile,
                        count,
                    )
                    T.copy(broad_x[:count], Y[base : base + count])
                with T.SimdVF():
                    m = S.pset(32)
                    S.vsts(narrow_flag[0], S.vcmax(S.vld(narrow_flag[0]), m), m, "NORM_B32")
                if narrow_flag[0] != T.uint32(0):
                    _repair_dense(
                        A, B, Y, n, bx, cores, narrow_tile, narrow_threads, narrow_blocks, 16383
                    )
            else:
                if large:
                    T.copy(R[768:17160], broad_transform)
                T.copy(R[:limit], broad_recip)
                T.copy(WL[:table], broad_lut)
                T.annotate_buffer_versions({broad_x: 2, broad_y: 2})
                for it in T.Pipelined(
                    T.truncdiv(n - 1 - bx * broad_tile + cores * broad_tile, cores * broad_tile),
                    num_stages=2,
                ):
                    base = (it * cores + bx) * broad_tile
                    count = T.min(n - base, broad_tile)
                    T.copy(A[base : base + count], broad_x[:count])
                    T.copy(B[base : base + count], broad_y[:count])
                    with T.SimtVF(threads=broad_threads):
                        t = T.get_thread_binding()
                        for rr in T.serial(broad_tile // (broad_threads * unroll)):
                            for z in T.unroll(unroll):
                                j = (rr * unroll + z) * broad_threads + t
                                if j < count:
                                    u = T.cast(broad_x[j], "uint32")
                                    v = T.cast(broad_y[j], "uint32")
                                    if n < 16777216 and (u | v) < T.uint32(256):
                                        direct = T.cast((u << 8) | v, "int32")
                                        broad_x[j] = T.cast(broad_lut[65536 + direct], "int32")
                                    else:
                                        hi = T.alloc_local((1,), "uint32")
                                        lo = T.alloc_local((1,), "uint32")
                                        xf = T.alloc_local((1,), "float32")
                                        hi[0] = u
                                        lo[0] = v
                                        if large:
                                            # A tiny divisor selects an endpoint bin (0 or 1).
                                            # The endpoint broad_transform swaps the pair exactly, even for zero.
                                            for _warm in T.unroll(2):
                                                xf0 = T.cast(T.cast(hi[0], "int32"), "float32")
                                                yf0 = T.cast(T.cast(lo[0], "int32"), "float32")
                                                ratio = xf0 / T.Select(
                                                    T.abs(yf0) < 512.0,
                                                    T.float32(281474976710656.0),
                                                    yf0,
                                                )
                                                qf = T.floor(ratio)
                                                q = T.cast(T.cast(qf, "int32"), "uint32")
                                                r = hi[0] - q * lo[0]
                                                # Signed floor maps each quotient to a fractional bin in [0, 1].
                                                mag = r
                                                index = T.cast((ratio - qf) * 16384.0, "int32")
                                                packed = T.cast(broad_transform[index], "uint32")
                                                a0 = packed & T.uint32(255)
                                                a1 = (packed >> 8) & T.uint32(255)
                                                b0 = (packed >> 16) & T.uint32(255)
                                                b1 = packed >> 24
                                                m0 = a1 * mag - a0 * lo[0]
                                                m1 = b0 * lo[0] - b1 * mag
                                                hi[0] = m1
                                                lo[0] = m0
                                            while lo[0] + T.uint32(511) >= T.uint32(1023):
                                                xf0 = T.cast(T.cast(hi[0], "int32"), "float32")
                                                yf0 = T.cast(T.cast(lo[0], "int32"), "float32")
                                                ratio = xf0 / yf0
                                                qf = T.floor(ratio)
                                                q = T.cast(T.cast(qf, "int32"), "uint32")
                                                r = hi[0] - q * lo[0]
                                                # Signed floor maps each quotient to a fractional bin in [0, 1].
                                                mag = r
                                                index = T.cast((ratio - qf) * 16384.0, "int32")
                                                packed = T.cast(broad_transform[index], "uint32")
                                                a0 = packed & T.uint32(255)
                                                a1 = (packed >> 8) & T.uint32(255)
                                                b0 = (packed >> 16) & T.uint32(255)
                                                b1 = packed >> 24
                                                m0 = a1 * mag - a0 * lo[0]
                                                m1 = b0 * lo[0] - b1 * mag
                                                hi[0] = m1
                                                lo[0] = m0
                                        else:
                                            xf[0] = T.cast(T.cast(hi[0], "int32"), "float32")
                                            while lo[0] + T.uint32(limit - 1) >= T.uint32(
                                                2 * limit - 1
                                            ):
                                                yf = T.cast(T.cast(lo[0], "int32"), "float32")
                                                q = T.reinterpret(
                                                    xf[0] / yf + 12582912.0, "uint32"
                                                ) - T.uint32(0x4B400000)
                                                diff = hi[0] - q * lo[0]
                                                f2 = T.cast(T.cast(diff, "int32"), "float32")
                                                done = T.abs(f2) < T.float32(limit)
                                                safe2 = T.Select(done, T.float32(17179869184.0), f2)
                                                q2 = T.reinterpret(
                                                    yf / safe2 + 12582912.0, "uint32"
                                                ) - T.uint32(0x4B400000)
                                                r2 = lo[0] - q2 * diff
                                                f3 = T.cast(T.cast(r2, "int32"), "float32")
                                                d3 = T.reinterpret(
                                                    T.max(
                                                        T.reinterpret(f3, "uint32"),
                                                        T.uint32(0x3F800000),
                                                    ),
                                                    "float32",
                                                )
                                                q3 = T.cast(
                                                    T.cast(T.round(f2 / d3), "int32"), "uint32"
                                                )
                                                r3 = diff - q3 * r2
                                                hi[0] = r2
                                                xf[0] = f3
                                                lo[0] = r3
                                        hi[0] = T.min(hi[0], T.uint32(0) - hi[0])
                                        lo[0] = T.min(lo[0], T.uint32(0) - lo[0])
                                        d = T.max(lo[0], T.uint32(1))
                                        inv = T.cast(broad_recip[T.cast(d, "int32")], "uint32")
                                        apr = T.cast(
                                            (T.cast(hi[0], "uint64") * T.cast(inv, "uint64")) >> 32,
                                            "uint32",
                                        )
                                        residue = hi[0] - apr * d
                                        r = T.min(residue, residue - d)
                                        idx = T.cast(
                                            (((d - 1) * (d - 1)) >> 2) + T.min(r, d - r), "int32"
                                        )
                                        # Centered residues fit in uint8 when d < 512.
                                        broad_x[j] = T.cast(
                                            T.Select(
                                                lo[0] == T.uint32(0),
                                                hi[0],
                                                T.Select(
                                                    r == 0, d, T.cast(broad_lut[idx], "uint32")
                                                ),
                                            ),
                                            "int32",
                                        )
                    T.copy(broad_x[:count], Y[base : base + count])

    return tilelang.compile(
        select_large,
        target="ascend",
        out_idx=-1,
        pass_configs={
            "tl.disable_safe_memory_legalize": True,
            "tl.disable_thread_storage_sync": True,
        },
    )


def _axisword(n, axis, inner, cores):
    tile = 4096
    threads = 1024

    @T.prim_func
    def word(
        A: T.Tensor((n,), "int32"),
        B: T.Tensor((axis,), "int32"),
        L: T.Tensor((147456,), "uint8"),
        R: T.Tensor((768,), "int32"),
        Y: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            x = T.alloc_shared((tile,), "int32")
            y = T.alloc_shared((axis,), "int32")
            T.copy(B, y)
            lut = T.alloc_shared((147456,), "uint8")
            recip = T.alloc_shared((768,), "int32")
            T.copy(R, recip)
            T.copy(L, lut)
            T.annotate_buffer_versions({x: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
            ):
                base = (it * cores + bx) * tile
                count = T.min(n - base, tile)
                T.copy(A[base : base + count], x[:count])
                with T.SimtVF(threads=threads):
                    t = T.get_thread_binding()
                    for r in T.serial(tile // threads):
                        j = r * threads + t
                        if j < count:
                            u = T.cast(x[j], "uint32")
                            v = T.cast(y[T.truncmod(T.truncdiv(base + j, inner), axis)], "uint32")
                            hi = T.alloc_local((1,), "uint32")
                            lo = T.alloc_local((1,), "uint32")
                            xf = T.alloc_local((1,), "float32")
                            hi[0] = u
                            lo[0] = v
                            xf[0] = T.cast(T.cast(hi[0], "int32"), "float32")
                            while lo[0] + T.uint32(767) >= T.uint32(1535):
                                yf = T.cast(T.cast(lo[0], "int32"), "float32")
                                q = T.reinterpret(xf[0] / yf + 12582912.0, "uint32") - T.uint32(
                                    0x4B400000
                                )
                                diff = hi[0] - q * lo[0]
                                f2 = T.cast(T.cast(diff, "int32"), "float32")
                                done = T.abs(f2) < 768.0
                                if done:
                                    hi[0] = lo[0]
                                    lo[0] = diff
                                else:
                                    q2 = T.reinterpret(yf / f2 + 12582912.0, "uint32") - T.uint32(
                                        0x4B400000
                                    )
                                    r2 = lo[0] - q2 * diff
                                    f3 = T.cast(T.cast(r2, "int32"), "float32")
                                    finish = T.abs(f3) < 768.0
                                    q3 = T.reinterpret(
                                        f2 / T.Select(finish, yf, f3) + 12582912.0, "uint32"
                                    ) - T.uint32(0x4B400000)
                                    r3 = diff - q3 * r2
                                    hi[0] = T.Select(finish, diff, r2)
                                    xf[0] = f3
                                    lo[0] = T.Select(finish, r2, r3)
                            hi[0] = T.min(hi[0], T.uint32(0) - hi[0])
                            lo[0] = T.min(lo[0], T.uint32(0) - lo[0])
                            d = T.max(lo[0], T.uint32(1))
                            inv = T.cast(recip[T.cast(d, "int32")], "uint32")
                            apr = T.cast(
                                (T.cast(hi[0], "uint64") * T.cast(inv, "uint64")) >> 32, "uint32"
                            )
                            residue = hi[0] - apr * d
                            r = T.min(residue, residue - d)
                            idx = T.cast((((d - 1) * (d - 1)) >> 2) + T.min(r, d - r), "int32")
                            x[j] = T.cast(
                                T.Select(
                                    lo[0] == T.uint32(0),
                                    hi[0],
                                    T.Select(
                                        r == 0,
                                        d,
                                        T.Select(r + r == d, r, T.cast(lut[idx], "uint32")),
                                    ),
                                ),
                                "int32",
                            )
                T.copy(x[:count], Y[base : base + count])

    return tilelang.compile(
        word,
        target="ascend",
        out_idx=-1,
        pass_configs={
            "tl.disable_thread_storage_sync": True,
            "tl.disable_safe_memory_legalize": True,
        },
    )


def _midwrap(n, axis, inner, dtype, cores):
    tile = (axis + 63) // 64 * 64
    visits = (tile + 1023) // 1024
    threads = 1024

    @T.prim_func
    def cached(
        A: T.Tensor((n,), "int32"),
        B: T.Tensor((axis,), "int32"),
        L: T.Tensor((106496,), "uint8"),
        Y: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            x = T.alloc_shared((tile,), "int32")
            bytes_lut = T.alloc_shared((106496,), "uint8")
            lut = T.view(bytes_lut, shape=(26624,), dtype="int32")
            raw = T.alloc_shared((tile,), "int32")
            T.copy(B, raw[:axis])
            flag = T.alloc_shared((128,), "uint32")
            T.copy(L, bytes_lut)
            with T.SimdVF():
                mm = S.pset(32)
                for h in T.serial(tile // 64):
                    d = S.vabs(S.vld(raw[h * 64]), mm)
                    S.vsts(
                        raw[h * 64],
                        S.vsel(
                            S.vshls(d, 8, mm),
                            S.vdup(T.int32(-1), "int32"),
                            S.vcmps(T.reinterpret(d, "uint32x64"), 104, mm, "lt"),
                        ),
                        mm,
                    )
            with T.SimdVF():
                init_mask = S.pset(32)
                init_value = S.vdup(T.uint32(0), "uint32")
                S.vsts(flag[0], init_value, init_mask, "NORM_B32")
            T.annotate_buffer_versions({x: 2})
            for it in T.Pipelined(T.truncdiv(n // axis - 1 - bx + cores, cores), num_stages=2):
                base = (it * cores + bx) * axis
                count = axis
                T.copy(A[base : base + count], x[:count])
                with T.SimdVF():
                    m = S.pset(32)
                    zero = S.vdup(T.int32(0), "int32")
                    mx = S.vdup(T.int32(1023), "int32")
                    mask = S.vdup(T.int32(255), "int32")
                    invalid = S.alloc_local((1,), "int32")
                    invalid[0] = T.reinterpret(S.vld(flag[0]), "int32x64")
                    for j in T.serial(tile // 64):
                        la = S.vabs(S.vld(x[j * 64]), m)
                        lb = S.vld(raw[j * 64])
                        num = S.vand(la, mx, m)
                        den = S.vmax(lb, zero, m)
                        err = S.vor(S.vxor(la, num, m), S.vxor(lb, den, m), m)
                        live = S.update_mask(T.max(0, count - j * 64), width=32)
                        invalid[0] = S.vor(invalid[0], S.vsel(err, zero, live), m)
                        packed = S.vor(den, S.vshrs(num, 2, m), m)
                        bits = S.vgather2(lut[0], T.reinterpret(packed, "uint32x64"), m)
                        offsets = S.vshls(S.vand(num, S.vdup(T.int32(3), "int32"), m), 3, m)
                        ans = S.vand(S.vshr(bits, offsets, m), mask, m)
                        S.vsts(x[j * 64], S.vsel(num, ans, S.vcmps(den, 0, m, "eq")), m)
                    S.vsts(flag[0], T.reinterpret(invalid[0], "uint32x64"), m, "NORM_B32")
                T.copy(x[:count], Y[base : base + count])
            with T.SimdVF():
                m = S.pset(32)
                S.vsts(flag[0], S.vcmax(S.vld(flag[0]), m), m, "NORM_B32")
            if flag[0] != T.uint32(0):
                with T.SimtVF(threads=threads):
                    lane = T.get_thread_binding()
                    for r in T.serial(T.truncdiv(n // axis - 1 - bx + cores, cores) * visits):
                        index = T.truncmod(r, visits) * threads + lane
                        k = (T.truncdiv(r, visits) * cores + bx) * axis + index
                        if index < axis:
                            u = T.cast(A[k], "uint32")
                            v = T.cast(B[index], "uint32")
                            a = T.min(u, T.uint32(0) - u)
                            b = T.min(v, T.uint32(0) - v)
                            if a > T.uint32(1023) or b > T.uint32(103):
                                _repair_pair(Y, k, a, b)

    return tilelang.compile(
        cached,
        target="ascend",
        out_idx=-1,
        pass_configs={
            "tl.disable_safe_memory_legalize": True,
            "tl.disable_thread_storage_sync": True,
        },
    )


def _midaxis(n, axis, inner, dtype, cores):
    aligned = axis % 64 == 0
    tile = 4096
    threads = 1024
    period = axis * inner
    span = period + tile

    @T.prim_func
    def cached(
        A: T.Tensor((n,), "int32"),
        B: T.Tensor((axis,), "int32"),
        L: T.Tensor((8192,), "int32"),
        Y: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            x = T.alloc_shared((tile,), "int32")
            if not aligned:
                z = T.alloc_shared((tile,), "int32")
                seq = T.alloc_shared((span,), "int32")
            else:
                z = x
            lut = T.alloc_shared((8192,), "int32")
            raw = T.alloc_shared((axis,), "int32")
            T.copy(B, raw)
            flag = T.alloc_shared((128,), "uint32")
            T.copy(L, lut)
            if aligned:
                inv = T.alloc_shared((axis,), "float32")
                with T.SimdVF():
                    mm = S.pset(32)
                    for b in T.serial(axis // 64):
                        den0 = S.vabs(S.vld(raw[b * 64]), mm)
                        den1 = S.vmax(den0, S.vdup(T.int32(1), "int32"), mm)
                        recip = S.vdiv(
                            S.vdup(T.float32(1), "float32"),
                            S.vcvt(den1, "float32", mm),
                            mm,
                            precision="ftz_true",
                        )
                        S.vsts(inv[b * 64], recip, mm, "NORM_B32")
            else:
                with T.SimtVF(threads=threads):
                    t = T.get_thread_binding()
                    for r in T.serial((span + threads - 1) // threads):
                        k = r * threads + t
                        if k < span:
                            seq[k] = raw[T.truncmod(T.truncdiv(k, inner), axis)]
            with T.SimdVF():
                init_mask = S.pset(32)
                init_value = S.vdup(T.uint32(0), "uint32")
                S.vsts(flag[0], init_value, init_mask, "NORM_B32")
            if aligned:
                T.annotate_buffer_versions({x: 2})
            else:
                T.annotate_buffer_versions({x: 2, z: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
            ):
                base = (it * cores + bx) * tile
                count = T.min(n - base, tile)
                shift = T.truncmod(base, period)
                T.copy(A[base : base + count], x[:count])
                with T.SimdVF():
                    m = S.pset(32)
                    zero = S.vdup(T.int32(0), "int32")
                    one = S.vdup(T.int32(1), "int32")
                    mx = S.vdup(T.int32(1048575), "int32")
                    my = S.vdup(T.int32(127), "int32")
                    mask = S.vdup(T.int32(63), "int32")
                    invalid = S.alloc_local((1,), "int32")
                    invalid[0] = T.reinterpret(S.vld(flag[0]), "int32x64")
                    for j in T.serial(tile // 64):
                        la = S.vabs(S.vld(x[j * 64]), m)
                        if aligned:
                            lb = S.vabs(S.vld(raw[T.truncmod(j * 64 + shift, axis)]), m)
                        else:
                            pos = T.reinterpret(S.vci(shift + j * 64, "int32"), "uint32x64")
                            lb = S.vabs(S.vgather2(seq[0], pos, m), m)
                        num = S.vand(la, mx, m)
                        den = S.vand(lb, my, m)
                        err = S.vor(S.vxor(la, num, m), S.vxor(lb, den, m), m)
                        live = S.update_mask(T.max(0, count - j * 64), width=32)
                        invalid[0] = S.vor(invalid[0], S.vsel(err, zero, live), m)
                        nf = S.vcvt(num, "float32", m)
                        if aligned:
                            df = S.vld(inv[T.truncmod(j * 64 + shift, axis)])
                            q = S.vcvt(S.vmul(nf, df, m), "int32", m, round="ROUND_R")
                        else:
                            df = S.vcvt(S.vmax(den, one, m), "float32", m)
                            q = S.vcvt(
                                S.vdiv(nf, df, m, precision="ftz_true"), "int32", m, round="ROUND_R"
                            )
                        r = S.vabs(S.vsub(num, S.vmul(q, den, m), m), m)
                        pair = S.vor(
                            S.vshls(den, 6, m), S.vand(mask, S.vmin(r, S.vsub(den, r, m), m), m), m
                        )
                        ans = S.vgather2(lut[0], T.reinterpret(pair, "uint32x64"), m)
                        S.vsts(z[j * 64], S.vsel(num, ans, S.vcmps(den, 0, m, "eq")), m)
                    S.vsts(flag[0], T.reinterpret(invalid[0], "uint32x64"), m, "NORM_B32")
                T.copy(z[:count], Y[base : base + count])
            with T.SimdVF():
                m = S.pset(32)
                S.vsts(flag[0], S.vcmax(S.vld(flag[0]), m), m, "NORM_B32")
            if flag[0] != T.uint32(0):
                with T.SimtVF(threads=threads):
                    lane = T.get_thread_binding()
                    for r in T.serial(
                        T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile)
                        * (tile // threads)
                    ):
                        k = (
                            (T.truncdiv(r, tile // threads) * cores + bx) * tile
                            + T.truncmod(r, tile // threads) * threads
                            + lane
                        )
                        if k < n:
                            u = T.cast(A[k], "uint32")
                            v = T.cast(B[T.truncmod(k, axis)], "uint32")
                            a = T.min(u, T.uint32(0) - u)
                            b = T.min(v, T.uint32(0) - v)
                            if a > T.uint32(1048575) or b > T.uint32(127):
                                _repair_pair(Y, k, a, b)

    return tilelang.compile(
        cached,
        target="ascend",
        out_idx=-1,
        pass_configs={
            "tl.disable_safe_memory_legalize": True,
            "tl.disable_thread_storage_sync": True,
        },
    )
