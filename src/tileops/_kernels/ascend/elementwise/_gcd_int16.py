"""GCD over signed 16-bit tensors, including the magnitude 32768."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from tileops._kernels.ascend.elementwise._gcd_simd import _compact_tile, _lookup, _reconstruct


@T.macro
def _load_half(x, y, index, shift, cycle, m):
    a = S.vabs(S.vld(x[index]), m)
    if cycle:
        pos = T.reinterpret(S.vci(T.cast(shift + index, "int16"), "int16"), "uint16x128")
        b = S.vabs(S.vgather2(y[0], pos, m), m)
    else:
        b = S.vabs(S.vld(y[index]), m)
    return a, b


@T.macro
def _packed_tile(x, y, lut, pairs, chunks, shift, row, pitch, cycle, split):
    # Keep four independent gathers in flight. A row broadcast reuses a
    # single divisor and its signature for all four vectors.
    with T.SimdVF():
        m = S.pset(16)
        zero = S.vdup(T.int16(0), "int16")
        one = S.vdup(T.int16(1), "int16")
        mask = S.vdup(T.int16(127), "int16")
        m9 = S.vdup(T.int16(511), "int16")
        m14 = S.vdup(T.int16(16383), "int16") if split else m9
        for chunk in T.serial(chunks):
            if pitch:
                src = row + T.truncdiv(chunk, pitch // 512)
                b0 = S.vabs(S.vld(y[src], "BRC_B16"), m)
                b1, b2, b3 = b0, b0, b0
                a0 = S.vabs(S.vld(x[(chunk * 4 + 0) * 128]), m)
                a1 = S.vabs(S.vld(x[(chunk * 4 + 1) * 128]), m)
                a2 = S.vabs(S.vld(x[(chunk * 4 + 2) * 128]), m)
                a3 = S.vabs(S.vld(x[(chunk * 4 + 3) * 128]), m)
            else:
                a0, b0 = _load_half(x, y, chunk * 512, shift, cycle, m)
                a1, b1 = _load_half(x, y, chunk * 512 + 128, shift, cycle, m)
                a2, b2 = _load_half(x, y, chunk * 512 + 256, shift, cycle, m)
                a3, b3 = _load_half(x, y, chunk * 512 + 384, shift, cycle, m)
            m32 = S.pset(32)
            sa0, ra0 = _lookup(pairs, a0, zero, m32)
            sa1, ra1 = _lookup(pairs, a1, zero, m32)
            sa2, ra2 = _lookup(pairs, a2, zero, m32)
            sa3, ra3 = _lookup(pairs, a3, zero, m32)
            sb0, rb0 = _lookup(pairs, b0, zero, m32)
            if pitch:
                sb1, rb1 = sb0, rb0
                sb2, rb2 = sb0, rb0
                sb3, rb3 = sb0, rb0
            else:
                sb1, rb1 = _lookup(pairs, b1, zero, m32)
                sb2, rb2 = _lookup(pairs, b2, zero, m32)
                sb3, rb3 = _lookup(pairs, b3, zero, m32)
            g0 = _reconstruct(
                lut, 65568, a0, b0, sa0, ra0, sb0, rb0, m, zero, one, mask, m9, m14, split
            )
            S.vsts(x[chunk * 512 + 0], g0, m, "NORM_B16")
            g1 = _reconstruct(
                lut, 65568, a1, b1, sa1, ra1, sb1, rb1, m, zero, one, mask, m9, m14, split
            )
            S.vsts(x[chunk * 512 + 128], g1, m, "NORM_B16")
            g2 = _reconstruct(
                lut, 65568, a2, b2, sa2, ra2, sb2, rb2, m, zero, one, mask, m9, m14, split
            )
            S.vsts(x[chunk * 512 + 256], g2, m, "NORM_B16")
            g3 = _reconstruct(
                lut, 65568, a3, b3, sa3, ra3, sb3, rb3, m, zero, one, mask, m9, m14, split
            )
            S.vsts(x[chunk * 512 + 384], g3, m, "NORM_B16")


def _packed(n, cores):
    # At medium sizes a shorter last wave and normal L2 allocation
    # reduce padding and repeated DRAM transfers.
    waves = (n + cores * 10240 - 1) // (cores * 10240)
    tile = (n + cores * waves * 512 - 1) // (cores * waves * 512) * 512 if n < 2**24 else 10240
    read_policy = 0 if n < 2**24 else 4
    write_policy = 0 if n < 2**24 else 1

    @T.prim_func
    def short(
        A: T.Tensor((n,), "int16"),
        B: T.Tensor((n,), "int16"),
        L: T.Tensor((79088,), "int16"),
        Y: T.Tensor((n,), "int16"),
    ):
        with T.Kernel(cores) as bx:
            lut = T.alloc_shared((79088,), "int16")
            x = T.alloc_shared((tile,), "int16")
            y = T.alloc_shared((tile,), "int16")
            pairs = T.view(lut, shape=(39544,), dtype="int32")
            T.copy(L, lut)
            T.annotate_buffer_versions({x: 2, y: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
            ):
                base = (it * cores + bx) * tile
                count = T.min(n - base, tile)
                T.copy(A[base : base + count], x[:count], l2_cache_ctrl=read_policy)
                T.copy(B[base : base + count], y[:count], l2_cache_ctrl=read_policy)
                _packed_tile(x, y, lut, pairs, tile // 512, 0, 0, 0, False, True)
                T.copy(x[:count], Y[base : base + count], l2_cache_ctrl=write_policy)

    return tilelang.compile(short, target="ascend", out_idx=-1)


# A residual after removing primes through 31 is prime or one below 1024.
# High bits trigger an exact repair on original inputs for out-of-range values.
def _small16(n, cores):
    # Balance the last wave across all available vector cores.
    waves = (n + cores * 7168 - 1) // (cores * 7168)
    tile = (n + cores * waves * 512 - 1) // (cores * waves * 512) * 512

    @T.prim_func
    def short(
        A: T.Tensor((n,), "int16"),
        B: T.Tensor((n,), "int16"),
        L: T.Tensor((79088,), "int16"),
        M: T.Tensor((2560,), "int16"),
        Y: T.Tensor((n,), "int16"),
    ):
        with T.Kernel(cores) as bx:
            lut = T.alloc_shared((79088,), "int16")
            x = T.alloc_shared((tile,), "int16")
            y = T.alloc_shared((tile,), "int16")
            pairs = T.view(lut, shape=(39544,), dtype="int32")
            flag = T.alloc_shared((128,), "uint16")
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
                _compact_tile(x, y, lut, flag, tile, count, False)
                T.copy(x[:count], Y[base : base + count])
            with T.SimdVF():
                m = S.pset(16)
                S.vsts(flag[0], S.vcmax(S.vld(flag[0]), m), m, "NORM_B16")
            if flag[0] != T.uint16(0):
                T.copy(L, lut)
                for it in T.Pipelined(
                    T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
                ):
                    base = (it * cores + bx) * tile
                    count = T.min(n - base, tile)
                    T.copy(A[base : base + count], x[:count], l2_cache_ctrl=4)
                    T.copy(B[base : base + count], y[:count], l2_cache_ctrl=4)
                    _packed_tile(x, y, lut, pairs, tile // 512, 0, 0, 0, False, False)
                    T.copy(x[:count], Y[base : base + count], l2_cache_ctrl=1)

    return tilelang.compile(short, target="ascend", out_idx=-1)


def _rows(n, axis, inner, cores):
    pitch = (inner + 511) // 512 * 512
    rows = 4096 // pitch
    tile = rows * pitch
    step = rows * inner

    @T.prim_func
    def short(
        A: T.Tensor((axis, inner), "int16"),
        B: T.Tensor((axis,), "int16"),
        L: T.Tensor((79088,), "int16"),
        Y: T.Tensor((axis, inner), "int16"),
    ):
        with T.Kernel(cores) as bx:
            lut = T.alloc_shared((79088,), "int16")
            x = T.alloc_shared((tile,), "int16")
            y = T.alloc_shared((axis,), "int16")
            T.copy(B, y)
            panel = T.view(x, shape=(rows, pitch), dtype="int16")
            pairs = T.view(lut, shape=(39544,), dtype="int32")
            T.copy(L, lut)
            T.annotate_buffer_versions({x: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * step + cores * step, cores * step), num_stages=2
            ):
                row = (it * cores + bx) * rows
                count = T.min(axis - row, rows)
                T.copy(A[row : row + count, :], panel[:count, :inner])
                _packed_tile(x, y, lut, pairs, count * (pitch // 512), 0, row, pitch, False, False)
                T.copy(panel[:count, :inner], Y[row : row + count, :])

    return tilelang.compile(short, target="ascend", out_idx=-1)


def _cycle(n, axis, cores):
    tile = 4096

    @T.prim_func
    def short(
        A: T.Tensor((n,), "int16"),
        B: T.Tensor((axis,), "int16"),
        L: T.Tensor((79088,), "int16"),
        Y: T.Tensor((n,), "int16"),
    ):
        with T.Kernel(cores) as bx:
            lut = T.alloc_shared((79088,), "int16")
            x = T.alloc_shared((tile,), "int16")
            y = T.alloc_shared((tile + axis,), "int16")
            raw = T.alloc_shared((axis,), "int16")
            T.copy(B, raw)
            with T.SimtVF(threads=512):
                lane = T.get_thread_binding()
                for rep in T.serial((tile + axis + 511) // 512):
                    offset = rep * 512 + lane
                    if offset < tile + axis:
                        y[offset] = raw[T.truncmod(offset, axis)]
            pairs = T.view(lut, shape=(39544,), dtype="int32")
            T.copy(L, lut)
            T.annotate_buffer_versions({x: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
            ):
                base = (it * cores + bx) * tile
                count = T.min(n - base, tile)
                T.copy(A[base : base + count], x[:count], l2_cache_ctrl=4)
                shift = T.truncmod(base, axis)
                _packed_tile(x, y, lut, pairs, tile // 512, shift, 0, 0, True, False)
                T.copy(x[:count], Y[base : base + count], l2_cache_ctrl=1)

    return tilelang.compile(short, target="ascend", out_idx=-1)


@T.macro
def _repair_half(A, B, Y, k, index):
    a = T.alloc_local((1,), "float32")
    b = T.alloc_local((1,), "float32")
    a[0] = T.abs(T.cast(A[k], "float32"))
    b[0] = T.abs(T.cast(B[index], "float32"))
    if a[0] > 127.0 or b[0] > 255.0:
        while b[0] > 1.0:
            rem = T.abs(a[0] - T.nearbyint(a[0] / b[0]) * b[0])
            a[0] = b[0]
            b[0] = rem
        Y[k] = T.cast(T.cast(T.Select(b[0] == 0.0, a[0], b[0]), "int32"), "int16")


def _period(n, axis, inner, dtype, cores):
    scalar = axis == 1
    tile = 12288 if scalar else 6144
    threads = 1024
    period = axis * inner
    span = period + tile

    @T.prim_func
    def cached(
        A: T.Tensor((n,), "int16"),
        B: T.Tensor((axis,), "int16"),
        L: T.Tensor((32768,), "int16"),
        Y: T.Tensor((n,), "int16"),
    ):
        with T.Kernel(cores) as bx:
            x = T.alloc_shared((tile,), "int16")
            z = T.alloc_shared((tile,), "int16")
            lut = T.alloc_shared((128 if scalar else 32768,), "int16")
            if not scalar:
                seq = T.alloc_shared((span,), "int16")
            raw = T.alloc_shared((axis,), "int16")
            T.copy(B, raw)
            flag = T.alloc_shared((128,), "uint16")
            if scalar:
                start = (T.abs(T.cast(raw[0], "int32")) & 255) * 128
                T.copy(L[start : start + 128], lut)
            else:
                T.copy(L, lut)
                with T.SimtVF(threads=threads):
                    t = T.get_thread_binding()
                    for r in T.serial((span + threads - 1) // threads):
                        k = r * threads + t
                        if k < span:
                            seq[k] = raw[T.truncmod(T.truncdiv(k, inner), axis)]
            with T.SimdVF():
                init_mask = S.pset(16)
                init_value = S.vdup(T.uint16(0), "uint16")
                S.vsts(flag[0], init_value, init_mask, "NORM_B16")
            T.annotate_buffer_versions({x: 2, z: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
            ):
                base = (it * cores + bx) * tile
                count = T.min(n - base, tile)
                shift = T.truncmod(base, period)
                T.copy(A[base : base + count], x[:count])
                with T.SimdVF():
                    m = S.pset(16)
                    zero = S.vdup(T.int16(0), "int16")
                    m7 = S.vdup(T.int16(127), "int16")
                    m8 = S.vdup(T.int16(255), "int16")
                    invalid = S.alloc_local((1,), "int16")
                    invalid[0] = T.reinterpret(S.vld(flag[0]), "int16x128")
                    for j in T.serial(tile // 128):
                        la = S.vld(x[j * 128])
                        if scalar:
                            lb = S.vld(raw[0], "BRC_B16")
                        else:
                            pos = T.reinterpret(
                                S.vci(T.cast(shift + j * 128, "int16"), "int16"), "uint16x128"
                            )
                            lb = S.vgather2(seq[0], pos, m)
                        xmag = S.vabs(la, m)
                        ymag = S.vabs(lb, m)
                        low = S.vand(xmag, m7, m)
                        high = S.vand(ymag, m8, m)
                        diff = S.vor(S.vxor(low, xmag, m), S.vxor(high, ymag, m), m)
                        live = S.update_mask(T.max(0, count - j * 128), width=16)
                        invalid[0] = S.vor(invalid[0], S.vsel(diff, zero, live), m)
                        pair = low if scalar else S.vor(S.vshls(high, 7, m), low, m)
                        ans = S.vgather2(lut[0], T.reinterpret(pair, "uint16x128"), m)
                        S.vsts(z[j * 128], ans, m, "NORM_B16")
                    S.vsts(flag[0], T.reinterpret(invalid[0], "uint16x128"), m, "NORM_B16")
                T.copy(z[:count], Y[base : base + count])
            with T.SimdVF():
                m = S.pset(16)
                S.vsts(flag[0], S.vcmax(S.vld(flag[0]), m), m, "NORM_B16")
            if flag[0] != T.uint16(0):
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
                            _repair_half(A, B, Y, k, T.truncmod(T.truncdiv(k, inner), axis))

    return tilelang.compile(
        cached, target="ascend", out_idx=-1, pass_configs={"tl.disable_safe_memory_legalize": True}
    )


def _padded_repeat(n, axis, inner, dtype, cores):
    tile = 5120
    threads = 1024
    period = axis * inner
    span = period + tile
    visits = (period + tile - 1) // tile
    groups = (n // period) * visits

    @T.prim_func
    def cached(
        A: T.Tensor((n,), "int16"),
        B: T.Tensor((axis,), "int16"),
        L: T.Tensor((32768,), "int16"),
        Y: T.Tensor((n,), "int16"),
    ):
        with T.Kernel(cores) as bx:
            x = T.alloc_shared((tile,), "int16")
            lut = T.alloc_shared((32768,), "int16")
            seq = T.alloc_shared((span,), "int16")
            raw = T.alloc_shared((axis,), "int16")
            T.copy(B, raw)
            flag = T.alloc_shared((128,), "uint16")
            T.copy(L, lut)
            with T.SimtVF(threads=threads):
                t = T.get_thread_binding()
                for r in T.serial((period + threads - 1) // threads):
                    k = r * threads + t
                    if k < period:
                        seq[k] = raw[T.truncdiv(k, inner)]
            with T.SimdVF():
                init_mask = S.pset(16)
                init_value = S.vdup(T.uint16(0), "uint16")
                S.vsts(flag[0], init_value, init_mask, "NORM_B16")
            T.annotate_buffer_versions({x: 2})
            for it in T.Pipelined(T.truncdiv(groups + cores - 1 - bx, cores), num_stages=2):
                wave = it * cores + bx
                shift = T.truncmod(wave, visits) * tile
                base = T.truncdiv(wave, visits) * period + shift
                count = T.min(period - shift, tile)
                T.copy(A[base : base + count], x[:count])
                with T.SimdVF():
                    m = S.pset(16)
                    zero = S.vdup(T.int16(0), "int16")
                    m7 = S.vdup(T.int16(127), "int16")
                    m8 = S.vdup(T.int16(255), "int16")
                    invalid = S.alloc_local((1,), "int16")
                    invalid[0] = T.reinterpret(S.vld(flag[0]), "int16x128")
                    for j in T.serial(tile // 128):
                        la = S.vld(x[j * 128])
                        lb = S.vld(seq[shift + j * 128])
                        xmag = S.vabs(la, m)
                        ymag = S.vabs(lb, m)
                        low = S.vand(xmag, m7, m)
                        high = S.vand(ymag, m8, m)
                        diff = S.vor(S.vxor(low, xmag, m), S.vxor(high, ymag, m), m)
                        live = S.update_mask(T.max(0, count - j * 128), width=16)
                        invalid[0] = S.vor(invalid[0], S.vsel(diff, zero, live), m)
                        pair = S.vor(S.vshls(high, 7, m), low, m)
                        ans = S.vgather2(lut[0], T.reinterpret(pair, "uint16x128"), m)
                        S.vsts(x[j * 128], ans, m, "NORM_B16")
                    S.vsts(flag[0], T.reinterpret(invalid[0], "uint16x128"), m, "NORM_B16")
                T.copy(x[:count], Y[base : base + count])
            with T.SimdVF():
                m = S.pset(16)
                S.vsts(flag[0], S.vcmax(S.vld(flag[0]), m), m, "NORM_B16")
            if flag[0] != T.uint16(0):
                with T.SimtVF(threads=threads):
                    lane = T.get_thread_binding()
                    for r in T.serial(
                        T.truncdiv(groups + cores - 1 - bx, cores) * (tile // threads)
                    ):
                        wave = T.truncdiv(r, tile // threads) * cores + bx
                        offset = (
                            T.truncmod(wave, visits) * tile
                            + T.truncmod(r, tile // threads) * threads
                            + lane
                        )
                        k = T.truncdiv(wave, visits) * period + offset
                        if offset < period:
                            _repair_half(A, B, Y, k, T.truncdiv(offset, inner))

    return tilelang.compile(
        cached, target="ascend", out_idx=-1, pass_configs={"tl.disable_safe_memory_legalize": True}
    )


def _scalar_lut(cores):
    @T.prim_func
    def scalar_gcd(B: T.Tensor((1,), "int16"), L: T.Tensor((32784,), "int16")):
        with T.Kernel(cores) as bx, T.SimtVF(threads=1024):
            lane = T.get_thread_binding()
            for j in T.serial((32784 + cores * 1024 - 1) // (cores * 1024)):
                k = (j * cores + bx) * 1024 + lane
                if k < 32784:
                    x = T.alloc_local((1,), "float32")
                    y = T.alloc_local((1,), "float32")
                    x[0] = T.cast(k, "float32")
                    y[0] = T.abs(T.cast(B[0], "float32"))
                    while y[0] >= 2.0:
                        r = T.abs(x[0] - T.round(x[0] / y[0]) * y[0])
                        x[0] = y[0]
                        y[0] = r
                    L[k] = T.cast(T.cast(T.Select(y[0] == 0.0, x[0], y[0]), "int32"), "int16")

    return tilelang.compile(scalar_gcd, target="ascend", out_idx=-1)


def _scalar16(n, cores):
    tile = 16384

    @T.prim_func
    def remap(
        A: T.Tensor((n,), "int16"), L: T.Tensor((32784,), "int16"), Y: T.Tensor((n,), "int16")
    ):
        with T.Kernel(cores) as bx:
            lut = T.alloc_shared((32784,), "int16")
            x = T.alloc_shared((tile,), "int16")
            T.copy(L, lut)
            T.annotate_buffer_versions({x: 2})
            for it in T.Pipelined(
                T.truncdiv(n - 1 - bx * tile + cores * tile, cores * tile), num_stages=2
            ):
                base = (it * cores + bx) * tile
                count = T.min(n - base, tile)
                T.copy(A[base : base + count], x[:count], l2_cache_ctrl=4)
                with T.SimdVF():
                    m = S.pset(16)
                    for j in T.serial(tile // 512):
                        for z in T.unroll(4):
                            off = (j * 4 + z) * 128
                            mag = S.vabs(S.vld(x[off]), m)
                            res = S.vgather2(lut[0], T.reinterpret(mag, "uint16x128"), m)
                            S.vsts(x[off], res, m, "NORM_B16")
                T.copy(x[:count], Y[base : base + count], l2_cache_ctrl=1)

    return tilelang.compile(remap, target="ascend", out_idx=-1)
