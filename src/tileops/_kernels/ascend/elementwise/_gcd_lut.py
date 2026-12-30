"""Device-resident, read-only tables shared between GCD kernels.

Only the table contents are cached. On a miss, wait for the initializer to
finish before publishing the result to kernels running on other streams.
"""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch

# Possible residual products of primes up to 31 after one copy of each
# signature factor has been removed. This describes the full int16 domain.
# fmt: off
_BASIS = (1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,39,45,49,51,55,57,
          63,65,69,75,77,81,85,87,91,93,95,99,115,117,119,121,125,133,135,143,
          145,147,153,155,161,169,171,175,189,203,217,225,243,245,261,275,279,
          289,297,319,325,341,343,361,375,377,403,405,435,441,465,493,527,529,
          551,589,625,667,675,713,725,729,775,783,837,841,875,899,961,1331,1421,
          1519,2187,2197,2349,2401,2511,2523,2697,2883,3125,3625,3875,4205,
          4495,4805,24389,26071,27869,29791)
# fmt: on


def _make_lut(cores, split=False):
    @T.prim_func
    def initialize(
        P: T.Tensor((19,), "int32"), V: T.Tensor((114,), "int32"), L: T.Tensor((79088,), "int16")
    ):
        with T.Kernel(cores) as bx, T.SimtVF(threads=512):
            t = T.get_thread_binding()
            for z in T.serial((32784 + 512 * cores - 1) // (512 * cores)):
                n = (z * cores + bx) * 512 + t
                if n < 32784:
                    rem = T.alloc_local((1,), "int32")
                    sig = T.alloc_local((1,), "int32")
                    rem[0] = T.Select(n > 0 and n <= 32768, n, 1)
                    sig[0] = 0
                    while rem[0] % 2 == 0:
                        rem[0] = rem[0] // 2
                    for j in T.serial(9):
                        prime = P[j]
                        if rem[0] % prime == 0:
                            rem[0] = rem[0] // prime
                            sig[0] = sig[0] | (1 << j)
                    raw = rem[0]
                    for j in T.serial(9, 19):
                        prime = P[j]
                        while rem[0] % prime == 0:
                            rem[0] = rem[0] // prime
                    smooth = raw // rem[0]
                    l = T.alloc_local((1,), "int32")
                    h = T.alloc_local((1,), "int32")
                    l[0] = 0
                    h[0] = 113
                    while l[0] < h[0]:
                        mid = (l[0] + h[0]) // 2
                        if V[mid] < smooth:
                            l[0] = mid + 1
                        else:
                            h[0] = mid
                    L[2 * n] = T.cast((sig[0] << 7) + l[0], "int16")
                    lo = T.alloc_local((1,), "int32")
                    lo[0] = 37
                    while lo[0] * lo[0] <= rem[0] and rem[0] % lo[0] != 0:
                        lo[0] += 2
                    # In the split layout a pair p <= q uses 7 bits for p//2
                    # and 9 bits for q//2. Here p <= 181 and q <= 32768//37.
                    # Codes starting at 0xc000 hold a single odd factor.
                    if lo[0] * lo[0] <= rem[0]:
                        L[2 * n + 1] = T.cast(
                            ((lo[0] // 2 if split else 32 + (lo[0] - 37) // 2) << 9)
                            + (rem[0] // lo[0] // 2),
                            "int16",
                        )
                    else:
                        L[2 * n + 1] = T.cast(rem[0] // 2 + (49152 if split else 0), "int16")
            for z in T.serial((13008 + 512 * cores - 1) // (512 * cores)):
                n = (z * cores + bx) * 512 + t
                if n < 12996:
                    u = T.alloc_local((1,), "int32")
                    v = T.alloc_local((1,), "int32")
                    u[0] = V[n // 114]
                    v[0] = V[n % 114]
                    while v[0] != 0:
                        tmp = u[0] % v[0]
                        u[0] = v[0]
                        v[0] = tmp
                    L[65568 + n] = T.cast(u[0], "int16")
                if n < 512:
                    p = T.alloc_local((1,), "int32")
                    p[0] = 1
                    for j in T.serial(9):
                        if ((n >> j) & 1) != 0:
                            p[0] = (p[0] * P[j]) & 65535
                    L[78576 + n] = T.cast(p[0], "int16")

    return tilelang.compile(initialize, target="ascend", out_idx=-1)


@lru_cache(maxsize=32)
def _constants(device, cores, split=False):
    factors = (3, 3, 5, 7, 11, 13, 17, 19, 23, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)
    data = _make_lut(cores, split)(
        torch.tensor(factors, dtype=torch.int32, device=device),
        torch.tensor(_BASIS, dtype=torch.int32, device=device),
    )
    torch.npu.current_stream(device).synchronize()
    return data


def _compact_table(cores):
    # The mask records prime multiples in the bounded 10-bit input range.
    # A residual has one distinct prime, since 37 * 37 exceeds 1023.
    # A residual square can only occur for a whole odd input above 511.
    # Equal magnitudes use the original input and preserve that square.
    @T.prim_func
    def init(P: T.Tensor((16,), "int32"), M: T.Tensor((2560,), "int16")):
        with T.Kernel(T.min(cores, 8)) as bx, T.SimtVF(threads=128):
            t = T.get_thread_binding()
            for k in T.serial((8 + cores - 1) // cores):
                n = (k * cores + bx) * 128 + t
                if n < 1024:
                    rem = T.alloc_local((1,), "int32")
                    flags = T.alloc_local((1,), "int32")
                    rem[0] = T.max(1, n)
                    flags[0] = 0
                    while rem[0] % 2 == 0:
                        rem[0] = rem[0] // 2
                    for j in T.serial(16):
                        p = P[j]
                        if rem[0] % p == 0:
                            flags[0] = flags[0] | (1 << j)
                            rem[0] = rem[0] // p
                    M[n] = T.cast(flags[0], "int16")
                    M[1024 + n] = T.cast(T.Select(rem[0] == 9, 3, rem[0]), "int16")
                if n < 512:
                    prod = T.alloc_local((1,), "int32")
                    prod[0] = 1
                    for j in T.serial(8):
                        if ((n >> j) & 1) != 0:
                            prod[0] = (prod[0] * P[(n >> 8) * 8 + j]) & 65535
                    M[2048 + n] = T.cast(prod[0], "int16")

    return tilelang.compile(init, target="ascend", out_idx=-1)


@lru_cache(maxsize=32)
def _compact_data(device, cores):
    P = (3, 3, 3, 3, 5, 5, 5, 7, 7, 11, 13, 17, 19, 23, 29, 31)
    data = _compact_table(cores)(torch.tensor(P, dtype=torch.int32, device=device))
    torch.npu.current_stream(device).synchronize()
    return data


def _word_table(cores, transform=False, direct=False):
    storage = 17160 if transform else 768

    @T.prim_func
    # A divisor d only needs centered positive residues up to floor(d/2).
    # Through row d the triangular table occupies floor(d*d/4) slots.
    def residues(L: T.Tensor((147456,), "uint8"), R: T.Tensor((storage,), "int32")):
        with T.Kernel(cores) as bx, T.SimtVF(threads=512):
            t = T.get_thread_binding()
            for z in T.serial((147456 + cores * 512 - 1) // (cores * 512)):
                pos = (z * cores + bx) * 512 + t
                if pos < 768:
                    R[pos] = T.cast(
                        T.truncdiv(T.uint32(4294967295), T.cast(T.max(pos, 1), "uint32")),
                        "int32",
                    )
                # Consecutive Farey fractions enclose each ratio bin center.
                # The coefficient rows have determinant +/-1, preserving GCD.
                # Pick the smaller center residual plus a denominator penalty.
                if transform and pos < 16392:
                    a0 = T.alloc_local((1,), "int32")
                    a1 = T.alloc_local((1,), "int32")
                    b0 = T.alloc_local((1,), "int32")
                    b1 = T.alloc_local((1,), "int32")
                    a0[0] = 0
                    a1[0] = 1
                    b0[0] = 1
                    b1[0] = 1
                    while a1[0] + b1[0] <= 223:
                        top = a0[0] + b0[0]
                        bottom = a1[0] + b1[0]
                        if top * 32768 <= (2 * pos + 1) * bottom:
                            a0[0] = top
                            a1[0] = bottom
                        else:
                            b0[0] = top
                            b1[0] = bottom
                    pa = T.cast(a0[0] + (a1[0] << 8), "uint32")
                    pb = T.cast(b0[0] + (b1[0] << 8), "uint32")
                    # For denominator one, retain the old divisor. Rounding a quotient
                    # at an integer can otherwise push its transformed pair past INT_MAX.
                    err0 = T.abs(32768 * a0[0] - (2 * pos + 1) * a1[0]) * 2 + a1[0]
                    err1 = T.abs(32768 * b0[0] - (2 * pos + 1) * b1[0]) * 2 + b1[0]
                    first = T.Select(err0 <= err1, pa, pb)
                    second = T.Select(err0 <= err1, pb, pa)
                    upper = T.Select((first >> 8) == T.uint32(1), T.uint32(1), second)
                    R[768 + pos] = T.cast(first + (upper << 16), "int32")
                if pos < 147456:
                    a = T.alloc_local((1,), "int32")
                    b = T.alloc_local((1,), "int32")
                    low = T.alloc_local((1,), "int32")
                    high = T.alloc_local((1,), "int32")
                    low[0] = 1
                    high[0] = 768
                    while low[0] < high[0]:
                        mid = (low[0] + high[0]) // 2
                        if mid * mid // 4 < pos:
                            low[0] = mid + 1
                        else:
                            high[0] = mid
                    a[0] = low[0]
                    b[0] = pos - (low[0] - 1) * (low[0] - 1) // 4
                    if direct and pos >= 65536:
                        a[0] = (pos >> 8) & 255
                        b[0] = pos & 255
                    while b[0] != 0:
                        r = T.truncmod(a[0], b[0])
                        a[0] = b[0]
                        b[0] = r
                    L[pos] = T.cast(a[0], "uint8")

    return tilelang.compile(residues, target="ascend")


@lru_cache(maxsize=32)
def _word_data(device, cores, transform=False, direct=False):
    storage = 17160 if transform else 768
    data = torch.empty((147456,), dtype=torch.uint8, device=device)
    inv = torch.empty((storage,), dtype=torch.int32, device=device)
    _word_table(cores, transform, direct)(data, inv)
    torch.npu.current_stream(device).synchronize()
    return data, inv


def _factor_table(cores):
    @T.prim_func
    def residues(L: T.Tensor((65536,), "uint8"), D: T.Tensor((16384,), "int32")):
        with T.Kernel(cores) as bx, T.SimtVF(threads=512):
            t = T.get_thread_binding()
            for z in T.serial((65536 + cores * 512 - 1) // (cores * 512)):
                pos = (z * cores + bx) * 512 + t
                if pos < 65536:
                    a = T.alloc_local((1,), "int32")
                    b = T.alloc_local((1,), "int32")
                    a[0] = 2 * (pos // 256) + 1
                    b[0] = pos % 256
                    while b[0] != 0:
                        r = T.truncmod(a[0], b[0])
                        a[0] = b[0]
                        b[0] = r
                    L[pos] = T.cast(a[0], "uint8")
                if pos < 16384:
                    odd = T.alloc_local((1,), "int32")
                    odd[0] = T.max(1, pos)
                    while (odd[0] & 1) == 0:
                        odd[0] = odd[0] >> 1
                    first = T.alloc_local((1,), "int32")
                    first[0] = 1
                    for u in T.serial(63):
                        p = 3 + u * 2
                        if p * p <= odd[0] and T.truncmod(odd[0], p) == 0:
                            first[0] = p
                    q = T.truncdiv(odd[0], first[0])
                    # If the balanced odd factors overlap, try a coprime split.
                    separated = T.alloc_local((1,), "int32")
                    separated[0] = 0
                    second = T.alloc_local((1,), "int32")
                    second[0] = q
                    if q > 511:
                        separated[0] = 1
                    else:
                        for u in T.serial(64):
                            cand = 1 + 2 * u
                            if T.truncmod(odd[0], cand) == 0 and separated[0] == 0:
                                alt = T.truncdiv(odd[0], cand)
                                a1 = T.alloc_local((1,), "int32")
                                b1 = T.alloc_local((1,), "int32")
                                a1[0] = alt
                                b1[0] = cand
                                while b1[0] != 0:
                                    tmp = T.truncmod(a1[0], b1[0])
                                    a1[0] = b1[0]
                                    b1[0] = tmp
                                if a1[0] == 1 and alt <= 511:
                                    first[0] = cand
                                    second[0] = alt
                                    separated[0] = 1
                    power = T.alloc_local((1,), "int32")
                    power[0] = 0
                    if pos != 0:
                        power[0] = 1
                        while (pos >> (power[0] - 1)) != odd[0]:
                            power[0] += 1
                    # For odd numbers below 12000 the larger balanced
                    # factor is either at most 511 or a prime.
                    D[pos] = T.Select(
                        pos < 12000,
                        (first[0] << 24) | (second[0] << 10) | power[0] | ((1 - separated[0]) << 5),
                        0,
                    )

    return tilelang.compile(residues, target="ascend")


@lru_cache(maxsize=32)
def _factor_data(device, cores):
    data = torch.empty((65536,), dtype=torch.uint8, device=device)
    desc = torch.empty((16384,), dtype=torch.int32, device=device)
    _factor_table(cores)(data, desc)
    torch.npu.current_stream(device).synchronize()
    return data, desc


@lru_cache(maxsize=64)
def _residue_data(device, cores, rows, columns, dtype):
    """Tabulate gcd(divisor, residue) in row-major order."""
    length = rows * columns

    @T.prim_func
    def residues(L: T.Tensor((length,), dtype)):
        with T.Kernel(cores) as bx, T.SimtVF(threads=512):
            t = T.get_thread_binding()
            for z in T.serial((length + cores * 512 - 1) // (cores * 512)):
                pos = (z * cores + bx) * 512 + t
                if pos < length:
                    a = T.alloc_local((1,), "int32")
                    b = T.alloc_local((1,), "int32")
                    a[0] = pos // columns
                    b[0] = pos % columns
                    while b[0] != 0:
                        r = T.truncmod(a[0], b[0])
                        a[0] = b[0]
                        b[0] = r
                    L[pos] = T.cast(a[0], dtype)

    data = torch.empty(length, dtype=getattr(torch, dtype), device=device)
    tilelang.compile(residues, target="ascend")(data)
    torch.npu.current_stream(device).synchronize()
    return data
