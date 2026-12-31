"""Shared SIMD routines for factor-signature lookup and reconstruction."""

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


@T.macro
def _lookup_pair(pairs, left, right, m32):
    lo = S.vgather2(pairs[0], T.reinterpret(left, "uint32x64"), m32)
    hi = S.vgather2(pairs[0], T.reinterpret(right, "uint32x64"), m32)
    return S.vdintlv(T.reinterpret(lo, "int16x128"), T.reinterpret(hi, "int16x128"))


@T.macro
def _lookup(pairs, value, zero, m32):
    left, right = S.vintlv(value, zero)
    return _lookup_pair(pairs, left, right, m32)


@T.macro
def _reconstruct(lut, offset, a, b, sa, ra, sb, rb, m, zero, one, mask, m9, m14, split):
    # A signature stores a basis index in its low seven bits and nine
    # small-prime flags above it. The residual encodes up to two large primes.
    pair = S.vadd(S.vmuls(S.vand(sa, mask, m), 114, m), S.vand(sb, mask, m), m)
    g = S.vgather2(lut[offset], T.reinterpret(pair, "uint16x128"), m)
    shared = S.vshrs(T.reinterpret(S.vand(sa, sb, m), "uint16x128"), 7, m)
    common = S.vgather2(lut[offset + 13008], shared, m)
    if split:
        twoa = S.vcmps(T.reinterpret(ra, "uint16x128"), 49152, m, "lt")
        ah = S.vadds(S.vshls(S.vand(ra, S.vsel(m9, m14, twoa), m), 1, m), 1, m)
        ap = S.vsel(
            S.vor(
                T.reinterpret(S.vshrs(T.reinterpret(ra, "uint16x128"), 8, m), "int16x128"), one, m
            ),
            one,
            twoa,
        )
        twob = S.vcmps(T.reinterpret(rb, "uint16x128"), 49152, m, "lt")
        bh = S.vadds(S.vshls(S.vand(rb, S.vsel(m9, m14, twob), m), 1, m), 1, m)
        bp = S.vsel(
            S.vor(
                T.reinterpret(S.vshrs(T.reinterpret(rb, "uint16x128"), 8, m), "int16x128"), one, m
            ),
            one,
            twob,
        )
    else:
        twoa = S.vcmps(T.reinterpret(ra, "uint16x128"), 16384, m, "ge")
        twob = S.vcmps(T.reinterpret(rb, "uint16x128"), 16384, m, "ge")
        ah = S.vadds(S.vshls(S.vsel(S.vand(ra, m9, m), ra, twoa), 1, m), 1, m)
        bh = S.vadds(S.vshls(S.vsel(S.vand(rb, m9, m), rb, twob), 1, m), 1, m)
        al = T.reinterpret(S.vshrs(T.reinterpret(ra, "uint16x128"), 9, m), "int16x128")
        bl = T.reinterpret(S.vshrs(T.reinterpret(rb, "uint16x128"), 9, m), "int16x128")
        ap = S.vsel(S.vadds(S.vshls(al, 1, m), -27, m), one, twoa)
        bp = S.vsel(S.vadds(S.vshls(bl, 1, m), -27, m), one, twob)
    same = S.vcmp(ap, bp, m, "eq")
    cross = S.vsel(ap, one, S.vcmp(ap, bh, m, "eq"))
    other = S.vsel(ah, cross, S.vcmp(ah, bp, m, "eq"))
    second = S.vsel(ah, S.vsel(one, other, same), S.vcmp(ah, bh, m, "eq"))
    odd = S.vmul(S.vsel(ap, one, same), second, m)
    both = S.vor(a, b, m)
    twos = S.vand(both, S.vsub(zero, both, m), m)
    result = S.vmul(S.vmul(odd, twos, m), S.vmul(common, g, m), m)
    if split:
        smallest = S.vmin(T.reinterpret(a, "uint16x128"), T.reinterpret(b, "uint16x128"), m)
        return S.vsel(both, result, S.vcmps(smallest, 0, m, "eq"))
    else:
        az = S.vsel(b, result, S.vcmps(a, 0, m, "eq"))
        return S.vsel(a, az, S.vcmps(b, 0, m, "eq"))


@T.macro
def _store_words(x, index, value, zero, m):
    lo, hi = S.vintlv(value, zero)
    S.vsts(x[index * 256], lo, m, "NORM_B16")
    S.vsts(x[index * 256 + 128], hi, m, "NORM_B16")


@T.macro
def _compact_pair(lut, value, m):
    index = T.reinterpret(value, "uint16x128")
    return S.vgather2(lut[0], index, m), S.vgather2(lut[1024], index, m)


@T.macro
def _compact_gcd(lut, a, b, sa, ra, sb, rb, m, zero, one, mask):
    shared = S.vand(sa, sb, m)
    g = S.vgather2(lut[2048], T.reinterpret(S.vand(shared, mask, m), "uint16x128"), m)
    common = S.vgather2(lut[2304], S.vshrs(T.reinterpret(shared, "uint16x128"), 8, m), m)
    odd = S.vsel(ra, one, S.vcmp(ra, rb, m, "eq"))
    both = S.vor(a, b, m)
    twos = S.vand(both, S.vsub(zero, both, m), m)
    result = S.vmul(S.vmul(odd, twos, m), S.vmul(common, g, m), m)
    fixed = S.vsel(a, result, S.vcmp(a, b, m, "eq"))
    az = S.vsel(b, fixed, S.vcmps(a, 0, m, "eq"))
    return S.vsel(a, az, S.vcmps(b, 0, m, "eq"))


@T.macro
def _compact_load(x, y, index, word, invalid, count, m, zero, limit, outside):
    if word:
        la, ha = S.vld2(x[index * 256])
        lb, hb = S.vld2(y[index * 256])
        err = S.vor(S.vxor(ha, S.vshrs(la, 15, m), m), S.vxor(hb, S.vshrs(lb, 15, m), m), m)
        amag = S.vabs(la, m)
        bmag = S.vabs(lb, m)
    else:
        amag = S.vabs(S.vld(x[index * 128]), m)
        bmag = S.vabs(S.vld(y[index * 128]), m)
    a = S.vand(amag, limit, m)
    b = S.vand(bmag, limit, m)
    diff = S.vand(S.vor(amag, bmag, m), outside, m)
    live = S.update_mask(T.max(0, count - index * 128), width=16)
    if word:
        invalid[0] = S.vor(invalid[0], S.vsel(S.vor(diff, err, m), zero, live), m)
    else:
        invalid[0] = S.vor(invalid[0], S.vsel(diff, zero, live), m)
    return a, b


@T.macro
def _compact_tile(x, y, lut, flag, tile, count, word):
    # Four vectors at a time for halfwords, two for words. Issue all gathers
    # before arithmetic so independent lookups can overlap.
    with T.SimdVF():
        m = S.pset(16)
        zero = S.vdup(T.int16(0), "int16")
        one = S.vdup(T.int16(1), "int16")
        mask = S.vdup(T.int16(255), "int16")
        invalid = S.alloc_local((1,), "int16")
        invalid[0] = T.reinterpret(S.vld(flag[0]), "int16x128")
        limit = S.vdup(T.int16(1023), "int16")
        outside = S.vdup(T.int16(-1024), "int16")
        lanes = 2 if word else 4
        for chunk in T.serial(tile // (128 * lanes)):
            a0, b0 = _compact_load(
                x, y, chunk * lanes, word, invalid, count, m, zero, limit, outside
            )
            a1, b1 = _compact_load(
                x, y, chunk * lanes + 1, word, invalid, count, m, zero, limit, outside
            )
            if not word:
                a2, b2 = _compact_load(
                    x, y, chunk * lanes + 2, word, invalid, count, m, zero, limit, outside
                )
                a3, b3 = _compact_load(
                    x, y, chunk * lanes + 3, word, invalid, count, m, zero, limit, outside
                )
            sa0, ra0 = _compact_pair(lut, a0, m)
            sa1, ra1 = _compact_pair(lut, a1, m)
            if not word:
                sa2, ra2 = _compact_pair(lut, a2, m)
                sa3, ra3 = _compact_pair(lut, a3, m)
            sb0, rb0 = _compact_pair(lut, b0, m)
            sb1, rb1 = _compact_pair(lut, b1, m)
            if not word:
                sb2, rb2 = _compact_pair(lut, b2, m)
                sb3, rb3 = _compact_pair(lut, b3, m)
            g0 = _compact_gcd(lut, a0, b0, sa0, ra0, sb0, rb0, m, zero, one, mask)
            if word:
                _store_words(x, chunk * 2, g0, zero, m)
            else:
                S.vsts(x[chunk * 512], g0, m, "NORM_B16")
            g1 = _compact_gcd(lut, a1, b1, sa1, ra1, sb1, rb1, m, zero, one, mask)
            if word:
                _store_words(x, chunk * 2 + 1, g1, zero, m)
            else:
                S.vsts(x[chunk * 512 + 128], g1, m, "NORM_B16")
                g2 = _compact_gcd(lut, a2, b2, sa2, ra2, sb2, rb2, m, zero, one, mask)
                S.vsts(x[chunk * 512 + 256], g2, m, "NORM_B16")
                g3 = _compact_gcd(lut, a3, b3, sa3, ra3, sb3, rb3, m, zero, one, mask)
                S.vsts(x[chunk * 512 + 384], g3, m, "NORM_B16")
        S.vsts(flag[0], T.reinterpret(invalid[0], "uint16x128"), m, "NORM_B16")
