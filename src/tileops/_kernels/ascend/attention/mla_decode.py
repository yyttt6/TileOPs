"""Split-KV latent attention for dense and paged decode on Ascend."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F
from tilelang.layout import make_ascend_compact_nz_layout

from tileops._kernels.attention.call_spec import (
    MLADecodeFwdInterface,
    MLAPagedFwdInterface,
)
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


@functools.lru_cache(maxsize=64)
def _partials(
    sq,
    h,
    g,
    dim,
    rope,
    dtype,
    scale,
    ns,
    ps,
    fp8,
    causal,
    fuse_output=False,
    wide_keys=False,
    full_heads=False,
    overlap_pages=False,
    dual_projection=False,
    reciprocal_output=False,
):
    dense = not ps
    b = T.dynamic("batch")
    nk = T.dynamic("keys_or_pool")
    width = T.dynamic("page_table_width")
    hg = h // g
    if full_heads:
        assert dense and fuse_output and (h, g, dim, rope) == (128, 1, 512, 64)
    paired_pages = (
        overlap_pages
        and ps == 64
        and ns == 1
        and not fp8
        and (h, g, dim, rope) == (128, 1, 512, 64)
    )
    lanes = full_heads or paired_pages
    bm = 128 if full_heads or overlap_pages else (32 if hg <= 32 else 64)
    bn = 128 if wide_keys or paired_pages else 64
    assert not wide_keys or (dense and not fp8)
    ht = (hg + bm - 1) // bm
    qp = (dim + 63) // 64 * 64
    rp = (rope + 63) // 64 * 64
    dq = qp + rp
    native_page = fp8 and ps % bn == 0 and dim == qp and rope == rp
    short_split = (
        native_page
        and ps == 64
        and h == 64
        and g == 1
        and sq == 1
        and dim == 512
        and rope == 64
        and ns == 1
        and dtype == "bfloat16"
    )
    if short_split:
        bn = 128
    kt = "uint8" if fp8 else dtype
    shape = (b, nk, g, qp) if dense else (nk, dim + rope)
    direct_stats = paired_pages or short_split
    partial_shape = (b, sq, h, dim) if fuse_output or direct_stats else (b, sq, g, ht, ns, bm, qp)
    assert not fuse_output or (dense and ns == 1 and hg % bm == 0 and dim == qp)

    def decode(raw):
        if not fp8:
            return raw
        u = T.cast(raw, "uint32")
        e = (u >> 3) & 15
        m = u & 7
        mag = T.if_then_else(
            e == 0,
            T.cast(m, "float32") * 0.001953125,
            T.reinterpret(((e + 120) << 23) | (m << 20), "float32"),
        )
        return T.if_then_else(
            (u & 127) == 127,
            T.reinterpret(T.uint32(0x7FC00000), "float32"),
            T.if_then_else((u & 128) != 0, -mag, mag),
        )

    positive_default = full_heads and scale == 576**-0.5

    @T.macro
    def dense_softmax(su, pu, maxv, denom, alpha, slot):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            active = T.simd.pset(16, "PAT_VL64")
            prior = T.simd.vld(maxv[0])
            probability_ptr = T.simd.make_ubuf_ptr(T.access_ptr(pu[0, 0], "w", 129, 64), dtype)
            maxima = T.simd.alloc_local((4,), "float32")
            for lane in T.unroll(4, explicit=True):
                maxima[lane] = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for k0 in range(0, 128, 4):
                for lane in T.unroll(4, explicit=True):
                    if positive_default:
                        x = T.simd.vld(su[k0 + lane, 0])
                    else:
                        x = T.simd.vmuls(T.simd.vld(su[k0 + lane, 0]), T.float32(scale), full)
                    maxima[lane] = T.simd.vmax(maxima[lane], x, full)
            ab = T.simd.vmax(maxima[0], maxima[1], full)
            cd = T.simd.vmax(maxima[2], maxima[3], full)
            # Positive scaling preserves the order of the unmasked logits.
            if positive_default:
                peak = T.simd.vmax(
                    prior, T.simd.vmuls(T.simd.vmax(ab, cd, full), T.float32(scale), full), full
                )
            else:
                peak = T.simd.vmax(prior, T.simd.vmax(ab, cd, full), full)
            weight = T.simd.vexpdif(prior, peak, full)
            T.simd.vsts(alpha[slot], weight, full, dist="NORM_B32")
            T.simd.vsts(maxv[0], peak, full, dist="NORM_B32")
            sums = T.simd.alloc_local((4,), "float32")
            for lane in T.unroll(4, explicit=True):
                sums[lane] = T.simd.vdup(T.float32(0), "float32", full)
            for k0 in range(0, 128, 4):
                for lane in T.unroll(4, explicit=True):
                    score = T.simd.vmuls(T.simd.vld(su[k0 + lane, 0]), T.float32(scale), full)
                    prob = T.simd.alloc_var("float32")
                    prob = T.simd.vexpdif(score, peak, full)
                    sums[lane] = T.simd.vadd(sums[lane], prob, full)
                    rounded = T.simd.vcvt(prob, dtype, full, round="ROUND_R", sat=False, part=0)
                    packed = T.simd.vpack(T.reinterpret(rounded, "uint32x64"), part=0)
                    probability_ptr = T.simd.vsstb(
                        T.reinterpret(packed, dtype + "x128"),
                        probability_ptr,
                        T.int32((129 << 16) | 1),
                        active,
                        update=True,
                    )
            lo = T.simd.vadd(sums[0], sums[1], full)
            hi = T.simd.vadd(sums[2], sums[3], full)
            total = T.simd.vadd(
                T.simd.vmul(T.simd.vld(denom[0]), weight, full), T.simd.vadd(lo, hi, full), full
            )
            T.simd.vsts(denom[0], total, full, dist="NORM_B32")

    @T.macro
    def head_softmax(su, pu, maxv, denom, alpha, slot, count, masked, rotated):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            active = T.simd.pset(16, "PAT_VL64")
            neg = T.simd.vdup(T.float32(-3.402823e38), "float32", full)
            zero = T.simd.vdup(T.float32(0), "float32", full)
            prior = T.simd.vld(maxv[0])
            probability_ptr = T.simd.make_ubuf_ptr(T.access_ptr(pu[0, 0], "w", 129, 64), dtype)
            maxima = T.simd.alloc_local((4,), "float32")
            for lane in T.unroll(4, explicit=True):
                maxima[lane] = T.simd.vdup(T.float32(-3.402823e38), "float32", full)
            for k0 in range(0, 128, 4):
                for lane in T.unroll(4, explicit=True):
                    x = T.simd.vmuls(T.simd.vld(su[k0 + lane, 0]), T.float32(scale), full)
                    if masked:
                        hidden = T.simd.update_mask(
                            (
                                64
                                * T.min(1, T.max(0, k0 + lane + 1 - count))
                                * (T.min(1, T.max(0, 64 - k0 - lane)) if rotated else 1)
                            ),
                            32,
                        )
                        maxima[lane] = T.simd.vmax(maxima[lane], T.simd.vsel(neg, x, hidden), full)
                    else:
                        maxima[lane] = T.simd.vmax(maxima[lane], x, full)
            ab = T.simd.vmax(maxima[0], maxima[1], full)
            cd = T.simd.vmax(maxima[2], maxima[3], full)
            peak = T.simd.vmax(prior, T.simd.vmax(ab, cd, full), full)
            weight = T.simd.vexpdif(prior, peak, full)
            T.simd.vsts(alpha[slot], weight, full, dist="NORM_B32")
            T.simd.vsts(maxv[0], peak, full, dist="NORM_B32")
            sums = T.simd.alloc_local((4,), "float32")
            for lane in T.unroll(4, explicit=True):
                sums[lane] = T.simd.vdup(T.float32(0), "float32", full)
            for k0 in range(0, 128, 4):
                for lane in T.unroll(4, explicit=True):
                    score = T.simd.vmuls(T.simd.vld(su[k0 + lane, 0]), T.float32(scale), full)
                    prob = T.simd.alloc_var("float32")
                    if masked:
                        invisible = T.simd.update_mask(
                            (
                                64
                                * T.min(1, T.max(0, k0 + lane + 1 - count))
                                * (T.min(1, T.max(0, 64 - k0 - lane)) if rotated else 1)
                            ),
                            32,
                        )
                        prob = T.simd.vsel(
                            zero,
                            T.simd.vexpdif(T.simd.vsel(neg, score, invisible), peak, full),
                            invisible,
                        )
                    else:
                        prob = T.simd.vexpdif(score, peak, full)
                    sums[lane] = T.simd.vadd(sums[lane], prob, full)
                    rounded = T.simd.vcvt(prob, dtype, full, round="ROUND_R", sat=False, part=0)
                    packed = T.simd.vpack(T.reinterpret(rounded, "uint32x64"), part=0)
                    probability_ptr = T.simd.vsstb(
                        T.reinterpret(packed, dtype + "x128"),
                        probability_ptr,
                        T.int32((129 << 16) | 1),
                        active,
                        update=True,
                    )
            lo = T.simd.vadd(sums[0], sums[1], full)
            hi = T.simd.vadd(sums[2], sums[3], full)
            total = T.simd.vadd(
                T.simd.vmul(T.simd.vld(denom[0]), weight, full), T.simd.vadd(lo, hi, full), full
            )
            T.simd.vsts(denom[0], total, full, dist="NORM_B32")

    @T.macro
    def project_pairs(it, vl, pa, vb, pv, pv_odd, part, part_odd, alpha, acc):
        for fragment in T.serial(2):
            d = (2 * fragment + 0) * 128
            T.copy(vl[:, d : d + 128], vb, transpose=True)
            T.gemm(
                pa,
                vb,
                pv,
                transpose_A=True,
                transpose_B=True,
                clear_accum=True,
            )
            T.dual_copy(pv, part)
            with T.SimdVF():
                full = T.simd.pset(32)
                for rr in T.serial(64):
                    weight = T.simd.vld(alpha[(1 - it % 2) * 64 + rr], dist="BRC_B32")
                    for u in T.unroll(2, explicit=True):
                        prev = T.simd.vmul(T.simd.vld(acc[rr, d + u * 64]), weight, full)
                        T.simd.vsts(
                            acc[rr, d + u * 64],
                            T.simd.vadd(prev, T.simd.vld(part[rr, u * 64]), full),
                            full,
                        )
            d = (2 * fragment + 1) * 128
            T.copy(vl[:, d : d + 128], vb, transpose=True)
            T.gemm(
                pa,
                vb,
                pv_odd,
                transpose_A=True,
                transpose_B=True,
                clear_accum=True,
            )
            T.dual_copy(pv_odd, part_odd)
            with T.SimdVF():
                full = T.simd.pset(32)
                for rr in T.serial(64):
                    weight = T.simd.vld(alpha[(1 - it % 2) * 64 + rr], dist="BRC_B32")
                    for u in T.unroll(2, explicit=True):
                        prev = T.simd.vmul(T.simd.vld(acc[rr, d + u * 64]), weight, full)
                        T.simd.vsts(
                            acc[rr, d + u * 64],
                            T.simd.vadd(prev, T.simd.vld(part_odd[rr, u * 64]), full),
                            full,
                        )

    if full_heads and positive_default and sq == 1 and ns == 1 and wide_keys:

        @T.prim_func
        def main_overlap(
            q: T.Tensor((b, 1, 1, 128, 576), dtype),
            keys: T.Tensor((b, nk, 1, 512), dtype),
            kpe: T.Tensor((b, nk, 1, 64), dtype),
            live_dense: T.int32,
            numer: T.Tensor((b, 1, 128, 512), dtype),
        ):
            with T.MixedKernel(b) as (bx, sub):
                count = T.ceildiv(T.max(live_dense, 0), 128)
                ql = T.alloc_l1((128, 576), dtype)
                kl = T.alloc_l1((128, 512), dtype)
                vl = T.alloc_l1((128, 512), dtype)
                rl = T.alloc_l1((128, 64), dtype)
                prob = T.alloc_l1((128, 128), dtype)
                la = T.alloc_l0a((128, 64), dtype)
                lb = T.alloc_l0b((128, 64), dtype)
                pa = T.alloc_l0a((128, 128), dtype)
                vb = T.alloc_l0b((128, 128), dtype)
                score = T.alloc_l0c((128, 128), "float32")
                pv = T.alloc_l0c((128, 128), "float32")
                su = T.alloc_shared((128, 64), "float32")
                pu = T.alloc_shared((129, 64), dtype)
                T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
                acc = T.alloc_shared((64, 512), "float32")
                part = T.alloc_shared((64, 128), "float32")
                mx = T.alloc_shared((64,), "float32")
                den = T.alloc_shared((64,), "float32")
                alpha = T.alloc_shared((128,), "float32")
                odd_a = T.alloc_l0a((128, 64), dtype)
                odd_b = T.alloc_l0b((128, 64), dtype)
                if dual_projection:
                    pv_odd = T.alloc_l0c((128, 128), "float32")
                    part_odd = T.alloc_shared((64, 128), "float32")
                    T.annotate_buffer_versions({vb: 1, pv: 1, pv_odd: 1, part: 1, part_odd: 1})
                else:
                    T.annotate_buffer_versions({vb: 1, pv: 2, part: 1})
                T.copy(q[bx, 0, 0, :, :], ql)
                with T.SimdVF():
                    T.fill(acc, T.float32(0))
                    T.fill(mx, T.float32(-3.402823466e38))
                    T.fill(den, T.float32(0))
                # Issue the score matrix for the next tile before draining
                # the preceding PV. The two alpha vectors have disjoint lives.
                for it in T.serial(count + 1):
                    with T.Stage(0):
                        if it < count:
                            first = it * 128
                            T.copy(keys[bx, first : first + 128, 0, :], kl)
                            T.copy(kpe[bx, first : first + 128, 0, :], rl)
                            for pair in T.serial(4):
                                c = pair * 128
                                T.copy(kl[:, c + 0 : c + 64], la)
                                T.copy(ql[:, c + 0 : c + 64], lb)
                                T.gemm(la, lb, score, transpose_B=True, clear_accum=pair == 0)
                                T.copy(kl[:, c + 64 : c + 128], odd_a)
                                T.copy(ql[:, c + 64 : c + 128], odd_b)
                                T.gemm(odd_a, odd_b, score, transpose_B=True, clear_accum=False)
                            T.copy(rl, la)
                            T.copy(ql[:, 512:576], lb)
                            T.gemm(la, lb, score, transpose_B=True, clear_accum=False)
                            T.dual_copy(score, su)
                        if it > 0:
                            T.copy(keys[bx, (it - 1) * 128 : it * 128, 0, :], vl)
                            T.dual_copy(pu[:128, :], prob)
                            T.copy(prob, pa)
                        if it < count:
                            dense_softmax(su, pu, mx, den, alpha, it % 2 * 64)
                        if it > 0:
                            if dual_projection:
                                project_pairs(
                                    it, vl, pa, vb, pv, pv_odd, part, part_odd, alpha, acc
                                )
                            else:
                                for panel_id in T.Pipelined(4, num_stages=2):
                                    d = panel_id * 128
                                    T.copy(vl[:, d : d + 128], vb, transpose=True)
                                    T.gemm(
                                        pa,
                                        vb,
                                        pv,
                                        transpose_A=True,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.dual_copy(pv, part)
                                    with T.SimdVF():
                                        full = T.simd.pset(32)
                                        for rr in T.serial(64):
                                            weight = T.simd.vld(
                                                alpha[(1 - it % 2) * 64 + rr], dist="BRC_B32"
                                            )
                                            for u in T.unroll(2, explicit=True):
                                                prev = T.simd.vmul(
                                                    T.simd.vld(acc[rr, d + u * 64]), weight, full
                                                )
                                                T.simd.vsts(
                                                    acc[rr, d + u * 64],
                                                    T.simd.vadd(
                                                        prev, T.simd.vld(part[rr, u * 64]), full
                                                    ),
                                                    full,
                                                )
                out = T.view(acc, (128, 512), dtype=dtype)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    # Reuse each row's reciprocal across all eight output vectors.
                    if reciprocal_output:
                        ones = T.simd.vdup(T.float32(1), "float32", full)
                        inverse = T.simd.vdiv(ones, T.simd.vld(den[0]), full)
                        T.simd.vsts(den[0], inverse, full)
                        T.simd.mem_bar("VST_VLD")
                    for rr in T.serial(64):
                        mass = T.simd.vld(den[rr], dist="BRC_B32")
                        for u in T.serial(8):
                            value = T.simd.vld(acc[rr, u * 64])
                            val = (
                                T.simd.vmul(value, mass, full)
                                if reciprocal_output
                                else T.simd.vdiv(value, mass, full)
                            )
                            T.simd.vsts(
                                out[rr, u * 64],
                                T.simd.vcvt(val, dtype, round="ROUND_R", sat=False, part=0),
                                full,
                                dist="PK_B32",
                            )
                T.copy(out[:64, :], numer[bx, 0, sub * 64 : sub * 64 + 64, :])

        return tilelang.compile(main_overlap, target="ascend", out_idx=-1)

    if paired_pages and causal and sq in (1, 2) and scale == 576**-0.5:

        @T.macro
        def load_pair(batch, start, live, keys, table, latent, position, with_position):
            remaining = live - start
            first_page = table[batch, start // ps] * ps
            T.assume(first_page >= 0)
            T.assume(first_page + ps <= nk)
            if remaining >= bn:
                second = table[batch, start // ps + 1] * ps
                T.assume(second >= 0)
                T.assume(second + ps <= nk)
                T.copy(keys[first_page : first_page + ps, :dim], latent[:ps, :])
                T.copy(keys[second : second + ps, :dim], latent[ps:bn, :])
                if with_position:
                    T.copy(keys[first_page : first_page + ps, dim : dim + rope], position[:ps, :])
                    T.copy(keys[second : second + ps, dim : dim + rope], position[ps:bn, :])
            else:
                # The final short page goes first so the dynamic copy pads
                # at the origin. Reproduce this order when reloading values.
                T.fill(latent, T.cast(0, dtype))
                if with_position:
                    T.fill(position, T.cast(0, dtype))
                if remaining > ps:
                    second = table[batch, start // ps + 1] * ps
                    T.assume(second >= 0)
                    T.assume(second + ps <= nk)
                    used = remaining - ps
                    T.copy(keys[second : second + used, :dim], latent[:used, :])
                    T.copy(keys[first_page : first_page + ps, :dim], latent[ps:bn, :])
                    if with_position:
                        T.copy(keys[second : second + used, dim : dim + rope], position[:used, :])
                        T.copy(
                            keys[first_page : first_page + ps, dim : dim + rope], position[ps:bn, :]
                        )
                else:
                    T.copy(keys[first_page : first_page + remaining, :dim], latent[:remaining, :])
                    if with_position:
                        T.copy(
                            keys[first_page : first_page + remaining, dim : dim + rope],
                            position[:remaining, :],
                        )

        @T.prim_func
        def main_pages(
            q: T.Tensor((b, sq, 1, 128, 576), dtype),
            keys: T.Tensor((nk, 576), dtype),
            table: T.Tensor((b, width), "int32"),
            lengths: T.Tensor((b,), "int32"),
            live_dense: T.int32,
            numer: T.Tensor((b, sq, 128, 512), dtype),
            stats: T.Tensor((b, h, sq), "float32"),
        ):
            with T.MixedKernel(b * sq) as (bx, sub):
                batch = bx // sq
                query = bx % sq
                live = lengths[batch] - sq + query + 1
                count = T.ceildiv(T.max(live, 0), bn)
                ql = T.alloc_l1((128, 576), dtype)
                kl = T.alloc_l1((128, 512), dtype)
                vl = T.alloc_l1((128, 512), dtype)
                rl = T.alloc_l1((128, 64), dtype)
                prob = T.alloc_l1((128, 128), dtype)
                la = T.alloc_l0a((128, 64), dtype)
                lb = T.alloc_l0b((128, 64), dtype)
                pa = T.alloc_l0a((128, 128), dtype)
                vb = T.alloc_l0b((128, 128), dtype)
                score = T.alloc_l0c((128, 128), "float32")
                pv = T.alloc_l0c((128, 128), "float32")
                su = T.alloc_shared((128, 64), "float32")
                pu = T.alloc_shared((129, 64), dtype)
                T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
                acc = T.alloc_shared((64, 512), "float32")
                part = T.alloc_shared((64, 128), "float32")
                mx = T.alloc_shared((64,), "float32")
                den = T.alloc_shared((64,), "float32")
                alpha = T.alloc_shared((128,), "float32")
                odd_a = T.alloc_l0a((128, 64), dtype)
                odd_b = T.alloc_l0b((128, 64), dtype)
                if sq == 1:
                    pv_odd = T.alloc_l0c((128, 128), "float32")
                    part_odd = T.alloc_shared((64, 128), "float32")
                    T.annotate_buffer_versions({vb: 1, pv: 1, pv_odd: 1, part: 1, part_odd: 1})
                else:
                    T.annotate_buffer_versions({vb: 1, pv: 2, part: 1})
                T.copy(q[batch, query, 0, :, :], ql)
                with T.SimdVF():
                    T.fill(acc, T.float32(0))
                    T.fill(mx, T.float32(-3.402823466e38))
                    T.fill(den, T.float32(0))
                # Issue the score matrix for the next tile before draining
                # the preceding PV. The two alpha vectors have disjoint lives.
                for it in T.serial(count + 1):
                    with T.Stage(0):
                        if it < count:
                            load_pair(batch, it * bn, live, keys, table, kl, rl, True)
                            for pair in T.serial(4):
                                c = pair * 128
                                T.copy(kl[:, c + 0 : c + 64], la)
                                T.copy(ql[:, c + 0 : c + 64], lb)
                                T.gemm(la, lb, score, transpose_B=True, clear_accum=pair == 0)
                                T.copy(kl[:, c + 64 : c + 128], odd_a)
                                T.copy(ql[:, c + 64 : c + 128], odd_b)
                                T.gemm(odd_a, odd_b, score, transpose_B=True, clear_accum=False)
                            T.copy(rl, la)
                            T.copy(ql[:, 512:576], lb)
                            T.gemm(la, lb, score, transpose_B=True, clear_accum=False)
                            T.dual_copy(score, su)
                        if it > 0:
                            load_pair(batch, (it - 1) * bn, live, keys, table, vl, rl, False)
                            T.dual_copy(pu[:128, :], prob)
                            T.copy(prob, pa)
                        if it < count:
                            remaining = live - it * bn
                            if remaining >= bn:
                                head_softmax(su, pu, mx, den, alpha, it % 2 * 64, bn, False, False)
                            elif remaining > ps:
                                head_softmax(
                                    su, pu, mx, den, alpha, it % 2 * 64, remaining - ps, True, True
                                )
                            else:
                                head_softmax(
                                    su, pu, mx, den, alpha, it % 2 * 64, remaining, True, False
                                )
                        if it > 0:
                            if sq == 1:
                                project_pairs(
                                    it, vl, pa, vb, pv, pv_odd, part, part_odd, alpha, acc
                                )
                            else:
                                for panel_id in T.Pipelined(4, num_stages=2):
                                    d = panel_id * 128
                                    T.copy(vl[:, d : d + 128], vb, transpose=True)
                                    T.gemm(
                                        pa,
                                        vb,
                                        pv,
                                        transpose_A=True,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.dual_copy(pv, part)
                                    with T.SimdVF():
                                        full = T.simd.pset(32)
                                        for rr in T.serial(64):
                                            weight = T.simd.vld(
                                                alpha[(1 - it % 2) * 64 + rr], dist="BRC_B32"
                                            )
                                            for u in T.unroll(2, explicit=True):
                                                prev = T.simd.vmul(
                                                    T.simd.vld(acc[rr, d + u * 64]), weight, full
                                                )
                                                T.simd.vsts(
                                                    acc[rr, d + u * 64],
                                                    T.simd.vadd(
                                                        prev, T.simd.vld(part[rr, u * 64]), full
                                                    ),
                                                    full,
                                                )
                if sq == 1:
                    with T.SimdVF():
                        active = T.simd.pset(32)
                        mass = T.simd.vld(den[0])
                        one = T.simd.vdup(T.float32(1), "float32", active)
                        zero = T.simd.vdup(T.float32(0), "float32", active)
                        pos = T.simd.vcmps(mass, T.float32(0), active, "gt")
                        safe = T.simd.vmax(mass, one, active)
                        inverse = T.simd.vdiv(one, safe, active)
                        normal = T.simd.vadd(T.simd.vld(mx[0]), T.simd.vln(safe, active), active)
                        negative = T.simd.vdup(-T.infinity("float32"), "float32", active)
                        T.simd.vsts(alpha[0], T.simd.vsel(inverse, zero, pos), active)
                        T.simd.vsts(mx[0], T.simd.vsel(normal, negative, pos), active)
                    T.copy(mx, stats[batch, sub * 64 : sub * 64 + 64, 0])
                else:
                    with T.SimtVF(threads=64):
                        for r in T.Parallel(bm // 2):
                            alpha[r] = T.if_then_else(
                                den[r] > 0, T.float32(1) / den[r], T.float32(0)
                            )
                            stats[batch, sub * (bm // 2) + r, query] = T.if_then_else(
                                den[r] > 0, mx[r] + T.log(den[r]), -T.infinity("float32")
                            )
                result = T.view(acc, (bm, qp), dtype=dtype)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for rr in T.serial(bm // 2):
                        divisor = T.simd.vld(alpha[rr] if direct_stats else den[rr], dist="BRC_B32")
                        for col in T.serial(qp // 64):
                            v = (
                                T.simd.vmul(T.simd.vld(acc[rr, col * 64]), divisor, mask)
                                if direct_stats
                                else T.simd.vdiv(T.simd.vld(acc[rr, col * 64]), divisor, mask)
                            )
                            T.simd.vsts(
                                result[rr, col * 64],
                                T.simd.vcvt(v, dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                first_head = sub * (bm // 2)
                T.copy(
                    result[0 : bm // 2, :],
                    numer[batch, query, first_head : first_head + bm // 2, :],
                )

        return tilelang.compile(main_pages, target="ascend", out_idx=[-2, -1])

    if short_split:

        @T.prim_func
        def main_fp8(
            q: T.Tensor((b, 1, 1, 64, 576), dtype),
            keys: T.Tensor((nk, 576), "uint8"),
            table: T.Tensor((b, width), "int32"),
            lengths: T.Tensor((b,), "int32"),
            kv_scale: T.Tensor((1,), "float32"),
            live_dense: T.int32,
            numer: T.Tensor((b, 1, 64, 512), dtype),
            stats: T.Tensor((b, 64, 1), "float32"),
        ):
            with T.MixedKernel(b) as (bx, sub):
                batch = bx
                query = 0
                group = 0
                tile = 0
                live = lengths[bx]
                tiles = T.ceildiv(T.max(live, 0), 128)
                ql = T.alloc_l1((bm, dq), dtype)
                kl = T.alloc_l1((bn, qp), dtype)
                if rope:
                    rl = T.alloc_l1((bn, rp), dtype)
                prob = T.alloc_l1((bm, bn), dtype)
                la = T.alloc_l0a((bm, 64), dtype)
                lb = T.alloc_l0b((bn, 64), dtype)
                l0c = T.alloc_l0c((bm, bn), "float32")
                pa = T.alloc_l0a((bm, bn), dtype)
                panel = 128 if short_split else (128 if paired_pages or full_heads else 64)
                vb = T.alloc_l0b((panel, bn), dtype)
                pv = T.alloc_l0c((bm, panel), "float32")
                su = T.alloc_shared((bn, bm // 2) if lanes else (bm // 2, bn), "float32")
                pu = T.alloc_shared((33, 128), dtype)
                T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
                acc = T.alloc_shared((bm // 2, qp), "float32")
                part = T.alloc_shared((bm // 2, panel), "float32")
                mx = T.alloc_shared((64 if short_split else bm // 2,), "float32")
                den = T.alloc_shared((64 if short_split else bm // 2,), "float32")
                alpha = T.alloc_shared((64 if short_split else bm // 2,), "float32")
                odd_a = T.alloc_l0a((bm, 64), dtype)
                odd_b = T.alloc_l0b((bn, 64), dtype)
                T.annotate_buffer_versions({pv: 2, vb: 1, part: 2})
                kl_odd = T.alloc_l1((bn, qp), dtype)
                if ps:
                    if short_split:
                        ku = T.alloc_shared((bn // 2 + 1, qp), dtype)
                        T.annotate_layout({ku: make_ascend_compact_nz_layout(ku)})
                    else:
                        ku = T.alloc_shared((bn // 2, 64 if overlap_pages else qp), dtype)
                    if rope:
                        ru = T.alloc_shared((bn // 2 + 1, rp), dtype)
                        T.annotate_layout({ru: make_ascend_compact_nz_layout(ru)})
                if native_page:
                    raw_rows = T.alloc_shared((bn // 2, dq), "uint8")
                    codes = T.view(raw_rows, (bn // 2, dq), dtype="float8_e4m3fn")
                    words = T.view(raw_rows, (bn // 2, dq // 4), dtype="uint32")
                if fp8:
                    cache_factor = T.alloc_shared((8,), "float32")
                    T.copy(kv_scale[:1], cache_factor[:1])
                T.copy(q[batch, query, group, tile * bm : (tile + 1) * bm, :], ql)
                if full_heads or overlap_pages or short_split:
                    with T.SimdVF():
                        T.fill(acc, T.float32(0))
                        T.fill(mx, T.float32(-3.402823466e38))
                        T.fill(den, T.float32(0))
                else:
                    with T.SimtVF(threads=128):
                        for rr, d in T.Parallel(bm // 2, qp):
                            acc[rr, d] = 0
                        for rr in T.Parallel(bm // 2):
                            mx[rr] = -3.402823466e38
                            den[rr] = 0
                for tick in T.serial(T.ceildiv(tiles + 1, 2)):
                    it = tick * 2 + 0
                    with T.Stage(0):
                        if it < tiles:
                            start = it * 128
                            # One contiguous page segment per vector lane group. Clear only
                            # a partial segment so padded NaNs cannot enter the value product.
                            first = start + sub * (bn // 2)
                            used = T.min(bn // 2, T.max(0, live - first))
                            if used < bn // 2:
                                T.fill(words, T.uint32(0))
                            if used > 0:
                                base = table[batch, first // ps] * ps + first % ps
                                T.copy(keys[base : base + used, :], raw_rows[:used, :])
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                rope_mask = T.simd.pset(16, "PAT_VL64")
                                for rr in T.serial(bn // 2):
                                    if short_split:
                                        m8 = T.simd.pset(8)
                                        m16 = T.simd.pset(16)
                                        for group_id in T.unroll(4, explicit=True):
                                            pairs = T.simd.vld(
                                                codes[rr, group_id * 128], dist="UNPK_B8"
                                            )
                                            even = T.simd.vcvt(pairs, "float32", m8, part=0)
                                            odd = T.simd.vcvt(pairs, "float32", m8, part=2)
                                            low = T.simd.vcvt(
                                                even,
                                                "bfloat16",
                                                mask,
                                                round="ROUND_R",
                                                sat=False,
                                                part=0,
                                            )
                                            high = T.simd.vcvt(
                                                odd,
                                                "bfloat16",
                                                mask,
                                                round="ROUND_R",
                                                sat=False,
                                                part=1,
                                            )
                                            decoded = T.reinterpret(
                                                T.simd.vor(
                                                    T.reinterpret(low, "uint16x128"),
                                                    T.reinterpret(high, "uint16x128"),
                                                    m16,
                                                ),
                                                "bfloat16x128",
                                            )
                                            T.simd.vsstb(
                                                decoded,
                                                ku[rr, group_id * 128],
                                                T.int32(65 << 16),
                                                m16,
                                            )
                                    else:
                                        for col in T.serial(qp // 64):
                                            payload = T.simd.vld(
                                                codes[rr, col * 64], dist="UNPK4_B8"
                                            )
                                            value = T.simd.vcvt(
                                                T.simd.vcvt(payload, "float32"),
                                                dtype,
                                                round="ROUND_R",
                                                sat=False,
                                                part=0,
                                            )
                                            T.simd.vsts(
                                                ku[rr, col * 64], value, mask, dist="PK_B32"
                                            )
                                    if rope:
                                        for col in T.serial(rp // 64):
                                            payload = T.simd.vld(
                                                codes[rr, qp + col * 64], dist="UNPK4_B8"
                                            )
                                            value = T.simd.vcvt(
                                                T.simd.vcvt(payload, "float32"),
                                                dtype,
                                                round="ROUND_R",
                                                sat=False,
                                                part=0,
                                            )
                                            rope_data = T.simd.vpack(
                                                T.reinterpret(value, "uint32x64"), part=0
                                            )
                                            T.simd.vsstb(
                                                T.reinterpret(rope_data, "bfloat16x128"),
                                                ru[rr, col * 64],
                                                T.int32(65 << 16),
                                                rope_mask,
                                            )
                            T.dual_copy(ku[: bn // 2, :] if short_split else ku, kl)
                            if rope:
                                T.dual_copy(ru[:64, :], rl)
                            for pair in T.serial(4):
                                ch = pair * 128
                                T.copy(ql[:, ch : ch + 64], la)
                                T.copy(kl[:, ch : ch + 64], lb)
                                T.gemm(la, lb, l0c, transpose_B=True, clear_accum=pair == 0)
                                T.copy(ql[:, ch + 64 : ch + 128], odd_a)
                                T.copy(kl[:, ch + 64 : ch + 128], odd_b)
                                T.gemm(odd_a, odd_b, l0c, transpose_B=True, clear_accum=False)
                            T.copy(ql[:, 512:576], la)
                            T.copy(rl, lb)
                            T.gemm(la, lb, l0c, transpose_B=True, clear_accum=False)
                            T.dual_copy(l0c, su)
                        if (it > 0) & (it <= tiles):
                            T.dual_copy(pu[:32, :], prob)
                            T.copy(prob, pa)
                        if it < tiles:
                            start = it * 128
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                one = T.simd.pset(32, "PAT_VL1")
                                active = T.simd.pset(16, "PAT_VL64")
                                if short_split:
                                    visible = T.simd.update_mask(
                                        T.min(64, T.max(0, live - start)), 32
                                    )
                                    high_mask = T.simd.update_mask(
                                        T.min(64, T.max(0, live - start - 64)), 32
                                    )
                                    negative = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                                elif not wide_keys:
                                    visible = T.simd.update_mask(
                                        T.min(bn, T.max(0, live - start)), 32
                                    )
                                    negative = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                                for rr in T.serial(bm // 2):
                                    z = T.simd.vmuls(T.simd.vld(su[rr, 0]), T.float32(scale), mask)
                                    if fp8:
                                        z = T.simd.vmul(
                                            z, T.simd.vld(cache_factor[0], dist="BRC_B32"), mask
                                        )
                                    if wide_keys or short_split:
                                        upper = T.simd.vmuls(
                                            T.simd.vld(su[rr, 64]), T.float32(scale), mask
                                        )
                                        if short_split:
                                            upper = T.simd.vmul(
                                                upper,
                                                T.simd.vld(cache_factor[0], dist="BRC_B32"),
                                                mask,
                                            )
                                            z = T.simd.vsel(z, negative, visible)
                                            upper = T.simd.vsel(upper, negative, high_mask)
                                        largest = T.simd.vmax(z, upper, mask)
                                    else:
                                        z = T.simd.vsel(z, negative, visible)
                                        largest = z
                                    old = T.simd.vld(mx[rr], dist="BRC_B32")
                                    peak = T.simd.vmax(
                                        old, T.simd.vdupv(T.simd.vcmax(largest, mask), mask), mask
                                    )
                                    adj = T.simd.vexpdif(old, peak, mask)
                                    p = T.simd.vexpdif(z, peak, mask)
                                    if wide_keys or short_split:
                                        p1 = T.simd.vexpdif(upper, peak, mask)
                                        summands = T.simd.vadd(p, p1, mask)
                                        hi_value = T.simd.vcvt(
                                            p1, dtype, round="ROUND_R", sat=False, part=0
                                        )
                                        hi_data = T.simd.vpack(
                                            T.reinterpret(hi_value, "uint32x64"), part=0
                                        )
                                        T.simd.vsstb(
                                            T.reinterpret(hi_data, "bfloat16x128"),
                                            pu[rr, 64],
                                            T.int32(33 << 16),
                                            active,
                                        )
                                    else:
                                        summands = p
                                    dsum = T.simd.vadd(
                                        T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), adj, mask),
                                        T.simd.vcadd(summands, mask),
                                        one,
                                    )
                                    T.simd.vsts(mx[rr], peak, one, dist="ONEPT_B32")
                                    T.simd.vsts(den[rr], dsum, one, dist="ONEPT_B32")
                                    T.simd.vsts(alpha[0 + rr], adj, one, dist="ONEPT_B32")
                                    lo_value = T.simd.vcvt(
                                        p, dtype, round="ROUND_R", sat=False, part=0
                                    )
                                    lo_data = T.simd.vpack(
                                        T.reinterpret(lo_value, "uint32x64"), part=0
                                    )
                                    T.simd.vsstb(
                                        T.reinterpret(lo_data, "bfloat16x128"),
                                        pu[rr, 0],
                                        T.int32(33 << 16),
                                        active,
                                    )
                        if (it > 0) & (it <= tiles):
                            for j in T.Pipelined(qp // panel, num_stages=2):
                                c = j * panel
                                T.copy(kl_odd[:, c : c + panel], vb, transpose=True)
                                T.gemm(
                                    pa,
                                    vb,
                                    pv,
                                    transpose_A=lanes,
                                    transpose_B=True,
                                    clear_accum=True,
                                )
                                T.dual_copy(pv, part)
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    for rr in T.serial(bm // 2):
                                        for col in T.unroll(panel // 64, explicit=True):
                                            prior = T.simd.vmul(
                                                T.simd.vld(acc[rr, c + col * 64]),
                                                T.simd.vld(alpha[32 + rr], dist="BRC_B32"),
                                                mask,
                                            )
                                            T.simd.vsts(
                                                acc[rr, c + col * 64],
                                                T.simd.vadd(
                                                    prior, T.simd.vld(part[rr, col * 64]), mask
                                                ),
                                                mask,
                                            )
                    it = tick * 2 + 1
                    with T.Stage(0):
                        if it < tiles:
                            start = it * 128
                            # One contiguous page segment per vector lane group. Clear only
                            # a partial segment so padded NaNs cannot enter the value product.
                            first = start + sub * (bn // 2)
                            used = T.min(bn // 2, T.max(0, live - first))
                            if used < bn // 2:
                                T.fill(words, T.uint32(0))
                            if used > 0:
                                base = table[batch, first // ps] * ps + first % ps
                                T.copy(keys[base : base + used, :], raw_rows[:used, :])
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                rope_mask = T.simd.pset(16, "PAT_VL64")
                                for rr in T.serial(bn // 2):
                                    if short_split:
                                        m8 = T.simd.pset(8)
                                        m16 = T.simd.pset(16)
                                        for group_id in T.unroll(4, explicit=True):
                                            pairs = T.simd.vld(
                                                codes[rr, group_id * 128], dist="UNPK_B8"
                                            )
                                            even = T.simd.vcvt(pairs, "float32", m8, part=0)
                                            odd = T.simd.vcvt(pairs, "float32", m8, part=2)
                                            low = T.simd.vcvt(
                                                even,
                                                "bfloat16",
                                                mask,
                                                round="ROUND_R",
                                                sat=False,
                                                part=0,
                                            )
                                            high = T.simd.vcvt(
                                                odd,
                                                "bfloat16",
                                                mask,
                                                round="ROUND_R",
                                                sat=False,
                                                part=1,
                                            )
                                            decoded = T.reinterpret(
                                                T.simd.vor(
                                                    T.reinterpret(low, "uint16x128"),
                                                    T.reinterpret(high, "uint16x128"),
                                                    m16,
                                                ),
                                                "bfloat16x128",
                                            )
                                            T.simd.vsstb(
                                                decoded,
                                                ku[rr, group_id * 128],
                                                T.int32(65 << 16),
                                                m16,
                                            )
                                    else:
                                        for col in T.serial(qp // 64):
                                            payload = T.simd.vld(
                                                codes[rr, col * 64], dist="UNPK4_B8"
                                            )
                                            value = T.simd.vcvt(
                                                T.simd.vcvt(payload, "float32"),
                                                dtype,
                                                round="ROUND_R",
                                                sat=False,
                                                part=0,
                                            )
                                            T.simd.vsts(
                                                ku[rr, col * 64], value, mask, dist="PK_B32"
                                            )
                                    if rope:
                                        for col in T.serial(rp // 64):
                                            payload = T.simd.vld(
                                                codes[rr, qp + col * 64], dist="UNPK4_B8"
                                            )
                                            value = T.simd.vcvt(
                                                T.simd.vcvt(payload, "float32"),
                                                dtype,
                                                round="ROUND_R",
                                                sat=False,
                                                part=0,
                                            )
                                            rope_data = T.simd.vpack(
                                                T.reinterpret(value, "uint32x64"), part=0
                                            )
                                            T.simd.vsstb(
                                                T.reinterpret(rope_data, "bfloat16x128"),
                                                ru[rr, col * 64],
                                                T.int32(65 << 16),
                                                rope_mask,
                                            )
                            T.dual_copy(ku[: bn // 2, :] if short_split else ku, kl_odd)
                            if rope:
                                T.dual_copy(ru[:64, :], rl)
                            for pair in T.serial(4):
                                ch = pair * 128
                                T.copy(ql[:, ch : ch + 64], la)
                                T.copy(kl_odd[:, ch : ch + 64], lb)
                                T.gemm(la, lb, l0c, transpose_B=True, clear_accum=pair == 0)
                                T.copy(ql[:, ch + 64 : ch + 128], odd_a)
                                T.copy(kl_odd[:, ch + 64 : ch + 128], odd_b)
                                T.gemm(odd_a, odd_b, l0c, transpose_B=True, clear_accum=False)
                            T.copy(ql[:, 512:576], la)
                            T.copy(rl, lb)
                            T.gemm(la, lb, l0c, transpose_B=True, clear_accum=False)
                            T.dual_copy(l0c, su)
                        if (it > 0) & (it <= tiles):
                            T.dual_copy(pu[:32, :], prob)
                            T.copy(prob, pa)
                        if it < tiles:
                            start = it * 128
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                one = T.simd.pset(32, "PAT_VL1")
                                active = T.simd.pset(16, "PAT_VL64")
                                if short_split:
                                    visible = T.simd.update_mask(
                                        T.min(64, T.max(0, live - start)), 32
                                    )
                                    high_mask = T.simd.update_mask(
                                        T.min(64, T.max(0, live - start - 64)), 32
                                    )
                                    negative = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                                elif not wide_keys:
                                    visible = T.simd.update_mask(
                                        T.min(bn, T.max(0, live - start)), 32
                                    )
                                    negative = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                                for rr in T.serial(bm // 2):
                                    z = T.simd.vmuls(T.simd.vld(su[rr, 0]), T.float32(scale), mask)
                                    if fp8:
                                        z = T.simd.vmul(
                                            z, T.simd.vld(cache_factor[0], dist="BRC_B32"), mask
                                        )
                                    if wide_keys or short_split:
                                        upper = T.simd.vmuls(
                                            T.simd.vld(su[rr, 64]), T.float32(scale), mask
                                        )
                                        if short_split:
                                            upper = T.simd.vmul(
                                                upper,
                                                T.simd.vld(cache_factor[0], dist="BRC_B32"),
                                                mask,
                                            )
                                            z = T.simd.vsel(z, negative, visible)
                                            upper = T.simd.vsel(upper, negative, high_mask)
                                        largest = T.simd.vmax(z, upper, mask)
                                    else:
                                        z = T.simd.vsel(z, negative, visible)
                                        largest = z
                                    old = T.simd.vld(mx[rr], dist="BRC_B32")
                                    peak = T.simd.vmax(
                                        old, T.simd.vdupv(T.simd.vcmax(largest, mask), mask), mask
                                    )
                                    adj = T.simd.vexpdif(old, peak, mask)
                                    p = T.simd.vexpdif(z, peak, mask)
                                    if wide_keys or short_split:
                                        p1 = T.simd.vexpdif(upper, peak, mask)
                                        summands = T.simd.vadd(p, p1, mask)
                                        hi_value = T.simd.vcvt(
                                            p1, dtype, round="ROUND_R", sat=False, part=0
                                        )
                                        hi_data = T.simd.vpack(
                                            T.reinterpret(hi_value, "uint32x64"), part=0
                                        )
                                        T.simd.vsstb(
                                            T.reinterpret(hi_data, "bfloat16x128"),
                                            pu[rr, 64],
                                            T.int32(33 << 16),
                                            active,
                                        )
                                    else:
                                        summands = p
                                    dsum = T.simd.vadd(
                                        T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), adj, mask),
                                        T.simd.vcadd(summands, mask),
                                        one,
                                    )
                                    T.simd.vsts(mx[rr], peak, one, dist="ONEPT_B32")
                                    T.simd.vsts(den[rr], dsum, one, dist="ONEPT_B32")
                                    T.simd.vsts(alpha[32 + rr], adj, one, dist="ONEPT_B32")
                                    lo_value = T.simd.vcvt(
                                        p, dtype, round="ROUND_R", sat=False, part=0
                                    )
                                    lo_data = T.simd.vpack(
                                        T.reinterpret(lo_value, "uint32x64"), part=0
                                    )
                                    T.simd.vsstb(
                                        T.reinterpret(lo_data, "bfloat16x128"),
                                        pu[rr, 0],
                                        T.int32(33 << 16),
                                        active,
                                    )
                        if (it > 0) & (it <= tiles):
                            for j in T.Pipelined(qp // panel, num_stages=2):
                                c = j * panel
                                T.copy(kl[:, c : c + panel], vb, transpose=True)
                                T.gemm(
                                    pa,
                                    vb,
                                    pv,
                                    transpose_A=lanes,
                                    transpose_B=True,
                                    clear_accum=True,
                                )
                                T.dual_copy(pv, part)
                                with T.SimdVF():
                                    mask = T.simd.pset(32)
                                    for rr in T.serial(bm // 2):
                                        for col in T.unroll(panel // 64, explicit=True):
                                            prior = T.simd.vmul(
                                                T.simd.vld(acc[rr, c + col * 64]),
                                                T.simd.vld(alpha[0 + rr], dist="BRC_B32"),
                                                mask,
                                            )
                                            T.simd.vsts(
                                                acc[rr, c + col * 64],
                                                T.simd.vadd(
                                                    prior, T.simd.vld(part[rr, col * 64]), mask
                                                ),
                                                mask,
                                            )
                if direct_stats:
                    # One subblock owns half the heads. A partial tile has
                    # already been masked by the online softmax. Empty requests
                    # keep zero weight and negative-infinite LSE.
                    if short_split:
                        with T.SimdVF():
                            lanes32 = T.simd.pset(32, "PAT_VL32")
                            mass = T.simd.vld(den[0])
                            positive = T.simd.vcmps(mass, T.float32(0), lanes32, "gt")
                            one = T.simd.vdup(T.float32(1), "float32", lanes32)
                            safe = T.simd.vmax(one, mass, lanes32)
                            inverse = T.simd.vdiv(one, safe, lanes32)
                            factor = T.simd.vmul(
                                inverse, T.simd.vld(cache_factor[0], dist="BRC_B32"), lanes32
                            )
                            weight = T.simd.vsel(
                                factor, T.simd.vdup(T.float32(0), "float32", lanes32), positive
                            )
                            norm = T.simd.vadd(
                                T.simd.vld(mx[0]), T.simd.vln(safe, lanes32), lanes32
                            )
                            final_lse = T.simd.vsel(
                                norm,
                                T.simd.vdup(-T.infinity("float32"), "float32", lanes32),
                                positive,
                            )
                            T.simd.vsts(alpha[0], weight, lanes32, dist="NORM_B32")
                            T.simd.vsts(mx[0], final_lse, lanes32, dist="NORM_B32")
                        T.copy(
                            mx[: bm // 2], stats[batch, sub * (bm // 2) : (sub + 1) * (bm // 2), 0]
                        )
                    else:
                        with T.SimtVF(threads=64):
                            for r in T.Parallel(bm // 2):
                                alpha[r] = T.if_then_else(
                                    den[r] > 0, T.float32(1) / den[r], T.float32(0)
                                )
                                stats[batch, sub * (bm // 2) + r, query] = T.if_then_else(
                                    den[r] > 0, mx[r] + T.log(den[r]), -T.infinity("float32")
                                )
                if full_heads or direct_stats:
                    result = T.view(acc, (bm, qp), dtype=dtype)
                else:
                    result = T.alloc_shared((bm // 2, qp), dtype)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for rr in T.serial(bm // 2):
                        divisor = T.simd.vld(alpha[rr] if direct_stats else den[rr], dist="BRC_B32")
                        for col in T.serial(qp // 64):
                            v = (
                                T.simd.vmul(T.simd.vld(acc[rr, col * 64]), divisor, mask)
                                if direct_stats
                                else T.simd.vdiv(T.simd.vld(acc[rr, col * 64]), divisor, mask)
                            )
                            T.simd.vsts(
                                result[rr, col * 64],
                                T.simd.vcvt(v, dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                first_head = group * hg + tile * bm + sub * (bm // 2)
                T.copy(
                    result[0 : bm // 2, :],
                    numer[batch, query, first_head : first_head + bm // 2, :],
                )

        return tilelang.compile(main_fp8, target="ascend", out_idx=[-2, -1])

    @T.prim_func
    def main(
        q: T.Tensor((b, sq, g, ht * bm, dq), dtype),
        keys: T.Tensor(shape, kt),
        kpe: T.Tensor((b, nk, g, rp), dtype) if dense and rope else None,
        table: T.Tensor((b, width), "int32") if ps else None,
        lengths: T.Tensor((b,), "int32") if ps else None,
        kv_scale: T.Tensor((1,), "float32") if fp8 else None,
        live_dense: T.int32,
        numer: T.Tensor(partial_shape, dtype if fuse_output or direct_stats else "float32"),
        stats: T.Tensor((b, h, sq) if direct_stats else (b, sq, g, ht, ns, bm, 2), "float32")
        if not fuse_output
        else None,
    ):
        jobs = b * sq * g * ht * ns
        with T.MixedKernel(jobs) as (bx, sub):
            split = bx % ns
            tile = bx // ns % ht
            group = bx // (ns * ht) % g
            query = bx // (ns * ht * g) % sq
            batch = bx // (ns * ht * g * sq)
            length = live_dense if dense else lengths[batch]
            live = length - sq + query + 1 if ps and causal else length
            tiles = T.ceildiv(T.max(live, 0), bn)
            per = T.ceildiv(tiles, ns)
            ql = T.alloc_l1((bm, dq), dtype)
            kl = T.alloc_l1((bn, qp), dtype)
            if rope:
                rl = T.alloc_l1((bn, rp), dtype)
            prob = T.alloc_l1((bm, bn), dtype)
            la = T.alloc_l0a((bm, 64), dtype)
            lb = T.alloc_l0b((bn, 64), dtype)
            l0c = T.alloc_l0c((bm, bn), "float32")
            pa = T.alloc_l0a((bm, bn), dtype)
            panel = 128 if short_split else (128 if paired_pages or full_heads else 64)
            vb = T.alloc_l0b((panel, bn), dtype)
            pv = T.alloc_l0c((bm, panel), "float32")
            su = T.alloc_shared((bn, bm // 2) if lanes else (bm // 2, bn), "float32")
            pu = T.alloc_shared((bn + 1, bm // 2) if lanes else (bm // 2, bn), dtype)
            if lanes:
                T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
            acc = T.alloc_shared((bm // 2, qp), "float32")
            part = T.alloc_shared((bm // 2, panel), "float32")
            mx = T.alloc_shared((64 if short_split else bm // 2,), "float32")
            den = T.alloc_shared((64 if short_split else bm // 2,), "float32")
            alpha = T.alloc_shared((64 if short_split else bm // 2,), "float32")
            T.annotate_buffer_versions(
                {
                    la: 2,
                    lb: 2,
                    vb: 1 if lanes or short_split else 2,
                    pv: 2,
                    part: 1 if (overlap_pages or full_heads or short_split) else 2,
                }
            )
            if ps:
                if short_split:
                    ku = T.alloc_shared((bn // 2 + 1, qp), dtype)
                    T.annotate_layout({ku: make_ascend_compact_nz_layout(ku)})
                else:
                    ku = T.alloc_shared((bn // 2, 64 if overlap_pages else qp), dtype)
                if rope:
                    ru = T.alloc_shared((bn // 2, rp), dtype)
            if native_page:
                raw_rows = T.alloc_shared((bn // 2, dq), "uint8")
                codes = T.view(raw_rows, (bn // 2, dq), dtype="float8_e4m3fn")
                words = T.view(raw_rows, (bn // 2, dq // 4), dtype="uint32")
            if fp8:
                cache_factor = T.alloc_shared((8,), "float32")
                T.copy(kv_scale[:1], cache_factor[:1])
            T.copy(q[batch, query, group, tile * bm : (tile + 1) * bm, :], ql)
            if full_heads or overlap_pages or short_split:
                with T.SimdVF():
                    T.fill(acc, T.float32(0))
                    T.fill(mx, T.float32(-3.402823466e38))
                    T.fill(den, T.float32(0))
            else:
                with T.SimtVF(threads=128):
                    for rr, d in T.Parallel(bm // 2, qp):
                        acc[rr, d] = 0
                    for rr in T.Parallel(bm // 2):
                        mx[rr] = -3.402823466e38
                        den[rr] = 0
            if full_heads or overlap_pages or short_split:
                T.annotate_buffer_versions({kl: 2, rl: 2})
            for it in T.Serial(
                split * per,
                T.min((split + 1) * per, tiles),
                annotations={"multi_buffer_eligible": [kl, rl]}
                if full_heads or overlap_pages or short_split
                else {},
            ):
                start = it * bn
                if dense:
                    T.copy(keys[batch, start : start + bn, group, :], kl)
                    if rope:
                        T.copy(kpe[batch, start : start + bn, group, :], rl)
                elif paired_pages:
                    remaining = live - start
                    first_page = table[batch, start // ps] * ps
                    T.assume(first_page >= 0)
                    T.assume(first_page + ps <= nk)
                    if remaining >= bn:
                        second = table[batch, start // ps + 1] * ps
                        T.assume(second >= 0)
                        T.assume(second + ps <= nk)
                        T.copy(keys[first_page : first_page + ps, :dim], kl[:ps, :])
                        T.copy(keys[first_page : first_page + ps, dim : dim + rope], rl[:ps, :])
                        T.copy(keys[second : second + ps, :dim], kl[ps:bn, :])
                        T.copy(keys[second : second + ps, dim : dim + rope], rl[ps:bn, :])
                    else:
                        # A dynamic GM-to-L1 copy pads from the first row.
                        # Stage the short page first, then write the full page.
                        T.fill(kl, T.cast(0, dtype))
                        T.fill(rl, T.cast(0, dtype))
                        if remaining > ps:
                            second = table[batch, start // ps + 1] * ps
                            T.assume(second >= 0)
                            T.assume(second + ps <= nk)
                            used = remaining - ps
                            T.copy(keys[second : second + used, :dim], kl[:used, :])
                            T.copy(keys[second : second + used, dim : dim + rope], rl[:used, :])
                            T.copy(keys[first_page : first_page + ps, :dim], kl[ps:bn, :])
                            T.copy(
                                keys[first_page : first_page + ps, dim : dim + rope], rl[ps:bn, :]
                            )
                        else:
                            T.copy(
                                keys[first_page : first_page + remaining, :dim], kl[:remaining, :]
                            )
                            T.copy(
                                keys[first_page : first_page + remaining, dim : dim + rope],
                                rl[:remaining, :],
                            )
                elif native_page:
                    # One contiguous page segment per vector lane group. Clear only
                    # a partial segment so padded NaNs cannot enter the value product.
                    first = start + sub * (bn // 2)
                    used = T.min(bn // 2, T.max(0, live - first))
                    if used < bn // 2:
                        T.fill(words, T.uint32(0))
                    if used > 0:
                        base = table[batch, first // ps] * ps + first % ps
                        T.copy(keys[base : base + used, :], raw_rows[:used, :])
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for rr in T.serial(bn // 2):
                            if short_split:
                                m8 = T.simd.pset(8)
                                m16 = T.simd.pset(16)
                                for group_id in T.serial(4):
                                    pairs = T.simd.vld(codes[rr, group_id * 128], dist="UNPK_B8")
                                    even = T.simd.vcvt(pairs, "float32", m8, part=0)
                                    odd = T.simd.vcvt(pairs, "float32", m8, part=2)
                                    low = T.simd.vcvt(
                                        even, "bfloat16", mask, round="ROUND_R", sat=False, part=0
                                    )
                                    high = T.simd.vcvt(
                                        odd, "bfloat16", mask, round="ROUND_R", sat=False, part=1
                                    )
                                    decoded = T.reinterpret(
                                        T.simd.vor(
                                            T.reinterpret(low, "uint16x128"),
                                            T.reinterpret(high, "uint16x128"),
                                            m16,
                                        ),
                                        "bfloat16x128",
                                    )
                                    T.simd.vsstb(
                                        decoded, ku[rr, group_id * 128], T.int32(65 << 16), m16
                                    )
                            else:
                                for col in T.serial(qp // 64):
                                    payload = T.simd.vld(codes[rr, col * 64], dist="UNPK4_B8")
                                    value = T.simd.vcvt(
                                        T.simd.vcvt(payload, "float32"),
                                        dtype,
                                        round="ROUND_R",
                                        sat=False,
                                        part=0,
                                    )
                                    T.simd.vsts(ku[rr, col * 64], value, mask, dist="PK_B32")
                            if rope:
                                for col in T.serial(rp // 64):
                                    payload = T.simd.vld(codes[rr, qp + col * 64], dist="UNPK4_B8")
                                    value = T.simd.vcvt(
                                        T.simd.vcvt(payload, "float32"),
                                        dtype,
                                        round="ROUND_R",
                                        sat=False,
                                        part=0,
                                    )
                                    T.simd.vsts(ru[rr, col * 64], value, mask, dist="PK_B32")
                    T.dual_copy(ku[: bn // 2, :] if short_split else ku, kl)
                    if rope:
                        T.dual_copy(ru, rl)
                else:
                    if not fp8 and ps % bn == 0 and dim == qp and rope == rp and start + bn <= live:
                        base = table[batch, start // ps] * ps + start % ps
                        T.copy(keys[base : base + bn, :dim], kl)
                        if rope:
                            T.copy(keys[base : base + bn, dim : dim + rope], rl)
                    elif overlap_pages:
                        # A partial page is read once into two L1 operands.
                        # Clear all rows first so a padded value contributes zero.
                        base = table[batch, start // ps] * ps
                        used = live - start
                        T.fill(kl, T.cast(0, dtype))
                        T.fill(rl, T.cast(0, dtype))
                        T.copy(keys[base : base + used, :dim], kl[:used, :])
                        T.copy(keys[base : base + used, dim : dim + rope], rl[:used, :])
                    else:
                        with T.SimtVF(threads=256):
                            for rr, d in T.Parallel(bn // 2, qp):
                                idx = start + sub * (bn // 2) + rr
                                if idx < live and d < dim:
                                    base = table[batch, idx // ps] * ps + idx % ps
                                    ku[rr, d] = T.cast(decode(keys[base, d]), dtype)
                                else:
                                    ku[rr, d] = 0
                            if rope:
                                for rr, d in T.Parallel(bn // 2, rp):
                                    idx = start + sub * (bn // 2) + rr
                                    if idx < live and d < rope:
                                        base = table[batch, idx // ps] * ps + idx % ps
                                        ru[rr, d] = T.cast(decode(keys[base, dim + d]), dtype)
                                    else:
                                        ru[rr, d] = 0
                        T.dual_copy(ku, kl)
                        if rope:
                            T.dual_copy(ru, rl)
                if lanes:
                    for j in T.Pipelined(qp // 64, num_stages=2):
                        c = j * 64
                        T.copy(kl[:, c : c + 64], la)
                        T.copy(ql[:, c : c + 64], lb)
                        T.gemm(la, lb, l0c, transpose_B=True, clear_accum=j == 0)
                    if rope:
                        for j in T.serial(rp // 64):
                            c = j * 64
                            T.copy(rl[:, c : c + 64], la)
                            T.copy(ql[:, qp + c : qp + c + 64], lb)
                            T.gemm(la, lb, l0c, transpose_B=True, clear_accum=False)
                    T.dual_copy(l0c, su)
                    if paired_pages:
                        if remaining >= bn:
                            head_softmax(su, pu, mx, den, alpha, 0, bn, False, False)
                        elif remaining > ps:
                            head_softmax(su, pu, mx, den, alpha, 0, remaining - ps, True, True)
                        else:
                            head_softmax(su, pu, mx, den, alpha, 0, remaining, True, False)
                    else:
                        dense_softmax(su, pu, mx, den, alpha, 0)
                    T.dual_copy(pu[:bn, :], prob)
                else:
                    for j in T.Pipelined(qp // 64, num_stages=2):
                        c = j * 64
                        T.copy(ql[:, c : c + 64], la)
                        T.copy(kl[:, c : c + 64], lb)
                        T.gemm(la, lb, l0c, transpose_B=True, clear_accum=j == 0)
                    if rope:
                        for j in T.serial(rp // 64):
                            c = j * 64
                            T.copy(ql[:, qp + c : qp + c + 64], la)
                            T.copy(rl[:, c : c + 64], lb)
                            T.gemm(la, lb, l0c, transpose_B=True, clear_accum=False)
                    T.dual_copy(l0c, su)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        if short_split:
                            visible = T.simd.update_mask(T.min(64, T.max(0, live - start)), 32)
                            high_mask = T.simd.update_mask(
                                T.min(64, T.max(0, live - start - 64)), 32
                            )
                            negative = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                        elif not wide_keys:
                            visible = T.simd.update_mask(T.min(bn, T.max(0, live - start)), 32)
                            negative = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                        for rr in T.serial(bm // 2):
                            z = T.simd.vmuls(T.simd.vld(su[rr, 0]), T.float32(scale), mask)
                            if fp8:
                                z = T.simd.vmul(
                                    z, T.simd.vld(cache_factor[0], dist="BRC_B32"), mask
                                )
                            if wide_keys or short_split:
                                upper = T.simd.vmuls(T.simd.vld(su[rr, 64]), T.float32(scale), mask)
                                if short_split:
                                    upper = T.simd.vmul(
                                        upper, T.simd.vld(cache_factor[0], dist="BRC_B32"), mask
                                    )
                                    z = T.simd.vsel(z, negative, visible)
                                    upper = T.simd.vsel(upper, negative, high_mask)
                                largest = T.simd.vmax(z, upper, mask)
                            else:
                                z = T.simd.vsel(z, negative, visible)
                                largest = z
                            old = T.simd.vld(mx[rr], dist="BRC_B32")
                            peak = T.simd.vmax(
                                old, T.simd.vdupv(T.simd.vcmax(largest, mask), mask), mask
                            )
                            adj = T.simd.vexpdif(old, peak, mask)
                            p = T.simd.vexpdif(z, peak, mask)
                            if wide_keys or short_split:
                                p1 = T.simd.vexpdif(upper, peak, mask)
                                summands = T.simd.vadd(p, p1, mask)
                                T.simd.vsts(
                                    pu[rr, 64],
                                    T.simd.vcvt(p1, dtype, round="ROUND_R", sat=False, part=0),
                                    mask,
                                    dist="PK_B32",
                                )
                            else:
                                summands = p
                            dsum = T.simd.vadd(
                                T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), adj, mask),
                                T.simd.vcadd(summands, mask),
                                one,
                            )
                            T.simd.vsts(mx[rr], peak, one, dist="ONEPT_B32")
                            T.simd.vsts(den[rr], dsum, one, dist="ONEPT_B32")
                            T.simd.vsts(alpha[rr], adj, one, dist="ONEPT_B32")
                            T.simd.vsts(
                                pu[rr, 0],
                                T.simd.vcvt(p, dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                    T.dual_copy(pu, prob)
                T.copy(prob, pa)
                for j in T.Pipelined(qp // panel, num_stages=2):
                    c = j * panel
                    T.copy(kl[:, c : c + panel], vb, transpose=True)
                    T.gemm(pa, vb, pv, transpose_A=lanes, transpose_B=True, clear_accum=True)
                    T.dual_copy(pv, part)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for rr in T.serial(bm // 2):
                            for col in T.unroll(panel // 64, explicit=True):
                                prior = T.simd.vmul(
                                    T.simd.vld(acc[rr, c + col * 64]),
                                    T.simd.vld(alpha[rr], dist="BRC_B32"),
                                    mask,
                                )
                                T.simd.vsts(
                                    acc[rr, c + col * 64],
                                    T.simd.vadd(prior, T.simd.vld(part[rr, col * 64]), mask),
                                    mask,
                                )
            if fuse_output or direct_stats:
                # Pack the final FP32 accumulator in-place. Each successive
                # output vector ends no later than the consumed input vector.
                if direct_stats:
                    # One subblock owns half the heads. A partial tile has
                    # already been masked by the online softmax. Empty requests
                    # keep zero weight and negative-infinite LSE.
                    if short_split:
                        with T.SimdVF():
                            lanes32 = T.simd.pset(32, "PAT_VL32")
                            mass = T.simd.vld(den[0])
                            positive = T.simd.vcmps(mass, T.float32(0), lanes32, "gt")
                            one = T.simd.vdup(T.float32(1), "float32", lanes32)
                            safe = T.simd.vmax(one, mass, lanes32)
                            inverse = T.simd.vdiv(one, safe, lanes32)
                            factor = T.simd.vmul(
                                inverse, T.simd.vld(cache_factor[0], dist="BRC_B32"), lanes32
                            )
                            weight = T.simd.vsel(
                                factor, T.simd.vdup(T.float32(0), "float32", lanes32), positive
                            )
                            norm = T.simd.vadd(
                                T.simd.vld(mx[0]), T.simd.vln(safe, lanes32), lanes32
                            )
                            final_lse = T.simd.vsel(
                                norm,
                                T.simd.vdup(-T.infinity("float32"), "float32", lanes32),
                                positive,
                            )
                            T.simd.vsts(alpha[0], weight, lanes32, dist="NORM_B32")
                            T.simd.vsts(mx[0], final_lse, lanes32, dist="NORM_B32")
                        T.copy(
                            mx[: bm // 2], stats[batch, sub * (bm // 2) : (sub + 1) * (bm // 2), 0]
                        )
                    else:
                        with T.SimtVF(threads=64):
                            for r in T.Parallel(bm // 2):
                                alpha[r] = T.if_then_else(
                                    den[r] > 0, T.float32(1) / den[r], T.float32(0)
                                )
                                stats[batch, sub * (bm // 2) + r, query] = T.if_then_else(
                                    den[r] > 0, mx[r] + T.log(den[r]), -T.infinity("float32")
                                )
                if full_heads or direct_stats:
                    result = T.view(acc, (bm, qp), dtype=dtype)
                else:
                    result = T.alloc_shared((bm // 2, qp), dtype)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for rr in T.serial(bm // 2):
                        divisor = T.simd.vld(alpha[rr] if direct_stats else den[rr], dist="BRC_B32")
                        for col in T.serial(qp // 64):
                            v = (
                                T.simd.vmul(T.simd.vld(acc[rr, col * 64]), divisor, mask)
                                if direct_stats
                                else T.simd.vdiv(T.simd.vld(acc[rr, col * 64]), divisor, mask)
                            )
                            T.simd.vsts(
                                result[rr, col * 64],
                                T.simd.vcvt(v, dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                first_head = group * hg + tile * bm + sub * (bm // 2)
                T.copy(
                    result[0 : bm // 2, :],
                    numer[batch, query, first_head : first_head + bm // 2, :],
                )
            else:
                T.copy(
                    acc,
                    numer[
                        batch,
                        query,
                        group,
                        tile,
                        split,
                        sub * (bm // 2) : (sub + 1) * (bm // 2),
                        :,
                    ],
                )
                with T.SimtVF(threads=64):
                    for rr in T.Parallel(bm // 2):
                        stats[batch, query, group, tile, split, sub * (bm // 2) + rr, 0] = mx[rr]
                        stats[batch, query, group, tile, split, sub * (bm // 2) + rr, 1] = den[rr]

    return tilelang.compile(main, target="ascend", out_idx=-1 if fuse_output else [-2, -1])


@functools.lru_cache(maxsize=48)
def _finish(sq, h, g, dim, dtype, ns, fp8, with_lse, full_paged=False):
    b = T.dynamic("batch")
    hg = h // g
    bm = 128 if full_paged else (32 if hg <= 32 else 64)
    ht = (hg + bm - 1) // bm
    qp = (dim + 63) // 64 * 64

    @T.prim_func
    def main(
        numer: T.Tensor((b, sq, g, ht, ns, bm, qp), "float32"),
        stats: T.Tensor((b, sq, g, ht, ns, bm, 2), "float32"),
        kv_scale: T.Tensor((1,), "float32") if fp8 else None,
        out: T.Tensor((b, sq, h, dim), dtype),
        lse: T.Tensor((b, h, sq), "float32") if with_lse else None,
    ):
        with T.Kernel(64) as bx:
            tilebuf = T.alloc_shared((ns, qp), "float32")
            weights = T.alloc_shared((ns,), "float32")
            result = T.alloc_shared((qp,), dtype)
            for task in T.serial(bx, b * sq * h, 64):
                batch = task // (sq * h)
                query = task // h % sq
                head = task % h
                group = head // hg
                tile = head % hg // bm
                rr = head % hg % bm
                for j in T.serial(ns):
                    T.copy(numer[batch, query, group, tile, j, rr, :], tilebuf[j, :])
                with T.SimtVF(threads=32):
                    for _ in T.Parallel(1):
                        peak = T.alloc_local((1,), "float32")
                        den = T.alloc_local((1,), "float32")
                        peak[0] = -3.402823466e38
                        den[0] = 0
                        for j in T.serial(ns):
                            peak[0] = T.max(peak[0], stats[batch, query, group, tile, j, rr, 0])
                        for j in T.serial(ns):
                            w = T.exp(stats[batch, query, group, tile, j, rr, 0] - peak[0])
                            den[0] += w * stats[batch, query, group, tile, j, rr, 1]
                        for j in T.serial(ns):
                            w = T.exp(stats[batch, query, group, tile, j, rr, 0] - peak[0])
                            weight = T.if_then_else(den[0] > 0, w / den[0], 0)
                            weights[j] = weight * kv_scale[0] if fp8 else weight
                        if with_lse:
                            lse[batch, head, query] = T.if_then_else(
                                den[0] > 0,
                                peak[0] + T.log(den[0]),
                                -T.infinity("float32"),
                            )
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for col in T.serial(qp // 64):
                        acc = T.simd.alloc_local((1,), "float32")
                        acc[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        for j in T.serial(ns):
                            v = T.simd.vld(tilebuf[j, col * 64])
                            w = T.simd.vld(weights[j], dist="BRC_B32")
                            acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v, w, mask), mask)
                        T.simd.vsts(
                            result[col * 64],
                            T.simd.vcvt(acc[0], dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                T.copy(result[:dim], out[batch, query, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[-2, -1] if with_lse else -1)


def _qpack(q, rope, g):
    b, s, h, d = q.shape
    hg = h // g
    bm = 32 if hg <= 32 else 64
    if d % 64:
        q = F.pad(q, (0, (-d) % 64))
    if rope.shape[-1] % 64:
        rope = F.pad(rope, (0, (-rope.shape[-1]) % 64))
    merged = torch.cat((q, rope), -1).reshape(b, s, g, hg, -1)
    return F.pad(merged, (0, 0, 0, (-hg) % bm)) if hg % bm else merged


class AscendMLADenseDecodeKernel(Kernel, MLADecodeFwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.dtype = call.dtype

    def forward(self, q, q_pe, k, k_pe):
        b, h, d = q.shape
        _, sk, g, _ = k.shape
        pe = q_pe.shape[-1]
        if not (b and h and sk and d):
            return torch.zeros_like(q)
        bm = 32 if h // g <= 32 else 64
        jobs = b * g * ((h // g + bm - 1) // bm)
        # Two score vectors share one row maximum. Restrict this dispatch to
        # complete 128-key tiles so the dense kernel needs no per-lane tail mask.
        wide_keys = sk % 128 == 0 and d >= 256
        key_tile = 128 if wide_keys else 64
        ns = min(32, max(1, (96 + jobs - 1) // jobs), (sk + key_tile - 1) // key_tile)
        # If there is at least one full Cube wave, each owner can finish its
        # heads locally. This avoids spilling a wide FP32 output for a merge.
        fuse_output = jobs >= 32 and (h // g) % bm == 0 and d % 64 == 0
        if fuse_output:
            ns = 1
        # Reuse one KV tile across the full set of heads. For a half wave
        # at 4K the saved transfers also outweigh splitting the heads.
        half_wave = b == 16 and sk == 4096 and self.dtype == torch.bfloat16
        full_heads = (
            (half_wave or (b >= 32 and b % 32 == 0))
            and wide_keys
            and (h, g, d, pe) == (128, 1, 512, 64)
        )
        packed = _qpack(q[:, None], q_pe[:, None], g)
        if d % 64 or sk % 64:
            k = F.pad(k, (0, (-d) % 64, 0, 0, 0, (-sk) % 64))
        if pe and (pe % 64 or sk % 64):
            k_pe = F.pad(k_pe, (0, (-pe) % 64, 0, 0, 0, (-sk) % 64))
        run = _partials(
            1,
            h,
            g,
            d,
            pe,
            self.dtype_str,
            (d + pe) ** -0.5,
            ns,
            0,
            False,
            False,
            fuse_output,
            wide_keys,
            full_heads,
            # The extra transfer slot pays off on longer, multi-wave scans.
            dual_projection=full_heads and b >= 64 and sk >= 4096,
            reciprocal_output=full_heads and half_wave,
        )
        args = (
            (packed, k.contiguous(), k_pe.contiguous(), sk) if pe else (packed, k.contiguous(), sk)
        )
        if fuse_output:
            return run(*args)[:, 0]
        numer, stats = run(*args)
        return _finish(1, h, g, d, self.dtype_str, ns, False, False)(numer, stats)[:, 0]


class AscendMLAPagedKernel(Kernel, MLAPagedFwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.dtype = call.dtype
        self.call = call

    def forward(self, q, kv_cache, block_table, cache_seqlens, kv_scale=None):
        c = self.call
        b, s, h, dk = q.shape
        d = c.dim_v
        pe = dk - d
        if not (b and s and h and kv_cache.numel() and block_table.shape[1]):
            return q.new_zeros((b, s, h, d)), q.new_full(
                (b, h, s), -float("inf"), dtype=torch.float32
            )
        paged_schedule = (
            c.page_size == 64 and d == 512 and pe == 64 and h == 128 and not c.quantized
        )
        # A partial wave of requests still needs split-KV parallelism.
        ns = (1 if b * s >= 32 else 4) if paged_schedule else 8
        # The 64-head FP8 page kernel has one tile per request.
        # Reduce the FP32 merge traffic when the batch fills a core wave.
        if (
            c.quantized
            and c.page_size == 64
            and h == 64
            and s == 1
            and d == 512
            and pe == 64
            and b >= 32
            and self.dtype_str == "bfloat16"
            and c.is_causal
            and c.sm_scale is None
        ):
            ns = 1
        direct_page = (paged_schedule or c.quantized) and ns == 1
        packed = (
            q.contiguous().reshape(b, s, 1, h, dk)
            if direct_page
            else _qpack(q[..., :d], q[..., d:], 1)
        )
        cache = kv_cache.reshape(-1, dk).contiguous()
        args = [
            packed,
            cache.view(torch.uint8) if c.quantized else cache,
            block_table.contiguous(),
            cache_seqlens.contiguous(),
        ]
        if c.quantized:
            args.append(kv_scale.contiguous())
        args.append(0)
        numer, stats = _partials(
            s,
            h,
            1,
            d,
            pe,
            self.dtype_str,
            dk**-0.5 if c.sm_scale is None else c.sm_scale,
            ns,
            c.page_size,
            c.quantized,
            c.is_causal,
            overlap_pages=paged_schedule,
        )(*args)
        if direct_page:
            return numer, stats
        finish = _finish(
            s, h, 1, d, self.dtype_str, ns, c.quantized, True, full_paged=paged_schedule
        )
        return tuple(finish(numer, stats, kv_scale) if c.quantized else finish(numer, stats))


register_kernel_type("MLADenseDecodeFwdOp", "ascend", AscendMLADenseDecodeKernel)
register_kernel_type("MLAPagedFwdOp", "ascend", AscendMLAPagedKernel)
