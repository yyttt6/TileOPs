"""MLA prefill after decompression, using the ragged FlashAttention core."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout

from tileops._kernels.ascend.attention.gqa_varlen import _attention, _layout, _pack
from tileops._kernels.attention.call_spec import MLAVarlenFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


@functools.lru_cache(maxsize=32)
def _direct_prefill(batch, heads, dtype):
    """Causal MLA for 128 data and 64 shared position channels."""
    bm, bn, rows = (128, 128, 64)
    dp, vp, depth_step, value_tile = (192, 128, 64, 128)
    scale = 192 ** (-0.5)
    alpha_rows = rows * 2
    # Load the first 1024 positions once per core and request. K and V
    # vary by head. Stream the remaining position blocks.
    cached_tiles = 8
    qcap = T.dynamic("packed_queries")
    kcap = T.dynamic("packed_keys")

    # A lane owns one query and walks the 128 key rows in a block.
    # Only the last tile can overlap the causal diagonal. Padding lanes
    # have their own independent statistics and are never written to GM.
    @T.macro
    def query_softmax(su, pu, maxv, denom, alpha, slot, sub, diagonal):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            active = T.simd.pset(16, "PAT_VL64")
            neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
            prior = T.simd.vld(maxv[0])
            probability_ptr = T.simd.make_ubuf_ptr(T.access_ptr(pu[0, 0], "w", 129, 64), dtype)
            maxima = T.simd.alloc_local((4,), "float32")
            for lane in T.unroll(4, explicit=True):
                maxima[lane] = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for k0 in range(0, 128, 4):
                for lane in T.unroll(4, explicit=True):
                    x = T.simd.vld(su[k0 + lane, 0])
                    if diagonal:
                        hidden = T.simd.update_mask(T.min(64, T.max(0, k0 + lane - sub * 64)), 32)
                        maxima[lane] = T.simd.vmax(maxima[lane], T.simd.vsel(neg, x, hidden), full)
                    else:
                        maxima[lane] = T.simd.vmax(maxima[lane], x, full)
            ab = T.simd.vmax(maxima[0], maxima[1], full)
            cd = T.simd.vmax(maxima[2], maxima[3], full)
            peak = T.simd.vmax(
                prior, T.simd.vmuls(T.simd.vmax(ab, cd, full), T.float32(scale), full), full
            )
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
                    if diagonal:
                        invisible = T.simd.update_mask(
                            T.min(64, T.max(0, k0 + lane - sub * 64)), 32
                        )
                        prob = T.simd.vexpdif(T.simd.vsel(neg, score, invisible), peak, full)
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
    def accumulate(acc, partial, alpha, slot, col):
        with T.SimdVF():
            mask = T.simd.pset(32)
            for rr in T.serial(rows):
                weight = T.simd.vld(alpha[slot + rr], dist="BRC_B32")
                for dd in T.serial(value_tile // 64):
                    cur = T.simd.vld(partial[rr, dd * 64])
                    old = T.simd.vld(acc[rr, col + dd * 64])
                    val = T.simd.vadd(T.simd.vmul(old, weight, mask), cur, mask)
                    T.simd.vsts(acc[rr, col + dd * 64], val, mask, dist="NORM_B32")

    @T.prim_func
    def main(
        q: T.Tensor((qcap, heads, dp), dtype),
        k: T.Tensor((kcap, heads, 128), dtype),
        rope: T.Tensor((kcap, 64), dtype),
        v: T.Tensor((kcap, heads, vp), dtype),
        cq: T.Tensor((batch + 1,), "int32"),
        out: T.Tensor((qcap, heads, vp), dtype),
        lse: T.Tensor((heads, qcap), "float32"),
    ):
        with T.MixedKernel(32) as (bx, sub):
            qa = T.alloc_l0a((bm, depth_step), dtype)
            kb_l0 = T.alloc_l0b((bn, depth_step), dtype)
            pa_l0 = T.alloc_l0a((bm, bn), dtype)
            vb_l0 = T.alloc_l0b((value_tile, bn), dtype)
            qa1 = T.alloc_l0a((bm, depth_step), dtype)
            kb1 = T.alloc_l0b((bn, depth_step), dtype)
            ql = T.alloc_l1((bm, dp), dtype)
            kl = T.alloc_l1((bn, 128), dtype)
            positions = T.alloc_l1((cached_tiles * bn, 64), dtype)
            kr = T.alloc_l1((bn, 64), dtype)
            vl = T.alloc_l1((value_tile, bn), dtype)
            pl = T.alloc_l1((bm, bn), dtype)
            score = T.alloc_l0c((bm, bn), "float32")
            pv = T.alloc_l0c((bm, value_tile), "float32")
            su = T.alloc_shared((bn, rows), "float32")
            pu = T.alloc_shared((bn + 1, rows), dtype)
            T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
            partial = T.alloc_shared((rows, value_tile), "float32")
            acc = T.alloc_shared((rows, vp), "float32")
            maxv = T.alloc_shared((rows,), "float32")
            denom = T.alloc_shared((rows,), "float32")
            alpha = T.alloc_shared((alpha_rows,), "float32")
            result = T.alloc_shared((rows, value_tile), dtype)
            task = T.alloc_var("int32", init=bx)
            for b in T.serial(batch):
                lq = cq[b + 1] - cq[b]
                lk = lq
                offset = lk - lq
                jobs = T.ceildiv(lq, bm) * heads
                if lq > 0:
                    T.copy(
                        rope[cq[b] : cq[b] + T.min(lq, cached_tiles * bn), :],
                        positions,
                    )
                while task < jobs:
                    # Rotate each group of 32 complete tiles to spread causal work.
                    tile_id = task // heads
                    lane = task % heads
                    mapped = T.alloc_var("int32", init=task)
                    if (tile_id // 32 + 1) * 32 <= T.ceildiv(lq, bm):
                        head = lane // 32 * 32 + tile_id % 32
                        query = tile_id // 32 * 32 + (lane % 32 ^ tile_id % 32)
                        mapped = query * heads + head
                    g = mapped % heads
                    start = mapped // heads * bm
                    qp = cq[b] + start
                    kbase = cq[b]
                    T.copy(q[qp : qp + T.min(bm, lq - start), g, :], ql)
                    with T.SimdVF():
                        T.fill(acc, T.float32(0))
                        T.fill(denom, T.float32(0))
                        T.fill(maxv, T.float32(-3.402823466e38))
                    qhi = T.min((start + bm - 1), lq - 1)
                    end = T.alloc_var("int32", init=lk)
                    end = T.min(end, qhi + offset + 1)
                    count = T.ceildiv(T.max(end, 0), bn)
                    # Overlap QK and the previous PV. Drain PV on the last iteration.
                    for j in T.serial(count + 1):
                        with T.Stage(0):
                            if j < count:
                                kb = kbase + j * bn
                                live = T.min(bn, lk - j * bn)
                                T.copy(k[kb : kb + live, g, :], kl)
                                if j >= cached_tiles:
                                    T.copy(rope[kb : kb + live, :], kr)
                                T.copy(kl[:, 0:64], qa)
                                T.copy(ql[:, 0:64], kb_l0)
                                T.gemm(qa, kb_l0, score, transpose_B=True, clear_accum=True)
                                T.copy(kl[:, 64:128], qa1)
                                T.copy(ql[:, 64:128], kb1)
                                T.gemm(qa1, kb1, score, transpose_B=True, clear_accum=False)
                                if j < cached_tiles:
                                    T.copy(positions[j * bn : (j + 1) * bn, :], qa)
                                else:
                                    T.copy(kr, qa)
                                T.copy(ql[:, 128:192], kb_l0)
                                T.gemm(qa, kb_l0, score, transpose_B=True, clear_accum=False)
                                T.dual_copy(score, su)
                            if j > 0:
                                prior_k = kbase + (j - 1) * bn
                                T.dual_copy(pu[:bn, :], pl)
                                live_v = T.min(bn, lk - (j - 1) * bn)
                                T.copy(v[prior_k : prior_k + live_v, g, :], vl)
                                T.copy(pl, pa_l0)
                                T.copy(vl, vb_l0, transpose=True)
                                T.gemm(
                                    pa_l0,
                                    vb_l0,
                                    pv,
                                    transpose_A=True,
                                    transpose_B=True,
                                    clear_accum=True,
                                )
                            if j < count:
                                if j * bn < start:
                                    query_softmax(
                                        su, pu, maxv, denom, alpha, j % 2 * rows, sub, False
                                    )
                                else:
                                    query_softmax(
                                        su, pu, maxv, denom, alpha, j % 2 * rows, sub, True
                                    )
                            if j > 0:
                                T.dual_copy(pv, partial)
                                accumulate(acc, partial, alpha, (1 - j % 2) * rows, 0)
                    row0 = qp + sub * rows
                    used = T.max(0, T.min(rows, lq - start - sub * rows))
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        mass = T.simd.vld(denom[0])
                        high = T.simd.vld(maxv[0])
                        positive = T.simd.vcmps(mass, T.float32(0), full, "gt")
                        one = T.simd.vdup(T.float32(1), "float32", full)
                        safe = T.simd.vmax(one, mass, full)
                        normalizer = T.simd.vadd(high, T.simd.vln(safe, full), full)
                        neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
                        T.simd.vsts(maxv[0], T.simd.vsel(normalizer, neg, positive), full)
                        T.simd.vsts(denom[0], T.simd.vdiv(one, safe, full), full)
                    for value_part in T.serial(vp // value_tile):
                        col = value_part * value_tile
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            for rr in T.serial(rows):
                                divisor = T.simd.vld(denom[rr], dist="BRC_B32")
                                for dd in T.serial(value_tile // 64):
                                    val = T.simd.vmul(
                                        T.simd.vld(acc[rr, col + dd * 64]), divisor, mask
                                    )
                                    result_vec = T.simd.vcvt(
                                        val, dtype, round="ROUND_R", sat=False, part=0
                                    )
                                    T.simd.vsts(
                                        result[rr, dd * 64], result_vec, mask, dist="PK_B32"
                                    )
                        if used > 0:
                            T.copy(result[:used, :], out[row0 : row0 + used, g, :])
                    if used > 0:
                        T.copy(maxv[:used], lse[g, row0 : row0 + used])
                    task += 32
                task -= jobs

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendMLAVarlenKernel(Kernel, MLAVarlenFwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        self.dtype = call.dtype

    def forward(self, q, k_nope, k_pe, v, cu_seqlens):
        t, h, d = q.shape
        dv = v.shape[-1]
        if not t:
            return v.new_empty((0, h, dv)), q.new_empty((h, 0), dtype=torch.float32)
        b = cu_seqlens.numel() - 1
        bm, bn = (64 if 128 < d <= 512 else 32), 128
        # For 192-wide keys, two 64-row query blocks visit the same
        # 128-row K/V tiles. Combining them halves the repeated transfers
        # on long aligned requests, with masking retained for ragged tails.
        if d == 192 and dv == 128 and self.call.is_causal and h in (64, 128) and t >= 512 * b:
            bm = 128
        if (
            bm == 128
            and self.call.sm_scale is None
            and k_nope.shape[-1] == 128
            and k_pe.shape[-1] == 64
            and self.dtype in (torch.bfloat16, torch.float16)
        ):
            # Keep the positional key shared across heads and use live sequence
            # offsets to bound both GM reads and output writes.
            out = v.new_empty((t, h, dv))
            lse = q.new_empty((h, t), dtype=torch.float32)
            _direct_prefill(b, h, self.dtype_str)(q, k_nope, k_pe, v, cu_seqlens, out, lse)
            return out, lse
        off = _layout(b, 1, bm, bn)(cu_seqlens, cu_seqlens)
        key = torch.cat((k_nope, k_pe[:, None, :].expand(-1, h, -1)), dim=-1)
        packed = []
        for mode, x, size, cap in (
            ("q", q, d, bm),
            ("k", key, d, bn),
            ("v", v, dv, bn),
        ):
            fn = _pack(b, h, h, size, cap, self.dtype_str, False, mode, 0, False)
            packed.append(fn(x, cu_seqlens, cu_seqlens, off))
        c = self.call
        core = _attention(
            b,
            h,
            h,
            d,
            self.dtype_str,
            c.is_causal,
            -1,
            -1,
            d**-0.5 if c.sm_scale is None else c.sm_scale,
            0.0,
            False,
            bm,
            bn,
            value_dim=dv,
            with_lse=True,
            packed_kh=h if d > 128 else 0,
        )
        out = q.new_empty((t, h, dv))
        lse = q.new_empty((h, t), dtype=torch.float32)
        core(*packed, cu_seqlens, cu_seqlens, off, out, lse)
        return out, lse


register_kernel_type("MLAVarlenFwdOp", "ascend", AscendMLAVarlenKernel)
