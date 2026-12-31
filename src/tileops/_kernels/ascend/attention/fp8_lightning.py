"""Ascend FP8 grouped index scores with per-key scaling and device-side windows."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F

from tileops._kernels.attention.fp8_lightning_indexer import (
    FP8LightningIndexerFwdInterface,
)
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


@functools.lru_cache(maxsize=32)
def _paired_scores(batch, seq, sk, dim):
    bc = 128 if (batch, seq, sk, dim) == (1, 8192, 32768, 64) else 256
    half = bc // 2
    fp8 = "float8_e4m3fn"
    pairs = seq // 2
    tiles = sk // bc
    grid = min(32, pairs * batch)

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq, 1, 64, dim), fp8),
        k: T.Tensor((batch, sk, 1, dim), fp8),
        scales: T.Tensor((batch, sk, 1), "float32"),
        weights: T.Tensor((seq, 1, 64), "float32"),
        starts: T.Tensor((seq,), "int32"),
        ends: T.Tensor((seq,), "int32"),
        output: T.Tensor((batch, seq, sk, 1), "float32"),
    ):
        with T.MixedKernel(grid) as (bx, sub):
            qq = T.view(q, (batch, seq * 64, dim))
            ww = T.view(weights, (seq * 64,))
            keys = T.alloc_l1((bc, dim), fp8)
            queries = T.alloc_l1((128, dim), fp8)
            a = T.alloc_l0a((bc, dim), fp8)
            b = T.alloc_l0b((128, dim), fp8)
            c = T.alloc_l0c((bc, 128), "float32")
            dots = T.alloc_shared((half, 128), "float32")
            w = T.alloc_shared((128,), "float32")
            scale = T.alloc_shared((half,), "float32")
            sums = T.alloc_shared((2, half), "float32")
            T.annotate_buffer_versions({sums: 2, dots: 2, a: 2, keys: 2, scale: 2, c: 2})
            for job in T.serial(bx, pairs * batch, grid):
                bi = job // pairs
                qi = job % pairs * 2
                # Merge the two tile intervals, retaining the separate masks.
                l0 = T.alloc_var("int32", init=T.max(0, starts[qi]))
                l1 = T.alloc_var("int32", init=T.max(0, starts[qi + 1]))
                r0 = T.alloc_var("int32", init=T.max(0, T.min(sk, ends[qi])))
                r1 = T.alloc_var("int32", init=T.max(0, T.min(sk, ends[qi + 1])))
                low0 = T.alloc_var("int32", init=T.if_then_else(l0 < r0, l0 // bc, tiles))
                low1 = T.alloc_var("int32", init=T.if_then_else(l1 < r1, l1 // bc, tiles))
                high0 = T.alloc_var("int32", init=T.if_then_else(l0 < r0, T.ceildiv(r0, bc), 0))
                high1 = T.alloc_var("int32", init=T.if_then_else(l1 < r1, T.ceildiv(r1, bc), 0))
                begin = T.alloc_var("int32", init=T.min(low0, low1))
                end = T.alloc_var("int32", init=T.max(high0, high1))
                skip = T.alloc_var(
                    "int32",
                    init=T.if_then_else(
                        (l0 < r0) & (l1 < r1), T.max(0, T.max(low0, low1) - T.min(high0, high1)), 0
                    ),
                )
                T.copy(qq[bi, qi * 64 : qi * 64 + 128, :], queries)
                T.copy(ww[qi * 64 : qi * 64 + 128], w)
                T.copy(queries, b)
                for it in T.Serial(
                    0,
                    T.max(0, end - begin - skip),
                    annotations={"multi_buffer_eligible": [sums, dots, a, keys, scale, c]},
                ):
                    tile = T.alloc_var("int32", init=begin + it)
                    if begin + it >= T.min(high0, high1):
                        tile = tile + skip
                    start = tile * bc
                    base = start + sub * half
                    T.copy(k[bi, start : start + bc, 0, :], keys)
                    T.copy(scales[bi, base : base + half, 0], scale)
                    T.copy(keys, a)
                    T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                    T.dual_copy(c, dots)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        wa = T.simd.vld(w[0])
                        wb = T.simd.vld(w[64])
                        for row in T.serial(half):
                            f = T.simd.vld(scale[row], dist="BRC_B32")
                            za = T.simd.vmul(T.simd.vld(dots[row, 0]), f, mask)
                            zb = T.simd.vmul(T.simd.vld(dots[row, 64]), f, mask)
                            va = T.simd.vcadd(
                                T.simd.vmul(T.simd.vmaxs(za, T.float32(0), mask), wa, mask), mask
                            )
                            vb = T.simd.vcadd(
                                T.simd.vmul(T.simd.vmaxs(zb, T.float32(0), mask), wb, mask), mask
                            )
                            T.simd.vsts(sums[0, row], va, one, dist="ONEPT_B32")
                            T.simd.vsts(sums[1, row], vb, one, dist="ONEPT_B32")
                    if (l0 > base) | (l1 > base) | (base + half > r0) | (base + half > r1):
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
                            for part in T.unroll(half // 64, explicit=True):
                                first = base + part * 64
                                lo_a = T.simd.update_mask(T.min(64, T.max(0, l0 - first)), 32)
                                hi_a = T.simd.update_mask(T.min(64, T.max(0, r0 - first)), 32)
                                lo_b = T.simd.update_mask(T.min(64, T.max(0, l1 - first)), 32)
                                hi_b = T.simd.update_mask(T.min(64, T.max(0, r1 - first)), 32)
                                sa = T.simd.vsel(T.simd.vld(sums[0, part * 64]), neg, hi_a)
                                sb = T.simd.vsel(T.simd.vld(sums[1, part * 64]), neg, hi_b)
                                T.simd.vsts(sums[0, part * 64], T.simd.vsel(neg, sa, lo_a), full)
                                T.simd.vsts(sums[1, part * 64], T.simd.vsel(neg, sb, lo_b), full)
                    T.copy(sums, output[bi, qi : qi + 2, base : base + half, 0])

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=32)
def _scores(batch, seq, sk, heads, groups, dim, clean=False):
    if (
        clean
        and groups == 1
        and heads <= 64
        and dim in (64, 128)
        and seq >= 64
        and seq % 2 == 0
        and sk >= 512
        and sk % 256 == 0
    ):
        return _paired_scores(batch, seq, sk, dim)
    # The Cube yields one row of head scores per key. Each Vector subblock
    # reduces half the keys, keeping per-head scores out of global memory.
    bh = 64
    # Keep each core's prefill loop intact. Split decode queries use
    # the single-buffer path so their event ring does not span splits.
    resident = (
        groups == 1
        and heads <= bh
        and dim in (64, 128)
        and seq >= 64
        and sk >= 512
        and sk % 128 == 0
    )
    bc = 256 if resident and sk % 256 == 0 else 128
    hg = heads // groups
    hp = (hg + bh - 1) // bh * bh
    kp = (sk + bc - 1) // bc * bc
    dp = (dim + 31) // 32 * 32
    # Keep a single padded query tile in L0B throughout the key loop.
    mad = dp if resident else (64 if dp % 64 == 0 else 32)
    nt = kp // bc
    query_jobs = batch * seq * groups
    splits = min(nt, max(1, (64 + query_jobs - 1) // query_jobs))
    jobs = query_jobs * splits
    grid = min(32, jobs)
    fp8 = "float8_e4m3fn"

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq, groups, hp, dp), fp8),
        k: T.Tensor((batch, kp, groups, dp), fp8),
        scales: T.Tensor((batch, kp, groups), "float32"),
        weights: T.Tensor((seq, groups, hp), "float32"),
        starts: T.Tensor((seq,), "int32"),
        ends: T.Tensor((seq,), "int32"),
        output: T.Tensor((batch, seq, sk, groups), "float32"),
    ):
        with T.MixedKernel(grid) as (bx, sub):
            keys = T.alloc_l1((bc, dp), fp8)
            queries = T.alloc_l1((bh, dp), fp8)
            a = T.alloc_l0a((bc, mad), fp8)
            b = T.alloc_l0b((bh, mad), fp8)
            c = T.alloc_l0c((bc, bh), "float32")
            dots = T.alloc_shared((bc // 2, bh), "float32")
            w = T.alloc_shared((bh,), "float32")
            scale = T.alloc_shared((bc // 2,), "float32")
            sums = T.alloc_shared((bc // 2,), "float32")
            if resident:
                T.annotate_buffer_versions({sums: 2, dots: 2, a: 2, keys: 2, scale: 2})
            for job in T.serial(bx, jobs, grid):
                query_job = job // splits
                bi = query_job // (groups * seq)
                qi = query_job // groups % seq
                g = query_job % groups
                split = job % splits
                first = T.max(0, starts[qi])
                last = T.min(sk, ends[qi])
                first_tile = first // bc
                num_tiles = T.if_then_else(last > first, T.ceildiv(last, bc) - first_tile, 0)
                begin = first_tile + num_tiles * split // splits
                end = first_tile + num_tiles * (split + 1) // splits
                if hp == bh:
                    T.copy(q[bi, qi, g, :, :], queries)
                    T.copy(weights[qi, g, :], w)
                    if resident:
                        T.copy(queries, b)
                for key_tile in T.Serial(
                    begin,
                    end,
                    annotations={"multi_buffer_eligible": [sums, dots, a, keys, scale]}
                    if resident
                    else {},
                ):
                    start = key_tile * bc
                    T.copy(k[bi, start : start + bc, g, :], keys)
                    T.copy(
                        scales[
                            bi,
                            start + sub * (bc // 2) : start + (sub + 1) * (bc // 2),
                            g,
                        ],
                        scale,
                    )
                    for head_tile in T.serial(hp // bh):
                        h = head_tile * bh
                        if hp != bh:
                            T.copy(q[bi, qi, g, h : h + bh, :], queries)
                            T.copy(weights[qi, g, h : h + bh], w)
                        for j in T.serial(dp // mad):
                            col = j * mad
                            T.copy(keys[:, col : col + mad], a)
                            if not resident:
                                T.copy(queries[:, col : col + mad], b)
                            T.gemm(a, b, c, transpose_B=True, clear_accum=j == 0)
                        T.dual_copy(c, dots)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            one = T.simd.pset(32, "PAT_VL1")
                            ws = T.simd.vld(w[0])
                            for row in T.serial(bc // 2):
                                z = T.simd.vmul(
                                    T.simd.vld(dots[row, 0]),
                                    T.simd.vld(scale[row], dist="BRC_B32"),
                                    mask,
                                )
                                val = T.simd.vcadd(
                                    T.simd.vmul(T.simd.vmaxs(z, T.float32(0), mask), ws, mask),
                                    mask,
                                )
                                if head_tile == 0:
                                    T.simd.vsts(sums[row], val, one, dist="ONEPT_B32")
                                else:
                                    prev = T.simd.vld(sums[row], dist="BRC_B32")
                                    T.simd.vsts(
                                        sums[row],
                                        T.simd.vadd(prev, val, one),
                                        one,
                                        dist="ONEPT_B32",
                                    )
                    # A full, contiguous subblock can be stored directly.
                    # Scalar edges must not overwrite logits outside the window.
                    if resident:
                        base = start + sub * (bc // 2)
                        if first <= base and base + bc // 2 <= last:
                            T.copy(sums, output[bi, qi, base : base + bc // 2, 0])
                        else:
                            with T.SimtVF(threads=bc // 2):
                                for r in T.Parallel(bc // 2):
                                    if first <= base + r and base + r < last:
                                        output[bi, qi, base + r, 0] = sums[r]
                    else:
                        with T.SimtVF(threads=bc // 2):
                            for r in T.Parallel(bc // 2):
                                pos = start + sub * (bc // 2) + r
                                if first <= pos and pos < last:
                                    output[bi, qi, pos, g] = sums[r]

    return tilelang.compile(main, target="ascend", out_idx=[])


class AscendFP8LightningIndexerKernel(Kernel, FP8LightningIndexerFwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, IndexQ, IndexK, IndexKScale, Weights, Starts, Ends):
        c = self.call
        b, s, h, d = IndexQ.shape
        _, n, g, _ = IndexK.shape
        if not (b and s and n):
            return torch.empty((b, s, n, g), device=IndexQ.device, dtype=torch.float32)
        hg = h // g
        q = IndexQ.reshape(b, s, g, hg, d)
        w = Weights.reshape(s, g, hg)
        key = IndexK
        scale = IndexKScale
        if d % 32 or hg % 64:
            q = F.pad(q.view(torch.uint8), (0, (-d) % 32, 0, (-hg) % 64)).view(IndexQ.dtype)
        if hg % 64:
            w = F.pad(w, (0, (-hg) % 64))
        if n % 128 or d % 32:
            key = F.pad(key.view(torch.uint8), (0, (-d) % 32, 0, 0, 0, (-n) % 128)).view(
                IndexK.dtype
            )
        if n % 128:
            scale = F.pad(scale, (0, 0, 0, (-n) % 128))
        shape = (b, s, n, g)
        output = (
            torch.full(shape, -torch.inf, dtype=torch.float32, device=IndexQ.device)
            if c.clean_logits
            else torch.empty(shape, dtype=torch.float32, device=IndexQ.device)
        )
        _scores(b, s, n, h, g, d, c.clean_logits)(q, key, scale, w, Starts, Ends, output)
        return output


register_kernel_type("FP8LightningIndexerFwdOp", "ascend", AscendFP8LightningIndexerKernel)
