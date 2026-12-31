"""Dense grouped-query attention gradients with FP32, privately owned accumulators."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F

from tileops._kernels.attention.call_spec import (
    GQABwdInterface,
    GQAPreprocessBwdInterface,
)
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


@functools.lru_cache(maxsize=32)
def _row_stats(batch, length, heads, dim, scale, dtype):
    tile = 16
    chunks = (dim + 63) // 64
    tiles = (length + tile - 1) // tile

    @T.prim_func
    def main(
        o: T.Tensor((batch, length, heads, dim), dtype),
        do: T.Tensor((batch, length, heads, dim), dtype),
        lse: T.Tensor((batch, heads, length), "float32"),
        delta: T.Tensor((batch, heads, length), "float32"),
        log2: T.Tensor((batch, heads, length), "float32"),
    ):
        with T.Kernel(batch * heads * tiles) as bx:
            b = bx // (heads * tiles)
            h = bx // tiles % heads
            first = bx % tiles * tile
            used = T.min(tile, length - first)
            x = T.alloc_shared((tile, chunks * 64), dtype)
            dy = T.alloc_shared((tile, chunks * 64), dtype)
            d = T.alloc_shared((tile,), "float32")
            T.copy(o[b, first : first + used, h, :], x[:used, :dim])
            T.copy(do[b, first : first + used, h, :], dy[:used, :dim])
            with T.SimdVF():
                full = T.simd.pset(32)
                one = T.simd.pset(32, "PAT_VL1")
                for r in T.serial(used):
                    acc = T.simd.alloc_local((1,), "float32")
                    acc[0] = T.simd.vdup(T.float32(0), "float32", full)
                    for v in T.serial(chunks):
                        mask = T.simd.update_mask(T.min(64, dim - 64 * v), 32)
                        a = T.simd.vcvt(
                            T.simd.vld(x[r, v * 64], dist="UNPK_B16"), "float32", part=0
                        )
                        g = T.simd.vcvt(
                            T.simd.vld(dy[r, v * 64], dist="UNPK_B16"),
                            "float32",
                            part=0,
                        )
                        acc[0] = T.simd.vadd(acc[0], T.simd.vmul(a, g, mask), full)
                    total = T.simd.vmuls(T.simd.vcadd(acc[0], full), T.float32(scale), one)
                    T.simd.vsts(d[r], total, one, dist="ONEPT_B32")
            T.copy(d[:used], delta[b, h, first : first + used])
            with T.SimtVF(threads=32):
                for r in T.Parallel(tile):
                    if r < used:
                        v = lse[b, h, first + r]
                        log2[b, h, first + r] = T.if_then_else(
                            v == -T.infinity("float32"),
                            T.infinity("float32"),
                            v * 1.4426950408889634,
                        )

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


@functools.lru_cache(maxsize=64)
def _backward(batch, length, heads, kv_heads, dim, dtype, causal, wl, wr, scale, cap, kv_owner):
    tile = 64
    tiles = (length + tile - 1) // tile
    sp = tiles * tile
    dp = (dim + 15) // 16 * 16
    group = heads // kv_heads
    owners = kv_heads if kv_owner else heads
    rows = tile // 2
    correct_dk = kv_owner and dtype == "bfloat16" and group > 1
    vector_softmax = cap == 0 and wl < 0 and wr < 0

    if dim == 128 and causal and length > 0 and length % 128 == 0 and vector_softmax:
        return _resident_gradient(batch, length, heads, kv_heads, dim, dtype, scale, kv_owner)

    @T.prim_func
    def main(
        q: T.Tensor((batch, sp, heads, dp), dtype),
        k: T.Tensor((batch, sp, kv_heads, dp), dtype),
        v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        do: T.Tensor((batch, sp, heads, dp), dtype),
        log2: T.Tensor((batch, heads, sp), "float32"),
        delta: T.Tensor((batch, heads, sp), "float32"),
        grad: T.Tensor((batch, sp, owners, dp), dtype),
        grad_v: T.Tensor((batch, sp, kv_heads, dp), dtype) if kv_owner else None,
    ):
        with T.MixedKernel(batch * owners * tiles) as (bx, sub):
            b = bx // (owners * tiles)
            owner = bx // tiles % owners
            own_tile = bx % tiles
            own = own_tile * tile
            left_qk = T.alloc_l1((tile, dp), dtype)
            right_qk = T.alloc_l1((tile, dp), dtype)
            left_dp = T.alloc_l1((tile, dp), dtype)
            right_dp = T.alloc_l1((tile, dp), dtype)
            ds_l1 = T.alloc_l1((tile, tile), dtype)
            p_l1 = T.alloc_l1((tile, tile), dtype)
            right_t = T.alloc_l1((dp, tile), dtype)
            score = T.alloc_l0c((tile, tile), "float32")
            dprob = T.alloc_l0c((tile, tile), "float32")
            accum = T.alloc_l0c((tile, dp), "float32")
            accum_v = T.alloc_l0c((tile, dp), "float32")
            su = T.alloc_shared((rows, tile), "float32")
            du = T.alloc_shared((rows, tile), "float32")
            prob = T.alloc_shared((rows, tile), dtype)
            deriv = T.alloc_shared((rows, tile), dtype)
            if correct_dk:
                ds_lo = T.alloc_shared((rows, tile), dtype)
            if vector_softmax:
                lu = T.alloc_shared((tile,), "float32")
                dl = T.alloc_shared((tile,), "float32")
                if not kv_owner:
                    T.copy(log2[b, owner, own : own + tile], lu)
                    T.copy(delta[b, owner, own : own + tile], dl)
            if kv_owner:
                T.copy(k[b, own : own + tile, owner, :], left_qk)
                T.copy(v[b, own : own + tile, owner, :], left_dp)
            else:
                T.copy(q[b, own : own + tile, owner, :], left_qk)
                T.copy(do[b, own : own + tile, owner, :], left_dp)
            begin = own_tile if kv_owner and causal else 0
            limit = own_tile + 1 if not kv_owner and causal else tiles
            for g in T.serial(group if kv_owner else 1):
                h = owner * group + g if kv_owner else owner
                kh = owner if kv_owner else owner // group
                for j in T.serial(begin, limit):
                    other = j * tile
                    if kv_owner:
                        T.copy(q[b, other : other + tile, h, :], right_qk)
                        T.copy(do[b, other : other + tile, h, :], right_dp)
                    else:
                        T.copy(k[b, other : other + tile, kh, :], right_qk)
                        T.copy(v[b, other : other + tile, kh, :], right_dp)
                    T.gemm(left_qk, right_qk, score, transpose_B=True, clear_accum=True)
                    T.dual_copy(score, su)
                    T.gemm(left_dp, right_dp, dprob, transpose_B=True, clear_accum=True)
                    T.dual_copy(dprob, du)
                    if vector_softmax:
                        if kv_owner:
                            T.copy(log2[b, h, other : other + tile], lu)
                            T.copy(delta[b, h, other : other + tile], dl)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            zero = T.simd.vdup(T.float32(0), "float32", full)
                            for rr in T.serial(rows):
                                pos = own + sub * rows + rr
                                if kv_owner:
                                    ls = T.simd.vld(lu[0])
                                    de = T.simd.vld(dl[0])
                                else:
                                    ls = T.simd.vld(lu[sub * rows + rr], dist="BRC_B32")
                                    de = T.simd.vld(dl[sub * rows + rr], dist="BRC_B32")
                                z = T.simd.vmuls(T.simd.vld(su[rr, 0]), T.float32(scale), full)
                                p = T.simd.vexpdif(
                                    z,
                                    T.simd.vmuls(ls, T.float32(0.6931471805599453), full),
                                    full,
                                )
                                valid_count = T.min(tile, length - other)
                                if causal and not kv_owner:
                                    valid_count = T.min(valid_count, pos - other + 1)
                                mask = T.simd.update_mask(
                                    T.if_then_else(pos < length, T.max(0, valid_count), 0), 32
                                )
                                p = T.simd.vsel(p, zero, mask)
                                if causal and kv_owner:
                                    excluded = T.simd.update_mask(
                                        T.max(0, T.min(tile, pos - other)), 32
                                    )
                                    p = T.simd.vsel(zero, p, excluded)
                                dscore = T.simd.vmul(
                                    p,
                                    T.simd.vsub(
                                        T.simd.vmuls(
                                            T.simd.vld(du[rr, 0]),
                                            T.float32(scale),
                                            full,
                                        ),
                                        de,
                                        full,
                                    ),
                                    full,
                                )
                                rounded = T.simd.vcvt(
                                    dscore, dtype, round="ROUND_R", sat=False, part=0
                                )
                                T.simd.vsts(deriv[rr, 0], rounded, full, dist="PK_B32")
                                if correct_dk:
                                    err = T.simd.vsub(
                                        dscore, T.simd.vcvt(rounded, "float32", part=0), full
                                    )
                                    T.simd.vsts(
                                        ds_lo[rr, 0],
                                        T.simd.vcvt(err, dtype, round="ROUND_R", sat=False, part=0),
                                        full,
                                        dist="PK_B32",
                                    )
                                if kv_owner:
                                    T.simd.vsts(
                                        prob[rr, 0],
                                        T.simd.vcvt(p, dtype, round="ROUND_R", sat=False, part=0),
                                        full,
                                        dist="PK_B32",
                                    )
                    else:
                        with T.SimtVF(threads=128):
                            for rr, c in T.Parallel(rows, tile):
                                qi = other + c if kv_owner else own + sub * rows + rr
                                ki = own + sub * rows + rr if kv_owner else other + c
                                visible = qi < length and ki < length
                                if causal:
                                    visible = visible and ki <= qi
                                if wl >= 0:
                                    visible = visible and ki >= qi - wl
                                if wr >= 0:
                                    visible = visible and ki <= qi + wr
                                prob[rr, c] = 0
                                deriv[rr, c] = 0
                                if correct_dk:
                                    ds_lo[rr, c] = 0
                                if visible:
                                    z = su[rr, c] * scale
                                    dz = T.alloc_local((1,), "float32")
                                    dz[0] = du[rr, c] * scale - delta[b, h, qi]
                                    if cap > 0:
                                        clipped = T.tanh(z / cap)
                                        z = cap * clipped
                                        dz[0] *= 1 - clipped * clipped
                                    p = T.exp2(z * 1.4426950408889634 - log2[b, h, qi])
                                    if kv_owner:
                                        prob[rr, c] = p
                                    raw = p * dz[0]
                                    rounded = T.cast(raw, dtype)
                                    deriv[rr, c] = rounded
                                    if correct_dk:
                                        ds_lo[rr, c] = T.cast(
                                            raw - T.cast(rounded, "float32"), dtype
                                        )
                    T.dual_copy(deriv, ds_l1)
                    if kv_owner:
                        T.copy(q[b, other : other + tile, h, :], right_t, transpose=True)
                    else:
                        T.copy(k[b, other : other + tile, kh, :], right_t, transpose=True)
                    T.gemm(
                        ds_l1,
                        right_t,
                        accum,
                        transpose_B=True,
                        clear_accum=(g == 0 and j == begin),
                    )
                    if correct_dk:
                        # BF16 rounds dS before the Q contraction. Recover the low
                        # term in FP32 dK when multiple query heads contribute.
                        T.dual_copy(ds_lo, ds_l1)
                        T.gemm(ds_l1, right_t, accum, transpose_B=True, clear_accum=False)
                    if kv_owner:
                        T.dual_copy(prob, p_l1)
                        T.copy(do[b, other : other + tile, h, :], right_t, transpose=True)
                        T.gemm(
                            p_l1,
                            right_t,
                            accum_v,
                            transpose_B=True,
                            clear_accum=(g == 0 and j == begin),
                        )
            T.copy(accum, grad[b, own : own + tile, owner, :])
            if kv_owner:
                T.copy(accum_v, grad_v[b, own : own + tile, owner, :])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7] if kv_owner else [6])


def _resident_gradient(batch, length, heads, kv_heads, dim, dtype, scale, kv_owner):
    tile = 64
    block = 128
    dp = dim
    sp = length
    tiles = length // tile
    owned = length // block
    rows = block // 2
    owners = kv_heads if kv_owner else heads
    group = heads // kv_heads
    correct_dk = kv_owner and dtype == "bfloat16" and group > 1
    vector_softmax = True
    causal = True

    @T.prim_func
    def main(
        q: T.Tensor((batch, sp, heads, dp), dtype),
        k: T.Tensor((batch, sp, kv_heads, dp), dtype),
        v: T.Tensor((batch, sp, kv_heads, dp), dtype),
        do: T.Tensor((batch, sp, heads, dp), dtype),
        log2: T.Tensor((batch, heads, sp), "float32"),
        delta: T.Tensor((batch, heads, sp), "float32"),
        grad: T.Tensor((batch, sp, owners, dp), dtype),
        grad_v: T.Tensor((batch, sp, kv_heads, dp), dtype) if kv_owner else None,
    ):
        with T.MixedKernel(batch * owners * owned) as (bx, sub):
            b = bx // (owners * owned)
            owner = bx // owned % owners
            own_tile = bx % owned
            own = own_tile * block
            left_qk = T.alloc_l1((block, dp), dtype)
            right_qk = T.alloc_l1((tile, dp), dtype)
            left_dp = T.alloc_l1((block, dp), dtype)
            right_dp = T.alloc_l1((tile, dp), dtype)
            ds_l1 = T.alloc_l1((block, tile), dtype)
            p_l1 = T.alloc_l1((block, tile), dtype)
            fixed_a = T.alloc_l0a((block, tile), dtype)
            a0 = T.alloc_l0a((block, tile), dtype)
            a1 = T.alloc_l0a((block, tile), dtype)
            b0 = T.alloc_l0b((tile, tile), dtype)
            b1 = T.alloc_l0b((tile, tile), dtype)
            da = T.alloc_l0a((block, tile), dtype)
            qt = T.alloc_l0b((dp, tile), dtype)
            if kv_owner:
                dt = T.alloc_l0b((dp, tile), dtype)
            score = T.alloc_l0c((block, tile), "float32")
            dprob = T.alloc_l0c((block, tile), "float32")
            accum = T.alloc_l0c((block, dp), "float32")
            accum_v = T.alloc_l0c((block, dp), "float32")
            su = T.alloc_shared((rows, tile), "float32")
            du = T.alloc_shared((rows, tile), "float32")
            prob = T.alloc_shared((rows, tile), dtype)
            deriv = T.alloc_shared((rows, tile), dtype)
            if correct_dk:
                ds_lo = T.alloc_shared((rows, tile), dtype)
            if vector_softmax:
                lu = T.alloc_shared((tile if kv_owner else block,), "float32")
                dl = T.alloc_shared((tile if kv_owner else block,), "float32")
                if not kv_owner:
                    T.copy(log2[b, owner, own : own + block], lu)
                    T.copy(delta[b, owner, own : own + block], dl)
            if kv_owner:
                T.copy(k[b, own : own + block, owner, :], left_qk)
                T.copy(v[b, own : own + block, owner, :], left_dp)
            else:
                T.copy(q[b, own : own + block, owner, :], left_qk)
                T.copy(do[b, own : own + block, owner, :], left_dp)
            begin = own // tile if kv_owner and causal else 0
            limit = (own + block) // tile if not kv_owner and causal else tiles
            T.copy(left_qk[:, :tile], fixed_a)
            T.copy(left_dp[:, tile:], da)
            # The previous tile still feeds the projection while the
            # next tile transfers into the other L1 slot.
            T.annotate_buffer_versions({right_qk: 2, right_dp: 2})
            span = limit - begin
            for j in T.Serial(
                0,
                span * (group if kv_owner else 1) + 1,
                annotations={"multi_buffer_eligible": [right_qk, right_dp]},
            ):
                other = (begin + j % span) * tile
                h = owner * group + j // span if kv_owner else owner
                kh = owner if kv_owner else owner // group
                with T.Stage(0):
                    if j < span * (group if kv_owner else 1):
                        if kv_owner:
                            T.copy(q[b, other : other + tile, h, :], right_qk)
                            T.copy(do[b, other : other + tile, h, :], right_dp)
                        else:
                            T.copy(k[b, other : other + tile, kh, :], right_qk)
                            T.copy(v[b, other : other + tile, kh, :], right_dp)
                        T.copy(right_qk[:, :tile], b0)
                        T.gemm(fixed_a, b0, score, transpose_B=True, clear_accum=True)
                        T.copy(left_qk[:, tile:], a1)
                        T.copy(right_qk[:, tile:], b1)
                        T.gemm(a1, b1, score, transpose_B=True, clear_accum=False)
                        T.dual_copy(score, su)
                        T.copy(left_dp[:, :tile], a0)
                        T.copy(right_dp[:, :tile], b0)
                        T.gemm(a0, b0, dprob, transpose_B=True, clear_accum=True)
                        T.copy(right_dp[:, tile:], b1)
                        T.gemm(da, b1, dprob, transpose_B=True, clear_accum=False)
                        T.dual_copy(dprob, du)
                    if j > 0:
                        T.dual_copy(deriv, ds_l1)
                        T.copy(ds_l1, a0)
                        T.gemm(a0, qt, accum, transpose_B=True, clear_accum=j == 1)
                        if correct_dk:
                            T.dual_copy(ds_lo, ds_l1)
                            T.copy(ds_l1, a0)
                            T.gemm(a0, qt, accum, transpose_B=True, clear_accum=False)
                        if kv_owner:
                            T.dual_copy(prob, p_l1)
                            T.copy(p_l1, a1)
                            T.gemm(a1, dt, accum_v, transpose_B=True, clear_accum=j == 1)
                    if j < span * (group if kv_owner else 1):
                        T.copy(right_qk, qt, transpose=True)
                        if kv_owner:
                            T.copy(right_dp, dt, transpose=True)
                        if kv_owner:
                            T.copy(log2[b, h, other : other + tile], lu)
                            T.copy(delta[b, h, other : other + tile], dl)
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            zero = T.simd.vdup(T.float32(0), "float32", full)
                            for rr in T.serial(rows):
                                pos = own + sub * rows + rr
                                if kv_owner:
                                    ls = T.simd.vld(lu[0])
                                    de = T.simd.vld(dl[0])
                                else:
                                    ls = T.simd.vld(lu[sub * rows + rr], dist="BRC_B32")
                                    de = T.simd.vld(dl[sub * rows + rr], dist="BRC_B32")
                                z = T.simd.vmuls(T.simd.vld(su[rr, 0]), T.float32(scale), full)
                                p = T.simd.vexpdif(
                                    z,
                                    T.simd.vmuls(ls, T.float32(0.6931471805599453), full),
                                    full,
                                )
                                valid_count = T.min(tile, length - other)
                                if causal and not kv_owner:
                                    valid_count = T.min(valid_count, pos - other + 1)
                                mask = T.simd.update_mask(
                                    T.if_then_else(pos < length, T.max(0, valid_count), 0), 32
                                )
                                p = T.simd.vsel(p, zero, mask)
                                if causal and kv_owner:
                                    excluded = T.simd.update_mask(
                                        T.max(0, T.min(tile, pos - other)), 32
                                    )
                                    p = T.simd.vsel(zero, p, excluded)
                                dscore = T.simd.vmul(
                                    p,
                                    T.simd.vsub(
                                        T.simd.vmuls(
                                            T.simd.vld(du[rr, 0]),
                                            T.float32(scale),
                                            full,
                                        ),
                                        de,
                                        full,
                                    ),
                                    full,
                                )
                                rounded = T.simd.vcvt(
                                    dscore, dtype, round="ROUND_R", sat=False, part=0
                                )
                                T.simd.vsts(deriv[rr, 0], rounded, full, dist="PK_B32")
                                if correct_dk:
                                    err = T.simd.vsub(
                                        dscore, T.simd.vcvt(rounded, "float32", part=0), full
                                    )
                                    T.simd.vsts(
                                        ds_lo[rr, 0],
                                        T.simd.vcvt(err, dtype, round="ROUND_R", sat=False, part=0),
                                        full,
                                        dist="PK_B32",
                                    )
                                if kv_owner:
                                    T.simd.vsts(
                                        prob[rr, 0],
                                        T.simd.vcvt(p, dtype, round="ROUND_R", sat=False, part=0),
                                        full,
                                        dist="PK_B32",
                                    )
            T.copy(accum, grad[b, own : own + block, owner, :])
            if kv_owner:
                T.copy(accum_v, grad_v[b, own : own + block, owner, :])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7] if kv_owner else [6])


@functools.lru_cache(maxsize=32)
def _gqa_row_stats(batch, tokens, heads, dim, scale, dtype):
    """Keep the grid bounded and rescale the LSE in the same vector kernel as the row products."""
    tile = 128
    slots = 2
    if (
        dim != 128
        or heads not in (32, 64)
        or tokens < 512
        or tokens % tile
        or batch * heads * tokens // tile % 64
    ):
        return _row_stats(batch, tokens, heads, dim, scale, dtype)
    tiles = tokens // tile

    @T.prim_func
    def main(
        o: T.Tensor((batch, tokens, heads, 128), dtype),
        dout: T.Tensor((batch, tokens, heads, 128), dtype),
        lse: T.Tensor((batch, heads, tokens), "float32"),
        delta: T.Tensor((batch, heads, tokens), "float32"),
        log2: T.Tensor((batch, heads, tokens), "float32"),
    ):
        with T.Kernel(64) as bx:
            x = T.alloc_shared((tile, 128), dtype)
            dy = T.alloc_shared((tile, 128), dtype)
            lu = T.alloc_shared((tile,), "float32")
            d = T.alloc_shared((tile,), "float32")
            out = T.alloc_shared((tile,), "float32")
            T.annotate_buffer_versions({x: slots, dy: slots, lu: slots, d: slots, out: slots})
            for it in T.Pipelined(T.ceildiv(tiles * heads * batch, 64), num_stages=slots):
                job = it * 64 + bx
                if job < tiles * heads * batch:
                    h = job % heads
                    b = job // (heads * tiles)
                    start = job // heads % tiles * tile
                    T.copy(o[b, start : start + tile, h, :], x)
                    T.copy(dout[b, start : start + tile, h, :], dy)
                    T.copy(lse[b, h, start : start + tile], lu)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        inf = T.simd.vdup(T.infinity("float32"), "float32", full)
                        for u in T.unroll(tile // 64, explicit=True):
                            raw = T.simd.vld(lu[u * 64])
                            empty = T.simd.vcmps(raw, -T.infinity("float32"), full, "eq")
                            log = T.simd.vmuls(raw, T.float32(1.4426950408889634), full)
                            T.simd.vsts(out[u * 64], T.simd.vsel(inf, log, empty), full)
                        for r in T.serial(tile):
                            acc = T.simd.alloc_local((1,), "float32")
                            acc[0] = T.simd.vdup(T.float32(0), "float32", full)
                            for v in T.unroll(2, explicit=True):
                                a = T.simd.vcvt(
                                    T.simd.vld(x[r, v * 64], dist="UNPK_B16"), "float32", part=0
                                )
                                g = T.simd.vcvt(
                                    T.simd.vld(dy[r, v * 64], dist="UNPK_B16"), "float32", part=0
                                )
                                acc[0] = T.simd.vadd(acc[0], T.simd.vmul(a, g, full), full)
                            total = T.simd.vmuls(T.simd.vcadd(acc[0], full), T.float32(scale), one)
                            T.simd.vsts(d[r], total, one, dist="ONEPT_B32")
                    T.copy(d, delta[b, h, start : start + tile])
                    T.copy(out, log2[b, h, start : start + tile])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


class AscendGQABwdPreprocess(Kernel, GQAPreprocessBwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.dtype = call.dtype
        self.stats = _gqa_row_stats(
            call.batch,
            call.max_seqlen_q,
            call.heads,
            call.dim,
            call.sm_scale if call.sm_scale is not None else call.dim**-0.5,
            self.dtype_str,
        )

    def forward(self, o, do, lse, with_dq_accum=True, launch_dependents=False):
        delta, log2 = self.stats(o.contiguous(), do.contiguous(), lse.contiguous())
        return (
            delta,
            log2,
            torch.zeros_like(o, dtype=torch.float32) if with_dq_accum else None,
        )


@functools.lru_cache(maxsize=32)
def _probability_delta(batch, length, heads, kv_heads, scale):
    """Accumulate scale * sum_j p_ij (dO_i V_j) without rounding O to BF16."""
    tile = 64
    rows = tile // 2
    blocks = (length + tile - 1) // tile
    padded = blocks * tile
    group = heads // kv_heads

    @T.prim_func
    def main(
        q: T.Tensor((batch, padded, heads, 128), "bfloat16"),
        k: T.Tensor((batch, padded, kv_heads, 128), "bfloat16"),
        v: T.Tensor((batch, padded, kv_heads, 128), "bfloat16"),
        do: T.Tensor((batch, padded, heads, 128), "bfloat16"),
        log2: T.Tensor((batch, heads, padded), "float32"),
        delta: T.Tensor((batch, heads, padded), "float32"),
    ):
        with T.MixedKernel(batch * heads * blocks) as (bx, sub):
            b = bx // (blocks * heads)
            head = bx // blocks % heads
            kv = head // group
            owner = bx % blocks
            first = owner * tile
            row_base = first + sub * rows
            ql = T.alloc_l1((tile, 128), "bfloat16")
            kl = T.alloc_l1((tile, 128), "bfloat16")
            dl = T.alloc_l1((tile, 128), "bfloat16")
            vl = T.alloc_l1((tile, 128), "bfloat16")
            qa = T.alloc_l0a((tile, 128), "bfloat16")
            da = T.alloc_l0a((tile, 128), "bfloat16")
            kb = T.alloc_l0b((tile, 128), "bfloat16")
            vb = T.alloc_l0b((tile, 128), "bfloat16")
            scores = T.alloc_l0c((tile, tile), "float32")
            dp = T.alloc_l0c((tile, tile), "float32")
            su = T.alloc_shared((rows, tile), "float32")
            du = T.alloc_shared((rows, tile), "float32")
            logs = T.alloc_shared((rows,), "float32")
            acc = T.alloc_shared((64,), "float32")
            T.copy(q[b, first : first + tile, head, :], ql)
            T.copy(do[b, first : first + tile, head, :], dl)
            T.copy(ql, qa)
            T.copy(dl, da)
            T.copy(log2[b, head, row_base : row_base + rows], logs)
            with T.SimdVF():
                T.fill(acc, T.float32(0))
            for j in T.serial(owner + 1):
                offset = j * tile
                T.copy(k[b, offset : offset + tile, kv, :], kl)
                T.copy(v[b, offset : offset + tile, kv, :], vl)
                T.copy(kl, kb)
                T.gemm(qa, kb, scores, transpose_B=True, clear_accum=True)
                T.dual_copy(scores, su)
                T.copy(vl, vb)
                T.gemm(da, vb, dp, transpose_B=True, clear_accum=True)
                T.dual_copy(dp, du)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    one = T.simd.pset(32, "PAT_VL1")
                    zero = T.simd.vdup(T.float32(0), "float32", full)
                    for r in T.serial(rows):
                        z = T.simd.vmuls(T.simd.vld(su[r, 0]), T.float32(scale), full)
                        normalizer = T.simd.vmuls(
                            T.simd.vld(logs[r], dist="BRC_B32"), T.float32(0.6931471805599453), full
                        )
                        p = T.simd.vexpdif(z, normalizer, full)
                        upto = T.min(tile, T.min(length, row_base + r + 1) - offset)
                        visible = T.simd.update_mask(T.max(0, upto), 32)
                        p = T.simd.vsel(p, zero, visible)
                        val = T.simd.vmul(p, T.simd.vld(du[r, 0]), full)
                        part = T.simd.vmuls(T.simd.vcadd(val, full), T.float32(scale), one)
                        updated = T.simd.vadd(T.simd.vld(acc[r], dist="BRC_B32"), part, one)
                        T.simd.vsts(acc[r], updated, one, dist="ONEPT_B32")
            T.copy(acc[:rows], delta[b, head, row_base : row_base + rows])

    return tilelang.compile(main, target="ascend", out_idx=[5])


class AscendGQADenseBwdKernel(Kernel, GQABwdInterface):
    devices = frozenset({"npu"})
    owns_dq_accum = True

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        self.dtype = call.dtype
        args = (
            call.batch,
            call.max_seqlen_q,
            call.heads,
            call.heads_kv,
            call.dim,
            self.dtype_str,
            call.is_causal,
            call.window_size_left,
            call.window_size_right,
            call.sm_scale if call.sm_scale is not None else call.dim**-0.5,
            call.softcap or 0.0,
        )
        # At higher logit scales the error in BF16 O is amplified by
        # the softmax derivative, especially on nearly one-hot rows.
        self.recompute = None
        if (
            self.dtype_str == "bfloat16"
            and call.dim == 128
            and call.is_causal
            and call.window_size_left == call.window_size_right == -1
            and not call.softcap
            and call.sm_scale is not None
            and abs(call.sm_scale) > call.dim**-0.5
        ):
            self.recompute = _probability_delta(
                call.batch, call.max_seqlen_q, call.heads, call.heads_kv, call.sm_scale
            )
        self.q_grad = _backward(*args, False)
        self.kv_grad = _backward(*args, True)

    def forward(self, q, k, v, do, lse, delta, dq_accum):
        # Padding is only for whole Cube fragments; masks and row statistics use true bounds.
        s, d = q.shape[1], q.shape[-1]

        def aligned(x):
            if s % 64 or d % 16:
                return F.pad(x, (0, (-d) % 16, 0, 0, 0, (-s) % 64)).contiguous()
            return x.contiguous()

        if s % 64:
            lse = F.pad(lse, (0, (-s) % 64), value=float("inf"))
            delta = F.pad(delta, (0, (-s) % 64))
        operands = tuple(aligned(x) for x in (q, k, v, do))
        if self.recompute is not None:
            delta = self.recompute(*operands, lse)
        args = (*operands, lse, delta)
        dq = self.q_grad(*args)
        dk, dv = self.kv_grad(*args)
        return tuple(x[:, :s, :, :d].contiguous() for x in (dq, dk, dv))


register_kernel_type("GQADenseBwdOp", "ascend_preprocess", AscendGQABwdPreprocess)
register_kernel_type("GQADenseBwdOp", "ascend", AscendGQADenseBwdKernel)
