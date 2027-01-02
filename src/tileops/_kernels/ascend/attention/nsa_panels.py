"""Causal four-row sparse selection with explicit per-request KV offsets."""

import functools

import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout

from tileops._kernels.ascend.attention.nsa_common import vector_aligned


@functools.lru_cache(maxsize=32)
def _panel_attention(seq, groups, bm, slots, depth, dtype, scale, source_rows, splits, heads):
    bn, vd, width, vr = 64, 64, depth, bm // 2

    panels = slots // bn // splits
    assert slots % (bn * splits) == 0
    output_shape = (
        (seq, groups, splits, bm + 1, width) if splits > 1 else (seq, groups, heads, width)
    )
    output_dtype = "float32" if splits > 1 else dtype
    bank_shape = (source_rows, groups, depth)
    # A 16-head panel gives each vector core eight rows. Its probability
    # tile needs explicit compact NZ stores instead of the 16-row ND converter.
    p_rows = vr + 1
    controls = (seq, groups, slots // bn)

    @T.prim_func
    def main(
        q: T.Tensor((seq, groups, heads, depth), dtype),
        keys: T.Tensor(bank_shape, dtype),
        values: T.Tensor(bank_shape, dtype),
        selected: T.Tensor((seq, groups, slots), "int32"),
        active: T.Tensor(controls, "int32"),
        output: T.Tensor(output_shape, output_dtype),
    ):
        with T.MixedKernel(seq * groups * splits) as (bx, sub):
            row = bx // (groups * splits)
            g = bx // splits % groups
            split = bx % splits
            ql = T.alloc_l1((bm, depth), dtype)
            kl = T.alloc_l1((bn, depth), dtype)
            pl = T.alloc_l1((bm, bn), dtype)
            a = T.alloc_l0a((bm, depth), dtype)
            pa = T.alloc_l0a((bm, bn), dtype)
            bk = T.alloc_l0b((bn, depth), dtype)
            bv = T.alloc_l0b((width, bn), dtype)
            score = T.alloc_l0c((bm, bn), "float32")
            pv = T.alloc_l0c((bm, width), "float32")
            ku = T.alloc_shared((bn // 2, depth), dtype)
            vu = T.alloc_shared((bn // 2, depth), dtype)
            vl = T.alloc_l1((bn, depth), dtype)
            ids = T.alloc_shared((panels * bn,), "int32")
            su = T.alloc_shared((vr, bn), "float32")
            pu = T.alloc_shared((p_rows, bn), dtype)
            T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
            partial = T.alloc_shared((vr, width), "float32")
            acc = T.alloc_shared((vr, width), "float32")
            mx = T.alloc_shared((vr,), "float32")
            den = T.alloc_shared((vr,), "float32")
            alpha = T.alloc_shared((vr,), "float32")
            result = T.alloc_shared((vr, width), dtype)
            T.annotate_buffer_versions(
                {a: 1, bk: 1, bv: 1, pv: 1, partial: 1, acc: 1, mx: 1, den: 1, ql: 1}
            )
            # Gather offsets for this split once, including the masks used by softmax.
            T.copy(selected[row, g, split * panels * bn : (split + 1) * panels * bn], ids)
            T.copy(q[row, g, :, :], ql)
            # All 256 query channels fit in L0A and are reused across panels.
            T.copy(ql, a)
            with T.SimtVF(threads=128):
                for rr, j in T.Parallel(vr, width):
                    acc[rr, j] = 0
                for rr in T.Parallel(vr):
                    mx[rr] = -3.402823466e38
                    den[rr] = 0
            for step_id in T.Pipelined(panels, num_stages=2):
                block = split * panels + step_id
                first = T.alloc_var("int32", init=active[row, g, block])
                if first != -1:
                    if first >= 0:
                        T.copy(keys[first : first + bn, g, :], kl)
                        T.copy(values[first : first + bn, g, :], vl)
                    else:
                        # The two vector cores each stage eight four-key blocks.
                        # A live fourth lane guarantees a full block. A partial
                        # block needs a separate bounds check for each key.
                        for fragment in T.serial(bn // 8):
                            local = fragment * 4
                            i = step_id * bn + sub * (bn // 2) + local
                            if ids[i + 3] >= 0:
                                start_row = ids[i]
                                T.copy(
                                    keys[start_row : start_row + 4, g, :],
                                    ku[local : local + 4, :],
                                )
                                T.copy(
                                    values[start_row : start_row + 4, g, :],
                                    vu[local : local + 4, :],
                                )
                            else:
                                for j in T.unroll(4):
                                    index = ids[i + j]
                                    if index >= 0:
                                        T.copy(keys[index, g, :], ku[local + j, :])
                                        T.copy(values[index, g, :], vu[local + j, :])
                                    else:
                                        # Zero invalid keys and values before the matrix products.
                                        with T.SimdVF():
                                            zero = T.reinterpret(
                                                T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128"
                                            )
                                            mask = T.simd.pset(16)
                                            for part in T.unroll(depth // 128):
                                                T.simd.vsts(
                                                    ku[local + j, part * 128],
                                                    zero,
                                                    mask,
                                                    dist="NORM_B16",
                                                    extent=128,
                                                )
                                                T.simd.vsts(
                                                    vu[local + j, part * 128],
                                                    zero,
                                                    mask,
                                                    dist="NORM_B16",
                                                    extent=128,
                                                )
                        T.dual_copy(ku, kl)
                        T.dual_copy(vu, vl)
                    T.copy(kl, bk)
                    T.gemm(a, bk, score, transpose_B=True, clear_accum=True)
                    T.dual_copy(score, su)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        valid = T.simd.vcmps(T.simd.vld(ids[step_id * bn]), 0, mask, "ge")
                        neg = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                        for rr in T.serial(vr):
                            z = T.simd.vsel(
                                T.simd.vmuls(T.simd.vld(su[rr, 0]), T.float32(scale), mask),
                                neg,
                                valid,
                            )
                            old = T.simd.vld(mx[rr], dist="BRC_B32")
                            next_peak = T.simd.vmax(
                                old, T.simd.vdupv(T.simd.vcmax(z, mask), mask), mask
                            )
                            factor = T.simd.vexpdif(old, next_peak, mask)
                            p = T.simd.vexpdif(z, next_peak, mask)
                            d = T.simd.vadd(
                                T.simd.vmul(T.simd.vld(den[rr], dist="BRC_B32"), factor, mask),
                                T.simd.vdupv(T.simd.vcadd(p, mask), mask),
                                mask,
                            )
                            T.simd.vsts(mx[rr], next_peak, one, dist="ONEPT_B32")
                            T.simd.vsts(den[rr], d, one, dist="ONEPT_B32")
                            T.simd.vsts(alpha[rr], factor, one, dist="ONEPT_B32")
                            lanes = T.simd.pset(32, "PAT_VL16")
                            for piece in T.unroll(4):
                                order = T.simd.vand(
                                    T.reinterpret(T.simd.vci(piece * 16, "int32"), "uint32x64"),
                                    T.simd.vdup(T.uint32(63), "uint32", mask),
                                    mask,
                                )
                                rotated = T.simd.vselr(p, order)
                                T.simd.vsts(
                                    pu[rr, piece * 16],
                                    T.simd.vcvt(
                                        rotated, dtype, mask, round="ROUND_R", sat=False, part=0
                                    ),
                                    lanes,
                                    dist="PK_B32",
                                    extent=16,
                                )
                    T.dual_copy(pu[:vr, :], pl)
                    T.copy(pl, pa)
                    T.copy(vl, bv, transpose=True)
                    T.gemm(pa, bv, pv, transpose_B=True, clear_accum=True)
                    T.dual_copy(pv, partial)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for rr in T.serial(vr):
                            weight = T.simd.vld(alpha[rr], dist="BRC_B32")
                            for part in T.unroll(width // vd):
                                col = part * vd
                                updated = T.simd.alloc_var("float32")
                                updated = T.simd.vld(acc[rr, col])
                                T.simd.vmadd(updated, weight, T.simd.vld(partial[rr, col]), mask)
                                T.simd.vsts(acc[rr, col], updated, mask)
            if splits > 1:
                # Each split keeps its unnormalized FP32 numerator. The extra row
                # holds one maximum and denominator per head for the final reduction.
                T.copy(acc, output[row, g, split, sub * vr : (sub + 1) * vr, :])
                T.copy(mx, output[row, g, split, bm, sub * vr : (sub + 1) * vr])
                T.copy(den, output[row, g, split, bm, bm + sub * vr : bm + (sub + 1) * vr])
            else:
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    one = T.simd.vdup(T.float32(1), "float32", mask)
                    for rr in T.serial(vr):
                        div = T.simd.vmax(one, T.simd.vld(den[rr], dist="BRC_B32"), mask)
                        inv = T.simd.vdiv(one, div, mask, precision="exact")
                        for part in T.serial(width // vd):
                            col = part * vd
                            v = T.simd.vmul(T.simd.vld(acc[rr, col]), inv, mask)
                            T.simd.vsts(
                                result[rr, col],
                                T.simd.vcvt(v, dtype, mask, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                                extent=vd,
                            )
                # The vector cores own eight and four live rows respectively.
                live = T.min(vr, heads - sub * vr)
                T.copy(result[:live, :], output[row, g, sub * vr : sub * vr + live, :])

    return tilelang.compile(main, target="ascend", out_idx=[-1])


@functools.lru_cache(maxsize=32)
def _panel_ids(n, groups, slots, batch, sk):
    """Return row IDs and one descriptor per 64 keys.

    -1 means empty, -2 means scattered, otherwise the descriptor is the
    first row of a fully consecutive panel. Never assume sorted input.
    """
    padded = ((slots * 4 + 63) // 64) * 64
    workers = min(n * groups, 64)
    meta = padded // 64

    @T.prim_func
    def main(
        blocks: T.Tensor((n, groups, slots), "int32"),
        counts: T.Tensor((n, groups), "int32"),
        starts: T.Tensor((batch + 1,), "int32"),
        table: T.Tensor((n, 2), "int32"),
        keys: T.Tensor((batch + 1,), "int32"),
        selected: T.Tensor((n, groups, padded), "int32"),
        descriptors: T.Tensor((n, groups, meta), "int32"),
    ):
        with T.Kernel(workers) as bx:
            ids = T.alloc_shared((padded,), "int32")
            packed = T.alloc_shared((padded // 4,), "int32")
            dest = T.alloc_shared(((meta + 7) // 8 * 8,), "int32")
            for step in T.serial(T.ceildiv(n * groups, workers)):
                task = step * workers + bx
                if task < n * groups:
                    row = task // groups
                    group = task % groups
                    request = table[row, 0]
                    origin = keys[request]
                    size = keys[request + 1] - origin
                    visible = size - (starts[request + 1] - starts[request]) + table[row, 1] + 1
                    count = T.max(0, T.min(counts[row, group], slots))
                    T.copy(blocks[row, group, :], packed[:slots])
                    with T.SimdVF():
                        full = T.simd.pset(32, "PAT_ALL")
                        one = T.simd.pset(32, "PAT_VL1")
                        lane = T.simd.vci(0, "int32")
                        sparse = T.simd.vdup(T.int32(-2), "int32", full)
                        dead = T.simd.vdup(T.int32(-1), "int32", full)
                        pick = T.simd.vshrs(lane, T.int32(2), full)
                        last = T.simd.vdup(T.int32(slots - 1), "int32", full)
                        zero = T.simd.vdup(T.int32(0), "int32", full)
                        inner = T.simd.vand(lane, T.simd.vdup(T.int32(3), "int32", full), full)
                        for b in T.serial(padded // 64):
                            # The final panel has fewer than 16 block IDs.
                            pos = T.simd.vadds(pick, b * 16, full)
                            rank = T.reinterpret(T.simd.vmin(pos, last, full), "uint32x64")
                            block_id = T.simd.vgather2(packed[0], rank, full)
                            keep = T.simd.vcmps(pick, count - b * 16, full, "lt")
                            keep_nonneg = T.simd.vcmps(block_id, 0, keep, "ge")
                            keep_in_bank = T.simd.vcmps(block_id, (sk - 1) // 4, keep_nonneg, "le")
                            safe = T.simd.vsel(block_id, zero, keep_in_bank)
                            relative = T.simd.vadd(
                                T.simd.vshls(safe, T.int32(2), full), inner, full
                            )
                            keep_visible = T.simd.vcmps(relative, visible, keep_in_bank, "lt")
                            src = T.simd.vsel(
                                T.simd.vadds(relative, origin, full), dead, keep_visible
                            )
                            T.simd.vsts(ids[b * 64], src, full, "NORM_B32")
                            high = T.simd.vcmax(src, full)
                            # Constant row_id - lane certifies all 64 positions.
                            delta = T.simd.vsub(src, lane, full)
                            span = T.simd.vsub(
                                T.simd.vcmax(delta, full), T.simd.vcmin(delta, full), one
                            )
                            candidate = T.simd.vsel(src, sparse, T.simd.vcmps(span, 0, one, "eq"))
                            label = T.simd.vsel(high, candidate, T.simd.vcmps(high, 0, one, "lt"))
                            T.simd.vsts(dest[b], label, one, "ONEPT_B32")
                    T.copy(ids, selected[row, group, :])
                    T.copy(dest[:meta], descriptors[row, group, :])

    return tilelang.compile(main, target="ascend", out_idx=[-2, -1])


@functools.lru_cache(maxsize=8)
def _combine_panels(groups, heads, padded, splits, depth, dtype):
    """Combine groups of 64-key panels before rounding the single-query output."""

    @T.prim_func
    def main(
        data: T.Tensor((1, groups, splits, padded + 1, depth), "float32"),
        output: T.Tensor((1, groups, heads, depth), dtype),
    ):
        with T.Kernel(groups * heads) as task:
            g = task // heads
            h = task % heads
            partial = T.alloc_shared((splits, depth), "float32")
            stats = T.alloc_shared((splits, 2 * padded), "float32")
            out = T.alloc_shared((depth,), dtype)
            T.copy(data[0, g, :, h, :], partial)
            T.copy(data[0, g, :, padded, : 2 * padded], stats)
            with T.SimdVF():
                mask = T.simd.pset(32, "PAT_ALL")
                zero = T.simd.vdup(T.float32(0), "float32", mask)
                one = T.simd.vdup(T.float32(1), "float32", mask)
                high = T.simd.alloc_var("float32")
                high = T.simd.vdup(T.float32(-3.402823466e38), "float32", mask)
                for j in T.serial(splits):
                    high = T.simd.vmax(high, T.simd.vld(stats[j, h], dist="BRC_B32"), mask)
                for part in T.serial(depth // 64):
                    total = T.simd.alloc_var("float32")
                    value = T.simd.alloc_var("float32")
                    total = zero
                    value = zero
                    for j in T.serial(splits):
                        weight = T.simd.vexpdif(T.simd.vld(stats[j, h], dist="BRC_B32"), high, mask)
                        den = T.simd.vld(stats[j, padded + h], dist="BRC_B32")
                        total = T.simd.vadd(total, T.simd.vmul(weight, den, mask), mask)
                        v = T.simd.vld(partial[j, part * 64])
                        value = T.simd.vadd(value, T.simd.vmul(weight, v, mask), mask)
                    result = T.simd.vdiv(value, T.simd.vmax(one, total, mask), mask)
                    T.simd.vsts(
                        out[part * 64],
                        T.simd.vcvt(result, dtype, mask, round="ROUND_R", sat=False, part=0),
                        mask,
                        dist="PK_B32",
                        extent=64,
                    )
            T.copy(out, output[0, g, h, :])

    return tilelang.compile(main, target="ascend", out_idx=[-1])


def panel_forward(q, k, v, blocks, counts, offsets, tokens, key_offsets, c):
    """Stream selected four-key blocks from the original K/V banks."""
    n, h, d = q.shape
    groups = k.shape[1]
    hg = h // groups
    cu = offsets if key_offsets is None else key_offsets
    assert c.block_size == 4 and c.is_causal and groups == 2 and hg == 12 and d == 256
    bm = 16
    query = vector_aligned(q.contiguous()).view(n, groups, hg, d)
    dtype = str(q.dtype).split(".")[-1]
    shape = (n, groups, blocks.size(-1), offsets.numel() - 1, k.size(0))
    ids, descriptors = _panel_ids(*shape)(blocks, counts, offsets, tokens, cu)
    # For a single query there are only two head groups. The 33 panels
    # divide evenly into eleven independent partial results per group.
    splits = 11 if n == 1 else 1
    program = _panel_attention(n, groups, bm, ids.size(2), d, dtype, c.scale, k.size(0), splits, hg)
    k, v = (vector_aligned(x.contiguous()) for x in (k, v))
    y = program(query, k, v, ids, descriptors)
    if splits > 1:
        return _combine_panels(groups, hg, bm, splits, d, dtype)(y).reshape(n, h, d)
    return y.reshape(n, h, d)
