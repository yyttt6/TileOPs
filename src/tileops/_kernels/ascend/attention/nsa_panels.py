"""Causal four-row sparse selection with explicit per-request KV offsets."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch.nn.functional as F
from tilelang.layout import make_ascend_compact_nz_layout


@functools.lru_cache(maxsize=32)
def _panel_attention(seq, groups, bm, slots, depth, dtype, scale, source_rows=0):
    bn, vd, width, vr = 64, 64, depth, bm // 2

    direct = source_rows > 0
    bank_shape = (source_rows + 1, groups, depth) if direct else (seq, groups, slots, depth)
    # A 16-head panel gives each vector core eight rows. Its probability
    # tile needs explicit compact NZ stores instead of the 16-row ND converter.
    p_rows = vr + 1 if direct else vr
    controls = (seq, groups, slots // bn) if direct else (seq, groups)

    @T.prim_func
    def main(
        q: T.Tensor((seq, groups, bm, depth), dtype),
        keys: T.Tensor(bank_shape, dtype),
        values: T.Tensor(bank_shape, dtype),
        selected: T.Tensor((seq, groups, slots), "int32"),
        active: T.Tensor(controls, "int32"),
        output: T.Tensor((seq, groups, bm, width), dtype),
    ):
        with T.MixedKernel(seq * groups) as (bx, sub):
            row = bx // groups
            g = bx % groups
            ql = T.alloc_l1((bm, depth), dtype)
            kl = T.alloc_l1((bn, depth), dtype)
            pl = T.alloc_l1((bm, bn), dtype)
            a = T.alloc_l0a((bm, 64), dtype)
            pa = T.alloc_l0a((bm, bn), dtype)
            bk = T.alloc_l0b((bn, 64), dtype)
            bv = T.alloc_l0b((vd, bn), dtype)
            score = T.alloc_l0c((bm, bn), "float32")
            pv = T.alloc_l0c((bm, vd), "float32")
            if direct:
                ku = T.alloc_shared((bn // 2, depth), dtype)
                vu = T.alloc_shared((bn // 2, depth), dtype)
                vl = T.alloc_l1((bn, depth), dtype)
            ids = T.alloc_shared((bn,), "int32")
            su = T.alloc_shared((vr, bn), "float32")
            pu = T.alloc_shared((p_rows, bn), dtype)
            if direct:
                T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
            partial = T.alloc_shared((vr, vd), "float32")
            acc = T.alloc_shared((vr, width), "float32")
            mx = T.alloc_shared((vr,), "float32")
            den = T.alloc_shared((vr,), "float32")
            alpha = T.alloc_shared((vr,), "float32")
            result = T.alloc_shared((vr, vd), dtype)
            T.annotate_buffer_versions({a: 2, bk: 2, bv: 2, pv: 2, partial: 2})
            T.copy(q[row, g, :, :], ql)
            with T.SimtVF(threads=128):
                for rr, j in T.Parallel(vr, width):
                    acc[rr, j] = 0
                for rr in T.Parallel(vr):
                    mx[rr] = -3.402823466e38
                    den[rr] = 0
            for block in T.serial(slots // bn):
                if active[row, g, block] != -1 if direct else active[row, g] > block * 16:
                    T.copy(selected[row, g, block * bn : (block + 1) * bn], ids)
                    if direct:
                        if active[row, g, block] >= 0:
                            first = active[row, g, block]
                            T.copy(keys[first : first + bn, g, :], kl)
                            T.copy(values[first : first + bn, g, :], vl)
                        else:
                            # The two vector cores each stage eight four-key blocks.
                            # A live fourth lane guarantees a full block. Otherwise
                            # route each missing lane to the appended zero row.
                            for fragment in T.serial(bn // 8):
                                local = fragment * 4
                                i = sub * (bn // 2) + local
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
                                        address = T.if_then_else(index >= 0, index, source_rows)
                                        T.copy(keys[address, g, :], ku[local + j, :])
                                        T.copy(values[address, g, :], vu[local + j, :])
                            T.dual_copy(ku, kl)
                            T.dual_copy(vu, vl)
                    else:
                        T.copy(keys[row, g, block * bn : (block + 1) * bn, :], kl)
                    for step in T.Pipelined(depth // 64, num_stages=2):
                        start = step * 64
                        T.copy(ql[:, start : start + 64], a)
                        T.copy(kl[:, start : start + 64], bk)
                        T.gemm(a, bk, score, transpose_B=True, clear_accum=step == 0)
                    T.dual_copy(score, su)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        valid = T.simd.vcmps(T.simd.vld(ids[0]), 0, mask, "ge")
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
                            if direct:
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
                            else:
                                T.simd.vsts(
                                    pu[rr, 0],
                                    T.simd.vcvt(p, dtype, round="ROUND_R", sat=False, part=0),
                                    mask,
                                    dist="PK_B32",
                                )
                    T.dual_copy(pu[:vr, :], pl)
                    T.copy(pl, pa)
                    if not direct:
                        T.copy(values[row, g, block * bn : (block + 1) * bn, :], kl)
                    for part in T.Pipelined(width // vd, num_stages=2):
                        col = part * vd
                        if direct:
                            T.copy(vl[:, col : col + vd], bv, transpose=True)
                        else:
                            T.copy(kl[:, col : col + vd], bv, transpose=True)
                        T.gemm(pa, bv, pv, transpose_B=True, clear_accum=True)
                        T.dual_copy(pv, partial)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            for rr in T.serial(vr):
                                prev = T.simd.vmul(
                                    T.simd.vld(acc[rr, col]),
                                    T.simd.vld(alpha[rr], dist="BRC_B32"),
                                    mask,
                                )
                                T.simd.vsts(
                                    acc[rr, col],
                                    T.simd.vadd(prev, T.simd.vld(partial[rr, 0]), mask),
                                    mask,
                                )
            for part in T.serial(width // vd):
                col = part * vd
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    one = T.simd.vdup(T.float32(1), "float32", mask)
                    for rr in T.serial(vr):
                        div = T.simd.vmax(one, T.simd.vld(den[rr], dist="BRC_B32"), mask)
                        v = T.simd.vdiv(T.simd.vld(acc[rr, col]), div, mask)
                        T.simd.vsts(
                            result[rr, 0],
                            T.simd.vcvt(v, dtype, round="ROUND_R", sat=False, part=0),
                            mask,
                            dist="PK_B32",
                        )
                T.copy(result, output[row, g, sub * vr : (sub + 1) * vr, col : col + vd])

    return tilelang.compile(main, target="ascend", out_idx=[-1])


@functools.lru_cache(maxsize=32)
def _prefill_ids(n, groups, slots, batch, sk):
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


@functools.lru_cache(maxsize=32)
def _block_ids(n, groups, slots, batch, sk, zero_row):
    padded = ((slots * 4 + 63) // 64) * 64
    workers = min(n * groups, 64)

    @T.prim_func
    def main(
        blocks: T.Tensor((n, groups, slots), "int32"),
        counts: T.Tensor((n, groups), "int32"),
        starts: T.Tensor((batch + 1,), "int32"),
        table: T.Tensor((n, 2), "int32"),
        keys: T.Tensor((batch + 1,), "int32"),
        selected: T.Tensor((n, groups, padded), "int32"),
        addresses: T.Tensor((n, groups, padded), "int32"),
    ):
        with T.Kernel(workers) as bx:
            ids = T.alloc_shared((padded,), "int32")
            dest = T.alloc_shared((padded,), "int32")
            for step in T.serial(T.ceildiv(n * groups, workers)):
                task = step * workers + bx
                if task < n * groups:
                    row = task // groups
                    group = task % groups
                    with T.SimtVF(threads=256):
                        for j in T.Parallel(padded):
                            request = table[row, 0]
                            begin = keys[request]
                            limit = (
                                keys[request + 1]
                                - begin
                                - (starts[request + 1] - starts[request])
                                + table[row, 1]
                                + 1
                            )
                            idx = T.alloc_local((1,), "int32")
                            idx[0] = -1
                            if j // 4 < slots and j // 4 < counts[row, group]:
                                block = blocks[row, group, j // 4]
                                if block >= 0 and block <= (sk - 1) // 4:
                                    slot = block * 4 + j % 4
                                    if slot < limit:
                                        idx[0] = begin + slot
                            ids[j] = idx[0]
                            dest[j] = T.if_then_else(idx[0] >= 0, idx[0], zero_row) * groups + group
                    T.copy(ids, selected[row, group, :])
                    T.copy(dest, addresses[row, group, :])

    return tilelang.compile(main, target="ascend", out_idx=[-2, -1])


def panel_forward(q, k, v, blocks, counts, offsets, tokens, key_offsets, c):
    """Read prefill K/V directly and retain the gathered layout for short queries."""
    n, h, d = q.shape
    groups = k.shape[1]
    hg = h // groups
    cu = offsets if key_offsets is None else key_offsets
    assert c.block_size == 4 and c.is_causal and groups == 2 and hg == 12 and d == 256
    direct = n == 4096 and k.size(0) == 4096
    bm = 16 if direct else 32
    packed = q.reshape(n, groups, hg, d)
    query = F.pad(packed, (0, 0, 0, bm - hg))
    dtype = str(q.dtype).split(".")[-1]
    shape = (n, groups, blocks.size(-1), offsets.numel() - 1, k.size(0))
    if direct:
        ids, descriptors = _prefill_ids(*shape)(blocks, counts, offsets, tokens, cu)
        program = _panel_attention(n, groups, bm, ids.size(2), d, dtype, c.scale, k.size(0))
        # One zero row per KV bank handles missing lanes in a partially valid block.
        keys, values = (F.pad(x, (0, 0, 0, 0, 0, 1)) for x in (k, v))
        y = program(query, keys, values, ids, descriptors)
    else:
        # The short requests have at most 64 queries but much longer KV banks.
        ids, addresses = _block_ids(*shape, 0)(blocks, counts, offsets, tokens, cu)
        invalid = ids < 0

        def gather(bank):
            panel = bank.flatten(0, 1).index_select(0, addresses.flatten())
            return panel.view(*ids.shape, d).masked_fill_(invalid[..., None], 0)

        program = _panel_attention(n, groups, bm, ids.size(2), d, dtype, c.scale)
        y = program(query, gather(k), gather(v), ids, counts)
    return y[:, :, :hg].reshape(n, h, d)
