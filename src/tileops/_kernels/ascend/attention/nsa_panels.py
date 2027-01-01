"""Causal four-row sparse selection with explicit per-request KV offsets."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F


@functools.lru_cache(maxsize=32)
def _panel_attention(seq, groups, bm, slots, depth, dtype, scale):
    bn, vd, width, vr = 64, 64, depth, bm // 2

    @T.prim_func
    def main(
        q: T.Tensor((seq, groups, bm, depth), dtype),
        keys: T.Tensor((seq, groups, slots, depth), dtype),
        values: T.Tensor((seq, groups, slots, depth), dtype),
        selected: T.Tensor((seq, groups, slots), "int32"),
        active: T.Tensor((seq, groups), "int32"),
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
            ids = T.alloc_shared((bn,), "int32")
            su = T.alloc_shared((vr, bn), "float32")
            pu = T.alloc_shared((vr, bn), dtype)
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
                if active[row, g] > block * 16:
                    T.copy(selected[row, g, block * bn : (block + 1) * bn], ids)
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
                            T.simd.vsts(
                                pu[rr, 0],
                                T.simd.vcvt(p, dtype, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                    T.dual_copy(pu, pl)
                    T.copy(pl, pa)
                    T.copy(values[row, g, block * bn : (block + 1) * bn, :], kl)
                    for part in T.Pipelined(width // vd, num_stages=2):
                        col = part * vd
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
    """Expand block slots with a right-aligned causal mask in the caller's KV space."""
    n, h, d = q.shape
    groups = k.shape[1]
    hg = h // groups
    bs = c.block_size
    cu = offsets if key_offsets is None else key_offsets
    # For prefill, append a zero row once instead of masking a full
    # K and V panel per chunk. Decode requests can have much longer KV
    # banks, so only the selected rows are materialized in that case.
    assert bs == 4 and c.is_causal and groups == 2 and hg == 12 and d == 256
    zero_row = k.size(0) if n >= 512 else 0
    ids, addresses = _block_ids(
        n, groups, blocks.size(-1), offsets.numel() - 1, k.size(0), zero_row
    )(blocks, counts, offsets, tokens, cu)
    if zero_row:
        k, v = (F.pad(x, (0, 0, 0, 0, 0, 1)) for x in (k, v))
    bm = 32
    packed = q.reshape(n, groups, hg, d)
    query = F.pad(packed, (0, 0, 0, bm - hg))

    def gather(bank, idx, shape, invalid):
        panel = bank.flatten(0, 1).index_select(0, idx).view(*shape, d)
        return panel if invalid is None else panel.masked_fill_(invalid[..., None], 0)

    result = []
    for first in range(0, n, 256):
        sub = ids[first : first + 256]
        invalid = (sub < 0) if not zero_row else None
        active = counts[first : first + 256]
        idx = addresses[first : first + 256].flatten()
        program = _panel_attention(
            sub.size(0), groups, bm, sub.size(2), d, str(q.dtype).split(".")[-1], c.scale
        )
        y = program(
            query[first : first + 256],
            gather(k, idx, sub.shape, invalid),
            gather(v, idx, sub.shape, invalid),
            sub,
            active,
        )
        result.append(y[:, :, :hg].reshape(sub.size(0), h, d))
    return torch.cat(result) if len(result) > 1 else result[0]
