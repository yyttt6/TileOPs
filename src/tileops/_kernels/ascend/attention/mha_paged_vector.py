"""Split-KV paged attention on Ascend 950 DT vector cores.

The serving and OPT decode cases use Q length 1, D=64/128 and 128/256-token
pages. Speculative decoding uses four right-aligned causal queries. In the
large OPT case (B=16, H=32, D=64, 2048 live keys each), four adjacent heads
turn each strided 128-byte K/V row into a 512-byte transfer. The host supplies
the available vector core count. Keep single-head tiles when grouping would
leave cores idle, exceed the double-buffer budget or cross head boundaries.

The one-query workload streams the cache at roughly one useful FLOP per byte.
Page lookups, strided reads, FP32 partials and a second launch for the merge
also cost time, particularly on short sequences. The page table and lengths
are consumed on device on each call, including when their storage is reused.
"""

import functools
import math

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


@functools.lru_cache(maxsize=64)
def paged_programs(call, cores):
    b, qlen, heads, dim = call.batch, call.max_seqlen_q, call.heads, call.dim
    page, width, pool = call.page_size, call.max_pages_per_req, call.seqlen_kv
    dtype = str(call.dtype).removeprefix("torch.")
    tile = math.gcd(page, 64)
    splits = width * page // tile
    rows = b * qlen * heads
    group = 4 if dim == 64 and (qlen == 4 or heads % 4 == 0) and rows * splits >= 4 * cores else 1
    # Four speculative rows of a request share one head of a page. Interleave the
    # queries in the VF so each unpacked K/V vector serves all four dot products.
    share_kv = group == 4 and qlen == 4
    head_group = 1 if share_kv else group
    tasks = rows * splits // group
    blocks = min(cores, tasks)
    chunks = dim // 64
    stride = dim + 8
    scale = dim**-0.5
    empty_max = -3.402823466e38

    @T.prim_func
    def paged_partials(
        Q: T.Tensor((b, qlen, heads, dim), dtype),
        K: T.Tensor((pool, heads, dim), dtype),
        V: T.Tensor((pool, heads, dim), dtype),
        Length: T.Tensor((b,), "int32"),
        Table: T.Tensor((b, width), "int32"),
        Part: T.Tensor((rows, splits, stride), "float32"),
    ):
        with T.Kernel(blocks) as block:
            kbuf = T.alloc_shared((tile, head_group, dim), dtype)
            vbuf = T.alloc_shared((tile, head_group, dim), dtype)
            query = T.alloc_shared((group, dim), dtype)
            scores = T.alloc_shared((group, 64), "float32")
            partial = T.alloc_shared((group, stride), "float32")
            for wave in T.Pipelined((tasks + blocks - 1 - block) // blocks, num_stages=2):
                task = block + wave * blocks
                split, row = task % splits, (task // splits) * group
                # Grouped queries store partials in BHSD order, grouped heads in BSHD.
                batch = row // (heads * qlen)
                head = row // qlen % heads if share_kv else row % heads
                seq = row // heads % qlen
                live = Length[batch]
                end = live - qlen + seq + 1 if call.is_causal and not share_kv else live
                start = split * tile
                count = T.max(0, T.min(tile, end - start))
                # An inactive split reads a safe page and emits zero mass.
                page_id = T.if_then_else(count > 0, Table[batch, start // page], 0)
                phys = page_id * page + start % page
                # Schedule all three loads together so both K and V double-buffer.
                with T.Task():
                    T.copy(K[phys : phys + tile, head : head + head_group, :], kbuf)
                    T.copy(V[phys : phys + tile, head : head + head_group, :], vbuf)
                    if share_kv:
                        T.copy(Q[batch, :, head, :], query)
                    else:
                        T.copy(Q[batch, seq, head : head + group, :], query)
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    one = S.pset(32, "PAT_VL1")
                    qvec = S.alloc_local((group, chunks), "float32")
                    for g in T.unroll(group, explicit=True):
                        for c in T.unroll(chunks, explicit=True):
                            qvec[g, c] = S.vcvt(
                                S.vld(query[g, c * 64], "UNPK_B16"), "float32", full
                            )
                    for key in range(tile):
                        kval = S.alloc_local((head_group, chunks), "float32")
                        for h in T.unroll(head_group, explicit=True):
                            for c in T.unroll(chunks, explicit=True):
                                kval[h, c] = S.vcvt(
                                    S.vld(kbuf[key, h, c * 64], "UNPK_B16"), "float32", full
                                )
                        for g in T.unroll(group, explicit=True):
                            dot = S.alloc_local((1,), "float32")
                            dot[0] = S.vmul(qvec[g, 0], kval[g % head_group, 0], full)
                            if dim == 128:
                                S.vmula(dot[0], qvec[g, 1], kval[g % head_group, 1], full)
                            S.vsts(scores[g, key], S.vcadd(dot[0], full), one, "ONEPT_B32")
                    S.mem_bar("VST_VLD")
                    for g in T.unroll(group, explicit=True):
                        visible = (
                            T.min(count, end - start - qlen + g + 1)
                            if share_kv and call.is_causal
                            else count
                        )
                        valid = S.vcmps(S.vci(T.int32(0), "int32"), visible, full, "lt")
                        logits = S.vmuls(S.vld(scores[g, 0]), T.float32(scale), full)
                        masked = S.vsel(
                            logits, S.vdup(T.float32(empty_max), "float32", full), valid
                        )
                        peak = S.vdupv(S.vcmax(masked, full), full)
                        weights = S.vsel(
                            S.vexpdif(masked, peak, full),
                            S.vdup(T.float32(0), "float32", full),
                            valid,
                        )
                        S.vsts(partial[g, dim], peak, one, "ONEPT_B32")
                        S.vsts(partial[g, dim + 1], S.vcadd(weights, full), one, "ONEPT_B32")
                        S.vsts(scores[g, 0], weights, full)
                    S.mem_bar("VST_VLD")
                    # Stop at count. Padding can contain NaNs even when weights are zero.
                    acc = S.alloc_local((group, chunks), "float32")
                    for g in T.unroll(group, explicit=True):
                        for c in T.unroll(chunks, explicit=True):
                            acc[g, c] = S.vdup(T.float32(0), "float32", full)
                    for key in T.serial(count):
                        value = S.alloc_local((head_group, chunks), "float32")
                        for h in T.unroll(head_group, explicit=True):
                            for c in T.unroll(chunks, explicit=True):
                                value[h, c] = S.vcvt(
                                    S.vld(vbuf[key, h, c * 64], "UNPK_B16"), "float32", full
                                )
                        for g in T.unroll(group, explicit=True):
                            w = S.vld(scores[g, key], "BRC_B32")
                            for c in T.unroll(chunks, explicit=True):
                                S.vmula(acc[g, c], value[g % head_group, c], w, full)
                    for g in T.unroll(group, explicit=True):
                        for c in T.unroll(chunks, explicit=True):
                            S.vsts(partial[g, c * 64], acc[g, c], full)
                T.copy(partial, Part[row : row + group, split, :])

    @T.prim_func
    def paged_merge(
        Part: T.Tensor((rows, splits, stride), "float32"),
        Out: T.Tensor((b, qlen, heads, dim), dtype),
    ):
        with T.Kernel(min(cores, rows)) as block:
            for row in T.serial(block, rows, min(cores, rows)):
                batch = row // (heads * qlen)
                head = row // qlen % heads if share_kv else row % heads
                seq = row % qlen if share_kv else row // heads % qlen
                # Stream from GM when one row of partials would exceed 64 KiB of UB.
                if splits * stride <= 16384:
                    buf = T.alloc_shared((splits, stride), "float32")
                    output = T.alloc_shared((dim,), dtype)
                    T.copy(Part[row, :, :], buf)
                    with T.SimdVF():
                        full = S.pset(32)
                        mx = S.alloc_local((1,), "float32")
                        mx[0] = S.vdup(T.float32(empty_max), "float32", full)
                        for i in range(splits):
                            mx[0] = S.vmax(mx[0], S.vld(buf[i, dim], "BRC_B32"), full)
                        den = S.alloc_local((1,), "float32")
                        val = S.alloc_local((chunks,), "float32")
                        den[0] = S.vdup(T.float32(0), "float32", full)
                        for c in T.unroll(chunks, explicit=True):
                            val[c] = S.vdup(T.float32(0), "float32", full)
                        for i in range(splits):
                            w = S.vexpdif(S.vld(buf[i, dim], "BRC_B32"), mx[0], full)
                            S.vmula(den[0], w, S.vld(buf[i, dim + 1], "BRC_B32"), full)
                            for c in T.unroll(chunks, explicit=True):
                                S.vmula(val[c], w, S.vld(buf[i, c * 64]), full)
                        divisor = S.vmaxs(den[0], T.float32(1e-30), full)
                        for c in T.unroll(chunks, explicit=True):
                            result = S.vcvt(S.vdiv(val[c], divisor, full), dtype, full, sat=False)
                            S.vsts(output[c * 64], result, full, "PK_B32")
                    T.copy(output, Out[batch, seq, head, :])
                else:
                    with T.SimtVF(threads=dim):
                        col = T.get_thread_binding()
                        peak = T.alloc_var("float32", init=empty_max)
                        for i in T.serial(splits):
                            peak = T.max(peak, Part[row, i, dim])
                        total = T.alloc_var("float32", init=0)
                        value = T.alloc_var("float32", init=0)
                        for i in T.serial(splits):
                            weight = T.exp(Part[row, i, dim] - peak)
                            value += weight * Part[row, i, col]
                            total += weight * Part[row, i, dim + 1]
                        Out[batch, seq, head, col] = T.cast(
                            value / T.max(total, T.float32(1e-30)), dtype
                        )

    return (
        tilelang.compile(paged_partials, target="ascend", out_idx=[5]),
        tilelang.compile(paged_merge, target="ascend", out_idx=[1]),
    )
