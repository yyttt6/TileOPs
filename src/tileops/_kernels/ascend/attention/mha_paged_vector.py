"""Split-KV paged attention on Ascend 950 DT vector cores.

The serving and OPT decode cases use Q length 1, D=64/128 and 128/256-token
pages. Speculative decoding uses four right-aligned causal queries. In the
large OPT case (B=16, H=32, D=64, 2048 live keys each), four adjacent heads
turn each strided 128-byte K/V row into a 512-byte transfer. The host supplies
the available vector core count. Keep single-head tiles when grouping would
leave cores idle, exceed the double-buffer budget or cross head boundaries.

The one-query workload streams the cache at roughly one useful FLOP per byte.
For FP16 Q1 with 128-token pages, B16/H32/D64/KV2048 uses a single
launch. Each of 64 vector cores processes two groups of four heads in one
pipeline. On 56 cores, another 32 pairs complete the last 64 heads. Online
softmax keeps FP32 state in UB. Other geometries may use a second launch to
merge independent splits. Both paths read the page table and lengths on
device on each invocation, including graph replay.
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
    # For large single-token decode, one contiguous record for four heads
    # saves three strided output writes. Keep the flat layout on smaller grids.
    packed = group == 4 and qlen == 1 and rows >= 8 * cores and splits * stride <= 8192
    part_shape = (rows // group, splits, group, stride) if packed else (rows, splits, stride)
    scale = dim**-0.5
    empty_max = -3.402823466e38

    # Two groups of four heads per core share one continuous K/V pipeline.
    # Split the remainder into pairs only when at least half a wave is full
    # (B16/H32 on 56 vector cores leaves 64 heads, or 32 pairs).
    tail_pairs = (rows - 8 * cores) // 2
    resident = (
        group == 4
        and qlen == 1
        and dim == 64
        and dtype == "float16"
        and page == 128
        and splits <= 32
        and (tail_pairs == 0 or cores <= 2 * tail_pairs <= 2 * cores)
    )

    @T.macro
    def score_keys(query, kbuf, scores, slot, lanes, kv_lanes, full, one):
        qvec = S.alloc_local((lanes, chunks), "float32")
        for g in T.unroll(lanes, explicit=True):
            for c in T.unroll(chunks, explicit=True):
                qvec[g, c] = S.vcvt(
                    S.vld(query[slot * lanes + g, c * 64], "UNPK_B16"), "float32", full
                )
        for key in range(tile):
            kval = S.alloc_local((kv_lanes, chunks), "float32")
            for h in T.unroll(kv_lanes, explicit=True):
                for c in T.unroll(chunks, explicit=True):
                    kval[h, c] = S.vcvt(S.vld(kbuf[key, h, c * 64], "UNPK_B16"), "float32", full)
            for g in T.unroll(lanes, explicit=True):
                dot = S.alloc_local((1,), "float32")
                dot[0] = S.vmul(qvec[g, 0], kval[g % kv_lanes, 0], full)
                if dim == 128:
                    S.vmula(dot[0], qvec[g, 1], kval[g % kv_lanes, 1], full)
                S.vsts(scores[g, key], S.vcadd(dot[0], full), one, "ONEPT_B32")

    @T.macro
    def weight_values(vbuf, scores, partial, slot, lanes, kv_lanes, count, end, start, full, one):
        acc = S.alloc_local((lanes, chunks), "float32")
        for g in T.unroll(lanes, explicit=True):
            visible = (
                T.min(count, end - start - qlen + g + 1) if share_kv and call.is_causal else count
            )
            valid = S.vcmps(S.vci(T.int32(0), "int32"), visible, full, "lt")
            logits = S.vmuls(S.vld(scores[g, 0]), T.float32(scale), full)
            masked = S.vsel(logits, S.vdup(T.float32(empty_max), "float32", full), valid)
            tile_peak = S.vdupv(S.vcmax(masked, full), full)
            if resident:
                # Rescale the running numerator and denominator to this tile's new maximum.
                old_peak = S.vld(partial[slot, g, dim], "BRC_B32")
                peak = S.vmax(tile_peak, old_peak, full)
                decay = S.vexpdif(old_peak, peak, full)
                old_mass = S.vld(partial[slot, g, dim + 1], "BRC_B32")
                acc[g, 0] = S.vmul(S.vld(partial[slot, g, 0]), decay, full)
            else:
                peak = tile_peak
            weights = S.vsel(
                S.vexpdif(masked, peak, full),
                S.vdup(T.float32(0), "float32", full),
                valid,
            )
            S.vsts(partial[slot, g, dim], peak, one, "ONEPT_B32")
            if resident:
                mass = S.vcadd(weights, full)
                S.vsts(
                    partial[slot, g, dim + 1],
                    S.vadd(mass, S.vmul(old_mass, decay, full), full),
                    one,
                    "ONEPT_B32",
                )
            else:
                S.vsts(partial[slot, g, dim + 1], S.vcadd(weights, full), one, "ONEPT_B32")
            S.vsts(scores[g, 0], weights, full)
        S.mem_bar("VST_VLD")
        if not resident:
            for g in T.unroll(lanes, explicit=True):
                for c in T.unroll(chunks, explicit=True):
                    acc[g, c] = S.vdup(T.float32(0), "float32", full)
        # Stop at count. Padding can contain NaNs even when weights are zero.
        for key in T.serial(count):
            value = S.alloc_local((kv_lanes, chunks), "float32")
            for h in T.unroll(kv_lanes, explicit=True):
                for c in T.unroll(chunks, explicit=True):
                    value[h, c] = S.vcvt(S.vld(vbuf[key, h, c * 64], "UNPK_B16"), "float32", full)
            for g in T.unroll(lanes, explicit=True):
                w = S.vld(scores[g, key], "BRC_B32")
                for c in T.unroll(chunks, explicit=True):
                    S.vmula(acc[g, c], value[g % kv_lanes, c], w, full)
        for g in T.unroll(lanes, explicit=True):
            for c in T.unroll(chunks, explicit=True):
                S.vsts(partial[slot, g, c * 64], acc[g, c], full)

    @T.macro
    def compute_split(
        Q,
        K,
        V,
        Table,
        query,
        kbuf,
        vbuf,
        scores,
        partial,
        slot,
        batch,
        seq,
        head,
        end,
        split,
        lanes,
        kv_lanes,
    ):
        start = split * tile
        count = T.max(0, T.min(tile, end - start))
        if start < end:
            phys = Table[batch, start // page] * page + start % page
            if resident:
                # Independent DMA tasks let QK start before the V transfer finishes.
                with T.Task():
                    T.copy(K[phys : phys + tile, head : head + kv_lanes, :], kbuf)
                with T.Task():
                    T.copy(V[phys : phys + tile, head : head + kv_lanes, :], vbuf)
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    one = S.pset(32, "PAT_VL1")
                    score_keys(query, kbuf, scores, slot, lanes, kv_lanes, full, one)
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    one = S.pset(32, "PAT_VL1")
                    weight_values(
                        vbuf, scores, partial, slot, lanes, kv_lanes, count, end, start, full, one
                    )
            else:
                with T.Task():
                    T.copy(K[phys : phys + tile, head : head + kv_lanes, :], kbuf)
                    T.copy(V[phys : phys + tile, head : head + kv_lanes, :], vbuf)
                    if share_kv:
                        T.copy(Q[batch, :, head, :], query)
                    else:
                        T.copy(Q[batch, seq, head : head + lanes, :], query)
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    one = S.pset(32, "PAT_VL1")
                    score_keys(query, kbuf, scores, slot, lanes, kv_lanes, full, one)
                    S.mem_bar("VST_VLD")
                    weight_values(
                        vbuf, scores, partial, slot, lanes, kv_lanes, count, end, start, full, one
                    )
        elif not resident:
            with T.SimdVF():
                full = S.pset(32)
                one = S.pset(32, "PAT_VL1")
                zero = S.vdup(T.float32(0), "float32", full)
                neg = S.vdup(T.float32(empty_max), "float32", full)
                for g in T.unroll(lanes, explicit=True):
                    for c in T.unroll(chunks, explicit=True):
                        S.vsts(partial[slot, g, c * 64], zero, full)
                    S.vsts(partial[slot, g, dim], neg, one, "ONEPT_B32")
                    S.vsts(partial[slot, g, dim + 1], zero, one, "ONEPT_B32")

    @T.macro
    def normalize(buf, output, merge_group):
        with T.SimdVF():
            full = S.pset(32)
            mx = S.alloc_local((merge_group,), "float32")
            den = S.alloc_local((merge_group,), "float32")
            val = S.alloc_local((merge_group, chunks), "float32")
            for g in T.unroll(merge_group, explicit=True):
                mx[g] = S.vdup(T.float32(empty_max), "float32", full)
                den[g] = S.vdup(T.float32(0), "float32", full)
                for c in T.unroll(chunks, explicit=True):
                    val[g, c] = S.vdup(T.float32(0), "float32", full)
            for i in T.serial(splits):
                for g in T.unroll(merge_group, explicit=True):
                    mx[g] = S.vmax(mx[g], S.vld(buf[i, g, dim], "BRC_B32"), full)
            for i in T.serial(splits):
                for g in T.unroll(merge_group, explicit=True):
                    w = S.vexpdif(S.vld(buf[i, g, dim], "BRC_B32"), mx[g], full)
                    S.vmula(den[g], w, S.vld(buf[i, g, dim + 1], "BRC_B32"), full)
                    for c in T.unroll(chunks, explicit=True):
                        S.vmula(val[g, c], w, S.vld(buf[i, g, c * 64]), full)
            for g in T.unroll(merge_group, explicit=True):
                divisor = S.vmaxs(den[g], T.float32(1e-30), full)
                for c in T.unroll(chunks, explicit=True):
                    result = S.vcvt(S.vdiv(val[g, c], divisor, full), dtype, full, sat=False)
                    S.vsts(output[g, c * 64], result, full, "PK_B32")

    if resident:

        @T.macro
        def process_heads(Q, K, V, Length, Table, Out, row, bundle, lanes, groups):
            head = row % heads
            batch = row // heads
            end = Length[batch]
            buf = T.alloc_shared((groups, lanes, stride), "float32")
            output = T.alloc_shared((lanes * groups, dim), dtype)
            query = T.alloc_shared((lanes * groups, dim), dtype)
            T.copy(Q[batch, 0, head : head + groups * lanes, :], query)
            with T.SimdVF():
                full = S.pset(32)
                one = S.pset(32, "PAT_VL1")
                neg = S.vdup(T.float32(empty_max), "float32", full)
                zero = S.vdup(T.float32(0), "float32", full)
                for i in T.serial(groups):
                    for g in T.unroll(lanes, explicit=True):
                        S.vsts(buf[i, g, 0], zero, full)
                        S.vsts(buf[i, g, dim], neg, one, "ONEPT_B32")
                        S.vsts(buf[i, g, dim + 1], zero, one, "ONEPT_B32")
            for step in T.Pipelined(groups * splits, num_stages=2):
                kbuf = T.alloc_shared((tile, lanes, dim), dtype)
                vbuf = T.alloc_shared((tile, lanes, dim), dtype)
                scores = T.alloc_shared((lanes, 64), "float32")
                T.annotate_buffer_versions({kbuf: 2, vbuf: 2})
                part = step // splits
                split = (step + bundle) % splits
                compute_split(
                    Q,
                    K,
                    V,
                    Table,
                    query,
                    kbuf,
                    vbuf,
                    scores,
                    buf,
                    part,
                    batch,
                    0,
                    head + lanes * part,
                    end,
                    split,
                    lanes,
                    lanes,
                )
            with T.SimdVF():
                full = S.pset(32)
                for i in T.serial(groups):
                    for g in T.unroll(lanes, explicit=True):
                        den = S.vmaxs(S.vld(buf[i, g, dim + 1], "BRC_B32"), T.float32(1e-30), full)
                        val = S.vld(buf[i, g, 0])
                        out = S.vcvt(S.vdiv(val, den, full), dtype, full, sat=False)
                        S.vsts(output[i * lanes + g, 0], out, full, "PK_B32")
            T.copy(output, Out[batch, 0, head : head + groups * lanes, :])

        @T.prim_func
        def paged_resident(
            Q: T.Tensor((b, qlen, heads, dim), dtype),
            K: T.Tensor((pool, heads, dim), dtype),
            V: T.Tensor((pool, heads, dim), dtype),
            Length: T.Tensor((b,), "int32"),
            Table: T.Tensor((b, width), "int32"),
            Out: T.Tensor((b, qlen, heads, dim), dtype),
        ):
            with T.Kernel(cores) as block:
                if heads % 8 == 0:
                    process_heads(Q, K, V, Length, Table, Out, block * 8, block, 4, 2)
                else:
                    # Never pair groups across a batch boundary.
                    for bundle in T.serial(block, 2 * cores, cores):
                        process_heads(Q, K, V, Length, Table, Out, bundle * 4, bundle, 4, 1)
                if tail_pairs > 0:  # noqa: SIM102 - specialize before emitting the device predicate
                    if block < tail_pairs:
                        process_heads(
                            Q, K, V, Length, Table, Out, 8 * cores + block * 2, block, 2, 1
                        )

        # The public launcher always invokes producer followed by merge.
        return tilelang.compile(paged_resident, target="ascend", out_idx=[5]), lambda out: out

    @T.prim_func
    def paged_partials(
        Q: T.Tensor((b, qlen, heads, dim), dtype),
        K: T.Tensor((pool, heads, dim), dtype),
        V: T.Tensor((pool, heads, dim), dtype),
        Length: T.Tensor((b,), "int32"),
        Table: T.Tensor((b, width), "int32"),
        Part: T.Tensor(part_shape, "float32"),
    ):
        with T.Kernel(blocks) as block:
            kbuf = T.alloc_shared((tile, head_group, dim), dtype)
            vbuf = T.alloc_shared((tile, head_group, dim), dtype)
            query = T.alloc_shared((group, dim), dtype)
            scores = T.alloc_shared((group, 64), "float32")
            partial = T.alloc_shared((1, group, stride), "float32")
            for wave in T.Pipelined((tasks + blocks - 1 - block) // blocks, num_stages=2):
                task = block + wave * blocks
                split, row = task % splits, (task // splits) * group
                # Rotate the splits of each row group. Otherwise a short live
                # prefix can repeatedly land on the same few vector cores.
                if rows // group >= cores:
                    split = (split + task // splits) % splits
                # Grouped queries store partials in BHSD order, grouped heads in BSHD.
                batch = row // (heads * qlen)
                head = row // qlen % heads if share_kv else row % heads
                seq = row // heads % qlen
                live = Length[batch]
                end = live - qlen + seq + 1 if call.is_causal and not share_kv else live
                compute_split(
                    Q,
                    K,
                    V,
                    Table,
                    query,
                    kbuf,
                    vbuf,
                    scores,
                    partial,
                    0,
                    batch,
                    seq,
                    head,
                    end,
                    split,
                    group,
                    head_group,
                )
                if packed:
                    T.copy(partial[0, :, :], Part[row // group, split, :, :])
                else:
                    T.copy(partial[0, :, :], Part[row : row + group, split, :])

    merge_blocks = min(cores, rows)
    # Overlap reads of the next row with normalization of the current one.
    # Keep both buffers within the single-row 64 KiB staging budget.
    pipeline_merge = rows >= 4 * merge_blocks and splits * stride <= 8192

    @T.prim_func
    def paged_merge(
        Part: T.Tensor(part_shape, "float32"),
        Out: T.Tensor((b, qlen, heads, dim), dtype),
    ):
        with T.Kernel(merge_blocks) as block:
            waves = (rows + merge_blocks - 1 - block) // merge_blocks
            for wave in T.Pipelined(waves, num_stages=2) if pipeline_merge else T.serial(waves):
                row = block + wave * merge_blocks
                batch = row // (heads * qlen)
                head = row // qlen % heads if share_kv else row % heads
                seq = row % qlen if share_kv else row // heads % qlen
                # Stream from GM when one row of partials would exceed 64 KiB of UB.
                if splits * stride <= 16384:
                    buf = T.alloc_shared((splits, 1, stride), "float32")
                    output = T.alloc_shared((1, dim), dtype)
                    if packed:
                        T.copy(Part[row // group, :, row % group, :], buf[:, 0, :])
                    else:
                        T.copy(Part[row, :, :], buf[:, 0, :])
                    normalize(buf, output, 1)
                    T.copy(output[0, :], Out[batch, seq, head, :])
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

    # For one or two waves of single-head FP16 tiles, the short serial
    # producer avoids pipeline setup. Both producers use the same FP32 merge.
    short = group == 1 and dtype == "float16" and tile == 64 and tasks <= 2 * cores
    partials = _short_partials(call, cores, splits, rows) if short else paged_partials
    return (
        tilelang.compile(partials, target="ascend", out_idx=[5]),
        tilelang.compile(paged_merge, target="ascend", out_idx=[1]),
    )


def _short_partials(call, cores, splits, rows):
    """Produce one FP32 numerator, maximum and mass for each 64-key tile."""
    b, qlen, heads, dim = call.batch, call.max_seqlen_q, call.heads, call.dim
    page, width, pool = call.page_size, call.max_pages_per_req, call.seqlen_kv
    tile, dtype = 64, "float16"
    tasks = rows * splits
    blocks = min(tasks, cores)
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
            kbuf = T.alloc_shared((tile, dim), dtype)
            vbuf = T.alloc_shared((tile, dim), dtype)
            query = T.alloc_shared((dim,), dtype)
            scores = T.alloc_shared((tile,), "float32")
            result = T.alloc_shared((stride,), "float32")
            for wave in T.serial((tasks + blocks - 1 - block) // blocks):
                task = block + wave * blocks
                split, row = task % splits, task // splits
                head, seq, batch = row % heads, row // heads % qlen, row // (heads * qlen)
                live = Length[batch]
                end = live - qlen + seq + 1 if call.is_causal else live
                start = split * tile
                if start < end:
                    phys = Table[batch, start // page] * page + start % page
                    T.copy(K[phys : phys + tile, head, :], kbuf)
                    T.copy(V[phys : phys + tile, head, :], vbuf)
                    T.copy(Q[batch, seq, head, :], query)
                    valid = T.min(tile, end - start)
                    with T.SimdVF():
                        full = S.pset(32)
                        one = S.pset(32, "PAT_VL1")
                        q0 = S.vcvt(S.vld(query[0], dist="UNPK_B16"), "float32", full, part=0)
                        if dim == 128:
                            q1 = S.vcvt(S.vld(query[64], dist="UNPK_B16"), "float32", full, part=0)
                        for key in T.serial(tile):
                            k0 = S.vcvt(
                                S.vld(kbuf[key, 0], dist="UNPK_B16"), "float32", full, part=0
                            )
                            dot = S.alloc_var("float32")
                            dot = S.vmul(q0, k0, full)
                            if dim == 128:
                                k1 = S.vcvt(
                                    S.vld(kbuf[key, 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                dot = S.vadd(dot, S.vmul(q1, k1, full), full)
                            acc = S.vcadd(dot, full)
                            S.vsts(scores[key], acc, one, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        full = S.pset(32)
                        one = S.pset(32, "PAT_VL1")
                        live_mask = S.update_mask(valid, 32)
                        x = S.vmuls(S.vld(scores[0]), T.float32(scale), full)
                        neg = S.vdup(-T.infinity("float32"), "float32", full)
                        masked = S.vsel(x, neg, live_mask)
                        peak = S.vdupv(S.vcmax(masked, full), full)
                        weights = S.vexpdif(masked, peak, full)
                        den = S.vcadd(weights, full)
                        S.vsts(scores[0], weights, full)
                        S.vsts(result[dim], peak, one, dist="ONEPT_B32", extent=1)
                        S.vsts(result[dim + 1], den, one, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        full = S.pset(32)
                        for seg in T.unroll(dim // 64, explicit=True):
                            total = S.alloc_var("float32")
                            total = S.vdup(T.float32(0), "float32", full)
                            # Never multiply masked V rows, which may contain NaNs.
                            for key in T.serial(valid):
                                factor = S.vld(scores[key], dist="BRC_B32")
                                vec = S.vld(vbuf[key, seg * 64], dist="UNPK_B16")
                                values = S.vcvt(vec, "float32", full, part=0)
                                total = S.vadd(total, S.vmul(values, factor, full), full)
                            S.vsts(result[seg * 64], total, full)
                else:
                    with T.SimdVF():
                        full = S.pset(32)
                        one = S.pset(32, "PAT_VL1")
                        zero = S.vdup(T.float32(0), "float32", full)
                        neg = S.vdup(T.float32(empty_max), "float32", full)
                        for seg in T.unroll(dim // 64, explicit=True):
                            S.vsts(result[seg * 64], zero, full)
                        S.vsts(result[dim], neg, one, dist="ONEPT_B32", extent=1)
                        S.vsts(result[dim + 1], zero, one, dist="ONEPT_B32", extent=1)
                T.copy(result[: dim + 2], Part[row, split, : dim + 2])

    return paged_partials
