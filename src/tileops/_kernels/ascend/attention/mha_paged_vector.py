"""Split-KV paged attention on Ascend vector cores."""

import functools
import math

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=64)
def paged_programs(call, cores):
    b, qlen, heads, dim = call.batch, call.max_seqlen_q, call.heads, call.dim
    page, width, pool = call.page_size, call.max_pages_per_req, call.seqlen_kv
    dtype = str(call.dtype).removeprefix("torch.")
    tile = math.gcd(page, 64)
    splits = width * page // tile
    rows = b * qlen * heads
    tasks = rows * splits
    # A whole page fragment spans one SIMD vector. Limit the merge buffer to 64 KiB.
    full_waves = cores == 64 and tasks >= cores and tasks % cores == 0
    if (
        full_waves
        and dtype == "float16"
        and tile == 64
        and dim in (64, 128)
        and splits * (dim + 8) <= 16384
    ):
        waves = tasks // cores
        stages = 3 if waves >= 128 else 2 if qlen > 1 and waves > 4 else 1
        return _simd_programs(call, cores, splits, rows, stages)
    blocks = min(cores, tasks)
    # One warp handles four independent 8-lane dot products.
    lanes = 8
    threads = tile * lanes
    groups = 8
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
            sums = T.alloc_shared((groups, dim), "float32")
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
                    with T.SimtVF(threads=threads):
                        t = T.get_thread_binding()
                        key, lane = t // lanes, t % lanes
                        dot = T.alloc_var("float32", init=0)
                        for j in T.unroll(dim // lanes):
                            col = j * lanes + lane
                            dot += T.cast(query[col], "float32") * T.cast(kbuf[key, col], "float32")
                        for level in T.unroll(3):
                            dot += T.call_pure_extern(  # lint: extern-target allow: Ascend SIMT lane reduction.
                                "float32", "asc_shfl_xor", dot, 1 << level
                            )
                        if lane == 0:
                            scores[key] = T.if_then_else(
                                start + key < end, dot * scale, T.float32(empty_max)
                            )
                    with T.SimtVF(threads=32):
                        lane = T.get_thread_binding()
                        mx = T.alloc_var("float32", init=empty_max)
                        for j in T.unroll((tile + 31) // 32):
                            if lane + j * 32 < tile:
                                mx = T.max(mx, scores[lane + j * 32])
                        mx = T.warp_reduce_max(mx)
                        den = T.alloc_var("float32", init=0)
                        for j in T.unroll((tile + 31) // 32):
                            if lane + j * 32 < tile:
                                w = T.exp(scores[lane + j * 32] - mx)
                                scores[lane + j * 32] = w
                                den += w
                        den = T.warp_reduce_sum(den)
                        if lane == 0:
                            Part[row, split, dim] = mx
                            Part[row, split, dim + 1] = den
                    with T.SimtVF(threads=groups * dim):
                        t = T.get_thread_binding()
                        group, col = t // dim, t % dim
                        val = T.alloc_var("float32", init=0)
                        for j in T.unroll(tile // groups):
                            key = group + j * groups
                            if start + key < end:
                                val += scores[key] * T.cast(vbuf[key, col], "float32")
                        sums[group, col] = val
                    with T.SimtVF(threads=dim):
                        col = T.get_thread_binding()
                        val = T.alloc_var("float32", init=0)
                        for group in T.unroll(groups):
                            val += sums[group, col]
                        Part[row, split, col] = val
                else:
                    with T.SimtVF(threads=dim):
                        col = T.get_thread_binding()
                        Part[row, split, col] = T.float32(0)
                        if col == 0:
                            Part[row, split, dim] = T.float32(empty_max)
                            Part[row, split, dim + 1] = T.float32(0)

    @T.macro
    def normalize(parts, output, row, src):
        with T.SimtVF(threads=dim):
            col = T.get_thread_binding()
            mx = T.alloc_var("float32", init=empty_max)
            for i in T.serial(splits):
                mx = T.max(mx, parts[src, i, dim])
            den = T.alloc_var("float32", init=0)
            val = T.alloc_var("float32", init=0)
            for i in T.serial(splits):
                w = T.exp(parts[src, i, dim] - mx)
                val += w * parts[src, i, col]
                den += w * parts[src, i, dim + 1]
            output[row // (heads * qlen), row // heads % qlen, row % heads, col] = T.cast(
                val / T.max(den, T.float32(1e-30)), dtype
            )

    @T.prim_func
    def paged_merge(
        Part: T.Tensor((rows, splits, stride), "float32"),
        Out: T.Tensor((b, qlen, heads, dim), dtype),
    ):
        with T.Kernel(min(cores, rows)) as block:
            for row in T.serial(block, rows, min(cores, rows)):
                # Bound per-core UB regardless of the logical page table width.
                if splits * stride <= 16384:
                    buf = T.alloc_shared((1, splits, stride), "float32")
                    T.copy(Part[row, :, :], buf[0, :, :])
                    normalize(buf, Out, row, 0)
                else:
                    normalize(Part, Out, row, row)

    return (
        tilelang.compile(paged_partials, target="ascend", out_idx=[5]),
        tilelang.compile(paged_merge, target="ascend", out_idx=[1]),
    )


def _simd_programs(call, cores, splits, rows, stages):
    """Compute a numerator, maximum and mass per 64 keys, then merge in FP32."""
    b, qlen, heads, dim = call.batch, call.max_seqlen_q, call.heads, call.dim
    page, width, pool = call.page_size, call.max_pages_per_req, call.seqlen_kv
    tile, dtype = 64, "float16"
    tasks = rows * splits
    blocks = cores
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
            for wave in (
                T.Pipelined(
                    (tasks + blocks - 1 - block) // blocks,
                    num_stages=stages,
                    annotations={"enable_offset": True},
                )
                if stages > 1
                else T.serial((tasks + blocks - 1 - block) // blocks)
            ):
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
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        q0 = T.simd.vcvt(
                            T.simd.vld(query[0], dist="UNPK_B16"), "float32", full, part=0
                        )
                        if dim == 128:
                            q1 = T.simd.vcvt(
                                T.simd.vld(query[64], dist="UNPK_B16"), "float32", full, part=0
                            )
                        for key in T.serial(tile):
                            k0 = T.simd.vcvt(
                                T.simd.vld(kbuf[key, 0], dist="UNPK_B16"), "float32", full, part=0
                            )
                            dot = T.simd.alloc_var("float32")
                            dot = T.simd.vmul(q0, k0, full)
                            if dim == 128:
                                k1 = T.simd.vcvt(
                                    T.simd.vld(kbuf[key, 64], dist="UNPK_B16"),
                                    "float32",
                                    full,
                                    part=0,
                                )
                                dot = T.simd.vadd(dot, T.simd.vmul(q1, k1, full), full)
                            acc = T.simd.vcadd(dot, full)
                            T.simd.vsts(scores[key], acc, one, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        live_mask = T.simd.update_mask(valid, 32)
                        x = T.simd.vmuls(T.simd.vld(scores[0]), T.float32(scale), full)
                        neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
                        masked = T.simd.vsel(x, neg, live_mask)
                        peak = T.simd.vdupv(T.simd.vcmax(masked, full), full)
                        weights = T.simd.vexpdif(masked, peak, full)
                        den = T.simd.vcadd(weights, full)
                        T.simd.vsts(scores[0], weights, full)
                        T.simd.vsts(result[dim], peak, one, dist="ONEPT_B32", extent=1)
                        T.simd.vsts(result[dim + 1], den, one, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for seg in T.unroll(dim // 64, explicit=True):
                            total = T.simd.alloc_var("float32")
                            total = T.simd.vdup(T.float32(0), "float32", full)
                            # Never multiply masked V rows, which may contain NaNs.
                            for key in T.serial(valid):
                                factor = T.simd.vld(scores[key], dist="BRC_B32")
                                vec = T.simd.vld(vbuf[key, seg * 64], dist="UNPK_B16")
                                values = T.simd.vcvt(vec, "float32", full, part=0)
                                total = T.simd.vadd(total, T.simd.vmul(values, factor, full), full)
                            T.simd.vsts(result[seg * 64], total, full)
                else:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        zero = T.simd.vdup(T.float32(0), "float32", full)
                        neg = T.simd.vdup(T.float32(empty_max), "float32", full)
                        for seg in T.unroll(dim // 64, explicit=True):
                            T.simd.vsts(result[seg * 64], zero, full)
                        T.simd.vsts(result[dim], neg, one, dist="ONEPT_B32", extent=1)
                        T.simd.vsts(result[dim + 1], zero, one, dist="ONEPT_B32", extent=1)
                T.copy(result[: dim + 2], Part[row, split, : dim + 2])

    @T.macro
    def normalize(parts, output, row):
        out = T.alloc_shared((dim,), dtype)
        with T.SimdVF():
            mask = T.simd.pset(32)
            peak = T.simd.alloc_var("float32")
            peak = T.simd.vdup(T.float32(empty_max), "float32", mask)
            for i in T.serial(splits):
                peak = T.simd.vmax(peak, T.simd.vld(parts[0, i, dim], dist="BRC_B32"), mask)
            for seg in T.unroll(dim // 64, explicit=True):
                den = T.simd.alloc_var("float32")
                val = T.simd.alloc_var("float32")
                den = T.simd.vdup(T.float32(0), "float32", mask)
                val = T.simd.vdup(T.float32(0), "float32", mask)
                for i in T.serial(splits):
                    top = T.simd.vld(parts[0, i, dim], dist="BRC_B32")
                    w = T.simd.vexpdif(top, peak, mask)
                    mass = T.simd.vld(parts[0, i, dim + 1], dist="BRC_B32")
                    values = T.simd.vld(parts[0, i, seg * 64])
                    den = T.simd.vadd(den, T.simd.vmul(w, mass, mask), mask)
                    val = T.simd.vadd(val, T.simd.vmul(w, values, mask), mask)
                safe = T.simd.vmaxs(den, T.float32(1e-30), mask)
                normalized = T.simd.vdiv(val, safe, mask, precision="exact")
                converted = T.simd.vcvt(normalized, dtype, mask, round="ROUND_R", sat=False, part=0)
                T.simd.vsts(out[seg * 64], converted, mask, dist="PK_B32", extent=64)
        T.copy(out, output[row // (heads * qlen), row // heads % qlen, row % heads, :])

    @T.prim_func
    def paged_merge(
        Part: T.Tensor((rows, splits, stride), "float32"),
        Out: T.Tensor((b, qlen, heads, dim), dtype),
    ):
        with T.Kernel(min(cores, rows)) as block:
            for row in T.serial(block, rows, min(cores, rows)):
                buf = T.alloc_shared((1, splits, stride), "float32")
                T.copy(Part[row, :, :], buf[0, :, :])
                normalize(buf, Out, row)

    return (
        tilelang.compile(paged_partials, target="ascend", out_idx=[5]),
        tilelang.compile(paged_merge, target="ascend", out_idx=[1]),
    )
