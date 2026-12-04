"""Parallel spatial BatchNorm with centered partial variances and a streamed output."""

import functools

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=32)
def build(batch, channels, spatial, dtype, eps, momentum, tracked, weighted, biased):
    width = (
        32768 if spatial % 32768 == 0 and batch * channels * (spatial // 32768) % 64 == 0 else 8192
    )
    blocks = 64
    chunks = spatial // width
    jobs = batch * channels * chunks
    parts = batch * chunks
    count = batch * spatial
    assert dtype == "float16" and spatial % width == 0 and jobs % blocks == 0
    assert parts <= 4096
    reduce_width = tilelang.next_power_of_2(parts)

    @T.prim_func
    def partial(
        X: T.Tensor((batch, channels, spatial), dtype),
        P: T.Tensor((2, batch, channels, chunks), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((width,), dtype)
            stats = T.alloc_shared((2, 64), "float32")
            T.annotate_buffer_versions({x: 2})
            for step in T.Pipelined(jobs // blocks, num_stages=2):
                job = step * blocks + bx
                b = job // (channels * chunks)
                c = job // chunks % channels
                tile = job % chunks
                T.copy(X[b, c, tile * width : (tile + 1) * width], x)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    total = T.simd.alloc_local(4, "float32")
                    var = T.simd.alloc_local(4, "float32")
                    for u in T.unroll(4):
                        total[u] = T.simd.vdup(T.float32(0), "float32")
                        var[u] = T.simd.vdup(T.float32(0), "float32")
                    for block in range(width // 512):
                        for u in T.unroll(4):
                            value = T.simd.vld(x[(4 * block + u) * 128])
                            total[u] = T.simd.vadd(
                                total[u],
                                T.simd.vadd(
                                    T.simd.vcvt(value, "float32", part=0),
                                    T.simd.vcvt(value, "float32", part=1),
                                    mask,
                                ),
                                mask,
                            )
                    acc = T.simd.vadd(
                        T.simd.vadd(total[0], total[1], mask),
                        T.simd.vadd(total[2], total[3], mask),
                        mask,
                    )
                    mean = T.simd.vmuls(
                        T.simd.vdupv(T.simd.vcadd(acc, mask), mask), T.float32(1.0 / width), mask
                    )
                    for block in range(width // 512):
                        for u in T.unroll(4):
                            value = T.simd.vld(x[(4 * block + u) * 128])
                            a = T.simd.vsub(T.simd.vcvt(value, "float32", part=0), mean, mask)
                            bval = T.simd.vsub(T.simd.vcvt(value, "float32", part=1), mean, mask)
                            T.simd.vmula(var[u], a, a, mask)
                            T.simd.vmula(var[u], bval, bval, mask)
                    sumsq = T.simd.vadd(
                        T.simd.vadd(var[0], var[1], mask), T.simd.vadd(var[2], var[3], mask), mask
                    )
                    variance = T.simd.vmuls(
                        T.simd.vdupv(T.simd.vcadd(sumsq, mask), mask), T.float32(1.0 / width), mask
                    )
                    T.simd.vsts(stats[0, 0], mean, mask)
                    T.simd.vsts(stats[1, 0], variance, mask)
                with T.SimtVF(threads=32):
                    for _lane in T.Parallel(1):
                        P[0, b, c, tile] = stats[0, 0]
                        P[1, b, c, tile] = stats[1, 0]

    @T.prim_func
    def finish_stats(
        P: T.Tensor((2, batch, channels, chunks), "float32"),
        RM: T.Tensor((channels,), "float32"),
        RV: T.Tensor((channels,), "float32"),
        Mean: T.Tensor((channels,), "float32"),
        Inv: T.Tensor((channels,), "float32"),
    ):
        with T.Kernel(min(channels, blocks)) as bx:  # noqa: SIM117 - separate TileLang scopes
            with T.SimtVF(threads=min(256, reduce_width)):
                for step in T.serial(T.ceildiv(channels, min(channels, blocks))):
                    c = step * min(channels, blocks) + bx
                    if c < channels:
                        total = T.alloc_reducer((1,), "float32", op="sum")
                        variance = T.alloc_reducer((1,), "float32", op="sum")
                        T.reducer_init(total)
                        T.reducer_init(variance)
                        for i in T.Parallel(reduce_width):
                            if i < parts:
                                T.reducer_update(total[0], P[0, i // chunks, c, i % chunks])
                        summed = T.alloc_fragment((1,), "float32")
                        T.finalize_reducer(total, summed)
                        mean = summed[0] / parts
                        for i in T.Parallel(reduce_width):
                            if i < parts:
                                diff = P[0, i // chunks, c, i % chunks] - mean
                                T.reducer_update(
                                    variance[0], P[1, i // chunks, c, i % chunks] + diff * diff
                                )
                        ss = T.alloc_fragment((1,), "float32")
                        T.finalize_reducer(variance, ss)
                        for _lane in T.Parallel(1):
                            var = ss[0] / parts
                            Mean[c] = mean
                            Inv[c] = T.rsqrt(var + eps)
                            if tracked:
                                RM[c] = (1 - momentum) * RM[c] + momentum * mean
                                RV[c] = (1 - momentum) * RV[c] + momentum * var * (
                                    count / (count - 1)
                                )

    out_width = min(width, 16384)
    out_chunks = spatial // out_width
    out_jobs = batch * channels * out_chunks

    @T.prim_func
    def normalize(
        X: T.Tensor((batch, channels, spatial), dtype),
        Mean: T.Tensor((channels,), "float32"),
        Inv: T.Tensor((channels,), "float32"),
        W: T.Tensor((channels,), "float32"),
        B: T.Tensor((channels,), "float32"),
        Y: T.Tensor((batch, channels, spatial), dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((out_width,), dtype)
            y = T.alloc_shared((out_width,), dtype)
            m = T.alloc_shared((channels,), "float32")
            r = T.alloc_shared((channels,), "float32")
            w = T.alloc_shared((channels,), "float32")
            bias = T.alloc_shared((channels,), "float32")
            T.annotate_buffer_versions({x: 2, y: 2})
            T.copy(Mean, m)
            T.copy(Inv, r)
            if weighted:
                T.copy(W, w)
            if biased:
                T.copy(B, bias)
            for step in T.Pipelined(out_jobs // blocks, num_stages=2):
                job = step * blocks + bx
                b = job // (channels * out_chunks)
                c = job // out_chunks % channels
                tile = job % out_chunks
                T.copy(X[b, c, tile * out_width : (tile + 1) * out_width], x)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    narrow = T.simd.pset(16)
                    mean = T.simd.vld(m[c], dist="BRC_B32")
                    inv = T.simd.vld(r[c], dist="BRC_B32")
                    for i in range(out_width // 128):
                        value = T.simd.vld(x[i * 128])
                        lo = T.simd.vmul(
                            T.simd.vsub(T.simd.vcvt(value, "float32", part=0), mean, mask),
                            inv,
                            mask,
                        )
                        hi = T.simd.vmul(
                            T.simd.vsub(T.simd.vcvt(value, "float32", part=1), mean, mask),
                            inv,
                            mask,
                        )
                        if weighted:
                            wt = T.simd.vld(w[c], dist="BRC_B32")
                            lo = T.simd.vmul(lo, wt, mask)
                            hi = T.simd.vmul(hi, wt, mask)
                        if biased:
                            bv = T.simd.vld(bias[c], dist="BRC_B32")
                            lo = T.simd.vadd(lo, bv, mask)
                            hi = T.simd.vadd(hi, bv, mask)
                        a = T.simd.vcvt(lo, dtype, part=0, sat=False)
                        bval = T.simd.vcvt(hi, dtype, part=1, sat=False)
                        both = T.simd.vor(
                            T.reinterpret(a, "uint16x128"),
                            T.reinterpret(bval, "uint16x128"),
                            narrow,
                        )
                        T.simd.vsts(y[i * 128], T.reinterpret(both, dtype + "x128"), narrow)
                T.copy(y, Y[b, c, tile * out_width : (tile + 1) * out_width])

    partials = tilelang.compile(partial, target="ascend", out_idx=[1])
    stats_kernel = tilelang.compile(finish_stats, target="ascend", out_idx=[3, 4])
    output = tilelang.compile(normalize, target="ascend", out_idx=[5])

    def run(x, rm, rv, w, bias):
        mean, inv = stats_kernel(partials(x), rm, rv)
        return output(x, mean, inv, w, bias), mean, inv

    return run
