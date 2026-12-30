"""Grouped INT8 projections and dynamic SwiGLU quantization on Ascend 950."""

import tilelang
import tilelang.ascend.language as T


def _projection(m, k, n, e, cubes):
    # Size the row tile for the mean expert. Its actual length is a device value.
    avg = (m + e - 1) // e
    bm = 32 if avg <= 32 else (128 if k >= 4096 or avg > 64 else 64)
    bn = 256 if n >= 2048 and n % 256 == 0 else 128
    weight_bytes = e * k * n
    if avg >= 256 and bn == 256 and m >= cubes * 16 and weight_bytes > 96 * 1024**2:
        bm = 256
    if e == 1 and 128 < m <= 256 and k % 512 == 0 and cubes < 2 * ((n + bn - 1) // bn):
        panel = ((n + cubes * 32 - 1) // (cubes * 32)) * 32
        if 128 <= panel <= 192:
            bm, bn = 256, panel
    inner_k = 128 if bm == 256 else 32768 // bn
    bk = 512 if k % 512 == 0 else inner_k
    chunks = bk // inner_k
    nn, nk = (n + bn - 1) // bn, (k + bk - 1) // bk
    use_unit = k % bk == 0 and n % bn == 0
    nc = min(cubes, nn * (e + (m - 1) // bm))

    # A small final wave can give each idle core a disjoint row stripe of a
    # full tile. Recheck the end of the routed expert before splitting it.
    tail = (m // bm * nn) % nc
    split = 4 if 0 < tail * 4 <= nc else (2 if 0 < tail * 2 <= nc else 1)
    if bm != 256 or tail > nn or m % bm:
        split = 1

    # Stream one-use experts and keep a prefix of their weight panels in L2.
    stream = avg <= bm and weight_bytes > 96 * 1024**2
    cache = "NOTALLOC_KEEP" if stream else "NORMAL_FV"
    partial = stream and n <= 4096 and (bm <= 64 or (bm == 128 and k > 4096))
    resident = (64 * 1024**2) // (e * bk * n) if partial else 0
    banded = partial and k >= 5120 and n % bn == 0 and weight_bytes >= 144 * 1024**2
    budget = (
        min(96 * 1024**2, weight_bytes * 3 // 7) if weight_bytes <= 320 * 1024**2 else 80 * 1024**2
    )
    cached_bands = budget // (e * k * bn) if banded else 0

    if stream and 32 < avg <= 64:
        cached_bands, resident = 0, 0

    @T.prim_func
    def project(
        X: T.Tensor((m, k), "int8"),
        W: T.Tensor((e, k, n), "int8"),
        Ends: T.Tensor((e,), "int32"),
        C: T.Tensor((m, n), "int32"),
    ):
        with T.Kernel(nc) as core:
            a = T.alloc_l1((bm, bk), "int8")
            b = T.alloc_l1((bk, bn), "int8")
            a0 = T.alloc_l0a((bm, inner_k), "int8")
            b0 = T.alloc_l0b((inner_k, bn), "int8")
            acc = T.alloc_l0c((bm, bn), "int32")
            T.annotate_buffer_versions({a: 2, b: 2, a0: 2, b0: 2})

            # Carry the next job across experts so empty groups consume no tiles.
            job = T.alloc_var("int32", init=core)
            stop = T.alloc_var("int32", init=0)
            start = T.alloc_var("int32", init=0)
            for g in T.serial(e):
                end = T.Select(g == e - 1, m, T.min(m, T.max(start, Ends[g])))
                count = T.ceildiv(end - start, bm) * nn
                extra = (
                    T.Select(
                        (g == e - 1) & (count > 0) & ((end - start) % bm == 0),
                        (split - 1) * tail,
                        0,
                    )
                    if split > 1
                    else 0
                )
                while job < count + extra:
                    if split > 1:
                        striped = (extra > 0) & (job >= count - tail)
                        logical = T.Select(job < count, job, count - tail + (job - count) % tail)
                        stripe = T.Select(striped, (job - count + tail) // tail, 0)
                    else:
                        logical = job
                        stripe = 0
                    row = start + logical // nn * bm + stripe * (bm // split)
                    col = logical % nn * bn
                    if split > 1:
                        stop = T.Select(striped, row + bm // split, end)
                        rows = T.min(bm, stop - row)
                    else:
                        rows = T.min(bm, end - row)
                    cols = T.min(bn, n - col)
                    T.assume(rows > 0 and rows <= bm)
                    T.assume(row >= 0 and row + rows <= m)
                    T.assume(col >= 0 and col + cols <= n)
                    for t in T.Pipelined(nk, num_stages=2, annotations={"enable_offset": True}):
                        with T.Stage(0):
                            if k % bk == 0:
                                T.copy(X[row : row + rows, t * bk : t * bk + bk], a[:rows, :])
                            else:
                                kk = T.min(bk, k - t * bk)
                                T.copy(X[row : row + rows, t * bk : t * bk + kk], a[:rows, :kk])
                            if k % bk != 0:
                                kb = T.min(bk, k - t * bk)
                                T.copy(W[g, t * bk : t * bk + kb, col : col + cols], b[:kb, :cols])
                            elif stream:
                                if (
                                    (end - start > bm)
                                    | (col < cached_bands * bn)
                                    | (t < resident if cached_bands == 0 else False)
                                ):
                                    T.copy(
                                        W[g, t * bk : t * bk + bk, col : col + cols],
                                        b[:, :cols],
                                        l2_cache_ctrl="NORMAL_FV",
                                    )
                                else:
                                    T.copy(
                                        W[g, t * bk : t * bk + bk, col : col + cols],
                                        b[:, :cols],
                                        l2_cache_ctrl=cache,
                                    )
                            else:
                                T.copy(W[g, t * bk : t * bk + bk, col : col + cols], b[:, :cols])
                        with T.Stage(1):
                            if k % bk != 0:
                                valid_k = T.min(bk, k - t * bk)
                                T.copy(b, b0)
                                T.copy(a[:rows, :], a0[:rows, :])
                                T.gemm(
                                    a0[:rows, :valid_k],
                                    b0[:valid_k, :],
                                    acc[:rows, :],
                                    clear_accum=t == 0,
                                )
                            else:
                                for sub in T.Pipelined(chunks, num_stages=2):
                                    T.copy(b[sub * inner_k : (sub + 1) * inner_k, :], b0)
                                    T.copy(
                                        a[:rows, sub * inner_k : (sub + 1) * inner_k], a0[:rows, :]
                                    )
                                    T.gemm(
                                        a0[:rows, :],
                                        b0,
                                        acc[:rows, :],
                                        clear_accum=(t == 0) & (sub == 0),
                                        unit_flag_ctrl=T.Select(
                                            (t == nk - 1) & (sub == chunks - 1), 3, 2
                                        )
                                        if use_unit
                                        else 0,
                                    )
                    T.copy(
                        acc[:rows, :cols],
                        C[row : row + rows, col : col + cols],
                        unit_flag_ctrl=3 if use_unit else 0,
                    )
                    job = job + nc
                job = job - count
                start = end

    return project


def _epilogue(m, n, e, vectors):
    # Batch tokens from one expert, reusing both channel-scale vectors in UB.
    h = n // 2
    width = (h + 63) // 64 * 64
    br = (
        1
        if width > 2688
        else (3 if width > 2048 else (8 if n <= 2048 and m >= vectors * 12 else 4))
    )
    nv = min(vectors, (m + br - 1) // br + e - 1)
    stages = 1 if width > 4096 else 2

    @T.prim_func
    def quantize(
        C: T.Tensor((m, n), "int32"),
        WS: T.Tensor((e, n), "float32"),
        XS: T.Tensor((m,), "float32"),
        Ends: T.Tensor((e,), "int32"),
        Y: T.Tensor((m, h), "int8"),
        S: T.Tensor((m,), "float32"),
    ):
        with T.Kernel(nv) as core:
            start = T.alloc_var("int32", init=0)
            first = T.alloc_var("int32", init=core)
            for g in T.serial(e):
                end = T.Select(g == e - 1, m, T.min(m, T.max(start, Ends[g])))
                count = T.ceildiv(end - start, br)
                for wave in T.Pipelined(T.ceildiv(T.max(count - first, 0), nv), num_stages=stages):
                    row = start + (first + wave * nv) * br
                    copied = T.min(br, end - row)
                    T.assume(copied > 0 and copied <= br)
                    T.assume(row >= 0 and row + copied <= m)
                    acc = T.alloc_shared((br, 2 * width), "int32")
                    ws = T.alloc_shared((2 * width,), "float32")
                    xs = T.alloc_shared((br,), "float32")
                    act = T.alloc_shared((br, width), "float32")
                    result = T.alloc_shared((br, width), "int8")
                    scale = T.alloc_shared((br,), "float32")
                    if stages == 2:
                        T.annotate_buffer_versions(
                            {acc: 2, ws: 2, xs: 2, act: 1, result: 2, scale: 2}
                        )
                    if width == h:
                        T.copy(C[row : row + copied, :], acc[:copied, :])
                        T.copy(WS[g, 0], ws)
                    else:
                        T.copy(C[row : row + copied, :h], acc[:copied, :h])
                        T.copy(C[row : row + copied, h:], acc[:copied, width : width + h])
                        T.copy(WS[g, :h], ws[:h])
                        T.copy(WS[g, h:], ws[width : width + h])
                    T.copy(XS[row : row + copied], xs[:copied])
                    with T.SimdVF():
                        tx = T.simd.alloc_local((br,), "float32")
                        peak = T.simd.alloc_local((br,), "float32")
                        divisor = T.simd.alloc_local((br,), "float32")
                        for i in T.Unroll(br, explicit=True):
                            tx[i] = T.simd.vld(xs[i], dist="BRC_B32")
                            peak[i] = T.simd.vdup(0.0, "float32")
                        for j in T.serial(width // 64):
                            c = j * 64
                            wl = T.simd.vld(ws[c])
                            wr = T.simd.vld(ws[width + c])
                            for i in T.Unroll(br, explicit=True):
                                lv = T.simd.vcvt(T.simd.vld(acc[i, c]), "float32")
                                rv = T.simd.vcvt(T.simd.vld(acc[i, width + c]), "float32")
                                l = T.simd.vmul(T.simd.vmul(lv, tx[i]), wl)
                                r = T.simd.vmul(T.simd.vmul(rv, tx[i]), wr)
                                den = T.simd.vadds(T.simd.vexp(T.simd.vneg(l)), 1.0)
                                z = T.simd.vmul(T.simd.vdiv(l, den, precision="ftz_true"), r)
                                T.simd.vsts(act[i, c], z)
                                if width == h:
                                    peak[i] = T.simd.vmax(peak[i], T.simd.vabs(z))
                                else:
                                    peak[i] = T.simd.vmax(
                                        peak[i], T.simd.vabs(z, T.simd.update_mask(h - c, 32))
                                    )
                        for i in T.Unroll(br, explicit=True):
                            qs = T.simd.vdiv(
                                T.simd.vcmax(peak[i]),
                                T.simd.vdup(127.0, "float32"),
                                precision="ftz_true",
                            )
                            T.simd.vsts(scale[i], qs, dist="ONEPT_B32")
                            divisor[i] = T.simd.vmax(
                                T.simd.vdupv(qs), T.simd.vdup(1.1754943508222875e-38, "float32")
                            )
                        T.simd.mem_bar("VST_VLD")
                        for j in T.serial(width // 64):
                            for i in T.Unroll(br, explicit=True):
                                q = T.simd.vdiv(
                                    T.simd.vld(act[i, j * 64]), divisor[i], precision="ftz_true"
                                )
                                qi = T.simd.vcvt(q, "int32", round="ROUND_R")
                                T.simd.vsts(
                                    result[i, j * 64], T.reinterpret(qi, "int8x256"), dist="PK4_B32"
                                )
                    T.copy(result[:copied, :h], Y[row : row + copied, :])
                    T.copy(scale[:copied], S[row : row + copied])
                first = (first + nv - count % nv) % nv
                start = end

    return quantize


def make_kernel(m, k, n, e, cubes, vectors):
    """Compile shape-specialized programs shared by every routing of these tokens."""
    mm = tilelang.compile(_projection(m, k, n, e, cubes), target="ascend", out_idx=-1)
    epilogue = tilelang.compile(_epilogue(m, n, e, vectors), target="ascend", out_idx=[4, 5])

    def run(x, weight, weight_scale, x_scale, group_ends):
        acc = mm(x, weight, group_ends)
        y, scale = epilogue(acc, weight_scale, x_scale, group_ends)
        return y, scale

    return run
