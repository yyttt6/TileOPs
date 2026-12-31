"""GCD over signed 64-bit tensors, with exact reduction before narrowing."""

import tilelang
import tilelang.ascend.language as T


@T.macro
def _reduce64(xa, i, u, v, dense):
    # Keep magnitudes unsigned until the final store. In the dense case
    # large divisors permit a cheaper 32-bit quotient for the first steps.
    au = T.min(u, T.uint64(0) - u)
    av = T.min(v, T.uint64(0) - v)
    hi = T.alloc_local((1,), "uint64")
    lo = T.alloc_local((1,), "uint64")
    hi[0] = T.max(au, av)
    lo[0] = T.min(au, av)
    if dense:
        while lo[0] >= T.uint64(4294967296):
            fac = T.cast(
                T.cast(hi[0], "float32") / T.cast(lo[0], "float32") + 0.5,
                "uint32",
            )
            delta = hi[0] - T.cast(fac, "uint64") * lo[0]
            magnitude = T.min(delta, T.uint64(0) - delta)
            oldv = lo[0]
            hi[0] = oldv
            lo[0] = magnitude
    while hi[0] > T.uint64(2147483647) and lo[0] > T.uint64(1):
        quotient = T.cast(
            T.cast(hi[0], "float32") / T.cast(lo[0], "float32") + 0.5,
            "uint64",
        )
        diff = hi[0] - quotient * lo[0]
        mag = T.min(diff, T.uint64(0) - diff)
        old = lo[0]
        hi[0] = T.max(old, mag)
        lo[0] = T.min(old, mag)
    if lo[0] <= T.uint64(1):
        xa[i] = T.cast(T.Select(lo[0] == T.uint64(0), hi[0], lo[0]), "int64")
    else:
        ax = T.alloc_local((1,), "uint32")
        ay = T.alloc_local((1,), "uint32")
        ax[0] = T.cast(hi[0], "uint32")
        ay[0] = T.cast(lo[0], "uint32")
        while ay[0] > T.uint32(1):
            q = T.cast(
                T.cast(ax[0], "float32") / T.cast(ay[0], "float32") + 0.5,
                "uint32",
            )
            r32 = ax[0] - q * ay[0]
            ax[0] = ay[0]
            ay[0] = T.min(r32, T.uint32(0) - r32)
        xa[i] = T.cast(T.Select(ay[0] == T.uint32(0), ax[0], ay[0]), "int64")


def _stream(size, dtype, cores):
    wide = dtype == "int64"
    uint = "uint64" if wide else "uint32"
    threads = 1024
    tile = 2048 if size < 2**21 else 4096
    read_policy = 0 if size < 2**21 else 4
    write_policy = 0 if size < 2**21 else 1

    # Threads own disjoint offsets of xa. Only the DMA pipeline exchanges data.
    @T.prim_func
    def lane_direct(
        A: T.Tensor((size,), dtype),
        B: T.Tensor((size,), dtype),
        L: T.Tensor((73728,), "uint8"),
        Y: T.Tensor((size,), dtype),
    ):
        with T.Kernel(cores) as bx:
            tail = T.alloc_shared((73728,), "uint8")
            xa = T.alloc_shared((tile,), dtype)
            xb = T.alloc_shared((tile,), dtype)
            T.copy(L, tail)
            T.annotate_buffer_versions({xa: 2, xb: 2})
            for it in T.Pipelined(
                T.truncdiv(size - 1 - bx * tile + tile * cores, tile * cores), num_stages=2
            ):
                start = (it * cores + bx) * tile
                live = T.min(tile, size - start)
                T.copy(A[start : start + live], xa[:live], l2_cache_ctrl=read_policy)
                T.copy(B[start : start + live], xb[:live], l2_cache_ctrl=read_policy)
                with T.SimtVF(threads=threads):
                    lane = T.get_thread_binding()
                    for j in T.serial((tile + threads - 1) // threads):
                        i = j * threads + lane
                        if i < live:
                            u = T.cast(xa[i], uint)
                            v = T.cast(xb[i], uint)
                            sx = T.cast(T.cast(u, "int32") >> 31, "uint32")
                            sy = T.cast(T.cast(v, "int32") >> 31, "uint32")
                            high = (T.cast(u >> 32, "uint32") ^ sx) | (
                                T.cast(v >> 32, "uint32") ^ sy
                            )
                            small = (T.cast(u, "uint32") ^ sx) | (T.cast(v, "uint32") ^ sy)
                            if (high | (small >> 23)) == T.uint32(0):
                                x = T.abs(T.cast(T.cast(u, "int32"), "float32"))
                                y = T.abs(T.cast(T.cast(v, "int32"), "float32"))
                                fx = T.alloc_local((1,), "float32")
                                fy = T.alloc_local((1,), "float32")
                                fx[0] = x
                                fy[0] = y
                                while fy[0] >= 384.0:
                                    r = T.abs(fx[0] - T.round(fx[0] / fy[0]) * fy[0])
                                    fx[0] = fy[0]
                                    fy[0] = r
                                if fy[0] <= 1.0:
                                    xa[i] = T.cast(
                                        T.cast(T.Select(fy[0] == 0.0, fx[0], fy[0]), "int32"), dtype
                                    )
                                else:
                                    d = T.cast(fy[0], "int32")
                                    rem = T.cast(
                                        T.abs(fx[0] - T.round(fx[0] / fy[0]) * fy[0]), "int32"
                                    )
                                    val = T.Select(
                                        rem == 0, d, T.cast(tail[d * 192 + rem], "int32")
                                    )
                                    xa[i] = T.cast(val, dtype)
                            else:
                                _reduce64(xa, i, u, v, True)
                T.copy(xa[:live], Y[start : start + live], l2_cache_ctrl=write_policy)

    return tilelang.compile(
        lane_direct,
        target="ascend",
        out_idx=-1,
        pass_configs={
            "tl.disable_safe_memory_legalize": True,
            "tl.disable_thread_storage_sync": True,
        },
    )


def _axis(size, axis, inner, dtype, cores):
    wide = dtype == "int64"
    uint = "uint64" if wide else "uint32"
    tile = 7168 if wide else 14336
    threads = 1024

    # Each lane owns its input/output element. The axis and the GCD table are read-only.
    @T.prim_func
    def lane_cyclic(
        A: T.Tensor((size,), dtype),
        B: T.Tensor((axis,), dtype),
        L: T.Tensor((51200,), "uint8"),
        Y: T.Tensor((size,), dtype),
    ):
        with T.Kernel(cores) as bx:
            finish = T.alloc_shared((51200,), "uint8")
            xa = T.alloc_shared((tile,), dtype)
            xb = T.alloc_shared((axis,), dtype)
            T.copy(L, finish)
            T.copy(B, xb)
            T.annotate_buffer_versions({xa: 2})
            for it in T.Pipelined(
                T.truncdiv(size - 1 - bx * tile + tile * cores, tile * cores), num_stages=2
            ):
                start = (it * cores + bx) * tile
                live = T.min(size - start, tile)
                T.copy(A[start : start + live], xa[:live])
                with T.SimtVF(threads=threads):
                    t = T.get_thread_binding()
                    for slot in T.serial(tile // threads):
                        i = slot * threads + t
                        if i < live:
                            u = T.cast(xa[i], uint)
                            v = T.cast(xb[T.truncmod(T.truncdiv(start + i, inner), axis)], uint)

                            if ((u + T.cast(8388608, uint)) | (v + T.cast(8388608, uint))) < T.cast(
                                16777216, uint
                            ):
                                fx = T.alloc_local((1,), "float32")
                                fy = T.alloc_local((1,), "float32")
                                a = T.abs(T.cast(T.cast(u, "int32"), "float32"))
                                b = T.abs(T.cast(T.cast(v, "int32"), "float32"))
                                fx[0] = T.max(a, b)
                                fy[0] = T.min(a, b)
                                while fy[0] >= 320.0:
                                    rem = T.abs(fx[0] - T.nearbyint(fx[0] / fy[0]) * fy[0])
                                    fx[0] = fy[0]
                                    fy[0] = rem
                                d = T.cast(fy[0], "int32")
                                denom = T.max(1.0, fy[0])
                                rem2 = T.abs(fx[0] - T.nearbyint(fx[0] / denom) * denom)
                                r = T.cast(T.min(rem2, denom - rem2), "int32")
                                tail = T.Select(r == 0, d, T.cast(finish[d * 160 + r], "int32"))
                                xa[i] = T.cast(
                                    T.Select(d == 0, T.cast(fx[0], "int32"), tail), dtype
                                )
                            else:
                                _reduce64(xa, i, u, v, False)
                T.copy(xa[:live], Y[start : start + live])

    return tilelang.compile(
        lane_cyclic,
        target="ascend",
        out_idx=-1,
        pass_configs={
            "tl.disable_safe_memory_legalize": True,
            "tl.disable_thread_storage_sync": True,
        },
    )


def _factored(size, axis, inner, dtype, cores):
    wide = dtype == "int64"
    uint = "uint64" if wide else "uint32"
    cyclic = inner == 1 and axis <= 1024
    tile = 5120 if cyclic else (6144 if inner >= 32 else 7168)
    step = tile // axis * axis if cyclic else tile
    bypass = 4 if cyclic or inner >= 32 else 0
    policy = 1 if cyclic or inner >= 32 else 0
    threads = 1024

    # Each lane owns its input/output element. The axis and the GCD table are read-only.
    @T.prim_func
    def lane_cyclic(
        A: T.Tensor((size,), dtype),
        B: T.Tensor((axis,), dtype),
        L: T.Tensor((65536,), "uint8"),
        D: T.Tensor((16384,), "int32"),
        Y: T.Tensor((size,), dtype),
    ):
        with T.Kernel(cores) as bx:
            finish = T.alloc_shared((65536,), "uint8")
            xa = T.alloc_shared((tile,), dtype)
            xb = T.alloc_shared((axis,), dtype)
            T.copy(L, finish)
            T.copy(B, xb)
            meta = T.alloc_shared((axis,), "int32")
            with T.SimtVF(threads=256):
                tid = T.get_thread_binding()
                for l in T.serial((axis + 255) // 256):
                    j = l * 256 + tid
                    if j < axis:
                        word = T.cast(xb[j], "uint64")
                        mag = T.min(word, T.uint64(0) - word)
                        meta[j] = T.Select(
                            mag < T.uint64(16384), D[T.cast(mag, "int32") & 16383], 0
                        )
            if cyclic:
                seq = T.alloc_shared((tile,), "int32")
                with T.SimtVF(threads=1024):
                    th = T.get_thread_binding()
                    for turn in T.serial(tile // 1024):
                        ix = turn * 1024 + th
                        seq[ix] = meta[T.truncmod(ix, axis)]
            T.annotate_buffer_versions({xa: 2})
            for it in T.Pipelined(
                T.truncdiv(size - 1 - bx * step + step * cores, step * cores), num_stages=2
            ):
                start = (it * cores + bx) * step
                live = T.min(size - start, step)
                T.copy(A[start : start + live], xa[:live], l2_cache_ctrl=bypass)
                with T.SimtVF(threads=threads):
                    t = T.get_thread_binding()
                    for slot in T.serial(tile // threads):
                        i = slot * threads + t
                        if i < live:
                            u = T.cast(xa[i], uint)
                            if cyclic:
                                col = T.truncmod(i, axis)
                                packed = seq[i]
                            else:
                                col = T.truncmod(T.truncdiv(start + i, inner), axis)
                                packed = meta[col]
                            if (u + T.uint64(1048576)) < T.uint64(2097152) and packed > 0:
                                ux = T.cast(u, "uint32")
                                uy = (T.uint32(1) << T.cast(packed & 31, "uint32")) >> 1
                                z = ux | uy
                                pow2 = z & (T.uint32(0) - z)
                                x = T.abs(T.cast(T.cast(u, "int32"), "float32"))
                                p = packed >> 24
                                q = (packed >> 10) & 16383
                                pf = T.cast(p, "float32")
                                qf = T.cast(q, "float32")
                                if cyclic:
                                    r1 = T.cast(T.abs(x - T.round(x / pf) * pf), "int32")
                                    h1 = T.Select(
                                        r1 == 0,
                                        p,
                                        T.cast(finish[((p >> 1) << 8) + (r1 & 255)], "int32"),
                                    )
                                    reduced = T.alloc_local((1,), "float32")
                                    reduced[0] = x
                                    if (packed & 32) != 0:
                                        reduced[0] = T.round(x / T.cast(h1, "float32"))
                                    x2 = reduced[0]
                                else:
                                    val = T.alloc_local((1,), "int32")
                                    val[0] = 1
                                    tmp_x = T.alloc_local((1,), "float32")
                                    tmp_x[0] = x
                                    # Skip the first factor where all lanes in a row share a unit factor.
                                    if inner < 32 or p != 1:
                                        r1 = T.cast(T.abs(x - T.round(x / pf) * pf), "int32")
                                        val[0] = T.Select(
                                            r1 == 0,
                                            p,
                                            T.cast(finish[((p >> 1) << 8) + (r1 & 255)], "int32"),
                                        )
                                        tmp_x[0] = T.round(x / T.cast(val[0], "float32"))
                                    h1 = val[0]
                                    x2 = tmp_x[0]
                                r2 = T.cast(T.abs(x2 - T.round(x2 / qf) * qf), "int32")
                                h2 = T.Select(
                                    r2 == 0,
                                    q,
                                    T.Select(
                                        q >= 512,
                                        1,
                                        T.cast(
                                            finish[(((q >> 1) & 255) << 8) + (r2 & 255)], "int32"
                                        ),
                                    ),
                                )
                                ans = T.cast(h1 * h2, "uint32") * pow2
                                xa[i] = T.cast(
                                    T.Select(uy == T.uint32(0), T.cast(x, "uint32"), ans), dtype
                                )
                            else:
                                v = T.cast(xb[col], uint)
                                _reduce64(xa, i, u, v, False)
                T.copy(xa[:live], Y[start : start + live], l2_cache_ctrl=policy)

    passes = {"tl.disable_safe_memory_legalize": True}
    if not cyclic:
        passes["tl.disable_thread_storage_sync"] = True
    return tilelang.compile(lane_cyclic, target="ascend", out_idx=-1, pass_configs=passes)
