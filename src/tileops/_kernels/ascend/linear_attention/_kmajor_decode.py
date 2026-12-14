"""One-token K-major state updates. Vector lanes cover contiguous value columns."""

import functools

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=64)
def build_simd64(B, H, HV, K, V, dtype, scale):
    """Zero-SIMT, 64-col, separate in/out double-buffered SIMD K-major decode."""
    assert K == V == 128 and HV % H == 0 and HV % 16 == 0 and HV <= 64
    jobs = B * HV * 2
    grid = min(64, jobs)

    @T.prim_func
    def main(
        Q: T.Tensor((B, 1, H, K), dtype),
        KK: T.Tensor((B, 1, H, K), dtype),
        VV: T.Tensor((B, 1, HV, V), dtype),
        Beta: T.Tensor((B, 1, HV), dtype),
        G: T.Tensor((B, 1, HV), dtype),
        H0: T.Tensor((B, HV, K, V), "float32"),
        O: T.Tensor((B, 1, HV, V), dtype),
        HT: T.Tensor((B, HV, K, V), "float32"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(grid) as bx:
            s_in = T.alloc_shared((K, 64), "float32")
            s_out = T.alloc_shared((K, 64), "float32")
            q_raw = T.alloc_shared((K,), dtype)
            k_raw = T.alloc_shared((K,), dtype)
            v_raw = T.alloc_shared((64,), dtype)
            g_raw = T.alloc_shared((64,), dtype)
            beta_raw = T.alloc_shared((64,), dtype)
            o_raw = T.alloc_shared((64,), dtype)
            q_f = T.alloc_shared((K,), "float32")
            k_f = T.alloc_shared((K,), "float32")
            g_f = T.alloc_shared((64,), "float32")
            beta_f = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions(
                {
                    s_in: 2,
                    s_out: 2,
                    q_raw: 2,
                    k_raw: 2,
                    v_raw: 2,
                    g_raw: 2,
                    beta_raw: 2,
                    o_raw: 2,
                }
            )
            for step in T.Pipelined(T.ceildiv(jobs, grid), num_stages=2):
                job = step * grid + bx
                if job < jobs:
                    half = job % 2
                    col = half * 64
                    bh = job // 2
                    b = bh // HV
                    h = bh % HV
                    qh = h // (HV // H)
                    T.copy(
                        H0[b, h, :, col : col + 64],
                        s_in,
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    T.copy(Q[b, 0, qh, :], q_raw)
                    T.copy(KK[b, 0, qh, :], k_raw)
                    T.copy(VV[b, 0, h, col : col + 64], v_raw)
                    T.copy(G[b, 0, :], g_raw[:HV])
                    T.copy(Beta[b, 0, :], beta_raw[:HV])
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        sc = T.simd.vdup(T.float32(scale), "float32")
                        for part in T.unroll(2):
                            off = part * 64
                            qv = T.simd.vcvt(
                                T.simd.vld(q_raw[off], dist="UNPK_B16"), "float32", part=0
                            )
                            kv = T.simd.vcvt(
                                T.simd.vld(k_raw[off], dist="UNPK_B16"), "float32", part=0
                            )
                            T.simd.vsts(q_f[off], T.simd.vmul(qv, sc, mask), mask)
                            T.simd.vsts(k_f[off], kv, mask)
                        gv = T.simd.vexp(
                            T.simd.vcvt(T.simd.vld(g_raw[0], dist="UNPK_B16"), "float32", part=0),
                            mask,
                        )
                        bv = T.simd.vcvt(
                            T.simd.vld(beta_raw[0], dist="UNPK_B16"), "float32", part=0
                        )
                        T.simd.vsts(g_f[0], gv, mask)
                        T.simd.vsts(beta_f[0], bv, mask)
                        T.simd.mem_bar("VST_VLD")
                        vv = T.simd.vcvt(T.simd.vld(v_raw[0], dist="UNPK_B16"), "float32", part=0)
                        decay = T.simd.vld(g_f[h], dist="BRC_B32")
                        beta = T.simd.vld(beta_f[h], dist="BRC_B32")
                        proj = T.simd.alloc_local(4, "float32")
                        for lane in T.unroll(4):
                            proj[lane] = T.simd.vdup(T.float32(0), "float32")
                        for block in range(K // 4):
                            for lane in T.unroll(4):
                                i = 4 * block + lane
                                T.simd.vmula(
                                    proj[lane],
                                    T.simd.vld(s_in[i, 0]),
                                    T.simd.vld(k_f[i], dist="BRC_B32"),
                                    mask,
                                )
                        reduced = T.simd.vadd(
                            T.simd.vadd(proj[0], proj[1], mask),
                            T.simd.vadd(proj[2], proj[3], mask),
                            mask,
                        )
                        residual = T.simd.vmul(
                            beta, T.simd.vsub(vv, T.simd.vmul(decay, reduced, mask), mask), mask
                        )
                        out = T.simd.alloc_local(4, "float32")
                        for lane in T.unroll(4):
                            out[lane] = T.simd.vdup(T.float32(0), "float32")
                        for block in range(K // 4):
                            for lane in T.unroll(4):
                                i = 4 * block + lane
                                kv = T.simd.vld(k_f[i], dist="BRC_B32")
                                sv = T.simd.vld(s_in[i, 0])
                                value = T.simd.vadd(
                                    T.simd.vmul(decay, sv, mask),
                                    T.simd.vmul(kv, residual, mask),
                                    mask,
                                )
                                T.simd.vsts(s_out[i, 0], value, mask)
                                T.simd.vmula(
                                    out[lane], T.simd.vld(q_f[i], dist="BRC_B32"), value, mask
                                )
                        total = T.simd.vadd(
                            T.simd.vadd(out[0], out[1], mask),
                            T.simd.vadd(out[2], out[3], mask),
                            mask,
                        )
                        narrow = T.simd.vcvt(total, dtype, mask, sat=False)
                        T.simd.vsts(o_raw[0], narrow, mask, dist="PK_B32")
                    T.copy(o_raw, O[b, 0, h, col : col + 64])
                    T.copy(s_out, HT[b, h, :, col : col + 64])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7])


@functools.lru_cache(maxsize=64)
def build(B, H, HV, K, V, dtype, scale, initial):
    assert K == V == 128 and HV % H == 0
    jobs = B * HV
    grid = min(64, jobs)

    initial_shape = (B, HV, K, V) if initial else (B, 1, H, K)
    initial_dtype = "float32" if initial else dtype

    @T.prim_func
    def main(
        Q: T.Tensor((B, 1, H, K), dtype),
        KK: T.Tensor((B, 1, H, K), dtype),
        VV: T.Tensor((B, 1, HV, V), dtype),
        Beta: T.Tensor((B, 1, HV), dtype),
        G: T.Tensor((B, 1, HV), dtype),
        H0: T.Tensor(initial_shape, initial_dtype),
        O: T.Tensor((B, 1, HV, V), dtype),
        HT: T.Tensor((B, HV, K, V), "float32"),
    ):
        with T.Kernel(grid) as bx:
            state = T.alloc_shared((K, V), "float32")
            q = T.alloc_shared((K,), "float32")
            k = T.alloc_shared((K,), "float32")
            v = T.alloc_shared((V,), "float32")
            params = T.alloc_shared((8,), "float32")
            readout = T.alloc_shared((V,), "float32")
            T.annotate_buffer_versions({state: 2})
            for step in T.Pipelined(T.ceildiv(jobs, grid), num_stages=2):
                job = step * grid + bx
                if job < jobs:
                    b = job // HV
                    h = job % HV
                    qh = h // (HV // H)
                    if initial:
                        T.copy(H0[b, h, :, :], state)
                    with T.SimtVF(threads=128):
                        for i in T.Parallel(K):
                            q[i] = T.cast(Q[b, 0, qh, i], "float32") * scale
                            k[i] = KK[b, 0, qh, i]
                            v[i] = VV[b, 0, h, i]
                        for _lane in T.Parallel(1):
                            params[0] = T.cast(Beta[b, 0, h], "float32")
                            if initial:
                                params[1] = T.exp(T.cast(G[b, 0, h], "float32"))
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        beta = T.simd.vld(params[0], dist="BRC_B32")
                        for half in T.unroll(2):
                            vv = T.simd.vld(v[half * 64])
                            if initial:
                                decay = T.simd.vld(params[1], dist="BRC_B32")
                                proj = T.simd.alloc_local(4, "float32")
                                for lane in T.unroll(4):
                                    proj[lane] = T.simd.vdup(T.float32(0), "float32")
                                for block in range(K // 4):
                                    for lane in T.unroll(4):
                                        i = 4 * block + lane
                                        T.simd.vmula(
                                            proj[lane],
                                            T.simd.vld(state[i, half * 64]),
                                            T.simd.vld(k[i], dist="BRC_B32"),
                                            mask,
                                        )
                                reduced = T.simd.vadd(
                                    T.simd.vadd(proj[0], proj[1], mask),
                                    T.simd.vadd(proj[2], proj[3], mask),
                                    mask,
                                )
                                diff = T.simd.vsub(vv, T.simd.vmul(decay, reduced, mask), mask)
                                residual = T.simd.vmul(beta, diff, mask)
                            else:
                                residual = T.simd.vmul(beta, vv, mask)
                            out = T.simd.alloc_local(4, "float32")
                            for lane in T.unroll(4):
                                out[lane] = T.simd.vdup(T.float32(0), "float32")
                            for block in range(K // 4):
                                for lane in T.unroll(4):
                                    i = block * 4 + lane
                                    delta = T.simd.vmul(
                                        T.simd.vld(k[i], dist="BRC_B32"), residual, mask
                                    )
                                    if initial:
                                        value = T.simd.vadd(
                                            T.simd.vmul(
                                                decay, T.simd.vld(state[i, half * 64]), mask
                                            ),
                                            delta,
                                            mask,
                                        )
                                    else:
                                        value = delta
                                    T.simd.vsts(state[i, half * 64], value, mask)
                                    T.simd.vmula(
                                        out[lane], T.simd.vld(q[i], dist="BRC_B32"), value, mask
                                    )
                            total = T.simd.vadd(
                                T.simd.vadd(out[0], out[1], mask),
                                T.simd.vadd(out[2], out[3], mask),
                                mask,
                            )
                            T.simd.vsts(readout[half * 64], total, mask)
                    with T.SimtVF(threads=128):
                        for j in T.Parallel(V):
                            O[b, 0, h, j] = readout[j]
                    T.copy(state, HT[b, h, :, :])

    return tilelang.compile(main, target="ascend", out_idx=[6, 7])
