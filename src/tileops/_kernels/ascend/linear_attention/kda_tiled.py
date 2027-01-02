"""Fused KDA recurrence with shared token preparation and SIMD state tiles."""

# Target operator anchor for CI operator scope selection.
TARGET_OPERATOR = "KDAFwdOp"

import math

import tilelang
import tilelang.ascend.language as T
import torch


@tilelang.jit(target="ascend")
def _kda_kernel(
    B,
    S,
    H,
    HV,
    DK,
    DV,
    N,
    dtype,
    packed,
    has_state,
    vfirst,
    norm,
    raw_gate,
    has_bias,
    bound,
    beta_sigmoid,
    neg_eigval,
    scale,
    vector_cores,
    values_per_warp=0,
):
    BK = (DK + 31) // 32 * 32
    RD = BK // 32
    if S == 1:
        # Two 64-column owners per head fill the vector grid for 32 live heads.
        full_grid = N * HV == 32 and not packed and has_state and not raw_gate
        VPW = 8 if N * HV >= 64 or full_grid else 4
    else:
        # Estimate the longest block in units of eight value columns. Raw gates
        # cost more to prepare, so amortize them across more columns when the
        # number of waves still leaves enough independent work for the AIVs.
        prep_cost = 2 if raw_gate else 0.5
        VPW = min(
            (1, 2, 4, 8),
            key=lambda g: (
                math.ceil(N * HV * math.ceil(DV / (8 * g)) / vector_cores) * (prep_cost + g),
                -g,
            ),
        )
    VECTOR = (
        norm and abs(scale) <= 1.0 and not beta_sigmoid and not vfirst and S > 1 and DK == DV == 128
    )
    # A whole 128-column head fits the long value-major scan. Retain
    # two owners per head on single-token decode.
    v_columns = 16 if S == 4096 and B == 1 and N == 3 and HV == 64 and DK == DV == 128 else 8
    VPW = values_per_warp or (v_columns if vfirst else VPW)
    # Keep the exceptional SIMT path small even for wide SIMD tiles. Decode
    # still processes the entire warp's columns together.
    SIMT_COLS = 1 if VECTOR else VPW
    BV = 8 * VPW
    PV = max(BV, 16)
    VT = (DV + BV - 1) // BV
    TASKS = N * HV * VT
    NB = min(vector_cores, TASKS)
    SP = BV + 8
    native_v = vfirst and has_state and DK == DV == 128
    tile_shape = (BV, BK) if VECTOR else ((BV, BK + 8) if native_v else (BK, SP))
    available = 216 * 1024 - tile_shape[0] * tile_shape[1] * 4 - 4096
    max_tokens = available // (18 * BK + (8 if VECTOR else 4) * PV + 18)
    CT = 1 if S == 1 or max_tokens < 8 else min(64, max_tokens // 8 * 8)
    PREP_WARPS = 1 if CT == 1 else 8
    CHECK_RANGE = norm and abs(scale) <= 1.0
    STATE_DMA = not vfirst and DV % 8 == 0
    state_shape = (N, HV, DV, DK) if vfirst else (N, HV, DK, DV)

    @T.macro
    def prepare(
        qu, ku, gu, bu, nq, nk, ng, strength_buf, qf, kf, safe_token, valid_t, a_log, bias, hv
    ):
        with T.SimtVF(threads=PREP_WARPS * 32):
            tx = T.get_thread_binding()
            lane = tx % 32
            for group in T.serial(T.ceildiv(valid_t, PREP_WARPS)):
                token = group * PREP_WARPS + tx // 32
                # Every warp executes the same control flow. Tail warps use the
                # last valid source token and write only their own padded rows.
                source_token = T.min(token, valid_t - 1)
                query = T.alloc_local((RD,), "float32")
                key = T.alloc_local((RD,), "float32")
                decay = T.alloc_local((RD,), "float32")
                q2 = T.alloc_var("float32", init=0)
                k2 = T.alloc_var("float32", init=0)
                for j in T.unroll(RD):
                    channel = lane + j * 32
                    query[j] = T.float32(0)
                    key[j] = T.float32(0)
                    decay[j] = T.float32(1)
                    if channel < DK:
                        query[j] = T.cast(qu[source_token, channel], "float32")
                        key[j] = T.cast(ku[source_token, channel], "float32")
                        gate = T.alloc_var("float32")
                        gate = T.cast(gu[source_token, channel], "float32")
                        if raw_gate:
                            if has_bias:
                                gate = gate + bias[hv * DK + channel]
                            if bound is None:
                                # log(softplus(x)) avoids exp(A)*exp(x)
                                # losing a finite product at A=88,x=-88.
                                logsp = T.alloc_var("float32")
                                if gate < -8.0:
                                    # softplus(x)/exp(x) = 1-y/2+y*y/3...
                                    # This also avoids log(1+tiny) rounding
                                    # to zero before a large rate is applied.
                                    eg = T.exp(gate)
                                    logsp = gate + T.log(1.0 - 0.5 * eg + eg * eg / 3.0)
                                elif gate > 20.0:
                                    logsp = T.log(gate)
                                else:
                                    logsp = T.log(T.log(1.0 + T.exp(gate)))
                                gate = -T.exp(T.min(a_log[hv] + logsp, 80.0))
                            else:
                                z = T.alloc_var("float32", init=0)
                                if gate != 0.0:
                                    z = T.exp(
                                        T.min(a_log[hv] + T.log(T.abs(gate)), 4.382026634673881)
                                    )
                                    if gate < 0.0:
                                        z = -z
                                if z >= 0.0:
                                    gate = T.float32(bound) / (1.0 + T.exp(-z))
                                else:
                                    ez = T.exp(z)
                                    gate = T.float32(bound) * ez / (1.0 + ez)
                        decay[j] = T.exp(gate)
                    q2 += query[j] * query[j]
                    k2 += key[j] * key[j]
                rq = T.alloc_var("float32", init=1)
                rk = T.alloc_var("float32", init=1)
                if norm:
                    rq = T.rsqrt(T.warp_reduce_sum(q2) + 1e-6)
                    rk = T.rsqrt(T.warp_reduce_sum(k2) + 1e-6)
                strength = T.alloc_var("float32")
                strength = T.cast(bu[source_token], "float32")
                if beta_sigmoid:
                    if strength >= 0:
                        strength = 1.0 / (1.0 + T.exp(-strength))
                    else:
                        eb = T.exp(strength)
                        strength = eb / (1.0 + eb)
                    if neg_eigval:
                        strength = 2.0 * strength
                max_query = T.alloc_var("float32", init=0)
                max_key = T.alloc_var("float32", init=0)
                unsafe = T.alloc_var("float32", init=0)
                for j in T.unroll(RD):
                    channel = lane + j * 32
                    qj = query[j] * rq * T.float32(scale)
                    kj = key[j] * rk
                    nq[token, channel] = qj
                    nk[token, channel] = kj
                    ng[token, channel] = decay[j]
                    if CHECK_RANGE:
                        if not (decay[j] <= 1.0 and T.abs(qj) <= 1.001 and T.abs(kj) <= 1.001):
                            unsafe = T.float32(1)
                    else:
                        max_query = T.max(max_query, T.abs(qj))
                        max_key = T.max(max_key, T.abs(kj))
                if CHECK_RANGE:
                    unsafe = T.warp_reduce_max(unsafe)
                else:
                    max_query = T.warp_reduce_max(max_query)
                    max_key = T.warp_reduce_max(max_key)
                if lane == 0:
                    strength_buf[token] = strength
                    if CHECK_RANGE:
                        safe_token[token] = T.int32(
                            unsafe == 0 and strength >= 0.0 and strength <= 1.0
                        )
                        qf[token] = T.float32(1)
                        kf[token] = T.float32(1)
                    else:
                        qf[token] = T.min(1.0, 72057594037927936.0 / T.max(max_query, 1.0))
                        kf[token] = T.min(1.0, 72057594037927936.0 / T.max(max_key, 1.0))

    @T.macro
    def advance(
        state, nq, nk, ng, strength_buf, qf, kf, vu, yu, valid_t, valid_v, lane, column, FAST
    ):
        for token in T.serial(valid_t):
            query = T.alloc_local((RD,), "float32")
            key = T.alloc_local((RD,), "float32")
            decay = T.alloc_local((RD,), "float32")
            for j in T.unroll(RD):
                channel = lane + j * 32
                query[j] = nq[token, channel]
                key[j] = nk[token, channel]
                decay[j] = ng[token, channel]
            strength = strength_buf[token]
            for u in T.unroll(SIMT_COLS):
                if column + u < valid_v:
                    max_state = T.alloc_var("float32", init=0)
                    for j in T.unroll(RD):
                        state[u, j] = state[u, j] * decay[j]
                        if not FAST:
                            max_state = T.max(max_state, T.abs(state[u, j]))
                    if not FAST:
                        state_factor = T.min(
                            1.0, 72057594037927936.0 / T.max(T.warp_reduce_max(max_state), 1.0)
                        )
                        key_factor = kf[token]
                    prediction = T.alloc_var("float32", init=0)
                    for j in T.unroll(RD):
                        if FAST:
                            prediction += key[j] * state[u, j]
                        else:
                            prediction += (key[j] * key_factor) * (state[u, j] * state_factor)
                    prediction = T.warp_reduce_sum(prediction)
                    if not FAST:
                        prediction = (prediction / key_factor) / state_factor
                    correction = (
                        strength * T.cast(vu[token, column + u], "float32") - strength * prediction
                    )
                    max_updated = T.alloc_var("float32", init=0)
                    for j in T.unroll(RD):
                        state[u, j] = state[u, j] + key[j] * correction
                        if not FAST:
                            max_updated = T.max(max_updated, T.abs(state[u, j]))
                    if not FAST:
                        state_out_factor = T.min(
                            1.0, 72057594037927936.0 / T.max(T.warp_reduce_max(max_updated), 1.0)
                        )
                        query_factor = qf[token]
                    out = T.alloc_var("float32", init=0)
                    for j in T.unroll(RD):
                        if FAST:
                            out += query[j] * state[u, j]
                        else:
                            out += (query[j] * query_factor) * (state[u, j] * state_out_factor)
                    out = T.warp_reduce_sum(out)
                    if not FAST:
                        out = (out / query_factor) / state_out_factor
                    if lane == 0:
                        yu[token, column + u] = T.cast(out, dtype)

    @T.macro
    def advance_simt(su, nq, nk, ng, strength, qf, kf, vu, yu, safe_token, valid_t, valid_v):
        with T.SimtVF(threads=256):
            tx = T.get_thread_binding()
            lane = tx % 32
            for group in T.serial(VPW // SIMT_COLS):
                column = (group * 8 + tx // 32) * SIMT_COLS
                state = T.alloc_local((SIMT_COLS, RD), "float32")
                unsafe = T.alloc_var("float32", init=0)
                for u in T.unroll(SIMT_COLS):
                    for j in T.unroll(RD):
                        state[u, j] = T.float32(0)
                        if lane + j * 32 < DK and column + u < valid_v:
                            if VECTOR or native_v:
                                state[u, j] = su[column + u, lane + j * 32]
                            else:
                                state[u, j] = su[lane + j * 32, column + u]
                            if CHECK_RANGE:  # noqa: SIM102
                                if not (T.abs(state[u, j]) <= 1099511627776.0):
                                    unsafe = T.float32(1)
                if CHECK_RANGE:
                    # Normalized K, beta in [0,1], and decay <= 1 give a
                    # contractive homogeneous update. The state column
                    # norm grows by at most |v| per token. This range
                    # leaves ample FP32 headroom for both dot products.
                    for j in T.unroll(T.ceildiv(CT, 32)):
                        t = lane + j * 32
                        if t < valid_t:
                            if safe_token[t] == 0:
                                unsafe = T.float32(1)
                            for u in T.unroll(SIMT_COLS):
                                if column + u < valid_v:  # noqa: SIM102
                                    if not (
                                        T.abs(T.cast(vu[t, column + u], "float32"))
                                        <= 1099511627776.0
                                    ):
                                        unsafe = T.float32(1)
                    if T.warp_reduce_max(unsafe) == 0.0:
                        advance(
                            state,
                            nq,
                            nk,
                            ng,
                            strength,
                            qf,
                            kf,
                            vu,
                            yu,
                            valid_t,
                            valid_v,
                            lane,
                            column,
                            True,
                        )
                    else:
                        advance(
                            state,
                            nq,
                            nk,
                            ng,
                            strength,
                            qf,
                            kf,
                            vu,
                            yu,
                            valid_t,
                            valid_v,
                            lane,
                            column,
                            False,
                        )
                else:
                    advance(
                        state,
                        nq,
                        nk,
                        ng,
                        strength,
                        qf,
                        kf,
                        vu,
                        yu,
                        valid_t,
                        valid_v,
                        lane,
                        column,
                        False,
                    )
                for u in T.unroll(SIMT_COLS):
                    for j in T.unroll(RD):
                        if lane + j * 32 < DK and column + u < valid_v:
                            if VECTOR or native_v:
                                su[column + u, lane + j * 32] = state[u, j]
                            else:
                                su[lane + j * 32, column + u] = state[u, j]

    @T.macro
    def check_vector_range(su, vu, safe_token, warp_flags, tile_flag, valid_t):
        with T.SimtVF(threads=256):
            tx = T.get_thread_binding()
            unsafe = T.alloc_var("float32", init=0)
            for i in T.unroll(T.ceildiv(BV * BK, 256)):
                pos = i * 256 + tx
                # Keep TileLang bounds checks separate from the guarded reads.
                if pos < BV * BK:  # noqa: SIM102
                    if not (T.abs(su[pos // BK, pos % BK]) <= 1099511627776.0):
                        unsafe = T.float32(1)
            for i in T.unroll(T.ceildiv(CT * BV, 256)):
                pos = i * 256 + tx
                if pos < valid_t * BV:  # noqa: SIM102
                    if not (T.abs(T.cast(vu[pos // BV, pos % BV], "float32")) <= 1099511627776.0):
                        unsafe = T.float32(1)
            if tx < valid_t:  # noqa: SIM102
                if safe_token[tx] == 0:
                    unsafe = T.float32(1)
            unsafe = T.warp_reduce_max(unsafe)
            if tx % 32 == 0:
                warp_flags[tx // 32] = unsafe
            T.sync_threads()
            if tx == 0:
                combined = T.alloc_var("float32", init=0)
                for warp in T.unroll(8):
                    combined = T.max(combined, warp_flags[warp])
                tile_flag[0] = combined

    @T.macro
    def advance_vector(su, nq, nk, ng, strength, vu, yf, yu, valid_t):
        # Four columns keep eight FP32 vectors live across the token tile. Other
        # groups reuse the prepared inputs in UB, with no intervening GM stores.
        with T.SimdVF():
            full = T.simd.pset(32)
            first_lane = T.simd.update_mask(1, 32)
            for group in T.serial(BV // 4):
                lo = T.simd.alloc_local(4, "float32")
                hi = T.simd.alloc_local(4, "float32")
                for u in T.unroll(4):
                    col = group * 4 + u
                    lo[u] = T.simd.vld(su[col, 0])
                    hi[u] = T.simd.vld(su[col, 64])
                for token in T.serial(valid_t):
                    qlo = T.simd.vld(nq[token, 0])
                    qhi = T.simd.vld(nq[token, 64])
                    klo = T.simd.vld(nk[token, 0])
                    khi = T.simd.vld(nk[token, 64])
                    dlo = T.simd.vld(ng[token, 0])
                    dhi = T.simd.vld(ng[token, 64])
                    step = T.simd.vld(strength[token], dist="BRC_B32")
                    for u in T.unroll(4):
                        col = group * 4 + u
                        lo[u] = T.simd.vmul(lo[u], dlo)
                        hi[u] = T.simd.vmul(hi[u], dhi)
                        projection = T.simd.vadd(
                            T.simd.vcadd(T.simd.vmul(lo[u], klo), full),
                            T.simd.vcadd(T.simd.vmul(hi[u], khi), full),
                        )
                        value = T.simd.vcvt(
                            T.simd.vld(vu[token, col], dist="BRC_B16"), "float32", part=0
                        )
                        correction = T.simd.vsub(
                            T.simd.vmul(value, step), T.simd.vmul(T.simd.vdupv(projection), step)
                        )
                        T.simd.vmula(lo[u], klo, correction, full)
                        T.simd.vmula(hi[u], khi, correction, full)
                        answer = T.simd.vadd(
                            T.simd.vcadd(T.simd.vmul(lo[u], qlo), full),
                            T.simd.vcadd(T.simd.vmul(hi[u], qhi), full),
                        )
                        T.simd.vsts(yf[token, col], answer, first_lane, dist="ONEPT_B32")
                for u in T.unroll(4):
                    col = group * 4 + u
                    T.simd.vsts(su[col, 0], lo[u])
                    T.simd.vsts(su[col, 64], hi[u])
        with T.SimtVF(threads=256):
            for t, c in T.Parallel(CT, BV):
                if t < valid_t:
                    yu[t, c] = T.cast(yf[t, c], dtype)

    @T.prim_func
    def kernel(
        q: T.Tensor((B, S, H, DK), dtype),
        k: T.Tensor((B, S, H, DK), dtype),
        v: T.Tensor((B, S, HV, DV), dtype),
        g: T.Tensor((B, S, HV, DK), dtype),
        beta: T.Tensor((B, S, HV), dtype),
        initial: T.Tensor(state_shape, "float32"),
        offsets: T.Tensor((N + 1,), "int64"),
        a_log: T.Tensor((HV,), "float32"),
        bias: T.Tensor((HV * DK,), "float32"),
        output: T.Tensor((B, S, HV, DV), dtype),
        final: T.Tensor(state_shape, "float32"),
    ):
        with T.Kernel(NB) as block:
            qu = T.alloc_shared((CT, BK), dtype)
            ku = T.alloc_shared((CT, BK), dtype)
            gu = T.alloc_shared((CT, BK), dtype)
            vu = T.alloc_shared((CT, PV), dtype)
            yu = T.alloc_shared((CT, PV), dtype)
            bu = T.alloc_shared((CT,), dtype)
            su = T.alloc_shared(tile_shape, "float32")
            if VECTOR:
                yf = T.alloc_shared((CT, PV), "float32")
                warp_flags = T.alloc_shared((8,), "float32")
                tile_flag = T.alloc_shared((8,), "float32")
                T.annotate_buffer_versions({yf: 1, warp_flags: 1, tile_flag: 1})
            nq = T.alloc_shared((CT, BK), "float32")
            nk = T.alloc_shared((CT, BK), "float32")
            ng = T.alloc_shared((CT, BK), "float32")
            strength = T.alloc_shared((CT,), "float32")
            qf = T.alloc_shared((CT,), "float32")
            kf = T.alloc_shared((CT,), "float32")
            safe_token = T.alloc_shared((CT,), "int32")
            T.annotate_buffer_versions(
                {
                    qu: 1,
                    ku: 1,
                    gu: 1,
                    vu: 1,
                    yu: 1,
                    bu: 1,
                    su: 1,
                    nq: 1,
                    nk: 1,
                    ng: 1,
                    strength: 1,
                    qf: 1,
                    kf: 1,
                    safe_token: 1,
                }
            )
            for task_round in T.serial(T.ceildiv(TASKS, NB)):
                task = block + task_round * NB
                if task < TASKS:
                    seq = task // (HV * VT)
                    hv = task // VT % HV
                    h = hv // (HV // H)
                    voff = task % VT * BV
                    valid_v = T.min(BV, DV - voff)
                    row = T.alloc_var("int32", init=seq)
                    first = T.alloc_var("int32", init=0)
                    length = T.alloc_var("int32", init=S)
                    if packed:
                        row = 0
                        first = T.cast(offsets[seq], "int32")
                        length = T.cast(offsets[seq + 1], "int32") - first
                    if not has_state:
                        T.fill(su, 0.0)
                    elif native_v:
                        T.copy(initial[seq, hv, voff : voff + valid_v, 0:DK], su[0:valid_v, 0:DK])
                    elif VECTOR:
                        with T.SimtVF(threads=256):
                            for j, c in T.Parallel(DK, BV):
                                su[c, j] = initial[seq, hv, j, voff + c]
                    elif STATE_DMA:
                        T.copy(initial[seq, hv, 0:DK, voff : voff + valid_v], su[0:DK, 0:valid_v])
                    else:
                        with T.SimtVF(threads=256):
                            for j, c in T.Parallel(DK, BV):
                                if c < valid_v:
                                    if vfirst:
                                        su[j, c] = initial[seq, hv, voff + c, j]
                                    else:
                                        su[j, c] = initial[seq, hv, j, voff + c]
                    for tile in T.serial(T.ceildiv(length, CT)):
                        t0 = first + tile * CT
                        valid_t = T.min(CT, length - tile * CT)
                        T.copy(q[row, t0 : t0 + valid_t, h, 0:DK], qu[0:valid_t, 0:DK])
                        T.copy(k[row, t0 : t0 + valid_t, h, 0:DK], ku[0:valid_t, 0:DK])
                        T.copy(g[row, t0 : t0 + valid_t, hv, 0:DK], gu[0:valid_t, 0:DK])
                        T.copy(
                            v[row, t0 : t0 + valid_t, hv, voff : voff + valid_v],
                            vu[0:valid_t, 0:valid_v],
                        )
                        T.copy(beta[row, t0 : t0 + valid_t, hv], bu[0:valid_t])
                        prepare(
                            qu,
                            ku,
                            gu,
                            bu,
                            nq,
                            nk,
                            ng,
                            strength,
                            qf,
                            kf,
                            safe_token,
                            valid_t,
                            a_log,
                            bias,
                            hv,
                        )
                        if VECTOR:
                            check_vector_range(su, vu, safe_token, warp_flags, tile_flag, valid_t)
                            if tile_flag[0] == 0.0:
                                advance_vector(su, nq, nk, ng, strength, vu, yf, yu, valid_t)
                            else:
                                advance_simt(
                                    su,
                                    nq,
                                    nk,
                                    ng,
                                    strength,
                                    qf,
                                    kf,
                                    vu,
                                    yu,
                                    safe_token,
                                    valid_t,
                                    valid_v,
                                )
                        else:
                            advance_simt(
                                su,
                                nq,
                                nk,
                                ng,
                                strength,
                                qf,
                                kf,
                                vu,
                                yu,
                                safe_token,
                                valid_t,
                                valid_v,
                            )
                        T.copy(
                            yu[0:valid_t, 0:valid_v],
                            output[row, t0 : t0 + valid_t, hv, voff : voff + valid_v],
                        )
                    if native_v:
                        T.copy(su[0:valid_v, 0:DK], final[seq, hv, voff : voff + valid_v, 0:DK])
                    elif VECTOR:
                        with T.SimtVF(threads=256):
                            for j, c in T.Parallel(DK, BV):
                                final[seq, hv, j, voff + c] = su[c, j]
                    elif STATE_DMA:
                        T.copy(su[0:DK, 0:valid_v], final[seq, hv, 0:DK, voff : voff + valid_v])
                    else:
                        with T.SimtVF(threads=256):
                            for j, c in T.Parallel(DK, BV):
                                if c < valid_v:
                                    if vfirst:
                                        final[seq, hv, voff + c, j] = su[j, c]
                                    else:
                                        final[seq, hv, j, voff + c] = su[j, c]

    return kernel


def run(call, q, k, v, g, beta, h0, a_log, dt_bias, offsets, vector_cores):
    """Run the fused path on supported 128-wide state layouts."""
    if offsets is None:
        offsets = torch.empty(call.sequences + 1, device=q.device, dtype=torch.int64)
    output = torch.empty_like(v)
    final = torch.empty_like(h0)
    _kda_kernel(
        call.batch,
        call.seq_len,
        call.heads,
        call.value_heads,
        call.dim_k,
        call.dim_v,
        call.sequences,
        str(q.dtype).removeprefix("torch."),
        call.varlen,
        call.has_initial_state,
        call.state_v_first,
        call.l2norm,
        call.gate_in_kernel,
        call.has_dt_bias,
        call.lower_bound,
        call.beta_sigmoid,
        call.allow_neg_eigval,
        call.scale,
        vector_cores,
    )(q, k, v, g, beta, h0, offsets, a_log, dt_bias, output, final)
    return output, final
