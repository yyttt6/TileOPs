"""64-token WY blocks for normalized Ascend KDAFwdOp prefill.

Each chunk prepares decay-weighted operands once, independent of V partitioning.
BF16 or FP16 Cube operands feed FP32 accumulators. The inverse solve and the recurrent
state stay FP32. Neither the inverse nor state snapshots are stored in GM.
"""

# Target operator anchor for CI operator scope selection.
TARGET_OPERATOR = "KDAFwdOp"

import functools

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout

from tileops._kernels.ascend.linear_attention.kda_prefill import (
    ATTN_SCALE,
    BLOCK_T,
    DIM_K,
    chunk_origin,
    live_chunks,
    mma,
    owning_sequence,
    simd_zero_beta_tail,
    simd_zero_tail_rows,
    stage_pair_nz,
)


@T.macro
def _normalize(x):
    """Normalize both halves of each 128-channel row together in FP32."""
    with T.SimdVF():
        m = T.simd.pset(32)
        one = T.simd.vdup(T.float32(1.0), "float32", m)
        for row in T.serial(BLOCK_T):
            lo = T.simd.vcvt(T.simd.vld(x[row, 0], "UNPK_B16"), "float32")
            hi = T.simd.vcvt(T.simd.vld(x[row, 64], "UNPK_B16"), "float32")
            sq = T.simd.vadd(T.simd.vmul(lo, lo, m), T.simd.vmul(hi, hi, m), m)
            norm = T.simd.vdupv(T.simd.vcadd(sq, m), m)
            inv = T.simd.vdiv(one, T.simd.vsqrt(T.simd.vadds(norm, T.float32(1e-6), m), m), m)
            T.simd.vsts(
                x[row, 0], T.simd.vcvt(T.simd.vmul(lo, inv, m), x.dtype), m, dist="PK_B32"
            )
            T.simd.vsts(
                x[row, 64], T.simd.vcvt(T.simd.vmul(hi, inv, m), x.dtype), m, dist="PK_B32"
            )


@T.macro
def _causal_scores(q, k, gates, scores, span, softplus, first, last):
    """Repair affected rows without forming positive exponents.

    Softplus prefixes are bounded. For unrestricted external log decays,
    avoid cancellation after a reset by multiplying from the diagonal.
    """
    with T.SimdVF():
        m = T.simd.pset(32)
        one = T.simd.pset(32, "PAT_VL1")
        for i in T.serial(first, last):
            if not softplus:
                weight = T.simd.alloc_local(2, "float32")
                for part in (0, 1):
                    weight[part] = T.simd.vdup(T.float32(1.0), "float32", m)
            for distance in T.serial(i + 1):
                j = i - distance
                kk = T.simd.alloc_local(2, "float32")
                qk = T.simd.alloc_local(2, "float32")
                for part in (0, 1):
                    col = part * 64
                    kj = T.simd.vcvt(T.simd.vld(k[j, col], "UNPK_B16"), "float32")
                    if softplus:
                        # These prefixes are bounded even after a complete reset.
                        gap = T.simd.vsub(T.simd.vld(gates[i, col]), T.simd.vld(gates[j, col]), m)
                        kjw = T.simd.vmul(kj, T.simd.vexp(gap, m), m)
                    else:
                        kjw = T.simd.vmul(kj, weight[part], m)
                    ki = T.simd.vcvt(T.simd.vld(k[i, col], "UNPK_B16"), "float32")
                    qi = T.simd.vcvt(T.simd.vld(q[i, col], "UNPK_B16"), "float32")
                    kk[part] = T.simd.vmul(ki, kjw, m)
                    qk[part] = T.simd.vmul(qi, kjw, m)
                    if not softplus:
                        gj = T.simd.vcvt(T.simd.vld(gates[j, col], "UNPK_B16"), "float32")
                        weight[part] = T.simd.vmul(weight[part], T.simd.vexp(gj, m), m)
                row = i + (i // span) * span
                T.simd.vsts(
                    scores[row, j],
                    T.simd.vcadd(T.simd.vadd(kk[0], kk[1], m), m),
                    one,
                    dist="ONEPT_B32",
                )
                T.simd.vsts(
                    scores[row + span, j],
                    T.simd.vcadd(T.simd.vadd(qk[0], qk[1], m), m),
                    one,
                    dist="ONEPT_B32",
                )


@T.macro
def _solve(scores, beta, work, pair, span):
    """Solve (I + diag(beta) tril(KK, -1)) X = diag(beta) in FP32.

    Four rows share each previously solved row. Only the small diagonal
    block needs sequential substitution before the next group can start.
    """
    with T.SimdVF():
        m = T.simd.pset(32)
        cols = T.simd.vci(T.int32(0), "int32")
        zero = T.simd.vdup(T.float32(0.0), "float32", m)
        for i in T.serial(BLOCK_T):
            row = i + (i // span) * span
            b = T.simd.vcvt(T.simd.vld(beta[i], "BRC_B16"), "float32")
            lower = T.simd.vcmps(cols, i, m, op="lt")
            a = T.simd.vsel(T.simd.vld(scores[row, 0]), zero, lower)
            T.simd.vsts(work[1, i, 0], T.simd.vmul(a, T.simd.vsub(zero, b, m), m), m)
            causal = T.simd.vcmps(cols, i, m, op="le")
            att = T.simd.vsel(T.simd.vld(scores[row + span, 0]), zero, causal)
            T.simd.vsts(pair[1, i, 0], T.simd.vcvt(att, pair.dtype), m, dist="PK_B32")
        T.simd.mem_bar("VST_VLD")
        for group in T.serial(BLOCK_T // 4):
            start = group * 4
            acc = T.simd.alloc_local(4, "float32")
            for u in (0, 1, 2, 3):
                diag = T.simd.vcmps(cols, start + u, m, op="eq")
                b = T.simd.vcvt(T.simd.vld(beta[start + u], "BRC_B16"), "float32")
                acc[u] = T.simd.vsel(b, zero, diag)
            for j in T.serial(start):
                prev = T.simd.vld(work[0, j, 0])
                for u in (0, 1, 2, 3):
                    T.simd.vmula(acc[u], prev, T.simd.vld(work[1, start + u, j], "BRC_B32"), m)
            # Expand both indices at construction time. A nested T.unroll
            # with a symbolic accumulator index can drop earlier terms.
            for t in (0, 1, 2):
                for u in (1, 2, 3):
                    if u > t:
                        fac = T.simd.vld(work[1, start + u, start + t], "BRC_B32")
                        T.simd.vmula(acc[u], acc[t], fac, m)
            for u in (0, 1, 2, 3):
                T.simd.vsts(work[0, start + u, 0], acc[u], m)
                T.simd.vsts(
                    pair[0, start + u, 0], T.simd.vcvt(acc[u], pair.dtype), m, dist="PK_B32"
                )
            T.simd.mem_bar("VST_VLD")


def _prepare(heads, sequences, gate_mode, cores, dtype, ragged, has_bias):
    """One AIV per head, one AIC per pair. Pack partial chunks only in scratch."""
    count_chunks = live_chunks(sequences)
    owner = owning_sequence(sequences)
    origin = chunk_origin(sequences)
    raw = gate_mode != "given"
    softplus = gate_mode == "softplus"
    fp16 = dtype == "float16"
    span = 8 if softplus else 32
    score_rows = span * 2
    peak_limit = 160.0 if softplus else (0.7 if fp16 else 5.0)

    @T.macro
    def prepare(Q, K, V, G, Beta, ALog, Bias, Cu, P, Att, D, att_plane=0, decay_base=0):
        with T.MixedKernel(cores, sids=2) as (bx, sid):
            q = T.alloc_shared((64, 128), dtype)
            k = T.alloc_shared((64, 128), dtype)
            gates = T.alloc_shared((64, 128), dtype)
            beta = T.alloc_shared((64,), dtype)
            rate = T.alloc_shared((8,), "float32")
            bias = T.alloc_shared((128,), "float32")
            peak = T.alloc_shared((8,), "float32")
            prefix = T.alloc_shared((64, 128), "float32")
            scores = T.alloc_shared((128, 64), "float32")
            up = T.alloc_shared((64, 128), dtype)
            down = T.alloc_shared((64, 128), dtype)
            nz_a = T.alloc_shared((score_rows + 1, 128), dtype)
            nz_b = T.alloc_shared((65, 128), dtype)
            nz_x = T.alloc_shared((65, 64), dtype)
            T.annotate_layout(
                {
                    nz_a: make_ascend_compact_nz_layout(nz_a),
                    nz_b: make_ascend_compact_nz_layout(nz_b),
                    nz_x: make_ascend_compact_nz_layout(nz_x),
                }
            )
            # Once the projections are scaled, reuse the prefix for the solve
            # and the left operand of the score GEMM for X and causal QK.
            work = T.view(prefix, (2, 64, 64), dtype="float32")
            pair = T.view(up, (2, 64, 64), dtype=dtype)
            a0 = T.alloc_l1((score_rows, 128), dtype)
            a1 = T.alloc_l1((score_rows, 128), dtype)
            b0 = T.alloc_l1((64, 128), dtype)
            b1 = T.alloc_l1((64, 128), dtype)
            x0 = T.alloc_l1((64, 64), dtype)
            x1 = T.alloc_l1((64, 64), dtype)
            a_l0 = T.alloc_l0a((score_rows, 128), dtype)
            b_l0 = T.alloc_l0b((64, 128), dtype)
            x_l0 = T.alloc_l0a((64, 64), dtype)
            rhs = T.alloc_l0b((128, 64), dtype)
            c0 = T.alloc_l0c((score_rows, 64), "float32")
            c1 = T.alloc_l0c((64, 128), "float32")
            T.annotate_buffer_versions(
                {
                    q: 1,
                    k: 1,
                    gates: 1,
                    beta: 1,
                    rate: 1,
                    bias: 1,
                    peak: 1,
                    prefix: 1,
                    scores: 1,
                    up: 1,
                    down: 1,
                    nz_a: 1,
                    nz_b: 1,
                    nz_x: 1,
                    a0: 1,
                    a1: 1,
                    b0: 1,
                    b1: 1,
                    x0: 1,
                    x1: 1,
                    a_l0: 1,
                    b_l0: 1,
                    x_l0: 1,
                    rhs: 1,
                    c0: 1,
                    c1: 1,
                }
            )
            if ragged:
                jobs = count_chunks(Cu) * (heads // 2)
            else:
                jobs = (Q.shape[1] // BLOCK_T) * (heads // 2)
            for step in T.serial((jobs - bx + cores - 1) // cores):
                job = step * cores + bx
                chunk = job // (heads // 2)
                base = chunk * BLOCK_T
                h0 = (job % (heads // 2)) * 2
                h1 = h0 + 1
                h = h0 + sid
                if ragged:
                    seq = owner(Cu, chunk)
                    src = T.cast(Cu[seq], "int32") + (chunk - origin(Cu, seq)) * BLOCK_T
                    rows = T.min(BLOCK_T, T.cast(Cu[seq + 1], "int32") - src)
                    T.copy(Q[0, src : src + rows, h, :], q[:rows, :])
                    T.copy(K[0, src : src + rows, h, :], k[:rows, :])
                    T.copy(G[0, src : src + rows, h, :], gates[:rows, :])
                    T.copy(Beta[0, src : src + rows, h], beta[:rows])
                    if rows < BLOCK_T:
                        simd_zero_tail_rows(q, rows)
                        simd_zero_tail_rows(k, rows)
                        simd_zero_tail_rows(gates, rows)
                        simd_zero_beta_tail(beta, rows)
                else:
                    T.copy(Q[0, base : base + 64, h, :], q)
                    T.copy(K[0, base : base + 64, h, :], k)
                    T.copy(G[0, base : base + 64, h, :], gates)
                    T.copy(Beta[0, base : base + 64, h], beta)
                if raw:
                    T.copy(ALog[h : h + 1], rate[:1])
                    if has_bias:
                        T.copy(Bias[h * 128 : (h + 1) * 128], bias)
                _normalize(q)
                _normalize(k)
                with T.SimdVF():
                    m = T.simd.pset(32)
                    run = T.simd.alloc_local(2, "float32")
                    largest = T.simd.alloc_local(1, "float32")
                    zero = T.simd.vdup(T.float32(0.0), "float32", m)
                    largest[0] = zero
                    run[0] = zero
                    run[1] = zero
                    if softplus:
                        log_rate = T.simd.vld(rate[0], "BRC_B32")
                    elif raw:
                        r = T.simd.vexp(T.simd.vld(rate[0], "BRC_B32"), m)
                        neg = T.simd.vsub(zero, r, m)
                    for i in T.serial(64):
                        for part in (0, 1):
                            col = part * 64
                            g = T.simd.vcvt(T.simd.vld(gates[i, col], "UNPK_B16"), "float32")
                            if raw:
                                if has_bias:
                                    z = T.simd.vadd(g, T.simd.vld(bias[col]), m)
                                else:
                                    z = g
                                if softplus:
                                    # log(softplus(z)) keeps a large rate times a tiny
                                    # tail finite. Below -8 its correction is -exp(z)/2
                                    # with an O(exp(2*z)) remainder below one FP32 ulp.
                                    mag = T.simd.vabs(z, m)
                                    e = T.simd.vexp(T.simd.vsub(zero, mag, m), m)
                                    tail = T.simd.vadd(z, T.simd.vmuls(e, T.float32(-0.5), m), m)
                                    sp = T.simd.vadd(
                                        T.simd.vmax(zero, z, m),
                                        T.simd.vln(T.simd.vadds(e, T.float32(1.0), m), m),
                                        m,
                                    )
                                    regular = T.simd.vln(T.simd.vmaxs(sp, T.float32(1e-6), m), m)
                                    log_sp = T.simd.vsel(
                                        tail, regular, T.simd.vcmps(z, T.float32(-8.0), m, op="lt")
                                    )
                                    # exp(-104) already rounds to zero in FP32. Bound
                                    # the log step at ln(104) before exponentiating
                                    # so later differences survive a reset.
                                    power = T.simd.vmins(
                                        T.simd.vadd(log_rate, log_sp, m), T.float32(4.6443909), m
                                    )
                                    log_g = T.simd.vsub(zero, T.simd.vexp(power, m), m)
                                else:
                                    denom = T.simd.vadds(
                                        T.simd.vexp(T.simd.vmul(z, neg, m), m), T.float32(1.0), m
                                    )
                                    log_g = T.simd.vsel(
                                        T.simd.vdup(T.float32(-2.5), "float32", m),
                                        T.simd.vdiv(
                                            T.simd.vdup(T.float32(-5.0), "float32", m), denom, m
                                        ),
                                        T.simd.vcmps(z, T.float32(0.0), m, op="eq"),
                                    )
                            else:
                                log_g = g
                                largest[0] = T.simd.vmax(largest[0], T.simd.vsub(zero, g, m), m)
                            if raw and ragged:
                                # A padded raw zero is not a neutral log decay.
                                live = T.simd.vcmps(T.simd.vdup(i, "int32", m), rows, m, op="lt")
                                log_g = T.simd.vsel(log_g, zero, live)
                            run[part] = T.simd.vadd(run[part], log_g, m)
                            T.simd.vsts(prefix[i, col], run[part], m)
                    if softplus:
                        T.simd.mem_bar("VST_VLD")
                        first = T.simd.pset(32, "PAT_VL1")
                        for group in T.serial(BLOCK_T // span):
                            largest[0] = zero
                            lo = group * span
                            hi = lo + span - 1
                            for col in (0, 64):
                                delta = T.simd.vsub(
                                    T.simd.vld(prefix[lo, col]), T.simd.vld(prefix[hi, col]), m
                                )
                                largest[0] = T.simd.vmax(largest[0], delta, m)
                            T.simd.vsts(
                                peak[group], T.simd.vcmax(largest[0], m), first, dist="ONEPT_B32"
                            )
                    elif not raw:
                        first = T.simd.pset(32, "PAT_VL1")
                        T.simd.vsts(peak[0], T.simd.vcmax(largest[0], m), first, dist="ONEPT_B32")

                if softplus:
                    simd_zero_tail_rows(down, 0)
                # Softplus needs a per-channel midpoint in log space. A span
                # of 160 nats then costs at most exp(80) on either operand.
                # [K; Q] @ K.T computes both scores with one shared RHS.
                for group in T.serial(BLOCK_T // span):
                    start = group * span
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        if softplus or fp16:
                            centers = T.simd.alloc_local(2, "float32")
                            for side in (0, 1):
                                if softplus:
                                    left = T.simd.vld(prefix[start, side * 64])
                                    right = T.simd.vld(prefix[start + span - 1, side * 64])
                                else:
                                    left = T.simd.vld(prefix[start + 15, side * 64])
                                    right = T.simd.vld(prefix[start + 16, side * 64])
                                centers[side] = T.simd.vmuls(
                                    T.simd.vadd(left, right, m), T.float32(0.5), m
                                )
                        for i in T.serial(span):
                            row = start + i
                            for col in (0, 64):
                                if softplus or fp16:
                                    center = centers[col // 64]
                                else:
                                    center = T.simd.vld(prefix[start + 16, col])
                                gap = T.simd.vsub(T.simd.vld(prefix[row, col]), center, m)
                                if softplus:
                                    gap = T.simd.vmins(gap, T.float32(80.0), m)
                                elif fp16:
                                    gap = T.simd.vmins(gap, T.float32(11.0), m)
                                factor = T.simd.vexp(gap, m)
                                qi = T.simd.vcvt(T.simd.vld(q[row, col], "UNPK_B16"), "float32")
                                ki = T.simd.vcvt(T.simd.vld(k[row, col], "UNPK_B16"), "float32")
                                T.simd.vsts(
                                    up[i, col],
                                    T.simd.vcvt(T.simd.vmul(ki, factor, m), dtype),
                                    m,
                                    dist="PK_B32",
                                )
                                T.simd.vsts(
                                    up[i + span, col],
                                    T.simd.vcvt(T.simd.vmul(qi, factor, m), dtype),
                                    m,
                                    dist="PK_B32",
                                )
                        zero = T.simd.vdup(T.float32(0.0), "float32", m)
                        # Future columns are discarded by both triangular masks.
                        # Grow the softplus RHS by one strip per iteration.
                        if softplus:
                            end = start + span
                        else:
                            end = 64
                        for i in T.serial(end):
                            if not softplus:
                                valid = T.simd.vcmps(
                                    T.simd.vdup(i, "int32", m), start + span, m, op="lt"
                                )
                            for col in (0, 64):
                                if softplus or fp16:
                                    center = centers[col // 64]
                                else:
                                    center = T.simd.vld(prefix[start + 16, col])
                                gap = T.simd.vsub(center, T.simd.vld(prefix[i, col]), m)
                                ki = T.simd.vcvt(T.simd.vld(k[i, col], "UNPK_B16"), "float32")
                                if softplus:
                                    gap = T.simd.vmins(gap, T.float32(80.0), m)
                                elif fp16:
                                    gap = T.simd.vmins(gap, T.float32(11.0), m)
                                if softplus:
                                    gap_in = gap
                                else:
                                    gap_in = T.simd.vsel(gap, zero, valid)
                                scaled = T.simd.vmul(ki, T.simd.vexp(gap_in, m), m)
                                T.simd.vsts(
                                    down[i, col], T.simd.vcvt(scaled, dtype), m, dist="PK_B32"
                                )
                    stage_pair_nz(
                        sid,
                        up[:score_rows, :],
                        nz_a[:score_rows, :],
                        down,
                        nz_b[:64, :],
                        a0,
                        b0,
                        a1,
                        b1,
                    )
                    dest = group * score_rows
                    mma(a0, b0, a_l0, b_l0, c0)
                    with T.Task():
                        T.copy(c0, scores[dest : dest + score_rows, :], sub_blockid=0)
                    mma(a1, b1, a_l0, b_l0, c0)
                    with T.Task():
                        T.copy(c0, scores[dest : dest + score_rows, :], sub_blockid=1)
                # Keep the scalar UB read out of the bounded specialization.
                if softplus:
                    # Repair only the strip that exceeded the BF16 range.
                    for group in T.serial(BLOCK_T // span):
                        if peak[group] > peak_limit:
                            _causal_scores(
                                q, k, prefix, scores, span, True, group * span, (group + 1) * span
                            )
                elif not raw:
                    # A half-step FP16 anchor spans at most 15.5 steps.
                    if peak[0] > peak_limit:
                        _causal_scores(q, k, gates, scores, span, False, 0, BLOCK_T)
                with T.SimdVF():
                    m = T.simd.pset(32)
                    # For unrestricted gates form the suffix in reverse. Subtracting
                    # two prefixes after an enormous decay can lose the suffix.
                    if not raw:
                        suffix = T.simd.alloc_local(2, "float32")
                        for part in (0, 1):
                            suffix[part] = T.simd.vdup(T.float32(1.0), "float32", m)
                    for t in T.serial(64):
                        i = 63 - t
                        for part in (0, 1):
                            col = part * 64
                            cur = T.simd.vld(prefix[i, col])
                            f = T.simd.vexp(cur, m)
                            qi = T.simd.vcvt(T.simd.vld(q[i, col], "UNPK_B16"), "float32")
                            ki = T.simd.vcvt(T.simd.vld(k[i, col], "UNPK_B16"), "float32")
                            if raw:
                                last = T.simd.vld(prefix[63, col])
                                bwd = T.simd.vexp(T.simd.vsub(last, cur, m), m)
                                carry = T.simd.vmul(ki, bwd, m)
                            else:
                                carry = T.simd.vmul(ki, suffix[part], m)
                                g = T.simd.vcvt(T.simd.vld(gates[i, col], "UNPK_B16"), "float32")
                                suffix[part] = T.simd.vmul(suffix[part], T.simd.vexp(g, m), m)
                            T.simd.vsts(
                                q[i, col],
                                T.simd.vcvt(T.simd.vmul(qi, f, m), dtype),
                                m,
                                dist="PK_B32",
                            )
                            T.simd.vsts(
                                k[i, col],
                                T.simd.vcvt(T.simd.vmul(ki, f, m), dtype),
                                m,
                                dist="PK_B32",
                            )
                            T.simd.vsts(down[i, col], T.simd.vcvt(carry, dtype), m, dist="PK_B32")
                    for col in (0, 64):
                        T.simd.vsts(bias[col], T.simd.vexp(T.simd.vld(prefix[63, col]), m), m)
                T.copy(q, P[2, base : base + 64, h, :])
                T.copy(down, P[3, base : base + 64, h, :])
                T.copy(bias, D[decay_base + chunk, h, :])
                _solve(scores, beta, work, pair, span)
                T.copy(pair[1, :, :], Att[att_plane, base : base + 64, h, :])
                # X remains in L1 for both W = X @ K_g and U = X @ V.
                stage_pair_nz(sid, pair[0, :, :], nz_x[:64, :], k, nz_b[:64, :], x0, b0, x1, b1)
                mma(x0, b0, x_l0, rhs, c1, transpose_b=True)
                T.copy(c1, P[0, base : base + 64, h0, :])
                mma(x1, b1, x_l0, rhs, c1, transpose_b=True)
                T.copy(c1, P[0, base : base + 64, h1, :])
                if ragged:
                    # K has been consumed. Reuse its UB and NZ scratch to pad V.
                    T.copy(V[0, src : src + rows, h, :], k[:rows, :])
                    if rows < BLOCK_T:
                        simd_zero_tail_rows(k, rows)
                    T.copy(k, nz_b[:64, :])
                    if sid == 0:
                        T.copy(nz_b[:64, :], b0)
                    else:
                        T.copy(nz_b[:64, :], b1)
                else:
                    T.copy(V[0, base : base + 64, h0, :], b0)
                    T.copy(V[0, base : base + 64, h1, :], b1)
                mma(x0, b0, x_l0, rhs, c1, transpose_b=True)
                T.copy(c1, P[1, base : base + 64, h0, :])
                mma(x1, b1, x_l0, rhs, c1, transpose_b=True)
                T.copy(c1, P[1, base : base + 64, h1, :])

    return prepare


def _scan(heads, sequences, cores, packed, initial, width, dtype, ragged):
    """Update the FP32 state and emit the same block without state snapshots."""
    origin = chunk_origin(sequences)
    tiles = DIM_K // width
    jobs = sequences * heads * tiles
    grid = min(cores, jobs)

    @T.macro
    def scan(P, Att, D, H0, Cu, O, HT, att_plane=0, decay_base=0):
        tokens = P.shape[1]
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            carried = T.alloc_shared((64, width), "float32")
            native = T.alloc_shared((64, width), dtype)
            u = T.alloc_shared((32, width), dtype)
            residual = T.alloc_shared((32, width), dtype)
            proj = T.alloc_shared((32, width), "float32")
            cross = T.alloc_shared((32, width), "float32")
            local = T.alloc_shared((32, width), "float32")
            out = T.alloc_shared((32, width), dtype)
            update = T.alloc_shared((64, width), "float32")
            decay = T.alloc_shared((64,), "float32")
            s1 = T.alloc_l1((128, width), dtype)
            w1 = T.alloc_l1((64, 128), dtype)
            q1 = T.alloc_l1((64, 128), dtype)
            k1 = T.alloc_l1((64, 128), dtype)
            a1 = T.alloc_l1((64, 64), dtype)
            r1 = T.alloc_l1((64, width), dtype)
            wa = T.alloc_l0a((64, 128), dtype)
            ka = T.alloc_l0a((128, 64), dtype)
            aa = T.alloc_l0a((64, 64), dtype)
            sb = T.alloc_l0b((width, 128), dtype)
            rb = T.alloc_l0b((width, 64), dtype)
            y0 = T.alloc_l0c((64, width), "float32")
            z0 = T.alloc_l0c((128, width), "float32")
            for step in T.serial((jobs - bx + grid - 1) // grid):
                job = bx + step * grid
                seq = job // (heads * tiles)
                h = job // tiles % heads
                v0 = job % tiles * width
                if ragged:
                    bos = T.cast(Cu[seq], "int32")
                    eos = T.cast(Cu[seq + 1], "int32")
                    start = origin(Cu, seq)
                    end = start + (eos - bos + BLOCK_T - 1) // BLOCK_T
                elif packed:
                    start = T.cast(Cu[seq], "int32") // 64
                    end = T.cast(Cu[seq + 1], "int32") // 64
                else:
                    start = seq * (tokens // sequences // 64)
                    end = (seq + 1) * (tokens // sequences // 64)
                if initial:
                    T.dual_copy(H0[seq, h, :, v0 : v0 + width], carried)
                else:
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0.0), "float32", m)
                        for i in T.serial(64):
                            for p in T.unroll(width // 64):
                                T.simd.vsts(carried[i, p * 64], zero, m)
                for block in T.serial(start, end):
                    base = block * 64
                    row = base + sid * 32
                    T.copy(P[0, base : base + 64, h, :], w1)
                    T.copy(P[2, base : base + 64, h, :], q1)
                    T.copy(P[3, base : base + 64, h, :], k1)
                    T.copy(Att[att_plane, base : base + 64, h, :], a1)
                    T.copy(D[decay_base + block, h, sid * 64 : sid * 64 + 64], decay)
                    T.copy(P[1, row : row + 32, h, v0 : v0 + width], u)
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        for i in T.serial(64):
                            for p in T.unroll(width // 64):
                                x = T.simd.vld(carried[i, p * 64])
                                T.simd.vsts(
                                    native[i, p * 64], T.simd.vcvt(x, dtype), m, dist="PK_B32"
                                )
                    T.dual_copy(native, s1)
                    T.copy(s1, sb, transpose=True)
                    T.copy(w1, wa)
                    T.gemm(wa, sb, y0, transpose_B=True, clear_accum=True)
                    T.dual_copy(y0, proj)
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        for i in T.serial(32):
                            for p in T.unroll(width // 64):
                                value = T.simd.vcvt(T.simd.vld(u[i, p * 64], "UNPK_B16"), "float32")
                                diff = T.simd.vsub(value, T.simd.vld(proj[i, p * 64]), m)
                                T.simd.vsts(
                                    residual[i, p * 64], T.simd.vcvt(diff, dtype), m, dist="PK_B32"
                                )
                    # Both projections consume exactly the same entry state.
                    T.copy(q1, wa)
                    T.gemm(wa, sb, y0, transpose_B=True, clear_accum=True)
                    T.dual_copy(y0, cross)
                    T.dual_copy(residual, r1)
                    T.copy(r1, rb, transpose=True)
                    T.copy(k1, ka, transpose=True)
                    T.gemm(ka, rb, z0, transpose_B=True, clear_accum=True)
                    T.dual_copy(z0, update)
                    T.copy(a1, aa)
                    T.gemm(aa, rb, y0, transpose_B=True, clear_accum=True)
                    T.dual_copy(y0, local)
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        for i in T.serial(64):
                            d = T.simd.vld(decay[i], "BRC_B32")
                            for p in T.unroll(width // 64):
                                old = T.simd.vmul(d, T.simd.vld(carried[i, p * 64]), m)
                                updated = T.simd.vadd(old, T.simd.vld(update[i, p * 64]), m)
                                T.simd.vsts(carried[i, p * 64], updated, m)
                        for i in T.serial(32):
                            for p in T.unroll(width // 64):
                                inner = T.simd.vld(local[i, p * 64])
                                outer = T.simd.vld(cross[i, p * 64])
                                y = T.simd.vmuls(
                                    T.simd.vadd(inner, outer, m), T.float32(ATTN_SCALE), m
                                )
                                T.simd.vsts(out[i, p * 64], T.simd.vcvt(y, dtype), m, dist="PK_B32")
                    if ragged:
                        dst = bos + (block - start) * BLOCK_T + sid * 32
                        if dst < eos:
                            valid = T.min(32, eos - dst)
                            T.copy(out[:valid, :], O[0, dst : dst + valid, h, v0 : v0 + width])
                    else:
                        T.copy(out, O[0, row : row + 32, h, v0 : v0 + width])
                T.dual_copy(carried, HT[seq, h, :, v0 : v0 + width])

    return scan


@functools.lru_cache(maxsize=64)
def _compile_prepare(heads, sequences, gate_mode, cores, dtype, ragged, has_bias):
    tokens = T.dynamic("tokens")
    chunks = tokens // BLOCK_T
    shape = (1, tokens, heads, DIM_K)
    # sum(ceil(length / 64)) <= floor(tokens / 64) + sequences.
    padded = tokens + sequences * BLOCK_T if ragged else tokens
    # P[0:4] holds W, U, QG and KG respectively. Keep each plane contiguous
    # and allocate them together to reduce dispatch overhead on short packs.
    scratch = (4, padded, heads, DIM_K)
    body = _prepare(heads, sequences, gate_mode, cores, dtype, ragged, has_bias)

    @T.prim_func
    def prepare(
        Q: T.Tensor(shape, dtype),
        K: T.Tensor(shape, dtype),
        V: T.Tensor(shape, dtype),
        G: T.Tensor(shape, dtype),
        Beta: T.Tensor((1, tokens, heads), dtype),
        ALog: T.Tensor((heads,), "float32"),
        Bias: T.Tensor((heads * DIM_K,), "float32"),
        Cu: T.Tensor((sequences + 1,), "int64"),
        P: T.Tensor(scratch, dtype),
        Att: T.Tensor((1, padded, heads, BLOCK_T), dtype),
        D: T.Tensor((chunks + sequences, heads, DIM_K), "float32"),
    ):
        body(Q, K, V, G, Beta, ALog, Bias, Cu, P, Att, D)

    return tilelang.compile(prepare, target="ascend", out_idx=[-3, -2, -1])


def _scan_width(heads, sequences, cores):
    # Split V only when independent head walks would occupy less than half the AICs.
    return 128 if heads * sequences * 2 >= cores else 64


@functools.lru_cache(maxsize=64)
def _compile_scan(heads, sequences, cores, packed, initial, dtype, ragged):
    tokens = T.dynamic("tokens")
    full = (4, tokens, heads, DIM_K)
    state_shape = (sequences, heads, DIM_K, DIM_K)
    real_tokens = tokens - sequences * BLOCK_T if ragged else tokens
    width = _scan_width(heads, sequences, cores)
    body = _scan(heads, sequences, cores, packed, initial, width, dtype, ragged)

    @T.prim_func
    def scan(
        P: T.Tensor(full, dtype),
        Att: T.Tensor((1, tokens, heads, BLOCK_T), dtype),
        D: T.Tensor((real_tokens // BLOCK_T + sequences, heads, DIM_K), "float32"),
        H0: T.Tensor(state_shape, "float32"),
        Cu: T.Tensor((sequences + 1,), "int64"),
        O: T.Tensor((1, real_tokens, heads, DIM_K), dtype),
        HT: T.Tensor(state_shape, "float32"),
    ):
        body(P, Att, D, H0, Cu, O, HT)

    return tilelang.compile(scan, target="ascend", out_idx=[-2, -1])


def _pack_layout(tokens, sequences, heads):
    # Each sequence contributes at most BLOCK_T - 1 unused rows to a whole
    # number of blocks. Use the same bound for allocation and dynamic indexing.
    chunks = (tokens + sequences * (BLOCK_T - 1)) // BLOCK_T
    padded = chunks * BLOCK_T
    return padded, (5 * padded // 2, heads, DIM_K)


@functools.lru_cache(maxsize=64)
def _compile_short_pack(heads, sequences, gate_mode, cores, initial, has_bias):
    """Launch the same two kernels in order without returning scratch to Python."""
    dtype = "bfloat16"
    tokens = T.dynamic("tokens")
    shape = (1, tokens, heads, DIM_K)
    state_shape = (sequences, heads, DIM_K, DIM_K)
    padded, scratch_shape = _pack_layout(tokens, sequences, heads)
    width = _scan_width(heads, sequences, cores)
    prepare = _prepare(heads, sequences, gate_mode, cores, dtype, True, has_bias)
    scan = _scan(heads, sequences, cores, True, initial, width, dtype, True)

    @T.prim_func
    def packed(
        Q: T.Tensor(shape, dtype),
        K: T.Tensor(shape, dtype),
        V: T.Tensor(shape, dtype),
        G: T.Tensor(shape, dtype),
        Beta: T.Tensor((1, tokens, heads), dtype),
        H0: T.Tensor(state_shape, "float32"),
        ALog: T.Tensor((heads,), "float32"),
        Bias: T.Tensor((heads * DIM_K if has_bias else heads,), "float32"),
        Cu: T.Tensor((sequences + 1,), "int64"),
        Scratch: T.Tensor(scratch_shape, "float32"),
        O: T.Tensor(shape, dtype),
        HT: T.Tensor(state_shape, "float32"),
    ):
        # One allocation, viewed as five 128-wide or ten 64-wide BF16 planes.
        # W/U/QG/KG fill planes 0..3. Plane 4 holds Att and FP32 decay.
        P = T.view(Scratch, (5, padded, heads, DIM_K), dtype=dtype)
        Att = T.view(Scratch, (10, padded, heads, BLOCK_T), dtype=dtype)
        # Four 64-wide BF16 rows occupy one 128-wide FP32 row.
        att_plane = 8
        decay_base = (att_plane + 1) * padded // 4
        prepare(Q, K, V, G, Beta, ALog, Bias, Cu, P, Att, Scratch, att_plane, decay_base)
        scan(P, Att, Scratch, H0, Cu, O, HT, att_plane, decay_base)

    return tilelang.compile(packed, target="ascend", out_idx=[-2, -1])


def _gate_mode(c):
    if not c.gate_in_kernel:
        return "given"
    return "softplus" if c.lower_bound is None else "bounded"


def build_short_pack(c, cores):
    """Bind a joint launch only if even the worst padding fits one prepare wave."""
    padded, scratch_shape = _pack_layout(c.seq_len, c.sequences, c.heads)
    if (padded // BLOCK_T) * (c.heads // 2) > cores:
        return None
    fn = _compile_short_pack(
        c.heads, c.sequences, _gate_mode(c), cores, c.has_initial_state, c.has_dt_bias
    )

    def launch(q, k, v, g, beta, h0, a, bias, offsets):
        # Scratch belongs to this call and stream. No bias means its unused
        # read-only slot can take ALog without allocating another tensor.
        scratch = h0.new_empty(scratch_shape)
        return fn(q, k, v, g, beta, h0, a, a if bias is None else bias, offsets, scratch)

    return launch


def run(c, q, k, v, g, beta, h0, a, bias, offsets, cores, ragged):
    """Run WY without fetching NPU offsets or caching input-dependent metadata."""
    dtype = "float16" if c.dtype == torch.float16 else "bfloat16"
    gate_mode = _gate_mode(c)
    prepare = _compile_prepare(
        c.heads, c.sequences, gate_mode, cores, dtype, ragged, c.has_dt_bias
    )
    scan = _compile_scan(
        c.heads, c.sequences, cores, c.varlen, c.has_initial_state, dtype, ragged
    )
    if offsets is None:
        offsets = torch.empty(c.batch + 1, dtype=torch.int64, device=q.device)
    if c.batch == 1:
        parts = prepare(q, k, v, g, beta, a, bias, offsets)
    else:
        shape = (1, c.batch * c.seq_len, c.heads, c.dim_k)
        parts = prepare(
            q.view(shape),
            k.view(shape),
            v.view(shape),
            g.view(shape),
            beta.view(shape[:-1]),
            a,
            bias,
            offsets,
        )
    out, final = scan(*parts, h0, offsets)
    return (out if c.batch == 1 else out.view_as(v)), final
