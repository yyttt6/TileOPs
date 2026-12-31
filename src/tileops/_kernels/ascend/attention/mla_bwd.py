"""Streaming MLA backward for rectangular, fixed or ragged requests."""

import functools
import math

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout

from tileops._kernels.ascend.attention.gqa_dense_bwd import _row_stats
from tileops._kernels.ascend.attention.gqa_varlen import (
    _layout,
    _pack,
    _unpack_attention,
)
from tileops._kernels.attention.call_spec import (
    MLADenseBwdInterface,
    MLAVarlenBwdInterface,
)
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


def _owner_tile(heads, dq, dv, causal):
    return 128 if causal and heads in (64, 128) and dq == 192 and dv == 128 else 64


@functools.lru_cache(maxsize=32)
def _gradient(
    batch,
    heads,
    dq,
    dv,
    dtype,
    scale,
    causal,
    key_owner,
    direct=False,
    bounded=False,
    fused_query=False,
    head_major=False,
    packed_query=False,
):
    tile = 64
    paired_heads = fused_query and heads == 16
    block = 128 if paired_heads else _owner_tile(heads, dq, dv, causal)
    rows = block // 2
    # For these five 64-channel contractions, alternate the two operand
    # slots. Keep the single-slot implementation for other projections.
    rotate = causal and dq == 192 and dv == 128
    if fused_query:
        assert (
            key_owner and direct and rotate and block == 128 and (paired_heads or heads % 32 == 0)
        )
        if paired_heads:
            assert batch % 2 == 0 and not bounded
    # A fused key owner keeps the final K panel resident and emits
    # probabilities and score gradients directly in NZ layout.
    direct_nz = fused_query
    direct_ragged = fused_query and bounded and not head_major and heads in (64, 128)
    # A complete dense scan can share the same head mapping and four
    # staging slots as the packed path, including a single request.
    pair_cores = direct_ragged or (head_major and fused_query and heads == 128)
    request_group = 2 if direct_ragged else 4

    stats_rows = tile if key_owner else block
    qp = (dq + 15) // 16 * 16
    vp = (dv + 15) // 16 * 16
    depth_step = math.gcd(tile, math.gcd(qp, vp))
    tq = T.dynamic("query_tokens")
    tk = T.dynamic("key_tokens")
    tiles = T.dynamic("owner_tiles")
    out_rows = tk if key_owner else tq
    out_shape = (out_rows, heads, qp) if direct else (heads, tiles, 2, rows, qp)
    v_shape = (out_rows, heads, vp) if direct else (heads, tiles, 2, rows, vp)
    qcap = T.dynamic("query_buffer")
    kcap = T.dynamic("kv_buffer")

    @T.macro
    def row_statistics(logs, delta, lu, dl, head, origin, first, length):
        if first + stats_rows <= length:
            T.copy(logs[head, origin + first : origin + first + stats_rows], lu)
            T.copy(delta[head, origin + first : origin + first + stats_rows], dl)
        else:
            with T.SimtVF(threads=stats_rows):
                for col in T.Parallel(stats_rows):
                    row = first + col
                    if row < length:
                        lu[col] = logs[head, origin + row]
                        dl[col] = delta[head, origin + row]
                    else:
                        lu[col] = T.infinity("float32")
                        dl[col] = 0

    @T.prim_func
    def main(
        q: T.Tensor(
            (heads, tq, qp) if packed_query else (tq, heads, qp) if direct else (heads, qcap, qp),
            dtype,
        ),
        k: T.Tensor((tk, heads, qp) if direct else (heads, kcap, qp), dtype),
        v: T.Tensor((tk, heads, vp) if direct else (heads, kcap, vp), dtype),
        dout: T.Tensor((tq, heads, vp) if direct else (heads, qcap, vp), dtype),
        logs: T.Tensor((heads, tq), "float32"),
        delta: T.Tensor((heads, tq), "float32"),
        cq: T.Tensor((batch + 1,), "int32"),
        ck: T.Tensor((batch + 1,), "int32"),
        off: T.Tensor((batch + 1, 2), "int32"),
        grad: T.Tensor(out_shape, dtype),
        grad_v: T.Tensor(v_shape, dtype) if key_owner else None,
        grad_q: T.Tensor((heads, tq, 192) if head_major else (tq, heads, qp), "float32")
        if fused_query
        else None,
    ):
        with T.MixedKernel(32) as (bx, sub):
            a = T.alloc_l1((block, qp), dtype)
            b = T.alloc_l1((tile, qp), dtype)
            dv_a = T.alloc_l1((block, vp), dtype)
            dv_b = T.alloc_l1((tile, vp), dtype)
            deriv = T.alloc_l1((block, tile), dtype)
            prob = T.alloc_l1((block, tile), dtype)
            qa = T.alloc_l0a((block, depth_step), dtype)
            kb = T.alloc_l0b((tile, depth_step), dtype)
            if fused_query:
                qa1 = T.alloc_l0a((block, 64), dtype)
                fixed_a = T.alloc_l0a((block, 64), dtype)
                trans_ds = T.alloc_l0a((tile, block), dtype)
                key_part = T.alloc_l0b((64, block), dtype)
                partial = T.alloc_l0c((tile, 64), "float32")
                partial_odd = T.alloc_l0c((tile, 64), "float32")
            else:
                if rotate:
                    qa1 = T.alloc_l0a((block, depth_step), dtype)
                    kb1 = T.alloc_l0b((tile, depth_step), dtype)
                    fixed_a = T.alloc_l0a((block, depth_step), dtype)
                la = T.alloc_l0a((block, tile), dtype)
            lb = T.alloc_l0b((qp, tile), dtype)
            lb_v = T.alloc_l0b((vp, tile), dtype)
            score = T.alloc_l0c((block, tile), "float32")
            dp = T.alloc_l0c((block, tile), "float32")
            accum = T.alloc_l0c((block, qp), "float32")
            accum_v = T.alloc_l0c((block, vp), "float32")
            su = T.alloc_shared((rows, tile), "float32")
            du = T.alloc_shared((rows, tile), "float32")
            ds = T.alloc_shared((rows + 1 if direct_nz else rows, tile), dtype)
            pu = T.alloc_shared((rows + 1 if direct_nz else rows, tile), dtype)
            if direct_nz:
                T.annotate_layout({ds: make_ascend_compact_nz_layout(ds)})
            if direct_nz:
                T.annotate_layout({pu: make_ascend_compact_nz_layout(pu)})
            lu = T.alloc_shared((stats_rows,), "float32")
            dl = T.alloc_shared((stats_rows,), "float32")
            gout = T.alloc_shared((rows, qp), "float32")
            vout = T.alloc_shared((rows, vp), "float32")
            result = T.alloc_shared((rows, qp), dtype)
            result_v = T.alloc_shared((rows, vp), dtype)
            # Keep four Q and dO tiles in flight for paired core scans.
            if pair_cores:
                T.annotate_buffer_versions({b: 4, dv_b: 4})
            elif rotate:
                T.annotate_buffer_versions({b: 2, dv_b: 2})
            # Split the cores into two sets of sixteen. Each set finishes
            # all keys of one request before starting its next request.
            work = T.alloc_var("int32", init=bx % 16 if paired_heads else bx)
            for step in T.serial(batch // 2 if paired_heads else batch):
                if paired_heads:
                    request = step * 2 + bx // 16
                elif fused_query and not bounded and batch > 1:
                    request = (step + (bx // 8) * (batch - 1)) % batch
                else:
                    request = (
                        (step + (bx // request_group) * (batch - 1)) % batch
                        if bounded and fused_query
                        else step
                    )
                lq = cq[request + 1] - cq[request]
                lk = ck[request + 1] - ck[request]
                nq = T.ceildiv(lq, tile if key_owner else block)
                nk = T.ceildiv(lk, block if key_owner else tile)
                shift = lk - lq
                owned = nk if key_owner else nq
                count = owned * heads
                while work < count:
                    if paired_heads:
                        head = bx % 16
                        own = (work // 16) * block
                    elif fused_query:
                        # One core visits the keys of each head in order.
                        if pair_cores:
                            # Adjacent cores alternate heads within a contiguous group.
                            head = bx % 2 + 2 * (work // (32 * owned)) + (bx // 2) * (heads // 16)
                        else:
                            head = bx + 32 * (work // (32 * owned))
                        own = (work // 32 % owned) * block
                    else:
                        # Pair the long and short ends of successive causal
                        # waves, preserving the order within each reduction.
                        # Only permute complete waves of 32 jobs.
                        job = work
                        if causal:
                            flip = T.if_then_else(
                                work // 32 < count // 32, (work // 32 % 2) * 31, 0
                            )
                            job = work ^ flip
                        head = job // owned
                        own = job % owned * block
                    start = T.alloc_var("int32", init=0)
                    end = T.alloc_var("int32")
                    if key_owner:
                        end = nq
                        if causal:
                            start = T.min(nq, T.max(0, own - shift) // tile)
                        base = (ck[request] if bounded else off[request, 1]) + own
                        if direct:
                            T.copy(
                                k[
                                    base : base + (T.min(block, lk - own) if bounded else block),
                                    head,
                                    :,
                                ],
                                a,
                            )
                        else:
                            T.copy(k[head, base : base + block, :], a)
                        if direct:
                            T.copy(
                                v[
                                    base : base + (T.min(block, lk - own) if bounded else block),
                                    head,
                                    :,
                                ],
                                dv_a,
                            )
                        else:
                            T.copy(v[head, base : base + block, :], dv_a)
                    else:
                        end = nk
                        if causal:
                            end = T.min(nk, T.ceildiv(T.max(0, own + block + shift), tile))
                        base = (cq[request] if bounded else off[request, 0]) + own
                        if direct:
                            T.copy(
                                q[
                                    base : base + (T.min(block, lq - own) if bounded else block),
                                    head,
                                    :,
                                ],
                                a,
                            )
                        else:
                            T.copy(q[head, base : base + block, :], a)
                        if direct:
                            T.copy(
                                dout[
                                    base : base + (T.min(block, lq - own) if bounded else block),
                                    head,
                                    :,
                                ],
                                dv_a,
                            )
                        else:
                            T.copy(dout[head, base : base + block, :], dv_a)
                        row_statistics(logs, delta, lu, dl, head, cq[request], own, lq)
                    if rotate:
                        # The invariant panel is shared by all queries of one key owner.
                        if direct_nz:
                            T.copy(a[:, 128:192], fixed_a)
                        else:
                            T.copy(a[:, 0:depth_step], fixed_a)
                        if fused_query:
                            # Only dQ uses the hardware FP32 accumulation mode.
                            # Restore plain stores before writing dK and dV.
                            # Keys of a head stay on one core. The first owner
                            # initializes the rows it visits. Rows not visited in
                            # a rectangular call retain the prefilled zeros.
                            if own > 0:
                                T.set_atomic("add", "float32")
                            else:
                                T.set_atomic_none()
                        else:
                            # dKV keeps another K slice resident. dQ reuses
                            # the final dO slice instead. Both consume two
                            # invariant slots and alternate the temporary pair.
                            if key_owner:
                                T.copy(a[:, 64:128], la)
                            else:
                                T.copy(dv_a[:, 64:128], la)
                    for j in T.Serial(
                        start,
                        end + 1,
                        annotations={"multi_buffer_eligible": [b, dv_b]} if rotate else {},
                    ):
                        if fused_query:
                            # The previous and current projections must use the
                            # same scan direction, including the final drain.
                            backward = (own // block) % 2 == 1
                            other = T.if_then_else(backward, start + (end - 1 - j), j) * tile
                        else:
                            other = j * tile
                        with T.Stage(0):
                            if fused_query:  # noqa: SIM102 - static specialization guards a device predicate
                                if (j == start) & (own == block):
                                    T.ascend_pipe_barrier("PIPE_FIX")
                            if j < end:
                                if key_owner:
                                    base_q = (cq[request] if bounded else off[request, 0]) + other
                                    if direct:
                                        if packed_query:
                                            T.copy(
                                                q[
                                                    head,
                                                    base_q : base_q
                                                    + (
                                                        T.min(tile, lq - other) if bounded else tile
                                                    ),
                                                    :,
                                                ],
                                                b,
                                                l2_cache_ctrl=4,
                                            )
                                        else:
                                            T.copy(
                                                q[
                                                    base_q : base_q
                                                    + (
                                                        T.min(tile, lq - other) if bounded else tile
                                                    ),
                                                    head,
                                                    :,
                                                ],
                                                b,
                                                l2_cache_ctrl=4 if fused_query else None,
                                            )
                                    else:
                                        T.copy(q[head, base_q : base_q + tile, :], b)
                                    if direct:
                                        T.copy(
                                            dout[
                                                base_q : base_q
                                                + (T.min(tile, lq - other) if bounded else tile),
                                                head,
                                                :,
                                            ],
                                            dv_b,
                                            l2_cache_ctrl=4 if fused_query else None,
                                        )
                                    else:
                                        T.copy(dout[head, base_q : base_q + tile, :], dv_b)
                                else:
                                    base_k = (ck[request] if bounded else off[request, 1]) + other
                                    if direct:
                                        T.copy(
                                            k[
                                                base_k : base_k
                                                + (T.min(tile, lk - other) if bounded else tile),
                                                head,
                                                :,
                                            ],
                                            b,
                                        )
                                    else:
                                        T.copy(k[head, base_k : base_k + tile, :], b)
                                    if direct:
                                        T.copy(
                                            v[
                                                base_k : base_k
                                                + (T.min(tile, lk - other) if bounded else tile),
                                                head,
                                                :,
                                            ],
                                            dv_b,
                                        )
                                    else:
                                        T.copy(v[head, base_k : base_k + tile, :], dv_b)
                                if fused_query:
                                    T.copy(a[:, 0:64], qa)
                                    T.copy(b[:, 0:64], kb)
                                    T.gemm(qa, kb, score, transpose_B=True, clear_accum=True)
                                    T.copy(a[:, 64:128], qa1)
                                    T.copy(b[:, 64:128], key_part[:, :64])
                                    T.gemm(
                                        qa1,
                                        key_part[:, :64],
                                        score,
                                        transpose_B=True,
                                        clear_accum=False,
                                    )
                                    T.copy(b[:, 128:192], kb)
                                    T.gemm(fixed_a, kb, score, transpose_B=True, clear_accum=False)
                                    T.dual_copy(score, su)
                                    T.copy(dv_a[:, 0:64], qa)
                                    T.copy(dv_b[:, 0:64], key_part[:, :64])
                                    T.gemm(
                                        qa,
                                        key_part[:, :64],
                                        dp,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.copy(dv_a[:, 64:128], qa1)
                                    T.copy(dv_b[:, 64:128], kb)
                                    T.gemm(qa1, kb, dp, transpose_B=True, clear_accum=False)
                                elif rotate:
                                    T.copy(b[:, 0:64], kb)
                                    T.gemm(fixed_a, kb, score, transpose_B=True, clear_accum=True)
                                    if not key_owner:
                                        T.copy(a[:, 64:128], qa1)
                                    T.copy(b[:, 64:128], kb1)
                                    if key_owner:
                                        T.gemm(la, kb1, score, transpose_B=True, clear_accum=False)
                                    else:
                                        T.gemm(qa1, kb1, score, transpose_B=True, clear_accum=False)
                                    T.copy(a[:, 128:192], qa)
                                    T.copy(b[:, 128:192], kb)
                                    T.gemm(qa, kb, score, transpose_B=True, clear_accum=False)
                                    T.dual_copy(score, su)
                                    T.copy(dv_a[:, 0:64], qa1)
                                    T.copy(dv_b[:, 0:64], kb1)
                                    T.gemm(qa1, kb1, dp, transpose_B=True, clear_accum=True)
                                    if key_owner:
                                        T.copy(dv_a[:, 64:128], qa)
                                    T.copy(dv_b[:, 64:128], kb)
                                    if key_owner:
                                        T.gemm(qa, kb, dp, transpose_B=True, clear_accum=False)
                                    else:
                                        T.gemm(la, kb, dp, transpose_B=True, clear_accum=False)
                                else:
                                    for depth in T.serial(qp // depth_step):
                                        first_col = depth * depth_step
                                        T.copy(a[:, first_col : first_col + depth_step], qa)
                                        T.copy(b[:, first_col : first_col + depth_step], kb)
                                        T.gemm(
                                            qa, kb, score, transpose_B=True, clear_accum=depth == 0
                                        )
                                    T.dual_copy(score, su)
                                    for depth in T.serial(vp // depth_step):
                                        first_col = depth * depth_step
                                        T.copy(dv_a[:, first_col : first_col + depth_step], qa)
                                        T.copy(dv_b[:, first_col : first_col + depth_step], kb)
                                        T.gemm(qa, kb, dp, transpose_B=True, clear_accum=depth == 0)
                                T.dual_copy(dp, du)
                            if j > start:
                                T.dual_copy(ds[:rows, :] if direct_nz else ds, deriv)
                                if fused_query:
                                    # Alternate the two 64-column L0C buffers so
                                    # FIXPIPE can drain the previous contribution.
                                    T.dual_copy(pu[:rows, :] if direct_nz else pu, prob)
                                    T.copy(deriv, trans_ds, transpose=True)
                                    previous = (
                                        T.if_then_else(backward, start + (end - j), j - 1) * tile
                                    )
                                    dest_q = cq[request] + previous
                                    # Project the previous query tile. Bound the
                                    # draining store by this request's live rows.
                                    count_q = T.min(tile, lq - previous) if bounded else tile
                                    T.copy(a[:, 0 : 0 + 64], key_part, transpose=True)
                                    T.gemm(
                                        trans_ds,
                                        key_part,
                                        partial,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.copy(
                                        partial,
                                        grad_q[head, dest_q : dest_q + count_q, 0:64]
                                        if head_major
                                        else grad_q[dest_q : dest_q + count_q, head, 0:64],
                                    )
                                    T.copy(prob, qa)
                                    T.gemm(
                                        qa,
                                        lb_v,
                                        accum_v,
                                        transpose_B=True,
                                        clear_accum=j == start + 1,
                                    )
                                    T.copy(a[:, 64 : 64 + 64], key_part, transpose=True)
                                    T.gemm(
                                        trans_ds,
                                        key_part,
                                        partial_odd,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.copy(
                                        partial_odd,
                                        grad_q[head, dest_q : dest_q + count_q, 64:128]
                                        if head_major
                                        else grad_q[dest_q : dest_q + count_q, head, 64:128],
                                    )
                                    T.copy(deriv, qa1)
                                    T.gemm(
                                        qa1, lb, accum, transpose_B=True, clear_accum=j == start + 1
                                    )
                                    T.copy(a[:, 128 : 128 + 64], key_part, transpose=True)
                                    T.gemm(
                                        trans_ds,
                                        key_part,
                                        partial,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.copy(
                                        partial,
                                        grad_q[head, dest_q : dest_q + count_q, 128:192]
                                        if head_major
                                        else grad_q[dest_q : dest_q + count_q, head, 128:192],
                                    )
                                else:
                                    if rotate and key_owner:
                                        T.copy(deriv, qa1)
                                        T.gemm(
                                            qa1,
                                            lb,
                                            accum,
                                            transpose_B=True,
                                            clear_accum=j == start + 1,
                                        )
                                    elif rotate:
                                        T.copy(deriv, qa)
                                        T.gemm(
                                            qa,
                                            lb,
                                            accum,
                                            transpose_B=True,
                                            clear_accum=j == start + 1,
                                        )
                                    else:
                                        T.copy(deriv, la)
                                        T.gemm(
                                            la,
                                            lb,
                                            accum,
                                            transpose_B=True,
                                            clear_accum=j == start + 1,
                                        )
                                    if key_owner:
                                        T.dual_copy(pu[:rows, :] if direct_nz else pu, prob)
                                        if rotate:
                                            T.copy(prob, qa)
                                            T.gemm(
                                                qa,
                                                lb_v,
                                                accum_v,
                                                transpose_B=True,
                                                clear_accum=j == start + 1,
                                            )
                                        else:
                                            T.copy(prob, la)
                                            T.gemm(
                                                la,
                                                lb_v,
                                                accum_v,
                                                transpose_B=True,
                                                clear_accum=j == start + 1,
                                            )
                            if j < end:
                                T.copy(b, lb, transpose=True)
                                if key_owner:
                                    T.copy(dv_b, lb_v, transpose=True)
                                if key_owner:
                                    row_statistics(
                                        logs, delta, lu, dl, head, cq[request], other, lq
                                    )
                                # The score matrix is fully visible when the largest key
                                # does not exceed the first query plus the causal offset.
                                if key_owner:
                                    complete = (
                                        (own + block <= lk)
                                        & (other + tile <= lq)
                                        & (own + block - 1 <= other + shift)
                                    )
                                else:
                                    complete = (
                                        (own + block <= lq)
                                        & (other + tile <= lk)
                                        & (other + tile - 1 <= own + shift)
                                    )
                                if complete:
                                    with T.SimdVF():
                                        full = T.simd.pset(32)
                                        if key_owner:
                                            lse = T.simd.vmuls(
                                                T.simd.vld(lu[0]),
                                                T.float32(0.6931471805599453),
                                                full,
                                            )
                                            de = T.simd.vld(dl[0])
                                        if direct_nz:
                                            active = T.simd.pset(16, "PAT_VL64")
                                        for rr in T.serial(rows):
                                            if not key_owner:
                                                lse = T.simd.vmuls(
                                                    T.simd.vld(lu[sub * rows + rr], dist="BRC_B32"),
                                                    T.float32(0.6931471805599453),
                                                    full,
                                                )
                                                de = T.simd.vld(dl[sub * rows + rr], dist="BRC_B32")
                                            z = T.simd.vmuls(
                                                T.simd.vld(su[rr, 0]), T.float32(scale), full
                                            )
                                            p = T.simd.vexpdif(
                                                z,
                                                lse,
                                                full,
                                            )
                                            dscore = T.simd.vmul(
                                                p,
                                                T.simd.vsub(
                                                    T.simd.vmuls(
                                                        T.simd.vld(du[rr, 0]),
                                                        T.float32(scale),
                                                        full,
                                                    ),
                                                    de,
                                                    full,
                                                ),
                                                full,
                                            )
                                            if direct_nz:
                                                ds_cast = T.simd.vcvt(
                                                    dscore,
                                                    dtype,
                                                    full,
                                                    round="ROUND_R",
                                                    sat=False,
                                                    part=0,
                                                )
                                                ds_packed = T.simd.vpack(
                                                    T.reinterpret(ds_cast, "uint32x64"), part=0
                                                )
                                                T.simd.vsstb(
                                                    T.reinterpret(ds_packed, dtype + "x128"),
                                                    ds[rr, 0],
                                                    T.int32(65 << 16),
                                                    active,
                                                )
                                            else:
                                                T.simd.vsts(
                                                    ds[rr, 0],
                                                    T.simd.vcvt(
                                                        dscore,
                                                        dtype,
                                                        round="ROUND_R",
                                                        sat=False,
                                                        part=0,
                                                    ),
                                                    full,
                                                    dist="PK_B32",
                                                )
                                            if key_owner:
                                                if direct_nz:
                                                    pu_cast = T.simd.vcvt(
                                                        p,
                                                        dtype,
                                                        full,
                                                        round="ROUND_R",
                                                        sat=False,
                                                        part=0,
                                                    )
                                                    pu_packed = T.simd.vpack(
                                                        T.reinterpret(pu_cast, "uint32x64"), part=0
                                                    )
                                                    T.simd.vsstb(
                                                        T.reinterpret(pu_packed, dtype + "x128"),
                                                        pu[rr, 0],
                                                        T.int32(65 << 16),
                                                        active,
                                                    )
                                                else:
                                                    T.simd.vsts(
                                                        pu[rr, 0],
                                                        T.simd.vcvt(
                                                            p,
                                                            dtype,
                                                            round="ROUND_R",
                                                            sat=False,
                                                            part=0,
                                                        ),
                                                        full,
                                                        dist="PK_B32",
                                                    )
                                else:
                                    with T.SimdVF():
                                        full = T.simd.pset(32)
                                        zero = T.simd.vdup(T.float32(0), "float32", full)
                                        if direct_nz:
                                            active = T.simd.pset(16, "PAT_VL64")
                                        for rr in T.serial(rows):
                                            pos = own + sub * rows + rr
                                            if key_owner:
                                                ls = T.simd.vld(lu[0])
                                                de = T.simd.vld(dl[0])
                                                visible = T.if_then_else(
                                                    pos < lk, T.min(tile, lq - other), 0
                                                )
                                            else:
                                                ls = T.simd.vld(lu[sub * rows + rr], dist="BRC_B32")
                                                de = T.simd.vld(dl[sub * rows + rr], dist="BRC_B32")
                                                visible = T.if_then_else(
                                                    pos < lq, T.min(tile, lk - other), 0
                                                )
                                                if causal:
                                                    visible = T.min(
                                                        visible, pos + shift - other + 1
                                                    )
                                            z = T.simd.vmuls(
                                                T.simd.vld(su[rr, 0]), T.float32(scale), full
                                            )
                                            p = T.simd.vexpdif(
                                                z,
                                                T.simd.vmuls(
                                                    ls, T.float32(0.6931471805599453), full
                                                ),
                                                full,
                                            )
                                            p = T.simd.vsel(
                                                p, zero, T.simd.update_mask(T.max(0, visible), 32)
                                            )
                                            if key_owner and causal:
                                                excluded = T.simd.update_mask(
                                                    T.min(tile, T.max(0, pos - shift - other)), 32
                                                )
                                                p = T.simd.vsel(zero, p, excluded)
                                            dscore = T.simd.vmul(
                                                p,
                                                T.simd.vsub(
                                                    T.simd.vmuls(
                                                        T.simd.vld(du[rr, 0]),
                                                        T.float32(scale),
                                                        full,
                                                    ),
                                                    de,
                                                    full,
                                                ),
                                                full,
                                            )
                                            if direct_nz:
                                                ds_cast = T.simd.vcvt(
                                                    dscore,
                                                    dtype,
                                                    full,
                                                    round="ROUND_R",
                                                    sat=False,
                                                    part=0,
                                                )
                                                ds_packed = T.simd.vpack(
                                                    T.reinterpret(ds_cast, "uint32x64"), part=0
                                                )
                                                T.simd.vsstb(
                                                    T.reinterpret(ds_packed, dtype + "x128"),
                                                    ds[rr, 0],
                                                    T.int32(65 << 16),
                                                    active,
                                                )
                                            else:
                                                T.simd.vsts(
                                                    ds[rr, 0],
                                                    T.simd.vcvt(
                                                        dscore,
                                                        dtype,
                                                        round="ROUND_R",
                                                        sat=False,
                                                        part=0,
                                                    ),
                                                    full,
                                                    dist="PK_B32",
                                                )
                                            if key_owner:
                                                if direct_nz:
                                                    pu_cast = T.simd.vcvt(
                                                        p,
                                                        dtype,
                                                        full,
                                                        round="ROUND_R",
                                                        sat=False,
                                                        part=0,
                                                    )
                                                    pu_packed = T.simd.vpack(
                                                        T.reinterpret(pu_cast, "uint32x64"), part=0
                                                    )
                                                    T.simd.vsstb(
                                                        T.reinterpret(pu_packed, dtype + "x128"),
                                                        pu[rr, 0],
                                                        T.int32(65 << 16),
                                                        active,
                                                    )
                                                else:
                                                    T.simd.vsts(
                                                        pu[rr, 0],
                                                        T.simd.vcvt(
                                                            p,
                                                            dtype,
                                                            round="ROUND_R",
                                                            sat=False,
                                                            part=0,
                                                        ),
                                                        full,
                                                        dist="PK_B32",
                                                    )
                    if fused_query:
                        T.set_atomic_none()
                    if direct:
                        first = (ck[request] if key_owner else cq[request]) + own
                        # The source remains a complete L0C tile. Limit only
                        # the destination length so FIXPIPE retains its stride.
                        if bounded:
                            used = T.min(block, (lk if key_owner else lq) - own)
                            if start < end:
                                T.copy(accum, grad[first : first + used, head, :])
                                if key_owner:
                                    T.copy(accum_v, grad_v[first : first + used, head, :])
                        else:
                            T.copy(accum, grad[first : first + block, head, :])
                            if key_owner:
                                T.copy(accum_v, grad_v[first : first + block, head, :])
                    else:
                        if start < end:
                            T.dual_copy(accum, gout)
                            if key_owner:
                                T.dual_copy(accum_v, vout)
                        with T.SimtVF(threads=128):
                            for rr, d in T.Parallel(rows, qp):
                                result[rr, d] = T.cast(
                                    T.if_then_else(start < end, gout[rr, d], 0), dtype
                                )
                            if key_owner:
                                for rr, d in T.Parallel(rows, vp):
                                    result_v[rr, d] = T.cast(
                                        T.if_then_else(start < end, vout[rr, d], 0), dtype
                                    )
                        owned_tile = (off[request, 1 if key_owner else 0] + own) // block
                        T.copy(result, grad[head, owned_tile, sub, :, :])
                        if key_owner:
                            T.copy(result_v, grad_v[head, owned_tile, sub, :, :])
                    work += 16 if paired_heads else 32
                work -= count

    program = tilelang.compile(main, target="ascend", out_idx=[])
    if direct:
        return program
    which = int(key_owner)
    unpack = _unpack_attention(batch, heads, heads, dq, dtype, block, False, which)
    if key_owner:
        unpack_v = _unpack_attention(batch, heads, heads, dv, dtype, block, False, which)

    def run(*args):
        owner = args[which]
        shape = (heads, owner.shape[1] // block, 2, rows)
        packed_grad = owner.new_empty((*shape, qp))
        inputs, outputs = args[:9], args[9:]
        buffers = [packed_grad]
        if key_owner:
            buffers.append(owner.new_empty((*shape, vp)))
        program(*inputs, *buffers)
        cu, off = inputs[6 + which], inputs[8]
        unpack(packed_grad, cu, off, outputs[0])
        if key_owner:
            unpack_v(buffers[1], cu, off, outputs[1])

    return run


@functools.lru_cache(maxsize=32)
def _full_row_stats(heads, scale, dtype):
    """Aligned 128-channel rows with a bounded grid and no chunk concatenation."""
    tile = 128
    slots = 2
    tokens = T.dynamic("tokens")
    tiles = tokens // tile

    @T.prim_func
    def main(
        o: T.Tensor((tokens, heads, 128), dtype),
        dout: T.Tensor((tokens, heads, 128), dtype),
        lse: T.Tensor((heads, tokens), "float32"),
        delta: T.Tensor((heads, tokens), "float32"),
        log2: T.Tensor((heads, tokens), "float32"),
    ):
        with T.Kernel(64) as bx:
            x = T.alloc_shared((tile, 128), dtype)
            dy = T.alloc_shared((tile, 128), dtype)
            lu = T.alloc_shared((tile,), "float32")
            d = T.alloc_shared((tile,), "float32")
            out = T.alloc_shared((tile,), "float32")
            T.annotate_buffer_versions({x: slots, dy: slots, lu: slots, d: slots, out: slots})
            for it in T.Pipelined(T.ceildiv(tiles * heads, 64), num_stages=slots):
                job = it * 64 + bx
                if job < tiles * heads:
                    h = job % heads
                    start = job // heads * tile
                    T.copy(o[start : start + tile, h, :], x)
                    T.copy(dout[start : start + tile, h, :], dy)
                    T.copy(lse[h, start : start + tile], lu)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        one = T.simd.pset(32, "PAT_VL1")
                        inf = T.simd.vdup(T.infinity("float32"), "float32", full)
                        for u in T.unroll(tile // 64, explicit=True):
                            raw = T.simd.vld(lu[u * 64])
                            empty = T.simd.vcmps(raw, -T.infinity("float32"), full, "eq")
                            log = T.simd.vmuls(raw, T.float32(1.4426950408889634), full)
                            T.simd.vsts(out[u * 64], T.simd.vsel(inf, log, empty), full)
                        for r in T.serial(tile):
                            acc = T.simd.alloc_local((1,), "float32")
                            acc[0] = T.simd.vdup(T.float32(0), "float32", full)
                            for v in T.unroll(2, explicit=True):
                                a = T.simd.vcvt(
                                    T.simd.vld(x[r, v * 64], dist="UNPK_B16"), "float32", part=0
                                )
                                g = T.simd.vcvt(
                                    T.simd.vld(dy[r, v * 64], dist="UNPK_B16"), "float32", part=0
                                )
                                acc[0] = T.simd.vadd(acc[0], T.simd.vmul(a, g, full), full)
                            total = T.simd.vmuls(T.simd.vcadd(acc[0], full), T.float32(scale), one)
                            T.simd.vsts(d[r], total, one, dist="ONEPT_B32")
                    T.copy(d, delta[h, start : start + tile])
                    T.copy(out, log2[h, start : start + tile])

    return tilelang.compile(main, target="ascend", out_idx=[3, 4])


def _packed_row_stats(o, dout, lse, scale, dtype):
    tokens, heads, dim = o.shape
    if dim == 128 and heads in (16, 64, 128) and tokens >= 512 and tokens % 128 == 0:
        return _full_row_stats(heads, scale, dtype)(
            o.contiguous(), dout.contiguous(), lse.contiguous()
        )
    # The shared row-statistics program launches one AIV block per 16 rows
    # per head. Bound that grid for long packed batches, keeping head-major
    # LSE and both results in their original token order.
    token_chunk = 16 * max(1, 32768 // heads)
    deltas = []
    logs = []
    for first in range(0, tokens, token_chunk):
        count = min(token_chunk, tokens - first)
        stop = first + count
        stats = _row_stats(1, count, heads, dim, scale, dtype)
        delta, log = stats(
            o[first:stop].unsqueeze(0).contiguous(),
            dout[first:stop].unsqueeze(0).contiguous(),
            lse[:, first:stop].unsqueeze(0).contiguous(),
        )
        if count == tokens:
            return delta[0], log[0]
        deltas.append(delta[0])
        logs.append(log[0])
    return torch.cat(deltas, dim=1), torch.cat(logs, dim=1)


@functools.lru_cache(maxsize=32)
def _restore_dq(heads, dtype):
    tokens = T.dynamic("tokens")
    block = 64

    @T.prim_func
    def main(
        partial: T.Tensor((heads, tokens, 192), "float32"),
        output: T.Tensor((tokens, heads, 192), dtype),
    ):
        with T.Kernel(64) as bx:
            x = T.alloc_shared((block, 192), "float32")
            y = T.alloc_shared((block, 192), dtype)
            T.annotate_buffer_versions({x: 2, y: 2})
            for it in T.Pipelined(T.ceildiv(tokens, block) * (heads // 64), num_stages=2):
                head = bx + (it % (heads // 64)) * 64
                start = it // (heads // 64) * block
                live = T.min(block, tokens - start)
                T.copy(partial[head, start : start + live, :], x[:live, :])
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for r in T.serial(live):
                        for part in T.unroll(3, explicit=True):
                            a = T.simd.vld(x[r, part * 64])
                            b = T.simd.vcvt(a, dtype, round="ROUND_R", sat=False, part=0)
                            T.simd.vsts(y[r, part * 64], b, mask, dist="PK_B32")
                T.copy(y[:live, :], output[start : start + live, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=32)
def _clear_unvisited(batch, heads, dtype, head_major=False):
    """Initialize skipped query tiles and keys without a query peer."""
    tq = T.dynamic("query_tokens")
    tk = T.dynamic("key_tokens")

    @T.prim_func
    def main(
        cq: T.Tensor((batch + 1,), "int32"),
        ck: T.Tensor((batch + 1,), "int32"),
        partial: T.Tensor((heads, tq, 192) if head_major else (tq, heads, 192), "float32"),
        dk: T.Tensor((tk, heads, 192), dtype),
        dv: T.Tensor((tk, heads, 128), dtype),
    ):
        with T.Kernel(64) as bx:
            zero_q = T.alloc_shared((192,), "float32")
            zero_k = T.alloc_shared((192,), dtype)
            zero_v = T.alloc_shared((128,), dtype)
            T.fill(zero_q, T.float32(0))
            T.fill(zero_k, T.cast(0, dtype))
            T.fill(zero_v, T.cast(0, dtype))
            for r in T.serial(batch):
                lq = cq[r + 1] - cq[r]
                lk = ck[r + 1] - ck[r]
                # Key owner zero begins at the first partly visible query tile.
                # Its first store initializes all live rows in that tile.
                skipped = T.if_then_else(lk == 0, lq, T.max(0, lq - lk) // 64 * 64)
                for i in T.serial(skipped):
                    for g in T.unroll(heads // 64):
                        T.copy(
                            zero_q,
                            partial[bx + 64 * g, cq[r] + i, :]
                            if head_major
                            else partial[cq[r] + i, bx + 64 * g, :],
                        )
                # Every nonempty query visits every key owner at least once.
                if lq == 0:
                    for i in T.serial(lk):
                        for g in T.unroll(heads // 64):
                            T.copy(zero_k, dk[ck[r] + i, bx + 64 * g, :])
                            T.copy(zero_v, dv[ck[r] + i, bx + 64 * g, :])

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=16)
def _stream_heads(heads, width, dtype):
    tokens = T.dynamic("tokens")

    @T.prim_func
    def main(
        x: T.Tensor((tokens, heads, width), dtype),
        out: T.Tensor((heads, tokens, width), dtype),
    ):
        with T.Kernel(64) as bx:
            buf = T.alloc_shared((64, width), dtype)
            T.annotate_buffer_versions({buf: 2})
            for it in T.Pipelined(T.ceildiv(tokens, 64) * (heads // 64), num_stages=2):
                head = bx + 64 * (it % (heads // 64))
                start = it // (heads // 64) * 64
                span = T.min(tokens - start, 64)
                T.copy(x[start : start + span, head, :], buf[:span, :])
                T.copy(buf[:span, :], out[head, start : start + span, :])

    return tilelang.compile(main, target="ascend", out_idx=[1])


def _packed_grad(q, k, v, o, do, lse, cq, ck, causal, scale, regular=False):
    tq, h, d = q.shape
    tk = k.shape[0]
    dv = v.shape[-1]
    batch = cq.numel() - 1
    if not tq or not tk or not dv:
        return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    dtype = str(q.dtype).removeprefix("torch.")
    paired_heads = (
        regular
        and causal
        and h == 16
        and scale == 192**-0.5
        and d == 192
        and dv == 128
        and dtype in ("float16", "bfloat16")
        and batch % 2 == 0
        and tq == tk
        and tq % (batch * 128) == 0
        and batch * 2048 <= tq <= 32768
    )
    block = 128 if paired_heads else _owner_tile(h, d, dv, causal)
    off = _layout(batch, 1, block, block)(cq, ck)
    direct = causal and d == 192 and dv == 128 and h in (16, 64, 128)
    if direct:
        # Both passes can feed L1 from the same token-major inputs.
        packed = [x.contiguous() for x in (q, k, v, do)]
    else:
        packed = []
        for mode, x in (("q", q), ("k", k), ("v", v), ("q", do)):
            fn = _pack(batch, h, h, x.shape[-1], block, dtype, False, mode, 0, False)
            packed.append(fn(x.contiguous(), cq, ck, off))
    delta, logs = _packed_row_stats(o, do, lse, scale, dtype)
    args = (*packed, logs, delta, cq, ck, off)
    # One core accumulates all the dQ contributions of its head in
    # ascending key order. Bound the auxiliary FP32 allocation to 3 GiB.
    # Keep live request boundaries on device, including all-masked rows.
    full = regular and tq == tk and tq % (batch * block) == 0
    fused_query = paired_heads or (
        direct
        and block == 128
        and dtype in ("float16", "bfloat16")
        and tq >= batch * 4096
        and tq <= 32768
        and (full or not regular)
    )
    if fused_query:
        # A long scan reuses each gradient across many key owners.
        # Store these rows consecutively, then restore the public layout while casting.
        head_major = ((h == 128 or (h == 64 and regular)) and tq > batch * 4096) or (
            regular and h == 128 and tq == batch * 4096
        )
        packed_query = head_major and not regular
        if packed_query:
            packed[0] = _stream_heads(h, 192, dtype)(packed[0])
            args = (*packed, logs, delta, cq, ck, off)
        shape = (h, tq, 192) if head_major else q.shape
        partial = torch.empty(shape, device=q.device, dtype=torch.float32)
        dk = torch.empty_like(k, memory_format=torch.contiguous_format)
        grad_v = torch.empty_like(v, memory_format=torch.contiguous_format)
        if not full:
            _clear_unvisited(batch, h, dtype, head_major)(cq, ck, partial, dk, grad_v)
        _gradient(
            batch,
            h,
            d,
            dv,
            dtype,
            scale,
            causal,
            True,
            True,
            not full,
            True,
            head_major,
            packed_query,
        )(*args, dk, grad_v, partial)
        if not head_major:
            return partial.to(q.dtype), dk, grad_v
        # All reads of the private head-major buffer precede the restore
        # kernel on this stream. Its byte size matches the contiguous output.
        dq = (
            packed[0].view_as(q)
            if packed_query
            else torch.empty_like(q, memory_format=torch.contiguous_format)
        )
        _restore_dq(h, dtype)(partial, dq)
        return dq, dk, grad_v
    dq = torch.empty_like(q, memory_format=torch.contiguous_format)
    dk = torch.empty_like(k, memory_format=torch.contiguous_format)
    grad_v = torch.empty_like(v, memory_format=torch.contiguous_format)
    # A square, block-aligned dense batch has no invisible owners.
    # Ragged requests may contain all-masked blocks or empty peers.
    bounded = direct and (not regular or tq != tk or tq % (batch * block) != 0)
    if bounded and (not regular or tq > tk):
        dq.zero_()
        if not regular:
            dk.zero_()
            grad_v.zero_()
    _gradient(batch, h, d, dv, dtype, scale, causal, False, direct, bounded)(*args, dq)
    _gradient(batch, h, d, dv, dtype, scale, causal, True, direct, bounded)(*args, dk, grad_v)
    return dq, dk, grad_v


class AscendMLADenseBwdKernel(Kernel, MLADenseBwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, q, k, v, o, do, lse):
        b, s, h, d = q.shape
        sk = k.shape[1]
        offsets = torch.arange(b + 1, device=q.device, dtype=torch.int32)
        args = [x.flatten(0, 1) for x in (q, k, v, o, do)]
        grads = _packed_grad(
            *args,
            lse.transpose(0, 1).reshape(h, b * s),
            offsets * s,
            offsets * sk,
            self.call.is_causal,
            d**-0.5 if self.call.sm_scale is None else self.call.sm_scale,
            regular=True,
        )
        return tuple(x.view_as(y) for x, y in zip(grads, (q, k, v), strict=True))


class AscendMLAVarlenBwdKernel(Kernel, MLAVarlenBwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, q, k, v, o, do, lse, cu_seqlens_q, cu_seqlens_kv):
        c = self.call
        return _packed_grad(
            q,
            k,
            v,
            o,
            do,
            lse,
            cu_seqlens_q,
            cu_seqlens_kv,
            c.is_causal,
            c.dim_qk**-0.5 if c.sm_scale is None else c.sm_scale,
        )


register_kernel_type("MLADenseBwdOp", "ascend", AscendMLADenseBwdKernel)
register_kernel_type("MLAVarlenBwdOp", "ascend", AscendMLAVarlenBwdKernel)
