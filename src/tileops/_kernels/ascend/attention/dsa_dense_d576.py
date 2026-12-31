"""D576 sparse attention with a fused H128 tile and DMA KV gather.

See THIRD_PARTY_NOTICES for the TileLang source attribution.
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout, make_ascend_major_mn_layout
from tvm import tirx

from tileops._kernels.ascend.attention.dsa_dense_d512 import compact


def _reuse_kv(seq, heads, kv_len, topk, dtype):
    # The same pool supplies many sparse gathers. The combined cache hint
    # and fused compaction helped for 36–72 MiB of BF16 KV per request.
    return (
        heads == 128
        and dtype == "bfloat16"
        and topk == 2048
        and seq >= 2048
        and 32768 <= kv_len <= 65536
    )


def dense_attention_tail(
    batch, seq, heads, kv_len, topk, scale, num_blocks, dtype="bfloat16", prefix=None
):
    qk_dim = 576
    # A 64-wide QK tile handles the 64-column rope tail without padding or
    # stale L0 lanes. It also keeps the L0 footprint below the D512 path.
    qk_chunk = 64
    row_bytes = qk_dim * 2
    kv_hint = 2 if _reuse_kv(seq, heads, kv_len, topk, dtype) and prefix is None else 0

    def copy_pair(dst, src, stride):
        return tirx.call_intrin(
            "void",
            tirx.op.Op.get("tl.ascend_copy_gm_to_ubuf"),
            dst,
            src,
            0,
            2,
            row_bytes,
            0,
            0,
            0,
            kv_hint,
            stride * row_bytes,
            row_bytes,
        )

    if min(batch, seq, kv_len, topk) <= 0 or topk % 128:
        raise ValueError("positive dimensions and K multiple of 128 required")
    M = heads
    HEADS_PER_AIV = M // 2
    BLOCK_TOP_K = 128
    VECTOR_LANES = 64
    SOFTMAX_SCALE = scale
    packed_type = dtype + "x128"
    accum_dtype = "float32"
    head_tiles = heads // M
    jobs = batch * seq * head_tiles
    cores = min(jobs, num_blocks)
    blocks = topk // 128

    paired = prefix is not None
    lanes = heads == 128
    if paired:
        assert batch == 1 and seq % 256 == 0 and 128 % cores == 0
        assert prefix >= 0 and prefix % 128 == 0 and prefix + seq <= topk
    start_tile = prefix // 128 if paired else 0
    pair_blocks = 2 * start_tile + seq // 128 + 1

    delayed_scale = not paired and scale == 576**-0.5
    fused_update = delayed_scale and lanes and (kv_len <= 32768 or dtype == "bfloat16")
    explicit_scatter = fused_update and dtype == "bfloat16"

    @T.macro
    def gather(batch_id, count, sid, KV, idx, nd, nz, l1):
        for chunk in T.Serial(4, annotations={"multi_buffer_eligible": [nd]}):
            row_start = sid * 64 + chunk * 16
            rows = T.max(T.min(count - row_start, 16), 0)
            # Full chunks overwrite every byte; only a tail/empty chunk needs
            # clearing. The adapter guarantees a sorted, unique valid prefix.
            if rows < 16:
                with T.SimdVF():
                    # Only the suffix outside the compact prefix needs padding.
                    # Each row consists of four full vectors and a 64-element tail.
                    full = S.pset(16, "PAT_ALL")
                    tail_mask = S.pset(16, "PAT_VL64")
                    zero = T.reinterpret(S.vdup(T.uint32(0), "uint32"), packed_type)
                    for r in T.serial(rows, 16):
                        for col in T.unroll(4):
                            S.vsts(nd[r, col * 128], zero, full, dist="NORM_B16", extent=128)
                        S.vsts(nd[r, 512], zero, tail_mask, dist="NORM_B16", extent=64)
            # Compact produces a strictly increasing valid prefix. A full
            # group whose endpoints differ by 15 occupies 16 adjacent rows.
            if paired and rows == 16 and idx[row_start + 15] - idx[row_start] == 15:
                first = T.int32(idx[row_start])
                T.assume(first >= 0)
                T.assume(first + 16 <= kv_len)
                tirx.call_intrin(
                    "void",
                    tirx.op.Op.get("tl.ascend_copy_gm_to_ubuf"),
                    T.access_ptr(nd[0, 0], "w"),
                    T.access_ptr(KV[batch_id, first, 0, 0], "r"),
                    0,
                    1,
                    16 * row_bytes,
                    0,
                    0,
                    0,
                    0,
                    16 * row_bytes,
                    16 * row_bytes,
                )
            else:
                for pair in T.Serial(rows // 2):
                    i0 = T.int32(idx[row_start + 2 * pair])
                    i1 = T.int32(idx[row_start + 2 * pair + 1])
                    T.assume(i0 >= 0)
                    T.assume(i0 < i1)
                    T.assume(i1 < kv_len)
                    copy_pair(
                        T.access_ptr(nd[2 * pair, 0], "w"),
                        T.access_ptr(KV[batch_id, i0, 0, 0], "r"),
                        i1 - i0,
                    )
                if rows % 2 != 0:
                    tail = rows - 1
                    index = T.int32(idx[row_start + tail])
                    T.assume(index >= 0)
                    T.assume(index < kv_len)
                    T.copy(KV[batch_id, index, 0, :], nd[tail, :], l2_cache_ctrl=kv_hint)
            if explicit_scatter:
                # The last load reads 128 elements. Only the first 64 are stored.
                # A 17-block stride leaves one pad block per group of 16 columns.
                with T.SimdVF():
                    active = S.pset(16, "PAT_ALL")
                    half = S.pset(16, "PAT_VL64")
                    for rr in T.serial(16):
                        ptr = S.make_ubuf_ptr(T.access_ptr(nz[rr, 0], "w", 1, 576), dtype)
                        for segment in T.unroll(4, explicit=True):
                            reg = S.vld(nd[rr, segment * 128])
                            ptr = S.vsstb(reg, ptr, T.int32((17 << 16) | 136), active, update=True)
                        end_reg = S.vld(nd[rr, 512])
                        ptr = S.vsstb(end_reg, ptr, T.int32((17 << 16) | 1), half, update=True)
            else:
                T.copy(nd, nz[:16, :])
            T.copy(nz[:16, :], l1[row_start : row_start + 16, :])

    from tileops._kernels.ascend.attention.dsa_attention_common import (
        make_softmax_pack,
    )

    softmax_pack = make_softmax_pack(
        HEADS_PER_AIV, BLOCK_TOP_K, VECTOR_LANES, SOFTMAX_SCALE, dtype, accum_dtype
    )

    @T.macro
    def head_softmax(su, pu, maxv, denom, alpha, count, masked):
        with T.SimdVF(latency=938 if delayed_scale else 1470):
            full = T.simd.pset(32, "PAT_ALL")
            active = T.simd.pset(16, "PAT_VL64")
            neg = T.simd.vdup(T.float32(-3.402823e38), "float32", full)
            zero = T.simd.vdup(T.float32(0), "float32", full)
            prior = T.simd.vld(maxv[0])
            probability_ptr = T.simd.make_ubuf_ptr(T.access_ptr(pu[0, 0], "w", 129, 64), dtype)
            maxima = T.simd.alloc_local((4,), "float32")
            for lane in T.unroll(4, explicit=True):
                if delayed_scale and not masked:
                    maxima[lane] = T.simd.vdup(-T.infinity("float32"), "float32", full)
                else:
                    maxima[lane] = T.simd.vdup(T.float32(-3.402823e38), "float32", full)
            for k0 in range(0, 128, 4):
                for lane in T.unroll(4, explicit=True):
                    if delayed_scale and not masked:
                        x = T.simd.vld(su[k0 + lane, 0])
                    else:
                        x = T.simd.vmuls(T.simd.vld(su[k0 + lane, 0]), T.float32(scale), full)
                    if masked:
                        hidden = T.simd.update_mask(
                            64 * T.min(1, T.max(0, k0 + lane + 1 - count)), 32
                        )
                        maxima[lane] = T.simd.vmax(maxima[lane], T.simd.vsel(neg, x, hidden), full)
                    else:
                        maxima[lane] = T.simd.vmax(maxima[lane], x, full)
            ab = T.simd.vmax(maxima[0], maxima[1], full)
            cd = T.simd.vmax(maxima[2], maxima[3], full)
            # A positive scale preserves the order of the full-tile logits.
            if delayed_scale and not masked:
                peak = T.simd.vmax(
                    prior, T.simd.vmuls(T.simd.vmax(ab, cd, full), T.float32(scale), full), full
                )
            else:
                peak = T.simd.vmax(prior, T.simd.vmax(ab, cd, full), full)
            weight = T.simd.vexpdif(prior, peak, full)
            T.simd.vsts(alpha[0], weight, full, dist="NORM_B32")
            T.simd.vsts(maxv[0], peak, full, dist="NORM_B32")
            sums = T.simd.alloc_local((4,), "float32")
            for lane in T.unroll(4, explicit=True):
                sums[lane] = T.simd.vdup(T.float32(0), "float32", full)
            for k0 in range(0, 128, 4):
                for lane in T.unroll(4, explicit=True):
                    score = T.simd.vmuls(T.simd.vld(su[k0 + lane, 0]), T.float32(scale), full)
                    prob = T.simd.alloc_var("float32")
                    if masked:
                        invisible = T.simd.update_mask(
                            64 * T.min(1, T.max(0, k0 + lane + 1 - count)), 32
                        )
                        prob = T.simd.vsel(
                            zero,
                            T.simd.vexpdif(T.simd.vsel(neg, score, invisible), peak, full),
                            invisible,
                        )
                    else:
                        prob = T.simd.vexpdif(score, peak, full)
                    sums[lane] = T.simd.vadd(sums[lane], prob, full)
                    rounded = T.simd.vcvt(prob, dtype, full, round="ROUND_R", sat=False, part=0)
                    packed = T.simd.vpack(T.reinterpret(rounded, "uint32x64"), part=0)
                    probability_ptr = T.simd.vsstb(
                        T.reinterpret(packed, dtype + "x128"),
                        probability_ptr,
                        T.int32((129 << 16) | 1),
                        active,
                        update=True,
                    )
            lo = T.simd.vadd(sums[0], sums[1], full)
            hi = T.simd.vadd(sums[2], sums[3], full)
            total = T.simd.vadd(
                T.simd.vmul(T.simd.vld(denom[0]), weight, full), T.simd.vadd(lo, hi, full), full
            )
            T.simd.vsts(denom[0], total, full, dist="NORM_B32")

    @T.macro
    def project(kv_l1, pa, vb, values_c, partial, alpha, accum, vd):
        T.copy(kv_l1[:, vd * 128 : (vd + 1) * 128], vb)
        T.gemm(pa, vb, values_c, transpose_A=lanes, transpose_B=False, clear_accum=True)
        T.dual_copy(values_c, partial)
        with T.SimdVF():
            mask = S.pset(32, "PAT_ALL")
            for r in range(HEADS_PER_AIV):
                factor = S.vld(alpha[r], "BRC_B32")
                if fused_update:
                    for side in T.unroll(2, explicit=True):
                        col = side * 64
                        previous = S.alloc_var(accum_dtype)
                        previous = S.vld(accum[r, vd * 128 + col], "NORM")
                        contribution = S.vld(partial[r, col], "NORM")
                        S.vmadd(previous, factor, contribution, mask)
                        S.vsts(
                            accum[r, vd * 128 + col],
                            previous,
                            mask,
                            "NORM_B32",
                        )
                else:
                    for col in range(0, 128, 64):
                        previous = S.vld(accum[r, vd * 128 + col], "NORM")
                        contribution = S.vld(partial[r, col], "NORM")
                        updated = S.vadd(
                            S.vmul(previous, factor, mask),
                            contribution,
                            mask,
                        )
                        S.vsts(
                            accum[r, vd * 128 + col],
                            updated,
                            mask,
                            "NORM_B32",
                        )

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seq, heads, qk_dim), dtype),
        KV: T.Tensor((batch, kv_len, 1, qk_dim), dtype),
        Indices: T.Tensor((batch, seq, 1, topk), "int32"),
        Lengths: T.Tensor((batch, seq, 1), "int32"),
        Output: T.Tensor((batch, seq, heads, 512), dtype),
    ):
        with T.MixedKernel(cores, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((M, qk_dim), dtype)
            kv_l1 = T.alloc_l1((128, qk_dim), dtype)
            p_l1 = T.alloc_l1((M, 128), dtype)
            qa = T.alloc_l0a((M, qk_chunk), dtype)
            kb = T.alloc_l0b((128, qk_chunk), dtype)
            pa = T.alloc_l0a((M, 128), dtype)
            vb = T.alloc_l0b((128, 128), dtype)
            score_c = T.alloc_l0c((M, 128), accum_dtype)
            # Separate ordinary 2D tiles retain the validated MAD interface;
            # no nonzero-origin trailing C slice or higher-rank C is required.
            values_c = T.alloc_l0c((M, 128), accum_dtype)
            odd_c = T.alloc_l0c((M, 128), accum_dtype)
            # One extra row keeps the final full vector load in bounds.
            kv_nd = T.alloc_shared((17 if explicit_scatter else 16, qk_dim), dtype)
            kv_nz = T.alloc_shared((17, qk_dim), dtype)
            partial = T.alloc_shared((HEADS_PER_AIV, 128), accum_dtype)
            scores = T.view(partial, (128, HEADS_PER_AIV) if lanes else (HEADS_PER_AIV, 128))
            prob = T.alloc_shared(
                (129, HEADS_PER_AIV) if lanes else (HEADS_PER_AIV + 1, 128), dtype
            )
            accum = T.alloc_shared((HEADS_PER_AIV, 512), accum_dtype)
            output = T.view(accum, (HEADS_PER_AIV * 2, 512), dtype=dtype)
            maxima = T.alloc_shared((64,), accum_dtype)
            denom = T.alloc_shared((64,), accum_dtype)
            alpha = T.alloc_shared((64,), accum_dtype)
            old_m = T.alloc_shared((64,), accum_dtype)
            idx = T.alloc_shared((128,), "int32")
            T.annotate_layout(
                {
                    kv_nz: make_ascend_compact_nz_layout(kv_nz),
                    prob: make_ascend_compact_nz_layout(prob),
                    vb: make_ascend_major_mn_layout(vb),
                }
            )
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    kv_l1: 2,
                    p_l1: 2,
                    qa: 2,
                    kb: 2,
                    pa: 1,
                    vb: 1,
                    score_c: 1,
                    values_c: 1,
                    odd_c: 1,
                    kv_nd: 2,
                    kv_nz: 1,
                    prob: 1,
                    scores: 1,
                    partial: 1,
                    accum: 1,
                    output: 1,
                    maxima: 1,
                    denom: 1,
                    alpha: 1,
                    old_m: 1,
                    idx: 2,
                }
            )
            tasks = T.ceildiv(jobs - bx, cores)
            # Pair early and late queries so each pair has a constant number
            # of causal tiles. The compact prefix cannot exceed the number
            # of distinct keys at or before this query position.
            steps = (seq // cores // 2) * pair_blocks if paired else tasks * blocks
            for work in T.Pipelined(steps, num_stages=2, annotations={"enable_offset": True}):
                if paired:
                    pair = work // pair_blocks
                    offset = work % pair_blocks
                    first = start_tile + pair // (128 // cores) + 1
                    front = offset < first
                    task = T.if_then_else(front, pair, seq // cores - 1 - pair)
                    job = task * cores + bx
                    tile = T.if_then_else(front, offset, offset - first)
                    last = T.if_then_else(front, first, pair_blocks - first) - 1
                else:
                    job = work // blocks * cores + bx
                    tile = work % blocks
                    last = blocks - 1
                ht = job % head_tiles
                t = job // head_tiles % seq
                b = job // (head_tiles * seq)
                if tile == 0:
                    T.copy(Q[b, t, ht * M : (ht + 1) * M, :], q_l1)
                    with T.SimdVF():
                        T.fill(accum, T.float32(0))
                        T.fill(maxima, T.float32(-3.402823e38))
                        T.fill(denom, T.float32(0))
                count = T.max(T.min(Lengths[b, t, 0] - tile * 128, 128), 0)
                if paired:
                    first_row = Indices[b, t, 0, tile * 128]
                    last_row = Indices[b, t, 0, tile * 128 + 127]
                    # The compact indices are strictly increasing on [0, count).
                    # The span proves contiguity. Never read a tail as a full tile.
                    if count == 128 and (first_row == tile * 128 and last_row == tile * 128 + 127):
                        T.assume(first_row >= 0)
                        T.assume(first_row + 128 <= kv_len)
                        T.copy(KV[b, tile * 128 : tile * 128 + 128, 0, :], kv_l1)
                    else:
                        T.copy(Indices[b, t, 0, tile * 128 : (tile + 1) * 128], idx)
                        gather(b, count, sid, KV, idx, kv_nd, kv_nz, kv_l1)
                else:
                    T.copy(Indices[b, t, 0, tile * 128 : (tile + 1) * 128], idx)
                    gather(b, count, sid, KV, idx, kv_nd, kv_nz, kv_l1)
                # The QK reduction has its own two-buffer rotation. Keep
                # it independent from the outer key-tile pipeline.
                for kd in T.Serial(
                    qk_dim // qk_chunk, annotations={"multi_buffer_eligible": [qa, kb]}
                ):
                    c0 = kd * qk_chunk
                    if lanes:
                        T.copy(kv_l1[:, c0 : c0 + qk_chunk], qa)
                        T.copy(q_l1[:, c0 : c0 + qk_chunk], kb)
                    else:
                        T.copy(q_l1[:, c0 : c0 + qk_chunk], qa)
                        T.copy(kv_l1[:, c0 : c0 + qk_chunk], kb)
                    T.gemm(qa, kb, score_c, transpose_B=True, clear_accum=kd == 0)
                T.dual_copy(score_c, scores)
                if lanes:
                    if count == 128:
                        head_softmax(scores, prob, maxima, denom, alpha, count, False)
                    else:
                        head_softmax(scores, prob, maxima, denom, alpha, count, True)
                    T.dual_copy(prob[:128, :], p_l1)
                else:
                    softmax_pack(scores, prob, maxima, denom, alpha, old_m, count)
                    T.dual_copy(prob[:HEADS_PER_AIV, :], p_l1)
                T.copy(p_l1, pa)
                if paired and not lanes:
                    for vd in T.unroll(4):
                        project(kv_l1, pa, vb, values_c, partial, alpha, accum, vd)
                else:
                    # Alternate L0C destinations while FIXPIPE drains the
                    # previous 128-column fragment into shared vector scratch.
                    project(kv_l1, pa, vb, values_c, partial, alpha, accum, 0)
                    project(kv_l1, pa, vb, odd_c, partial, alpha, accum, 1)
                    project(kv_l1, pa, vb, values_c, partial, alpha, accum, 2)
                    project(kv_l1, pa, vb, odd_c, partial, alpha, accum, 3)
                if tile == last:
                    if fused_update:
                        # All 64 head denominators fit in one vector register.
                        with T.SimdVF():
                            full = S.pset(32)
                            mass = S.vmaxs(S.vld(denom[0]), T.float32(1e-30), full)
                            reciprocal = S.vdiv(S.vdup(T.float32(1), accum_dtype, full), mass, full)
                            S.vsts(denom[0], reciprocal, full, "NORM_B32")
                    with T.SimdVF():
                        mask = S.pset(32, "PAT_ALL")
                        for r in range(HEADS_PER_AIV):
                            if fused_update:
                                inverse = S.vld(denom[r], "BRC_B32")
                            else:
                                divisor = S.vmaxs(
                                    S.vld(denom[r], "BRC_B32"), T.float32(1e-30), mask
                                )
                                inverse = S.vdiv(
                                    S.vdup(T.float32(1), accum_dtype, mask), divisor, mask
                                )
                            for col in range(0, 512, 64):
                                normalized = S.vmul(S.vld(accum[r, col], "NORM"), inverse, mask)
                                packed = S.vcvt(normalized, dtype, mask, sat=False)
                                S.vsts(output[r, col], packed, mask, "PK_B32")
                    T.dual_copy(
                        output[:HEADS_PER_AIV, :],
                        Output[b, t, ht * M : (ht + 1) * M, :],
                    )

    return main


def prepare_indices(indices, kv_len, start):
    """Return a sorted, unique prefix and its length for each query row."""
    positions = torch.arange(indices.shape[1], device=indices.device, dtype=torch.int64)
    cutoff = (positions + start).view(1, -1, 1, 1)
    valid = (indices >= 0) & (indices < kv_len) & (indices <= cutoff)
    ordered = torch.where(valid, indices, kv_len).sort(dim=-1).values
    repeated = ordered[..., 1:] == ordered[..., :-1]
    selected = (
        torch.cat((ordered[..., :1], torch.where(repeated, kv_len, ordered[..., 1:])), dim=-1)
        .sort(dim=-1)
        .values
    )
    return selected, (selected < kv_len).sum(-1, dtype=torch.int32).contiguous()


@functools.lru_cache(maxsize=32)
def compile_tail(
    batch, seq, heads, kv_len, topk, scale, cube_cores, device, dtype="bfloat16", prefix=None
):
    target = tilelang.tvm.target.Target("ascend")
    with target:
        program = dense_attention_tail(
            batch, seq, heads, kv_len, topk, scale, cube_cores, dtype, prefix
        )
        return tilelang.compile(program, target=target, out_idx=[])


def forward_d576(q, kv, indices, start, scale, cube_cores, vector_cores):
    batch, seq, heads, _ = q.shape
    if indices.shape[-1] in (1024, 2048) and (batch * seq) % 8 == 0:
        reuse = _reuse_kv(
            seq, heads, kv.shape[1], indices.shape[-1], str(q.dtype).removeprefix("torch.")
        )
        selected, lengths = compact(
            indices.contiguous(), kv.shape[1], start, vector_cores, fuse_wide=reuse
        )
    else:
        selected, lengths = prepare_indices(indices, kv.shape[1], start)
    result = q.new_empty((batch, seq, heads, 512))
    prefix = None
    if (
        batch == 1
        and seq % 256 == 0
        and 128 % cube_cores == 0
        and start >= 0
        and start % 128 == 0
        and start + seq <= selected.shape[-1]
    ):
        prefix = start
    kernel = compile_tail(
        batch,
        seq,
        heads,
        kv.shape[1],
        selected.shape[-1],
        scale,
        cube_cores,
        q.device.index,
        "float16" if q.dtype == torch.float16 else "bfloat16",
        prefix,
    )
    kernel(q.contiguous(), kv.contiguous(), selected, lengths, result)
    return result
