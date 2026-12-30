"""W8A16 NN GEMM on Ascend 950.

Each AIV expands half of an INT8 panel and scatters directly to NZ in UB.
The Cube consumes these panels through L1 while the next panel is decoded.
Split reductions use FP32 workspace and apply bias once after the reduction.
"""

import torch

from tileops._kernels.gemm.call_spec import GEMMW8A16Call, GEMMW8A16FwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendGEMMW8A16Kernel"]


def _build(M, K, N, dtype, has_offset, bias_dtype, cores):
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.layout import make_ascend_compact_nz_layout

    has_bias = bias_dtype is not None
    bias_type = bias_dtype or dtype
    # Widen contiguous GM loads if a 256-column wave is nearly full.
    # A small remainder can share K over otherwise idle cubes.
    panels = N // 256
    waves = (panels + cores - 1) // cores
    busy = 5 * panels >= 4 * waves * cores
    short_wave = K >= 4096 and cores < panels and 4 * panels <= 5 * cores
    # With a small M, cover one or two waves with 256-byte transfers.
    short_m = M <= 16 and K >= 4096 and 4 * panels > 3 * cores and panels <= 2 * cores
    wide_tile = M <= 128 and N % 256 == 0 and K % 128 == 0 and (busy or short_wave or short_m)
    # For long K and just over half a wave of 128-column tiles,
    # use three-way K partitioning across double-width tiles.
    if M <= 16 and K >= 8192 and 64 * cores < N <= 80 * cores and N % 256 == 0 and K % 384 == 0:
        wide_tile = True
    if (
        128 < M <= 256
        and K >= 1536
        and K % 64 == 0
        and N % 256 == 0
        and 192 * cores < N <= 256 * cores
    ):
        wide_tile = True
    # A shallower (64-wide) K tile keeps large M tiles double buffered.
    # For aligned reductions it also removes clipping from each DMA.
    aligned_mid = (
        32 <= M <= 256 and 1536 <= K <= 7168 and K % 64 == 0 and cores * 128 < N <= cores * 192
    )
    mid = aligned_mid or (
        not wide_tile
        and M <= 160
        and 1536 <= K <= 7168
        and cores * 128 < N <= cores * (160 if M > 64 else 192)
    )
    BN = (160 if cores * 160 >= N else 192) if mid else (256 if wide_tile else 128)
    # For long reductions transfer at least 128 bytes per row, then
    # combine partials directly in the mixed kernel. With shorter K,
    # pack adjacent 64-column rows into one vector without a reduction.
    pair_k = N % 128 == 0 and (K >= 4608 or (K >= 4096 and 56 * cores <= N))
    narrow = (
        M <= 16
        and K % 256 == 0
        and N % 64 == 0
        and not pair_k
        and K >= 2048
        and 32 * cores < N <= 64 * cores
    )
    if narrow:
        BN = 64
    # With a non-aligned leading dimension already requiring clipped
    # transfers, prefer a width that fills more of the first wave.
    irregular = 1536 <= K <= 7168 and K % 16 != 0 and N % 32 != 0
    clip96 = irregular and M <= 96 and 64 * cores < N <= 96 * cores
    clip144 = irregular and mid and M <= 128 and 144 * cores >= N
    if clip96:
        BN = 96
    elif clip144:
        BN = 144
    # Bias stores are 64-wide, dequantization scatters are 128-wide.
    ob = 128 if clip96 else 192 if mid else BN
    pitch_ub = 128 if clip96 else 256 if mid else BN
    stride = 128 if narrow else pitch_ub
    # Keep an entire M slab resident in L0C when there is enough
    # N parallelism. Halve BK to preserve double buffering in L0A.
    tall = 128 < M <= 256 and cores < 2 * ((N + BN - 1) // BN) and K >= 1536
    BM = min(256 if tall else 128, (M + 15) // 16 * 16)
    BK = 64 if tall or wide_tile or aligned_mid else 128
    if mid and not aligned_mid:
        BK = 96 if BN == 160 else 80
    if narrow:
        BK = 256
    elif clip96:
        BK = 160
    elif clip144:
        BK = 112
    R = BK // 2
    MT, NT, KT = (M + BM - 1) // BM, (N + BN - 1) // BN, (K + BK - 1) // BK
    # Distribute long, narrow GEMVs over idle cubes. Split only whole
    # K tiles; each extra workspace row is one FP32 partial reduction.
    parts = 1
    if M <= 16 and K >= 4096 and N % BN == 0 and cores >= 2 * NT:
        parts = max(p for p in range(1, min(32, cores // NT, KT // 8) + 1) if KT % p == 0)
    # Split only the incomplete wave. Keep full waves intact.
    tail = NT % cores
    split_tail = (
        M <= 64
        and M % 8 == 0
        and K >= 8192
        and K % BK == 0
        and N % BN == 0
        and cores < NT <= 4 * cores
        and 0 < 2 * tail <= cores
    )
    short_tail = (
        (M <= 128 or tall)
        and (2048 if M >= 64 else 3072) <= K
        and cores < NT
        and 3 * cores >= 2 * NT
    )
    if split_tail:
        parts = min(cores // tail, KT // 16, 8)
    elif short_tail:
        split_tail = True
        parts = min(cores // tail, KT // 6, 6)
    # Each core can process one or two portions of the last wave.
    # Give the repeated cores complementary intervals of K.
    stagger = (
        M <= 16
        and K >= 4096
        and K % BK == 0
        and N % BN == 0
        and cores < NT < 2 * cores
        and cores < 2 * tail
        and 4 * tail <= 3 * cores
    )
    gap = cores - tail
    levels = (tail + gap - 1) // gap + 1
    # Fuse a split reduction when each core owns just one partial.
    # All AIVs publish their slice before consuming a different slice.
    tail_join = (
        split_tail
        and 2 * cores > NT
        and K >= 4096
        and M <= 64
        and MT == 1
        and K % BK == 0
        and N % BN == 0
        and (cores + tail - 1) // tail <= 8
        and 4 * ((cores + tail - 1) // tail) <= KT
    )
    single_join = not split_tail and 1 < parts <= 8
    joined = tail_join or single_join
    if stagger:
        split_tail = True
        parts = 2
    elif tail_join:
        parts = (cores + tail - 1) // tail
    extra = cores % tail if tail_join else 0
    pitch = NT * BN if split_tail else N
    full = NT - tail
    jobs = (full + cores if joined else full + tail * parts) if split_tail else MT * NT * parts
    blocks = min(cores, jobs)
    out_type = "float32" if parts > 1 else dtype
    direct = joined or stagger or (split_tail and K % BK != 0 and M >= 16)
    # Reuse X across N tiles when the K origin is static.
    preload = (
        not mid
        and (16 if wide_tile or K < 2048 else 4) >= M
        and K % BK == 0
        and N % BN == 0
        and 1536 <= K <= 8192
        and parts == 1
        and not split_tail
    )
    XK = K if preload else BK
    work_rows = parts * tail * BM
    height, width = (BM, N) if direct else (parts * MT * BM, pitch)
    result_type = dtype if direct else out_type
    fused_bias = has_bias and (parts == 1 or direct)
    alias_bias = BM > 128 and BN >= 160 and fused_bias and not direct
    # For weights exceeding L2, retain a prefix and stream the rest.
    keep = 112 * 1024 * 1024 // (N * BK)
    row_group = 4 if M >= 4 else 1
    if single_join:
        row_group = 4 if cores * 4 <= M * NT else (2 if cores * 2 <= M * NT else 1)
    count = ((M + row_group - 1) // row_group) * tail * (BN // 64)
    full_k = K % BK == 0
    full_n = N % BN == 0

    @T.prim_func
    def main(
        X: T.Tensor((M, K), dtype),
        W: T.Tensor((K, N), "int8"),
        Scale: T.Tensor((N,), dtype),
        Offset: T.Tensor((N,), dtype) if has_offset else None,
        Bias: T.Tensor((N,), bias_type) if fused_bias else None,
        Work: T.Tensor((work_rows, BN), "float32") if direct else None,
        Y: T.Tensor((height, width), result_type),
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            xl1 = T.alloc_l1((BM, XK), dtype)
            wl1 = T.alloc_l1((BK, BN), dtype)
            x0 = T.alloc_l0a((BM, BK), dtype)
            w0 = T.alloc_l0b((BN, BK), dtype)
            acc = T.alloc_l0c((BM, BN), "float32")
            scales = T.alloc_shared((stride,), dtype)
            offsets = T.alloc_shared((stride,), dtype)
            raw = T.alloc_shared((R, pitch_ub), "int8")
            panel = T.alloc_shared((R + 1, BN), dtype)
            T.annotate_layout({panel: make_ascend_compact_nz_layout(panel)})
            # Four L1 panels allow dequantization and MMA to overlap
            # in a deep reduction without buffering the resident X.
            if wide_tile and M > 192:
                T.annotate_buffer_versions({raw: 3, panel: 2, wl1: 4, xl1: 4, x0: 2, w0: 2})
            elif preload and K < 2048:
                T.annotate_buffer_versions({raw: 4, panel: 2, wl1: 4, x0: 2, w0: 2})
            elif mid or (M <= 64 and K >= 4096 and not preload):
                T.annotate_buffer_versions({raw: 4, panel: 2, wl1: 4, xl1: 4, x0: 2, w0: 2})
            elif BM >= 64 or not full_k:
                T.annotate_buffer_versions({raw: 4, panel: 2, wl1: 3, xl1: 3, x0: 2, w0: 2})
            else:
                T.annotate_buffer_versions({raw: 4, panel: 2, wl1: 3, x0: 2, w0: 2})
            if joined:
                vpart = T.alloc_shared((BM // 2, BN), "float32")
            if fused_bias:
                bias = T.alloc_shared((ob,), bias_type)
                value = T.alloc_shared((BM // 2, ob), "float32")
                if alias_bias:
                    # Fold each row into its own first half after reading it.
                    out = T.view(value, (BM // 2, 2 * ob), dtype)
                else:
                    out = T.alloc_shared((BM // 2, ob), dtype)
            if preload:
                T.copy(X[:, :], xl1[:M, :])
            for task in T.Persistent([jobs], blocks, bx, group_size=1):
                if split_tail:
                    job = T.Select(task < full, task, full + (task - full) % tail)
                    part = T.Select(task < full, 0, (task - full) // tail)
                    if stagger:
                        pivot = ((job - full) // gap + 1) * KT // levels
                        k0 = T.Select(part == 0, 0, pivot)
                        steps = T.Select(task < full, KT, T.Select(part == 0, pivot, KT - pivot))
                    elif joined and extra:
                        ranges = T.Select(job - full < extra, parts, parts - 1)
                        k0 = (part * KT) // ranges
                        steps = T.Select(task < full, KT, ((part + 1) * KT) // ranges - k0)
                    else:
                        k0 = (part * KT) // parts
                        steps = T.Select(task < full, KT, ((part + 1) * KT) // parts - k0)
                else:
                    job, part = task % (MT * NT), task // (MT * NT)
                    steps = KT // parts
                    k0 = part * steps
                if direct:
                    m, n = 0, job * BN
                else:
                    m, n = job // NT * BM, job % NT * BN
                mr = T.min(BM, M - m)
                nc = BN if full_n else T.min(BN, N - n)
                T.copy(Scale[n : n + nc], scales[:nc])
                if has_offset:
                    T.copy(Offset[n : n + nc], offsets[:nc])
                if fused_bias:
                    T.copy(Bias[n : n + nc], bias[:nc])
                for step in T.Pipelined(steps, num_stages=2):
                    k = (k0 + step) * BK
                    kk = BK if full_k else T.min(BK, K - k)
                    if not preload:
                        T.copy(X[m : m + mr, k : k + kk], xl1[:mr, :kk])
                    start = k + sid * R
                    if full_k:
                        if K * N > 128 * 1024 * 1024:
                            if k < keep * BK:
                                T.copy(
                                    W[start : start + R, n : n + nc],
                                    raw[:, :nc],
                                    l2_cache_ctrl="NORMAL_FV",
                                )
                            else:
                                T.copy(
                                    W[start : start + R, n : n + nc],
                                    raw[:, :nc],
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                        else:
                            T.copy(W[start : start + R, n : n + nc], raw[:, :nc])
                    else:
                        # The final half-tile can be empty. Load one safe
                        # sentinel row in that lane, masked by the GEMM kk.
                        first = T.min(start, K - 1)
                        rows = T.min(R, K - first)
                        T.copy(W[first : first + rows, n : n + nc], raw[:rows, :nc])
                    # Each vector core produces half of K.  Scatter to NZ in
                    # the same VF to avoid a second full read of the UB tile.
                    if narrow:
                        with T.SimdVF():
                            mask = T.simd.pset(16, "PAT_VL64")
                            dst = T.simd.make_ubuf_ptr(
                                T.access_ptr(panel[0, 0], "w", R + 1, BN), dtype
                            )
                            ids = T.simd.vci(0, "int16")
                            lo = T.simd.vand(ids, T.simd.vdup(T.int16(63), "int16"))
                            hi = T.simd.vadds(lo, T.int16(64))
                            scale = T.simd.vselr(T.simd.vld(scales[0]), lo)
                            if has_offset:
                                off = T.simd.vselr(T.simd.vld(offsets[0]), lo)
                            for r in T.serial(R // 2):
                                bytes_ = T.simd.vld(raw[r * 2, 0], dist="UNPK_B8")
                                wide = T.simd.vcvt(bytes_, "float16")
                                if dtype == "bfloat16":
                                    converted = T.simd.vcvt(wide, "bfloat16")
                                else:
                                    converted = wide
                                if has_offset:  # noqa: SIM108 - only the offset variant defines off
                                    adjusted = T.simd.vadd(converted, off)
                                else:
                                    adjusted = converted
                                decoded = T.simd.vmul(adjusted, scale)
                                upper = T.simd.vselr(decoded, hi)
                                dst = T.simd.vsstb(
                                    decoded, dst, T.int32(((R + 1) << 16) | 1), mask, update=True
                                )
                                dst = T.simd.vsstb(
                                    upper, dst, T.int32(((R + 1) << 16) | 1), mask, update=True
                                )
                    else:
                        with T.SimdVF():
                            mask_all = T.simd.pset(16, "PAT_ALL")
                            if clip96:
                                mask_last = T.simd.update_mask(96, 16)
                            elif clip144:
                                mask_last = T.simd.pset(16, "PAT_VL16")
                            else:
                                mask_last = T.simd.pset(16, "PAT_VL32" if BN == 160 else "PAT_VL64")
                            for j in T.Unroll(pitch_ub // 128, explicit=True):
                                dst = T.simd.make_ubuf_ptr(
                                    T.access_ptr(panel[0, j * 128], "w", R + 1, BN - j * 128), dtype
                                )
                                scale = T.simd.vld(scales[j * 128])
                                if has_offset:
                                    off = T.simd.vld(offsets[j * 128])
                                for r in T.serial(R):
                                    bytes_ = T.simd.vld(raw[r, j * 128], dist="UNPK_B8")
                                    wide = T.simd.vcvt(bytes_, "float16")
                                    if dtype == "bfloat16":
                                        converted = T.simd.vcvt(wide, "bfloat16")
                                    else:
                                        converted = wide
                                    if has_offset:
                                        adjusted = T.simd.vadd(converted, off)
                                    else:
                                        adjusted = converted
                                    decoded = T.simd.vmul(adjusted, scale)
                                    if clip96 or (mid and j == 1):
                                        dst = T.simd.vsstb(
                                            decoded,
                                            dst,
                                            T.int32(((R + 1) << 16) | 1),
                                            mask_last,
                                            update=True,
                                        )
                                    else:
                                        dst = T.simd.vsstb(
                                            decoded,
                                            dst,
                                            T.int32(((R + 1) << 16) | 1),
                                            mask_all,
                                            update=True,
                                        )
                    T.dual_copy(panel[:R, :], wl1)
                    if preload:
                        T.copy(xl1[:, k : k + BK], x0)
                    else:
                        T.copy(xl1[:, :kk], x0[:, :kk])
                    T.copy(wl1[:kk, :], w0[:, :kk], transpose=True)
                    T.gemm(
                        x0[:, :kk],
                        w0[:, :kk],
                        acc,
                        transpose_B=True,
                        clear_accum=step == 0,
                        unit_flag_ctrl=T.Select(step == steps - 1, 3, 2),
                    )
                if direct:
                    if task < full:
                        if has_bias:
                            T.dual_copy(acc, value[:, :BN], unit_flag_ctrl=3)
                            with T.SimdVF():
                                for j in T.Unroll(ob // 64, explicit=True):
                                    if bias_type == "float32":
                                        b = T.simd.vld(bias[j * 64])
                                    else:
                                        b = T.simd.vcvt(
                                            T.simd.vld(bias[j * 64], dist="UNPK_B16"), "float32"
                                        )
                                    for i in T.serial(BM // 2):
                                        y = T.simd.vadd(T.simd.vld(value[i, j * 64]), b)
                                        rounded = T.simd.vcvt(y, dtype, sat=False)
                                        T.simd.vsts(out[i, j * 64], rounded, dist="PK_B32")
                            T.dual_copy(out, Y[:, n : n + BN])
                        else:
                            T.copy(acc, Y[:, n : n + BN], unit_flag_ctrl=3)
                    else:
                        row = (task - full) * BM
                        if joined:
                            T.dual_copy(acc, vpart, unit_flag_ctrl=3)
                        else:
                            T.copy(acc, Work[row : row + BM, :], unit_flag_ctrl=3)
                elif fused_bias:
                    T.dual_copy(acc, value[:, :BN], unit_flag_ctrl=3)
                    with T.SimdVF():
                        for j in T.Unroll(ob // 64, explicit=True):
                            if bias_type == "float32":
                                b = T.simd.vld(bias[j * 64])
                            else:
                                b = T.simd.vcvt(
                                    T.simd.vld(bias[j * 64], dist="UNPK_B16"), "float32"
                                )
                            for i in T.serial(BM // 2):
                                y = T.simd.vadd(T.simd.vld(value[i, j * 64]), b)
                                rounded = T.simd.vcvt(y, dtype, sat=False)
                                T.simd.vsts(out[i, j * 64], rounded, dist="PK_B32")
                    T.dual_copy(out[:, :nc], Y[m : m + BM, n : n + nc])
                else:
                    row = part * MT * BM + m
                    if split_tail:
                        T.copy(acc, Y[row : row + BM, n : n + BN], unit_flag_ctrl=3)
                    else:
                        T.copy(acc, Y[row : row + BM, n : n + nc], unit_flag_ctrl=3)

            if joined:
                with T.PerCoreTask():
                    T.dual_copy(vpart, Work[bx * BM : bx * BM + BM, :])
                    T.ascend_sync_inter_arrive("PIPE_MTE3", 15)
                partial = T.alloc_shared((parts, row_group, 64), "float32")
                vec_bias = T.alloc_shared((64,), bias_type)
                vec_y = T.alloc_shared((row_group, 64), dtype)
                with T.PerCoreTask():
                    T.ascend_sync_inter_wait("PIPE_MTE2", 15)
                    first_tile = T.min(count - 1, bx * 2 + sid)
                    fchunk = (M + row_group - 1) // row_group
                    ft = first_tile // (BN // 64)
                    fr = (ft // fchunk) * BM + ft % fchunk * row_group
                    fc = first_tile % (BN // 64) * 64
                    T.copy(Work[fr : fr + row_group, fc : fc + 64], partial[0, :, :])
                for tile in T.Persistent([count], blocks * 2, bx * 2 + sid):
                    tile_col = tile % (BN // 64) * 64
                    chunk = (M + row_group - 1) // row_group
                    result_row = tile // (BN // 64) % chunk * row_group
                    tc = tile // (BN // 64) // chunk
                    col = (full + tc) * BN + tile_col
                    nr = T.min(row_group, M - result_row)
                    if has_bias:
                        T.copy(Bias[col : col + 64], vec_bias)
                    if tile >= blocks * 2:
                        T.copy(
                            Work[
                                tc * BM + result_row : tc * BM + result_row + row_group,
                                tile_col : tile_col + 64,
                            ],
                            partial[0, :, :],
                        )
                    for p in T.Unroll(1, parts, explicit=True):
                        src = (p * tail + tc) * BM + result_row
                        if extra and p == parts - 1:
                            if tc < extra:
                                T.copy(
                                    Work[src : src + row_group, tile_col : tile_col + 64],
                                    partial[p, :, :],
                                )
                            else:
                                with T.SimdVF():
                                    for q in T.serial(row_group):
                                        T.simd.vsts(
                                            partial[p, q, 0], T.simd.vdup(T.float32(0), "float32")
                                        )
                        else:
                            T.copy(
                                Work[src : src + row_group, tile_col : tile_col + 64],
                                partial[p, :, :],
                            )
                    with T.SimdVF():
                        if has_bias:
                            if bias_type == "float32":
                                b = T.simd.vld(vec_bias[0])
                            else:
                                b = T.simd.vcvt(T.simd.vld(vec_bias[0], dist="UNPK_B16"), "float32")
                        for r in T.serial(row_group):
                            vec_acc = T.simd.alloc_var("float32")
                            vec_acc = T.simd.vld(partial[0, r, 0])
                            for p in T.Unroll(1, parts, explicit=True):
                                vec_acc = T.simd.vadd(vec_acc, T.simd.vld(partial[p, r, 0]))
                            if has_bias:
                                vec_acc = T.simd.vadd(vec_acc, b)
                            result = T.simd.vcvt(vec_acc, dtype, sat=False)
                            T.simd.vsts(vec_y[r, 0], result, dist="PK_B32")
                    T.copy(vec_y[:nr, :], Y[result_row : result_row + nr, col : col + 64])

    gemm = tilelang.compile(main, target="ascend", out_idx=[-2, -1] if direct else -1)
    if joined:
        return gemm, None, True
    if direct:
        # Complete tiles go directly to Y. The reduction visits only the
        # last few column tiles, preserving full precision until the store.
        FR = 4
        vectors = min(cores * 2, ((M + FR - 1) // FR) * tail)

        @T.prim_func
        def finish_tail(
            P: T.Tensor((work_rows, BN), "float32"),
            B: T.Tensor((N,), bias_type) if has_bias else None,
            Y: T.Tensor((BM, N), dtype),
        ):
            with T.Kernel(vectors) as vx:
                partial = T.alloc_shared((parts, FR, BN), "float32")
                bias = T.alloc_shared((BN,), bias_type)
                out = T.alloc_shared((FR, BN), dtype)
                for tile in T.Persistent([((M + FR - 1) // FR) * tail], vectors, vx):
                    row, col = tile // tail * FR, (full + tile % tail) * BN
                    rows, cols = T.min(FR, M - row), T.min(BN, N - col)
                    if has_bias:
                        T.copy(B[col : col + cols], bias[:cols])
                    for p in T.Unroll(parts, explicit=True):
                        src = (p * tail + tile % tail) * BM + row
                        T.copy(P[src : src + FR, :], partial[p, :, :])
                    with T.SimdVF():
                        for j in T.Unroll(BN // 64, explicit=True):
                            if has_bias:
                                if bias_type == "float32":
                                    b = T.simd.vld(bias[j * 64])
                                else:
                                    b = T.simd.vcvt(
                                        T.simd.vld(bias[j * 64], dist="UNPK_B16"), "float32"
                                    )
                            for i in T.serial(FR):
                                acc = T.simd.alloc_var("float32")
                                acc = T.simd.vld(partial[0, i, j * 64])
                                for p in T.Unroll(1, parts, explicit=True):
                                    acc = T.simd.vadd(acc, T.simd.vld(partial[p, i, j * 64]))
                                if has_bias:
                                    acc = T.simd.vadd(acc, b)
                                result = T.simd.vcvt(acc, dtype, sat=False)
                                T.simd.vsts(out[i, j * 64], result, dist="PK_B32")
                    T.copy(out[:rows, :cols], Y[row : row + rows, col : col + cols])

        return gemm, tilelang.compile(finish_tail, target="ascend"), True

    if parts == 1:
        return gemm, None, False

    if split_tail:
        FR = 16 if M >= 80 else 8
        vectors = min(cores * 2, ((M + FR - 1) // FR) * NT)

        @T.prim_func
        def finish(
            P: T.Tensor((parts * BM, pitch), "float32"),
            B: T.Tensor((N,), bias_type) if has_bias else None,
            Output: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(vectors) as vx:
                partial = T.alloc_shared((parts, FR, BN), "float32")
                bias = T.alloc_shared((BN,), bias_type)
                out = T.alloc_shared((FR, BN), dtype)
                if FR == 16:
                    T.annotate_buffer_versions({partial: 2, bias: 2, out: 2})
                for tile in T.Persistent([((M + FR - 1) // FR) * NT], vectors, vx):
                    row, col = tile // NT * FR, tile % NT * BN
                    cols = BN if full_n else T.min(BN, N - col)
                    rows = FR if M % FR == 0 else T.min(FR, M - row)
                    if has_bias:
                        T.copy(B[col : col + cols], bias[:cols])
                    T.copy(P[row : row + FR, col : col + BN], partial[0, :, :])
                    if tile % NT >= full:
                        for p in T.Unroll(1, parts, explicit=True):
                            src = p * BM + row
                            T.copy(P[src : src + FR, col : col + BN], partial[p, :, :])
                        with T.SimdVF():
                            for j in T.Unroll(BN // 64, explicit=True):
                                if has_bias:
                                    if bias_type == "float32":
                                        b = T.simd.vld(bias[j * 64])
                                    else:
                                        b = T.simd.vcvt(
                                            T.simd.vld(bias[j * 64], dist="UNPK_B16"), "float32"
                                        )
                                for i in T.serial(FR):
                                    acc = T.simd.alloc_var("float32")
                                    acc = T.simd.vld(partial[0, i, j * 64])
                                    for p in T.Unroll(1, parts, explicit=True):
                                        acc = T.simd.vadd(acc, T.simd.vld(partial[p, i, j * 64]))
                                    if has_bias:
                                        acc = T.simd.vadd(acc, b)
                                    result = T.simd.vcvt(acc, dtype, sat=False)
                                    T.simd.vsts(out[i, j * 64], result, dist="PK_B32")
                    else:
                        with T.SimdVF():
                            for j in T.Unroll(BN // 64, explicit=True):
                                if has_bias:
                                    if bias_type == "float32":
                                        b = T.simd.vld(bias[j * 64])
                                    else:
                                        b = T.simd.vcvt(
                                            T.simd.vld(bias[j * 64], dist="UNPK_B16"), "float32"
                                        )
                                for i in T.serial(FR):
                                    acc = T.simd.alloc_var("float32")
                                    acc = T.simd.vld(partial[0, i, j * 64])
                                    if has_bias:
                                        acc = T.simd.vadd(acc, b)
                                    result = T.simd.vcvt(acc, dtype, sat=False)
                                    T.simd.vsts(out[i, j * 64], result, dist="PK_B32")
                    T.copy(out[:rows, :cols], Output[row : row + rows, col : col + cols])

        return gemm, tilelang.compile(finish, target="ascend", out_idx=-1), False

    # Keep enough rows on each AIV to amortize short, strided copies.
    row_group = 4 if cores * 4 <= M * NT else (2 if cores * 2 <= M * NT else 1)
    count = ((M + row_group - 1) // row_group) * (N // 64)
    vectors = min(cores * 2, count)

    @T.prim_func
    def combine(
        P: T.Tensor((parts * BM, N), "float32"),
        B: T.Tensor((N,), bias_type) if has_bias else None,
        Output: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(vectors) as vx:
            partial = T.alloc_shared((parts, row_group, 64), "float32")
            bias = T.alloc_shared((64,), bias_type)
            out = T.alloc_shared((row_group, 64), dtype)
            for tile in T.Persistent([count], vectors, vx):
                row, col = tile // (N // 64) * row_group, tile % (N // 64) * 64
                nr = T.min(row_group, M - row)
                if has_bias:
                    T.copy(B[col : col + 64], bias)
                for p in T.Unroll(parts, explicit=True):
                    src = p * BM + row
                    T.copy(P[src : src + row_group, col : col + 64], partial[p, :, :])
                with T.SimdVF():
                    if has_bias:
                        if bias_type == "float32":
                            b = T.simd.vld(bias[0])
                        else:
                            b = T.simd.vcvt(T.simd.vld(bias[0], dist="UNPK_B16"), "float32")
                    for r in T.serial(row_group):
                        acc = T.simd.alloc_var("float32")
                        acc = T.simd.vld(partial[0, r, 0])
                        for p in T.Unroll(1, parts, explicit=True):
                            acc = T.simd.vadd(acc, T.simd.vld(partial[p, r, 0]))
                        if has_bias:
                            acc = T.simd.vadd(acc, b)
                        result = T.simd.vcvt(acc, dtype, sat=False)
                        T.simd.vsts(out[r, 0], result, dist="PK_B32")
                T.copy(out[:nr, :], Output[row : row + nr, col : col + 64])

    return gemm, tilelang.compile(combine, target="ascend", out_idx=-1), False


class AscendGEMMW8A16Kernel(Kernel, GEMMW8A16FwdInterface):
    """Stream per-channel dequantized weights into a dense FP16 or BF16 product."""

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: GEMMW8A16Call) -> str | None:
        if min(call.m, call.k, call.n) <= 0:
            return "requires positive M, K and N"
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires FP16 or BF16 activations"
        return super().refusal(call)

    def __init__(self, call: GEMMW8A16Call):
        super().__init__(device_index=call.device.index)
        props = torch.npu.get_device_properties(call.device.index)
        cores = min(props.cube_core_num, props.vector_core_num // 2)
        self._gemm, self._reduce, self._direct = _build(
            call.m,
            call.k,
            call.n,
            str(call.dtype).split(".")[-1],
            call.has_offset,
            str(call.bias_dtype).split(".")[-1] if call.bias_dtype is not None else None,
            cores,
        )

    def forward(self, x, weight, scale, offset=None, bias=None) -> torch.Tensor:
        # Static optional parameters disappear from the compiled ABI. A standalone
        # split-K reduction accepts the bias itself; the main pass never reads it.
        offset_args = () if offset is None else (offset,)
        bias_args = () if bias is None else (bias,)
        if self._direct:
            work, y = self._gemm(x, weight, scale, *offset_args, *bias_args)
            if self._reduce is not None:
                self._reduce(work, *bias_args, y)
        elif self._reduce is not None:
            partials = self._gemm(x, weight, scale, *offset_args)
            y = self._reduce(partials, *bias_args)
        else:
            y = self._gemm(x, weight, scale, *offset_args, *bias_args)
        return y[: x.shape[0]]


register_kernel_type("GEMMW8A16FwdOp", "ascend", AscendGEMMW8A16Kernel)
