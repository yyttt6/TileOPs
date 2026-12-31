"""Query-lane FlashAttention forward kernel for Ascend MHA."""

import math
from dataclasses import dataclass

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

# A new Q segment incurs pipeline fill/drain even if it has few KV tiles.
# Charge about 2.5 us at nominal 950DT rates (4 x 128^3 x 4 FLOPs per core).
# Both stages must use the same spacing between successive Q tiles.
SPLIT_OVERHEAD = 4


@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 2
    kv_slots: int = 2


def flash_attention_fwd(
    q_len,
    kv_len,
    head_dim=128,
    *,
    out_dtype="bfloat16",
    softmax_scale=None,
    num_blocks=None,
    tiling=None,
    split_kv=False,
):
    tiling = tiling or FwdTiling()

    # Expand config into compile-time local scalars so the hygienic T.macro
    # definitions below capture plain values, not dataclass attribute reads.
    BR = tiling.block_q
    BC = tiling.block_kv
    # One KV tile has no loop-carried softmax state. Route its PV directly
    # to the normalizer, avoiding the pipeline fill/drain and zero rescale.
    SINGLE_KV = isinstance(kv_len, int) and kv_len == BC and not split_kv
    PIPELINE_STAGES = 0 if SINGLE_KV else tiling.num_stages
    KV_SLOTS = tiling.kv_slots
    # In a square one-wave launch all rows use every KV block.
    # Stagger independent DMA starts while keeping each key paired with its value.
    stagger = (
        isinstance(q_len, int)
        and isinstance(kv_len, int)
        and BR == BC == 128
        and head_dim == 128
        and num_blocks == 32
        and not split_kv
        and q_len == kv_len == BR * num_blocks
        and out_dtype == "float32"
        and PIPELINE_STAGES == 2
        and KV_SLOTS == 3
    )
    # On the two-wave rectangular path, issue two independent output
    # rows together. The reduction within each row stays in KV order.
    paired_rows = (
        isinstance(q_len, int)
        and isinstance(kv_len, int)
        and (q_len, kv_len) == (8192, 16384)
        and num_blocks == 32
        and not split_kv
        and out_dtype == "float32"
        and PIPELINE_STAGES == 2
        and KV_SLOTS == 3
    )
    ROWS = BR // 2
    VL = 64  # Ascend fp32 SIMD lane count
    D = head_dim
    dtype = "bfloat16"
    accum_dtype = "float32"
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)

    # Implementation constraints of the SIMD softmax-packing path. These are
    # real limits of the current kernel, not tunables — validate explicitly
    # rather than advertise flexibility the code does not have.
    assert head_dim == 128, "The SIMD packing path requires head_dim == 128."
    assert BR in (64, 128) and BC == 2 * VL
    assert not split_kv or BR == 128
    # Both vector subcores handle half of the query lanes. A full FP32
    # load still reads 64 lanes, including at the final score row.
    SCORE_ROWS = BC + (VL // ROWS - 1)
    SCORE_MASK = "PAT_ALL" if ROWS == VL else "PAT_VL32"
    PACK_MASK = "PAT_VL64" if ROWS == VL else "PAT_VL32"
    if isinstance(q_len, int):
        assert q_len > 0
    if isinstance(kv_len, int):
        assert kv_len > 0 and kv_len % BC == 0

    # Ascend copies clamp GM tails and zero-pad partial L1 tiles.
    NUM_M_TILES = (q_len + BR - 1) // BR
    NUM_KV_BLOCKS = kv_len // BC
    if num_blocks is None:
        NUM_BLOCKS = NUM_M_TILES
        M_TILES_PER_BLOCK = 1
    else:
        assert isinstance(q_len, int) or split_kv, "Explicit num_blocks requires a static q_len."
        NUM_BLOCKS = num_blocks
        assert NUM_BLOCKS > 0
        if not split_kv:
            assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."
        M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS

    is_cast_out = out_dtype != accum_dtype
    assert out_dtype in (accum_dtype, "bfloat16", "float16"), (
        f"out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}."
    )

    assert math.isfinite(scale) and scale > 0
    if split_kv:
        assert num_blocks is not None and not is_cast_out
        if isinstance(q_len, int):
            assert num_blocks <= NUM_M_TILES

    # -- shared T.macros (capture the compile-time locals above) -------------

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, "PAT_ALL")
            if paired_rows:
                for row_pair in T.serial(ROWS // 2):
                    for lane in T.unroll(2, explicit=True):
                        i = row_pair * 2 + lane
                        alpha = S.vld(alpha_ub[i], "BRC_B32")
                        for c in range(0, D, VL):
                            prev = S.vld(O_ub[i, c], "NORM")
                            cur = S.vld(O_tmp_ub[i, c], "NORM")
                            updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)
                            S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")
            else:
                for i in range(ROWS):
                    alpha = S.vld(alpha_ub[i], "BRC_B32")
                    for c in range(0, D, VL):
                        prev = S.vld(O_ub[i, c], "NORM")
                        cur = S.vld(O_tmp_ub[i, c], "NORM")
                        updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)
                        S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")

    @T.macro
    def kv_query_lanes(
        kv,
        K,
        V,
        K_shared,
        V_shared,
        P_shared,
        k_l0a,
        q_l0b,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
    ):
        if not SINGLE_KV:
            T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared)
        T.copy(K_shared, k_l0a)
        T.gemm(k_l0a, q_l0b, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(qk_acc_l0c, S_ub[0:BC, 0:ROWS], unit_flag_ctrl=3)

        with T.SimdVF(latency=1000):
            mask = S.pset(32, SCORE_MASK)
            if not SINGLE_KV:
                previous_max = S.vld(m_ub[0], "NORM")
            packed_mask = S.pset(16, PACK_MASK)
            probability_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS), "bfloat16"
            )
            maximum = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                maximum[i] = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    score = S.vld(S_ub[j + i, 0], "NORM")
                    maximum[i] = S.vmax(maximum[i], score, mask)
            maximum01 = S.vmax(maximum[0], maximum[1], mask)
            maximum23 = S.vmax(maximum[2], maximum[3], mask)
            scaled_max = S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)
            if SINGLE_KV:
                next_max = scaled_max
            else:
                next_max = S.vmax(previous_max, scaled_max, mask)
                alpha = S.vexpdif(previous_max, next_max, mask)
                S.vsts(m_ub[0], next_max, mask, "NORM_B32")
                S.vsts(alpha_ub[0], alpha, mask, "NORM_B32")
            sums = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                sums[i] = S.vdup(T.float32(0), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    value = S.vmuls(S.vld(S_ub[j + i, 0], "NORM"), T.float32(scale), mask)
                    probability = S.vexpdif(value, next_max, mask)
                    sums[i] = S.vadd(sums[i], probability, mask)
                    cast = S.vcvt(probability, "bfloat16", mask, part=0)
                    packed_bits = S.vpack(T.reinterpret(cast, "uint32x64"), part=0)
                    probability_ptr = S.vsstb(
                        T.reinterpret(packed_bits, "bfloat16x128"),
                        probability_ptr,
                        T.int32(((BC + 1) << 16) | 1),
                        packed_mask,
                        update=True,
                    )
            sum01 = S.vadd(sums[0], sums[1], mask)
            sum23 = S.vadd(sums[2], sums[3], mask)
            block_sum = S.vadd(sum01, sum23, mask)
            if SINGLE_KV:
                S.vsts(l_ub[0], block_sum, mask, "NORM_B32")
            else:
                denominator = S.alloc_var(accum_dtype)
                denominator = S.vld(l_ub[0], "NORM")
                S.vmadd(denominator, alpha, block_sum, mask)
                S.vsts(l_ub[0], denominator, mask, "NORM_B32")

        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared)
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared)
        T.copy(P_shared, pv_a_l0)
        T.copy(V_shared, pv_b_l0)
        T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)
        if SINGLE_KV:
            T.dual_copy(pv_acc_l0c, O_ub, unit_flag_ctrl=3)
        else:
            T.dual_copy(pv_acc_l0c, O_tmp_ub, unit_flag_ctrl=3)
            accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF(latency=400):
            init_mask = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)
            S.vsts(l_ub[0], zero, init_mask, "NORM_B32")
            S.vsts(m_ub[0], initial_m, init_mask, "NORM_B32")

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF(latency=142):
            clear_mask = S.pset(32, "PAT_ALL")
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], output_zero, clear_mask, "NORM_B32")

    @T.macro
    def finalize_fp32(mt, O, O_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        with T.SimdVF(latency=193):
            cast_full = S.pset(32, "PAT_ALL")
            for r in range(ROWS):
                for c in range(0, D, VL):
                    ob = S.vcvt(S.vld(O_ub[r, c], "NORM"), out_dtype, cast_full)
                    S.vsts(O_cast_ub[r, c], ob, cast_full, "PK_B32")
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):
        with T.SimdVF(latency=256):
            lse_mask = S.pset(32, "PAT_ALL")
            lse = S.vadd(S.vln(S.vld(l_ub[0], "NORM"), lse_mask), S.vld(m_ub[0], "NORM"), lse_mask)
            S.vsts(lse_ub[0], lse, lse_mask, "NORM_B32")
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR : (mt + 1) * BR])

    # Virtual cost slots have no data. Clip kv_end before launching the loop.
    KV_SPAN = NUM_KV_BLOCKS + SPLIT_OVERHEAD if split_kv else NUM_KV_BLOCKS
    TOTAL_TASKS = NUM_M_TILES * KV_SPAN
    PARTIAL_ROWS = 2 * (NUM_BLOCKS - 1) * BR
    if split_kv:
        PARTIAL_SLOTS = T.ceildiv(T.ceildiv(TOTAL_TASKS, NUM_BLOCKS), KV_SPAN) + 1

    @T.macro
    def forward(Q, K, V, O, LSE, output):
        with T.Kernel(NUM_BLOCKS) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((BC, D), dtype)
            P_shared = T.alloc_l1((BC, BR), dtype)

            qk_a_l0 = T.alloc_l0a((BC, D), dtype)
            qk_b_l0 = T.alloc_l0b((BR, D), dtype)
            pv_a_l0 = T.alloc_l0a((BC, BR), dtype)
            pv_b_l0 = T.alloc_l0b((BC, D), dtype)
            qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)
            pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)

            S_ub = T.alloc_shared((SCORE_ROWS, ROWS), accum_dtype)
            P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
            O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
            O_ub = T.alloc_shared((ROWS, D), accum_dtype)
            m_ub = T.alloc_shared((VL,), accum_dtype)
            l_ub = T.alloc_shared((VL,), accum_dtype)
            alpha_ub = T.alloc_shared((VL,), accum_dtype)
            if split_kv:
                lse_ub = T.alloc_shared((VL,), accum_dtype)
            if not SINGLE_KV:
                T.annotate_buffer_versions(
                    {
                        K_shared: KV_SLOTS,
                        V_shared: KV_SLOTS,
                        qk_acc_l0c: 2,
                        pv_acc_l0c: 2,
                        S_ub: 2,
                        P_nz_ub: 2,
                        alpha_ub: 3,
                        O_tmp_ub: 2,
                    }
                )

            if split_kv:
                flat_begin = bx * TOTAL_TASKS // NUM_BLOCKS
                flat_end = (bx + 1) * TOTAL_TASKS // NUM_BLOCKS
                first_tile = flat_begin // KV_SPAN
                tile_count = PARTIAL_SLOTS
            else:
                first_tile = bx * M_TILES_PER_BLOCK
                tile_count = M_TILES_PER_BLOCK

            for local_mt in T.serial(tile_count):
                mt = first_tile + local_mt
                if split_kv:
                    kv_begin = T.max(flat_begin - mt * KV_SPAN, 0)
                    kv_end = T.min(flat_end - mt * KV_SPAN, NUM_KV_BLOCKS)
                else:
                    kv_begin = 0
                    kv_end = NUM_KV_BLOCKS
                if not split_kv or kv_begin < kv_end:
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])

                    if SINGLE_KV:
                        T.copy(K[0:BC, 0:D], K_shared)
                    T.copy(Q_shared, qk_b_l0)

                    if not SINGLE_KV:
                        init_m_l(m_ub, l_ub)
                        clear_O_ub(O_ub)

                    for kv in T.Pipelined(
                        kv_end - kv_begin,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_query_lanes(
                            (kv + mt * 2) % NUM_KV_BLOCKS if stagger else kv_begin + kv,
                            K,
                            V,
                            K_shared,
                            V_shared,
                            P_shared,
                            qk_a_l0,
                            qk_b_l0,
                            pv_a_l0,
                            pv_b_l0,
                            qk_acc_l0c,
                            pv_acc_l0c,
                            S_ub,
                            P_nz_ub,
                            O_tmp_ub,
                            O_ub,
                            m_ub,
                            l_ub,
                            alpha_ub,
                        )

                    if split_kv:
                        # A core owns at least one Q tile's worth of KV blocks.
                        # Only its first and last tiles can meet another core.
                        if kv_begin == 0 and kv_end == NUM_KV_BLOCKS:
                            finalize_fp32(mt, output, O_ub, l_ub)
                        else:
                            slot = 2 * bx - T.if_then_else(kv_begin > 0, 1, 0)
                            store_lse(slot, LSE, m_ub, l_ub, lse_ub)
                            finalize_fp32(slot, O, O_ub, l_ub)
                    elif is_cast_out:
                        # Byte reinterpretation only: aliases O_ub, consumes no extra
                        # UB capacity or buffer versions.
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(mt, O, O_ub, l_ub)

    if split_kv:

        @T.prim_func
        def partial(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((PARTIAL_ROWS, D), accum_dtype),
            LSE: T.Buffer((PARTIAL_ROWS,), accum_dtype),
            output: T.Buffer((q_len, D), accum_dtype),
        ):
            forward(Q, K, V, O, LSE, output)

        return partial

    @T.prim_func
    def main(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((q_len, D), out_dtype),
    ):
        forward(Q, K, V, O, O, O)

    return main
