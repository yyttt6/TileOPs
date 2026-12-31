"""Shared Ascend DSA QK and online softmax building blocks."""


def make_matrix_fill():
    """Write complete SIMD vectors across contiguous two-dimensional UB storage."""
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    @T.macro
    def fill(buf, value, lanes: int):
        mask = S.pset(2048 // lanes)
        vec = S.vdup(value, buf.dtype, mask)
        for i in T.serial(buf.shape[0] * buf.shape[1] // lanes):
            offset = i * lanes
            S.vsts(buf[offset // buf.shape[1], offset % buf.shape[1]], vec, mask)

    return fill


def make_qk_blocks(dim, chunk):
    if dim <= 0 or chunk <= 0 or dim % chunk != 0:
        raise ValueError(f"QK dimension {dim} must be positive and divisible by chunk {chunk} (>0)")
    import tilelang.ascend.language as T

    @T.macro
    def qk_blocks(q_l1, kv_l1, qa, kb, score_c):
        for kd in T.serial(dim // chunk):
            T.copy(q_l1[:, kd * chunk : (kd + 1) * chunk], qa)
            T.copy(kv_l1[:, kd * chunk : (kd + 1) * chunk], kb)
            T.gemm(qa, kb, score_c, transpose_B=True, clear_accum=kd == 0)

    return qk_blocks


def make_softmax_pack(
    HEADS_PER_AIV, BLOCK_TOP_K, VECTOR_LANES, SOFTMAX_SCALE, dtype, accum_dtype, FMA=False
):
    if BLOCK_TOP_K != 128 or VECTOR_LANES != 64:
        raise ValueError("DSA softmax pack requires BLOCK_TOP_K=128 and VECTOR_LANES=64")
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S

    packed_type = dtype + "x128"

    @T.macro
    def softmax_pack(S_ub, P_nz_ub, m_ub, l_ub, alpha_ub, old_m_ub, valid_count):
        # Linear work-size estimate from the validated 32-row hint, not a
        # measured H128 cycle count. Device profiling remains authoritative.
        with T.SimdVF(latency=735 * HEADS_PER_AIV // 32):
            fp32_mask = S.pset(32, "PAT_ALL")
            scalar_mask = S.pset(32, "PAT_VL1")
            bf16_mask = S.pset(16, "PAT_VL128")
            # A finite negative sentinel makes masked exp(score - max) zero
            # for normal logits; it is not IEEE -inf.
            mask_value = S.vdup(T.float32(-3.402823e38), accum_dtype, fp32_mask)
            p_nz_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz_ub[0, 0], "w", HEADS_PER_AIV + 1, BLOCK_TOP_K),
                dtype,
            )
            nz_stride = T.int32(((HEADS_PER_AIV + 1) << 16) | 1)
            valid_lo = S.update_mask(T.uint32(T.min(valid_count, VECTOR_LANES)), width=32)
            valid_hi = S.update_mask(T.uint32(T.max(valid_count - VECTOR_LANES, 0)), width=32)

            for head in range(HEADS_PER_AIV):
                scores_lo = S.vmuls(
                    S.vld(S_ub[head, 0], "NORM"), T.float32(SOFTMAX_SCALE), fp32_mask
                )
                scores_hi = S.vmuls(
                    S.vld(S_ub[head, VECTOR_LANES], "NORM"),
                    T.float32(SOFTMAX_SCALE),
                    fp32_mask,
                )
                masked_lo = S.vsel(scores_lo, mask_value, valid_lo)
                masked_hi = S.vsel(scores_hi, mask_value, valid_hi)
                S.vsts(S_ub[head, 0], masked_lo, fp32_mask, "NORM_B32")
                S.vsts(S_ub[head, VECTOR_LANES], masked_hi, fp32_mask, "NORM_B32")
                max_acc = T.alloc_var("float32x64")
                max_acc = S.vmax(masked_lo, masked_hi, fp32_mask)
                # Online softmax: m_new = max(m_old, block_max).
                old_max = S.vld(m_ub[head], "BRC_B32")
                S.vsts(old_m_ub[head], old_max, scalar_mask, "ONEPT_B32")
                max_acc = S.vmax(max_acc, old_max, fp32_mask)
                row_max = S.vcmax(max_acc, fp32_mask)
                S.vsts(m_ub[head], row_max, scalar_mask, "ONEPT_B32")

            S.mem_bar("VST_VLD")

            # Pack unnormalized P = exp(score - m_new) directly in BF16 NZ.
            zeros = S.vdup(T.float32(0), accum_dtype, fp32_mask)
            even_valid = S.update_mask(T.uint32((valid_count + 1) // 2), width=32)
            odd_valid = S.update_mask(T.uint32(valid_count // 2), width=32)
            for head in range(HEADS_PER_AIV):
                row_max = S.vld(m_ub[head], "BRC_B32")
                even_scores, odd_scores = S.vld2(S_ub[head, 0], "DINTLV_B32")
                even_prob = S.vexpdif(even_scores, row_max, fp32_mask)
                odd_prob = S.vexpdif(odd_scores, row_max, fp32_mask)
                # Explicit zeroing is essential for all-empty rows: finite
                # sentinel minus itself otherwise produces exp(0) == 1.
                even_prob = S.vsel(even_prob, zeros, even_valid)
                odd_prob = S.vsel(odd_prob, zeros, odd_valid)
                sum_acc = S.vadd(even_prob, odd_prob, fp32_mask)
                even_bf16 = S.vcvt(even_prob, dtype, fp32_mask, sat=False, part=0)
                odd_bf16 = S.vcvt(odd_prob, dtype, fp32_mask, sat=False, part=1)
                packed = S.vor(
                    T.reinterpret(even_bf16, "uint16x128"),
                    T.reinterpret(odd_bf16, "uint16x128"),
                    bf16_mask,
                )
                p_nz_ptr = S.vsstb(
                    T.reinterpret(packed, packed_type),
                    p_nz_ptr,
                    nz_stride,
                    bf16_mask,
                    update=True,
                )
                prob_sum = S.vcadd(sum_acc, fp32_mask)
                # alpha = exp(m_old - m_new); l_new = alpha * l_old + sum(P).
                alpha = S.vexpdif(S.vld(old_m_ub[head], "BRC_B32"), row_max, fp32_mask)
                S.vsts(alpha_ub[head], alpha, scalar_mask, "ONEPT_B32")
                if FMA:
                    denominator = S.alloc_var("float32")
                    denominator = S.vld(l_ub[head], "BRC_B32")
                    S.vmadd(denominator, alpha, prob_sum, scalar_mask)
                else:
                    denominator = S.vadd(
                        S.vmul(S.vld(l_ub[head], "BRC_B32"), alpha, fp32_mask),
                        prob_sum,
                        scalar_mask,
                    )
                S.vsts(l_ub[head], denominator, scalar_mask, "ONEPT_B32")

    return softmax_pack
