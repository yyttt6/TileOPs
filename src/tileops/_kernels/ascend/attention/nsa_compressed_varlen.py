"""Ascend attention over the closed compressed chunks of each packed request."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout

from tileops._kernels.ascend.attention.nsa_common import (
    calibrated_cube_blocks,
    check_inputs,
    normalize_cast_rows,
    vector_aligned,
)
from tileops._kernels.attention.call_spec import NSACall, NSACompressedFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendNSACompressedFwdVarlenKernel"]

# The three compressed manifest call configurations, in the dtypes they run in.
# ``refusal`` reads the same table.
_CONFIGURATIONS = (
    (8, 8192, 256, 32, 2, 128, 128, 32, 0.08838834764831845, torch.float16),
    (4, 4096, 128, 32, 2, 128, 128, 32, 0.08838834764831845, torch.float16),
    (2, 1024, 33, 32, 2, 128, 128, 32, 0.08838834764831845, torch.bfloat16),
)

# What actually has to match for dispatch: the model profile, not the packed
# length. `batch`, `c_seq_len` and `chunk_num` reach the kernel as runtime sizes,
# so any request mix over this profile reuses the same compiled binary.
_PROFILES = (
    (32, 2, 128, 128, 32, 0.08838834764831845, torch.float16),
    (32, 2, 128, 128, 32, 0.08838834764831845, torch.bfloat16),
)


def _make_nsa_compressed_varlen_kernel(
    heads: int,
    heads_kv: int,
    dim_k: int,
    dim_v: int,
    block_size: int,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """Build one persistent token/head-tile program over *dynamic* packed lengths.

    Only the model constants are compile-time here: ``tokens``, ``batch`` and
    ``chunk_num`` are dynamic, so a single binary serves every request mix.  The
    grid and the step count are runtime values, and the per-task guard keeps the
    tail empty rather than specialized.
    """
    assert heads_kv > 0 and heads % heads_kv == 0
    assert heads // heads_kv % 16 == 0
    assert dim_k in (64, 128) and dim_v in (64, 128)
    assert block_size > 0 and num_blocks > 0
    assert dtype in ("float16", "bfloat16")
    head_tile = 16
    # For this profile each token contributes 16 rows per KV head.
    # Eight adjacent positions with the same closed chunks fill a 128-row tile.
    grouped = (heads, heads_kv, dim_k, dim_v, block_size, num_blocks) == (32, 2, 128, 128, 32, 32)
    vector_rows = 64 if grouped else 8
    key_tile = 32
    softmax_tile = 64
    head_groups = heads // heads_kv // head_tile
    token_tasks = heads_kv * head_groups
    tokens = T.dynamic("tokens")
    batch = T.dynamic("batch")
    chunk_num = T.dynamic("chunk_num")
    tasks = tokens * token_tasks
    grid = T.min(num_blocks, tasks)
    steps = T.ceildiv(tasks, grid)
    normalize_rows = normalize_cast_rows(vector_rows, dim_v, dtype)

    @T.macro
    def softmax_simd(scores, maximum, alpha, block_sum, probabilities, valid, first):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(0, "int32")
            valid_mask = T.simd.vcmps(lanes, T.cast(valid, "int32"), full, op="lt")
            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for row in T.serial(vector_rows):
                score = T.simd.vld(scores[row, 0])
                scaled = T.simd.vmuls(score, scale, full)
                masked = T.simd.vsel(scaled, negative_infinity, valid_mask)
                block_max = T.simd.vdupv(T.simd.vcmax(masked, full), full)
                row_max = T.simd.alloc_var("float32")
                row_max = block_max
                if not first:
                    previous_max = T.simd.vld(maximum[row], dist="BRC_B32")
                    row_max = T.simd.vmax(previous_max, block_max, full)
                    factor = T.simd.vexpdif(previous_max, row_max, full)
                    T.simd.vsts(alpha[row], factor, one, dist="ONEPT_B32", extent=1)
                T.simd.vsts(maximum[row], row_max, one, dist="ONEPT_B32", extent=1)
                probability = T.simd.vexpdif(masked, row_max, full)
                total = T.simd.vcadd(probability, full)
                T.simd.vsts(block_sum[row], total, one, dist="ONEPT_B32", extent=1)
                converted = T.simd.vcvt(
                    probability, dtype, full, round="ROUND_R", sat=False, part=0
                )
                store_mask = T.simd.pset(32, "PAT_VL16")
                T.simd.vsts(
                    probabilities[row, 0],
                    converted,
                    store_mask,
                    dist="PK_B32",
                    extent=16,
                )
                second_indices = T.simd.vci(16, "int32")
                second_indices = T.simd.vand(
                    T.reinterpret(second_indices, "uint32x64"),
                    T.simd.vdup(T.uint32(63), "uint32", full),
                    full,
                )
                second = T.simd.vselr(probability, second_indices)
                converted_second = T.simd.vcvt(
                    second, dtype, full, round="ROUND_R", sat=False, part=0
                )
                T.simd.vsts(
                    probabilities[row, 16],
                    converted_second,
                    store_mask,
                    dist="PK_B32",
                    extent=16,
                )

    @T.macro
    def parallel_softmax(scores, maximum, alpha, block_sum, probabilities, valid, first):
        # One FP32 vector contains four tokens by sixteen query heads.
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            packed_mask = T.simd.pset(16, "PAT_VL64")
            neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
            zero = T.simd.vdup(T.float32(0), "float32", full)
            high = T.simd.alloc_var("float32")
            if first:
                high = neg
            else:
                prior = T.simd.vld(maximum[0])
                high = prior
            for row in T.serial(valid):
                raw = T.simd.vmuls(T.simd.vld(scores[row, 0]), scale, full)
                high = T.simd.vmax(high, raw, full)
            if not first:
                T.simd.vsts(alpha[0], T.simd.vexpdif(prior, high, full), full)
            T.simd.vsts(maximum[0], high, full)
            total = T.simd.alloc_var("float32")
            total = zero
            # Only the closed prefix participates in softmax. The PV tile
            # still consumes all 32 columns, including its zero padding.
            for key in T.serial(valid):
                x = T.simd.vmuls(T.simd.vld(scores[key, 0]), scale, full)
                p = T.simd.vexpdif(x, high, full)
                total = T.simd.vadd(total, p, full)
                y = T.simd.vcvt(p, dtype, full, round="ROUND_R", sat=False, part=0)
                packed = T.simd.vpack(T.reinterpret(y, "uint32x64"), part=0)
                T.simd.vsstb(
                    T.reinterpret(packed, dtype + "x128"),
                    probabilities[key, 0],
                    T.int32(33 << 16),
                    packed_mask,
                )
            padding = T.reinterpret(T.simd.vdup(T.uint32(0), "uint32"), dtype + "x128")
            for key in T.serial(valid, 32):
                T.simd.vsstb(padding, probabilities[key, 0], T.int32(33 << 16), packed_mask)
            T.simd.vsts(block_sum[0], total, full)

    if grouped:
        return _grouped_chunks(dtype, parallel_softmax)

    @T.prim_func
    def main(
        q: T.Tensor((tokens, heads, dim_k), dtype),
        k_cmp: T.Tensor((chunk_num, heads_kv, dim_k), dtype),
        v_cmp: T.Tensor((chunk_num, heads_kv, dim_v), dtype),
        offsets: T.Tensor((batch + 1,), "int32"),
        chunk_offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        output: T.Tensor((tokens, heads, dim_v), dtype),
        lse: T.Tensor((tokens, heads), "float32"),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((head_tile, dim_k), dtype)
            k_l1 = T.alloc_l1((key_tile, dim_k), dtype)
            v_l1 = T.alloc_l1((key_tile, dim_v), dtype)
            p_l1 = T.alloc_l1((head_tile, key_tile), dtype)
            q_l0 = T.alloc_l0a((head_tile, dim_k), dtype)
            k_l0 = T.alloc_l0b((key_tile, dim_k), dtype)
            p_l0 = T.alloc_l0a((head_tile, key_tile), dtype)
            v_l0 = T.alloc_l0b((dim_v, key_tile), dtype)
            scores_l0c = T.alloc_l0c((head_tile, key_tile), "float32")
            value_l0c = T.alloc_l0c((head_tile, dim_v), "float32")
            keys = T.alloc_shared((key_tile // 2, dim_k), dtype)
            values = T.alloc_shared((key_tile // 2, dim_v), dtype)
            scores = T.alloc_shared((vector_rows, softmax_tile), "float32")
            probabilities = T.alloc_shared((vector_rows + 1, key_tile), dtype)
            value_tile = T.alloc_shared((vector_rows, dim_v), "float32")
            result = T.alloc_shared((vector_rows, dim_v), dtype)
            block_sum = T.alloc_shared((vector_rows,), "float32")
            # LSE consumes the eight row scalars in one vector load. Pad its
            # sources to a full register so that load stays within each buffer.
            maximum = T.alloc_shared((softmax_tile,), "float32")
            denominator = T.alloc_shared((softmax_tile,), "float32")
            numerator = T.alloc_shared((vector_rows, dim_v), "float32")
            alpha = T.alloc_shared((vector_rows,), "float32")
            lse_values = T.alloc_shared((vector_rows,), "float32")
            T.annotate_layout(
                {
                    probabilities: make_ascend_compact_nz_layout(probabilities),
                }
            )
            # A prepared QK tile and the preceding tile's PV operands coexist.
            # Keep the online softmax state outside that two-slot lifetime.
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: 2,
                    v_l1: 2,
                    p_l1: 2,
                    q_l0: 1,
                    k_l0: 2,
                    p_l0: 2,
                    v_l0: 2,
                    scores_l0c: 2,
                    value_l0c: 2,
                    keys: 2,
                    values: 2,
                    scores: 2,
                    probabilities: 2,
                    value_tile: 2,
                    result: 1,
                    block_sum: 2,
                    maximum: 1,
                    denominator: 1,
                    numerator: 1,
                    alpha: 2,
                    lse_values: 1,
                }
            )

            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    token_row = task // token_tasks
                    kv_head = task % token_tasks // head_groups
                    head_group = task % head_groups
                    head_start = kv_head * (head_groups * head_tile) + head_group * head_tile
                    request = token_indices[token_row, 0]
                    position = token_indices[token_row, 1]
                    token = offsets[request] + position
                    chunk_begin = chunk_offsets[request]
                    closed = (position + 1) // block_size

                    if closed > 0:
                        T.copy(q[token, head_start : head_start + head_tile, :], q_l1)
                        T.copy(q_l1, q_l0)
                        for tile in T.Pipelined(
                            T.ceildiv(closed, key_tile),
                            num_stages=2,
                            annotations={"enable_offset": True},
                        ):
                            start = tile * key_tile
                            valid = T.min(key_tile, closed - start)
                            # Offset the consumers by one iteration: QK for tile
                            # i+1 can run while the AIVs normalize tile i for PV.
                            with T.Stage(0):
                                # Both AIVs read contiguous rows. The tail is zeroed before
                                # DMA so future summaries, including NaNs, are never read.
                                load_start = T.cast(
                                    chunk_begin + start + sid * (key_tile // 2), "int32"
                                )
                                local_valid = T.max(
                                    0, T.min(key_tile // 2, valid - sid * (key_tile // 2))
                                )
                                if local_valid < key_tile // 2:
                                    with T.SimdVF():
                                        zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                                        zero = T.reinterpret(zero_bits, dtype + "x128")
                                        key_mask = T.simd.pset(
                                            16, "PAT_ALL" if dim_k == 128 else "PAT_VL64"
                                        )
                                        value_mask = T.simd.pset(
                                            16, "PAT_ALL" if dim_v == 128 else "PAT_VL64"
                                        )
                                        for row in T.serial(local_valid, key_tile // 2):
                                            T.simd.vsts(
                                                keys[row, 0],
                                                zero,
                                                key_mask,
                                                dist="NORM_B16",
                                                extent=dim_k,
                                            )
                                            T.simd.vsts(
                                                values[row, 0],
                                                zero,
                                                value_mask,
                                                dist="NORM_B16",
                                                extent=dim_v,
                                            )
                                if local_valid > 0:
                                    T.copy(
                                        k_cmp[
                                            load_start : load_start + local_valid,
                                            kv_head,
                                            :,
                                        ],
                                        keys[:local_valid, :],
                                    )
                                    T.copy(
                                        v_cmp[
                                            load_start : load_start + local_valid,
                                            kv_head,
                                            :,
                                        ],
                                        values[:local_valid, :],
                                    )
                                T.dual_copy(keys, k_l1)
                                T.dual_copy(values, v_l1)
                                T.copy(k_l1, k_l0)
                                # Transpose in the L1-to-L0 path, retaining coalesced GM reads.
                                T.copy(v_l1, v_l0, transpose=True)
                                T.gemm(
                                    q_l0,
                                    k_l0,
                                    scores_l0c,
                                    transpose_B=True,
                                    clear_accum=True,
                                )
                                T.dual_copy(scores_l0c, scores[:, :key_tile])
                            with T.Stage(1):
                                softmax_simd(
                                    scores,
                                    maximum,
                                    alpha,
                                    block_sum,
                                    probabilities,
                                    valid,
                                    tile == 0,
                                )
                                T.dual_copy(probabilities[:vector_rows, :], p_l1)
                                T.copy(p_l1, p_l0)
                                T.gemm(
                                    p_l0,
                                    v_l0,
                                    value_l0c,
                                    transpose_B=True,
                                    clear_accum=True,
                                )
                                T.dual_copy(value_l0c, value_tile)
                                if tile == 0:
                                    with T.SimdVF():
                                        mask = T.simd.pset(32, "PAT_ALL")
                                        one = T.simd.pset(32, "PAT_VL1")
                                        for h in T.serial(vector_rows):
                                            total = T.simd.vld(block_sum[h], "BRC_B32")
                                            T.simd.vsts(
                                                denominator[h],
                                                total,
                                                one,
                                                dist="ONEPT_B32",
                                                extent=1,
                                            )
                                            for c in T.serial(dim_v // 64):
                                                value = T.simd.vld(value_tile[h, c * 64])
                                                T.simd.vsts(
                                                    numerator[h, c * 64],
                                                    value,
                                                    mask,
                                                    dist="NORM_B32",
                                                    extent=64,
                                                )
                                else:
                                    with T.SimdVF():
                                        mask = T.simd.pset(32, "PAT_ALL")
                                        one = T.simd.pset(32, "PAT_VL1")
                                        for h in T.serial(vector_rows):
                                            factor = T.simd.vld(alpha[h], "BRC_B32")
                                            total = T.simd.vadd(
                                                T.simd.vmul(
                                                    T.simd.vld(denominator[h], "BRC_B32"),
                                                    factor,
                                                    mask,
                                                ),
                                                T.simd.vld(block_sum[h], "BRC_B32"),
                                                mask,
                                            )
                                            T.simd.vsts(
                                                denominator[h],
                                                total,
                                                one,
                                                dist="ONEPT_B32",
                                                extent=1,
                                            )
                                            for c in T.serial(dim_v // 64):
                                                updated = T.simd.vadd(
                                                    T.simd.vmul(
                                                        T.simd.vld(numerator[h, c * 64]),
                                                        factor,
                                                        mask,
                                                    ),
                                                    T.simd.vld(value_tile[h, c * 64]),
                                                    mask,
                                                )
                                                T.simd.vsts(
                                                    numerator[h, c * 64],
                                                    updated,
                                                    mask,
                                                    dist="NORM_B32",
                                                    extent=64,
                                                )

                        normalize_rows(numerator, denominator, result)
                        with T.SimdVF():
                            rows = T.simd.pset(32, "PAT_VL8")
                            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", rows)
                            one = T.simd.vdup(T.float32(1.0), "float32", rows)
                            total = T.simd.vld(denominator[0])
                            row_maximum = T.simd.vld(maximum[0])
                            positive = T.simd.vcmps(total, T.float32(0.0), rows, op="gt")
                            safe_total = T.simd.vsel(total, one, positive)
                            logarithm = T.simd.vln(safe_total, rows)
                            logsumexp = T.simd.vadd(row_maximum, logarithm, rows)
                            logsumexp = T.simd.vsel(logsumexp, negative_infinity, positive)
                            T.simd.vsts(
                                lse_values[0], logsumexp, rows, dist="NORM_B32", extent=vector_rows
                            )
                    else:
                        with T.SimdVF():
                            full = T.simd.pset(16, "PAT_ALL" if dim_v == 128 else "PAT_VL64")
                            rows = T.simd.pset(32, "PAT_VL8")
                            zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                            zero = T.reinterpret(zero_bits, dtype + "x128")
                            for h in T.serial(vector_rows):
                                T.simd.vsts(result[h, 0], zero, full, dist="NORM_B16", extent=dim_v)
                            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", rows)
                            T.simd.vsts(
                                lse_values[0],
                                negative_infinity,
                                rows,
                                dist="NORM_B32",
                                extent=vector_rows,
                            )
                    # Each SID writes eight adjacent FP32 LSE elements (32 bytes).
                    # The public boundary converts this token-major storage to head-major.
                    lse_start = head_start + sid * vector_rows
                    T.copy(lse_values, lse[token, lse_start : lse_start + vector_rows])
                    T.dual_copy(result, output[token, head_start : head_start + head_tile, :])

    return main


def _grouped_chunks(dtype: str, softmax_simd):
    """Use packed request offsets directly, preserving the token order of both outputs.

    A permutation of token_indices changes the old kernel's work order only.
    Each job here covers the same token positions in offset order. The final
    token of a 32-token chunk can already see that chunk, so each group
    starts one position before a multiple of eight.
    """
    heads, heads_kv, dim_k, dim_v = 32, 2, 128, 128
    group = 8
    tokens = T.dynamic("tokens")
    batch = T.dynamic("batch")
    chunk_num = T.dynamic("chunk_num")
    vector_rows = group * 8
    halves = group // 2
    bm = group * 16

    @T.prim_func
    def main(
        q: T.Tensor((tokens, heads, dim_k), dtype),
        k_cmp: T.Tensor((chunk_num, heads_kv, dim_k), dtype),
        v_cmp: T.Tensor((chunk_num, heads_kv, dim_v), dtype),
        offsets: T.Tensor((batch + 1,), "int32"),
        chunk_offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        output: T.Tensor((tokens, heads, dim_v), dtype),
        lse: T.Tensor((heads, tokens), "float32"),
    ):
        with T.MixedKernel(32, sids=2) as (bx, sid):
            q2 = T.view(q, (tokens, 4096))
            out2 = T.view(output, (tokens, 4096))
            q_l1 = T.alloc_l1((bm, 128), dtype)
            k_l1 = T.alloc_l1((32, 128), dtype)
            v_l1 = T.alloc_l1((128, 32), dtype)
            p_l1 = T.alloc_l1((32, bm), dtype)
            key_a = T.alloc_l0a((32, 128), dtype)
            query_b = T.alloc_l0b((bm, 128), dtype)
            prob_a = T.alloc_l0a((32, bm), dtype)
            value_b = T.alloc_l0b((128, 32), dtype)
            scores_c = T.alloc_l0c((32, bm), "float32")
            pv_c = T.alloc_l0c((bm, 128), "float32")
            qu = T.alloc_shared((vector_rows, 128), dtype)
            qr = T.view(qu, (halves, 2048))
            scores = T.alloc_shared((32, vector_rows), "float32")
            probabilities = T.alloc_shared((33, vector_rows), dtype)
            partial = T.alloc_shared((vector_rows, 128), "float32")
            numerator = T.alloc_shared((vector_rows, 128), "float32")
            result = T.alloc_shared((vector_rows, 128), dtype)
            result_rows = T.view(result, (halves, 2048))
            maximum = T.alloc_shared((vector_rows,), "float32")
            alpha = T.alloc_shared((vector_rows,), "float32")
            denominator = T.alloc_shared((vector_rows,), "float32")
            block_sum = T.alloc_shared((vector_rows,), "float32")
            inverse = T.alloc_shared((vector_rows,), "float32")
            lse_values = T.alloc_shared((16, 8), "float32")
            logrows = T.view(lse_values, (128,))
            T.annotate_buffer_versions(
                {
                    qu: 1,
                    qr: 1,
                    maximum: 1,
                    denominator: 1,
                    numerator: 1,
                    partial: 1,
                    probabilities: 1,
                    scores: 1,
                    result: 1,
                    result_rows: 1,
                }
            )
            T.annotate_layout({probabilities: make_ascend_compact_nz_layout(probabilities)})
            task = T.alloc_var("int32", init=bx)
            for b in T.serial(batch):
                n = offsets[b + 1] - offsets[b]
                # Each position p sees (p+1)//32 closed chunks. Shift by one
                # before grouping so every valid token in a tile agrees.
                jobs = T.ceildiv(n + 1, group) * 2
                while task < jobs:
                    head = task % 2
                    start = (task // 2) * group - 1
                    lo = T.max(0, start)
                    end = T.min(n, start + group)
                    row = offsets[b] + lo + sid * halves
                    live = T.max(0, T.min(halves, end - lo - sid * halves))
                    closed = (start + 1) // 32
                    if closed > 0:
                        if live < halves:
                            with T.SimdVF():
                                T.fill(qu, T.cast(0, dtype))
                        if live > 0:
                            T.copy(
                                q2[row : row + live, head * 2048 : head * 2048 + 2048], qr[:live, :]
                            )
                        T.dual_copy(qu, q_l1)
                        begin = chunk_offsets[b]
                        count = T.min(32, closed)
                        T.copy(k_cmp[begin : begin + count, head, :], k_l1)
                        T.copy(v_cmp[begin : begin + count, head, :], v_l1, transpose=True)
                        T.copy(k_l1, key_a)
                        T.copy(q_l1, query_b)
                        T.gemm(key_a, query_b, scores_c, transpose_B=True, clear_accum=True)
                        T.dual_copy(scores_c, scores)
                        softmax_simd(
                            scores, maximum, alpha, denominator, probabilities, count, True
                        )
                        T.dual_copy(probabilities[:32, :], p_l1)
                        T.copy(p_l1, prob_a)
                        T.copy(v_l1, value_b)
                        T.gemm(
                            prob_a,
                            value_b,
                            pv_c,
                            transpose_A=True,
                            transpose_B=True,
                            clear_accum=True,
                        )
                        T.dual_copy(pv_c, numerator)
                        for tile in T.serial(1, T.ceildiv(closed, 32)):
                            begin = chunk_offsets[b] + tile * 32
                            count = T.min(32, closed - tile * 32)
                            T.copy(k_cmp[begin : begin + count, head, :], k_l1)
                            T.copy(v_cmp[begin : begin + count, head, :], v_l1, transpose=True)
                            T.copy(k_l1, key_a)
                            T.copy(q_l1, query_b)
                            T.gemm(key_a, query_b, scores_c, transpose_B=True, clear_accum=True)
                            T.dual_copy(scores_c, scores)
                            softmax_simd(
                                scores, maximum, alpha, block_sum, probabilities, count, False
                            )
                            T.dual_copy(probabilities[:32, :], p_l1)
                            T.copy(p_l1, prob_a)
                            T.copy(v_l1, value_b)
                            T.gemm(
                                prob_a,
                                value_b,
                                pv_c,
                                transpose_A=True,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            T.dual_copy(pv_c, partial)
                            with T.SimdVF():
                                mask = T.simd.pset(32)
                                one = T.simd.pset(32, "PAT_VL1")
                                for r in T.serial(vector_rows):
                                    factor = T.simd.vld(alpha[r], dist="BRC_B32")
                                    old = T.simd.vld(denominator[r], dist="BRC_B32")
                                    curr = T.simd.vld(block_sum[r], dist="BRC_B32")
                                    total = T.simd.vadd(T.simd.vmul(old, factor, mask), curr, one)
                                    T.simd.vsts(denominator[r], total, one, dist="ONEPT_B32")
                                    for c in T.serial(2):
                                        prev = T.simd.vld(numerator[r, c * 64])
                                        part = T.simd.vld(partial[r, c * 64])
                                        out = T.simd.vadd(
                                            T.simd.vmul(prev, factor, mask), part, mask
                                        )
                                        T.simd.vsts(
                                            numerator[r, c * 64], out, mask, dist="NORM_B32"
                                        )
                        # The 64 row denominators fit in one FP32 vector. Reuse
                        # the safe divisor for LSE and both halves of each value.
                        with T.SimdVF():
                            full = T.simd.pset(32, "PAT_ALL")
                            one = T.simd.vdup(T.float32(1.0), "float32", full)
                            neg = T.simd.vdup(-T.infinity("float32"), "float32", full)
                            den = T.simd.vld(denominator[0])
                            high = T.simd.vld(maximum[0])
                            active = T.simd.vcmps(den, T.float32(0), full, op="gt")
                            safe = T.simd.vsel(den, one, active)
                            reciprocal = T.simd.vdiv(one, safe, full, precision="exact")
                            T.simd.vsts(inverse[0], reciprocal, full)
                            value = T.simd.vadd(high, T.simd.vln(safe, full), full)
                            value = T.simd.vsel(value, neg, active)
                            # The four positions occupy the first half of each
                            # 32-byte local row. Keep DMA source rows aligned.
                            lane = T.reinterpret(T.simd.vci(0, "int32"), "uint32x64")
                            channel = T.simd.vand(
                                lane, T.simd.vdup(T.uint32(15), "uint32", full), full
                            )
                            index = T.simd.vadd(
                                T.simd.vshls(channel, 3, full),
                                T.simd.vshrs(lane, 4, full),
                                full,
                            )
                            T.simd.vscatter(
                                value, T.access_ptr(logrows[0], "w", extent=128), index, full
                            )
                        with T.SimdVF():
                            mask = T.simd.pset(32, "PAT_ALL")
                            zero = T.simd.vdup(T.float32(0), "float32", mask)
                            for r in T.serial(vector_rows):
                                inv = T.simd.vld(inverse[r], dist="BRC_B32")
                                denom = T.simd.vld(denominator[r], dist="BRC_B32")
                                positive = T.simd.vcmps(denom, T.float32(0), mask, op="gt")
                                for j in T.serial(2):
                                    val = T.simd.vld(numerator[r, j * 64])
                                    scaled = T.simd.vmul(val, inv, mask)
                                    normalized = T.simd.vsel(scaled, zero, positive)
                                    packed = T.simd.vcvt(
                                        normalized, dtype, mask, round="ROUND_R", sat=False
                                    )
                                    T.simd.vsts(
                                        result[r, j * 64], packed, mask, dist="PK_B32", extent=64
                                    )
                    else:
                        # An empty causal prefix has zero value and logsumexp -inf.
                        with T.SimdVF():
                            T.fill(result, T.cast(0, dtype))
                            T.fill(logrows, -T.infinity("float32"))
                    if live > 0:
                        T.copy(
                            result_rows[:live, :],
                            out2[row : row + live, head * 2048 : head * 2048 + 2048],
                        )
                        T.copy(
                            lse_values[:, :live], lse[head * 16 : head * 16 + 16, row : row + live]
                        )
                    task += 32
                task -= jobs

    return main


@functools.lru_cache(maxsize=64)
def _compile_nsa_compressed_varlen_kernel(
    heads: int,
    heads_kv: int,
    dim_k: int,
    dim_v: int,
    block_size: int,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """One binary per model profile; packed lengths stay runtime."""
    return tilelang.compile(
        _make_nsa_compressed_varlen_kernel(
            heads,
            heads_kv,
            dim_k,
            dim_v,
            block_size,
            scale,
            dtype,
            num_blocks,
        ),
        target="ascend",
        out_idx=[-2, -1],
    )


class AscendNSACompressedFwdVarlenKernel(Kernel, NSACompressedFwdInterface):
    """Closed-chunk attention for the three compressed manifest workloads.

    The underlying builder keeps DK and DV independent for diagnostics. Public
    dispatch is restricted to the declared metadata shapes and parameters; the
    contents of offsets and chunk_offsets remain runtime inputs.
    """

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: NSACall) -> str | None:
        profile = (
            call.heads,
            call.heads_kv,
            call.dim,
            call.dim_v,
            call.block_size,
            call.scale,
            call.dtype,
        )
        if profile not in _PROFILES:
            return (
                "requires an NSACompressedVarlenFwdOp model profile "
                "(heads, heads_kv, dim, dim_v, block_size, scale, dtype)"
            )
        if call.batch <= 0 or call.c_seq_len <= 0 or call.chunk_num <= 0:
            return "requires positive batch, packed length and compressed chunk count"
        return super().refusal(call)

    def __init__(self, call: NSACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        blocks = calibrated_cube_blocks()
        self._head_major = blocks == 32
        self._compiled = _compile_nsa_compressed_varlen_kernel(
            call.heads,
            call.heads_kv,
            call.dim,
            call.dim_v,
            call.block_size,
            call.scale,
            self.dtype_str,
            blocks,
        )

    def forward(
        self,
        q: torch.Tensor,
        k_cmp: torch.Tensor,
        v_cmp: torch.Tensor,
        offsets: torch.Tensor,
        chunk_offsets: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = q.shape[0]
        batch = offsets.shape[0] - 1
        chunk_num = k_cmp.shape[0]
        if v_cmp.shape[0] != chunk_num:
            raise ValueError(
                f"NSACompressedVarlenFwdOp: k_cmp has {chunk_num} compressed chunks, "
                f"v_cmp has {v_cmp.shape[0]}"
            )
        if token_indices.shape[0] != tokens:
            raise ValueError(
                f"NSACompressedVarlenFwdOp: q has {tokens} tokens, "
                f"token_indices has {token_indices.shape[0]}"
            )
        expected = (
            ("q", q, (tokens, self.call.heads, self.call.dim), self.dtype),
            ("k_cmp", k_cmp, (chunk_num, self.call.heads_kv, self.call.dim), self.dtype),
            (
                "v_cmp",
                v_cmp,
                (chunk_num, self.call.heads_kv, self.call.dim_v),
                self.dtype,
            ),
            ("offsets", offsets, (batch + 1,), torch.int32),
            ("chunk_offsets", chunk_offsets, (batch + 1,), torch.int32),
            ("token_indices", token_indices, (tokens, 2), torch.int32),
        )
        check_inputs(self, expected)
        # The manifest accepts strided inputs. Normalize reads without changing
        # the caller's tensors; vectorized payload loads also need aligned bases.
        normalized = tuple(tensor.contiguous() for _, tensor, _shape, _dtype in expected)
        normalized = tuple(
            vector_aligned(tensor) if i < 3 else tensor for i, tensor in enumerate(normalized)
        )
        output, lse = self._compiled(*normalized)
        return output, lse if self._head_major else lse.T.contiguous()


register_kernel_type("NSACompressedVarlenFwdOp", "ascend", AscendNSACompressedFwdVarlenKernel)
