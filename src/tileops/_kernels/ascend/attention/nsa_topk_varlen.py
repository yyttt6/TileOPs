"""Ascend Native Sparse Attention (NSA) compressed-block selection."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.ascend.attention.nsa_common import (
    calibrated_cube_blocks,
    check_inputs,
    vector_aligned,
)
from tileops._kernels.attention.call_spec import NSACall, NSATopKFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendNSATopKVarlenKernel"]

# The five manifest call configurations this implementation serves, in both dtypes.
# ``refusal`` reads the same table.
_CONFIGURATIONS = (
    (8, 8192, 32, 2, 128, 256, 16, 32, 1.0),
    (4, 4096, 32, 2, 128, 128, 16, 32, 1.0),
    (3, 5153, 32, 2, 128, 163, 16, 32, 0.08838834764831845),
    (1, 16384, 32, 2, 128, 256, 32, 64, 0.08838834764831845),
    (4, 8192, 64, 2, 64, 256, 8, 32, 0.125),
)

# Dispatch matches the model profile only: `batch`, `c_seq_len` and `chunk_num` are
# runtime sizes, so every packed length over one profile shares a binary. Each row is
# (batch, c_seq_len, heads, heads_kv, dim, chunk_num, selected_blocks, block_size, scale),
# so the profile keeps indices 2, 3, 4, 6, 7 and 8, deduplicated in order.
_PROFILES = tuple(
    dict.fromkeys((row[2], row[3], row[4], row[6], row[7], row[8]) for row in _CONFIGURATIONS)
)

# Compressed chunks one binary can rank. Buffers are sized to this capacity, so a
# shorter compressed history costs a larger footprint but never a recompilation.
CHUNK_CAPACITY = 256

# Packed tokens one binary can rank. The step count is a lexical constant derived
# from this capacity (see the builder), so calls pick the smallest bucket that holds
# them; a call at a bucket boundary costs no empty steps at all.
_TOKEN_BUCKETS = (512, 1024, 2048, 4096, 8192, 16384, 32768)


def token_bucket(tokens: int) -> int:
    """The smallest compiled capacity that holds *tokens* packed tokens."""
    for bucket in _TOKEN_BUCKETS:
        if tokens <= bucket:
            return bucket
    raise ValueError(f"at most {_TOKEN_BUCKETS[-1]} packed tokens per call, got {tokens}")


def _make_nsa_topk_varlen_kernel(
    batch: int,
    token_capacity: int,
    heads: int,
    heads_kv: int,
    dim: int,
    selected_blocks: int,
    block_size: int,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """Share one QK tile across adjacent queries within a request.

    The request count, token bucket and model profile are compile-time
    parameters. Packed lengths and request offsets are runtime inputs.
    """
    assert batch > 0 and token_capacity > 0
    assert (
        heads,
        heads_kv,
        dim,
        selected_blocks,
        block_size,
        scale,
    ) in _PROFILES, "Ascend NSA TopK supports the five declared model profiles"
    assert dtype in ("float16", "bfloat16")
    assert num_blocks > 0
    group = heads // heads_kv
    # Two vector cores each rank at most 64 rows of the shared QK tile.
    per_vector = 64 // group
    span = per_vector * 2
    rows = group * per_vector
    assert block_size % span == 0
    chunk_pad = CHUNK_CAPACITY
    tokens = T.dynamic("tokens")
    chunk_num = T.dynamic("chunk_num")
    # Padding at each request end costs at most span - 1 positions.
    # This bounds the sum of the per-request tile counts without a host read.
    tile_bound = (tokens + batch * (span - 1)) // span
    tasks = tile_bound * heads_kv
    # The step count and the grid must be lexical constants: with a symbolic bound,
    # InsertSync cannot prove the two AIVs touch disjoint regions and rejects the
    # kernel (`uncovered AIV1.V -> AIV0.V dependency`). The capacity bound costs only
    # the empty tail steps of the chosen bucket, which `task < tasks` skips.
    grid = num_blocks
    steps = (((token_capacity + batch * (span - 1)) // span) * heads_kv + grid - 1) // grid

    def make_compute(width):
        @T.macro
        def rank_query(u, current, candidates, closed, scores, row_maximum, importance, selected):
            with T.SimdVF():
                full = T.simd.pset(32, "PAT_ALL")
                lanes = T.simd.vci(0, "int32")
                selected_mask = T.simd.vcmps(lanes, selected_blocks, full, op="lt")
                missing = T.simd.vdup(T.int32(-1), "int32", full)
                T.simd.vsts(selected[0], missing, selected_mask, extent=selected_blocks)
            # Keep the masked scores and softmax reductions in vector registers.
            # Only the per-head LSE crosses UB between the two SIMD phases.
            with T.SimdVF():
                full = T.simd.pset(32, "PAT_ALL")
                one = T.simd.pset(32, "PAT_VL1")
                negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
                ids0 = T.simd.vci(0, "int32")
                closed0 = T.simd.vcmps(ids0, T.cast(closed, "int32"), full, op="lt")
                if width >= 128:
                    ids1 = T.simd.vci(64, "int32")
                    closed1 = T.simd.vcmps(ids1, T.cast(closed, "int32"), full, op="lt")
                if width >= 256:
                    ids2 = T.simd.vci(128, "int32")
                    ids3 = T.simd.vci(192, "int32")
                    closed2 = T.simd.vcmps(ids2, T.cast(closed, "int32"), full, op="lt")
                    closed3 = T.simd.vcmps(ids3, T.cast(closed, "int32"), full, op="lt")
                for g in T.serial(group):
                    score0 = T.simd.vsel(
                        T.simd.vld(scores[u * group + g, 0]), negative_infinity, closed0
                    )
                    maximum = T.simd.alloc_var("float32")
                    maximum = T.simd.vcmax(score0, full)
                    if width >= 128:
                        score1 = T.simd.vsel(
                            T.simd.vld(scores[u * group + g, 64]), negative_infinity, closed1
                        )
                        maximum = T.simd.vmax(maximum, T.simd.vcmax(score1, full), full)
                    if width >= 256:
                        score2 = T.simd.vsel(
                            T.simd.vld(scores[u * group + g, 128]), negative_infinity, closed2
                        )
                        score3 = T.simd.vsel(
                            T.simd.vld(scores[u * group + g, 192]), negative_infinity, closed3
                        )
                        maximum = T.simd.vmax(maximum, T.simd.vcmax(score2, full), full)
                        maximum = T.simd.vmax(maximum, T.simd.vcmax(score3, full), full)
                    row_max = T.simd.vdupv(maximum, full)
                    total = T.simd.alloc_var("float32")
                    total = T.simd.vcadd(T.simd.vexpdif(score0, row_max, full), full)
                    if width >= 128:
                        total = T.simd.vadd(
                            total, T.simd.vcadd(T.simd.vexpdif(score1, row_max, full), full), full
                        )
                    if width >= 256:
                        total = T.simd.vadd(
                            total, T.simd.vcadd(T.simd.vexpdif(score2, row_max, full), full), full
                        )
                        total = T.simd.vadd(
                            total, T.simd.vcadd(T.simd.vexpdif(score3, row_max, full), full), full
                        )
                    lse = T.simd.vadd(row_max, T.simd.vln(T.simd.vdupv(total, full), full), full)
                    T.simd.vsts(row_maximum[g], lse, one, dist="ONEPT_B32", extent=1)
            with T.SimdVF():
                full = T.simd.pset(32, "PAT_ALL")
                negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
                for part in T.serial(width // 64):
                    ids = T.simd.vci(part * 64, "int32")
                    # The three priority blocks are emitted separately. For
                    # the other closed blocks, rank the unmodified sum.
                    positive = T.simd.vcmps(ids, T.int32(0), full, op="gt")
                    interior = T.simd.vcmps(ids, T.cast(current - 1, "int32"), positive, op="lt")
                    value = T.simd.alloc_var("float32")
                    value = T.simd.vdup(T.float32(0.0), "float32", full)
                    for g in T.serial(group):
                        lse = T.simd.vld(row_maximum[g], dist="BRC_B32")
                        score = T.simd.vld(scores[u * group + g, part * 64])
                        probability = T.simd.vexpdif(score, lse, full)
                        value = T.simd.vadd(value, probability, full)
                    T.simd.vsts(
                        importance[0, part * 64],
                        T.simd.vsel(value, negative_infinity, interior),
                        full,
                    )

            # Rank the remaining candidates in one VF. Keep their scores in
            # registers across selections, breaking equal scores by lowest ID.
            with T.SimdVF():
                mask = T.simd.pset(32, "PAT_ALL")
                one = T.simd.pset(32, "PAT_VL1")
                importance0 = T.simd.alloc_var("float32")
                importance0 = T.simd.vld(importance[0, 0])
                if width >= 128:
                    importance1 = T.simd.alloc_var("float32")
                    importance1 = T.simd.vld(importance[0, 64])
                if width >= 256:
                    importance2 = T.simd.alloc_var("float32")
                    importance3 = T.simd.alloc_var("float32")
                    importance2 = T.simd.vld(importance[0, 128])
                    importance3 = T.simd.vld(importance[0, 192])
                negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", mask)
                rank_ids0 = T.simd.vci(0, "int32")
                if width >= 128:
                    rank_ids1 = T.simd.vci(64, "int32")
                if width >= 256:
                    rank_ids2 = T.simd.vci(128, "int32")
                    rank_ids3 = T.simd.vci(192, "int32")
                # vcmax stores the maximum and its first lane index together.
                # Compare segment maxima strictly to retain the earliest tied ID.
                second = T.simd.vdup(T.uint32(1), "uint32", mask)
                # The first, preceding and current chunks all have weight
                # equal to the group size. No other importance can exceed it.
                T.simd.vsts(selected[0], rank_ids0, one, dist="ONEPT_B32", extent=1)
                prev_id = T.simd.vdup(T.cast(current - 1, "int32"), "int32", mask)
                cur_id = T.simd.vdup(T.cast(current, "int32"), "int32", mask)
                T.simd.vsts(selected[1], prev_id, one, dist="ONEPT_B32", extent=1)
                T.simd.vsts(selected[2], cur_id, one, dist="ONEPT_B32", extent=1)
                for rank in T.serial(3, T.min(selected_blocks, candidates)):
                    winner = T.simd.vcmax(importance0, mask)
                    lowest = T.simd.vselr(T.reinterpret(winner, "int32x64"), second)
                    top = T.simd.vdupv(winner, mask)
                    if width >= 128:
                        segment = T.simd.vcmax(importance1, mask)
                        value = T.simd.vdupv(segment, mask)
                        index = T.simd.vselr(T.reinterpret(segment, "int32x64"), second)
                        absolute = T.simd.vadds(index, T.int32(64), mask)
                        higher = T.simd.vcmp(value, top, mask, op="gt")
                        lowest = T.simd.vsel(absolute, lowest, higher)
                        top = T.simd.vmax(top, value, mask)
                    if width >= 256:
                        segment = T.simd.vcmax(importance2, mask)
                        value = T.simd.vdupv(segment, mask)
                        index = T.simd.vselr(T.reinterpret(segment, "int32x64"), second)
                        absolute = T.simd.vadds(index, T.int32(128), mask)
                        higher = T.simd.vcmp(value, top, mask, op="gt")
                        lowest = T.simd.vsel(absolute, lowest, higher)
                        top = T.simd.vmax(top, value, mask)
                    if width >= 256:
                        segment = T.simd.vcmax(importance3, mask)
                        value = T.simd.vdupv(segment, mask)
                        index = T.simd.vselr(T.reinterpret(segment, "int32x64"), second)
                        absolute = T.simd.vadds(index, T.int32(192), mask)
                        higher = T.simd.vcmp(value, top, mask, op="gt")
                        lowest = T.simd.vsel(absolute, lowest, higher)
                        top = T.simd.vmax(top, value, mask)
                    T.simd.vsts(selected[rank], lowest, one, dist="ONEPT_B32", extent=1)
                    ids = rank_ids0
                    removed = T.simd.vcmp(ids, lowest, mask, op="eq")
                    importance0 = T.simd.vsel(negative_infinity, importance0, removed)
                    if width >= 128:
                        ids = rank_ids1
                        removed = T.simd.vcmp(ids, lowest, mask, op="eq")
                        importance1 = T.simd.vsel(negative_infinity, importance1, removed)
                    if width >= 256:
                        ids = rank_ids2
                        removed = T.simd.vcmp(ids, lowest, mask, op="eq")
                        importance2 = T.simd.vsel(negative_infinity, importance2, removed)
                        ids = rank_ids3
                        removed = T.simd.vcmp(ids, lowest, mask, op="eq")
                        importance3 = T.simd.vsel(negative_infinity, importance3, removed)

        @T.macro
        def compute(
            first_query,
            k_cmp,
            block_indices,
            sid,
            output_start,
            end,
            position,
            kv_head,
            chunk_begin,
            request_chunks,
            reload_keys,
            q_l1,
            k_l1,
            q_l0,
            k_l0,
            scores_l0c,
            scores,
            row_maximum,
            importance,
            selected,
        ):
            # Tiles start at a multiple of span within the request. All
            # queries in one tile therefore have the same current block.
            current = position // block_size
            candidates = T.min(current + 1, request_chunks)
            # Read only this request's K prefix directly into L1. Both
            # reductions mask out columns beyond each query's closed prefix.
            if reload_keys:
                count = T.min(width, T.min(request_chunks, chunk_num - chunk_begin))
                T.copy(k_cmp[chunk_begin : chunk_begin + count, kv_head, :], k_l1[:width, :])
            T.copy(q_l1, q_l0)
            T.copy(k_l1[:width, :], k_l0[:width, :])
            T.gemm(
                q_l0,
                k_l0[:width, :],
                scores_l0c[:, :width],
                transpose_B=True,
                clear_accum=True,
            )
            T.dual_copy(scores_l0c[:, :width], scores[:, :width])
            for u in T.serial(per_vector):
                closed = T.min((position + sid * per_vector + u + 1) // block_size, request_chunks)
                rank_query(
                    u, current, candidates, closed, scores, row_maximum, importance, selected
                )
                if first_query + u < end:
                    T.copy(
                        selected,
                        block_indices[
                            output_start + u,
                            kv_head,
                            0:selected_blocks,
                        ],
                    )

        return compute

    compute64 = make_compute(64)
    compute128 = make_compute(128)
    compute256 = make_compute(256)

    @T.prim_func
    def main(
        q: T.Tensor((tokens, heads, dim), dtype),
        k_cmp: T.Tensor((chunk_num, heads_kv, dim), dtype),
        offsets: T.Tensor((batch + 1,), "int32"),
        chunk_offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        block_indices: T.Tensor((tokens, heads_kv, selected_blocks), "int32"),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((2 * rows, dim), dtype)
            k_l1 = T.alloc_l1((chunk_pad, dim), dtype)
            q_l0 = T.alloc_l0a((2 * rows, dim), dtype)
            k_l0 = T.alloc_l0b((chunk_pad, dim), dtype)
            scores_l0c = T.alloc_l0c((2 * rows, chunk_pad), "float32")
            # Each vector core stages its own contiguous range of queries.
            # Flatten the heads for a strided DMA of one KV group per token.
            queries = T.alloc_shared((rows, dim), dtype)
            q_flat = T.view(q, (tokens, heads * dim))
            query_rows = T.view(queries, (per_vector, group * dim))
            scores = T.alloc_shared((rows, chunk_pad), "float32")
            row_maximum = T.alloc_shared((group,), "float32")
            importance = T.alloc_shared((1, chunk_pad), "float32")
            selected = T.alloc_shared((selected_blocks,), "int32")
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: 1,
                    q_l0: 1,
                    k_l0: 1,
                    scores_l0c: 1,
                    queries: 1,
                    scores: 1,
                    row_maximum: 1,
                    importance: 1,
                    selected: 1,
                }
            )
            cached_request = T.alloc_var("int32", init=-1)
            cached_head = T.alloc_var("int32", init=-1)
            cached_width = T.alloc_var("int32", init=0)
            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    tile = task // heads_kv
                    kv_head = task % heads_kv
                    request = T.alloc_var("int32", init=0)
                    position = T.alloc_var("int32", init=0)
                    begin = T.alloc_var("int32", init=0)
                    end = T.alloc_var("int32", init=0)
                    prefix = T.alloc_var("int32", init=0)
                    active = T.alloc_var("bool", init=False)
                    # Start each request on its own tile boundary. Its last
                    # tile can contain fewer than span tokens.
                    for r in T.serial(batch):
                        length = offsets[r + 1] - offsets[r]
                        tile_end = prefix + T.ceildiv(length, span)
                        if tile >= prefix and tile < tile_end:
                            request = r
                            position = span * (tile - prefix)
                            begin = offsets[r]
                            end = offsets[r + 1]
                            active = True
                        prefix = tile_end
                    if active:
                        token = begin + position
                        # The token table supplies the request-local identity.
                        request = token_indices[token, 0]
                        position = token_indices[token, 1]
                        chunk_begin = chunk_offsets[request]
                        request_chunks = T.min(
                            chunk_offsets[request + 1] - chunk_begin,
                            T.ceildiv(end - begin, block_size),
                        )
                        candidates = T.min(position // block_size + 1, request_chunks)
                        # Bound the sum of previous tail padding explicitly so
                        # scheduling can prove successive GM stores disjoint.
                        padding = T.min((batch - 1) * (span - 1), T.max(span * tile - token, 0))
                        output_start = span * tile - padding + sid * per_vector
                        if candidates <= 4:
                            # At four candidates the sole non-priority block is 1.
                            # The priority scores tie at the maximum group size.
                            with T.SimtVF(threads=128):
                                for u, rank in T.Parallel(per_vector, selected_blocks):
                                    if token + sid * per_vector + u < end:
                                        block_indices[
                                            output_start + u,
                                            kv_head,
                                            rank,
                                        ] = T.if_then_else(
                                            rank < candidates,
                                            T.if_then_else(
                                                (candidates == 4) & (rank > 0),
                                                T.if_then_else(rank == 3, 1, rank + 1),
                                                rank,
                                            ),
                                            -1,
                                        )
                        else:
                            first_query = token + sid * per_vector
                            live = T.max(0, T.min(per_vector, end - first_query))
                            if live < per_vector:
                                with T.SimdVF():
                                    T.fill(queries, T.cast(0, dtype))
                            if live > 0:
                                T.copy(
                                    q_flat[
                                        first_query : first_query + live,
                                        kv_head * group * dim : (kv_head + 1) * group * dim,
                                    ],
                                    query_rows[:live, :],
                                )
                                if scale != 1.0:
                                    with T.SimdVF():
                                        full = T.simd.pset(32, "PAT_ALL")
                                        for g in T.serial(rows):
                                            for part in T.serial(dim // 64):
                                                raw = T.simd.vld(
                                                    queries[g, part * 64], dist="UNPK_B16"
                                                )
                                                wide = T.simd.vcvt(raw, "float32", full, part=0)
                                                scaled = T.simd.vmuls(
                                                    wide, T.cast(scale, "float32"), full
                                                )
                                                converted = T.simd.vcvt(
                                                    scaled,
                                                    dtype,
                                                    full,
                                                    round="ROUND_R",
                                                    sat=False,
                                                    part=0,
                                                )
                                                T.simd.vsts(
                                                    queries[g, part * 64],
                                                    converted,
                                                    full,
                                                    dist="PK_B32",
                                                    extent=64,
                                                )
                            T.dual_copy(queries[:rows, :], q_l1)
                            width = T.if_then_else(
                                candidates <= 64, 64, T.if_then_else(candidates <= 128, 128, 256)
                            )
                            reload_keys = (
                                cached_request != request
                                or cached_head != kv_head
                                or cached_width != width
                            )
                            if candidates <= 64:
                                compute64(
                                    first_query,
                                    k_cmp,
                                    block_indices,
                                    sid,
                                    output_start,
                                    end,
                                    position,
                                    kv_head,
                                    chunk_begin,
                                    request_chunks,
                                    reload_keys,
                                    q_l1,
                                    k_l1,
                                    q_l0,
                                    k_l0,
                                    scores_l0c,
                                    scores,
                                    row_maximum,
                                    importance,
                                    selected,
                                )
                            elif candidates <= 128:
                                if chunk_pad >= 128:
                                    compute128(
                                        first_query,
                                        k_cmp,
                                        block_indices,
                                        sid,
                                        output_start,
                                        end,
                                        position,
                                        kv_head,
                                        chunk_begin,
                                        request_chunks,
                                        reload_keys,
                                        q_l1,
                                        k_l1,
                                        q_l0,
                                        k_l0,
                                        scores_l0c,
                                        scores,
                                        row_maximum,
                                        importance,
                                        selected,
                                    )
                            else:
                                if chunk_pad >= 256:
                                    compute256(
                                        first_query,
                                        k_cmp,
                                        block_indices,
                                        sid,
                                        output_start,
                                        end,
                                        position,
                                        kv_head,
                                        chunk_begin,
                                        request_chunks,
                                        reload_keys,
                                        q_l1,
                                        k_l1,
                                        q_l0,
                                        k_l0,
                                        scores_l0c,
                                        scores,
                                        row_maximum,
                                        importance,
                                        selected,
                                    )
                            cached_request = request
                            cached_head = kv_head
                            cached_width = width

    return main


@functools.lru_cache(maxsize=64)
def _compile_nsa_topk_varlen_kernel(
    batch: int,
    token_capacity: int,
    heads: int,
    heads_kv: int,
    dim: int,
    selected_blocks: int,
    block_size: int,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """One binary per (model profile, request count, token bucket)."""
    return tilelang.compile(
        _make_nsa_topk_varlen_kernel(
            batch,
            token_capacity,
            heads,
            heads_kv,
            dim,
            selected_blocks,
            block_size,
            scale,
            dtype,
            num_blocks,
        ),
        target="ascend",
        out_idx=-1,
    )


class AscendNSATopKVarlenKernel(Kernel, NSATopKFwdInterface):
    """NSA TopK for the five manifest configurations in FP16 and BF16."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: NSACall) -> str | None:
        profile = (
            call.heads,
            call.heads_kv,
            call.dim,
            call.selected_blocks,
            call.block_size,
            call.scale,
        )
        if profile not in _PROFILES or call.dtype not in (torch.float16, torch.bfloat16):
            return "requires one of the five declared NSATopKVarlenFwdOp model profiles"
        if call.batch <= 0 or call.c_seq_len <= 0 or call.chunk_num <= 0:
            return "requires positive batch, packed length and compressed chunk count"
        if call.c_seq_len > _TOKEN_BUCKETS[-1]:
            return (
                f"requires at most {_TOKEN_BUCKETS[-1]} packed tokens per call; "
                f"this call has {call.c_seq_len}"
            )
        if call.chunk_num > CHUNK_CAPACITY:
            return (
                f"requires at most {CHUNK_CAPACITY} compressed chunks; "
                f"this call has {call.chunk_num}"
            )
        return super().refusal(call)

    def __init__(self, call: NSACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._compiled = _compile_nsa_topk_varlen_kernel(
            call.batch,
            token_bucket(call.c_seq_len),
            call.heads,
            call.heads_kv,
            call.dim,
            call.selected_blocks,
            call.block_size,
            call.scale,
            self.dtype_str,
            calibrated_cube_blocks(),
        )

    def forward(
        self,
        q: torch.Tensor,
        k_cmp: torch.Tensor,
        offsets: torch.Tensor,
        chunk_offsets: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> torch.Tensor:
        tokens = q.shape[0]
        if tokens > token_bucket(self.call.c_seq_len):
            raise ValueError(
                f"NSATopKVarlenFwdOp: this binary ranks up to "
                f"{token_bucket(self.call.c_seq_len)} packed tokens, q has {tokens}"
            )
        chunk_num = k_cmp.shape[0]
        # `batch` sizes the request-boundary tensors *and* the compiled binary, so it
        # stays pinned to the call; only the packed lengths are free.
        batch = self.call.batch
        expected = (
            ("q", q, (tokens, self.call.heads, self.call.dim), self.dtype),
            ("k_cmp", k_cmp, (chunk_num, self.call.heads_kv, self.call.dim), self.dtype),
            ("offsets", offsets, (batch + 1,), torch.int32),
            ("chunk_offsets", chunk_offsets, (batch + 1,), torch.int32),
            ("token_indices", token_indices, (tokens, 2), torch.int32),
        )
        check_inputs(self, expected)
        normalized = tuple(tensor.contiguous() for _, tensor, _shape, _dtype in expected)
        return self._compiled(
            *(vector_aligned(tensor) if i < 2 else tensor for i, tensor in enumerate(normalized))
        )


register_kernel_type("NSATopKVarlenFwdOp", "ascend", AscendNSATopKVarlenKernel)
