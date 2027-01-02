"""One Ascend NSA forward template for the four declared manifest workloads."""

import functools
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout

from tileops._kernels.ascend.attention.nsa_common import (
    VECTOR_LANES,
    calibrated_cube_blocks,
    check_inputs,
)
from tileops._kernels.attention.call_spec import NSACall, NSAFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendNSAFwdVarlenKernel"]

# The four manifest call configurations this implementation serves, keyed by the
# TileLang dtype string the builder takes. ``refusal`` reads the same table.
_CONFIGURATIONS = (
    (4, 8192, 16, 1, 64, 1, 32, True, 0.1, "float16"),
    (2, 8192, 16, 1, 64, 4, 32, True, 0.1, "float16"),
    (2, 8190, 16, 1, 64, 4, 32, False, 0.1, "float16"),
    (2, 1024, 32, 2, 128, 8, 32, True, 0.08838834764831845, "bfloat16"),
)

# What dispatch has to match: the model profile. `batch` and `c_seq_len` reach the
# kernel as runtime sizes, so any packed length over this profile reuses the binary.
# Fields after the first two of each `_CONFIGURATIONS` row, deduplicated in order.
_PROFILES = tuple(dict.fromkeys(row[2:] for row in _CONFIGURATIONS))


def _make_nsa_varlen_kernel(
    heads: int,
    heads_kv: int,
    dim: int,
    selected_blocks: int,
    block_size: int,
    is_causal: bool,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """Consume each selected-slot prefix once, initializing at its first valid block.

    Only the model profile is compile-time: the packed length and the request count
    are dynamic, and the grid and step count follow from them at run time.
    """
    from contextlib import nullcontext

    assert (
        heads,
        heads_kv,
        dim,
        selected_blocks,
        block_size,
        is_causal,
        scale,
        dtype,
    ) in _PROFILES, "unified NSA supports only the four declared model profiles"
    assert num_blocks > 0, "num_blocks must be positive"
    head_tile = 16
    vector_rows = 8
    # With multiple slots, each vector core stages one 32-key block. A pair
    # fills the 64 lanes of one softmax vector and shares a single QK/PV pass.
    pack = 1 if selected_blocks == 1 else 2
    key_tile = block_size * pack
    softmax_tile = VECTOR_LANES
    kv_versions = 2 if selected_blocks > 1 else 1
    tokens = T.dynamic("tokens")
    batch = T.dynamic("batch")
    tasks = tokens * heads_kv
    grid = T.min(num_blocks, tasks)
    steps = T.ceildiv(tasks, grid)

    # Compute the eight reciprocals in one vector division and reuse across columns.
    @T.macro
    def normalize(src, total, inv, dst):
        with T.SimdVF():
            rows = T.simd.pset(32, "PAT_VL8")
            one = T.simd.vdup(T.float32(1.0), "float32", rows)
            den = T.simd.vld(total[0])
            active = T.simd.vcmps(den, T.float32(0), rows, op="gt")
            safe = T.simd.vsel(den, one, active)
            reciprocal = T.simd.vdiv(one, safe, rows, precision="exact")
            T.simd.vsts(inv[0], reciprocal, rows, dist="NORM_B32", extent=vector_rows)
        with T.SimdVF():
            mask = T.simd.pset(32, "PAT_ALL")
            zero = T.simd.vdup(T.float32(0), "float32", mask)
            for r in T.serial(vector_rows):
                factor = T.simd.vld(inv[r], dist="BRC_B32")
                denom = T.simd.vld(total[r], dist="BRC_B32")
                positive = T.simd.vcmps(denom, T.float32(0), mask, op="gt")
                for j in T.serial(dim // VECTOR_LANES):
                    val = T.simd.vld(src[r, j * VECTOR_LANES])
                    scaled = T.simd.vmul(val, factor, mask)
                    normalized = T.simd.vsel(scaled, zero, positive)
                    packed = T.simd.vcvt(normalized, dtype, mask, round="ROUND_R", sat=False)
                    T.simd.vsts(
                        dst[r, j * VECTOR_LANES], packed, mask, dist="PK_B32", extent=VECTOR_LANES
                    )

    @T.macro
    def softmax_simd(
        scores, maximum, alpha, denominator, probabilities, valid, second_valid, first
    ):
        with T.SimdVF():
            full = T.simd.pset(32, "PAT_ALL")
            one = T.simd.pset(32, "PAT_VL1")
            lanes = T.simd.vci(0, "int32")
            # Either half can be empty or end at a different causal boundary.
            if pack == 2:
                primary = T.simd.vcmps(lanes, T.int32(32), full, op="lt")
                bound = T.simd.vsel(
                    T.simd.vdup(T.cast(valid, "int32"), "int32", full),
                    T.simd.vdup(T.cast(second_valid, "int32") + 32, "int32", full),
                    primary,
                )
                valid_mask = T.simd.vcmp(lanes, bound, full, op="lt")
            else:
                valid_mask = T.simd.vcmps(lanes, T.cast(valid, "int32"), full, op="lt")
            negative_infinity = T.simd.vdup(-T.infinity("float32"), "float32", full)
            for row in T.serial(vector_rows):
                score = T.simd.vld(scores[row, 0])
                scaled = T.simd.vmuls(score, scale, full)
                masked = T.simd.vsel(scaled, negative_infinity, valid_mask)
                block_max = T.simd.vdupv(T.simd.vcmax(masked, full), full)
                row_max = T.simd.alloc_var("float32")
                row_max = block_max
                if selected_blocks > 1:
                    if not first:
                        previous_max = T.simd.vld(maximum[row], dist="BRC_B32")
                        row_max = T.simd.vmax(previous_max, block_max, full)
                        factor = T.simd.vexpdif(previous_max, row_max, full)
                        T.simd.vsts(alpha[row], factor, one, dist="ONEPT_B32", extent=1)
                    T.simd.vsts(maximum[row], row_max, one, dist="ONEPT_B32", extent=1)
                probability = T.simd.vexpdif(masked, row_max, full)
                total = T.simd.vcadd(probability, full)
                # Update the running denominator while the rescaling factor is live.
                if selected_blocks > 1 and not first:
                    previous = T.simd.alloc_var("float32")
                    previous = T.simd.vld(denominator[row], dist="BRC_B32")
                    T.simd.vmadd(previous, factor, total, full)
                    T.simd.vsts(denominator[row], previous, one, dist="ONEPT_B32", extent=1)
                else:
                    T.simd.vsts(denominator[row], total, one, dist="ONEPT_B32", extent=1)
                store_mask = T.simd.pset(32, "PAT_VL16")
                for piece in T.unroll(key_tile // 16):
                    indices = T.simd.vand(
                        T.reinterpret(T.simd.vci(piece * 16, "int32"), "uint32x64"),
                        T.simd.vdup(T.uint32(63), "uint32", full),
                        full,
                    )
                    rotated = T.simd.vselr(probability, indices)
                    converted = T.simd.vcvt(
                        rotated, dtype, full, round="ROUND_R", sat=False, part=0
                    )
                    T.simd.vsts(
                        probabilities[row, piece * 16],
                        converted,
                        store_mask,
                        dist="PK_B32",
                        extent=16,
                    )

    @T.prim_func
    def main(
        q: T.Tensor((tokens, heads, dim), dtype),
        k: T.Tensor((tokens, heads_kv, dim), dtype),
        v: T.Tensor((tokens, heads_kv, dim), dtype),
        block_indices: T.Tensor((tokens, heads_kv, selected_blocks), "int32"),
        block_counts: T.Tensor((tokens, heads_kv), "int32"),
        offsets: T.Tensor((batch + 1,), "int32"),
        token_indices: T.Tensor((tokens, 2), "int32"),
        output: T.Tensor((tokens, heads, dim), dtype),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((head_tile, dim), dtype)
            k_l1 = T.alloc_l1((key_tile, dim), dtype)
            v_l1 = T.alloc_l1((key_tile, dim), dtype)
            p_l1 = T.alloc_l1((head_tile, key_tile), dtype)
            q_l0 = T.alloc_l0a((head_tile, dim), dtype)
            k_l0 = T.alloc_l0b((key_tile, dim), dtype)
            p_l0 = T.alloc_l0a((head_tile, key_tile), dtype)
            v_l0 = T.alloc_l0b((key_tile, dim), dtype)
            scores_l0c = T.alloc_l0c((head_tile, key_tile), "float32")
            value_l0c = T.alloc_l0c((head_tile, dim), "float32")
            keys = T.alloc_shared((key_tile // 2, dim), dtype)
            values = T.alloc_shared((key_tile // 2, dim), dtype)
            scores = T.alloc_shared((vector_rows, softmax_tile), "float32")
            probabilities = T.alloc_shared((vector_rows + 1, key_tile), dtype)
            value_tile = T.alloc_shared((vector_rows, dim), "float32")
            result = T.alloc_shared((vector_rows, dim), dtype)
            block_maximum = T.alloc_shared((vector_rows,), "float32")
            # A vector load reads a complete register even with only eight live lanes.
            denominator = T.alloc_shared((VECTOR_LANES,), "float32")
            inv_den = T.alloc_shared((VECTOR_LANES,), "float32")
            T.annotate_layout(
                {
                    probabilities: make_ascend_compact_nz_layout(probabilities),
                }
            )
            T.annotate_buffer_versions(
                {
                    q_l1: 1,
                    k_l1: kv_versions,
                    v_l1: kv_versions,
                    p_l1: 1,
                    q_l0: 1,
                    k_l0: 1,
                    p_l0: 1,
                    v_l0: 1,
                    scores_l0c: 1,
                    value_l0c: 1,
                    keys: kv_versions,
                    values: kv_versions,
                    scores: 1,
                    probabilities: 1,
                    value_tile: 1,
                    result: 1,
                    block_maximum: 1,
                    denominator: 1,
                    inv_den: 1,
                }
            )
            if selected_blocks > 1:
                maximum = T.alloc_shared((vector_rows,), "float32")
                numerator = T.alloc_shared((vector_rows, dim), "float32")
                alpha = T.alloc_shared((vector_rows,), "float32")
                T.annotate_buffer_versions({maximum: 1, numerator: 1, alpha: 1})

            # Each core maintains its own scalar from the same immutable metadata.
            # Only SPU control writes it; no VF result is shared through a scalar.
            seen_epoch = T.alloc_var("int32", init=0)
            for step in T.serial(steps):
                task = step * grid + bx
                if task < tasks:
                    token = task // heads_kv
                    kv_head = task % heads_kv
                    head_start = kv_head * head_tile
                    request = token_indices[token, 0]
                    position = token_indices[token, 1]
                    begin = offsets[request]
                    limit = position + 1 if is_causal else offsets[request + 1] - begin
                    count = block_counts[token, kv_head]
                    seen_epoch = 0
                    T.copy(q[token, head_start : head_start + head_tile, :], q_l1)
                    T.copy(q_l1, q_l0)

                    for slot in (
                        T.Pipelined(
                            T.ceildiv(T.min(count, selected_blocks), pack),
                            num_stages=2,
                            annotations={"enable_offset": True},
                        )
                        if selected_blocks > 1
                        else T.serial(1)
                    ):
                        if slot * pack < count:
                            # The multi-slot profiles have even capacity. The last live
                            # pair can still have only one slot, so mask its partner.
                            block = block_indices[token, kv_head, slot * pack]
                            start = T.cast(block, "int64") * block_size
                            if pack == 2:
                                valid = T.if_then_else(
                                    block >= 0 and start < limit,
                                    T.cast(T.min(block_size, limit - start), "int32"),
                                    0,
                                )
                                other = block_indices[token, kv_head, slot * pack + 1]
                                start_b = T.cast(other, "int64") * block_size
                                second_valid = T.if_then_else(
                                    slot * pack + 1 < count and other >= 0 and start_b < limit,
                                    T.cast(T.min(block_size, limit - start_b), "int32"),
                                    0,
                                )
                                has_rows = valid + second_valid > 0
                            else:
                                has_rows = block >= 0 and start < limit
                                valid = T.min(key_tile, limit - start)
                                second_valid = 0
                            if has_rows:
                                with T.Stage(0) if selected_blocks > 1 else nullcontext():
                                    if pack == 1 and valid == key_tile:
                                        load_start = begin + T.cast(start, "int32")
                                        T.copy(
                                            k[load_start : load_start + key_tile, kv_head, :], k_l1
                                        )
                                        T.copy(
                                            v[load_start : load_start + key_tile, kv_head, :], v_l1
                                        )
                                    else:
                                        if pack == 2:
                                            local_valid = T.if_then_else(
                                                sid == 0, valid, second_valid
                                            )
                                            local_offset = T.if_then_else(sid == 0, start, start_b)
                                            load_start = begin + T.cast(local_offset, "int32")
                                        else:
                                            local_start = sid * (key_tile // 2)
                                            local_valid = T.max(
                                                0, T.min(key_tile // 2, valid - local_start)
                                            )
                                            load_start = (
                                                begin + T.cast(start, "int32") + local_start
                                            )
                                        # Never read masked values from another request. They
                                        # can contain NaNs even when their weight is zero.
                                        if local_valid < key_tile // 2:
                                            with T.SimdVF():
                                                zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                                                zero = T.reinterpret(zero_bits, dtype + "x128")
                                                mask = T.simd.pset(
                                                    16, "PAT_ALL" if dim == 128 else "PAT_VL64"
                                                )
                                                for row in T.serial(local_valid, key_tile // 2):
                                                    T.simd.vsts(
                                                        keys[row, 0],
                                                        zero,
                                                        mask,
                                                        dist="NORM_B16",
                                                        extent=dim,
                                                    )
                                                    T.simd.vsts(
                                                        values[row, 0],
                                                        zero,
                                                        mask,
                                                        dist="NORM_B16",
                                                        extent=dim,
                                                    )
                                        if local_valid > 0:
                                            T.copy(
                                                k[
                                                    load_start : load_start + local_valid,
                                                    kv_head,
                                                    :,
                                                ],
                                                keys[:local_valid, :],
                                            )
                                            T.copy(
                                                v[
                                                    load_start : load_start + local_valid,
                                                    kv_head,
                                                    :,
                                                ],
                                                values[:local_valid, :],
                                            )
                                        T.dual_copy(keys, k_l1)
                                        T.dual_copy(values, v_l1)
                                with T.Stage(1) if selected_blocks > 1 else nullcontext():
                                    T.copy(k_l1, k_l0)
                                    T.copy(v_l1, v_l0)
                                    T.gemm(
                                        q_l0,
                                        k_l0,
                                        scores_l0c,
                                        transpose_B=True,
                                        clear_accum=True,
                                    )
                                    T.dual_copy(scores_l0c, scores[:, :key_tile])
                                    if selected_blocks > 1:
                                        if seen_epoch == 0:
                                            softmax_simd(
                                                scores,
                                                maximum,
                                                alpha,
                                                denominator,
                                                probabilities,
                                                valid,
                                                second_valid,
                                                True,
                                            )
                                        else:
                                            softmax_simd(
                                                scores,
                                                maximum,
                                                alpha,
                                                denominator,
                                                probabilities,
                                                valid,
                                                second_valid,
                                                False,
                                            )
                                    else:
                                        softmax_simd(
                                            scores,
                                            block_maximum,
                                            block_maximum,
                                            denominator,
                                            probabilities,
                                            valid,
                                            second_valid,
                                            True,
                                        )
                                    T.dual_copy(probabilities[:vector_rows, :], p_l1)
                                    T.copy(p_l1, p_l0)
                                    T.gemm(
                                        p_l0,
                                        v_l0,
                                        value_l0c,
                                        transpose_B=False,
                                        clear_accum=True,
                                    )
                                    if selected_blocks > 1:
                                        if seen_epoch == 0:
                                            T.dual_copy(value_l0c, numerator)
                                        else:
                                            T.dual_copy(value_l0c, value_tile)
                                            with T.SimdVF():
                                                full = T.simd.pset(32, "PAT_ALL")
                                                for h in T.serial(vector_rows):
                                                    rescale = T.simd.vld(alpha[h], dist="BRC_B32")
                                                    for part in T.serial(dim // VECTOR_LANES):
                                                        value = T.simd.vld(
                                                            value_tile[h, part * VECTOR_LANES]
                                                        )
                                                        accumulated = T.simd.alloc_var("float32")
                                                        accumulated = T.simd.vld(
                                                            numerator[h, part * VECTOR_LANES]
                                                        )
                                                        T.simd.vmadd(
                                                            accumulated, rescale, value, full
                                                        )
                                                        T.simd.vsts(
                                                            numerator[h, part * VECTOR_LANES],
                                                            accumulated,
                                                            full,
                                                        )
                                    else:
                                        T.dual_copy(value_l0c, value_tile)
                                    seen_epoch = 1

                    if seen_epoch == 0:
                        with T.SimdVF():
                            zero_bits = T.simd.vdup(T.uint32(0), "uint32")
                            zero = T.reinterpret(zero_bits, dtype + "x128")
                            mask = T.simd.pset(16, "PAT_ALL" if dim == 128 else "PAT_VL64")
                            for row in T.serial(vector_rows):
                                T.simd.vsts(result[row, 0], zero, mask, dist="NORM_B16", extent=dim)
                    elif selected_blocks == 1:
                        normalize(value_tile, denominator, inv_den, result)
                    else:
                        normalize(numerator, denominator, inv_den, result)
                    T.dual_copy(result, output[token, head_start : head_start + head_tile, :])

    return main


@functools.lru_cache(maxsize=64)
def _compile_nsa_varlen_kernel(
    heads: int,
    heads_kv: int,
    dim: int,
    selected_blocks: int,
    block_size: int,
    is_causal: bool,
    scale: float,
    dtype: str,
    num_blocks: int,
):
    """One binary per model profile; the packed length stays a runtime value."""
    return tilelang.compile(
        _make_nsa_varlen_kernel(
            heads,
            heads_kv,
            dim,
            selected_blocks,
            block_size,
            is_causal,
            scale,
            dtype,
            num_blocks,
        ),
        target="ascend",
        out_idx=-1,
    )


class AscendNSAFwdVarlenKernel(Kernel, NSAFwdInterface):
    """One NSA implementation restricted to the four manifest call configurations."""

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
            call.is_causal,
            call.scale,
            Kernel.dtype_to_str(call.dtype),
        )
        if call.separate_keys or (call.block_size == 4 and call.dim == 256):
            return super().refusal(call)
        if profile not in _PROFILES:
            return "requires one of the four declared NSAVarlenFwdOp model profiles"
        if call.batch <= 0 or call.c_seq_len <= 0:
            return "requires a positive request count and packed length"
        return super().refusal(call)

    def __init__(self, call: NSACall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.dtype = call.dtype
        self._selected = call.separate_keys or (call.block_size == 4 and call.dim == 256)
        if self._selected:
            return
        self._compiled = _compile_nsa_varlen_kernel(
            call.heads,
            call.heads_kv,
            call.dim,
            call.selected_blocks,
            call.block_size,
            call.is_causal,
            call.scale,
            self.dtype_str,
            calibrated_cube_blocks(),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_counts: torch.Tensor,
        offsets: torch.Tensor,
        token_indices: torch.Tensor,
        key_offsets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._selected:
            self._require_devices(
                q=q,
                k=k,
                v=v,
                block_indices=block_indices,
                block_counts=block_counts,
                offsets=offsets,
                token_indices=token_indices,
                key_offsets=key_offsets,
            )
            from tileops._kernels.ascend.attention.selected_rows import nsa

            return nsa(
                q, k, v, block_indices, block_counts, offsets, token_indices, key_offsets, self.call
            )
        tokens = q.shape[0]
        batch = offsets.shape[0] - 1
        heads_kv = self.call.heads_kv
        expected = (
            ("q", q, (tokens, self.call.heads, self.call.dim), self.dtype),
            ("k", k, (tokens, heads_kv, self.call.dim), self.dtype),
            ("v", v, (tokens, heads_kv, self.call.dim), self.dtype),
            (
                "block_indices",
                block_indices,
                (tokens, heads_kv, self.call.selected_blocks),
                torch.int32,
            ),
            ("block_counts", block_counts, (tokens, heads_kv), torch.int32),
            ("offsets", offsets, (batch + 1,), torch.int32),
            ("token_indices", token_indices, (tokens, 2), torch.int32),
        )
        check_inputs(self, expected)
        return self._compiled(*(tensor.contiguous() for _, tensor, _shape, _dtype in expected))


register_kernel_type("NSAVarlenFwdOp", "ascend", AscendNSAFwdVarlenKernel)
