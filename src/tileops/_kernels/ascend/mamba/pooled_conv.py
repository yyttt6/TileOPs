"""Pooled causal convolution. One lane owns a sequence and channel through writeback."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


def _lanes(tokens, batch, channels):
    return 128


# tokens, sequences, slots, channels, history, dilation, weight dtype,
# update, slot index, speculative rollback
_WIDE_GROUPS = {
    (64, 64, 256, 8192, 3, 1, "bfloat16", True, True, False),
    (64, 64, 256, 10240, 3, 1, "bfloat16", True, True, False),
    (64, 64, 256, 10240, 9, 3, "bfloat16", True, True, False),
    (64, 64, 256, 24576, 3, 1, "float32", True, True, False),
    (256, 64, 256, 8192, 6, 1, "bfloat16", True, True, True),
    (256, 64, 256, 10240, 6, 1, "bfloat16", True, True, True),
    (256, 64, 256, 10240, 12, 3, "bfloat16", True, True, True),
    (256, 64, 256, 24576, 6, 1, "float32", True, True, True),
    (4096, 3, 256, 10240, 6, 1, "bfloat16", False, True, False),
    (4096, 4, 4, 10240, 9, 3, "bfloat16", False, False, False),
    (4096, 4, 4, 24576, 3, 1, "float32", False, False, False),
    (4096, 4, 256, 8192, 3, 1, "bfloat16", False, True, False),
    (4096, 4, 256, 10240, 3, 1, "bfloat16", False, True, False),
    (4096, 4, 256, 10240, 9, 3, "bfloat16", False, True, False),
    (4096, 4, 256, 24576, 3, 1, "float32", False, True, False),
}


def _wide_layout(
    total,
    batch,
    pool,
    dim,
    width,
    length,
    spacing,
    dtype,
    tw,
    bias,
    silu,
    round_products,
    update,
    packed,
    pooled,
    speculative,
    initial,
):
    if width != 4 or dtype != "bfloat16" or bias or not silu or round_products:
        return False
    if initial == update or (speculative and not update) or packed != (not update or speculative):
        return False
    return (
        total,
        batch,
        pool,
        dim,
        length,
        spacing,
        tw,
        update,
        pooled,
        speculative,
    ) in _WIDE_GROUPS


@lru_cache(maxsize=64)
def _convolve(
    total,
    batch,
    pool,
    dim,
    width,
    length,
    spacing,
    dtype,
    tw,
    bias,
    silu,
    round_products,
    update,
    packed,
    pooled,
    speculative,
    initial,
    lanes,
):
    span = (width - 1) * spacing
    chunks = (dim + lanes - 1) // lanes
    jobs = chunks * batch
    blocks = min(64, jobs)

    @T.prim_func
    def main(
        x: T.Tensor((total, dim), dtype),
        weight: T.Tensor((dim, width), tw),
        state: T.Tensor((pool, dim, length), dtype),
        offsets: T.Tensor((batch + 1,), "int32"),
        slots: T.Tensor((batch,), "int32"),
        accepted: T.Tensor((batch,), "int32"),
        flags: T.Tensor((batch,), "bool"),
        biases: T.Tensor((dim,), tw),
        history: T.Tensor((batch, dim, length), dtype),
        output: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(blocks) as block:
            for job in T.serial(block, jobs, blocks):
                b = job // chunks
                with T.SimtVF(threads=lanes):
                    for lane in T.Parallel(lanes):
                        d = job % chunks * lanes + lane
                        if d < dim:
                            start = offsets[b] if packed else b
                            end = offsets[b + 1] if packed else b + 1
                            slot = slots[b] if pooled else b
                            offset = accepted[b] - 1 if speculative else 0
                            if start >= 0 and end <= total and end > start:
                                if (
                                    slot >= 0
                                    and slot < pool
                                    and offset >= 0
                                    and offset + span <= length
                                ):
                                    for t in T.serial(end - start):
                                        acc = T.alloc_local((1,), "float32")
                                        acc[0] = 0
                                        for j in T.unroll(width):
                                            pos = t + j * spacing
                                            value = T.alloc_local((1,), "float32")
                                            value[0] = 0
                                            if pos >= span:
                                                value[0] = T.cast(
                                                    x[start + pos - span, d], "float32"
                                                )
                                            elif update or (initial and flags[b]):
                                                value[0] = T.cast(
                                                    history[b, d, offset + pos], "float32"
                                                )
                                            product = value[0] * T.cast(weight[d, j], "float32")
                                            if round_products:
                                                acc[0] += T.cast(T.cast(product, tw), "float32")
                                            else:
                                                acc[0] += product
                                        if bias:
                                            acc[0] += T.cast(biases[d], "float32")
                                        if silu:
                                            acc[0] = acc[0] / (1 + T.exp(-acc[0]))
                                        output[start + t, d] = T.cast(acc[0], dtype)
                                    keep = span + end - start - 1 if speculative else span
                                    for j in T.serial(T.min(keep, length)):
                                        pos = span + end - start - keep + j
                                        if pos >= span:
                                            state[slot, d, j] = x[start + pos - span, d]
                                        elif update or (initial and flags[b]):
                                            state[slot, d, j] = history[b, d, offset + pos]
                                        else:
                                            state[slot, d, j] = 0
                                else:
                                    for t in T.serial(end - start):
                                        output[start + t, d] = 0

    return tilelang.compile(main, target="ascend", out_idx=[9])


def run(call, x, weight, state, bias, offsets, slots, accepted, flags, update):
    if not x.numel():
        return torch.empty_like(x)
    total, dim = x.shape
    batch = offsets.numel() - 1 if offsets is not None else total
    packed_state = state.contiguous()
    args = (
        total,
        batch,
        state.shape[0],
        dim,
        weight.size(1),
        state.size(-1),
        call.dilation,
        str(x.dtype).split(".")[-1],
        str(weight.dtype).split(".")[-1],
        bias is not None,
        call.silu,
        call.round_products,
        update,
        offsets is not None,
        slots is not None,
        accepted is not None,
        flags is not None,
    )
    lanes = 256 if _wide_layout(*args) else _lanes(total, batch, dim)
    launch = _convolve(*args, lanes)

    def metadata(t, count, dtype=torch.int32):
        return torch.empty(count, device=x.device, dtype=dtype) if t is None else t.contiguous()

    # Only copy the selected input slots. Reading an immutable batch-major
    # window separates rollback reads from writes to overlapping pool columns.
    if slots is not None:
        history = packed_state.index_select(0, slots.long().clamp(0, packed_state.size(0) - 1))
    else:
        history = packed_state.clone()
    y = launch(
        x,
        weight,
        packed_state,
        metadata(offsets, batch + 1),
        metadata(slots, batch),
        metadata(accepted, batch),
        metadata(flags, batch, torch.bool),
        metadata(bias, dim, weight.dtype),
        history,
    )
    if packed_state is not state:
        state.copy_(packed_state)
    return y
