"""Pooled causal convolution. One lane owns a sequence and channel through writeback."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


def _lanes(tokens, batch, channels):
    return 128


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
        output: T.Tensor((total, dim), dtype),
    ):
        with T.Kernel(blocks) as block, T.SimtVF(threads=lanes):
            for step in T.serial(T.ceildiv(jobs, blocks)):
                job = step * blocks + block
                for lane in T.Parallel(lanes, coalesced_width=T.int32(1)):
                    b = job // chunks
                    d = job % chunks * lanes + lane
                    if b < batch and d < dim:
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
                                # Hold the previous window privately. A speculative step
                                # starts at accepted-1, which can overlap its destination.
                                old = T.alloc_local((span,), dtype)
                                for j in T.unroll(span):
                                    old[j] = 0
                                    if update or (initial and flags[b]):
                                        old[j] = state[slot, d, offset + j]
                                for t in T.serial(end - start):
                                    acc = T.alloc_local((1,), "float32")
                                    acc[0] = 0
                                    for j in T.unroll(width):
                                        pos = t + j * spacing
                                        value = T.alloc_local((1,), "float32")
                                        if pos < span:
                                            value[0] = T.cast(old[pos], "float32")
                                        else:
                                            value[0] = T.cast(x[start + pos - span, d], "float32")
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
                                    if pos < span:
                                        state[slot, d, j] = old[pos]
                                    else:
                                        state[slot, d, j] = x[start + pos - span, d]
                            else:
                                for t in T.serial(end - start):
                                    output[start + t, d] = 0

    return tilelang.compile(main, target="ascend", out_idx=[8])


def run(call, x, weight, state, bias, offsets, slots, accepted, flags, update):
    if not x.numel():
        return torch.empty_like(x)
    total, dim = x.shape
    batch = offsets.numel() - 1 if offsets is not None else total
    packed_state = state.contiguous()
    launch = _convolve(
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
        _lanes(total, batch, dim),
    )

    def metadata(t, count, dtype=torch.int32):
        return torch.empty(count, device=x.device, dtype=dtype) if t is None else t.contiguous()

    y = launch(
        x,
        weight,
        packed_state,
        metadata(offsets, batch + 1),
        metadata(slots, batch),
        metadata(accepted, batch),
        metadata(flags, batch, torch.bool),
        metadata(bias, dim, weight.dtype),
    )
    if packed_state is not state:
        state.copy_(packed_state)
    return y
