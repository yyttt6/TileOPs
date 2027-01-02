"""Gather rows from sorted device routes, preserving quantized bytes exactly."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


@lru_cache(maxsize=64)
def _route(rows, experts, has_weights, routes=0):
    steps = rows.bit_length()
    blocks = min(64, (max(rows, experts) + 127) // 128)

    @T.prim_func
    def main(
        ids: T.Tensor((rows,), "int32"),
        order: T.Tensor((rows,), "int64"),
        weights: T.Tensor((rows,), "float32") if has_weights else None,
        tokens: T.Tensor((rows,), "int32") if routes else None,
        ends: T.Tensor((experts,), "int32"),
        inverse: T.Tensor((rows,), "int32"),
        aligned: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            for step in T.serial(T.ceildiv(T.max(rows, experts), 128 * blocks)):
                with T.SimtVF(threads=128):
                    for lane in T.Parallel(128):
                        i = (step * blocks + bx) * 128 + lane
                        if i < rows:
                            index = order[i]
                            inverse[index] = i
                            if routes:
                                tokens[i] = T.cast(index // routes, "int32")
                            if has_weights:
                                aligned[i] = weights[index]
                            else:
                                aligned[i] = 0
                        if i < experts:
                            lo = T.alloc_local((1,), "int32")
                            hi = T.alloc_local((1,), "int32")
                            lo[0] = 0
                            hi[0] = rows
                            for _ in T.serial(steps):
                                if lo[0] < hi[0]:
                                    mid = (lo[0] + hi[0]) // 2
                                    if ids[mid] <= i:
                                        lo[0] = mid + 1
                                    else:
                                        hi[0] = mid
                            ends[i] = lo[0]

    return tilelang.compile(
        main, target="ascend", out_idx=[-4, -3, -2, -1] if routes else [-3, -2, -1]
    )


@lru_cache(maxsize=128)
def _gather(tokens, k, width, workers):
    rows = tokens * k
    grid = min(workers, rows)
    pitch = ((width + 31) // 32) * 32

    @T.prim_func
    def main(
        src: T.Tensor((tokens, width), "uint8"),
        order: T.Tensor((rows,), "int64"),
        dst: T.Tensor((rows, width), "uint8"),
    ):
        with T.Kernel(grid) as bx:
            data = T.alloc_shared((pitch,), "uint8")
            for dest in T.serial(bx, rows, grid):
                token = order[dest] // k
                T.copy(src[token, :], data[:width])
                T.copy(data[:width], dst[dest, :])

    return tilelang.compile(main, target="ascend", out_idx=[2])


def permute(call, hidden, ids, scales, weights):
    tokens, k = ids.shape
    # All IDs in the FP32 exact integer range can use the AI Core sort.
    key = ids.float() if call.num_experts <= 2**24 else ids
    owners, order = torch.sort(key.flatten())
    owners = owners.int()
    args = (owners, order) if weights is None else (owners, order, weights.view(-1))
    # Emit token addresses alongside the inverse map for the large
    # E4M3/E8M0 projection. Both payloads use the same contiguous gather.
    if (
        (tokens, k, call.num_experts, hidden.size(1)) == (4096, 6, 256, 4096)
        and hidden.dtype == torch.float8_e4m3fn
        and scales is not None
        and scales.dtype == torch.float8_e8m0fnu
        and weights is not None
    ):
        source, ends, inverse, aligned = _route(tokens * k, call.num_experts, True, k)(*args)
        packed = hidden.view(torch.uint8).index_select(0, source).view(hidden.dtype)
        packed_scales = scales.view(torch.uint8).index_select(0, source).view(scales.dtype)
        return packed, ends, inverse, packed_scales, aligned

    ends, inverse, aligned = _route(tokens * k, call.num_experts, weights is not None)(*args)

    def rows(x):
        data = x.view(torch.uint8)
        return _gather(tokens, k, data.shape[1], 64)(data, order).view(x.dtype)

    return (
        rows(hidden),
        ends,
        inverse,
        None if scales is None else rows(scales),
        None if weights is None else aligned,
    )
