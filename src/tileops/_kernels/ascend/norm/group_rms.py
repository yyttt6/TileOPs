"""Grouped and zero-centred RMSNorm with a full-width affine vector."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T


@lru_cache(maxsize=96)
def _program(rows, columns, groups, dtype, eps, weighted, centered, fused, round_sum, threads):
    extent = tilelang.next_power_of_2(columns)
    blocks = min(64, rows)

    @T.prim_func
    def main(
        x: T.Tensor((rows, columns), dtype),
        weight: T.Tensor((groups, columns), dtype) if weighted else None,
        residual: T.Tensor((rows, columns), dtype) if fused else None,
        output: T.Tensor((rows, columns), dtype),
        updated: T.Tensor((rows, columns), dtype) if fused else None,
    ):
        with T.Kernel(blocks) as block:
            data = T.alloc_shared((extent,), dtype)
            w = T.alloc_shared((extent,), dtype)
            add = T.alloc_shared((extent,), dtype)
            y = T.alloc_shared((extent,), dtype)
            for row in T.serial(block, rows, blocks):
                T.copy(x[row, :], data[:columns])
                if weighted:
                    T.copy(weight[row % groups, :], w[:columns])
                if fused:
                    T.copy(residual[row, :], add[:columns])
                with T.SimtVF(threads=threads):
                    values = T.alloc_fragment((1, extent), "float32")
                    total = T.alloc_reducer((1,), "float32", op="sum")
                    T.reducer_init(total)
                    for r, i in T.Parallel(1, extent):
                        if i < columns:
                            if fused:
                                value = T.cast(data[i], "float32") + T.cast(add[i], "float32")
                                saved = T.cast(value, dtype)
                                add[i] = saved
                                if round_sum:
                                    values[r, i] = T.cast(saved, "float32")
                                else:
                                    values[r, i] = value
                            else:
                                values[r, i] = T.cast(data[i], "float32")
                        else:
                            values[r, i] = T.float32(0)
                        T.reducer_update(total[r], values[r, i] * values[r, i])
                    inv = T.alloc_fragment((1,), "float32")
                    T.finalize_reducer(total, inv)
                    for r in T.Parallel(1):
                        inv[r] = T.rsqrt(inv[r] / columns + eps)
                    for r, i in T.Parallel(1, extent):
                        if i < columns:
                            if weighted:
                                scale = T.cast(w[i], "float32") + (1.0 if centered else 0.0)
                                y[i] = values[r, i] * inv[r] * scale
                            else:
                                y[i] = values[r, i] * inv[r]
                T.copy(y[:columns], output[row, :])
                if fused:
                    T.copy(add[:columns], updated[row, :])

    return tilelang.compile(main, target="ascend", out_idx=[-2, -1] if fused else [-1])


_GROUP_THREADS = {
    (131072, 2560, 4, "bfloat16", 1e-06, True, True, False, True): 256,
    (16384, 2560, 4, "bfloat16", 1e-06, True, True, False, True): 256,
    (256, 2560, 4, "bfloat16", 1e-06, True, True, False, True): 256,
    (4096, 2048, 1, "bfloat16", 1e-06, True, True, False, True): 256,
    (4096, 2048, 1, "bfloat16", 1e-06, True, True, True, True): 256,
    (64, 2048, 1, "bfloat16", 1e-06, True, True, False, True): 256,
    (64, 2048, 1, "bfloat16", 1e-06, True, True, True, True): 256,
}


def _threads(columns):
    return 128 if columns < 4096 else 256


def normalize(call, x, weight, residual=None):
    columns = call.group_size or call.n
    groups = call.n // columns
    rows = x.numel() // columns
    weighted = weight is not None
    fused = residual is not None
    if columns > 16384:
        raise ValueError("The Ascend grouped RMSNorm path supports groups up to 16384 columns")
    args = (
        rows,
        columns,
        groups,
        str(x.dtype).split(".")[-1],
        call.eps,
        weighted,
        call.zero_centered,
        fused,
        call.round_before_norm,
    )
    program = _program(*args, _GROUP_THREADS.get(args, _threads(columns)))
    args = (x.view(rows, columns),)
    if weighted:
        args = (*args, weight.view(groups, columns))
    if fused:
        y, updated = program(*args, residual.view(rows, columns))
        return y.view_as(x), updated.view_as(x)
    return program(*args).view_as(x)
