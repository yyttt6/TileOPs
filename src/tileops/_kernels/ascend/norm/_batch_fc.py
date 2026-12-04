"""Rank-two training: adjacent lanes own independent contiguous channels."""

import functools

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=64)
def build(batch, channels, dtype, eps, momentum, tracked, weighted, biased):
    tile = 8
    groups = channels // tile
    blocks = min(64, groups)
    assert 1 < batch <= 64 and channels % tile == 0

    @T.prim_func
    def main(
        X: T.Tensor((batch, channels, 1), dtype),
        RM: T.Tensor((channels,), "float32"),
        RV: T.Tensor((channels,), "float32"),
        W: T.Tensor((channels,), "float32"),
        B: T.Tensor((channels,), "float32"),
        Y: T.Tensor((batch, channels, 1), dtype),
        Mean: T.Tensor((channels,), "float32"),
        Rstd: T.Tensor((channels,), "float32"),
    ):
        with T.Kernel(blocks) as bx:  # noqa: SIM117 - separate TileLang scopes
            with T.SimtVF(threads=256):
                for step in T.serial(T.ceildiv(groups, blocks)):
                    group = bx + step * blocks
                    if group < groups:
                        sums = T.alloc_reducer((tile,), "float32", op="sum")
                        variances = T.alloc_reducer((tile,), "float32", op="sum")
                        T.reducer_init(sums)
                        T.reducer_init(variances)
                        x = T.alloc_fragment((batch, tile), "float32")
                        for i, j in T.Parallel(batch, tile):
                            x[i, j] = X[i, group * tile + j, 0]
                            T.reducer_update(sums[j], x[i, j])
                        total = T.alloc_fragment((tile,), "float32")
                        T.finalize_reducer(sums, total)
                        for i, j in T.Parallel(batch, tile):
                            centered = x[i, j] - total[j] / batch
                            T.reducer_update(variances[j], centered * centered)
                        ss = T.alloc_fragment((tile,), "float32")
                        T.finalize_reducer(variances, ss)
                        for j in T.Parallel(tile):
                            c = group * tile + j
                            Mean[c] = total[j] / batch
                            Rstd[c] = T.rsqrt(ss[j] / batch + eps)
                            if tracked:
                                RM[c] = (1 - momentum) * RM[c] + momentum * total[j] / batch
                                RV[c] = (1 - momentum) * RV[c] + momentum * ss[j] / (batch - 1)
                        for i, j in T.Parallel(batch, tile):
                            c = group * tile + j
                            centered = (x[i, j] - total[j] / batch) * T.rsqrt(ss[j] / batch + eps)
                            affine = centered * W[c] if weighted else centered
                            Y[i, c, 0] = affine + B[c] if biased else affine

    return tilelang.compile(main, target="ascend", out_idx=[5, 6, 7])
