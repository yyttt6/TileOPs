"""Resident half-input training channels: FP32 two-pass centered statistics."""

import functools

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=128)
def build(batch, channels, spatial, dtype, eps, momentum, tracked, weighted, biased):
    tiles = (spatial + 127) // 128
    pitch = tiles * 128
    length = batch * spatial
    rows = 1
    if dtype == "float16" and channels % 64 == 0:
        for group_size in (4, 2):
            if (
                channels >= group_size * 64
                and 4 * batch * pitch * group_size + 4096 + 8 * channels < 208 * 1024
            ):
                rows = group_size
                break
    groups = channels // rows
    grid = min(groups, 64)
    assert spatial % 16 == 0 and 4 * batch * pitch + 1024 < 208 * 1024

    @T.prim_func
    def main(
        X: T.Tensor((batch, channels, spatial), dtype),
        RM: T.Tensor((channels,), "float32"),
        RV: T.Tensor((channels,), "float32"),
        W: T.Tensor((channels,), "float32"),
        B: T.Tensor((channels,), "float32"),
        Y: T.Tensor((batch, channels, spatial), dtype),
        Mean: T.Tensor((channels,), "float32"),
        Rstd: T.Tensor((channels,), "float32"),
    ):
        with T.Kernel(grid) as bx:
            x = T.alloc_shared((batch, rows, pitch), dtype)
            y = T.alloc_shared((batch, rows, pitch), dtype)
            stats = T.alloc_shared((rows, 3, 64), "float32")
            w = T.alloc_shared((channels,), "float32")
            bias_ub = T.alloc_shared((channels,), "float32")
            if weighted:
                T.copy(W[:channels], w[:channels])
            if biased:
                T.copy(B[:channels], bias_ub[:channels])
            for step in T.serial(T.ceildiv(groups, grid)):
                first = (step * grid + bx) * rows
                if first < channels:
                    for b in T.serial(batch):
                        T.copy(X[b, first : first + rows, :spatial], x[b, :rows, :spatial])
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        narrow = T.simd.pset(16)
                        zero = T.simd.vdup(T.float32(0), "float32")
                        for row in range(rows):
                            total = T.simd.alloc_local(1, "float32")
                            total[0] = zero
                            for b in range(batch):
                                for tile in range(tiles):
                                    live = T.simd.update_mask(
                                        T.min(64, (spatial - tile * 128) // 2), 32
                                    )
                                    packed = T.simd.vld(x[b, row, tile * 128])
                                    pair = T.simd.vadd(
                                        T.simd.vcvt(packed, "float32", part=0),
                                        T.simd.vcvt(packed, "float32", part=1),
                                        mask,
                                    )
                                    total[0] = T.simd.vadd(
                                        total[0], T.simd.vsel(pair, zero, live), mask
                                    )
                            mean = T.simd.vdiv(
                                T.simd.vdupv(T.simd.vcadd(total[0], mask), mask),
                                T.simd.vdup(T.float32(length), "float32"),
                                mask,
                            )
                            variance = T.simd.alloc_local(1, "float32")
                            variance[0] = zero
                            for b in range(batch):
                                for tile in range(tiles):
                                    live = T.simd.update_mask(
                                        T.min(64, (spatial - tile * 128) // 2), 32
                                    )
                                    packed = T.simd.vld(x[b, row, tile * 128])
                                    even = T.simd.vsub(
                                        T.simd.vcvt(packed, "float32", part=0), mean, mask
                                    )
                                    odd = T.simd.vsub(
                                        T.simd.vcvt(packed, "float32", part=1), mean, mask
                                    )
                                    pair = T.simd.vadd(
                                        T.simd.vmul(even, even, mask),
                                        T.simd.vmul(odd, odd, mask),
                                        mask,
                                    )
                                    variance[0] = T.simd.vadd(
                                        variance[0], T.simd.vsel(pair, zero, live), mask
                                    )
                            var = T.simd.vdiv(
                                T.simd.vdupv(T.simd.vcadd(variance[0], mask), mask),
                                T.simd.vdup(T.float32(length), "float32"),
                                mask,
                            )
                            inv = T.simd.vdiv(
                                T.simd.vdup(T.float32(1), "float32"),
                                T.simd.vsqrt(T.simd.vadds(var, T.float32(eps), mask), mask),
                                mask,
                            )
                            T.simd.vsts(stats[row, 0, 0], mean, mask)
                            T.simd.vsts(stats[row, 1, 0], var, mask)
                            T.simd.vsts(stats[row, 2, 0], inv, mask)
                            for b in range(batch):
                                for tile in range(tiles):
                                    packed = T.simd.vld(x[b, row, tile * 128])
                                    even = T.simd.vmul(
                                        T.simd.vsub(
                                            T.simd.vcvt(packed, "float32", part=0), mean, mask
                                        ),
                                        inv,
                                        mask,
                                    )
                                    odd = T.simd.vmul(
                                        T.simd.vsub(
                                            T.simd.vcvt(packed, "float32", part=1), mean, mask
                                        ),
                                        inv,
                                        mask,
                                    )
                                    if weighted:
                                        weight = T.simd.vld(w[first + row], dist="BRC_B32")
                                        even = T.simd.vmul(even, weight, mask)
                                        odd = T.simd.vmul(odd, weight, mask)
                                    if biased:
                                        bias = T.simd.vld(bias_ub[first + row], dist="BRC_B32")
                                        even = T.simd.vadd(even, bias, mask)
                                        odd = T.simd.vadd(odd, bias, mask)
                                    low = T.simd.vcvt(even, dtype, part=0, sat=False)
                                    high = T.simd.vcvt(odd, dtype, part=1, sat=False)
                                    both = T.simd.vor(
                                        T.reinterpret(low, "uint16x128"),
                                        T.reinterpret(high, "uint16x128"),
                                        narrow,
                                    )
                                    T.simd.vsts(
                                        y[b, row, tile * 128],
                                        T.reinterpret(both, dtype + "x128"),
                                        narrow,
                                    )
                    with T.SimtVF(threads=32):
                        for row in T.Parallel(rows):
                            c = first + row
                            Mean[c] = stats[row, 0, 0]
                            Rstd[c] = stats[row, 2, 0]
                            if tracked:
                                RM[c] = (1 - momentum) * RM[c] + momentum * stats[row, 0, 0]
                                RV[c] = (1 - momentum) * RV[c] + momentum * stats[row, 1, 0] * (
                                    length / (length - 1)
                                )
                    for b in T.serial(batch):
                        T.copy(y[b, :rows, :spatial], Y[b, first : first + rows, :spatial])

    return tilelang.compile(main, target="ascend", out_idx=[5, 6, 7])
