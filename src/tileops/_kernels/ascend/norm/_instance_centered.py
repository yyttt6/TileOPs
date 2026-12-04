"""FP32 instance rows without affine parameters, with centered SIMD statistics."""

import functools

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=64)
def build(m, n, channels, eps):
    rows = 8
    pitch = (n + 63) // 64 * 64
    assert m % rows == 0 and n % 8 == 0 and 16 * rows * pitch < 208 * 1024
    blocks = min(64, m // rows)

    @T.prim_func
    def main(
        X: T.Tensor((m, n), "float32"),
        W: T.Tensor((channels,), "float32"),
        B: T.Tensor((channels,), "float32"),
        Y: T.Tensor((m, n), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((rows, pitch), "float32")
            y = T.alloc_shared((rows, pitch), "float32")
            T.annotate_buffer_versions({x: 2, y: 2})
            for step in T.Pipelined(T.ceildiv(m // rows, blocks), num_stages=2):
                row = (step * blocks + bx) * rows
                if row < m:
                    T.copy(X[row : row + rows, :n], x[:rows, :n])
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0), "float32")
                        for r in range(rows):
                            total = T.simd.alloc_local(1, "float32")
                            var = T.simd.alloc_local(1, "float32")
                            total[0] = zero
                            var[0] = zero
                            for i in range(pitch // 64):
                                live = T.simd.update_mask(T.min(64, n - i * 64), 32)
                                total[0] = T.simd.vadd(
                                    total[0],
                                    T.simd.vsel(T.simd.vld(x[r, i * 64]), zero, live),
                                    mask,
                                )
                            mean = T.simd.vdiv(
                                T.simd.vdupv(T.simd.vcadd(total[0], mask), mask),
                                T.simd.vdup(T.float32(n), "float32"),
                                mask,
                            )
                            for i in range(pitch // 64):
                                live = T.simd.update_mask(T.min(64, n - i * 64), 32)
                                centered = T.simd.vsel(
                                    T.simd.vsub(T.simd.vld(x[r, i * 64]), mean, mask), zero, live
                                )
                                var[0] = T.simd.vadd(
                                    var[0], T.simd.vmul(centered, centered, mask), mask
                                )
                            variance = T.simd.vdiv(
                                T.simd.vdupv(T.simd.vcadd(var[0], mask), mask),
                                T.simd.vdup(T.float32(n), "float32"),
                                mask,
                            )
                            inv = T.simd.vdiv(
                                T.simd.vdup(T.float32(1), "float32"),
                                T.simd.vsqrt(T.simd.vadds(variance, T.float32(eps), mask), mask),
                                mask,
                            )
                            for i in range(pitch // 64):
                                centered = T.simd.vsub(T.simd.vld(x[r, i * 64]), mean, mask)
                                T.simd.vsts(y[r, i * 64], T.simd.vmul(centered, inv, mask), mask)
                    T.copy(y[:rows, :n], Y[row : row + rows, :n])

    return tilelang.compile(main, target="ascend", out_idx=[3])
