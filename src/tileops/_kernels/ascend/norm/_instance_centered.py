"""FP32 instance rows without affine parameters, with centered SIMD statistics."""

import functools

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=64)
def build(m, n, channels, eps):
    rows = 8
    fold = 1 << ((n - 1).bit_length() - 1)
    vectors = fold // 64
    assert 128 <= fold <= 512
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
            partial = T.alloc_shared((rows, 64), "float32")
            means = T.alloc_shared((rows, 64), "float32")
            T.annotate_buffer_versions({x: 2, y: 2})
            for step in T.Pipelined(T.ceildiv(m // rows, blocks), num_stages=2):
                row = (step * blocks + bx) * rows
                if row < m:
                    T.copy(X[row : row + rows, :n], x[:rows, :n])
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        zero = T.simd.vdup(T.float32(0), "float32")
                        for r in range(rows):
                            # Fold the tail, reduce each vector, then combine adjacent
                            # partials to preserve FP32 rounding on high-offset rows.
                            for i in range(vectors):
                                front = T.simd.vld(x[r, i * 64])
                                front = T.simd.vmuls(front, T.float32(0.5 / fold), mask)
                                live = T.simd.update_mask(
                                    T.max(0, T.min(64, n - fold - i * 64)), 32
                                )
                                back = T.simd.vld(x[r, T.min(pitch - 64, fold + i * 64)])
                                tail = T.simd.vsel(
                                    T.simd.vmuls(back, T.float32(0.5 / fold), mask), zero, live
                                )
                                front = T.simd.vadd(front, tail, mask)
                                T.simd.vsts(
                                    partial[r, i], T.simd.vcadd(front, mask), mask, dist="ONEPT_B32"
                                )
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        parts = T.simd.update_mask(vectors, 32)
                        zero = T.simd.vdup(T.float32(0), "float32")
                        for r in range(rows):
                            subtotal = T.simd.vdupv(
                                T.simd.vcadd(T.simd.vld(partial[r, 0]), parts), mask
                            )
                            mean = T.simd.vmuls(subtotal, T.float32(2.0 * fold / n), mask)
                            T.simd.vsts(means[r, 0], mean, mask)
                            for i in range(vectors):
                                front = T.simd.vld(x[r, i * 64])
                                centered = T.simd.vsub(front, mean, mask)
                                front = T.simd.vmul(centered, centered, mask)
                                front = T.simd.vmuls(front, T.float32(0.5 / fold), mask)
                                live = T.simd.update_mask(
                                    T.max(0, T.min(64, n - fold - i * 64)), 32
                                )
                                back = T.simd.vld(x[r, T.min(pitch - 64, fold + i * 64)])
                                tail_centered = T.simd.vsub(back, mean, mask)
                                back = T.simd.vmul(tail_centered, tail_centered, mask)
                                tail = T.simd.vsel(
                                    T.simd.vmuls(back, T.float32(0.5 / fold), mask), zero, live
                                )
                                front = T.simd.vadd(front, tail, mask)
                                T.simd.vsts(
                                    partial[r, i], T.simd.vcadd(front, mask), mask, dist="ONEPT_B32"
                                )
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        parts = T.simd.update_mask(vectors, 32)
                        for r in range(rows):
                            subtotal = T.simd.vdupv(
                                T.simd.vcadd(T.simd.vld(partial[r, 0]), parts), mask
                            )
                            mean = T.simd.vld(means[r, 0])
                            variance = T.simd.vmuls(subtotal, T.float32(2.0 * fold / n), mask)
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
