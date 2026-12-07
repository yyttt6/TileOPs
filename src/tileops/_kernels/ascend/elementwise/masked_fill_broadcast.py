"""Stream contiguous rows while reusing the padding mask across heads and queries."""

import functools
import math

import tilelang
import tilelang.ascend.language as T


def padding_mask_layout(xs, ms, shape, itemsize):
    if xs != shape or len(shape) != 4 or ms != (shape[0], 1, 1, shape[-1]):
        return None
    width = shape[-1]
    tile = 8192
    batch_stride = math.prod(shape[1:])
    if itemsize not in (1, 2, 4) or not width or width % 256 or tile % width or batch_stride % tile:
        return None
    return math.prod(shape), batch_stride, width, tile


@functools.lru_cache(maxsize=128)
def build_padding_mask(n, batch_stride, width, tile, dtype, fill_bits=None):
    grid = min(64, n // tile)
    mask_size = n // batch_stride * width
    lanes = {"int8": 256, "int16": 128, "int32": 64}[dtype]
    bits = 2048 // lanes

    @T.macro
    def apply(x, mask_bytes, fill_ub, y):
        with T.SimdVF():
            pred = T.simd.pset(bits)
            if fill_bits is None:
                fill = T.simd.vld(fill_ub[0], dist="BRC_B32" if bits == 32 else "BRC_B16")
            else:
                fill = T.simd.vdup(T.cast(fill_bits, dtype), dtype, pred)
            for vec in range(tile // lanes):
                mi = (vec * lanes) % width
                if bits == 32:
                    m = T.reinterpret(T.simd.vld(mask_bytes[mi], dist="UNPK4_B8"), "uint32x64")
                    choose = T.simd.vcmps(m, T.uint32(0), pred, op="ne")
                elif bits == 16:
                    m = T.reinterpret(T.simd.vld(mask_bytes[mi], dist="UNPK_B8"), "uint16x128")
                    choose = T.simd.vcmps(m, T.uint16(0), pred, op="ne")
                else:
                    m = T.simd.vld(mask_bytes[mi])
                    choose = T.simd.vcmps(m, T.uint8(0), pred, op="ne")
                out = T.simd.vsel(fill, T.simd.vld(x[vec * lanes]), choose)
                T.simd.vsts(y[vec * lanes], out, pred)

    @T.macro
    def stream(X, M, Y, value):
        with T.Kernel(grid) as bx:
            x = T.alloc_shared((tile,), dtype)
            y = T.alloc_shared((tile,), dtype)
            mask_bytes = T.alloc_shared((width,), "uint8")
            fill_ub = T.alloc_shared((64,), dtype)
            if fill_bits is None:
                T.copy(value[:1], fill_ub[:1])
            T.annotate_buffer_versions({x: 3, mask_bytes: 3, y: 2})
            for step in T.Pipelined(T.ceildiv(n // tile, grid), num_stages=3):
                block = step * grid + bx
                if block < n // tile:
                    begin = block * tile
                    start = (begin // batch_stride) * width
                    T.copy(M[start : start + width], mask_bytes)
                    T.copy(X[begin : begin + tile], x, l2_cache_ctrl=4)
                    apply(x, mask_bytes, fill_ub, y)
                    T.copy(y, Y[begin : begin + tile], l2_cache_ctrl=1)

    if fill_bits is None:

        @T.prim_func
        def tensor(
            X: T.Tensor((n,), dtype),
            M: T.Tensor((mask_size,), "uint8"),
            V: T.Tensor((1,), dtype),
            Y: T.Tensor((n,), dtype),
        ):
            stream(X, M, Y, V)

        return tilelang.compile(tensor, target="ascend", out_idx=[3])

    @T.prim_func
    def scalar(
        X: T.Tensor((n,), dtype), M: T.Tensor((mask_size,), "uint8"), Y: T.Tensor((n,), dtype)
    ):
        stream(X, M, Y, X)

    return tilelang.compile(scalar, target="ascend", out_idx=[2])
