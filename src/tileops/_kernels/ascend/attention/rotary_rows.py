"""Ascend row preparation for the projected Q, KV and lightning-index inputs."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


@lru_cache(maxsize=64)
def _rotate(tokens, heads, dim, positions, half, norm, eps, weighted, offset, threads):
    rows = tokens * heads
    grid = min(64, rows)
    bf = "bfloat16"
    tail = dim - 2 * half
    width = tilelang.next_power_of_2(dim)

    @T.prim_func
    def main(
        x: T.Tensor((rows, dim), bf),
        weight: T.Tensor((dim,), bf) if weighted else None,
        cos: T.Tensor((positions, half), "float32"),
        sin: T.Tensor((positions, half), "float32"),
        offsets: T.Tensor((1,), "int32") if offset is None else None,
        y: T.Tensor((rows, dim), bf),
    ):
        with T.Kernel(grid) as bx:
            w = T.alloc_shared((width,), bf)
            inp = T.alloc_shared((width,), bf)
            src = T.alloc_shared((width,), bf)
            c = T.alloc_shared((half,), "float32")
            s = T.alloc_shared((half,), "float32")
            out = T.alloc_shared((width,), bf)
            if weighted:
                T.copy(weight[:], w[:dim])
            for row in T.serial(bx, rows, grid):
                start = offsets[0] if offset is None else T.int32(offset)
                pos = T.max(0, T.min(positions - 1, row // heads + start))
                T.copy(cos[pos, :], c)
                T.copy(sin[pos, :], s)
                if norm:
                    T.copy(x[row, :], inp[:dim])
                    with T.SimtVF(threads=threads):
                        values = T.alloc_fragment((1, width), "float32")
                        squares = T.alloc_reducer((1,), "float32", op="sum")
                        T.reducer_init(squares)
                        for r, i in T.Parallel(1, width):
                            values[r, i] = T.if_then_else(
                                i < dim, T.cast(inp[i], "float32"), T.float32(0)
                            )
                            T.reducer_update(squares[r], values[r, i] * values[r, i])
                        inv = T.alloc_fragment((1,), "float32")
                        T.finalize_reducer(squares, inv)
                        for r in T.Parallel(1):
                            inv[r] = T.rsqrt(inv[r] / dim + eps)
                        for r, i in T.Parallel(1, width):
                            if i < dim:
                                if weighted:
                                    src[i] = values[r, i] * inv[r] * T.cast(w[i], "float32")
                                else:
                                    src[i] = values[r, i] * inv[r]
                else:
                    T.copy(x[row, :], src[:dim])
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(width):
                        if i < tail:
                            out[i] = src[i]
                        elif i < dim:
                            j = (i - tail) // 2
                            a = T.cast(src[tail + j * 2], "float32")
                            b = T.cast(src[tail + j * 2 + 1], "float32")
                            if (i - tail) % 2 == 0:
                                out[i] = a * c[j] - b * s[j]
                            else:
                                out[i] = a * s[j] + b * c[j]
                T.copy(out[:dim], y[row, :])

    return tilelang.compile(main, target="ascend", out_idx=[-1])


@lru_cache(maxsize=32)
def _group_scales(n, group, floor):
    groups = n // group
    blocks = min(64, (groups + 127) // 128)

    @T.prim_func
    def main(x: T.Tensor((n,), "bfloat16"), factor: T.Tensor((groups,), "float32")):
        with T.Kernel(blocks) as core:
            for step in T.serial(T.ceildiv(groups, blocks * 128)):
                with T.SimtVF(threads=128):
                    for i in T.Parallel(128):
                        g = (step * blocks + core) * 128 + i
                        if g < groups:
                            amax = T.alloc_local((1,), "float32")
                            amax[0] = T.float32(floor)
                            for j in T.serial(group):
                                amax[0] = T.max(amax[0], T.abs(T.cast(x[g * group + j], "float32")))
                            bits = T.reinterpret(
                                T.max(amax[0] / 448.0, T.float32(2.0**-126)), "uint32"
                            )
                            exponent = (bits + T.uint32(0x7FFFFF)) & T.uint32(0x7F800000)
                            factor[g] = T.reinterpret(exponent, "float32")

    return tilelang.compile(main, target="ascend", out_idx=[1])


def _scaled_fp8(rows, group, eps):
    flat = rows.contiguous().view(-1)
    scales = _group_scales(flat.numel(), group, eps)(flat)
    values = flat.float().view(-1, group) / scales[:, None]
    return values.clamp_(-448, 448).to(torch.float8_e4m3fn), scales


def _threads(dim):
    return min(128, tilelang.next_power_of_2(dim))


_NORM_BATCH = {512: 32, 4096: 32}


def _apply(x, weight, cos, sin, offsets, normalize, eps):
    t, h, d = x.shape
    if not t or not h:
        return torch.empty_like(x)
    scalar = offsets if isinstance(offsets, int) else None
    if (
        normalize
        and weight is None
        and t in _NORM_BATCH
        and (h, d) == (64, 512)
        and cos.shape == (32768, 32)
    ):
        program = _projected_rows(t, h, d, cos.shape[0], cos.shape[1], eps, scalar, _NORM_BATCH[t])
    else:
        program = _rotate(
            t,
            h,
            d,
            cos.shape[0],
            cos.shape[1],
            normalize,
            eps,
            weight is not None,
            scalar,
            _threads(d),
        )
    args = (x.view(t * h, d),)
    if weight is not None:
        args = (*args, weight)
    args = (*args, cos, sin)
    if scalar is None:
        args = (*args, offsets)
    return program(*args).view_as(x)


def prepare_rows(x, weight, cos, sin, offsets, call):
    rows = _apply(x, weight, cos, sin, offsets, True, call.eps)
    end = x.shape[-1] - 2 * cos.shape[1]
    if call.quant_group_size is not None and end and rows.numel():
        codes, scales = _scaled_fp8(rows[..., :end], call.quant_group_size, call.quant_eps)
        rows[..., :end].copy_((codes.float() * scales[:, None]).view_as(rows[..., :end]))
    return rows


def index_query(q, weights, cos, sin, offsets, call):
    from tileops._kernels.ascend.quantization.fp4_quant import _programs as fp4
    from tileops._kernels.ascend.transform.hadamard import _programs as hadamard

    if not q.numel():
        return q.to(torch.float8_e4m3fn), weights.float().clone()
    d = q.shape[-1]
    if d % 32 or d & (d - 1):
        raise ValueError("Expected a power-of-two head width divisible by 32")
    rotated = _apply(q, None, cos, sin, offsets, False, 0.0)
    mixed = hadamard(d, 1, "bfloat16", q.numel(), 64)(rotated.view(-1))
    scales, encode = fp4(q.numel(), 32, True)
    fake = encode(mixed, scales(mixed))
    codes, scale = _scaled_fp8(fake, d, 1e-4)
    return codes.view(q.shape), weights.float() * scale.view_as(weights)


@lru_cache(maxsize=16)
def _projected_rows(tokens, heads, dim, positions, half, eps, offset, batch):
    """Normalize in FP32, round once to BF16 and rotate the last 32 pairs."""
    rows = tokens * heads
    assert heads % batch == 0 and rows % (64 * batch) == 0
    bf = "bfloat16"

    @T.prim_func
    def main(
        x: T.Tensor((rows, dim), bf),
        cos: T.Tensor((positions, half), "float32"),
        sin: T.Tensor((positions, half), "float32"),
        offsets: T.Tensor((1,), "int32") if offset is None else None,
        y: T.Tensor((rows, dim), bf),
    ):
        with T.Kernel(64) as bx:
            inp = T.alloc_shared((batch, dim), bf)
            data = T.alloc_shared((batch, dim), bf)
            c = T.alloc_shared((half,), "float32")
            s = T.alloc_shared((half,), "float32")
            T.annotate_buffer_versions({inp: 2, data: 2, c: 2, s: 2})
            for step in T.Pipelined(rows // (64 * batch), num_stages=2):
                row = (step * 64 + bx) * batch
                start = offsets[0] if offset is None else T.int32(offset)
                pos = T.max(0, T.min(positions - 1, row // heads + start))
                T.copy(x[row : row + batch, :], inp)
                T.copy(cos[pos, :], c)
                T.copy(sin[pos, :], s)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for r in T.serial(batch):
                        acc = T.simd.alloc_local(1, "float32")
                        acc[0] = T.simd.vdup(T.float32(0), "float32", mask)
                        for j in T.unroll(8, explicit=True):
                            f = T.simd.vcvt(
                                T.simd.vld(inp[r, j * 64], dist="UNPK_B16"), "float32", part=0
                            )
                            acc[0] = T.simd.vadd(acc[0], T.simd.vmul(f, f, mask), mask)
                        mean = T.simd.vmuls(
                            T.simd.vdupv(T.simd.vcadd(acc[0], mask), mask), T.float32(1 / 512), mask
                        )
                        inverse = T.simd.vdiv(
                            T.simd.vdup(T.float32(1), "float32"),
                            T.simd.vsqrt(T.simd.vadds(mean, T.float32(eps), mask), mask),
                            mask,
                        )
                        for j in T.unroll(8, explicit=True):
                            value = T.simd.vcvt(
                                T.simd.vld(inp[r, j * 64], dist="UNPK_B16"), "float32", part=0
                            )
                            normalized = T.simd.vmul(value, inverse, mask)
                            T.simd.vsts(
                                data[r, j * 64],
                                T.simd.vcvt(normalized, bf, round="ROUND_R", sat=False, part=0),
                                mask,
                                dist="PK_B32",
                            )
                with T.SimtVF(threads=256):
                    for r, j in T.Parallel(batch, half):
                        first = dim - half * 2 + j * 2
                        a = T.cast(data[r, first], "float32")
                        b = T.cast(data[r, first + 1], "float32")
                        right = a * s[j] + b * c[j]
                        data[r, first] = a * c[j] - b * s[j]
                        data[r, first + 1] = right
                T.copy(data, y[row : row + batch, :], l2_cache_ctrl=0)

    return tilelang.compile(main, target="ascend", out_idx=[-1])
