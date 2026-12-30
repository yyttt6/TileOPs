"""Categorical embedding bags on Ascend.

Flatten (batch, feature) into rows. Each row has taps indices and produces
width values. SIMT gathers cover small or irregular rows. Wider rows use DMA
panels and SIMD reductions. Accumulation and the optional bias add use FP32.
"""

from typing import ClassVar, NamedTuple

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from tileops._kernels.indexing.categorical_embedding_bag import (
    CategoricalEmbeddingBagCall,
    CategoricalEmbeddingBagFwdInterface,
)
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type

# Per-core UB budgets in bytes. Index staging and padded transfers reserve
# extra space for working buffers and row alignment.
_STAGING_BYTES = 192 * 1024
_STAGING_WORDS = _STAGING_BYTES // 4
_PADDED_BYTES = 204 * 1024
_PIPELINE_BYTES = 208 * 1024


class _Bag(NamedTuple):
    rows: int
    features: int
    taps: int
    vocab: int
    width: int
    step: int  # int32 words per index
    dtype: str
    bias_type: str | None
    mean: bool
    padding: int
    cores: int


def _build(program):
    # Shape guards and the padding mask cover all row and column tails.
    return tilelang.compile(
        program, target="ascend", out_idx=-1, pass_configs={"tl.disable_safe_memory_legalize": True}
    )


def _normalize(size, index_type, vocab, cores):
    # A valid input contains only dictionary rows and the one padding sentinel.
    threads = min(512, max(32, ((size + cores * 32 - 1) // (cores * 32)) * 32))
    blocks = min(cores, (size + threads - 1) // threads)
    span = threads * blocks

    @T.prim_func
    def remap(I: T.Tensor((size,), index_type), Y: T.Tensor((size,), "int32")):
        with T.Kernel(blocks) as bx, T.SimtVF(threads=threads):
            t = T.get_thread_binding()
            for r in T.serial((size + span - 1) // span):
                i = r * span + bx * threads + t
                if i < size:
                    idx = I[i]
                    Y[i] = T.Select((idx >= 0) and (idx < vocab), T.cast(idx, "int32"), T.int32(-1))

    return tilelang.compile(remap, target="ascend", out_idx=-1)


def _window(bag: _Bag, *, short_bias=False, vector=False, narrow=False, long_bag=False):
    """Gather several taps per thread, loading eight bytes per row segment."""
    rows, features, taps, vocab, width, step, dtype, bias_type, mean, padding, cores = bag
    pack = 2 if dtype == "float32" else 4
    stride = width // pack
    packed = dtype == "bfloat16" and (vector or short_bias or long_bag)
    # Each BF16 pair can be widened by shifting its bits directly into an FP32 word.
    vector_half = dtype == "float16" and (vector or short_bias)
    guarded = narrow or (dtype == "float16" and (vector or long_bag))
    row_mask = (1 << (vocab - 1).bit_length()) - 1
    if short_bias:
        # Keep whole rows in each wave so the same small bias tile serves every wave.
        grain = 768 // stride
        if packed:
            grain = min(grain, features) if 384 <= features * stride <= 768 else 640 // stride
        rounds = (rows + cores * grain - 1) // (cores * grain)
        blockrows = rounds * grain
        blocks = (rows + blockrows - 1) // blockrows
        lanes, segments, groups = stride, 1, grain
        active = grain * stride
        threads = (active + 31) // 32 * 32
        slab = True
    else:
        lanes = min(32, stride & -stride)
        segments = stride // lanes
        limit = 1024
        if vector:
            limit = 800 if rows * stride > 1536 * cores else 768
        elif long_bag and not packed and width == 96 and bias_type:
            limit = 512
        threads = min(limit, (rows * stride + cores * 32 - 1) // (cores * 32) * 32)
        blocks = min(cores, (rows * stride + threads - 1) // threads)
        blockrows = (rows + blocks - 1) // blocks
        rounds = (blockrows * stride + threads - 1) // threads
        cap = 256 if vector else 1024 if dtype == "float32" else 512
        slab = (
            not long_bag
            and not narrow
            and cap % stride == 0
            and bias_type is None
            and rows * stride <= cores * cap
        )
        if slab:
            blockrows = min(rows, cap // stride)
            blocks = (rows + blockrows - 1) // blockrows
            threads = (blockrows * stride + 31) // 32 * 32
            rounds = 1
        elif (vector and rounds >= 3) or (long_bag and dtype == "float16" and rounds >= 2):
            threads = (blockrows * stride + rounds * 32 - 1) // (rounds * 32) * 32
        groups = threads // lanes
        active = threads
    bias_rows = features if bias_type else vocab
    footprint = features * stride * 8 + blockrows * taps * step * 4
    cache_bias = short_bias or (
        not narrow
        and not long_bag
        and bias_type is not None
        and rows >= cores * 4
        and footprint <= _STAGING_BYTES
    )
    bias_tile = features if cache_bias else 1
    window = (
        taps
        if taps <= 6 and not narrow
        else next(k for k in ((6, 4, 3, 2, 1) if narrow else (4, 3, 2, 1)) if taps % k == 0)
    )
    fold = 2 if taps == 8 and ((dtype == "float32" and cache_bias) or (packed and slab)) else 1
    # Long bags are reduced in groups of 16 to preserve the FP32 summation order.
    group_size = 16 if long_bag else taps
    each = T.vectorized if vector_half else T.unroll
    buf_type = "uint32" if packed else dtype
    buf_cols = 2 if packed else pack

    @T.prim_func
    def reduce(
        I: T.Tensor((rows, taps * step), "int32"),
        E: T.Tensor((vocab, width), dtype),
        B: T.Tensor((bias_rows, width), dtype),
        O: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(blocks) as bx:
            words = T.view(E, shape=(vocab, stride, 2), dtype="uint32")
            cached = T.alloc_shared((bias_tile, width), dtype)
            bias_words = T.view(cached, shape=(bias_tile, stride, 2), dtype="uint32")
            if cache_bias:
                T.copy(B, cached)
            start = bx * blockrows if slab else T.truncdiv(bx * rows, blocks)
            end = T.min(start + blockrows, rows) if slab else T.truncdiv((bx + 1) * rows, blocks)
            ids = T.alloc_shared((blockrows, taps * step), "int32")
            T.copy(I[start:end, :], ids[: end - start, :])
            with T.SimtVF(threads=threads):
                t = T.get_thread_binding()
                lane = T.truncmod(t, lanes)
                for i in T.serial(rounds):
                    seg = i * groups + T.truncdiv(t, lanes)
                    local = T.truncdiv(seg, segments)
                    row = start + local
                    col = (T.truncmod(seg, segments) * lanes + lane) * pack
                    if row < end and t < active:
                        count = T.alloc_local((1,), "int32")
                        count[0] = 0
                        acc = T.alloc_local((pack,), "float32")
                        buf = T.alloc_local((window, buf_cols), buf_type)
                        tmp = T.alloc_local((pack,), dtype)
                        keys = T.alloc_local((window,), "int32")
                        for j in each(pack):
                            acc[j] = 0.0
                        part = T.alloc_local((pack,), "float32")
                        for group in T.serial(taps // group_size):
                            if long_bag:
                                for j in T.unroll(pack):
                                    part[j] = 0.0
                            for tile in T.serial(group_size // window // fold):
                                for uroll in T.unroll(fold):
                                    w = group * (group_size // window) + tile * fold + uroll
                                    for k in T.unroll(window):
                                        keys[k] = ids[local, (w * window + k) * step]
                                    for k in T.unroll(window):
                                        key = keys[k]
                                        if packed:
                                            if slab:
                                                if key != padding:
                                                    for u in T.vectorized(2):
                                                        buf[k, u] = words[
                                                            key & row_mask if short_bias else key,
                                                            T.truncdiv(col, pack),
                                                            u,
                                                        ]
                                                else:
                                                    for u in T.unroll(2):
                                                        buf[k, u] = T.uint32(0)
                                            else:
                                                for u in T.vectorized(2):
                                                    buf[k, u] = words[
                                                        T.max(0, key), T.truncdiv(col, pack), u
                                                    ]
                                        elif guarded and key == padding:
                                            for j in T.vectorized(pack):
                                                buf[k, j] = T.cast(0, dtype)
                                        else:
                                            for j in T.vectorized(pack):
                                                buf[k, j] = E[
                                                    key & row_mask if narrow else T.max(0, key),
                                                    col + j,
                                                ]
                                    for k in T.unroll(window):
                                        if packed:
                                            for j in T.unroll(2):
                                                word = (
                                                    buf[k, j]
                                                    if slab
                                                    else T.Select(
                                                        keys[k] == padding, T.uint32(0), buf[k, j]
                                                    )
                                                )
                                                if long_bag:
                                                    part[j * 2] += T.reinterpret(
                                                        word << 16, "float32"
                                                    )
                                                    part[j * 2 + 1] += T.reinterpret(
                                                        word & T.uint32(0xFFFF0000), "float32"
                                                    )
                                                else:
                                                    acc[j * 2] += T.reinterpret(
                                                        word << 16, "float32"
                                                    )
                                                    acc[j * 2 + 1] += T.reinterpret(
                                                        word & T.uint32(0xFFFF0000), "float32"
                                                    )
                                        else:
                                            for j in each(pack):
                                                x = T.cast(buf[k, j], "float32")
                                                value = (
                                                    x
                                                    if guarded
                                                    else T.Select(
                                                        keys[k] != padding, x, T.float32(0)
                                                    )
                                                )
                                                if long_bag:
                                                    part[j] += value
                                                else:
                                                    acc[j] += value
                                        if mean:
                                            count[0] += T.cast(keys[k] != padding, "int32")
                            if long_bag:
                                for j in T.unroll(pack):
                                    acc[j] += part[j]
                        if mean:
                            if long_bag and dtype == "float32" and bias_type is not None:
                                divisor = T.cast(T.max(1, count[0]), "float32")
                                for j in T.unroll(pack):
                                    quotient = acc[j] / divisor
                                    q_high = T.reinterpret(
                                        T.reinterpret(quotient, "uint32") & T.uint32(0xFFFFFF80),
                                        "float32",
                                    )
                                    residual = (acc[j] - q_high * divisor) - (
                                        quotient - q_high
                                    ) * divisor
                                    acc[j] = quotient + residual / divisor
                            elif not vector and not long_bag:
                                # The FP32 path has at most eight taps. Use signed powers of two
                                # to recover the residual for its non-power-of-two divisors.
                                n = T.max(1, count[0])
                                den = T.cast(n, "float32")
                                high = T.Select(n == 7, T.float32(8), T.float32(4))
                                for j in T.unroll(pack):
                                    q = acc[j] / den
                                    if n == 3 or n == 5 or n == 6 or n == 7:
                                        residual = (acc[j] - high * q) - (den - high) * q
                                        qfix = residual / den
                                        acc[j] = q + qfix
                                    else:
                                        acc[j] = q
                            else:
                                for j in T.unroll(pack):
                                    acc[j] /= T.cast(T.max(1, count[0]), "float32")
                        if short_bias and packed:
                            for u in T.vectorized(2):
                                buf[0, u] = bias_words[
                                    T.truncmod(row, features), T.truncdiv(col, pack), u
                                ]
                            for j in T.unroll(2):
                                bias_word = buf[0, j]
                                acc[j * 2] += T.reinterpret(bias_word << 16, "float32")
                                acc[j * 2 + 1] += T.reinterpret(
                                    bias_word & T.uint32(0xFFFF0000), "float32"
                                )
                        elif bias_type is not None:
                            for j in T.vectorized(pack):
                                tmp[j] = (
                                    cached[T.truncmod(row, features), col + j]
                                    if cache_bias
                                    else B[T.truncmod(row, features), col + j]
                                )
                            for j in each(pack):
                                acc[j] += T.cast(tmp[j], "float32")
                        for j in each(pack):
                            tmp[j] = T.cast(acc[j], dtype)
                        for j in T.vectorized(pack):
                            O[row, col + j] = tmp[j]

    return _build(reduce)


def _dma(bag: _Bag, width: int, *, pairs=False, partial=False):
    """Pipeline row gathers and SIMD reductions, splitting wide rows over cores."""
    rows, features, taps, vocab, stride, step, dtype, bias_type, mean, padding, cores = bag
    panels = (stride + width - 1) // width
    tail_group = ((stride - 1) % width) // 64
    scalar = dtype == "float32" and stride % 32 != 0
    blocks = min(rows, max(1, cores // panels))
    rounds = (rows + blocks - 1) // blocks
    bias_rows = features if bias_type else vocab
    cols = width // 64
    pitch = taps * step
    cached = features if bias_type else 1
    unit = 4 if dtype == "float32" else 2
    size4 = (cached + 4 * (taps + 1)) * width * unit + rounds * pitch * 4
    size3 = (cached + 3 * (taps + 1)) * width * unit + rounds * pitch * 4
    compact = width <= 256 and 6 <= taps < 16 and rows >= 4 * cores
    use_pairs = (
        pairs and (taps >= 16 or compact) and taps % 2 == 0 and vocab * width * unit < (1 << 31)
    )
    stages = (
        4
        if size4 <= _PIPELINE_BYTES and (mean or use_pairs)
        else 3
        if size3 <= _PIPELINE_BYTES
        else 2
    )
    burst = 4 if taps % 4 == 0 else 2 if taps % 2 == 0 else 1
    if partial and (taps >= 32 or taps % 16 == 0):
        burst = 16
    elif (6 if pairs else 8 if partial else 16) <= taps <= 32:
        burst = taps
    skip_padding = partial or (not pairs and taps > 24)

    @T.prim_func
    def gather(
        I: T.Tensor((rows, pitch), "int32"),
        E: T.Tensor((vocab, stride), dtype),
        B: T.Tensor((bias_rows, stride), dtype),
        O: T.Tensor((rows, stride), dtype),
    ):
        with T.Kernel(blocks * panels) as bid:
            bx = T.truncdiv(bid, panels)
            col = T.truncmod(bid, panels) * width
            live = stride if panels == 1 else T.min(width, stride - col)
            ids = T.alloc_shared((rounds, pitch), "int32")
            data = T.alloc_shared((taps, width), dtype)
            out = T.alloc_shared((width,), dtype)
            b = T.alloc_shared((cached, width), dtype)
            begin = T.truncdiv(bx * rows, blocks)
            end = T.truncdiv((bx + 1) * rows, blocks)
            T.copy(I[begin:end, :], ids[0 : end - begin, :])
            if bias_type is not None:
                T.copy(B[:, col : col + live], b[:, :live])
            T.annotate_buffer_versions({data: stages, out: stages})
            for r in T.Pipelined(end - begin, num_stages=stages):
                row = begin + r
                feat = T.truncmod(row, features)
                if use_pairs:
                    # Two sorted rows share a strided DMA. Restore tap order before reduction.
                    for g in T.serial(taps // burst):
                        for z in T.unroll(burst // 2):
                            k = g * burst + z * 2
                            x0 = T.max(0, ids[r, k * step])
                            x1 = T.max(0, ids[r, (k + 1) * step])
                            lo = T.min(x0, x1)
                            hi = T.max(x0, x1)
                            if dtype != "float32" or compact or x1 != x0:
                                view = T.StridedTensor(
                                    (vocab, 2, width),
                                    (width, (hi - lo) * width, 1),
                                    dtype,
                                    data=E.data,
                                )
                                T.copy(view[lo, :, :], data[k : k + 2, :])
                            else:
                                T.copy(E[x0, :], data[k, :])
                                T.copy(E[x1, :], data[k + 1, :])
                else:
                    for g in T.serial(taps // burst):
                        for j in T.unroll(burst):
                            k = g * burst + j
                            idx = T.max(0, ids[r, k * step])
                            if not skip_padding or ids[r, k * step] != padding:
                                T.copy(E[idx, col : col + live], data[k, :live])
                    if taps % burst:
                        for z in T.unroll(taps % burst):
                            ix = (taps // burst) * burst + z
                            if ids[r, ix * step] != padding:
                                T.copy(
                                    E[T.max(0, ids[r, ix * step]), col : col + live],
                                    data[ix, :live],
                                )
                with T.SimdVF():
                    m = S.pset(32)
                    sums = S.alloc_local((2, cols), "float32")
                    count = S.alloc_local((1,), "float32")
                    one = S.vdup(1.0, "float32")
                    zero = S.vdup(0.0, "float32")
                    count[0] = zero
                    for j in T.unroll(cols):
                        sums[0, j] = zero
                        sums[1, j] = zero
                    for group in T.serial((taps + 15) // 16):
                        for j in T.unroll(cols):
                            sums[1, j] = zero
                        if use_pairs:
                            for pair in T.serial(group * 8, T.min(group * 8 + 8, taps // 2)):
                                k = 2 * pair
                                idx0 = S.vld(ids[r, k * step], "BRC_B32")
                                idx1 = S.vld(ids[r, (k + 1) * step], "BRC_B32")
                                live0 = S.vcmps(idx0, padding, m, "ne")
                                live1 = S.vcmps(idx1, padding, m, "ne")
                                swap = S.vcmp(idx0, idx1, m, "gt")
                                if mean:
                                    count[0] = S.vadd(count[0], S.vsel(one, zero, live0), m)
                                    count[0] = S.vadd(count[0], S.vsel(one, zero, live1), m)
                                for j in T.unroll(cols):
                                    if dtype == "float32":
                                        u = S.vld(data[k, j * 64])
                                        v2 = S.vld(data[k + 1, j * 64])
                                    else:
                                        u = S.vcvt(S.vld(data[k, j * 64], "UNPK_B16"), "float32", m)
                                        v2 = S.vcvt(
                                            S.vld(data[k + 1, j * 64], "UNPK_B16"), "float32", m
                                        )
                                    first = S.vsel(v2, u, swap)
                                    second = S.vsel(u, v2, swap)
                                    sums[1, j] = S.vadd(sums[1, j], S.vsel(first, zero, live0), m)
                                    sums[1, j] = S.vadd(sums[1, j], S.vsel(second, zero, live1), m)
                        else:
                            for k in T.serial(group * 16, T.min(group * 16 + 16, taps)):
                                val = S.vld(ids[r, k * step], "BRC_B32")
                                active = S.vcmps(val, padding, m, "ne")
                                if mean:
                                    count[0] = S.vadd(count[0], S.vsel(one, zero, active), m)
                                for j in T.unroll(cols):
                                    if dtype == "float32":
                                        v = S.vld(data[k, j * 64])
                                        sums[1, j] = S.vadd(sums[1, j], S.vsel(v, zero, active), m)
                                    else:
                                        v16 = S.vcvt(
                                            S.vld(data[k, j * 64], "UNPK_B16"), "float32", m
                                        )
                                        sums[1, j] = S.vadd(
                                            sums[1, j], S.vsel(v16, zero, active), m
                                        )
                        for j in T.unroll(cols):
                            sums[0, j] = S.vadd(sums[0, j], sums[1, j], m)
                    if scalar:
                        # CPU reference reduces the final incomplete 32 columns in four streams.
                        parts = S.alloc_local((4,), "float32")
                        for h in T.unroll(4):
                            parts[h] = zero
                        for group in T.serial(taps // 4):
                            for h in T.unroll(4):
                                ix = group * 4 + h
                                keep = S.vcmps(
                                    S.vld(ids[r, ix * step], "BRC_B32"), padding, m, "ne"
                                )
                                parts[h] = S.vadd(
                                    parts[h],
                                    S.vsel(S.vld(data[ix, tail_group * 64]), zero, keep),
                                    m,
                                )
                        pair = S.vadd(parts[0], parts[1], m)
                        triple = S.vadd(pair, parts[2], m)
                        final = S.alloc_local((1,), "float32")
                        final[0] = S.vadd(triple, parts[3], m)
                        for h in T.unroll(taps % 4):
                            ix = taps // 4 * 4 + h
                            keep = S.vcmps(S.vld(ids[r, ix * step], "BRC_B32"), padding, m, "ne")
                            final[0] = S.vadd(
                                final[0], S.vsel(S.vld(data[ix, tail_group * 64]), zero, keep), m
                            )
                        vectorized = S.update_mask(
                            T.min(64, T.max(0, (stride // 32) * 32 - col - tail_group * 64)),
                            width=32,
                        )
                        sums[0, tail_group] = S.vsel(sums[0, tail_group], final[0], vectorized)
                    den = S.vmax(count[0], one, m)
                    inv = S.vdiv(one, den, m, precision="ftz_true")
                    q = S.alloc_local((1,), "float32")
                    for j in T.unroll(cols):
                        if mean:
                            q[0] = S.vmul(sums[0, j], inv, m)
                            S.vmula(sums[0, j], S.vmuls(q[0], -1.0, m), den, m)
                            S.vmula(q[0], sums[0, j], inv, m)
                            sums[0, j] = q[0]
                        if bias_type is not None:
                            if dtype == "float32":
                                sums[0, j] = S.vadd(sums[0, j], S.vld(b[feat, j * 64]), m)
                            else:
                                sums[0, j] = S.vadd(
                                    sums[0, j],
                                    S.vcvt(S.vld(b[feat, j * 64], "UNPK_B16"), "float32", m),
                                    m,
                                )
                        if dtype == "float32":
                            S.vsts(out[j * 64], sums[0, j], m)
                        else:
                            S.vsts(out[j * 64], S.vcvt(sums[0, j], dtype, m), m, "PK_B32")
                T.copy(out[:live], O[row, col : col + live])

    return _build(gather)


def _chunks(bag: _Bag, width: int, *, paired=False):
    """Stream groups of sixteen rows when a full bag will not fit in UB."""
    rows, features, taps, vocab, stride, step, dtype, bias_type, mean, padding, cores = bag
    panels = max(1, stride // width)
    blocks = min(rows, max(1, cores // panels))
    rounds = (rows + blocks - 1) // blocks
    bias_rows = features if bias_type else vocab
    cols = width // 64
    pitch = taps * step
    cached = features if bias_type else 1
    stages = 3

    @T.prim_func
    def gather_reduce(
        I: T.Tensor((rows, pitch), "int32"),
        E: T.Tensor((vocab, stride), dtype),
        B: T.Tensor((bias_rows, stride), dtype),
        O: T.Tensor((rows, stride), dtype),
    ):
        with T.Kernel(blocks * panels) as bid:
            bx = T.truncdiv(bid, panels)
            col = T.truncmod(bid, panels) * width
            ids = T.alloc_shared((rounds, pitch), "int32")
            data = T.alloc_shared((16, width), dtype)
            out = T.alloc_shared((width,), dtype)
            partial = T.alloc_shared((width + 64,), "float32")
            b = T.alloc_shared((cached, width), dtype)
            begin = T.truncdiv(bx * rows, blocks)
            end = T.truncdiv((bx + 1) * rows, blocks)
            T.copy(I[begin:end, :], ids[0 : end - begin, :])
            if bias_type is not None:
                if paired:
                    T.copy(B[:, :], b[:, :stride])
                else:
                    T.copy(B[:, col : col + width], b)
            T.annotate_buffer_versions({data: stages})
            for it in T.Pipelined((end - begin) * (taps // 16), num_stages=stages):
                r = T.truncdiv(it, taps // 16)
                group = T.truncmod(it, taps // 16)
                row = begin + r
                feat = T.truncmod(row, features)
                if paired:
                    for pair in T.unroll(8):
                        k = pair * 2
                        x0 = T.max(0, ids[r, (group * 16 + k) * step])
                        x1 = T.max(0, ids[r, (group * 16 + k + 1) * step])
                        lo = T.min(x0, x1)
                        hi = T.max(x0, x1)
                        view = T.StridedTensor(
                            (vocab, 2, stride), (stride, (hi - lo) * stride, 1), dtype, data=E.data
                        )
                        T.copy(view[lo, :, :], data[k : k + 2, :stride])
                else:
                    for k in T.unroll(16):
                        idx = T.max(0, ids[r, (group * 16 + k) * step])
                        T.copy(E[idx, col : col + width], data[k, :])
                with T.SimdVF():
                    m = S.pset(32)
                    sums = S.alloc_local((cols,), "float32")
                    count = S.alloc_local((1,), "float32")
                    zero = S.vdup(0.0, "float32")
                    one = S.vdup(1.0, "float32")
                    count[0] = zero
                    for j in T.unroll(cols):
                        sums[j] = zero
                    if paired:
                        for pair in T.serial(8):
                            k = pair * 2
                            a0 = S.vld(ids[r, (group * 16 + k) * step], "BRC_B32")
                            a1 = S.vld(ids[r, (group * 16 + k + 1) * step], "BRC_B32")
                            p0 = S.vcmps(a0, padding, m, "ne")
                            p1 = S.vcmps(a1, padding, m, "ne")
                            swap = S.vcmp(a0, a1, m, "gt")
                            if mean:
                                count[0] = S.vadd(count[0], S.vsel(one, zero, p0), m)
                                count[0] = S.vadd(count[0], S.vsel(one, zero, p1), m)
                            for j in T.unroll(cols):
                                if dtype == "float32":
                                    u = S.vld(data[k, j * 64])
                                    v2 = S.vld(data[k + 1, j * 64])
                                else:
                                    u = S.vcvt(S.vld(data[k, j * 64], "UNPK_B16"), "float32", m)
                                    v2 = S.vcvt(
                                        S.vld(data[k + 1, j * 64], "UNPK_B16"), "float32", m
                                    )
                                first = S.vsel(v2, u, swap)
                                second = S.vsel(u, v2, swap)
                                sums[j] = S.vadd(sums[j], S.vsel(first, zero, p0), m)
                                sums[j] = S.vadd(sums[j], S.vsel(second, zero, p1), m)
                    else:
                        for k in T.serial(16):
                            val = S.vld(ids[r, (group * 16 + k) * step], "BRC_B32")
                            active = S.vcmps(val, padding, m, "ne")
                            if mean:
                                count[0] = S.vadd(count[0], S.vsel(one, zero, active), m)
                            for j in T.unroll(cols):
                                if dtype == "float32":
                                    v = S.vld(data[k, j * 64])
                                    sums[j] = S.vadd(sums[j], S.vsel(v, zero, active), m)
                                else:
                                    v16 = S.vcvt(S.vld(data[k, j * 64], "UNPK_B16"), "float32", m)
                                    sums[j] = S.vadd(sums[j], S.vsel(v16, zero, active), m)
                    if group > 0:
                        for j in T.unroll(cols):
                            sums[j] = S.vadd(S.vld(partial[j * 64]), sums[j], m)
                        if mean:
                            count[0] = S.vadd(S.vld(partial[width]), count[0], m)
                    if mean:
                        S.vsts(partial[width], count[0], m)
                    for j in T.unroll(cols):
                        S.vsts(partial[j * 64], sums[j], m)
                if group == taps // 16 - 1:
                    with T.SimdVF():
                        m = S.pset(32)
                        one = S.vdup(1.0, "float32")
                        sums = S.alloc_local((1, cols), "float32")
                        for j in T.unroll(cols):
                            sums[0, j] = S.vld(partial[j * 64])
                        den = S.vmax(S.vld(partial[width]), one, m) if mean else one
                        inv = S.vdiv(one, den, m, precision="ftz_true")
                        q = S.alloc_local((1,), "float32")
                        for j in T.unroll(cols):
                            if mean:
                                q[0] = S.vmul(sums[0, j], inv, m)
                                S.vmula(sums[0, j], S.vmuls(q[0], -1.0, m), den, m)
                                S.vmula(q[0], sums[0, j], inv, m)
                                sums[0, j] = q[0]
                            if bias_type is not None:
                                if dtype == "float32":
                                    sums[0, j] = S.vadd(sums[0, j], S.vld(b[feat, j * 64]), m)
                                else:
                                    sums[0, j] = S.vadd(
                                        sums[0, j],
                                        S.vcvt(S.vld(b[feat, j * 64], "UNPK_B16"), "float32", m),
                                        m,
                                    )
                            if dtype == "float32":
                                S.vsts(out[j * 64], sums[0, j], m)
                            else:
                                S.vsts(out[j * 64], S.vcvt(sums[0, j], dtype, m), m, "PK_B32")
                    if paired:
                        T.copy(out[:stride], O[row, :])
                    else:
                        T.copy(out, O[row, col : col + width])

    return _build(gather_reduce)


def _lanes(bag: _Bag):
    """Use parallel groups of taps to fill the vector unit for narrow embeddings."""
    rows, features, taps, vocab, width, step, dtype, bias_type, mean, padding, cores = bag
    blocks = min(rows, cores)
    batch = (rows + blocks - 1) // blocks
    parts = 4 + taps % 4 if dtype == "float32" else (taps + 15) // 16
    pitch = step * taps
    threads = min(512, ((batch * parts * width + 31) // 32) * 32)
    bias_rows = features if bias_type else vocab

    @T.prim_func
    def lanes(
        I: T.Tensor((rows, pitch), "int32"),
        E: T.Tensor((vocab, width), dtype),
        B: T.Tensor((bias_rows, width), dtype),
        O: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(blocks) as bx:
            ids = T.alloc_shared((batch, pitch), "int32")
            partial = T.alloc_shared((batch, parts, width), "float32")
            counts = T.alloc_shared((batch, parts, width), "int32")
            start = T.truncdiv(bx * rows, blocks)
            end = T.truncdiv((bx + 1) * rows, blocks)
            T.copy(I[start:end, :], ids[0 : end - start, :])
            with T.SimtVF(threads=threads):
                lane = T.get_thread_binding()
                for tile in T.serial((batch * parts * width + threads - 1) // threads):
                    off = tile * threads + lane
                    local = off // (parts * width)
                    group = (off // width) % parts
                    col = off % width
                    if local < end - start:
                        value = T.alloc_local((1,), "float32")
                        count = T.alloc_local((1,), "int32")
                        value[0] = 0.0
                        count[0] = 0
                        if dtype == "float32":
                            if group < 4:
                                for k in T.unroll(taps // 4):
                                    j = k * 4 + group
                                    key = ids[local, j * step]
                                    x = T.cast(E[T.max(0, key), col], "float32")
                                    value[0] += T.Select(key == padding, T.float32(0), x)
                                    if mean:
                                        count[0] += T.cast(key != padding, "int32")
                            elif taps % 4:
                                j = taps // 4 * 4 + group - 4
                                key = ids[local, j * step]
                                value[0] = T.Select(
                                    key == padding, T.float32(0), E[T.max(0, key), col]
                                )
                                if mean:
                                    count[0] = T.cast(key != padding, "int32")
                        else:
                            for k in T.unroll(16):
                                j = group * 16 + k
                                if j < taps:
                                    key = ids[local, j * step]
                                    x = T.cast(E[T.max(0, key), col], "float32")
                                    value[0] += T.Select(key == padding, T.float32(0), x)
                                    if mean:
                                        count[0] += T.cast(key != padding, "int32")
                        partial[local, group, col] = value[0]
                        if mean:
                            counts[local, group, col] = count[0]
            with T.SimtVF(threads=threads):
                lane = T.get_thread_binding()
                for tile in T.serial((batch * width + threads - 1) // threads):
                    off = tile * threads + lane
                    local = off // width
                    col = off % width
                    if local < end - start:
                        row = start + local
                        acc = T.alloc_local((1,), "float32")
                        total = T.alloc_local((1,), "int32")
                        acc[0] = 0.0
                        total[0] = 0
                        for g in T.unroll(parts):
                            acc[0] += partial[local, g, col]
                            if mean:
                                total[0] += counts[local, g, col]
                        if mean:
                            if dtype == "float32" and bias_type is not None:
                                # At most 128 valid taps. Both pieces multiply by den exactly in FP32.
                                divisor = T.cast(T.max(1, total[0]), "float32")
                                quotient = acc[0] / divisor
                                q_high = T.reinterpret(
                                    T.reinterpret(quotient, "uint32") & T.uint32(0xFFFFFF80),
                                    "float32",
                                )
                                residual = (acc[0] - q_high * divisor) - (
                                    quotient - q_high
                                ) * divisor
                                acc[0] = quotient + residual / divisor
                            else:
                                acc[0] /= T.cast(T.max(1, total[0]), "float32")
                        if bias_type is not None:
                            acc[0] += T.cast(B[row % features, col], "float32")
                        O[row, col] = T.cast(acc[0], dtype)

    return _build(lanes)


def _simt(bag: _Bag, *, resident=False):
    """General strided lookup with optional index staging and a UB-resident table."""
    rows, features, taps, vocab, width, step, dtype, bias_type, mean, padding, cores = bag
    pack = 1 if width <= 16 and taps >= 64 else 4 if width % 4 == 0 else 2 if width % 2 == 0 else 1
    size = rows * (width // pack)
    pitch = taps * step
    batch = (rows + cores - 1) // cores
    limit = (448 if dtype == "float32" and width <= 16 else 512) if taps >= 8 else 768
    staged = width < 256 and size >= limit * cores and batch * pitch <= _STAGING_WORDS
    if not staged:
        limit = 256
    threads = min(limit, max(32, ((size + cores * 32 - 1) // (cores * 32)) * 32))
    blocks = min(cores, (size + threads - 1) // threads)
    span = threads * blocks
    bias_rows = features if bias_type else vocab
    bias_dtype = bias_type or dtype
    segment = min(16, taps)
    full = taps // segment
    tail = taps % segment
    # Keep the DMA tail of the last embedding separate from the padding row.
    zero_row = vocab + (width + 15) // width
    # Keep FP32 vector columns and four-stream scalar columns in distinct warps.
    separate = resident and dtype == "float32" and width >= 32 and width % 32 != 0
    main = max(32, width // 32 * 32)
    extra = max(1, width - main)
    prepad = False
    lead = width
    storage = 1
    helpers = 32
    if resident:
        staged = True
        blocks = min(cores, rows)
        batch = (rows + blocks - 1) // blocks
        # Count valid taps once only when enough columns reuse that count.
        prepad = width >= 48 and rows * width >= cores * (1024 if mean else 512)
        elt = 4 if dtype == "float32" else 2
        lead = (
            (width + 63) // 64 * 64
            if 64 <= width < 256
            and vocab * ((width + 63) // 64 * 64) * elt + 4 * batch * pitch <= _STAGING_BYTES
            else width
        )
        prepad = prepad and (zero_row + 1) * lead * elt + 4 * batch * (pitch + 1) <= _PADDED_BYTES
        # Cache aligned half-precision rows, keeping the final partial vector in UB.
        pack = 1
        padded = (width + 63) // 64 * 64
        if (
            prepad
            and dtype != "float32"
            and (zero_row + 1) * padded * elt + 4 * batch * (pitch + 1) <= _PADDED_BYTES
        ):
            lead = padded
            pack = 4 if width % 4 == 0 or (width >= 256 and taps <= 96) else 2
        columns = (width + pack - 1) // pack
        size = rows * columns
        limit = 1024 if separate and not mean else 768 if pack == 2 else 512
        threads = min(limit, max(32, ((size + cores * 32 - 1) // (cores * 32)) * 32))
        storage = zero_row + 1 if prepad else vocab
        helpers = min(512, ((max(batch if mean else batch * taps, width) + 31) // 32) * 32)
    columns = (width + pack - 1) // pack
    sweeps = (batch * columns + threads - 1) // threads if staged else (size + span - 1) // span

    @T.prim_func
    def pool(
        I: T.Tensor((rows, taps * step), "int32"),
        E: T.Tensor((vocab, width), dtype),
        B: T.Tensor((bias_rows, width), bias_dtype),
        O: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(blocks) as bx:
            tab = T.alloc_shared((storage, lead if resident else 1), dtype)
            counts = T.alloc_shared((batch if prepad else 1,), "int32")
            ids = T.alloc_shared((batch if staged else 1, pitch if staged else 1), "int32")
            start = T.truncdiv(bx * rows, blocks) if staged else 0
            end = T.truncdiv((bx + 1) * rows, blocks) if staged else rows
            if resident:
                T.copy(E, tab[:vocab, :width])
            if staged:
                T.copy(I[start:end, :], ids[: end - start, :])
            if prepad:
                # Redirect padding to the final zero row and count once per bag.
                with T.SimtVF(threads=helpers):
                    lane = T.get_thread_binding()
                    for z in T.serial((width + helpers - 1) // helpers):
                        c = z * helpers + lane
                        if c < width:
                            tab[zero_row, c] = T.cast(0, dtype)
                    if not mean:
                        for h in T.serial((batch * taps + helpers - 1) // helpers):
                            pos = h * helpers + lane
                            b = pos // taps
                            k = pos % taps
                            if b < end - start:
                                key = ids[b, k * step]
                                ids[b, k * step] = T.Select(key == padding, zero_row, T.max(0, key))
                    else:
                        for h in T.serial((batch + helpers - 1) // helpers):
                            b = h * helpers + lane
                            if b < end - start:
                                total = T.alloc_local((1,), "int32")
                                total[0] = 0
                                for s in T.serial(taps // 16):
                                    for q in T.unroll(16):
                                        k = s * 16 + q
                                        v = ids[b, k * step]
                                        if mean:
                                            total[0] += T.cast(v != padding, "int32")
                                        ids[b, k * step] = T.Select(
                                            v == padding, zero_row, T.max(0, v)
                                        )
                                if taps % 16 != 0:
                                    for q in T.unroll(taps % 16):
                                        k = taps // 16 * 16 + q
                                        v = ids[b, k * step]
                                        if mean:
                                            total[0] += T.cast(v != padding, "int32")
                                        ids[b, k * step] = T.Select(
                                            v == padding, zero_row, T.max(0, v)
                                        )
                                if mean:
                                    counts[b] = total[0]
            with T.SimtVF(threads=threads):
                for t in T.Parallel(threads):
                    for it in T.serial(sweeps):
                        pos = it * threads + t if staged else it * span + bx * threads + t
                        local = (
                            T.Select(pos < batch * main, pos // main, (pos - batch * main) // extra)
                            if separate
                            else pos // columns
                        )
                        row = start + local
                        col = (
                            T.Select(
                                pos < batch * main, pos % main, main + (pos - batch * main) % extra
                            )
                            if separate
                            else (pos % columns) * pack
                        )
                        if row < end:
                            acc = T.alloc_local((pack,), "float32")
                            count = T.alloc_local((1,), "int32")
                            part = T.alloc_local((pack,), "float32")
                            tmp = T.alloc_local((pack,), dtype)
                            # The scalar remainder of the reference reduction accumulates
                            # four independent streams, then combines their partial sums.
                            if dtype == "float32" and width % 32 != 0 and col >= (width // 32) * 32:
                                slots = T.alloc_local((4, pack), "float32")
                                count[0] = 0
                                for h in T.unroll(4):
                                    for j in T.unroll(pack):
                                        slots[h, j] = 0.0
                                for group in T.serial(taps // 4):
                                    for h in T.unroll(4):
                                        key = (
                                            ids[local, (group * 4 + h) * step]
                                            if staged
                                            else I[row, (group * 4 + h) * step]
                                        )
                                        for j in T.vectorized(pack):
                                            tmp[j] = (
                                                tab[T.max(0, key), col + j]
                                                if resident
                                                else E[T.max(0, key), col + j]
                                            )
                                        for j in T.unroll(pack):
                                            slots[h, j] += T.Select(
                                                prepad or key != padding,
                                                T.cast(tmp[j], "float32"),
                                                T.float32(0),
                                            )
                                        if mean and not prepad:
                                            count[0] += T.cast(key != padding, "int32")
                                for j in T.unroll(pack):
                                    acc[j] = slots[0, j] + slots[1, j] + slots[2, j] + slots[3, j]
                                if taps % 4 != 0:
                                    for h in T.unroll(taps % 4):
                                        key = (
                                            ids[local, (taps // 4 * 4 + h) * step]
                                            if staged
                                            else I[row, (taps // 4 * 4 + h) * step]
                                        )
                                        for j in T.unroll(pack):
                                            acc[j] += T.Select(
                                                prepad or key != padding,
                                                T.cast(
                                                    (
                                                        tab[T.max(0, key), col + j]
                                                        if resident
                                                        else E[T.max(0, key), col + j]
                                                    ),
                                                    "float32",
                                                ),
                                                T.float32(0),
                                            )
                                        if mean and not prepad:
                                            count[0] += T.cast(key != padding, "int32")
                            else:
                                count[0] = 0
                                for j in T.unroll(pack):
                                    acc[j] = 0.0
                                for chunk in T.serial(full):
                                    for j in T.unroll(pack):
                                        part[j] = 0.0
                                    for k in T.unroll(segment):
                                        idx = (
                                            ids[local, (chunk * segment + k) * step]
                                            if staged
                                            else I[row, (chunk * segment + k) * step]
                                        )
                                        src = idx if prepad else T.max(idx, 0)
                                        for j in T.vectorized(pack):
                                            tmp[j] = (
                                                tab[src, col + j] if resident else E[src, col + j]
                                            )
                                        for j in T.unroll(pack):
                                            part[j] += T.Select(
                                                prepad or idx != padding,
                                                T.cast(tmp[j], "float32"),
                                                T.float32(0),
                                            )
                                        if mean and not prepad:
                                            count[0] += T.cast(idx != padding, "int32")
                                    for j in T.unroll(pack):
                                        acc[j] += part[j]
                                if tail > 0:
                                    for j in T.unroll(pack):
                                        part[j] = 0.0
                                    for k in T.unroll(tail):
                                        idx = (
                                            ids[local, (full * segment + k) * step]
                                            if staged
                                            else I[row, (full * segment + k) * step]
                                        )
                                        src = idx if prepad else T.max(idx, 0)
                                        for j in T.vectorized(pack):
                                            tmp[j] = (
                                                tab[src, col + j] if resident else E[src, col + j]
                                            )
                                        for j in T.unroll(pack):
                                            part[j] += T.Select(
                                                prepad or idx != padding,
                                                T.cast(tmp[j], "float32"),
                                                T.float32(0),
                                            )
                                        if mean and not prepad:
                                            count[0] += T.cast(idx != padding, "int32")
                                    for j in T.unroll(pack):
                                        acc[j] += part[j]
                            for j in T.unroll(pack):
                                if mean:
                                    if dtype == "float32" and bias_type is not None:
                                        # At most 128 valid taps. Both pieces multiply by den exactly in FP32.
                                        divisor = T.cast(
                                            T.max(1, counts[local] if prepad else count[0]),
                                            "float32",
                                        )
                                        quotient = acc[j] / divisor
                                        q_high = T.reinterpret(
                                            T.reinterpret(quotient, "uint32")
                                            & T.uint32(0xFFFFFF80),
                                            "float32",
                                        )
                                        residual = (acc[j] - q_high * divisor) - (
                                            quotient - q_high
                                        ) * divisor
                                        acc[j] = quotient + residual / divisor
                                    else:
                                        acc[j] /= T.cast(
                                            T.max(1, counts[local] if prepad else count[0]),
                                            "float32",
                                        )
                                if bias_type is not None:
                                    acc[j] += T.cast(
                                        B[
                                            row % features,
                                            T.min(col + j, width - 1) if width % pack else col + j,
                                        ],
                                        "float32",
                                    )
                                tmp[j] = T.cast(acc[j], dtype)
                            if width % pack:
                                for j in T.unroll(pack):
                                    if col + j < width:
                                        O[row, col + j] = tmp[j]
                            else:
                                for j in T.vectorized(pack):
                                    O[row, col + j] = tmp[j]

    return _build(pool)


def _single(bag: _Bag):
    """Copy one row per output when pooling degenerates to an embedding lookup."""
    rows, features, taps, vocab, width, step, dtype, bias_type, mean, padding, cores = bag
    pitch = step
    group = 16
    storage = (width + 63) // 64 * 64
    blocks = min((rows + group - 1) // group, cores)
    n = (rows + blocks - 1) // blocks

    @T.prim_func
    def lookup(
        I: T.Tensor((rows, pitch), "int32"),
        E: T.Tensor((vocab, width), dtype),
        B: T.Tensor((vocab, width), dtype),
        O: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(blocks) as bx:
            ids = T.alloc_shared((n, pitch), "int32")
            data = T.alloc_shared((group, storage), dtype)
            begin = T.truncdiv(rows * bx, blocks)
            end = T.truncdiv(rows * (bx + 1), blocks)
            T.copy(I[begin:end, :], ids[: end - begin, :])
            T.annotate_buffer_versions({data: 2})
            for r in T.Pipelined(T.truncdiv(end - begin + group - 1, group), num_stages=2):
                off = r * group
                count = T.min(group, end - begin - off)
                for k in T.unroll(group):
                    if k < count:
                        idx = ids[off + k, 0]
                        if idx == padding:
                            T.fill(data[k, :], 0)
                        else:
                            T.copy(E[idx, :], data[k, :width])
                T.copy(data[:count, :width], O[begin + off : begin + off + count, :])

    return tilelang.compile(lookup, target="ascend", out_idx=-1)


def _two(bag: _Bag):
    """Read both embeddings into registers before masking padding."""
    rows, features, taps, vocab, width, step, dtype, bias_type, mean, padding, cores = bag
    pack = 4
    n = rows * (width // pack)
    threads = 256
    blocks = min(cores, (n + threads - 1) // threads)
    stride = threads * blocks

    @T.prim_func
    def gather_two(
        I: T.Tensor((rows, taps * step), "int32"),
        E: T.Tensor((vocab, width), dtype),
        B: T.Tensor((vocab, width), dtype),
        O: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(blocks) as bx, T.SimtVF(threads=threads):
            lane = T.get_thread_binding()
            for tile in T.serial((n + stride - 1) // stride):
                off = tile * stride + bx * threads + lane
                if off < n:
                    row = T.truncdiv(off, width // pack)
                    col = T.truncmod(off, width // pack) * pack
                    x = I[row, 0]
                    y = I[row, step]
                    a = T.alloc_local((pack,), dtype)
                    b = T.alloc_local((pack,), dtype)
                    for j in T.vectorized(pack):
                        a[j] = E[T.max(0, x), col + j]
                        b[j] = E[T.max(0, y), col + j]
                    for j in T.vectorized(pack):
                        ax = T.Select(x != padding, T.cast(a[j], "float32"), T.float32(0))
                        by = T.Select(y != padding, T.cast(b[j], "float32"), T.float32(0))
                        O[row, col + j] = T.cast(ax + by, dtype)

    return _build(gather_two)


def _select(bag: _Bag):
    """Select a schedule from data types, per-core work and UB footprint."""
    rows, features, taps, vocab, width, step, dtype, bias_type, mean, padding, cores = bag
    half = dtype != "float32"
    if (
        not mean
        and half
        and taps == 2
        and width % 4 == 0
        and vocab * width < (1 << 30)
        and rows * width <= 1024 * cores
        and bias_type is None
    ):
        return _two(bag)
    same = not bias_type or bias_type == dtype
    pitch = taps * step
    batch = (rows + cores - 1) // cores
    ids = batch * pitch
    bias_rows = features if bias_type else 1
    elt = 2 if half else 4
    # A small vocabulary can stay in UB along with all the indices for this core.
    parts = (taps + 15) // 16
    if same and half and width <= 16 and 64 <= taps <= 128 and batch * parts * width <= 512:
        return _lanes(bag)
    keep_long = dtype == "bfloat16" and width in (32, 64) and taps >= 32 and taps % 16 == 0
    keep_panel = width >= 256 and width % 64 != 0 and (not half or taps < 32)
    small_table = vocab * width * elt <= 65536 and ids * 4 + vocab * width * elt <= _STAGING_BYTES
    if (
        small_table
        and not keep_long
        and not keep_panel
        and (taps >= 16 or (taps >= 8 and 64 < width < 256 and width % 64 != 0))
    ):
        return _simt(bag, resident=True)
    if not same:
        return _simt(bag)
    if taps == 1 and bias_type is None and 32 <= width <= 1024:
        blocks = min((rows + 15) // 16, cores)
        if (
            32 * ((width + 63) // 64 * 64) * elt + 4 * pitch * ((rows + blocks - 1) // blocks)
            <= _PIPELINE_BYTES
        ):
            return _single(bag)

    if not half and taps <= 8 and width in (32, 64, 128) and ids <= _STAGING_WORDS:
        return _window(bag)

    # Pipeline full rows only if three complete stages fit.
    size = ((features * width if bias_type else 1) + 3 * (taps + 1) * width) * elt + ids * 4
    aligned = width % 64 == 0
    full_row = (128 <= width <= 256 and taps <= 32) or (256 < width <= 1024 and half and taps <= 12)
    if aligned and full_row and taps * width >= 768 and size <= _PIPELINE_BYTES:
        return _dma(bag, width, pairs=True)

    if ids <= _STAGING_WORDS and not mean and half and taps <= 16 and width % 4 == 0:
        narrow = width not in (32, 64, 128, 256) or taps > width // 4
        if not narrow or width * vocab < (1 << 30):
            if bias_type and 2 <= taps <= 4:
                extra = 320 if dtype == "bfloat16" else 384
                fits = features * width * 2 + (ids + extra * pitch) * 4 <= _STAGING_BYTES
                short = width * vocab < (1 << 30) if dtype == "bfloat16" else rows >= cores * 4
                if fits and short and width <= 2560:
                    return _window(bag, short_bias=True)
            return _window(
                bag,
                narrow=narrow,
                vector=not narrow and width <= 64 and taps >= 8 and taps % 4 == 0,
            )

    if not half and width < 32 and 16 <= taps <= 64:
        elements = batch * width * (4 + taps % 4)
        if elements <= 4096 and ids + 2 * elements <= _STAGING_WORDS:
            return _lanes(bag)
    if width == 64 and 16 < taps < 32 and rows <= cores * 12 and size <= _PIPELINE_BYTES:
        return _dma(bag, width, partial=True)
    if (
        (width in (32, 64) or (width == 96 and half))
        and taps >= 32
        and taps % 16 == 0
        and ids <= _STAGING_WORDS
    ):
        return _window(bag, long_bag=True)

    # A partial panel masks the tail and preserves the FP32 scalar reduction order.
    padded = (width + 63) // 64 * 64
    need = (bias_rows + 2 * (taps + 1)) * padded * elt + ids * 4
    if (
        64 < width < 256
        and not aligned
        and (taps >= 24 or taps >= 8 and rows >= cores * 2 and rows * width <= cores * 2048)
    ):
        pair_need = (bias_rows + 55) * padded * elt + ids * 4 + 10 * padded + 1024
        if (
            width % 32 == 0
            and taps % 16 == 0
            and vocab * width * elt < (1 << 31)
            and pair_need <= _PIPELINE_BYTES
        ):
            return _chunks(bag, padded, paired=True)
        if need <= _PIPELINE_BYTES:
            return _dma(bag, padded, partial=True)

    if width >= 256 and not aligned:
        for panel in (320, 192, 128, 64) if width <= 320 else (256, 192, 128, 64):
            panels = (width + panel - 1) // panel
            if panels <= cores:
                blocks = min(rows, cores // panels)
                size = (bias_rows + 2 * (taps + 1)) * panel * elt + (
                    (rows + blocks - 1) // blocks
                ) * pitch * 4
                if size <= _PIPELINE_BYTES:
                    return _dma(bag, panel, partial=True)

    if aligned and width >= 128 and taps >= 8:
        for chunked in (True, False):
            if chunked and (taps < 48 or taps % 16):
                continue
            for panel in (512, 384, 256, 192, 128, 64):
                if width % panel or width // panel > cores or (chunked and panel < 128):
                    continue
                blocks = min(rows, cores // (width // panel))
                index_bytes = ((rows + blocks - 1) // blocks) * pitch * 4
                if chunked:
                    size = ((bias_rows + 49) * elt + 4) * panel + 256 + index_bytes
                    if size <= _PIPELINE_BYTES:
                        paired = (
                            panel == width
                            and panel <= 256
                            and vocab * width * elt < (1 << 31)
                            and size + 6 * panel * (elt + 4) + 768 <= _PIPELINE_BYTES
                        )
                        return _chunks(bag, panel, paired=paired)
                elif (bias_rows + 3 * (taps + 1)) * panel * elt + index_bytes <= _PIPELINE_BYTES:
                    return _dma(bag, panel)
    if (
        bias_type is None
        and half
        and 48 <= width < 64
        and taps >= 8
        and rows >= cores
        and need <= _PADDED_BYTES
    ):
        return _dma(bag, 64, partial=True)
    if ids <= _STAGING_WORDS and 2 <= taps <= 16 and rows >= cores:
        if taps < 8 and width >= 256 and aligned and size <= _PADDED_BYTES:
            return _dma(bag, width, pairs=True)
        if 32 < width < 256 and not aligned:
            partial = (
                (not half and (mean or width >= 128 or width % 32 != 0))
                or width >= 96
                and (taps >= 8 or half and bias_type is None and taps >= 4 and rows >= cores * 4)
            )
            if (
                partial
                and need <= _PADDED_BYTES
                and (width >= 96 or taps >= 8 and width >= 48 and rows >= cores * 8)
            ):
                return _dma(bag, padded, partial=True)
            if width % 4 == 0 and (half or width % 32 == 0 and taps <= 8):
                return _window(bag)
        if mean and half and width in (32, 64, 128):
            return _window(bag, vector=taps % 4 == 0)
    return _simt(bag)


def _compile(bag: _Bag):
    # Valid dictionary rows fit in int32. Remap wider sentinels before reading
    # the low word of int64 indices, which could alias a valid dictionary row.
    remap = None
    if bag.padding >= bag.vocab or bag.padding < -(1 << 31):
        remap = _normalize(
            bag.rows * bag.taps, "int64" if bag.step == 2 else "int32", bag.vocab, bag.cores
        )
        bag = bag._replace(step=1, padding=-1)
    return remap, _select(bag)


class AscendCategoricalEmbeddingBagKernel(Kernel, CategoricalEmbeddingBagFwdInterface):
    """Sum or average up to 128 taps with signed 32-bit tensor offsets."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: CategoricalEmbeddingBagCall) -> str | None:
        if min(call.batch, call.features, call.taps, call.vocab, call.width) <= 0:
            return "the Ascend gather requires positive dimensions"
        if call.taps > 128:
            return "the FP32 reduction supports at most 128 taps per bag"
        rows = call.batch * call.features
        index_words = rows * call.taps * (2 if call.index_dtype == torch.int64 else 1)
        if max(index_words, rows * call.width, call.vocab * call.width) >= 1 << 31:
            return "the Ascend gather requires signed 32-bit tensor offsets"
        return super().refusal(call)

    def __init__(self, call: CategoricalEmbeddingBagCall):
        super().__init__(device_index=call.device.index)
        self.dtype = call.dtype
        self.shape = (call.batch, call.features, call.width)
        self.rows = call.batch * call.features
        bag = _Bag(
            self.rows,
            call.features,
            call.taps,
            call.vocab,
            call.width,
            2 if call.index_dtype == torch.int64 else 1,
            self.dtype_str,
            self.dtype_to_str(call.bias_dtype) if call.bias_dtype is not None else None,
            call.mean_pool,
            call.padding_idx,
            int(torch.npu.get_device_properties(call.device.index).vector_core_num),
        )
        # kernel_for reuses this compiled specialization for the same call.
        self.remap, self.program = _compile(bag)

    def forward(self, indices, embedding_table, bias=None):
        if self.remap is not None:
            indices = self.remap(indices.reshape(-1))
        words = indices.view(torch.int32).view(self.rows, -1)
        # Keep a uniform kernel signature. Bias loads disappear at compile time.
        return self.program(words, embedding_table, embedding_table if bias is None else bias).view(
            self.shape
        )


register_kernel_type("CategoricalEmbeddingBagFwdOp", "ascend", AscendCategoricalEmbeddingBagKernel)
