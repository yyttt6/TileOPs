"""Ascend projections and in-place state updates for gated single-token decode."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
import torch.nn.functional as F

from tileops._kernels.ascend.gemm.dense_product import contract as _contract
from tileops._kernels.ascend.sequence_modeling.streams import _four_stream, _inject, _mean


def _geometry(k):
    return 128, 128 if k % 128 == 0 else 64


def _project(x, weight, geometry=None):
    b, m, k = x.shape
    n = weight.shape[1]
    bn, bk = geometry or _geometry(k)
    pad = (-k) % bk
    if pad:
        x, weight = F.pad(x, (0, pad)), F.pad(weight, (0, pad))
    return _contract(b, m, n, k + pad, 16, bn, bk)(x.contiguous(), weight.contiguous())


def _linear(x, weight, geometry=None):
    return _project(x[None], weight[None], geometry)[0].bfloat16()


def _inject_gated(branch, residual, logits):
    b, s = logits.shape
    d = branch.shape[1]
    weights = (2 * logits.float().sigmoid()).bfloat16().view(b, s, 1)
    if s == 4 and d % 256 == 0:
        kernel = _four_stream(b, d, min(d, 1024) if d % 1024 == 0 else 256, True)
    else:
        width = 128 if (b, s, d) == (1, 8, 3072) else min(d, 256)
        kernel = _inject(b, s, d, width)
    return kernel(residual.view(b, s, d), branch.contiguous(), weights).view_as(residual)


def gated_residual_projection(call, branch, weight, residual, logits):
    projected = _linear(branch, weight)
    if (
        tuple(branch.shape) == (1, 3072)
        and tuple(logits.shape) == (1, 2)
        and tuple(projected.shape) == (1, 2048)
    ):
        return _merge_logits(1, 2, 2048, False, 128)(projected, residual, logits)
    return _inject_gated(projected, residual, logits)


def gated_residual_mix(call, residual, norm_weight, joint_weight, up_weight):
    b, s, d = call.batch, call.streams, call.hidden
    if (b, s, d, call.rank) == (1, 4, 3072, 448):
        return _mix_step(call, residual, norm_weight, joint_weight, up_weight)
    x = residual.float().view(b, s, d)
    inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + call.eps)
    norm = (x * inv * (1 + norm_weight.float())).bfloat16()
    joint = _linear(norm.flatten(1), joint_weight)
    low = F.silu(joint[:, : call.rank].float()).bfloat16()
    logits = _linear(low, up_weight)
    if s == 4 and d % 256 == 0:
        kernel = _four_stream(b, d, min(d, 1024) if d % 1024 == 0 else 256, False)
    else:
        kernel = _mean(b, s, d, min(d, 256))
    return kernel(logits.view(b, s, d), norm), joint[:, call.rank :].contiguous()


_DIRECT_STREAM_SHAPES = ((1, 4, 2560), (1, 2, 2048), (1, 8, 3072))


def moe_residual_merge(call, shared, routed, shared_logit, logits, residual):
    from tileops._kernels.sequence_modeling.gated_decode import MoEResidualMergeCall

    b, s = logits.shape
    d = shared.size(1)
    if (
        isinstance(call, MoEResidualMergeCall)
        and (b, s, d) in _DIRECT_STREAM_SHAPES
        and all(t.is_contiguous() for t in (routed, residual, logits, shared, shared_logit))
    ):
        return _merge_logits(b, s, d, True, 128)(routed, residual, logits, shared, shared_logit)
    gate = shared_logit.float().sigmoid().bfloat16()
    branch = routed + (shared * gate)
    return _inject_gated(branch, residual, logits)


def indexed_moe_residual(call, x, gate_up, down, weights, ids, shared_logit, logits, residual):
    b, k = ids.shape
    # Use the wider output tile for both routed and shared projections
    # on the measured eight-route decode.
    geometry = (
        (256, 128)
        if (b, k, x.size(1), down.size(-1), gate_up.size(0)) == (1, 8, 2048, 512, 9)
        else None
    )
    routes = ids.flatten().long()
    gu = gate_up.index_select(0, routes)
    expanded = x.repeat_interleave(k, dim=0).unsqueeze(1)
    gate, up = _project(expanded, gu, geometry).chunk(2, -1)
    mid = (F.silu(gate) * up).bfloat16()
    projected = _project(mid, down.index_select(0, routes), geometry).view(b, k, -1).bfloat16()
    routed = (weights.unsqueeze(-1) * projected.float()).sum(1).bfloat16()
    gate, up = _linear(x, gate_up[-1], geometry).chunk(2, -1)
    shared = _linear((F.silu(gate.float()) * up.float()).bfloat16(), down[-1], geometry)
    return moe_residual_merge(call, shared, routed, shared_logit, logits, residual)


@lru_cache(maxsize=32)
def _update(rows, width, cols):
    parts = (width + cols - 1) // cols
    tasks = rows * parts
    grid = min(64, tasks)

    @T.prim_func
    def main(
        state: T.Tensor((rows, width, width), "float32"),
        q: T.Tensor((rows, width), "float32"),
        k: T.Tensor((rows, width), "float32"),
        v: T.Tensor((rows, width), "bfloat16"),
        decay: T.Tensor((rows,), "float32"),
        beta: T.Tensor((rows,), "float32"),
        out: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(grid) as core:
            for task in T.serial(core, tasks, grid):
                h = task // parts
                with T.SimtVF(threads=cols):
                    for lane in T.Parallel(cols):
                        col = task % parts * cols + lane
                        if col < width:
                            old = T.alloc_local((1,), "float32")
                            total = T.alloc_local((1,), "float32")
                            old[0] = 0
                            total[0] = 0
                            for j in T.serial(width):
                                old[0] += state[h, j, col] * decay[h] * k[h, j]
                            delta = beta[h] * (T.cast(v[h, col], "float32") - old[0])
                            for j in T.serial(width):
                                value = state[h, j, col] * decay[h] + k[h, j] * delta
                                state[h, j, col] = value
                                total[0] += q[h, j] * value
                            out[h, col] = T.cast(total[0], "bfloat16")

    return tilelang.compile(main, target="ascend", out_idx=[6])


_DELTA_TILES = {
    (1, 2560, 16480): (256, 128),
    (1, 2048, 8240): (256, 128),
    (1, 3072, 12352): (256, 128),
}


def fused_gated_delta_net_decode(
    call, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight
):
    b, heads, d, _ = state.shape
    channels = conv_weight.shape[0]
    keys = (channels - heads * d) // (2 * d)
    geometry = _DELTA_TILES.get((b, x.shape[1], in_weight.shape[0]))
    # A few BF16 projection ties at this width can change the fourth
    # recurrent state beyond its FP32 tolerance. Accumulate before rounding.
    full_width = (b, heads, d, x.shape[1], in_weight.shape[0]) == (1, 48, 128, 2560, 16480)
    if full_width:
        projected = torch.mm(x.float(), in_weight.float().T).bfloat16()
    else:
        projected = _linear(x, in_weight, geometry)
    raw, z, beta, gate = projected.split((channels, heads * d, heads, heads), dim=-1)
    history = torch.cat((conv_state, raw.unsqueeze(-1)), dim=-1)
    mixed = F.silu((history.float() * conv_weight.float()).sum(-1)).bfloat16()
    conv_state.copy_(history[:, :, 1:])
    q, k, v = mixed.split((keys * d, keys * d, heads * d), dim=1)

    def normalized(matrix):
        m = matrix.reshape(b, keys, d).float()
        y = m * torch.rsqrt((m * m).sum(-1, keepdim=True) + 1e-6)
        return y.repeat_interleave(heads // keys, dim=1).reshape(b * heads, d)

    decay = torch.exp(-a_log.exp() * F.softplus(gate.float() + dt_bias))
    if full_width and channels == 10240 and norm_weight.is_contiguous():
        query, key = _unit_vectors(16, 128)(mixed[:, :4096].view(2, 16, 128))
        out = _simd_update(48, 128)(
            state.view(-1, 128, 128),
            query,
            key,
            v.view(48, 128),
            decay.flatten(),
            beta.float().sigmoid().flatten(),
        )
        return _post_gate(call.eps)(out, norm_weight.view(48, 128), z.view(48, 128)).view(1, 6144)
    program = _simd_update(b * heads, d) if full_width else _update(b * heads, d, 64)
    out = program(
        state.view(-1, d, d),
        normalized(q) * d**-0.5,
        normalized(k),
        v.contiguous().view(-1, d),
        decay.flatten(),
        beta.float().sigmoid().flatten(),
    ).float()
    inv = torch.rsqrt(out.square().mean(-1, keepdim=True) + call.eps)
    return (
        (
            out
            * inv
            * norm_weight.float().view(heads, d).repeat(b, 1)
            * z.float().reshape(-1, d).sigmoid()
        )
        .bfloat16()
        .view(b, heads * d)
    )


@lru_cache(maxsize=32)
def _gather(batch, slots, capacity, heads, dim, tile):
    groups = (heads * dim + tile - 1) // tile
    jobs = batch * slots * 4 * groups
    grid = min(64, jobs)

    @T.prim_func
    def main(
        ids: T.Tensor((batch, slots), "int32"),
        pos: T.Tensor((batch,), "int64"),
        keys: T.Tensor((batch, capacity, heads * dim), "bfloat16"),
        values: T.Tensor((batch, capacity, heads * dim), "bfloat16"),
        ks: T.Tensor((batch, slots * 4, heads * dim), "bfloat16"),
        vs: T.Tensor((batch, slots * 4, heads * dim), "bfloat16"),
        mask: T.Tensor((batch, slots * 4), "int32"),
    ):
        with T.Kernel(grid) as bx:
            for job in T.serial(bx, jobs, grid):
                b = job // (slots * 4 * groups)
                row = job // groups % (slots * 4)
                start = job % groups * tile
                with T.SimtVF(threads=128):
                    for i in T.Parallel(tile):
                        token = T.cast(ids[b, row // 4], "int64") * 4 + row % 4
                        valid = token >= 0 and token <= pos[b] and token < capacity
                        if start + i < heads * dim:
                            if valid:
                                ks[b, row, start + i] = keys[b, token, start + i]
                                vs[b, row, start + i] = values[b, token, start + i]
                            else:
                                ks[b, row, start + i] = 0
                                vs[b, row, start + i] = 0
                        if start + i == 0:
                            mask[b, row] = T.cast(valid, "int32")

    return tilelang.compile(main, target="ascend", out_idx=[4, 5, 6])


def indexed_attention_decode(call, q, k, v, gate, blocks, position, k_cache, v_cache):
    b, h, d = q.shape
    kv = k.shape[1]
    slots = blocks.shape[1]
    capacity = k_cache.shape[1]
    index = position.view(b, 1, 1, 1).expand(b, 1, kv, d)
    k_cache.scatter_(1, index, k[:, None])
    v_cache.scatter_(1, index, v[:, None])
    if (b, h, slots, capacity, kv, d) == (1, 24, 513, 4097, 2, 256):
        read = _block_read(b, slots, capacity, kv, d)
    else:
        read = _gather(b, slots, capacity, kv, d, 256)
    keys, values, live = read(blocks, position, k_cache.flatten(2), v_cache.flatten(2))
    qs = q.view(b, kv, h // kv, d).float()
    ks = keys.view(b, slots * 4, kv, d).permute(0, 2, 3, 1)
    scores = (qs @ ks.float()) * d**-0.5
    invalid = live.view(b, 1, 1, -1) == 0
    weights = scores.masked_fill(invalid, -torch.inf).softmax(-1).masked_fill(invalid, 0)
    vals = values.view(b, slots * 4, kv, d).transpose(1, 2)
    attended = (weights @ vals.float()).reshape(b, h, d).bfloat16()
    return attended * gate.float().sigmoid().bfloat16()


@lru_cache(maxsize=8)
def _block_read(b, slots, capacity, heads, dim):
    width = heads * dim

    @T.prim_func
    def main(
        ids: T.Tensor((b, slots), "int32"),
        pos: T.Tensor((b,), "int64"),
        key: T.Tensor((b, capacity, width), "bfloat16"),
        value: T.Tensor((b, capacity, width), "bfloat16"),
        keys: T.Tensor((b, slots * 4, width), "bfloat16"),
        values: T.Tensor((b, slots * 4, width), "bfloat16"),
        mask: T.Tensor((b, slots * 4), "int32"),
    ):
        with T.Kernel(64) as core:
            x = T.alloc_shared((4, width), "bfloat16")
            y = T.alloc_shared((4, width), "bfloat16")
            for job in T.serial(core, b * slots, 64):
                row = job // slots
                slot = job % slots
                first = T.cast(ids[row, slot], "int64") * 4
                count = T.if_then_else(
                    first < 0,
                    T.int64(0),
                    T.max(
                        T.int64(0),
                        T.min(T.int64(4), T.min(pos[row] + 1, T.int64(capacity)) - first),
                    ),
                )
                if count < 4:
                    T.clear(x)
                    T.clear(y)
                if count > 0:
                    T.copy(key[row, first : first + count, :], x[:count, :])
                    T.copy(value[row, first : first + count, :], y[:count, :])
                T.copy(x, keys[row, slot * 4 : slot * 4 + 4, :])
                T.copy(y, values[row, slot * 4 : slot * 4 + 4, :])
                with T.SimtVF(threads=32):
                    for i in T.Parallel(4):
                        mask[row, slot * 4 + i] = T.cast(i < count, "int32")

    return tilelang.compile(main, target="ascend", out_idx=[4, 5, 6])


@lru_cache(maxsize=8)
def _mix_rms(streams, dim, eps):
    dtype = "bfloat16"

    @T.prim_func
    def main(
        x: T.Tensor((1, streams * dim), dtype),
        w: T.Tensor((streams, dim), dtype),
        y: T.Tensor((1, streams * dim), dtype),
    ):
        with T.Kernel(streams) as core:
            row = T.alloc_shared((dim,), dtype)
            weight = T.alloc_shared((dim,), dtype)
            out = T.alloc_shared((dim,), dtype)
            T.copy(x[0, core * dim : (core + 1) * dim], row)
            T.copy(w[core, :], weight)
            with T.SimdVF():
                mask = T.simd.pset(32)
                total = T.simd.alloc_local(1, "float32")
                total[0] = T.simd.vdup(T.float32(0), "float32", mask)
                for i in T.serial(dim // 64):
                    v = T.simd.vcvt(T.simd.vld(row[i * 64], dist="UNPK_B16"), "float32", part=0)
                    total[0] = T.simd.vadd(total[0], T.simd.vmul(v, v, mask), mask)
                mean = T.simd.vmuls(
                    T.simd.vdupv(T.simd.vcadd(total[0], mask), mask), T.float32(1 / dim), mask
                )
                inv = T.simd.vdiv(
                    T.simd.vdup(T.float32(1), "float32"),
                    T.simd.vsqrt(T.simd.vadds(mean, T.float32(eps), mask), mask),
                    mask,
                )
                for i in T.serial(dim // 64):
                    v = T.simd.vcvt(T.simd.vld(row[i * 64], dist="UNPK_B16"), "float32", part=0)
                    f = T.simd.vcvt(T.simd.vld(weight[i * 64], dist="UNPK_B16"), "float32", part=0)
                    z = T.simd.vmul(
                        T.simd.vmul(v, inv, mask), T.simd.vadds(f, T.float32(1), mask), mask
                    )
                    T.simd.vsts(
                        out[i * 64],
                        T.simd.vcvt(z, dtype, round="ROUND_R", sat=False, part=0),
                        mask,
                        dist="PK_B32",
                    )
            T.copy(out, y[0, core * dim : (core + 1) * dim])

    return tilelang.compile(main, target="ascend", out_idx=[2])


def _mix_step(call, residual, norm_weight, joint_weight, up_weight):
    b, s, d = call.batch, call.streams, call.hidden
    norm = _mix_rms(s, d, call.eps)(residual, norm_weight)
    joint = _linear(norm, joint_weight, (16, 128))
    low = F.silu(joint[:, : call.rank].float()).bfloat16()
    logits = _linear(low, up_weight)
    kernel = _four_stream(b, d, 1024, False)
    return kernel(logits.view(b, s, d), norm.view(b, s, d)), joint[:, call.rank :].contiguous()


@lru_cache(maxsize=32)
def _merge_logits(b, s, d, shared, width):
    dtype = "bfloat16"
    tiles = d // width
    assert d % width == 0

    @T.macro
    def rounded(x):
        bits = T.reinterpret(x, "uint32")
        bias = T.uint32(32767) + ((bits >> 16) & T.uint32(1))
        return T.reinterpret((bits + bias) & T.uint32(4294901760), "float32")

    @T.prim_func
    def main(
        branch: T.Tensor((b, d), dtype),
        residual: T.Tensor((b, s * d), dtype),
        logits: T.Tensor((b, s), dtype),
        extra: T.Tensor((b, d), dtype) if shared else None,
        gate: T.Tensor((b, 1), dtype) if shared else None,
        y: T.Tensor((b, s * d), dtype),
    ):
        with T.Kernel(min(b * s * tiles, 64)) as core:
            for task in T.serial(core, b * s * tiles, min(b * s * tiles, 64)):
                row = task // (tiles * s)
                stream = task // tiles % s
                start = task % tiles * width
                with T.SimtVF(threads=128):
                    for j in T.Parallel(width):
                        x = T.cast(branch[row, start + j], "float32")
                        value = T.alloc_var("float32")
                        if shared:
                            alpha = rounded(1.0 / (1.0 + T.exp(-T.cast(gate[row, 0], "float32"))))
                            update = rounded(alpha * T.cast(extra[row, start + j], "float32"))
                            value = rounded(x + update)
                        else:
                            value = x
                        gain = rounded(2.0 / (1.0 + T.exp(-T.cast(logits[row, stream], "float32"))))
                        injected = rounded(value * gain)
                        col = stream * d + start + j
                        y[row, col] = T.cast(
                            T.cast(residual[row, col], "float32") + injected, dtype
                        )

    return tilelang.compile(main, target="ascend", out_idx=[-1])


@lru_cache(maxsize=8)
def _simd_update(rows, width):
    assert width == 128

    @T.prim_func
    def main(
        state: T.Tensor((rows, width, width), "float32"),
        q: T.Tensor((rows, width), "float32"),
        k: T.Tensor((rows, width), "float32"),
        v: T.Tensor((rows, width), "bfloat16"),
        decay: T.Tensor((rows,), "float32"),
        beta: T.Tensor((rows,), "float32"),
        out: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(rows) as h:
            data = T.alloc_shared((128, 128), "float32")
            query = T.alloc_shared((128,), "float32")
            key = T.alloc_shared((128,), "float32")
            val = T.alloc_shared((128,), "bfloat16")
            d = T.alloc_shared((8,), "float32")
            strength = T.alloc_shared((8,), "float32")
            result = T.alloc_shared((128,), "bfloat16")
            T.copy(state[h, :, :], data)
            T.copy(q[h, :], query)
            T.copy(k[h, :], key)
            T.copy(v[h, :], val)
            T.copy(decay[h : h + 1], d[:1])
            T.copy(beta[h : h + 1], strength[:1])
            with T.SimdVF():
                mask = T.simd.pset(32)
                for p in T.unroll(2, explicit=True):
                    rate = T.simd.vld(d[0], dist="BRC_B32")
                    old = T.simd.alloc_local(1, "float32")
                    total = T.simd.alloc_local(1, "float32")
                    old[0] = T.simd.vdup(T.float32(0), "float32", mask)
                    total[0] = T.simd.vdup(T.float32(0), "float32", mask)
                    for j in T.serial(128):
                        prev = T.simd.vmul(T.simd.vld(data[j, p * 64]), rate, mask)
                        old[0] = T.simd.vadd(
                            old[0],
                            T.simd.vmul(prev, T.simd.vld(key[j], dist="BRC_B32"), mask),
                            mask,
                        )
                    value = T.simd.vcvt(T.simd.vld(val[p * 64], dist="UNPK_B16"), "float32", part=0)
                    delta = T.simd.vmul(
                        T.simd.vld(strength[0], dist="BRC_B32"),
                        T.simd.vsub(value, old[0], mask),
                        mask,
                    )
                    for j in T.serial(128):
                        part = T.simd.vmul(T.simd.vld(key[j], dist="BRC_B32"), delta, mask)
                        updated = T.simd.vadd(
                            T.simd.vmul(T.simd.vld(data[j, p * 64]), rate, mask), part, mask
                        )
                        total[0] = T.simd.vadd(
                            total[0],
                            T.simd.vmul(updated, T.simd.vld(query[j], dist="BRC_B32"), mask),
                            mask,
                        )
                        T.simd.vsts(data[j, p * 64], updated, mask)
                    T.simd.vsts(
                        result[p * 64],
                        T.simd.vcvt(total[0], "bfloat16", round="ROUND_R", sat=False, part=0),
                        mask,
                        dist="PK_B32",
                    )
            T.copy(data, state[h, :, :])
            T.copy(result, out[h, :])

    return tilelang.compile(main, target="ascend", out_idx=[6])


@lru_cache(maxsize=4)
def _unit_vectors(heads, width):
    dtype = "bfloat16"

    @T.prim_func
    def main(
        x: T.Tensor((2, heads, width), dtype),
        q: T.Tensor((heads * 3, width), "float32"),
        k: T.Tensor((heads * 3, width), "float32"),
    ):
        with T.Kernel(heads) as h:
            raw = T.alloc_shared((2, 128), dtype)
            out = T.alloc_shared((2, 3, 128), "float32")
            T.copy(x[0, h, :], raw[0, :])
            T.copy(x[1, h, :], raw[1, :])
            with T.SimdVF():
                mask = T.simd.pset(32)
                for i in T.unroll(2, explicit=True):
                    left = T.simd.vcvt(T.simd.vld(raw[i, 0], "UNPK_B16"), "float32", part=0)
                    right = T.simd.vcvt(T.simd.vld(raw[i, 64], "UNPK_B16"), "float32", part=0)
                    sq = T.simd.vadd(
                        T.simd.vmul(left, left, mask), T.simd.vmul(right, right, mask), mask
                    )
                    total = T.simd.vadds(
                        T.simd.vdupv(T.simd.vcadd(sq, mask), mask), T.float32(1e-6), mask
                    )
                    inv = T.simd.vdiv(
                        T.simd.vdup(T.float32(1), "float32"), T.simd.vsqrt(total, mask), mask
                    )
                    for j in T.unroll(3, explicit=True):
                        if i == 0:
                            T.simd.vsts(
                                out[i, j, 0],
                                T.simd.vmuls(
                                    T.simd.vmul(left, inv, mask), T.float32(128**-0.5), mask
                                ),
                                mask,
                            )
                            T.simd.vsts(
                                out[i, j, 64],
                                T.simd.vmuls(
                                    T.simd.vmul(right, inv, mask), T.float32(128**-0.5), mask
                                ),
                                mask,
                            )
                        else:
                            T.simd.vsts(out[i, j, 0], T.simd.vmul(left, inv, mask), mask)
                            T.simd.vsts(out[i, j, 64], T.simd.vmul(right, inv, mask), mask)
            T.copy(out[0, :, :], q[h * 3 : h * 3 + 3, :])
            T.copy(out[1, :, :], k[h * 3 : h * 3 + 3, :])

    return tilelang.compile(main, target="ascend", out_idx=[1, 2])


@lru_cache(maxsize=4)
def _post_gate(eps):
    dtype = "bfloat16"

    @T.prim_func
    def main(
        v: T.Tensor((48, 128), dtype),
        w: T.Tensor((48, 128), dtype),
        z: T.Tensor((48, 128), dtype),
        y: T.Tensor((48, 128), dtype),
    ):
        with T.Kernel(48) as h:
            x = T.alloc_shared((128,), dtype)
            weight = T.alloc_shared((128,), dtype)
            gate = T.alloc_shared((128,), dtype)
            out = T.alloc_shared((128,), dtype)
            T.copy(v[h, :], x)
            T.copy(w[h, :], weight)
            T.copy(z[h, :], gate)
            with T.SimdVF():
                mask = T.simd.pset(32)
                a = T.simd.vcvt(T.simd.vld(x[0], "UNPK_B16"), "float32", part=0)
                b = T.simd.vcvt(T.simd.vld(x[64], "UNPK_B16"), "float32", part=0)
                sq = T.simd.vadd(T.simd.vmul(a, a, mask), T.simd.vmul(b, b, mask), mask)
                mean = T.simd.vmuls(
                    T.simd.vdupv(T.simd.vcadd(sq, mask), mask), T.float32(1 / 128), mask
                )
                one = T.simd.vdup(T.float32(1), "float32")
                inv = T.simd.vdiv(
                    one, T.simd.vsqrt(T.simd.vadds(mean, T.float32(eps), mask), mask), mask
                )
                for j in T.unroll(2, explicit=True):
                    xj = T.simd.vcvt(T.simd.vld(x[j * 64], "UNPK_B16"), "float32", part=0)
                    wj = T.simd.vcvt(T.simd.vld(weight[j * 64], "UNPK_B16"), "float32", part=0)
                    zj = T.simd.vcvt(T.simd.vld(gate[j * 64], "UNPK_B16"), "float32", part=0)
                    sig = T.simd.vdiv(
                        one, T.simd.vadd(one, T.simd.vexp(T.simd.vneg(zj, mask), mask), mask), mask
                    )
                    norm = T.simd.vmul(T.simd.vmul(xj, inv, mask), wj, mask)
                    result = T.simd.vmul(norm, sig, mask)
                    T.simd.vsts(
                        out[j * 64],
                        T.simd.vcvt(result, dtype, round="ROUND_R", sat=False, part=0),
                        mask,
                        dist="PK_B32",
                    )
            T.copy(out, y[h, :])

    return tilelang.compile(main, target="ascend", out_idx=[3])
