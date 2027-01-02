"""Cube block products with separate row and weight scale grids on Ascend."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S


@lru_cache(maxsize=48)
def _product(rows, experts, n, k, routes, gate, bm, cores):
    # A route reads its own input on the down path and its token's on the gate path.
    indexed = routes > 0
    segments = rows if indexed else experts
    input_rows = rows // routes if indexed and gate else rows
    nt = n // 256
    kt = k // 128
    pitch = (kt + 7) // 8 * 8
    fp8 = "float8_e4m3fn"
    output_dtype = "bfloat16" if gate else "float32"

    @T.macro
    def accumulate(tile, total, sa, sb, step, active):
        with T.SimdVF():
            mask = S.pset(32)
            factor = S.vld(sb[step], "BRC_B32")
            for r in T.serial(active):
                scale = S.vmul(factor, S.vld(sa[r, step], "BRC_B32"), mask)
                for half in T.unroll(2):
                    value = S.vmul(S.vld(tile[r, half * 64]), scale, mask)
                    if step == 0:
                        S.vsts(total[r, half * 64], value, mask)
                    else:
                        prior = S.vld(total[r, half * 64])
                        S.vsts(total[r, half * 64], S.vadd(prior, value, mask), mask)

    @T.prim_func
    def main(
        x: T.Tensor((input_rows, k), fp8),
        x_scale: T.Tensor((input_rows, kt), "float32"),
        weight: T.Tensor((experts, n, k), fp8),
        weight_scale: T.Tensor((experts, n // 128, kt), "float32"),
        metadata: T.Tensor((segments,) if indexed else (2, segments), "int32"),
        output: T.Tensor((rows, n), output_dtype),
    ):
        with T.MixedKernel(cores, sids=2) as (bx, sid):
            a = T.alloc_l1((bm, 128), fp8)
            b = T.alloc_l1((256, 128), fp8)
            partial = T.alloc_l0c((bm, 256), "float32")
            tile = T.alloc_shared((bm, 128), "float32")
            total = T.alloc_shared((bm, 128), "float32")
            result = T.alloc_shared((bm, 128), output_dtype)
            sa = T.alloc_shared((bm, pitch), "float32")
            sb = T.alloc_shared((pitch,), "float32")
            T.annotate_buffer_versions({a: 2, b: 2, partial: 2, tile: 2})
            job = T.alloc_var("int32", init=bx)
            for segment in T.serial(segments):
                expert = metadata[segment] if indexed else segment
                start = segment if indexed else T.min(rows, T.max(0, metadata[0, segment]))
                end = segment + 1 if indexed else T.min(rows, T.max(start, metadata[1, segment]))
                count = T.ceildiv(end - start, bm) * nt
                while job < count:
                    row = start + job // nt * bm
                    src = row // routes if indexed and gate else row
                    live = T.min(bm, end - row)
                    col = job % nt * 256
                    dest = col + sid * 128
                    T.assume(live >= 1 and live <= bm)
                    T.assume(expert >= 0 and expert < experts)
                    T.copy(x_scale[src : src + live, :], sa[:live, :kt])
                    T.copy(weight_scale[expert, job % nt * 2 + sid, :], sb[:kt])
                    for step in T.Pipelined(kt, num_stages=2, annotations={"enable_offset": True}):
                        lo = step * 128
                        with T.Stage(0), T.Task():
                            T.copy(x[src : src + live, lo : lo + 128], a[:live, :])
                            T.copy(weight[expert, col : col + 256, lo : lo + 128], b)
                        with T.Stage(1), T.Task():
                            T.gemm(a, b, partial, transpose_B=True, clear_accum=True)
                        with T.Stage(2):
                            T.dual_copy(partial, tile)
                            accumulate(tile, total, sa, sb, step, live)
                    if gate:
                        with T.SimdVF():
                            mask = S.pset(32)
                            for i in T.serial(live):
                                for j in T.unroll(2):
                                    value = S.vcvt(S.vld(total[i, j * 64]), "bfloat16")
                                    S.vsts(result[i, j * 64], value, mask, "PK_B32")
                        T.copy(result[:live, :], output[row : row + live, dest : dest + 128])
                    else:
                        T.copy(total[:live, :], output[row : row + live, dest : dest + 128])
                    job = job + cores
                job = job - count

    return tilelang.compile(main, target="ascend", out_idx=[5])


def _schedule(rows, experts, indexed):
    return (16 if indexed or rows <= 16 * experts else 64), 32


def indexed(x, x_scale, weight, weight_scale, ids, down):
    tokens, routes = ids.shape
    experts, n, k = weight.shape
    rows = tokens * routes
    bm, cores = _schedule(rows, experts, True)
    product = _product(rows, experts, n, k, routes, not down, bm, cores)
    return product(
        x.view(-1, k), x_scale.view(-1, k // 128), weight, weight_scale, ids.flatten()
    ).view(tokens, routes, n)


def grouped(a, a_scale, b, b_scale, metadata, call):
    rows = a.shape[0]
    experts, n, k = b.shape
    if call.per_row:
        # Aligned layouts can have holes before the next expert and empty experts.
        ids = torch.arange(experts, dtype=torch.int32, device=a.device)
        valid = metadata[:, None] == ids[None, :]
        counts = valid.sum(0, dtype=torch.int32)
        starts = valid.to(torch.int32).argmax(0).int()
        ends = starts + counts
    else:
        ends = metadata
        previous = torch.cat((metadata.new_zeros(1), metadata[:-1]))
        align = call.alignment
        starts = ((previous + align - 1) // align) * align
    bm, cores = _schedule(rows, experts, False)
    program = _product(rows, experts, n, k, 0, True, bm, cores)
    return program(a, a_scale, b, b_scale, torch.stack((starts, ends)))


def activate(dots, limit, eps):
    gate, up = dots.float().chunk(2, dim=-1)
    if limit > 0:
        gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
    hidden = (torch.nn.functional.silu(gate) * up).bfloat16()
    groups = hidden.float().unflatten(-1, (-1, 128))
    scales = groups.abs().amax(-1).clamp_min(eps) / 448.0
    codes = (groups / scales.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return codes.flatten(-2), scales
