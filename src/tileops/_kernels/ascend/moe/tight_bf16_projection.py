"""Persistent BF16 expert projections for the measured Qwen3-235B layouts.

Adapted from dangyw18's staged-tight grouped GEMM (TileOPs PR #141).
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch


@functools.lru_cache(maxsize=16)
def projection(rows: int, gated: bool, device_index: int):
    experts, cores = 128, 32
    cols, depth = (1536, 4096) if gated else (4096, 1536)
    weights_n = 2 * cols if gated else cols
    if rows == 4096:
        bm, bn, bk, stages = 32, (256 if gated else 512), 128, 3
    elif rows == 32768:
        bm, bn, bk, stages = 256, (64 if gated else 128), 256, 2
    else:
        raise ValueError("unsupported packed row count")
    split_columns = bn >= 128
    vm, vn = (bm, bn // 2) if split_columns else (bm // 2, bn)
    col_tiles = cols // bn
    iterations = ((rows // bm + experts) * col_tiles + cores - 1) // cores

    @T.prim_func
    def main(
        A: T.Tensor((rows, depth), "bfloat16"),
        B: T.Tensor((experts, weights_n, depth), "bfloat16"),
        ends: T.Tensor((experts,), "int32"),
        C: T.Tensor((rows, cols), "bfloat16"),
    ):
        with T.MixedKernel(cores, sids=2) as (core, sid):
            lhs = T.alloc_l1((bm, bk), "bfloat16")
            weight = T.alloc_l1((bn, bk), "bfloat16")
            acc = T.alloc_l0c((bm, bn), "float32")
            values = T.alloc_shared((vm, vn), "float32")
            output = T.alloc_shared((vm, vn), "bfloat16")
            T.annotate_buffer_versions({lhs: stages, weight: stages})
            if gated:
                up_weight = T.alloc_l1((bn, bk), "bfloat16")
                up_acc = T.alloc_l0c((bm, bn), "float32")
                up_values = T.alloc_shared((vm, vn), "float32")
                T.annotate_buffer_versions({up_weight: stages})
            for it in T.serial(iterations):
                tile = it * cores + core
                expert = T.alloc_var("int32", init=0)
                tiles_before = T.alloc_var("int32", init=0)
                begin = T.alloc_var("int32", init=0)
                end = T.alloc_var("int32", init=0)
                row_tiles = T.alloc_var("int32", init=0)
                while expert < experts:
                    end = ends[expert]
                    row_tiles = T.ceildiv(T.max(end - begin, 0), bm)
                    if tile < (tiles_before + row_tiles) * col_tiles:
                        T.loop_break()
                    tiles_before += row_tiles
                    begin = end
                    expert += 1
                if expert < experts:
                    relative = tile - tiles_before * col_tiles
                    row = begin + relative % row_tiles * bm
                    col = relative // row_tiles * bn
                    live = T.min(end - row, bm)
                    for kt in T.Pipelined(
                        depth // bk, num_stages=stages, annotations={"enable_offset": True}
                    ):
                        k = kt * bk
                        with T.Stage(0), T.Task():
                            T.copy(A[row : row + live, k : k + bk], lhs[:live, :])
                            T.copy(B[expert, col : col + bn, k : k + bk], weight)
                            if gated:
                                T.copy(
                                    B[expert, cols + col : cols + col + bn, k : k + bk], up_weight
                                )
                        with T.Stage(1), T.Task():
                            T.gemm(lhs, weight, acc, transpose_B=True, clear_accum=kt == 0)
                            if gated:
                                T.gemm(
                                    lhs, up_weight, up_acc, transpose_B=True, clear_accum=kt == 0
                                )
                    T.dual_copy(acc, values)
                    if gated:
                        T.dual_copy(up_acc, up_values)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for vec in T.serial(vm * vn // 64):
                            i, j = vec * 64 // vn, vec * 64 % vn
                            value = T.simd.vld(values[i, j])
                            if gated:
                                one = T.simd.vdup(1.0, "float32", mask)
                                denom = T.simd.vadds(
                                    T.simd.vexp(T.simd.vneg(value, mask), mask), 1.0, mask
                                )
                                activated = T.simd.vmul(value, T.simd.vdiv(one, denom, mask), mask)
                                value = T.simd.vmul(activated, T.simd.vld(up_values[i, j]), mask)
                            T.simd.vsts(
                                output[i, j], T.simd.vcvt(value, "bfloat16"), mask, dist="PK_B32"
                            )
                    row_offset = 0 if split_columns else sid * vm
                    col_offset = sid * vn if split_columns else 0
                    count = T.max(T.min(live - row_offset, vm), 0)
                    T.copy(
                        output[:count, :],
                        C[
                            row + row_offset : row + row_offset + count,
                            col + col_offset : col + col_offset + vn,
                        ],
                    )

    with torch.npu.device(device_index):
        return tilelang.compile(main, target="ascend", out_idx=[])
