"""BF16 Qwen projections with FP32 accumulators for bias and the LM head."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


@lru_cache(maxsize=128)
def _compile(m, n, k, fp32):
    block_m = min(128, ((m + 15) // 16) * 16)
    block_n = block_k = 128
    n_tiles = (n + block_n - 1) // block_n
    out_tiles = ((m + block_m - 1) // block_m) * n_tiles
    k_tiles = k // block_k
    grid = min(32, out_tiles)
    out_dtype = "float32" if fp32 else "bfloat16"

    @T.prim_func
    def main(
        A: T.Tensor((m, k), "bfloat16"),
        B: T.Tensor((n, k), "bfloat16"),
        D: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(grid) as bx:
            a_l1 = T.alloc_l1((block_m, block_k), "bfloat16")
            b_l1 = T.alloc_l1((block_n, block_k), "bfloat16")
            acc = T.alloc_l0c((block_m, block_n), "float32")
            T.annotate_buffer_versions({a_l1: 3, b_l1: 3})
            for tile_idx in T.Persistent([out_tiles], grid, bx):
                mi = (tile_idx // n_tiles) * block_m
                ni = (tile_idx % n_tiles) * block_n
                am = T.min(block_m, m - mi)
                an = T.min(block_n, n - ni)
                for ki in T.Pipelined(k_tiles, num_stages=3):
                    start = ki * block_k
                    T.copy(A[mi : mi + am, start : start + block_k], a_l1[0:am, 0:block_k])
                    T.copy(B[ni : ni + an, start : start + block_k], b_l1[0:an, 0:block_k])
                    T.gemm(
                        a_l1,
                        b_l1,
                        acc,
                        transpose_B=True,
                        clear_accum=ki == 0,
                        unit_flag_ctrl=T.Select(ki == k_tiles - 1, 3, 2),
                    )
                T.copy(acc[0:am, 0:an], D[mi : mi + am, ni : ni + an], unit_flag_ctrl=3)

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


def linear(x, weight, *, fp32=False):
    """Use FP32 output for logits and for adding a bias before BF16 rounding."""
    m, k = x.shape
    n, width = weight.shape
    if k != width or k % 128 or n % 16:
        raise ValueError("Expected matching K divisible by 128 and N divisible by 16")
    if x.device.type != "npu" or x.device != weight.device:
        raise ValueError("Both operands must reside on the same NPU")
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x, weight)):
        raise ValueError("Expected contiguous BF16 operands")
    return _compile(m, n, k, fp32)(x, weight)
