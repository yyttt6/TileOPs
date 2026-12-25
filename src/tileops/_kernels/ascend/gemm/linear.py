"""BF16 NT projections for variable-length prefill and decode on Ascend 950."""

from functools import lru_cache

import tilelang
import torch

from tileops._kernels.ascend.gemm.persistent.l1_direct_tail import build


@lru_cache(maxsize=128)
def _compile(m: int, n: int, k: int, fp32: bool):
    # Keep the public GEMMFwdOp schedule table restricted to benchmarked shapes.
    block_m = min(128, ((m + 15) // 16) * 16)
    kernel = build(
        m,
        n,
        k,
        trans_b=True,
        dtype="bfloat16",
        block_m=block_m,
        block_n=128,
        block_k=128,
        stages=3,
        blocks=32,
        output_fp32=fp32,
    )
    return tilelang.compile(
        kernel, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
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
