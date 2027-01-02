"""Weight-only GEMM comparisons with the same preprocessing as the GEMM benchmarks."""

from benchmarks.api import Implementation
from workloads.gemm import dequantize_row_major_w4a16_weight


def w4a16_baselines(op_name, case):
    """Pre-dequantize once alongside TileOPs' one-time weight repack."""
    if op_name != "GEMMW4A16FwdOp":
        return {}
    activation, packed, scale, zero = case.inputs
    weight = dequantize_row_major_w4a16_weight(packed, scale, zero).to(activation.dtype)

    def matmul(x, *_):
        return x @ weight.T

    return {"torch-dequantized-matmul": Implementation(matmul)}
