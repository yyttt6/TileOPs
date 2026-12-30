"""Hy4 BF16 sparse MLA prefill kernel on Ascend."""

from tileops._kernels.ascend.attention.hy4_mla.kernel import hy4_sparse_attention
from tileops._kernels.ascend.attention.hy4_mla.prefill import compile_prefill

__all__ = ["compile_prefill", "hy4_sparse_attention"]
