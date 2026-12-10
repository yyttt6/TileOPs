"""Ascend sqrt with exact subnormal scaling, in-place UB and L2 streaming."""

import functools
from typing import ClassVar

import torch

from tileops._kernels.elementwise.call_spec import UnaryElementwiseFwdInterface
from tileops._kernels.kernel_base import Kernel

__all__ = ["AscendSqrtKernel"]

try:
    import tilelang
    import tilelang.ascend.language as T
except ImportError:
    T = None


if T is not None:

    @T.macro
    def _sqrt_body(x, y, width: int, dtype: str):
        with T.SimdVF():
            mask = T.simd.pset(32)
            for i in range(width // 64):
                v = (
                    T.simd.vld(x[i * 64])
                    if dtype == "float32"
                    else T.simd.vcvt(T.simd.vld(x[i * 64], dist="UNPK_B16"), "float32", part=0)
                )
                if dtype == "float16":
                    # Every finite nonzero half becomes a normal FP32 value.
                    root = T.simd.vsqrt(v, mask, precision="ftz_true")
                else:
                    # Exact power-of-two scaling (2^24 / 2^-12) lifts all FP32/BF16
                    # subnormals (positive and negative) into normal range before
                    # hardware vsqrt without altering mantissa bits or special values.
                    scaled = T.simd.vmuls(v, 16777216.0, mask)
                    small = T.simd.vcmps(v, 1.0, mask, op="lt")
                    in_val = T.simd.vsel(scaled, v, small)
                    raw_root = T.simd.vsqrt(in_val, mask, precision="ftz_true")
                    unscaled = T.simd.vmuls(raw_root, 0.000244140625, mask)
                    root = T.simd.vsel(unscaled, raw_root, small)
                if dtype == "float32":
                    T.simd.vsts(y[i * 64], root, mask)
                else:
                    T.simd.vsts(y[i * 64], T.simd.vcvt(root, dtype), mask, dist="PK_B32")

    @functools.lru_cache(maxsize=256)
    def _build_sqrt(n, dtype, tile=16384, blocks=64, stages=3):
        if n <= 0 or tile <= 0 or tile % 64 or blocks <= 0 or stages <= 0:
            raise ValueError("Expected positive size/grid and a tile divisible by 64")
        full, tail = divmod(n, tile)
        grid = min(blocks, full) if full else 1
        tail_width = (tail + 255) // 256 * 256

        @T.prim_func
        def main(X: T.Tensor((n,), dtype), Y: T.Tensor((n,), dtype)):
            with T.Kernel(grid) as bx:
                if full:
                    x = T.alloc_shared((tile,), dtype)
                    y = x
                    T.annotate_buffer_versions({x: stages})
                    for step in T.Pipelined((full + grid - 1) // grid, num_stages=stages):
                        block = step * grid + bx
                        if block < full:
                            begin = block * tile
                            T.copy(X[begin : begin + tile], x, l2_cache_ctrl=4)
                            _sqrt_body(x, y, tile, dtype)
                            T.copy(y, Y[begin : begin + tile], l2_cache_ctrl=0)
                if tail:  # noqa: SIM102 - static guard excludes zero-size TIR buffers
                    if bx == 0:
                        xt = T.alloc_shared((tail_width,), dtype)
                        yt = xt
                        T.copy(X[full * tile : n], xt[:tail], l2_cache_ctrl=4)
                        _sqrt_body(xt, yt, tail_width, dtype)
                        T.copy(yt[:tail], Y[full * tile : n], l2_cache_ctrl=0)

        return tilelang.compile(main, target="ascend", out_idx=-1)


class AscendSqrtKernel(Kernel, UnaryElementwiseFwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        return None

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call.n_total, call.dtype)

    def __init__(self, n_total, dtype):
        super().__init__()
        self.n_total = n_total
        self.dtype = dtype
        if T is None:
            raise ImportError("tilelang.ascend is required")
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(f"Unsupported dtype: {dtype}")
        if n_total:
            if dtype.itemsize <= 2:
                tile, stages = 32768, 3
            else:
                tile, stages = 8192, 6
            while (
                tile * stages + ((n_total % tile + 255) // 256 * 256)
            ) * dtype.itemsize > 248 * 1024:
                tile //= 2
            self.compiled = _build_sqrt(
                n_total, str(dtype).removeprefix("torch."), tile, 64, stages
            )
        else:
            self.compiled = None

    def forward(self, input):
        if input.device.type != "npu" or input.dtype != self.dtype or input.numel() != self.n_total:
            raise ValueError("Input must match the NPU kernel dtype and element count")
        if not self.n_total:
            return torch.empty_like(input)
        return self.compiled(input.contiguous().reshape(-1)).reshape(input.shape)


if T is not None:
    from tileops.backend._registry import register_kernel_type

    register_kernel_type("SqrtFwdOp", "ascend", AscendSqrtKernel)
