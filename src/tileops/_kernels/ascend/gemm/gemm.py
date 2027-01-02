"""Dispatch the Ascend 950 16-bit GEMM schedules to ``GEMMFwdOp``."""

import functools
from typing import Optional

import torch
from tilelang.carver.arch.driver import get_num_cube_cores

import tileops.backend._registry
from tileops._kernels.ascend.gemm.persistent import SCHEDULES, compile_schedule
from tileops._kernels.gemm import GEMMCall, GEMMFwdInterface
from tileops._kernels.kernel_base import Kernel

__all__ = ["AscendGEMMKernel"]


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).split(".")[-1]


@functools.lru_cache(maxsize=32)
def _make_gemm_kernel(m: int, n: int, k: int, dtype: str, device_index: int):
    """Compile the schedule serving ``(m, n, k)`` and ``dtype`` once per call shape."""
    name = torch.npu.get_device_name(device_index)
    if "Ascend950" not in name:
        raise RuntimeError(f"These GEMM schedules require Ascend 950, got {name}")
    # Keep the original schedules on boards other than the measured 36-Cube part.
    cube_cores = get_num_cube_cores(device_id=device_index or 0)
    if cube_cores < 32:
        raise RuntimeError(f"These GEMM schedules require at least 32 Cube cores, got {cube_cores}")
    return compile_schedule(m, n, k, dtype, cube_cores=cube_cores)


class AscendGEMMKernel(Kernel, GEMMFwdInterface):
    """Shape-specialized 16-bit GEMM schedules for the Ascend 950 matrix unit.

    Each schedule serves exactly one manifest case, named by ``(M, N, K)``, dtype
    and layout in :mod:`tileops._kernels.ascend.gemm.persistent`. All but
    ``square-1k`` store ``b`` as ``(N, K)``; ``square-1k`` stores it as ``(K, N)``.
    The contraction accumulates in float32 and writes the result in the operand
    dtype.
    """

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: GEMMCall) -> Optional[str]:
        if call.dtype not in (torch.bfloat16, torch.float16):
            return "requires float16 or bfloat16 operands"
        if min(call.m, call.n, call.k) <= 0:
            return "requires positive matrix dimensions"
        return super().refusal(call)

    def __init__(self, call: GEMMCall):
        device_index = call.device.index
        super().__init__(device_index=device_index)
        self.call = call
        schedule = SCHEDULES.get((call.m, call.n, call.k, _dtype_name(call.dtype)))
        self._compiled_fn = None
        if (
            not call.trans_a
            and schedule is not None
            and call.trans_b == schedule[1]
            and not call.has_bias
            and call.activation is None
            and call.out_dtype is None
        ):
            self._compiled_fn = _make_gemm_kernel(
                call.m, call.n, call.k, _dtype_name(call.dtype), device_index
            )

    def forward(self, a: torch.Tensor, b: torch.Tensor, bias=None) -> torch.Tensor:
        if self._compiled_fn is not None:
            return self._compiled_fn(a, b)
        return _project(self.call, a, b, bias)


_PROJECT_TILES = {
    (1, 4608, 3584, "bfloat16", False, True, True, None, None): (16, 256, 128),
    (1, 5120, 17408, "bfloat16", False, True, False, None, None): (16, 256, 128),
    (1, 8192, 128, "bfloat16", False, True, False, None, None): (16, 256, 128),
    (12288, 512, 4096, "bfloat16", False, True, False, None, "float32"): (128, 256, 64),
    (2112, 7168, 4096, "bfloat16", True, False, False, None, None): (128, 256, 64),
    (24576, 1536, 4096, "bfloat16", True, False, False, None, None): (128, 256, 64),
    (4, 34816, 5120, "bfloat16", False, True, False, None, None): (16, 256, 128),
    (4096, 7168, 4096, "bfloat16", True, False, False, None, None): (128, 256, 64),
    (6144, 1024, 4096, "bfloat16", False, True, False, None, "float32"): (128, 256, 64),
    (64, 129280, 4096, "bfloat16", False, True, False, None, "float32"): (64, 256, 128),
    (64, 256, 4096, "bfloat16", False, True, False, None, "float32"): (128, 64, 128),
    (64, 288, 4096, "bfloat16", False, True, False, None, "float32"): (128, 64, 128),
    (64, 4608, 3584, "bfloat16", False, True, True, None, None): (64, 256, 128),
    (8192, 1024, 4096, "bfloat16", False, True, False, None, "float32"): (128, 256, 64),
    (8192, 512, 4096, "bfloat16", False, True, False, None, "float32"): (128, 256, 64),
}


def _geometry(
    m, n, k, dtype=None, trans_a=False, trans_b=False, bias=False, activation=None, out_dtype=None
):
    key = m, n, k, dtype, trans_a, trans_b, bias, activation, out_dtype
    return _PROJECT_TILES.get(key, ((16 if m <= 16 else 64 if m <= 64 else 128), 128, 128))


_BF16_PIPELINES = {
    (4096, 7168, 4096, True, False, False, None): ("stream", (256, 256, 128, 4, 1, "stream_store")),
    (24576, 1536, 4096, True, False, False, None): (
        "stream",
        (256, 256, 128, 4, 1, "stream_store"),
    ),
    (4096, 4608, 3584, False, True, True, None): ("stream", (256, 256, 128, 3, 1, "stream_store")),
    (512, 34816, 5120, False, True, False, None): ("stream", (256, 256, 128, 4, 2, "stream_store")),
    (4096, 4096, 4096, True, True, False, None): ("stream", (256, 256, 128, 4, 1, "stream_store")),
    (2112, 7168, 4096, True, False, False, None): ("stream", (192, 224, 128, 4, 1)),
    (512, 34816, 5120, False, True, False, "silu_and_mul"): ("stream", (256, 256, 128, 4, 2)),
    (4, 34816, 5120, False, True, False, None): ("column", (16, 272, 128, 4, 13)),
    (128, 34816, 5120, False, True, False, None): ("column", (128, 272, 256, 2, 1)),
    (1, 34816, 5120, False, True, False, "silu_and_mul"): ("column", (16, 272, 256, 3, 1)),
    (4096, 34816, 5120, False, True, False, "silu_and_mul"): ("swizzled", (256, 256, 256, 2)),
    (1, 4608, 3584, False, True, True, None): ("bias", (16, 256, 4)),
    (64, 4608, 3584, False, True, True, None): ("bias", (64, 256, 4)),
    (1, 8192, 128, False, True, False, None): ("direct", (16, 256, 128, 4)),
    (1, 5120, 17408, False, True, False, None): ("direct", (16, 160, 256, 4)),
}


def _project(call, a, b, bias):
    from tileops._kernels.ascend.gemm.dense_product import contract

    key = (call.m, call.n, call.k, call.trans_a, call.trans_b, call.has_bias, call.activation)
    if (
        call.dtype == torch.bfloat16
        and call.out_dtype is None
        and a.is_contiguous()
        and b.is_contiguous()
        and (
            bias is None
            or (bias.is_contiguous() and bias.dtype == call.dtype and bias.shape == (call.n,))
        )
        and key in _BF16_PIPELINES
    ):
        from tileops._kernels.ascend.gemm import projection_tiles

        family, tiles = _BF16_PIPELINES[key]
        result = projection_tiles.project(call, a, b, bias, family, tiles)
        if call.activation is None:
            return result
        from tileops._kernels.ascend.elementwise.silu_and_mul import _scaled

        return _scaled(call.m, call.n // 2, "bfloat16", 0.0, False, 1024)(result)
    lhs = a.T.contiguous() if call.trans_a else a
    rhs = b if call.trans_b else b.T.contiguous()
    bm, bn, bk = _geometry(
        call.m,
        call.n,
        call.k,
        _dtype_name(call.dtype),
        call.trans_a,
        call.trans_b,
        call.has_bias,
        call.activation,
        None if call.out_dtype is None else str(call.out_dtype).removeprefix("torch."),
    )
    padding = (-call.k) % bk
    if padding:
        lhs = torch.nn.functional.pad(lhs, (0, padding))
        rhs = torch.nn.functional.pad(rhs, (0, padding))
    program = contract(1, call.m, call.n, call.k + padding, bm, bn, bk, _dtype_name(call.dtype))
    result = program(lhs.unsqueeze(0), rhs.unsqueeze(0))[0]
    if bias is not None:
        result = result + bias.float()
    result = result.to(call.out_dtype or call.dtype)
    if call.activation is None:
        return result
    gate, up = result.float().chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up).to(result.dtype)


tileops.backend._registry.register_kernel_type("GEMMFwdOp", "ascend", AscendGEMMKernel)
