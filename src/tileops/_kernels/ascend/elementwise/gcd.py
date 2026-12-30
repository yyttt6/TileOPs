"""Broadcasting integer GCD on Ascend.

Specialize once per BroadcastCall. The dense and single-axis kernels can
exploit small operands but always check the range and repair outliers.
Arbitrary broadcasts use the unsigned nearest-remainder kernel.
"""

from math import prod
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.ascend.elementwise import (
    _gcd_int16 as i16,
)
from tileops._kernels.ascend.elementwise import (
    _gcd_int32 as i32,
)
from tileops._kernels.ascend.elementwise import (
    _gcd_int64 as i64,
)
from tileops._kernels.ascend.elementwise._gcd_lut import (
    _compact_data,
    _constants,
    _factor_data,
    _residue_data,
    _word_data,
)
from tileops._kernels.elementwise.call_spec import BinaryElementwiseFwdInterface, BroadcastCall
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


def _offset(i, src, dst):
    if src == dst:
        return i
    offset = 0
    for j, d in enumerate(src):
        if d != 1:
            offset = offset * d + (i // prod(dst[j + 1 :])) % d
    return offset


def _broadcast(ash, bsh, shape, dtype, cores):
    size, na, nb = prod(shape), prod(ash), prod(bsh)
    threads = min(1024, max(32, (size + cores * 32 - 1) // (cores * 32) * 32))
    blocks = min(cores, (size + threads - 1) // threads)
    span = blocks * threads
    wide = dtype == "int64"
    uint = "uint64" if wide else "uint32"
    bits = 64 if wide else 32

    @T.prim_func
    def binary(A: T.Tensor((na,), dtype), B: T.Tensor((nb,), dtype), Y: T.Tensor((size,), dtype)):
        with T.Kernel(blocks) as bx, T.SimtVF(threads=threads):
            t = T.get_thread_binding()
            for it in T.serial((size + span - 1) // span):
                i = it * span + bx * threads + t
                if i < size:
                    u = T.cast(A[_offset(i, ash, shape)], uint)
                    v = T.cast(B[_offset(i, bsh, shape)], uint)
                    su = T.cast(0, uint) - (u >> (bits - 1))
                    sv = T.cast(0, uint) - (v >> (bits - 1))
                    a = (u ^ su) - su
                    b = (v ^ sv) - sv
                    x = T.alloc_local((1,), "uint32")
                    y = T.alloc_local((1,), "uint32")
                    if wide:
                        big = T.alloc_local((1,), "uint64")
                        small = T.alloc_local((1,), "uint64")
                        big[0] = T.max(a, b)
                        small[0] = T.min(a, b)
                        while big[0] > T.uint64(2147483647) and small[0] > T.uint64(1):
                            # The ratio only chooses a multiple. Subtraction and
                            # absolute value remain exact in unsigned 64-bit words.
                            q64 = T.cast(
                                T.cast(big[0], "float32") / T.cast(small[0], "float32") + 0.5,
                                "uint64",
                            )
                            rem = big[0] - q64 * small[0]
                            mag = T.min(rem, T.uint64(0) - rem)
                            prev = small[0]
                            big[0] = T.max(prev, mag)
                            small[0] = T.min(prev, mag)
                        x[0] = T.cast(big[0], "uint32")
                        y[0] = T.cast(small[0], "uint32")
                    else:
                        x[0] = T.max(a, b)
                        y[0] = T.min(a, b)
                    if x[0] <= T.uint32(8388608):
                        fx = T.alloc_local((1,), "float32")
                        fy = T.alloc_local((1,), "float32")
                        fx[0] = T.cast(x[0], "float32")
                        fy[0] = T.cast(y[0], "float32")
                        while fy[0] > 1.0:
                            rest = T.abs(fx[0] - T.round(fx[0] / fy[0]) * fy[0])
                            fx[0] = fy[0]
                            fy[0] = rest
                        small_g = T.cast(T.Select(fy[0] == 0.0, fx[0], fy[0]), uint)
                        if wide:
                            Y[i] = T.cast(T.Select(small[0] == T.uint64(0), big[0], small_g), dtype)
                        else:
                            Y[i] = T.cast(small_g, dtype)
                    else:
                        # Signed nearest remainder with modulo-2^32 products.
                        xf = T.alloc_local((1,), "float32")
                        xf[0] = T.cast(T.cast(x[0], "int32"), "float32")
                        while y[0] + T.uint32(1) > T.uint32(2):
                            yf = T.cast(T.cast(y[0], "int32"), "float32")
                            quotient = T.cast(T.round(xf[0] / yf), "int32")
                            r = x[0] - T.cast(quotient, "uint32") * y[0]
                            x[0] = y[0]
                            xf[0] = yf
                            y[0] = r
                        g = T.Select(
                            y[0] == T.uint32(0), T.min(x[0], T.uint32(0) - x[0]), T.uint32(1)
                        )
                        if wide:
                            Y[i] = T.cast(
                                T.if_then_else(small[0] == T.uint64(0), big[0], T.cast(g, uint)),
                                dtype,
                            )
                        else:
                            Y[i] = T.cast(g, dtype)

    return tilelang.compile(binary, target="ascend", out_idx=-1)


class AscendGcdKernel(Kernel, BinaryElementwiseFwdInterface):
    """Compute elementwise gcd with the result in the input integer dtype."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    def __init__(self, call: BroadcastCall):
        super().__init__(device_index=call.device.index)
        self.shape = tuple(torch.broadcast_shapes(call.a_shape, call.b_shape))
        if 0 in self.shape:
            return
        ash, bsh = [
            (1,) * (len(self.shape) - len(s)) + tuple(s) for s in (call.a_shape, call.b_shape)
        ]
        self.swap = ash != self.shape and bsh == self.shape
        if self.swap:
            ash, bsh = bsh, ash
        cores = int(torch.npu.get_device_properties(call.device.index).vector_core_num)
        dtype = str(call.dtype).removeprefix("torch.")
        self.input_shape = (-1,)
        self.scalar_lut = None
        self.compiled, self.tables = self._select(ash, bsh, self.shape, dtype, cores, call.device)

    def _select(self, ash, bsh, shape, dtype, cores, device):
        """Return the kernel and its immutable arguments for these operand shapes."""
        n = prod(ash)
        if ash == bsh:
            if dtype == "int16" and n >= 2**18:
                if n < 2**21:
                    return i16._small16(n, cores), (
                        _constants(device, cores),
                        _compact_data(device, cores),
                    )
                return i16._packed(n, cores), (_constants(device, cores, split=True),)
            if dtype == "int32" and n >= 2**19:
                if n < 2**21:
                    return i32._small32(n, cores), (_compact_data(device, cores),)
                if 2**22 <= n < 2**23:
                    return i32._medium(n, cores), (_constants(device, cores),)
                large = n >= 2**24
                return i32._large_dispatch(n, cores), (
                    *_word_data(device, cores, transform=large, direct=not large),
                    _constants(device, cores),
                )
            if dtype == "int64" and n >= 2**19:
                return i64._stream(n, dtype, cores), (
                    _residue_data(device, cores, 384, 192, "uint8"),
                )
        elif ash == shape and sum(d > 1 for d in bsh) <= 1 and n >= 2**18:
            axis = prod(bsh)
            inner = prod(shape[bsh.index(axis) + 1 :]) if axis > 1 else 1
            if dtype == "int64":
                if axis <= 2048 and n >= 2**21:
                    return i64._factored(n, axis, inner, dtype, cores), _factor_data(device, cores)
                if axis <= 5120:
                    return i64._axis(n, axis, inner, dtype, cores), (
                        _residue_data(device, cores, 320, 160, "uint8"),
                    )
            if dtype == "int32":
                if axis <= 8192 and n >= 2**21:
                    return i32._axisword(n, axis, inner, cores), _word_data(device, cores)
                if inner == 1 and axis <= 9216:
                    if 4096 <= axis <= 8704 and n % axis == 0:
                        return i32._midwrap(n, axis, inner, dtype, cores), (
                            _residue_data(device, cores, 104, 1024, "uint8"),
                        )
                    return i32._midaxis(n, axis, inner, dtype, cores), (
                        _residue_data(device, cores, 128, 64, "int32"),
                    )
            if dtype == "int16":
                if axis == 1 and n >= 2**22:
                    self.scalar_lut = i16._scalar_lut(cores)
                    return i16._scalar16(n, cores), ()
                if inner == 1 and 1 < axis <= 8192:
                    return i16._cycle(n, axis, cores), (_constants(device, cores),)
                period = axis * inner
                if axis <= 1024 and period <= 32768:
                    # Keep periods together if padding costs at most 1/16.
                    padded = (period + 5119) // 5120 * 5120
                    pad = (
                        axis > 1
                        and period >= 10240
                        and n % period == 0
                        and padded * 15 <= 16 * period
                    )
                    build = i16._padded_repeat if pad else i16._period
                    return build(n, axis, inner, dtype, cores), (
                        _residue_data(device, cores, 256, 128, "int16"),
                    )
                if axis <= 6144 and 128 <= inner <= 4096 and n == period:
                    self.input_shape = (axis, inner)
                    return i16._rows(n, axis, inner, cores), (_constants(device, cores),)
        return _broadcast(ash, bsh, shape, dtype, cores), ()

    def forward(self, input: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        if 0 in self.shape:
            return input.new_empty(self.shape)
        if self.swap:
            input, other = other, input
        x = input.view(self.input_shape)
        y = other.view(-1)
        if self.scalar_lut is not None:
            # This table depends on the actual divisor and must be rebuilt on each call.
            y = self.scalar_lut(y)
        return self.compiled(x, y, *self.tables).view(self.shape)


register_kernel_type("GcdFwdOp", "ascend", AscendGcdKernel)
