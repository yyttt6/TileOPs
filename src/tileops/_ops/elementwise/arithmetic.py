"""Binary arithmetic elementwise ops with broadcasting."""

from typing import ClassVar, Mapping, Optional

import torch

from tileops._kernels.elementwise import (
    AddFwdKernel,
    DivFwdKernel,
    DivTruncFwdKernel,
    FloorDivideFwdKernel,
    MaximumFwdKernel,
    MinimumFwdKernel,
    MulFwdKernel,
    PowFwdKernel,
    RemainderFwdKernel,
    SubFwdKernel,
)
from tileops._kernels.elementwise.call_spec import (
    AlphaScaledBinaryFwdInterface,
    AlphaScaledCall,
    DivCall,
)
from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.elementwise._base import ELEMENTWISE, BinaryOp
from tileops.backend import Target


class _AlphaScaledBinaryOp(BinaryOp):
    """Shared base for ops that take a scalar ``alpha`` multiplier on ``other``.

    PyTorch ``torch.add(input, other, alpha=1)`` and ``torch.sub(input,
    other, alpha=1)`` scale ``other`` by ``alpha`` before the binary op.
    ``alpha`` is baked into the kernel — one specialization per
    ``(alpha, element type, broadcast)`` — so non-default alpha runs through the
    same fast kernel as the default.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        ELEMENTWISE: AlphaScaledBinaryFwdInterface
    }

    def __init__(
        self,
        *,
        alpha: int | float = 1,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from the first call.

        Args:
            alpha: Multiplier on ``other`` (default 1).
            target: Backend target to serve this op, or ``None`` to decide from the input device.
        """
        self.alpha = alpha
        super().__init__(target=target)

    def _call_spec(self, input: torch.Tensor, other: torch.Tensor) -> AlphaScaledCall:
        return AlphaScaledCall(
            device=input.device,
            a_shape=tuple(input.shape),
            b_shape=tuple(other.shape),
            dtype=input.dtype,
            alpha=self.alpha,
        )


class AddFwdOp(_AlphaScaledBinaryOp):
    """Element-wise addition with broadcast: y = input + alpha * other.

    Conforms to ``torch.add(input, other, *, alpha=1)``. ``alpha`` is baked
    into the kernel, so non-default ``alpha`` runs through the same fast
    kernel as the default.
    """

    kernel_types = {"add": AddFwdKernel}


class SubFwdOp(_AlphaScaledBinaryOp):
    """Element-wise subtraction with broadcast: y = input - alpha * other.

    Conforms to ``torch.sub(input, other, *, alpha=1)``. ``alpha`` is baked
    into the kernel, so non-default ``alpha`` runs through the same fast
    kernel as the default.
    """

    kernel_types = {"sub": SubFwdKernel}


class MulFwdOp(BinaryOp):
    """Element-wise multiplication with broadcast: y = input * other."""

    kernel_types = {"mul": MulFwdKernel}


class DivFwdOp(BinaryOp):
    """Element-wise division with broadcast: y = input / other.

    Conforms to ``torch.div(input, other, *, rounding_mode=None)``.
    ``rounding_mode`` accepts ``None`` (true division), ``"trunc"``
    (truncation toward zero), or ``"floor"`` (floor division); each
    value selects a dedicated kernel through the call spec.
    """

    kernel_types = {
        "div": DivFwdKernel,
        "div_trunc": DivTruncFwdKernel,
        "floor_divide": FloorDivideFwdKernel,
    }

    def __init__(
        self,
        *,
        rounding_mode: Optional[str] = None,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from the first call.

        Args:
            rounding_mode: ``None``, ``"trunc"`` or ``"floor"``.
            target: Backend target to serve this op, or ``None`` to decide from the input device.
        """
        self.rounding_mode = rounding_mode
        super().__init__(target=target)

    def _call_spec(self, input: torch.Tensor, other: torch.Tensor) -> DivCall:
        return DivCall(
            device=input.device,
            a_shape=tuple(input.shape),
            b_shape=tuple(other.shape),
            dtype=input.dtype,
            rounding_mode=self.rounding_mode,
        )


class GcdFwdOp(BinaryOp):
    """Greatest common divisor of two broadcastable signed integer tensors.

    Both operands have the same dtype (int16, int32 or int64). The result of
    gcd(0, 0) is zero. A magnitude one above the signed maximum is represented
    by the minimum value of the input dtype.
    """


class RemainderFwdOp(BinaryOp):
    """Element-wise remainder with broadcast: y = a % b."""

    kernel_types = {"remainder": RemainderFwdKernel}


class PowFwdOp(BinaryOp):
    """Element-wise power with broadcast: y = input ** exponent.

    Conforms to ``torch.pow(input, exponent)``: the second operand carries
    the manifest-declared name ``exponent`` rather than the generic
    ``other`` so the L1 signature check matches the manifest.

    Accuracy differs from ``torch.pow``: the power is computed as
    ``exp2(exponent * log2|input|)``, whose error scales with
    ``|exponent * log2(input)|`` rather than staying flat. Measured against a
    float64 reference, in units of a float32 ulp:

    | ``input`` | ``exponent`` | here | ``torch.pow`` |
    | --- | --- | --- | --- |
    | 0.9 to 1.1 | -1 to 1 | 1.2 | 0.5 |
    | 0.5 to 2 | -2 to 2 | 1.8 | 0.6 |
    | 0.25 to 4 | -3 to 3 | 3.4 | 0.6 |
    | 0.01 to 100 | -3 to 3 | 10.6 | 0.6 |
    | 1e-6 to 1e6 | -2 to 2 | 22.5 | 0.6 |

    The bound is the table above, not a constant. Callers raising a base far
    from one to a large exponent, or comparing results for equality, need to
    account for it.
    """

    kernel_types = {"pow": PowFwdKernel}

    def forward(self, input: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
        """Run the op on ``input`` and ``exponent``.

        Args:
            input: Base.
            exponent: Exponent, broadcastable with ``input``.

        Returns:
            A new tensor of the broadcast shape of ``input`` and ``exponent``.
        """
        return super().forward(input, exponent)


class FloorDivideFwdOp(BinaryOp):
    """Element-wise floor division with broadcast: y = a // b, as ``torch.floor_divide``."""

    kernel_types = {"floor_divide": FloorDivideFwdKernel}

    def _call_spec(self, input: torch.Tensor, other: torch.Tensor) -> DivCall:
        # The floor_divide implementation is shared with DivFwdOp and reads rounding_mode.
        return DivCall(
            device=input.device,
            a_shape=tuple(input.shape),
            b_shape=tuple(other.shape),
            dtype=input.dtype,
            rounding_mode="floor",
        )


class MaximumFwdOp(BinaryOp):
    """Element-wise maximum with broadcast: y = max(a, b).

    A NaN operand gives a NaN result, canonical rather than the operand's own
    payload and sign bit; `torch.maximum` returns the operand's bit pattern.
    """

    kernel_types = {"maximum": MaximumFwdKernel}


class MinimumFwdOp(BinaryOp):
    """Element-wise minimum with broadcast: y = min(a, b).

    A NaN operand gives a NaN result, canonical rather than the operand's own
    payload and sign bit; `torch.minimum` returns the operand's bit pattern.
    """

    kernel_types = {"minimum": MinimumFwdKernel}
