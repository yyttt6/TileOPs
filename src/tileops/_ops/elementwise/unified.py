"""Public scalar/tensor overloads of clamp, lerp and masked fill."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.elementwise import (
    ClampFwdKernel,
    ClampTensorFwdKernel,
    LerpFwdKernel,
    LerpTensorFwdKernel,
    MaskedFillFwdKernel,
    MaskedFillTensorValueFwdKernel,
)
from tileops._kernels.elementwise.call_spec import (
    BoundedUnaryFwdInterface,
    BoundsCall,
    ClampTensorCall,
    ClampTensorFwdInterface,
    ElementwiseCall,
    LerpCall,
    LerpFwdInterface,
    LerpTensorFwdInterface,
    MaskedFillCall,
    MaskedFillFwdInterface,
    MaskedFillTensorValueFwdInterface,
)
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops.typed.op_base import Op
from tileops.backend import Target

_NUMBER_BOUNDS, _TENSOR_BOUNDS = "number_bounds", "tensor_bounds"


class ClampFwdOp(Op):
    """Clamp with Number or Tensor bounds (``torch.clamp(input, min, max)``).

    Each bound is a Number, a Tensor broadcasting with ``input``, or ``None``; at least one is
    given, and a Number bound is never paired with a Tensor bound, as in ``torch.clamp``'s two
    overloads. A single bound is ``torch.clamp_min`` / ``torch.clamp_max``.

    Which form and which bounds a call passes is read off the call, so one instance serves
    every form, one specialization each. A Number bound's value reaches the kernel's cache key,
    since the kernel is built for it.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "clamp": ClampFwdKernel,
        "clamp_tensor": ClampTensorFwdKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        _NUMBER_BOUNDS: BoundedUnaryFwdInterface,
        _TENSOR_BOUNDS: ClampTensorFwdInterface,
    }

    def __init__(
        self,
        *,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from the first call.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for
                the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        input: torch.Tensor,
        min: float | torch.Tensor | None = None,
        max: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the op on ``input`` and whichever bounds the call passes.

        Args:
            input: Tensor to clamp.
            min: Lower bound: a Number, a Tensor broadcastable with ``input``, or ``None``
                for no lower bound.
            max: Upper bound, the same way. At least one bound is given, and both given
                bounds are Numbers or both Tensors.

        Returns:
            A new tensor of the broadcast shape of ``input`` and the Tensor bounds.
        """
        if isinstance(min, torch.Tensor) or isinstance(max, torch.Tensor):
            shapes = [t.shape for t in (input, min, max) if t is not None]
            n_total = torch.broadcast_shapes(*shapes).numel()
            input = input.contiguous()
            min = None if min is None else min.contiguous()
            max = None if max is None else max.contiguous()
            return self.kernel_for(
                _TENSOR_BOUNDS,
                lambda: ClampTensorCall(
                    device=input.device,
                    n_total=n_total,
                    dtype=input.dtype,
                    has_min=min is not None,
                    has_max=max is not None,
                ),
            )(input, min, max)
        input = input.contiguous()
        return self.kernel_for(
            _NUMBER_BOUNDS,
            lambda: BoundsCall(
                device=input.device,
                n_total=input.numel(),
                dtype=input.dtype,
                min_val=min,
                max_val=max,
            ),
        )(input)


_NUMBER_WEIGHT, _TENSOR_WEIGHT = "number_weight", "tensor_weight"


class LerpFwdOp(Op):
    """Linear interpolation ``out = input + weight * (end - input)`` (``torch.lerp``).

    ``weight`` is a Number or a Tensor that broadcasts with ``input`` and ``end``, the two
    overloads of ``torch.lerp``. Which one a call passes is read off the call, so one
    instance serves both. A Number weight's value reaches the kernel's cache key, since the
    kernel is built for it.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "lerp": LerpFwdKernel,
        "lerp_tensor": LerpTensorFwdKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        _NUMBER_WEIGHT: LerpFwdInterface,
        _TENSOR_WEIGHT: LerpTensorFwdInterface,
    }

    def __init__(
        self,
        *,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from the first call.

        Args:
            target: Which set of kernels serves this op.
        """
        super().__init__(target=target)

    def forward(
        self,
        input: torch.Tensor,
        end: torch.Tensor,
        weight: float | torch.Tensor,
    ) -> torch.Tensor:
        """Run the op on ``input``, ``end`` and ``weight``.

        Args:
            input: Start point.
            end: End point, broadcastable with ``input``.
            weight: Interpolation weight: a Number, or a Tensor broadcastable with ``input``
                and ``end``.

        Returns:
            A new tensor of the broadcast shape of the inputs.
        """
        input = input.contiguous()
        end = end.contiguous()
        if not isinstance(weight, torch.Tensor):
            return self.kernel_for(
                _NUMBER_WEIGHT,
                lambda: LerpCall(
                    device=input.device,
                    a_shape=tuple(input.shape),
                    b_shape=tuple(end.shape),
                    dtype=input.dtype,
                    weight=weight,
                ),
            )(input, end)
        n_total = torch.broadcast_shapes(input.shape, end.shape, weight.shape).numel()
        weight = weight.contiguous()
        kernel = self.kernel_for(
            _TENSOR_WEIGHT,
            lambda: ElementwiseCall(device=input.device, n_total=n_total, dtype=input.dtype),
        )
        return kernel(input, end, weight)


_NUMBER_VALUE, _TENSOR_VALUE = "number_value", "tensor_value"


class MaskedFillFwdOp(Op):
    """MaskedFill (``torch.Tensor.masked_fill(mask, value)``) with a scalar or 0-dim Tensor value.

    Output shape is the bidirectional broadcast of ``input`` and ``mask``. A Number value
    follows PyTorch's coercion to the element type: bool reduces non-zero to ``True``;
    integer dtypes range-check the real value against ``torch.iinfo`` and truncate floats
    toward zero (``1.5 -> 1``); ``torch.uint8`` additionally wraps Python ints in
    ``[-255, 0)`` via two's complement. A Tensor value is read by the kernel at forward time.
    Every dtype of the manifest union dispatches to a real kernel; a bool operand is served
    by whatever storage the selected kernel requires.

    Which form a call passes is read off the call, so one instance serves both. A Number
    value reaches the kernel's cache key, since the kernel is built for it.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "masked_fill": MaskedFillFwdKernel,
        "masked_fill_tensor_value": MaskedFillTensorValueFwdKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        _NUMBER_VALUE: MaskedFillFwdInterface,
        _TENSOR_VALUE: MaskedFillTensorValueFwdInterface,
    }

    def __init__(
        self,
        *,
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from the first call.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN`` for
                the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        input: torch.Tensor,
        mask: torch.Tensor,
        value: bool | int | float | torch.Tensor,
    ) -> torch.Tensor:
        """Run the op on ``input``, ``mask`` and ``value``.

        Args:
            input: Tensor to fill.
            mask: ``torch.bool`` mask, broadcastable with ``input``; ``True`` marks the
                elements to fill.
            value: Fill value: a Number, a bool, or a 0-dim tensor in the dtype of ``input``.

        Returns:
            A new tensor of the broadcast shape of ``input`` and ``mask``.
        """
        n_total = torch.broadcast_shapes(input.shape, mask.shape).numel()
        input = input.contiguous()
        mask = mask.contiguous()
        if isinstance(value, torch.Tensor):
            value = value.contiguous()
            return self.kernel_for(
                _TENSOR_VALUE,
                lambda: ElementwiseCall(device=input.device, n_total=n_total, dtype=input.dtype),
            )(input, mask, value)
        return self.kernel_for(
            _NUMBER_VALUE,
            lambda: MaskedFillCall(
                device=input.device, n_total=n_total, dtype=input.dtype, value=value
            ),
        )(input, mask)
