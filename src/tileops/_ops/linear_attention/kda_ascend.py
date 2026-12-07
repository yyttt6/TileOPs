"""Packed raw-gate KDA operator for Ascend 950."""

from typing import ClassVar, Mapping

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._kernels.linear_attention.call_spec import KDAAscendCall, KDAAscendFwdInterface
from tileops._ops.op_base import Op
from tileops._perf.profile import tensor_core_roof
from tileops.backend import Target

__all__ = ["KDAAscFwdOp"]


class KDAAscFwdOp(Op):
    """Packed KDA with FP32 raw gates and a fixed log-decay lower bound of -5.

    Q/K/V are BF16 [1, S, H, 128], with an equal, positive even head count.
    Q and K are used as supplied; beta is the BF16 update strength after sigmoid.
    The decay is -5 * sigmoid(exp(a_log) * (raw_g + dt_bias)); 1/sqrt(128)
    scales the complete query read. Both states are FP32 and key-major.
    Empty packed sequences preserve their initial state. Inputs are never mutated.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "kda_ascend": KDAAscendFwdInterface,
    }

    def __init__(self, *, validate_inputs: bool = False, target: Target = None) -> None:
        """Construct the op; tensor metadata determines the kernel specialization.

        Args:
            validate_inputs: Validate packed offsets through the manifest checks.
                The Ascend implementation also reads offsets on CPU on each call
                to select its aligned or ragged program, synchronizing the device.
            target: Backend target, or None to select from the input device.
        """
        self.validate_inputs = validate_inputs
        super().__init__(target=target)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        raw_g: torch.Tensor,
        beta: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return attention output and the final state of each packed sequence.

        Args:
            q: BF16 queries [1, S, H, 128], already preprocessed by the caller.
            k: BF16 keys [1, S, H, 128], already preprocessed by the caller.
            v: BF16 values [1, S, H, 128].
            raw_g: FP32 raw per-channel gates [1, S, H, 128].
            beta: BF16 post-sigmoid update strengths [1, S, H].
            a_log: FP32 or BF16 log rates [H].
            dt_bias: FP32 or BF16 raw-gate biases [H * 128].
            cu_seqlens: INT64 offsets [N + 1], or None for one sequence.
            initial_state: FP32 key-major state [N, H, 128, 128], or None for zero.

        Returns:
            Fresh BF16 output [1, S, H, 128] and FP32 state [N, H, 128, 128].
        """
        kernel = self.kernel_for(
            "kda_ascend",
            lambda: KDAAscendCall(
                heads=q.shape[2],
                sequences=1 if cu_seqlens is None else cu_seqlens.numel() - 1,
                dtype=q.dtype,
                device=q.device,
            ),
        )
        return kernel(q, k, v, raw_g, beta, a_log, dt_bias, cu_seqlens, initial_state)

    def roof_key(self) -> str:
        """The state contractions are priced on tensor cores."""
        return tensor_core_roof(self.last_call.tensors["q"][1])
