"""Expert permutations for dense and block-scaled tokens."""

from typing import ClassVar, Mapping

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.moe.pre_permute_scales import (
    MoEPrePermuteWithScalesKernel,
    ScaledPrePermuteCall,
    ScaledPrePermuteInterface,
)
from tileops._ops.moe.contracts import ContiguousLayoutSpec, MaskedLayoutSpec
from tileops._ops.typed.op_base import Op
from tileops.backend import Target


class MoEPrePermuteWithScalesFwdOp(Op):
    """Materialize rank-grouped activations into a local expert layout, each row carrying the
    scales applied to it later.

    Quantized rows (``float8_e4m3fn`` among them) travel with their per-token group scales,
    which are copied, not read, and the routing weights come back in row order, as a caller
    scaling the rows before a second expert GEMM needs them (DeepSeek-V4-Flash
    ``Expert.forward``). Rows an aligned layout pads with hold zero scales and weights.

    The order of rows within one expert is not guaranteed: it may differ between calls on
    the same input, and ``inverse_indices`` names the row each route's result sits in.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "pre_permute_contiguous": MoEPrePermuteWithScalesKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "pre_permute": ScaledPrePermuteInterface
    }

    def __init__(
        self,
        layout: ContiguousLayoutSpec | MaskedLayoutSpec,
        num_local_experts: int,
        *,
        target: Target = None,
    ) -> None:
        """Configure a pre-permute boundary for one layout and expert domain.

        Args:
            layout: How the expert rows are materialized.
            num_local_experts: Number of local experts the ids index.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.layout = layout
        self.num_local_experts = num_local_experts
        super().__init__(target=target)

    def forward(
        self,
        hidden_states: torch.Tensor,
        local_expert_ids: torch.Tensor,
        hidden_scales: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return ``(expert_input, layout_metadata, inverse_indices, expert_scales,
        expert_weights)``.

        Args:
            hidden_states: Tokens, $[T \\times H]$, ``float16``, ``bfloat16`` or
                ``float8_e4m3fn``.
            local_expert_ids: ``int32`` local expert of each route, $[T \\times K]$, each in
                ``[0, num_local_experts)``.
            hidden_scales: Scales of each token's groups of ``hidden_states``,
                $[T \\times G]$, ``float32`` or ``float8_e8m0fnu``, or ``None``.
            topk_weights: ``float32`` weight of each route, $[T \\times K]$, or ``None``.

        Returns:
            ``(expert_input, layout_metadata, inverse_indices, expert_scales,
            expert_weights)``. ``expert_input`` is the rows grouped by expert, $[P \\times H]$,
            in the dtype of ``hidden_states``. ``layout_metadata`` is ``int32``: $[E]$ segment
            end rows under ``physical_psum``, $[P]$ expert ids under ``per_row``.
            ``inverse_indices`` is ``int32``, $[T \\cdot K]$, the row each route sits in.
            ``expert_scales``, each row's token scales, $[P \\times G]$ in the dtype of
            ``hidden_scales``, ``None`` without them; ``expert_weights``, the ``float32``
            weight of the route each row holds, $[P]$, ``None`` without ``topk_weights``.
        """
        device = hidden_states.device
        kernel = self.kernel_for(
            "pre_permute",
            lambda: ScaledPrePermuteCall(
                device=device,
                layout=self.layout,
                input_dtype=hidden_states.dtype,
                num_experts=self.num_local_experts,
                num_tokens=hidden_states.shape[0],
                hidden_size=hidden_states.shape[1],
                top_k=local_expert_ids.shape[1],
                scale_dtype=None if hidden_scales is None else hidden_scales.dtype,
                scale_groups=0 if hidden_scales is None else hidden_scales.shape[1],
                has_weights=topk_weights is not None,
            ),
        )
        return kernel(hidden_states, local_expert_ids, hidden_scales, topk_weights)
