"""Block-scaled FP8 experts with indexed decode and grouped prefill entry points."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.moe.fp8_projections import (
    ExpertProjectionCall,
    GroupedGateInterface,
    GroupedGateKernel,
    IndexedDownInterface,
    IndexedDownKernel,
    IndexedGateInterface,
    IndexedGateKernel,
)
from tileops._ops.moe.contracts import ContiguousLayoutSpec
from tileops._ops.typed.op_base import Op
from tileops.backend import Target


class IndexedExpertGateUpFP8FwdOp(Op):
    """Gather FP8 gate and up weights by local expert ID and quantize the SwiGLU product."""

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"indexed_gate": IndexedGateKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "indexed_gate": IndexedGateInterface
    }

    def __init__(self, swiglu_limit: float = 0.0, eps: float = 1e-10, *, target: Target = None):
        self.swiglu_limit = swiglu_limit
        self.eps = eps
        super().__init__(target=target)

    def forward(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        w_gate_up: torch.Tensor,
        w_gate_up_scale: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one quantized row and one scale per 128 columns for each route."""
        return self.kernel_for(
            "indexed_gate",
            lambda: ExpertProjectionCall(
                device=x.device,
                experts=w_gate_up.shape[0],
                width=w_gate_up.shape[1],
                inner=x.shape[-1],
                limit=self.swiglu_limit,
                eps=self.eps,
            ),
        )(x, x_scale, w_gate_up, w_gate_up_scale, topk_ids)


class IndexedExpertDownFP8FwdOp(Op):
    """Apply route-specific FP8 down projections and a weighted sum with optional residual."""

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"indexed_down": IndexedDownKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "indexed_down": IndexedDownInterface
    }

    def forward(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        w_down: torch.Tensor,
        w_down_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write a BF16 output to the supplied buffer or a new allocation."""
        return self.kernel_for(
            "indexed_down",
            lambda: ExpertProjectionCall(
                device=x.device,
                experts=w_down.shape[0],
                width=w_down.shape[1],
                inner=x.shape[-1],
            ),
        )(x, x_scale, w_down, w_down_scale, topk_weights, topk_ids, out, residual)


class MoEGroupedGateUpFP8FwdOp(Op):
    """Project contiguous expert segments, apply SwiGLU and quantize each 128-column group."""

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"grouped_gate": GroupedGateKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "grouped_gate": GroupedGateInterface
    }

    def __init__(
        self,
        layout: ContiguousLayoutSpec,
        swiglu_limit: float = 0.0,
        eps: float = 1e-10,
        *,
        target: Target = None,
    ):
        self.layout = layout
        self.swiglu_limit = swiglu_limit
        self.eps = eps
        super().__init__(target=target)

    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP8 codes and FP32 scales for the valid rows of each expert."""
        return self.kernel_for(
            "grouped_gate",
            lambda: ExpertProjectionCall(
                device=a.device,
                experts=b.shape[0],
                width=b.shape[1],
                inner=b.shape[2],
                limit=self.swiglu_limit,
                eps=self.eps,
                alignment=self.layout.alignment,
                per_row=self.layout.metadata_kind == "per_row",
            ),
        )(a, a_scale, b, b_scale, layout_metadata)
