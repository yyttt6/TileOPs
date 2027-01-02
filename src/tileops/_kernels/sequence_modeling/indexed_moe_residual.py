"""Call geometry and Ascend implementations for single-token decoder stages."""

from abc import abstractmethod
from dataclasses import dataclass

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.typed_call_spec import TypedCallSpec as CallSpec


@dataclass(frozen=True)
class IndexedMoEResidualCall(CallSpec):
    """One shared expert follows the routed experts in both weight tensors."""

    batch: int = 0
    hidden: int = 0
    ffn: int = 0
    experts: int = 0
    top_k: int = 0
    streams: int = 0


class IndexedMoEResidualFwdInterface(KernelInterface):
    """Apply selected SwiGLU experts, gate the shared expert and update residuals."""

    request = IndexedMoEResidualCall

    @abstractmethod
    def forward(self, x, gate_up, down, weights, ids, shared_logit, logits, residual):
        """Return BF16 residual streams [1,S*D] using the supplied route weights and IDs."""


class IndexedMoEResidualKernel(Kernel, IndexedMoEResidualFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, x, gate_up, down, weights, ids, shared_logit, logits, residual):
        from tileops._kernels.ascend.sequence_modeling.gated_decode import indexed_moe_residual

        return indexed_moe_residual(
            self.call, x, gate_up, down, weights, ids, shared_logit, logits, residual
        )
