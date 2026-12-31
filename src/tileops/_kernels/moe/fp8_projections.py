"""FP8 projections with a grouped or route-major row layout."""

from abc import abstractmethod
from dataclasses import dataclass

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.typed_call_spec import TypedCallSpec


@dataclass(frozen=True)
class ExpertProjectionCall(TypedCallSpec):
    """Weight geometry and all compile-time epilogue decisions."""

    experts: int = 0
    width: int = 0
    inner: int = 0
    limit: float = 0.0
    eps: float = 1e-10
    alignment: int = 1
    per_row: bool = False


class IndexedGateInterface(KernelInterface):
    request = ExpertProjectionCall

    @abstractmethod
    def forward(self, x, x_scale, weight, weight_scale, ids):
        """Return codes and scales for activated expert rows in route order."""


class IndexedDownInterface(KernelInterface):
    request = ExpertProjectionCall

    @abstractmethod
    def forward(self, x, x_scale, weight, weight_scale, weights, ids, out=None, residual=None):
        """Project each route, combine in FP32 and round the result to BF16."""


class GroupedGateInterface(KernelInterface):
    request = ExpertProjectionCall

    @abstractmethod
    def forward(self, a, a_scale, b, b_scale, metadata):
        """Read contiguous expert segments and return FP8 activations with group scales."""


class _Projection(Kernel):
    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call):
        if call.inner % 128 or call.width % 256:
            return "requires complete 128-wide K blocks and pairs of N blocks"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call


class IndexedGateKernel(_Projection, IndexedGateInterface):
    def forward(self, x, x_scale, weight, weight_scale, ids):
        from tileops._kernels.ascend.moe.fp8_projections import activate, indexed

        dots = indexed(x, x_scale, weight, weight_scale, ids, False)
        return activate(dots.bfloat16(), self.call.limit, self.call.eps)


class IndexedDownKernel(_Projection, IndexedDownInterface):
    def forward(self, x, x_scale, weight, weight_scale, weights, ids, out=None, residual=None):
        from tileops._kernels.ascend.moe.fp8_projections import indexed

        projected = indexed(x, x_scale, weight, weight_scale, ids, True)
        value = (projected * weights[..., None]).sum(dim=1)
        if residual is not None:
            value = value + residual.float()
        rounded = value.bfloat16()
        return rounded if out is None else out.copy_(rounded)


class GroupedGateKernel(_Projection, GroupedGateInterface):
    def forward(self, a, a_scale, b, b_scale, metadata):
        from tileops._kernels.ascend.moe.fp8_projections import activate, grouped

        projected = grouped(a, a_scale, b, b_scale, metadata, self.call)
        return activate(projected, self.call.limit, self.call.eps)
