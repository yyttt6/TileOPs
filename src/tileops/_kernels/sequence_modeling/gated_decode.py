"""Call geometry and Ascend implementations for single-token decoder stages."""

from abc import abstractmethod
from dataclasses import dataclass

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.typed_call_spec import TypedCallSpec as CallSpec


@dataclass(frozen=True)
class GatedResidualMixCall(CallSpec):
    """``batch`` tokens of ``streams`` residual streams ``hidden`` wide, mixed at ``rank``."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0
    rank: int = 0
    eps: float = 1e-6


class GatedResidualMixFwdInterface(KernelInterface):
    """Grouped RMSNorm, low-rank stream mixing and raw injection logits."""

    request = GatedResidualMixCall

    @abstractmethod
    def forward(self, residual, norm_weight, joint_weight, up_weight):
        """Return two BF16 tensors [B,D] and [B,S], mixed input and raw injection logits; no read-only input is modified."""


class GatedResidualMixKernel(Kernel, GatedResidualMixFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, residual, norm_weight, joint_weight, up_weight):
        from tileops._kernels.ascend.sequence_modeling.gated_decode import gated_residual_mix

        return gated_residual_mix(self.call, residual, norm_weight, joint_weight, up_weight)


@dataclass(frozen=True)
class GatedResidualProjectionCall(CallSpec):
    """``batch`` branches ``branch_width`` wide projected into ``streams`` streams ``hidden``
    wide."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0
    branch_width: int = 0


class GatedResidualProjectionFwdInterface(KernelInterface):
    """Branch projection injected into the gated residual streams."""

    request = GatedResidualProjectionCall

    @abstractmethod
    def forward(self, branch, weight, residual, logits):
        """Return BF16 residual [B,S*D] after projection and gated injection; no read-only input is modified."""


class GatedResidualProjectionKernel(Kernel, GatedResidualProjectionFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, branch, weight, residual, logits):
        from tileops._kernels.ascend.sequence_modeling.gated_decode import gated_residual_projection

        return gated_residual_projection(self.call, branch, weight, residual, logits)


@dataclass(frozen=True)
class FusedGatedDeltaNetDecodeCall(CallSpec):
    """``batch`` inputs ``hidden`` wide projected to ``projected`` columns, ``channels`` of them
    convolved, over ``heads`` recurrent states ``head_dim`` square."""

    batch: int = 0
    hidden: int = 0
    projected: int = 0
    channels: int = 0
    heads: int = 0
    head_dim: int = 0
    eps: float = 1e-6


class FusedGatedDeltaNetDecodeFwdInterface(KernelInterface):
    """One projected Gated DeltaNet step over its convolution and recurrent states."""

    request = FusedGatedDeltaNetDecodeCall

    @abstractmethod
    def forward(self, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight):
        """Return BF16 gated normalized output [B,H*K]; update both states in place; no read-only input is modified."""


class FusedGatedDeltaNetDecodeKernel(Kernel, FusedGatedDeltaNetDecodeFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight):
        from tileops._kernels.ascend.sequence_modeling.gated_decode import (
            fused_gated_delta_net_decode,
        )

        return fused_gated_delta_net_decode(
            self.call, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight
        )


@dataclass(frozen=True)
class MoEResidualMergeCall(CallSpec):
    """``batch`` expert outputs ``hidden`` wide merged into ``streams`` residual streams."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0


class MoEResidualMergeFwdInterface(KernelInterface):
    """Shared and routed expert outputs merged and injected into the residual streams."""

    request = MoEResidualMergeCall

    @abstractmethod
    def forward(self, shared, routed, shared_logit, logits, residual):
        """Return BF16 residual [B,S*D] after shared/routed merge and gated injection; no read-only input is modified."""


class MoEResidualMergeKernel(Kernel, MoEResidualMergeFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, shared, routed, shared_logit, logits, residual):
        from tileops._kernels.ascend.sequence_modeling.gated_decode import moe_residual_merge

        return moe_residual_merge(self.call, shared, routed, shared_logit, logits, residual)
