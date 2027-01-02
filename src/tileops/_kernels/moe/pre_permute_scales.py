"""Layout facts and entry for the scaled pre-permute boundary."""

from abc import abstractmethod
from dataclasses import dataclass

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.moe.call_spec import PrePermuteCall


@dataclass(frozen=True)
class ScaledPrePermuteCall(PrePermuteCall):
    scale_dtype: torch.dtype | None = None
    scale_groups: int = 0
    has_weights: bool = False


class ScaledPrePermuteInterface(KernelInterface):
    request = ScaledPrePermuteCall

    @abstractmethod
    def forward(self, hidden_states, local_expert_ids, hidden_scales=None, topk_weights=None):
        """Gather token and optional scale rows and return the inverse route permutation."""


class MoEPrePermuteWithScalesKernel(Kernel, ScaledPrePermuteInterface):
    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call):
        if call.layout.selection_key != "tight_physical_psum":
            return "requires tight contiguous packing with physical prefix sums"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, hidden_states, local_expert_ids, hidden_scales=None, topk_weights=None):
        from tileops._kernels.ascend.moe.pre_permute_scales import permute

        return permute(self.call, hidden_states, local_expert_ids, hidden_scales, topk_weights)
