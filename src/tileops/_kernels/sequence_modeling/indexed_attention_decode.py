"""Call geometry and Ascend implementations for single-token decoder stages."""

from abc import abstractmethod
from dataclasses import dataclass

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.typed_call_spec import TypedCallSpec as CallSpec


@dataclass(frozen=True)
class IndexedAttentionDecodeCall(CallSpec):
    """The program specializes on head layout and selection width, not cache capacity."""

    batch: int = 0
    heads: int = 0
    kv_heads: int = 0
    dim: int = 0
    slots: int = 0
    capacity: int = 0


class IndexedAttentionDecodeFwdInterface(KernelInterface):
    """Append one KV row, attend to selected four-token blocks and gate the result."""

    request = IndexedAttentionDecodeCall

    @abstractmethod
    def forward(self, q, k, v, gate, blocks, position, k_cache, v_cache):
        """Update both caches at position and return BF16 [B,H,D]."""


class IndexedAttentionDecodeKernel(Kernel, IndexedAttentionDecodeFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, q, k, v, gate, blocks, position, k_cache, v_cache):
        from tileops._kernels.ascend.sequence_modeling.gated_decode import indexed_attention_decode

        return indexed_attention_decode(
            self.call, q, k, v, gate, blocks, position, k_cache, v_cache
        )
