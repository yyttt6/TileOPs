"""Call contract for pooled categorical features."""

import dataclasses
from abc import abstractmethod

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

__all__ = ["CategoricalEmbeddingBagCall", "CategoricalEmbeddingBagFwdInterface"]


@dataclasses.dataclass(frozen=True)
class CategoricalEmbeddingBagCall(CallSpec):
    """Dimensions and pooling options for a batch of fixed-length bags."""

    batch: int = 0
    features: int = 0
    taps: int = 0
    vocab: int = 0
    width: int = 0
    dtype: torch.dtype | None = None
    index_dtype: torch.dtype | None = None
    bias_dtype: torch.dtype | None = None
    mean_pool: bool = False
    padding_idx: int = -1


class CategoricalEmbeddingBagFwdInterface(KernelInterface):
    """Gather rows, pool over taps and optionally add a per-feature bias."""

    request = CategoricalEmbeddingBagCall

    @abstractmethod
    def forward(
        self, indices: torch.Tensor, embedding_table: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Pool each bag in FP32.

        Args:
            indices: Contiguous [batch, features, taps] row indices.
            embedding_table: Contiguous [vocab, width] shared table.
            bias: Contiguous [features, width] offsets or None.

        Returns:
            A new [batch, features, width] tensor in the table dtype.
        """
