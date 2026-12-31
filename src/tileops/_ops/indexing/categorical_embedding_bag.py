"""Embedding lookup and pooling for categorical features."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.indexing import (
    CategoricalEmbeddingBagCall,
    CategoricalEmbeddingBagFwdInterface,
)
from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["CategoricalEmbeddingBagFwdOp"]


class CategoricalEmbeddingBagFwdOp(Op):
    """Pool K lookups from one shared table for each batch and feature.

    Padding contributes neither a value nor a count. An all-padding bag
    produces zero before adding the optional bias. Accumulation uses FP32.

    The Ascend implementation supports up to 128 indices per bag. The table
    and output element counts and the index storage in 32-bit words must
    each fit in a signed 32-bit offset. The caller supplies valid indices.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "categorical_embedding_bag": CategoricalEmbeddingBagFwdInterface
    }

    def __init__(
        self, mean_pool: bool = False, padding_idx: int = -1, *, target: Target = None
    ) -> None:
        """Configure the reduction.

        Args:
            mean_pool: Divide the sum by the number of non-padding indices.
            padding_idx: Index to ignore, including when it lies inside the table.
            target: Kernel backend, inferred from the inputs by default.
        """
        self.mean_pool = mean_pool
        self.padding_idx = padding_idx
        super().__init__(target=target)

    def forward(
        self, indices: torch.Tensor, embedding_table: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Look up, pool and bias each feature.

        Args:
            indices: Int32 or int64 [B, F, K] indices in [0, V) or equal to padding_idx.
            embedding_table: Floating-point [V, D] values shared by all features.
            bias: Optional floating-point [F, D] offsets added after pooling.

        Returns:
            A new [B, F, D] tensor in the embedding table dtype.
        """
        return self.kernel_for(
            "categorical_embedding_bag",
            lambda: CategoricalEmbeddingBagCall(
                device=indices.device,
                batch=indices.shape[0],
                features=indices.shape[1],
                taps=indices.shape[2],
                vocab=embedding_table.shape[0],
                width=embedding_table.shape[1],
                dtype=embedding_table.dtype,
                index_dtype=indices.dtype,
                bias_dtype=bias.dtype if bias is not None else None,
                mean_pool=self.mean_pool,
                padding_idx=self.padding_idx,
            ),
        )(
            indices.contiguous(),
            embedding_table.contiguous(),
            None if bias is None else bias.contiguous(),
        )
