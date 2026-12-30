"""Ascend implementations for indexing operators."""

from tileops._kernels.ascend.indexing.categorical_embedding_bag import (
    AscendCategoricalEmbeddingBagKernel,
)
from tileops._kernels.ascend.indexing.concat import AscendConcatKernel
from tileops._kernels.ascend.indexing.embedding import AscendEmbeddingKernel
from tileops._kernels.ascend.indexing.masked_scatter import AscendMaskedScatterKernel

__all__ = [
    "AscendCategoricalEmbeddingBagKernel",
    "AscendConcatKernel",
    "AscendEmbeddingKernel",
    "AscendMaskedScatterKernel",
]
