"""Benchmark case factories for indexing."""

from benchmarks._cases import Entry
from workloads.indexing import (
    CategoricalEmbeddingBagWorkload,
    ConcatWorkload,
    EmbeddingWorkload,
    MaskedScatterWorkload,
)

ENTRIES = {}

ENTRIES.update(
    {
        "CategoricalEmbeddingBagFwdOp": Entry(CategoricalEmbeddingBagWorkload),
        "ConcatFwdOp": Entry(ConcatWorkload),
        "EmbeddingFwdOp": Entry(EmbeddingWorkload),
        "MaskedScatterFwdOp": Entry(MaskedScatterWorkload),
    }
)
