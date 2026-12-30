"""Benchmark the TileOPs categorical embedding bag against PyTorch gather and reduce."""

import pytest

from benchmarks import api as bench
from benchmarks.baselines import TORCH_COMPILE_TAG, compiled_reference
from tileops.indexing import CategoricalEmbeddingBagFwdOp


@pytest.mark.parametrize(
    "case", bench.cases(CategoricalEmbeddingBagFwdOp), ids=lambda case: case.id
)
def test_categorical_embedding_bench(case) -> None:
    op = CategoricalEmbeddingBagFwdOp(**case.arguments)
    bench.Runner(op, case).compare(
        {"torch": case.torch, TORCH_COMPILE_TAG: compiled_reference(case.torch)}
    )
