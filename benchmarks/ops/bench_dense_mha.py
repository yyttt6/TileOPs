"""Benchmark the dense MHA manifest cases."""

import pytest
import torch

from benchmarks import api as bench
from benchmarks.ascend.dense_mha import ops_transformer_flash_attn
from tileops.attention import DenseMHAFwdOp
from workloads.device import run_device


@pytest.mark.parametrize("case", bench.cases(DenseMHAFwdOp), ids=lambda case: case.id)
def test_dense_mha_bench(case):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Dense MHA currently requires Ascend")
    bench.Runner(DenseMHAFwdOp(), case).compare(
        {"ops-transformer-flash-attn": ops_transformer_flash_attn}
    )
