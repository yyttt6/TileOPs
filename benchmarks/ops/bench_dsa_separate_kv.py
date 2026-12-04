"""Benchmark separate-K/V DSA on Ascend using the public op and manifest cases."""

import pytest
import torch

from benchmarks import api as bench
from tileops.attention import DSASeparateKVFwdOp
from workloads.device import run_device


@pytest.mark.parametrize("case", bench.cases(DSASeparateKVFwdOp), ids=lambda case: case.id)
def test_dsa_separate_kv_bench(case) -> None:
    if torch.device(run_device()).type != "npu":
        pytest.skip("requires the Ascend backend")
    op = DSASeparateKVFwdOp(**case.arguments)
    bench.Runner(op, case).compare({"torch-ref": case.reference})
