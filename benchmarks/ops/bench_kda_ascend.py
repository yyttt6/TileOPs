"""Benchmark the standalone Ascend raw-gate KDA op on manifest workloads."""

import pytest
import torch

from benchmarks import api as bench
from tileops.linear_attention import KDAAscFwdOp
from workloads.device import run_device


@pytest.mark.parametrize("case", bench.cases(KDAAscFwdOp), ids=lambda case: case.id)
def test_kda_ascend_bench(case) -> None:
    if torch.device(run_device()).type != "npu":
        pytest.skip("requires the Ascend backend")
    op = KDAAscFwdOp(**case.arguments)
    bench.Runner(op, case).compare({"torch": case.torch})
