"""Benchmark QSAFwdOp on Ascend using the public op and an on-device torch comparator."""

import pytest
import torch

from benchmarks import api as bench
from tileops.attention import QSAFwdOp
from workloads.attention.qsa import qsa_torch_device
from workloads.device import run_device


@pytest.mark.parametrize("case", bench.cases(QSAFwdOp), ids=lambda case: case.id)
def test_qsa_bench(case) -> None:
    if torch.device(run_device()).type != "npu":
        pytest.skip("requires the Ascend backend")
    op = QSAFwdOp(**case.arguments)
    bench.Runner(op, case).compare({"torch-device": qsa_torch_device})
