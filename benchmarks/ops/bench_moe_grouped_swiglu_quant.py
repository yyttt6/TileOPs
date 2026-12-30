"""Benchmark grouped INT8 SwiGLU with runtime routing."""

import pytest
import torch

from benchmarks import api as bench
from tileops.moe import MoEGroupedGEMMSwiGLUQuantFwdOp
from workloads.device import run_device


@pytest.mark.parametrize("case", bench.cases(MoEGroupedGEMMSwiGLUQuantFwdOp), ids=lambda c: c.id)
def test_grouped_swiglu_quant_bench(case):
    if torch.device(run_device()).type != "npu":
        pytest.skip("requires the Ascend backend")
    op = MoEGroupedGEMMSwiGLUQuantFwdOp(**case.arguments)
    bench.Runner(op, case).compare({"torch": case.torch})
