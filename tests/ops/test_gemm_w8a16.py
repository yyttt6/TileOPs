"""W8A16 channel scale, optional offset/bias and split-K correctness on Ascend."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tileops.gemm import GEMMW8A16FwdOp
from tileops.manifest import load_adts, load_manifest, load_workloads
from tileops.manifest._plan import entry_plan
from tileops.manifest._workload import instantiate
from workloads.device import run_device, run_device_available
from workloads.gemm import GEMMW8A16Workload
from workloads.numerics import compare_outputs

pytestmark = pytest.mark.smoke


def _cases():
    name = "GEMMW8A16FwdOp"
    plan = entry_plan(name, load_manifest()[name], load_adts(), resolve=False)
    for row in load_workloads(name):
        for dtype_case in row["dtype_cases"]:
            yield instantiate(plan, row, dtype_case)


def _require_npu():
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")


def test_per_channel_reference_adds_offset_before_scaling():
    x = torch.tensor([[1.0, -1.0], [0.0, 1.0]], dtype=torch.float16)
    w = torch.tensor([[1, 3], [4, 2]], dtype=torch.int8)
    scale = torch.tensor([2.0, 0.5], dtype=x.dtype)
    offset = torch.tensor([1.0, -1.0], dtype=x.dtype)
    bias = torch.tensor([4.0, 2.0], dtype=x.dtype)
    workload = GEMMW8A16Workload(next(_cases()), device="cpu")
    actual = workload.ref_program(x, w, scale, offset, bias)
    expected = torch.tensor([[-2.0, 2.5], [14.0, 2.5]], dtype=x.dtype)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("case", list(_cases()), ids=lambda case: case.case_id)
def test_manifest_case(case):
    _require_npu()
    workload = GEMMW8A16Workload(case)
    inputs = workload.gen_inputs()
    original = tuple(None if t is None else t.clone() for t in inputs)
    expected = workload.ref_program(*inputs)
    op = GEMMW8A16FwdOp()
    actual = op(*inputs)
    compare_outputs(actual, expected, workload.verification(*inputs))
    for before, after in zip(original, inputs, strict=True):
        if before is not None:
            assert torch.equal(before, after)


register_compile_contract(GEMMW8A16FwdOp)


@pytest.mark.usefixtures("isolated_dynamo")
def test_cold_fullgraph():
    _require_npu()
    workload = GEMMW8A16Workload(next(_cases()))
    inputs = workload.gen_inputs()
    actual = torch.compile(GEMMW8A16FwdOp(), backend="eager", fullgraph=True)(*inputs)
    compare_outputs(actual, workload.ref_program(*inputs), workload.verification(*inputs))
    assert_op_owns_graph_nodes(GEMMW8A16FwdOp(), *inputs)
