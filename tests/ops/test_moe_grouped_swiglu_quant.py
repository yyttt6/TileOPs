"""Routing, quantization and the public grouped SwiGLU graph boundary."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tileops.moe import MoEGroupedGEMMSwiGLUQuantFwdOp
from workloads.device import run_device, run_device_available
from workloads.moe import MoEGroupedGEMMSwiGLUQuantWorkload
from workloads.numerics import compare_outputs
from workloads.workload_base import manifest_call

pytestmark = pytest.mark.smoke


def _workload(device, m=65, k=256, n=512):
    call = manifest_call("MoEGroupedGEMMSwiGLUQuantFwdOp", E=4, M=m, K=k, N=n)
    return MoEGroupedGEMMSwiGLUQuantWorkload(call, device=device)


def _require_npu():
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires --tileops-device=npu")


def test_reference_gate_order_and_zero_rows():
    workload = _workload("cpu", m=2, k=16, n=32)
    x, weight, ws, xs, ends = workload.gen_inputs()
    x.zero_()
    x[1, 0] = 1
    weight.zero_()
    weight[3, 0, :16] = 1
    weight[3, 0, 16:] = -2
    codes, scales = workload.ref_program(x, weight, ws.fill_(1), xs.fill_(1), ends)
    assert codes.dtype == torch.int8 and scales.dtype == torch.float32
    assert torch.equal(codes[0], torch.zeros_like(codes[0]))
    assert torch.all(codes[1] == -127)
    torch.testing.assert_close(
        scales, torch.tensor([0.0, 2 * torch.sigmoid(torch.tensor(1.0)) / 127])
    )


@pytest.mark.parametrize("k,n", [(256, 512), (1040, 1056)])
def test_runtime_groups_reuse_one_entry(k, n):
    _require_npu()
    workload = _workload(run_device(), k=k, n=n)
    inputs = workload.gen_inputs()
    inputs[0][0].zero_()
    op = MoEGroupedGEMMSwiGLUQuantFwdOp()
    for ends in ([16, 32, 48, 65], [0, 17, 17, 65], [65, 65, 65, 65]):
        inputs[-1].copy_(torch.tensor(ends, dtype=torch.int32, device=inputs[0].device))
        expected = workload.ref_program(*(x.cpu() for x in inputs))
        actual = tuple(t.cpu() for t in op(*inputs))
        compare_outputs(actual, expected, workload.verification(*inputs))
        assert torch.count_nonzero(actual[0][0]) == 0
        assert actual[1][0] == 0
    assert len(op._entries_built("grouped_swiglu_quant")) == 1


register_compile_contract(MoEGroupedGEMMSwiGLUQuantFwdOp)


@pytest.mark.usefixtures("isolated_dynamo")
def test_cold_fullgraph_compile():
    _require_npu()
    workload = _workload(run_device())
    inputs = workload.gen_inputs()
    op = MoEGroupedGEMMSwiGLUQuantFwdOp()
    result = torch.compile(op, backend="eager", fullgraph=True)(*inputs)
    expected = workload.ref_program(*(x.cpu() for x in inputs))
    compare_outputs(tuple(t.cpu() for t in result), expected, workload.verification(*inputs))
    assert_op_owns_graph_nodes(MoEGroupedGEMMSwiGLUQuantFwdOp(), *inputs)
