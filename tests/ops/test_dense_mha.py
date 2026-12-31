import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tileops.attention import DenseMHAFwdOp
from workloads.attention.mha import dense_mha_reference
from workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("q_len", "kv_len"),
    [(128, 128), (256, 128), (1024, 1024), (7168, 2048), (4224, 384), (4097, 4096), (4097, 256)],
)
def test_dense_mha(q_len, kv_len):
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Dense MHA currently requires Ascend")
    q, k, v = (
        torch.randn(length, 128, dtype=torch.bfloat16, device=device)
        for length in (q_len, kv_len, kv_len)
    )
    output = DenseMHAFwdOp()(q, k, v)
    torch.testing.assert_close(output, dense_mha_reference(q, k, v), atol=5e-3, rtol=5e-3)


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_dense_mha_compiles_cold_to_its_operator():
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Dense MHA currently requires Ascend")
    inputs = tuple(torch.randn(128, 128, dtype=torch.bfloat16, device=device) for _ in range(3))
    compiled = torch.compile(DenseMHAFwdOp(), fullgraph=True)(*inputs)
    eager = DenseMHAFwdOp()(*inputs)
    torch.testing.assert_close(compiled, eager, atol=5e-3, rtol=5e-3)
    assert_op_owns_graph_nodes(DenseMHAFwdOp(), *inputs)


register_compile_contract(DenseMHAFwdOp)
