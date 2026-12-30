"""Padding, pooling and precision contracts for categorical feature bags."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tileops.indexing import CategoricalEmbeddingBagFwdOp
from workloads.device import run_device, run_device_available
from workloads.indexing import CategoricalEmbeddingBagWorkload
from workloads.workload_base import manifest_call

pytestmark = pytest.mark.smoke


@pytest.fixture
def npu():
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")
    return run_device()


@pytest.mark.parametrize("mean_pool", [False, True])
@pytest.mark.parametrize("padding", [-1, 0, 2**32 + 1])
def test_padding_and_feature_bias(npu, mean_pool, padding):
    indices = torch.tensor([[[padding, 1, 1], [padding, padding, padding]]])
    table = torch.tensor([[1, 2], [4, -2]], dtype=torch.float16)
    bias = torch.tensor([[0.5, 1.0], [2.0, -3.0]])
    expected = torch.zeros((1, 2, 2))
    expected[0, 0] = table[1] * (1 if mean_pool else 2)
    op = CategoricalEmbeddingBagFwdOp(mean_pool=mean_pool, padding_idx=padding)
    args = (indices.to(npu), table.to(npu))
    torch.testing.assert_close(op(*args).cpu(), expected.half())
    torch.testing.assert_close(op(*args, bias.to(npu)).cpu(), (expected + bias).half())


@pytest.mark.parametrize(
    ("dtype", "taps", "width"), [("bfloat16", 3, 128), ("float16", 24, 256), ("float32", 64, 97)]
)
def test_manifest_pooling(npu, dtype, taps, width):
    call = manifest_call(
        "CategoricalEmbeddingBagFwdOp",
        dtype_case={"I": "int32", "T": dtype, "U": "float32"},
        B=65,
        F=4,
        K=taps,
        D=width,
        V=113,
        mean_pool=True,
        padding_idx=0,
        some=["bias"],
    )
    workload = CategoricalEmbeddingBagWorkload(call, device="cpu")
    inputs = workload.gen_inputs()
    op = CategoricalEmbeddingBagFwdOp(**workload.arguments())
    actual = op(*(x.to(npu) for x in inputs))
    torch.testing.assert_close(actual.cpu(), workload.ref_program(*inputs))


register_compile_contract(CategoricalEmbeddingBagFwdOp)


@pytest.mark.usefixtures("isolated_dynamo")
def test_cold_fullgraph_compile(npu):
    indices = torch.tensor([[[0, -1, 2]]], dtype=torch.int32, device=npu)
    table = torch.arange(15, dtype=torch.float32, device=npu).reshape(5, 3).T
    op = CategoricalEmbeddingBagFwdOp(mean_pool=True)
    actual = torch.compile(op, backend="eager", fullgraph=True)(indices, table)
    torch.testing.assert_close(actual, table[1].reshape(1, 1, 5))
    assert_op_owns_graph_nodes(CategoricalEmbeddingBagFwdOp(mean_pool=True), indices, table)
