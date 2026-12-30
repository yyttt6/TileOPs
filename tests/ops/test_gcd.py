"""Signed, broadcast and lookup-table cases for GcdFwdOp."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tileops.elementwise import GcdFwdOp
from workloads.device import run_device, run_device_available

pytestmark = pytest.mark.smoke


@pytest.fixture
def npu():
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")
    return run_device()


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.int64])
def test_signed_broadcast(npu, dtype):
    minimum = torch.iinfo(dtype).min
    a = torch.tensor([minimum, -21, 0, 9], dtype=dtype)[:, None]
    b = torch.tensor([0, 3, -8, minimum], dtype=dtype)
    expected = torch.tensor(
        [[minimum, 1, 8, minimum], [21, 3, 1, 1], [0, 3, 8, minimum], [9, 3, 1, 1]],
        dtype=dtype,
    )
    op = GcdFwdOp()
    for x, y in ((a, b), (b, a)):
        torch.testing.assert_close(op(x.to(npu), y.to(npu)).cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.int64])
def test_dense_outliers(npu, dtype):
    a = torch.randint(-100, 101, (1025, 1024), dtype=dtype)
    b = torch.randint(-100, 101, a.shape, dtype=dtype)
    a[::97, ::61] = torch.iinfo(dtype).max
    expected = torch.gcd(a, b)
    actual = GcdFwdOp()(a.to(npu), b.to(npu))
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


def test_scalar_table_tracks_operand(npu):
    op = GcdFwdOp()
    x = torch.randint(-32000, 32001, (2048, 2048), dtype=torch.int16)
    data = x.to(npu)
    for divisor in (15, -64):
        scalar = torch.tensor(divisor, dtype=x.dtype)
        actual = op(scalar.to(npu), data)
        torch.testing.assert_close(actual.cpu(), torch.gcd(scalar, x), atol=0, rtol=0)


register_compile_contract(GcdFwdOp)


@pytest.mark.usefixtures("isolated_dynamo")
def test_cold_fullgraph_compile(npu):
    x = torch.tensor([[0, 15], [-4, 9]], device=npu).T
    y = torch.tensor([6, 0], device=npu)
    actual = torch.compile(GcdFwdOp(), backend="eager", fullgraph=True)(x, y)
    torch.testing.assert_close(actual.cpu(), torch.gcd(x.cpu(), y.cpu()), atol=0, rtol=0)
    assert_op_owns_graph_nodes(GcdFwdOp(), x, y)
