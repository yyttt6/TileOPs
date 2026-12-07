import pytest
import torch

from tileops.attention import DenseMHAFwdOp
from workloads.attention.mha import dense_mha_reference
from workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.parametrize(("q_len", "kv_len"), [(128, 128), (7168, 2048), (4097, 4096), (4097, 256)])
def test_dense_mha(q_len, kv_len):
    device = run_device()
    if device.type != "npu":
        pytest.skip("Dense MHA currently requires Ascend")
    q, k, v = (
        torch.randn(length, 128, dtype=torch.bfloat16, device=device)
        for length in (q_len, kv_len, kv_len)
    )
    output = DenseMHAFwdOp()(q, k, v)
    torch.testing.assert_close(output, dense_mha_reference(q, k, v), atol=5e-3, rtol=5e-3)
