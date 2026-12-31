"""Ascend GDN packed tails, empty sequences, and rectangular recurrent states."""

import pytest
import torch

from tileops.linear_attention import GDNFwdOp
from workloads.device import run_device
from workloads.linear_attention.ascend_cases import gdn_packed_rectangular_case
from workloads.linear_attention.gdn import gated_verification
from workloads.numerics import compare_outputs


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("keys,values", [(17, 19), (128, 64)])
def test_ascend_gdn_packed_rectangular_transforms(dtype, keys, values):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend packed recurrence regression")
    inputs, saved, expected = gdn_packed_rectangular_case(dtype, keys, values)
    got = GDNFwdOp(
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=True,
        use_qk_l2norm_in_kernel=True,
        state_v_first=True,
    )(*inputs)
    compare_outputs(
        tuple((x.cpu() for x in got)),
        expected,
        gated_verification(inputs, l2norm=True, state_v_first=True),
    )
    for tensor, before in zip(inputs, saved, strict=True):
        assert torch.equal(tensor.cpu().view(torch.uint8), before.view(torch.uint8))
        assert all((output.data_ptr() != tensor.data_ptr() for output in got))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,heads,value_heads", [(1, 16, 16), (1, 16, 32), (4, 16, 32), (3, 16, 48), (2, 32, 64)]
)
def test_ascend_gdn_seeded_decode_panels(dtype, batch, heads, value_heads):
    """Check both halves of a grouped value head and reuse the returned state."""
    from workloads.linear_attention.gdn import gdn_ref

    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend GDN panel regression")
    rng = torch.Generator().manual_seed(1431)
    state = torch.randn(batch, value_heads, 128, 128, generator=rng) * 0.01
    op = GDNFwdOp()
    for _ in range(2):
        q, k = (
            (torch.randn(batch, 1, heads, 128, generator=rng) * 0.1).to(dtype) for _ in range(2)
        )
        v = (torch.randn(batch, 1, value_heads, 128, generator=rng) * 0.1).to(dtype)
        g = -torch.rand(batch, 1, value_heads, generator=rng, dtype=dtype)
        beta = torch.rand(batch, 1, value_heads, generator=rng, dtype=dtype)
        inputs = (q, k, v, g, beta, state)
        expected = gdn_ref(*inputs)
        result = tuple(x.cpu() for x in op(*(x.to(device) for x in inputs)))
        compare_outputs(result, expected, gated_verification(inputs))
        state = result[1]
