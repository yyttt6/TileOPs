"""Regressions for normalized K=128 packing and long chunk recurrence on Ascend."""

import pytest
import torch

from tileops.linear_attention import DeltaNetFwdOp
from workloads.device import run_device
from workloads.linear_attention.ascend_cases import delta_normalized_case
from workloads.linear_attention.deltanet import inference_verification
from workloads.numerics import compare_outputs


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length,initial", [(129, False), (2049, True)])
def test_normalized_delta_state_and_tail(dtype, length, initial):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend normalization and chunk recurrence regression")
    inputs, cpu, expected = delta_normalized_case(dtype, length, initial)
    got = DeltaNetFwdOp(use_qk_l2norm_in_kernel=True)(*inputs)
    compare_outputs(
        tuple((x.cpu() for x in got)), expected, inference_verification(dtype, l2norm=True)
    )
    for tensor, saved in zip(inputs, cpu, strict=True):
        if tensor is not None:
            assert torch.equal(tensor.cpu().view(torch.uint8), saved.view(torch.uint8))
            assert all((output.data_ptr() != tensor.data_ptr() for output in got))


@pytest.mark.smoke
@pytest.mark.parametrize("heads", [8, 16, 48])
def test_ascend_deltanet_recurrent_state_columns(heads):
    """Feed the state back and check every value column against the direct recurrence."""
    from tileops.linear_attention import DeltaNetRecurrentFwdOp
    from workloads.linear_attention.deltanet import decode_verification, deltanet_decode_torch

    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend recurrent decode")
    seed = torch.Generator().manual_seed(702)
    dtype = torch.bfloat16
    shape = (1, heads, 128)
    op = DeltaNetRecurrentFwdOp()
    state = (torch.randn(*shape, 128, generator=seed) * 0.05).to(dtype)
    for _ in range(2):
        q, k, v = ((torch.randn(shape, generator=seed) * 0.05).to(dtype) for _ in range(3))
        gate = torch.rand((1, heads), generator=seed, dtype=dtype)
        inputs = (q, k, v, gate, state)
        expected = deltanet_decode_torch(*inputs)
        output, updated = op(*(x.to(device) for x in inputs))
        compare_outputs(
            (output.cpu(), updated.cpu()),
            tuple(x.to(dtype) for x in expected),
            decode_verification(dtype),
        )
        state = updated.cpu()


@pytest.mark.smoke
def test_ascend_delta_full_value_panel_tail():
    """All state columns contribute to a seeded sequence with one final partial chunk."""
    from workloads.linear_attention.gdn import gdn_ref

    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend DeltaNet prefill regression")
    rng = torch.Generator().manual_seed(874)
    dtype = torch.bfloat16
    shape = (4, 257, 16, 128)
    q, k, v = ((torch.randn(shape, generator=rng) * 0.08).to(dtype) for _ in range(3))
    beta = torch.rand(shape[:-1], generator=rng, dtype=dtype) * 0.5
    state = torch.randn(4, 16, 128, 128, generator=rng) * 0.01
    expected = gdn_ref(q, k, v, torch.zeros_like(beta), beta, state)
    got = DeltaNetFwdOp()(*(x.to(device) for x in (q, k, v, beta, state)))
    compare_outputs(tuple(x.cpu() for x in got), expected, inference_verification(dtype))
