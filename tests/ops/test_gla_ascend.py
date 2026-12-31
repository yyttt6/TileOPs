"""Ascend GLA coverage for K=128 diagonal scores and packed sequence tails."""

import pytest
import torch

from tileops.linear_attention import GLAFwdOp
from workloads.device import run_device
from workloads.linear_attention.ascend_cases import gla_diagonal_inputs, gla_direct_recurrence
from workloads.linear_attention.gla import inference_verification
from workloads.numerics import compare_outputs


@pytest.mark.smoke
@pytest.mark.parametrize("lengths", [(63,), (1, 31, 33, 63)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ascend_gla_k128_scores_match_direct_recurrence(lengths, dtype):
    if str(run_device()).split(":")[0] != "npu":
        pytest.skip("Ascend-specific chunked GLA regression")
    inputs, before, offsets, offsets_cpu, scale = gla_diagonal_inputs(lengths, dtype)
    output, final = GLAFwdOp(scale=scale)(
        *inputs, cu_seqlens=offsets, cu_seqlens_cpu=offsets_cpu if offsets is not None else None
    )
    expected_output, expected_final = gla_direct_recurrence(*before, lengths, scale)
    compare_outputs(
        (output.cpu(), final.cpu()),
        (expected_output.to(dtype), expected_final),
        inference_verification(dtype),
    )
    for actual, saved in zip(inputs, before, strict=True):
        assert torch.equal(actual.cpu(), saved)


@pytest.mark.smoke
@pytest.mark.parametrize("heads", [8, 16, 32, 48, 64])
def test_ascend_gla_recurrent_state_columns(heads):
    """Feed the state back and check every value column against the direct recurrence."""
    from tileops.linear_attention import GLARecurrentFwdOp
    from workloads.linear_attention.gla import decode_verification, gla_decode_torch

    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend recurrent decode")
    seed = torch.Generator().manual_seed(702)
    dtype = torch.bfloat16
    shape = (1, heads, 128)
    op = GLARecurrentFwdOp()
    state = (torch.randn(*shape, 128, generator=seed) * 0.05).to(dtype)
    for _ in range(2):
        q, k, v = ((torch.randn(shape, generator=seed) * 0.05).to(dtype) for _ in range(3))
        gate = torch.rand(shape, generator=seed, dtype=dtype) - 1
        inputs = (q, k, v, gate, state)
        expected = gla_decode_torch(*inputs)
        output, updated = op(*(x.to(device) for x in inputs))
        compare_outputs(
            (output.cpu(), updated.cpu()),
            tuple(x.to(dtype) for x in expected),
            decode_verification(dtype),
        )
        state = updated.cpu()


@pytest.mark.smoke
@pytest.mark.parametrize("batch,length,heads,dim", [(8, 1, 32, 128), (2, 3000, 4, 64)])
def test_ascend_gla_value_panels(batch, length, heads, dim):
    from workloads.linear_attention.gla import gla_fwd_recurrent_torch

    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend GLA value panels")
    rng = torch.Generator().manual_seed(613)
    shape = (batch, length, heads, dim)
    q, k, v = ((torch.randn(shape, generator=rng) * 0.05).bfloat16() for _ in range(3))
    gate = -torch.rand(shape, generator=rng).bfloat16()
    h0 = torch.randn(batch, heads, dim, dim, generator=rng) * 0.01 if length == 1 else None
    output, state = gla_fwd_recurrent_torch(q, k, v, gate, dim**-0.5, h0)
    inputs = [x.to(device) if x is not None else None for x in (q, k, v, gate, h0)]
    actual = GLAFwdOp()(*inputs)
    compare_outputs(
        tuple(x.cpu() for x in actual),
        (output.to(q.dtype), state),
        inference_verification(q.dtype, decode=length == 1),
    )
