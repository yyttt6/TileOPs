"""Ascend fused top-k selection and public-device correctness coverage."""

import dataclasses

import pytest
import torch

from tileops._kernels.ascend.moe.fused_topk import AscendFusedTopKKernel
from tileops._kernels.moe.call_spec import FusedTopKCall, FusedTopKFwdInterface
from tileops.manifest import entry_plan, instantiate, load_adts, load_manifest, load_workloads
from workloads.device import run_device, run_device_available
from workloads.moe import FusedTopKWorkload
from workloads.numerics import compare_outputs

_OP = "FusedTopKFwdOp"
_KERNEL = AscendFusedTopKKernel


@pytest.mark.smoke
def test_ascend_moe_public_registration():
    from tileops._kernels.ascend.moe import AscendMoEGroupedGEMMFP8Kernel
    from tileops.backend._registry import REGISTERED_KERNEL_TYPES

    assert REGISTERED_KERNEL_TYPES[_OP]["ascend"] is _KERNEL
    assert (
        REGISTERED_KERNEL_TYPES["MoEGroupedGEMMFP8FwdOp"]["ascend"] is AscendMoEGroupedGEMMFP8Kernel
    )


def _cases():
    plan = entry_plan(_OP, load_manifest()[_OP], load_adts(), resolve=False)
    return [
        instantiate(plan, row, dtype)
        for row in load_workloads(_OP)
        for dtype in row.get("dtype_cases") or [{}]
    ]


def _request(case):
    (tokens, experts), dtype = case.tensors["gating_output"]
    p = case.params
    return FusedTopKCall(
        num_tokens=tokens,
        num_experts=experts,
        top_k=p["top_k"],
        scoring_func=p["scoring_func"],
        renormalize=p["renormalize"],
        given_ids="expert_ids" in case.tensors,
        with_correction_bias="correction_bias" in case.tensors,
        num_expert_group=p["num_expert_group"],
        topk_group=p["topk_group"],
        routed_scaling_factor=p["routed_scaling_factor"],
        dtype=getattr(torch, dtype),
    )


@pytest.mark.smoke
def test_every_manifest_case_is_served():
    cases = _cases()
    assert len(cases) == 24
    assert sum("expert_ids" in case.tensors for case in cases) == 2
    assert issubclass(_KERNEL, FusedTopKFwdInterface)
    for case in cases:
        assert _KERNEL.refusal(_request(case)) is None


@pytest.mark.smoke
@pytest.mark.parametrize(
    "changes",
    [
        {"num_tokens": 0},
        {"top_k": 0},
        {"top_k": 385},
        {"dtype": torch.float64},
        {"scoring_func": "unsupported", "with_correction_bias": True},
        {"num_expert_group": 0},
        {"num_expert_group": 7},
        {"topk_group": 2},
        {"num_experts": 0},
    ],
)
def test_unsupported_contracts_are_explicitly_refused(changes):
    assert _KERNEL.refusal(dataclasses.replace(_request(_cases()[0]), **changes))


@pytest.mark.smoke
@pytest.mark.parametrize("case", _cases(), ids=lambda c: c.case_id)
def test_public_ascend_fused_topk(case):
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")
    workload = FusedTopKWorkload(case)
    inputs = workload.gen_inputs()
    built = _KERNEL(_request(case))
    got = built(*inputs)
    assert got[0].dtype is torch.float32 and got[1].dtype is torch.int32
    compare_outputs(got, workload.ref_program(*inputs), workload.verification(*inputs))


@pytest.mark.smoke
def test_a_huge_finite_bias_keeps_the_weights_unbiased():
    """The bias steers selection only; the weights stay the unbiased scores.

    A bias near the float32 rounding step is the case where recovering the score
    by subtracting the bias back out loses it entirely.
    """
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")
    call = dataclasses.replace(
        _request(_cases()[0]),
        num_tokens=4,
        num_experts=256,
        top_k=8,
        dtype=torch.float32,
        renormalize=True,
        with_correction_bias=True,
        num_expert_group=8,
        topk_group=4,
        routed_scaling_factor=2.5,
    )
    logits = torch.zeros(4, 256, dtype=torch.float32, device=run_device())
    bias = torch.full((256,), 16777216.0, dtype=torch.float32, device=run_device())
    bias[3] = 33554432.0
    weights, ids = _KERNEL(call)(logits, bias)
    assert ids[0, 0].item() == 3
    # Every logit is zero, so every sigmoid score is 0.5 and the renormalized
    # weights are uniform regardless of how large the bias was.
    assert torch.allclose(weights, torch.full_like(weights, 2.5 / 8), atol=1e-6)


@pytest.mark.smoke
def test_partial_warp_selects_only_real_experts_with_negative_bias():
    """Padding may neither win against negative scores nor contribute to the weights."""
    device = run_device()
    if torch.device(device).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU")
    call = dataclasses.replace(
        _request(_cases()[0]),
        num_tokens=2,
        num_experts=34,
        top_k=4,
        num_expert_group=2,
        topk_group=1,
        dtype=torch.float32,
        scoring_func="sigmoid",
        renormalize=True,
        with_correction_bias=True,
        routed_scaling_factor=1.5,
    )
    logits = torch.linspace(-2, 2, 34, dtype=torch.float32).repeat(2, 1)
    logits[1].neg_()
    bias = torch.full((34,), -3.0)
    bias[17:] += 1.0  # Both rows keep the second 17-expert group.
    weights, ids = _KERNEL(call)(logits.to(device), bias.to(device))
    expected, indices = logits[:, 17:].sigmoid().topk(4, dim=1)
    torch.testing.assert_close(ids.cpu().long(), indices + 17, rtol=0, atol=0)
    torch.testing.assert_close(weights.cpu(), expected * (1.5 / expected.sum(dim=1, keepdim=True)))
    # A finite, very negative bias can make both group sums overflow to -inf.
    # Whichever tied group is kept must still contribute four distinct valid experts.
    extreme = torch.full_like(bias, torch.finfo(torch.float32).min)
    weights, ids = _KERNEL(call)(logits.to(device), extreme.to(device))
    ids_cpu = ids.cpu().long()
    assert ((ids_cpu >= 0) & (ids_cpu < 34)).all()
    for row in ids_cpu:
        assert row.unique().numel() == 4 and (row // 17).unique().numel() == 1
    selected = logits.sigmoid().gather(1, ids_cpu)
    torch.testing.assert_close(weights.cpu(), selected * (1.5 / selected.sum(dim=1, keepdim=True)))


def test_bias_on_softmax_can_steer_selection():
    call = dataclasses.replace(
        _request(_cases()[0]), scoring_func="softmax", with_correction_bias=True
    )
    assert _KERNEL.refusal(call) is None
    if torch.device(run_device()).type != "npu" or not run_device_available():
        return
    x = torch.zeros((call.num_tokens, call.num_experts), device=run_device(), dtype=call.dtype)
    bias = torch.zeros(call.num_experts, dtype=torch.float32, device=x.device)
    bias[-call.top_k :] = 10
    weights, ids = _KERNEL(call)(x, bias)
    assert (ids >= call.num_experts - call.top_k).all()
    scale = call.routed_scaling_factor / (call.top_k if call.renormalize else call.num_experts)
    torch.testing.assert_close(weights, torch.full_like(weights, scale))
