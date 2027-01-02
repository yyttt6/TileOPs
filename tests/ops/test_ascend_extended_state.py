"""Public Ascend calls with observable writes and padding outside the result."""

import pytest
import torch

from workloads.device import run_device


@pytest.fixture
def device():
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend state regression")
    return run_device()


def test_index_then_grouped_fp8_and_inplace_view(device):
    from tileops.quantization import FP8QuantPerTokenGroupFwdOp
    from workloads.quantization.fp8_quant import fp8_quant_per_group

    torch.manual_seed(3141)
    host = torch.randn(4, 512).bfloat16()
    host[0, :64] = 0
    host[1, :8] = torch.tensor([448, 1.0625, 1.1875, 2**-10, 3 * 2**-10, 272, 304, -0.0])
    actual = host.to(device)
    view = actual[:, :448]
    fake = FP8QuantPerTokenGroupFwdOp(64, eps=1e-4, use_ue8m0=True, inplace=True)
    q, s, changed = fake(view)
    assert q is s is None and changed.data_ptr() == view.data_ptr()
    fp8_quant_per_group(host[:, :448], 64, 1e-4, True, torch.float32, True)
    assert torch.equal(actual.cpu().view(torch.uint8), host.view(torch.uint8))

    index = FP8QuantPerTokenGroupFwdOp()
    initial = actual.reshape(1, 4, 4, 128)
    codes, scales = index(initial)
    assert scales.shape == (1, 4, 4)
    target = torch.empty_like(codes)
    grouped = FP8QuantPerTokenGroupFwdOp(128, eps=1e-4)
    packed, factors, other = grouped(initial, target)
    assert packed.data_ptr() == target.data_ptr() and other is None
    assert torch.equal(codes.view(torch.uint8), target.view(torch.uint8))
    torch.testing.assert_close(scales, factors.squeeze(-1), rtol=0, atol=0)


@pytest.mark.parametrize("interleaved", [True, False])
def test_multi_axis_rotations_leave_values_unchanged(device, interleaved):
    from tileops.norm import FusedQKNormRoPEFwdOp
    from workloads.norm import fused_qk_norm_rope_heads

    torch.manual_seed(251)
    x = torch.randn(4, 32 * 256).bfloat16()
    qw, kw = torch.randn(2, 256).bfloat16().unbind()
    angles = torch.randn(16, 32)
    cache = torch.cat((angles.cos(), angles.sin()), 1)
    positions = torch.tensor([[0, 1, 2, 3], [5, 1, 2, 0], [10, 2, 14, 0]])
    wanted = fused_qk_norm_rope_heads(
        x, qw, kw, cache, positions, 24, 4, 1e-6, "neox", True, [11, 11, 10], interleaved
    )
    op = FusedQKNormRoPEFwdOp(
        24, 4, zero_centered=True, mrope_section=[11, 11, 10], mrope_interleaved=interleaved
    )
    actual = x.to(device)
    assert op(actual, qw.to(device), kw.to(device), cache.to(device), positions.to(device)) is None
    result = actual.cpu()
    torch.testing.assert_close(result[:, : 28 * 256], wanted)
    assert torch.equal(
        result[:, 28 * 256 :].contiguous().view(torch.uint8),
        x[:, 28 * 256 :].contiguous().view(torch.uint8),
    )


def test_conv_pooled_drafts_preserve_untouched_slots(device):
    from tileops.mamba import CausalConv1dUpdateFwdOp
    from workloads.pooled_conv import causal_conv1d_update_ref

    torch.manual_seed(191)
    state = torch.randn(9, 256, 12).bfloat16()
    cache = state.to(device)
    slots = torch.tensor([7, -1, 1, 8], dtype=torch.int32)
    bounds = torch.tensor([0, 4, 5, 5, 7], dtype=torch.int32)
    w = torch.randn(256, 4) * 0.125
    op = CausalConv1dUpdateFwdOp(dilation=3, max_query_len=4)
    for shift in (1, 2, 3, 4):
        x = torch.randn(7, 256).bfloat16()
        accepted = torch.full((4,), shift, dtype=torch.int32)
        ref = causal_conv1d_update_ref(
            x,
            w,
            state,
            conv_state_indices=slots,
            num_accepted_tokens=accepted,
            query_start_loc=bounds,
            dilation=3,
        )
        y = op(
            x.to(device),
            w.to(device),
            cache,
            conv_state_indices=slots.to(device),
            num_accepted_tokens=accepted.to(device),
            query_start_loc=bounds.to(device),
        )
        assert torch.equal(cache.cpu(), state)
        torch.testing.assert_close(y.cpu(), ref)


def test_given_routes_keep_repeated_experts(device):
    from tileops.moe import FusedTopKFwdOp

    x = torch.arange(-8, 8, dtype=torch.float32).reshape(2, 8)
    ids = torch.tensor([[0, 6, 0, 3], [2, 4, 1, 4]], dtype=torch.int32)
    op = FusedTopKFwdOp(4, scoring_func="sqrtsoftplus", renormalize=True, routed_scaling_factor=1.5)
    scores = torch.nn.functional.softplus(x).sqrt().gather(1, ids.long())
    actual, out = op(x.to(device), expert_ids=ids.to(device))
    assert torch.equal(out.cpu(), ids)
    torch.testing.assert_close(
        actual.cpu(), scores / scores.sum(1, keepdim=True) * 1.5, rtol=1e-4, atol=0
    )


def test_sqrtsoftplus_decode_preserves_small_selected_weights(device):
    from tileops.moe import FusedTopKFwdOp

    # Expose cancellation when exp(logit) is near 1e-4. A selection bias
    # deliberately retains the negative logits alongside a positive one.
    x = torch.zeros((1, 256), dtype=torch.float32)
    x[0, :6] = torch.tensor([-9.2, -9.1, -9.0, -8.92, -4.16, 1.0])
    bias = torch.zeros(256, dtype=torch.float32)
    bias[:6] = 4
    op = FusedTopKFwdOp(6, scoring_func="sqrtsoftplus", renormalize=True, routed_scaling_factor=1.5)
    weights, ids = op(x.to(device), bias.to(device))
    ids = ids.cpu().long()
    assert torch.equal(ids.sort().values, torch.arange(6).view(1, 6))
    scores = torch.nn.functional.softplus(x).sqrt().gather(1, ids)
    torch.testing.assert_close(weights.cpu(), scores * (1.5 / scores.sum()), rtol=1e-4, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_attention_where_preserves_mask_and_payload_bits(device, dtype):
    from tileops.elementwise import WhereFwdOp

    bits = torch.int16 if dtype.itemsize == 2 else torch.int32
    raw = torch.tensor([0, 1, 2, 127, 128, 255, 0, 255], dtype=torch.uint8).repeat(512, 64)
    word = torch.arange(8 * 16 * 512 * 512, dtype=torch.int32).reshape(8, 16, 512, 512)
    word = (word * 65537 + word // 65536).to(bits)
    # -0, NaN payloads and a different pattern in successive planes.
    word[..., :2] = -1
    scalar = torch.tensor(torch.iinfo(bits).min, dtype=bits)
    op = WhereFwdOp()
    src = word.to(device).view(dtype)
    other = scalar.to(device).view(dtype)
    mask = raw.to(device)
    for step in range(2):
        if step:
            raw = raw.roll(3, 1)
            mask.copy_(raw)
        got = op(mask.view(torch.bool), src, other)
        assert torch.equal(got.view(bits).cpu(), torch.where(raw.ne(0), word, scalar))
        assert torch.equal(mask.cpu(), raw)
