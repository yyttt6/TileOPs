"""Ascend FP8 transpose must preserve raw bytes, and scales remain live on the device."""

import pytest
import torch

from tileops.gemm import BMMFP8FwdOp
from workloads.device import run_device


@pytest.mark.smoke
def test_ascend_bmm_fp8_transpose_preserves_every_bit():
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend FP8 transpose")
    from tileops._kernels.ascend.gemm.bmm_fp8 import AscendBMMFP8TransposeKernel
    from tileops._kernels.gemm.call_spec import BMMFP8TransposeCall

    batch, rows, cols = 2, 96, 144
    raw = (
        torch.arange(batch * rows * cols, dtype=torch.int32)
        .to(torch.uint8)
        .reshape(batch, rows, cols)
    )
    src = raw.to(device).view(torch.float8_e4m3fn)
    kernel = AscendBMMFP8TransposeKernel(
        BMMFP8TransposeCall(batch=batch, rows=rows, cols=cols, dtype=src.dtype, device=src.device)
    )
    out = kernel(src)
    assert out.is_contiguous()
    torch.testing.assert_close(out.view(torch.uint8).cpu(), raw.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.smoke
def test_ascend_bmm_fp8_changes_scale_between_calls():
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend FP8 scale and tail regression")
    batch, m, n, k = 3, 145, 144, 96
    a = torch.randn(batch, m, k).to(torch.float8_e4m3fn).to(device)
    b = torch.randn(batch, n, k).to(torch.float8_e4m3fn).to(device)
    scale_a = torch.tensor(0.5, device=device)
    scale_b = torch.tensor(1.5, device=device)
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=True)
    first = op(a, b, scale_a, scale_b)
    expected = (a.cpu().float() @ b.cpu().float().transpose(1, 2)) * 0.75
    torch.testing.assert_close(first.cpu().float(), expected, rtol=0.01, atol=0.02)
    saved = first.cpu().clone()
    scale_b.neg_()
    torch.testing.assert_close(
        op(a, b, scale_a, scale_b).cpu().float(), -saved.float(), rtol=0, atol=0
    )
    torch.testing.assert_close(first.cpu(), saved, rtol=0, atol=0)


@pytest.mark.smoke
def test_ascend_bmm_fp8_reuses_op_across_layouts():
    """One specialization must not interpret the next B's physical strides as its own."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend FP8 fused BMM")
    torch.manual_seed(20261217)
    batch, m, n, k = 32, 128, 128, 2048
    a = (torch.randn(batch, m, k) * 0.25).to(torch.float8_e4m3fn).to(device)
    b = (torch.randn(batch, k, n) * 0.25).to(torch.float8_e4m3fn).to(device)
    nk = b.transpose(1, 2).contiguous()
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    sa = torch.tensor(0.5, device=device)
    sb = torch.tensor(1.5, device=device)
    y = op(a, b, sa, sb)
    ref = torch.bmm(a.cpu().float(), b.cpu().float()).mul_(0.75).bfloat16()
    torch.testing.assert_close(y.cpu(), ref, rtol=0.01, atol=0.02)
    sb.neg_()
    torch.testing.assert_close(op(a, nk.transpose(1, 2), sa, sb).cpu(), -ref, rtol=0.01, atol=0.02)
    sa.mul_(2)
    torch.testing.assert_close(op(a, b, sa, sb).cpu(), -2 * ref, rtol=0.01, atol=0.02)
    torch.testing.assert_close(y.cpu(), ref, rtol=0.01, atol=0.02)


@pytest.mark.smoke
@pytest.mark.parametrize(("batch", "m"), [(8, 2048), (128, 512)])
@pytest.mark.parametrize("nt", [False, True])
def test_ascend_bmm_fp8_final_wave(batch, m, nt):
    """Check all four 64-row pieces of every tile in the final wave."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend FP8 fused BMM")
    n, k = m, 2048
    rows = torch.arange(batch * m).view(batch, m, 1) % 7 - 3
    cols = torch.arange(batch * n).view(batch, 1, n) % 5 - 2
    a = rows.expand(batch, m, k).to(torch.float8_e4m3fn).contiguous().to(device)
    weight = cols.mT.expand(batch, n, k) if nt else cols.expand(batch, k, n)
    b = weight.to(torch.float8_e4m3fn).contiguous().to(device)
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=nt)
    sa = torch.tensor(-0.25, device=device)
    sb = torch.tensor(0.5, device=device)
    expected = (rows * cols * (-0.125 * k)).bfloat16()
    torch.testing.assert_close(op(a, b, sa, sb).cpu(), expected, rtol=0, atol=0)


@pytest.mark.smoke
def test_decode_query_reused_across_columns():
    """Each head has distinct queries and each of its eight key tiles differs."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend FP8 decode BMM")
    batch, m, n, k = 64, 128, 2048, 128
    q = torch.arange(batch * m).reshape(batch, m, 1) % 7 - 3
    key = torch.arange(batch * n).reshape(batch, 1, n) % 11 - 5
    a = q.expand(batch, m, k).contiguous().to(torch.float8_e4m3fn).to(device)
    b = key.expand(batch, k, n).contiguous().to(torch.float8_e4m3fn).to(device)
    expected = (q * key * (k // 2)).bfloat16()
    sa, sb = torch.tensor(0.25, device=device), torch.tensor(2.0, device=device)
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    first = op(a, b, sa, sb)
    sb.neg_()
    second = op(a, b.transpose(1, 2).contiguous().transpose(1, 2), sa, sb)
    torch.testing.assert_close(first.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(second.cpu(), -expected, rtol=0, atol=0)


@pytest.mark.smoke
def test_bmm_fp8_kn_activation_positions():
    """One nonzero per row exercises K panels, batches and both vector halves."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend FP8 KN projection")
    batch, m, k, n = 128, 512, 2048, 512
    row = torch.arange(m)[None, :]
    expert = torch.arange(batch)[:, None]
    ix = (row * 37 + expert * 73) % k
    signs = 1 - 2 * ((expert + row // 17) % 2)
    a = torch.zeros(batch, m, k, dtype=torch.int8)
    a.scatter_(2, ix[..., None], signs[..., None].to(torch.int8))
    # Vary the reduction coordinate inside each 32-byte plane and across planes.
    h = torch.arange(k)[:, None]
    col = torch.arange(n)[None, :]
    codes = (((h * 13 + h // 32 * 7 + col * 3 + col // 64) % 17) - 8).to(torch.int8)
    weights = codes[None, :, :].expand(batch, -1, -1).clone()
    weights[1::2].neg_()
    a = a.float().to(torch.float8_e4m3fn).to(device)
    weights = weights.float().to(torch.float8_e4m3fn).to(device)
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    sa = torch.tensor(-0.5, device=device)
    sb = torch.tensor(0.25, device=device)
    expected = (
        codes[ix].float() * signs[..., None] * (1 - 2 * (expert % 2))[..., None] * -0.125
    ).bfloat16()
    y = op(a, weights, sa, sb)
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
    sb.neg_()
    torch.testing.assert_close(op(a, weights, sa, sb).cpu(), -expected, rtol=0, atol=0)


@pytest.mark.smoke
def test_bmm_fp8_prefill_row_halves():
    """Select distinct row and column halves across every per-core iteration."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core FP8 prefill")
    b, m, n, k = 128, 512, 512, 2048
    batch = torch.arange(b)[:, None, None]
    row = torch.arange(m)[None, :, None]
    col = torch.arange(n)[None, None, :]
    left = ((batch + row % 13 + row // 128) % 9 - 4).float()
    right = ((batch * 3 + col % 11 + col // 64) % 7 - 3).float()
    a = left.expand(b, m, k).to(torch.float8_e4m3fn).contiguous().to(device)
    weights = right.expand(b, k, n).to(torch.float8_e4m3fn).contiguous().to(device)
    op = BMMFP8FwdOp(out_dtype=torch.bfloat16, trans_b=False)
    sa = torch.tensor(0.25, device=device)
    sb = torch.tensor(-0.125, device=device)
    actual = op(a, weights, sa, sb)
    expected = (left * right * (-k / 32)).bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
