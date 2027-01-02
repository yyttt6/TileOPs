"""Exact low-bit decoding and masked expert row counts on Ascend."""

import pytest
import torch

from workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.parametrize("encoded", [True, False])
def test_mxfp4_decode_counts_and_codes(encoded):
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend MXFP4 grouped projection")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    e, n = 32, 4096
    m, k = (64, 2048) if encoded else (256, 4096)
    op = MoEGroupedGEMMMXFP4FwdOp(layout=MaskedLayoutSpec(max_m=m))

    def scales(shape):
        if encoded:
            # E8M0 code 127 is one.
            return torch.full(shape, 127, dtype=torch.uint8, device=device).view(
                torch.float8_e8m0fnu
            )
        return torch.ones(shape, dtype=torch.float32, device=device)

    # Use unequal coefficients so reversing the two nibbles changes the result.
    a = torch.tensor([1.0, -2.0]).repeat(e, m, k // 2).to(torch.float8_e4m3fn).to(device)
    sa = scales((e, m, k // 128))
    sb = scales((e, n, k // 32))
    codes = torch.arange(n) % 256
    weight = codes[:, None].expand(n, k // 2).contiguous().to(torch.uint8).to(device)
    b = torch.zeros((e, n, k // 2), dtype=torch.uint8, device=device)
    b[0].copy_(weight)
    b[-1].copy_(weight)
    sizes = torch.tensor([m + 1, -1] + [0] * (e - 3) + [17], dtype=torch.int32, device=device)
    out = torch.full((e, m, n), float("nan"), dtype=torch.bfloat16, device=device)
    actual = op(a, sa, b, sb, sizes, out=out)
    assert actual.data_ptr() == out.data_ptr()
    magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    values = torch.cat((magnitudes, -magnitudes))
    expected = ((values[codes % 16] - 2 * values[codes // 16]) * (k // 2)).bfloat16()
    result = actual.cpu()
    torch.testing.assert_close(result[0], expected.expand(m, n), atol=0, rtol=0)
    torch.testing.assert_close(result[-1, :17], expected.expand(17, n), atol=0, rtol=0)
    assert result[1:-1].isnan().all()
    assert result[-1, 17:].isnan().all()


@pytest.mark.smoke
def test_fp8_short_slab_row_halves():
    """Both vector halves must use the correct row scales after a short expert."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend FP8 grouped projection")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMFP8FwdOp

    e, m, n, k = 16, 64, 4096, 1536
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=m))
    a = torch.ones(e, m, k).to(torch.float8_e4m3fn).to(device)
    # E4M3 code 0x38 is one.
    b = torch.full((e, n, k), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    rows = torch.arange(e * m, dtype=torch.float32).reshape(e, m, 1) % 7 - 3
    cols = torch.arange(n // 128, dtype=torch.float32) % 5 - 2
    sa = rows.expand(e, m, k // 128).contiguous().to(device)
    sb = cols[None, :, None].expand(e, n // 128, k // 128).contiguous().to(device)
    counts = [-1, 0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 1]
    sizes = torch.tensor(counts, device=device, dtype=torch.int32)
    out = torch.full((e, m, n), float("nan"), dtype=torch.bfloat16, device=device)
    result = op(a, sa, b, sb, sizes, out=out)
    assert out.data_ptr() == result.data_ptr()
    actual = result.cpu()
    expected = (rows * k * cols.repeat_interleave(128)).bfloat16()
    for g, count in enumerate(counts):
        active = min(m, max(0, count))
        torch.testing.assert_close(actual[g, :active], expected[g, :active], atol=0, rtol=0)
        if torch.npu.get_device_properties(out.device.index).cube_core_num == 32:
            assert actual[g, active:].isnan().all()


@pytest.mark.smoke
def test_aligned_mxfp4_nibbles_and_scale_groups():
    """Exercise all 256 byte pairs and change the scale at each K group."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend aligned MXFP4 grouped projection")
    from tileops.moe import ContiguousLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    e, m, n, k = 32, 4096, 4096, 2048
    op = MoEGroupedGEMMMXFP4FwdOp(layout=ContiguousLayoutSpec.aligned_per_row(128))
    # Only the first and last experts have live rows. The scale and
    # activation order make any swap of the two nibbles observable.
    meta = torch.full((m,), e, dtype=torch.int32, device=device)
    meta[:128] = 0
    meta[128:256] = e - 1
    a = torch.tensor([1.0, -2.0]).repeat(m, k // 2).to(torch.float8_e4m3fn).to(device)
    act_exp = torch.arange(k // 128) % 4 - 1
    weight_exp = torch.arange(k // 32) % 3 - 1
    sa = (127 + act_exp).byte().repeat(m, 1).to(device).view(torch.float8_e8m0fnu)
    sb = (127 + weight_exp).byte().repeat(e, n, 1).to(device).view(torch.float8_e8m0fnu)
    codes = torch.arange(n) % 256
    packed = codes.byte()[:, None].expand(n, k // 2).contiguous().to(device)
    b = torch.zeros(e, n, k // 2, dtype=torch.uint8, device=device)
    b[0] = packed
    b[-1] = packed.flip(0)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    result = op(a, sa, b, sb, meta, out=out)
    assert result.data_ptr() == out.data_ptr()
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    values = torch.cat((mag, -mag))
    scale = (2.0 ** (act_exp.repeat_interleave(4) + weight_exp)).sum()
    expected = ((values[codes % 16] - 2 * values[codes // 16]) * 16 * scale).bfloat16()
    actual = out.cpu()
    torch.testing.assert_close(actual[:128], expected.expand(128, n), atol=0, rtol=0)
    torch.testing.assert_close(actual[128:256], expected.flip(0).expand(128, n), atol=0, rtol=0)
    assert actual[256:].isnan().all()


@pytest.mark.smoke
def test_masked_fp8_adjacent_k_scales():
    """Both 128-wide products have distinct scale factors, including the last pair."""
    counts = [-1, 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 255, 256, 257]
    _check_fp8_expert_scales(256, 4096, 1536, counts)


@pytest.mark.smoke
def test_masked_fp8_paired_rows():
    _check_fp8_expert_scales(128, 4096, 7168, [0, 1, 63, 64, 65, 96, 127, 128])


def _check_fp8_expert_scales(m, n, k, counts):
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend FP8 grouped projection")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMFP8FwdOp

    e = len(counts)
    op = MoEGroupedGEMMFP8FwdOp(MaskedLayoutSpec(max_m=m))
    # Small integers make the FP32 accumulation exact before the final BF16 cast.
    groups = k // 128
    rng = torch.Generator().manual_seed(38047)
    sa = torch.randint(-3, 4, (e, m, groups), generator=rng).float()
    sb = torch.randint(-3, 4, (e, n // 128, groups), generator=rng).float()
    signs = torch.tensor([1.0, -1.0]).repeat(groups // 2)
    a = signs.repeat_interleave(128).expand(e, m, k).contiguous().to(torch.float8_e4m3fn).to(device)
    b = torch.full((e, n, k), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    sizes = torch.tensor(counts, dtype=torch.int32, device=device)
    out = torch.full((e, m, n), float("nan"), dtype=torch.bfloat16, device=device)
    actual = op(a, sa.to(device), b, sb.to(device), sizes, out=out)
    assert actual.data_ptr() == out.data_ptr()
    result = actual.cpu()
    expected = ((sa * signs) @ sb.transpose(-1, -2) * 128).bfloat16().repeat_interleave(128, dim=-1)
    for g, count in enumerate(counts):
        live = min(m, max(0, count))
        torch.testing.assert_close(result[g, :live], expected[g, :live], rtol=0, atol=0)
        assert result[g, live:].isnan().all()


@pytest.mark.smoke
@pytest.mark.parametrize(("rows", "k"), [(4096, 2048), (24576, 4096)])
def test_mx_activation_scale_bytes(rows, k):
    """Each E8M0 code must be copied into four adjacent scale positions."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).vector_core_num != 64:
        pytest.skip("Ascend MX scale expansion on 64 vector cores")
    from tileops._kernels.ascend.moe.mx_expert import repeat_activation_scales

    codes = torch.arange(256, dtype=torch.int32).byte().repeat(rows * (k // 128) // 256)
    actual = repeat_activation_scales(rows, k)(codes.to(device))
    torch.testing.assert_close(actual.cpu(), codes.repeat_interleave(4), atol=0, rtol=0)


@pytest.mark.smoke
def test_fp32_masked_activation_pairs():
    """Check all active rows against FP32 on both sides of the row split."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).vector_core_num != 64:
        pytest.skip("Ascend 64-vector masked projection")
    from tileops._kernels.ascend.moe.mx_expert import masked_fp32_activations

    counts = torch.tensor(
        [-1, 0, 1, 2, 3, 5, 11, 15, 16, 17, 31, 32, 127, 255, 256, 257] * 2, dtype=torch.int32
    )
    live = torch.arange(256)[None, :] < counts[:, None]
    # Signed powers of two are exact in both E4M3FN and FP32.
    codes = torch.tensor([0, 0x38, 0xC0, 0x40, 0xB0, 0x30, 0xB8, 0x01], dtype=torch.uint8)
    x = codes.repeat(32 * 256 * 512).view(32, 256, 4096)
    scales = (torch.arange(32 * 256 * 32).view(32, 256, 32) % 23 - 11).float() / 8
    expected = x[live].view(torch.float8_e4m3fn).float().view(-1, 32, 128) * scales[live].unsqueeze(
        -1
    )
    actual = masked_fp32_activations(64)(
        x.to(device).view(torch.float8_e4m3fn), scales.to(device), counts.to(device)
    )
    torch.testing.assert_close(actual.cpu()[live], expected.reshape(-1, 4096), rtol=0, atol=0)


@pytest.mark.smoke
def test_mxfp4_fp32_scale_range():
    """Finite results even when the product of the two scales is not normal."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend MXFP4 grouped projection")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    e, m, n, k = 32, 256, 4096, 4096
    op = MoEGroupedGEMMMXFP4FwdOp(layout=MaskedLayoutSpec(max_m=m))
    # One nonzero activation per live row. E2M1 code 2 represents 1.
    exps = [
        (68, 60),
        (-65, -65),
        (110, -110),
        (-110, 110),
        (82, 82),
        (127, -126),
        (-126, 127),
        (0, 0),
    ]
    av = [2.0**-6, 64.0, -2.0, 4.0, 0.0, 0.5, 4.0, -2.0]
    target = torch.tensor(
        [v * 2.0 ** (p + q) for v, (p, q) in zip(av, exps, strict=True)], dtype=torch.float32
    ).to(torch.bfloat16)
    ac = torch.zeros((e, m, k), dtype=torch.float32)
    ac[: len(av), :, 0] = torch.tensor(av).reshape(-1, 1)
    a = ac.to(torch.float8_e4m3fn).to(device)
    sa = torch.ones((e, m, k // 128), dtype=torch.float32)
    sb = torch.ones((e, n, k // 32), dtype=torch.float32)
    for g, (p, q) in enumerate(exps):
        sa[g, :, 0] = 2.0**p
        sb[g, :, 0] = 2.0**q
    b = torch.full((e, n, k // 2), 0x22, dtype=torch.uint8, device=device)
    counts = [1, 2, 5, 11, 15, 16, 17, 33] + [0] * (e - 8)
    got = op(
        a, sa.to(device), b, sb.to(device), torch.tensor(counts, dtype=torch.int32, device=device)
    ).cpu()
    for g in range(len(exps)):
        x = got[g, : counts[g]]
        torch.testing.assert_close(x, target[g].expand_as(x), rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("k", [2048, 4096])
def test_aligned_mxfp4_row_scale_mapping(k):
    """Locate every activation scale with a one-hot dot and exact powers of two."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend aligned MXFP4 grouped projection")
    from tileops.moe import ContiguousLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    e, m, n = 32, 4096, 4096
    op = MoEGroupedGEMMMXFP4FwdOp(layout=ContiguousLayoutSpec.aligned_per_row(128))
    r = torch.arange(m)
    pos = (73 * r + 127) % k
    assert pos.unique().numel() == k
    x = torch.zeros((m, k), dtype=torch.uint8)
    x[r, pos] = 0x38
    a = x.to(device).view(torch.float8_e4m3fn)
    ae = (r[:, None] + torch.arange(k // 128) * 2) % 7 - 3
    sa = (127 + ae).byte().to(device).view(torch.float8_e8m0fnu)
    channel = torch.arange(n)
    expert = torch.arange(e)
    order = (expert * 13 + 7) % e
    meta = order.repeat_interleave(128)
    # Each expert and output column has a distinct packed code, repeated over K.
    packed = (expert[:, None] * 7 + 11 * channel) % 256
    b = packed.byte().to(device)[:, :, None].expand(e, n, k // 2).contiguous()
    be = (channel[:, None] + torch.arange(k // 32) * 3) % 5 - 2
    sb = (127 + be).byte().to(device).repeat(e, 1, 1).view(torch.float8_e8m0fnu)
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    ret = op(a, sa, b, sb, meta.to(device=device, dtype=torch.int32), out=out)
    assert ret.data_ptr() == out.data_ptr()
    actual = ret.cpu()
    mag = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    lut = torch.cat([mag, -mag])
    for g in range(e):
        rows = r[g * 128 : (g + 1) * 128]
        codes = packed[order[g]]
        selected = (codes[None, :] >> ((pos[rows, None] % 2) * 4)) & 15
        exp = ae[rows, pos[rows] // 128, None] + be[:, pos[rows] // 32].T
        expected = (lut[selected] * (2.0**exp)).bfloat16()
        torch.testing.assert_close(actual[rows], expected, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("k", [2048, 4096])
@pytest.mark.parametrize("limit", [64, 256])
def test_masked_mxfp4_row_scale_mapping(k, limit):
    """Select one K position per row and preserve every inactive output."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend masked MXFP4 grouped projection")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    e, n = 32, 4096
    op = MoEGroupedGEMMMXFP4FwdOp(layout=MaskedLayoutSpec(max_m=limit))
    counts = [-1, 0, 1, 15, 16, 17, limit - 1, limit + 1] + [limit] * (e - 8)
    row = torch.arange(e * limit)
    pos = (73 * row + 127) % k
    raw = torch.zeros((e * limit, k), dtype=torch.uint8)
    raw[row, pos] = 0x38
    a = raw.view(e, limit, k).to(device).view(torch.float8_e4m3fn)
    ae = (row[:, None] + torch.arange(k // 128) * 2) % 7 - 3
    sa = (127 + ae).byte().view(e, limit, -1).to(device).view(torch.float8_e8m0fnu)
    # E2M1 codes 2 and 4 encode one and two.
    b = torch.full((e, n, k // 2), 0x42, dtype=torch.uint8, device=device)
    be = (torch.arange(n)[:, None] + torch.arange(k // 32) * 3) % 5 - 2
    sb = (127 + be).byte().to(device).repeat(e, 1, 1).view(torch.float8_e8m0fnu)
    out = torch.full((e, limit, n), float("nan"), device=device, dtype=torch.bfloat16)
    ret = op(a, sa, b, sb, torch.tensor(counts, dtype=torch.int32, device=device), out=out)
    assert ret.data_ptr() == out.data_ptr()
    actual = ret.cpu()
    for g, count in enumerate(counts):
        live = min(limit, max(0, count))
        assert actual[g, live:].isnan().all()
        if live:
            ids = row[g * limit : g * limit + live]
            col = pos[ids]
            exp = (ae[ids, col // 128] + col % 2)[:, None] + be[:, col // 32].T
            expected = (2.0**exp).bfloat16()
            torch.testing.assert_close(actual[g, :live], expected, rtol=0, atol=0)


@pytest.mark.smoke
def test_masked_fp32_weight_scale_columns():
    """Select each K32 group in turn and check every output channel."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core masked MXFP4")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    e, m, n, k = 32, 256, 4096, 4096
    op = MoEGroupedGEMMMXFP4FwdOp(layout=MaskedLayoutSpec(max_m=m))
    counts = torch.zeros(e, dtype=torch.int32)
    live = (0, 3, 31)
    counts[list(live)] = torch.tensor([128, 129, 255], dtype=torch.int32)
    rows = torch.arange(m)
    cols = torch.arange(n)[:, None]
    groups = torch.arange(128)[None, :]
    a = torch.zeros((e, m, k), dtype=torch.uint8)
    sb = torch.ones((e, n, 128), dtype=torch.float32)
    for expert in live:
        a[expert, rows, 32 * (rows % 128) + (rows + expert) % 32] = 0x38
        sb[expert] = ((cols * 53 + groups * 17 + expert * 31) % 251 - 125).float() / 128
    sa = torch.ones((e, m, 32), dtype=torch.float32, device=device)
    weight = torch.full((e, n, k // 2), 0x22, dtype=torch.uint8, device=device)
    out = torch.full((e, m, n), float("nan"), device=device, dtype=torch.bfloat16)
    actual = op(
        a.to(device).view(torch.float8_e4m3fn),
        sa,
        weight,
        sb.to(device),
        counts.to(device),
        out=out,
    )
    assert actual.data_ptr() == out.data_ptr()
    result = actual.cpu()
    for expert, count in enumerate(counts.tolist()):
        if count:
            expected = sb[expert].T[rows[:count] % 128].bfloat16()
            torch.testing.assert_close(result[expert, :count], expected, atol=0, rtol=0)
        assert torch.isnan(result[expert, count:]).all()


@pytest.mark.smoke
def test_mxfp4_interleaved_signed_scales():
    """Select all 16 E2M1 codes at even and odd positions across the eight K32 groups."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core masked MXFP4")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    e, m, n, k = 32, 256, 4096, 4096
    op = MoEGroupedGEMMMXFP4FwdOp(layout=MaskedLayoutSpec(max_m=m))
    counts = torch.zeros(e, dtype=torch.int32)
    counts[0], counts[5], counts[-1] = 256, 11, 5
    rows = torch.arange(m)
    cols = torch.arange(n)
    groups = rows // 2
    a = torch.zeros((e, m, k), dtype=torch.uint8)
    a[:, rows, groups * 32 + rows % 2] = 0x38
    sa = torch.ones((e, m, k // 128), dtype=torch.float32, device=device)
    b = torch.zeros((e, n, k // 2), dtype=torch.uint8, device=device)
    sb = torch.ones((e, n, k // 32), dtype=torch.float32, device=device)
    codes = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    )
    expected = {}
    for expert in (0, 5, 31):
        lo = (cols + expert) % 16
        hi = (cols // 16 + expert) % 16
        packed = (lo | hi << 4).byte()
        b[expert].copy_(packed[:, None].expand(n, k // 2).contiguous().to(device))
        factors = (
            (torch.arange(128)[None, :] * 19 + cols[:, None] * 13 + expert) % 127 - 63
        ).float() / 64
        sb[expert].copy_(factors.to(device))
        vals = torch.stack((codes[lo], codes[hi]))
        expected[expert] = (vals[rows % 2] * factors.T[groups]).bfloat16()
    out = torch.full((e, m, n), float("nan"), dtype=torch.bfloat16, device=device)
    ret = op(a.to(device).view(torch.float8_e4m3fn), sa, b, sb, counts.to(device), out=out)
    assert ret.data_ptr() == out.data_ptr()
    result = ret.cpu()
    for expert, live in enumerate(counts.tolist()):
        if live:
            torch.testing.assert_close(
                result[expert, :live], expected[expert][:live], atol=0, rtol=0
            )
        assert torch.isnan(result[expert, live:]).all()


@pytest.mark.smoke
def test_masked_fp32_nz_weight_planes():
    """Detect wrong K planes or stale slots even when the decoded code is valid."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core masked MXFP4")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    e, m, n, k = 32, 256, 4096, 4096
    op = MoEGroupedGEMMMXFP4FwdOp(layout=MaskedLayoutSpec(max_m=m))
    counts = torch.zeros(e, dtype=torch.int32)
    counts[0], counts[7], counts[9], counts[-1] = 256, 5, 17, 11
    rows = torch.arange(m)
    columns = torch.arange(n)
    # Each of the 128 K32 groups is sampled twice, once per nibble.
    pos = (rows // 2) * 32 + ((rows // 2 * 13) % 16) * 2 + rows % 2
    a = torch.zeros((e, m, k), dtype=torch.uint8)
    a[:, rows, pos] = 0x38
    sa = torch.ones((e, m, k // 128), dtype=torch.float32, device=device)
    sb = torch.ones((e, n, k // 32), dtype=torch.float32, device=device)
    b = torch.zeros((e, n, k // 2), dtype=torch.uint8, device=device)
    codes = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    )
    packed = torch.arange(k // 2, dtype=torch.int32)
    # Include the K256 step and column tile in the byte pattern so the
    # high bits of the address also affect each observed nibble.
    col_id = columns * 37 + columns // 256
    step_id = packed * 19 + packed // 128 * 23
    expected = {}
    for g, live in enumerate(counts.tolist()):
        if live:
            weights = (col_id[:, None].int() + step_id[None, :] + g * 17).byte()
            b[g].copy_(weights.to(device))
            sample = weights[:, pos[:live] // 2].T.long()
            ix = (sample >> (4 * (pos[:live, None] % 2))) & 15
            expected[g] = codes[ix].bfloat16()
    out = torch.full((e, m, n), float("nan"), dtype=torch.bfloat16, device=device)
    result = op(a.to(device).view(torch.float8_e4m3fn), sa, b, sb, counts.to(device), out=out)
    assert result.data_ptr() == out.data_ptr()
    actual = result.cpu()
    for g, live in enumerate(counts.tolist()):
        if live:
            torch.testing.assert_close(actual[g, :live], expected[g], atol=0, rtol=0)
        assert torch.isnan(actual[g, live:]).all()


def test_mxfp4_tight_empty_uneven_and_reused_panels():
    """Check row ownership and output boundaries without relying on the packer's map."""
    from tileops.moe import ContiguousLayoutSpec, MoEGroupedGEMMMXFP4FwdOp

    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend MXFP4 contiguous layout")
    e, n, k = 256, 4096, 2048
    op = MoEGroupedGEMMMXFP4FwdOp(layout=ContiguousLayoutSpec.tight_physical_psum())

    def scales(shape):
        return torch.full(shape, 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)

    # Only the first activation contributes. Every expert has a distinct
    # repeating code pattern across the 4096 output columns.
    codes = (torch.arange(e)[:, None] + torch.arange(n)[None, :]) % 16
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    bank = torch.zeros(e, n, k // 2, dtype=torch.uint8, device=device)
    bank[..., 0].copy_(codes.byte().to(device))
    ws = scales((e, n, k // 32))
    ends = torch.empty(e, dtype=torch.int32, device=device)
    for rows, sizes in [
        (3072, [0, 1, 127, 0, 129, 2815]),
        (6, [0, 0, 4, 1, 0, 1]),
        (3072, [5, 256, 0, 0, 129, 2682]),
    ]:
        counts = torch.zeros(e, dtype=torch.long)
        counts[[0, 1, 8, 37, 119, 255]] = torch.tensor(sizes)
        assert counts.sum() == rows
        ends.copy_(counts.cumsum(0).int().to(device))
        x = torch.zeros(rows, k)
        x[:, 0] = torch.arange(rows) % 7 - 3
        a = x.to(torch.float8_e4m3fn).to(device)
        expected = grid[codes].repeat_interleave(counts, dim=0) * x[:, :1]
        guard = torch.full((rows + 2, n), -97.0, device=device, dtype=torch.bfloat16)
        out = guard[1:-1]
        got = op(a, scales((rows, k // 128)), bank, ws, ends, out=out)
        assert got.data_ptr() == out.data_ptr()
        assert torch.equal(got.cpu(), expected.bfloat16())
        assert torch.equal(guard[0].cpu(), torch.full((n,), -97.0, dtype=torch.bfloat16))
        assert torch.equal(guard[-1].cpu(), torch.full((n,), -97.0, dtype=torch.bfloat16))
