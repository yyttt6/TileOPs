"""Exercise partial row windows and output stores across multiple column waves."""

import pytest
import torch

from workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.parametrize("kind", ["int8", "fp8_block", "fp8_fold"])
def test_gemm_last_row_window(kind):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend mixed GEMM schedules")
    from tileops.gemm import GEMMFP8FwdOp, GEMMINT8W8A8FwdOp

    n, k = 2048, 512
    m = 5 * (256 if kind == "fp8_fold" else 128)
    dtype = torch.int8 if kind == "int8" else torch.float8_e4m3fn
    op = GEMMINT8W8A8FwdOp() if kind == "int8" else GEMMFP8FwdOp()
    rows = torch.arange(m) % 7 + 1
    cols = torch.arange(n) % 5 + 1
    a = rows[:, None].expand(m, k).contiguous().to(dtype).npu()
    b = cols[:, None].expand(n, k).contiguous().to(dtype).npu()
    if kind == "int8":
        sa, sb = torch.ones(m, 1), torch.ones(1, n)
    else:
        sa = torch.ones(m, k // 128)
        sb = torch.ones(n if kind == "fp8_fold" else n // 128, k // 128)
    sa, sb = sa.npu(), sb.npu()
    product = (rows[:, None] * cols[None, :] * k).to(torch.bfloat16)
    for multiplier in (1.0, -0.5):
        sa.fill_(multiplier)
        actual = op(a, b, sa, sb)
        torch.testing.assert_close(actual.cpu(), product * multiplier, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("m,n,k", [(32, 18432, 7168), (16, 2112, 7168), (48, 57344, 8192)])
def test_w4a8_column_waves_preserve_scales(m, n, k):
    """A later scale load must not overwrite an outstanding output transfer."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend mixed GEMM schedules")
    from tileops.gemm import GEMMW4A8FwdOp

    op = GEMMW4A8FwdOp()
    dtype = torch.float8_e4m3fn
    activation = torch.ones(m, k).to(dtype).npu()
    packed = op.repack(torch.full((n, k // 2), 0x11, dtype=torch.uint8).npu())
    group = torch.ones(n, k // 128).to(dtype).npu()
    token = torch.arange(m, dtype=torch.float32) % 5 - 2
    channel = torch.arange(n, dtype=torch.float32) % 7 - 3
    for step in range(8):
        columns = torch.roll(channel, step)
        rows = token * (1.0 if step % 2 else -0.5)
        actual = op(activation, packed, group, columns.npu(), rows.npu())
        expected = (k * rows[:, None] * columns[None, :]).to(torch.bfloat16)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("m", [96, 128])
def test_bf16_split_k_reduces_all_four_slices(m):
    """Cover the last 192 columns and the partial reduction chunk for 96 rows."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend split-K projection")
    from tileops.gemm import GEMMFwdOp

    n, k = 2112, 7168
    values = torch.tensor([1, -2, 4, 8]).repeat_interleave(k // 4)
    rows = (torch.arange(m) % 5 - 2)[:, None]
    cols = (torch.arange(n) % 7 - 3)[:, None]
    a = (rows * values).bfloat16().npu()
    b = cols.expand(n, k).contiguous().bfloat16().npu()
    expected = (rows * cols.T * values.sum()).bfloat16()
    torch.testing.assert_close(GEMMFwdOp()(a, b).cpu(), expected, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(("m", "n", "k"), [(577, 7168, 18432), (513, 8192, 28672)])
def test_w4a8_partial_output_columns(m, n, k):
    """Cover a partially filled second AIV and an entirely inactive second AIV."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend W4A8 projection")
    from tileops.gemm import GEMMW4A8FwdOp

    op = GEMMW4A8FwdOp()
    dtype = torch.float8_e4m3fn
    a = torch.ones(m, k).to(dtype).npu()
    w = op.repack(torch.full((n, k // 2), 0x11, dtype=torch.uint8, device="npu"))
    levels = torch.arange(n, dtype=torch.float32) % 7 - 3
    group = levels[:, None].expand(n, k // 128).contiguous().to(dtype).npu()
    token = torch.arange(m, dtype=torch.float32) % 3 - 1
    channel = torch.ones(n, device="npu", dtype=torch.float32)
    y = op(a, w, group, channel, token.npu())
    expected = (token[:, None] * levels[None, :] * k).bfloat16()
    torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("per_row", [True, False])
@pytest.mark.parametrize(
    ("n", "k"), [(7168, 16384), (2112, 7168), (576, 7168), (7168, 2048), (32768, 512), (4096, 7168)]
)
def test_fp8_long_k_consecutive_scale_groups(per_row, n, k):
    """The two 128-column products in each L1 load use independent scales."""
    _check_fp8_scale_groups(4096, n, k, per_row, torch.bfloat16)


@pytest.mark.smoke
@pytest.mark.parametrize("per_row", [True, False])
@pytest.mark.parametrize(
    ("n", "k"),
    [
        (2112, 7168),
        (576, 7168),
        (4096, 7168),
        (7168, 16384),
        (24576, 1536),
        (32768, 512),
        (7168, 2048),
    ],
)
def test_fp8_decode_scale_groups(per_row, n, k):
    """Check each vector core's rows with alternating signed group products."""
    dtype = torch.float16 if n == 2112 else torch.bfloat16
    _check_fp8_scale_groups(128, n, k, per_row, dtype)


def _check_fp8_scale_groups(m, n, k, per_row, dtype):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend block-scaled FP8")
    from tileops.gemm import GEMMFP8FwdOp

    groups = k // 128
    rng = torch.Generator().manual_seed(91827)
    signs = torch.tensor([1.0, -1.0]).repeat(groups // 2)
    a = signs.repeat_interleave(128).expand(m, k).to(torch.float8_e4m3fn).contiguous().npu()
    b = torch.full((n, k), 0x38, dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
    sa = torch.randint(-2, 3, (m, groups), generator=rng).float()
    sb = torch.randint(-2, 3, (n if per_row else -(-n // 128), groups), generator=rng).float()
    actual = GEMMFP8FwdOp(out_dtype=dtype)(a, b, sa.npu(), sb.npu())
    expected = ((sa * signs) @ sb.T * 128).to(dtype)
    if not per_row:
        expected = expected.repeat_interleave(128, dim=1)[:, :n]
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("n", "k"), [(18432, 7168), (8192, 28672), (28672, 8192), (2304, 7168), (7168, 2304)]
)
def test_w4a8_table_covers_all_scale_and_weight_bytes(n, k):
    """Compare FP8 bytes, including signed zero, subnormal and NaN scale codes."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).vector_core_num != 64:
        pytest.skip("Ascend 64-vector W4A8 lookup")
    from tileops._kernels.ascend.gemm.w4a8 import _make_dequant

    packed = torch.arange(256, dtype=torch.int32).byte().repeat(n * k // 512).view(n, k // 2).npu()
    # Four groups span one complete cycle of packed byte pairs.
    codes = torch.arange(n * k // 128, dtype=torch.int32) // 4 % 256
    scales = codes.byte().view(n, k // 128).npu().view(torch.float8_e4m3fn)
    ref = _make_dequant(n, k, 128, 64)(packed, scales)
    actual = _make_dequant(n, k, 128, 64, lookup=True)(packed, scales)
    torch.testing.assert_close(
        actual.view(torch.uint8).cpu(), ref.view(torch.uint8).cpu(), atol=0, rtol=0
    )


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("batch", "size"), [(8, 1024), (16, 512), (32, 256)])
def test_square_bmm_resets_both_column_panels(dtype, batch, size):
    """Cover all batch waves, the K boundaries, and both writeback panels exactly."""
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("Ascend square BMM")
    from tileops.gemm import BMMFwdOp

    indices = (torch.arange(size) + torch.arange(batch)[:, None] * 113) % size
    a = torch.zeros(batch, size, size, dtype=dtype)
    a.scatter_(2, indices[..., None], 1.0)
    rng = torch.Generator().manual_seed(39021)
    b = torch.randint(-32, 33, (batch, size, size), generator=rng).to(dtype)
    expected = b[torch.arange(batch)[:, None], indices]
    op = BMMFwdOp()
    left, right = a.to(device), b.to(device)
    first = op(left, right)
    second = op(left, -right)
    torch.testing.assert_close(first.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(second.cpu(), -expected, rtol=0, atol=0)


@pytest.mark.smoke
def test_w4a8_long_k_decode_tail():
    """Use a partial M tile and distinct scales in both 4096-column waves."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core W4A8 decode")
    from tileops.gemm import GEMMW4A8FwdOp

    m, n, k = 17, 8192, 28672
    op = GEMMW4A8FwdOp()
    dtype = torch.float8_e4m3fn
    a = torch.ones(m, k).to(dtype).to(device)
    # The low signed nibble contributes -2 and the high one contributes +3.
    packed = op.repack(torch.full((n, k // 2), 0x3E, dtype=torch.uint8, device=device))
    group = torch.arange(k // 128) % 4 - 1
    gs = group.float().expand(n, -1).contiguous().to(dtype).to(device)
    token = torch.arange(m, dtype=torch.float32) % 5 - 2
    channel = torch.arange(n, dtype=torch.float32) % 7 - 3
    expected = (token[:, None] * channel[None, :] * (64 * group.sum())).bfloat16()
    result = op(a, packed, gs, channel.to(device), token.to(device))
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(("n", "k"), [(2304, 7168), (7168, 2304)])
def test_w4a8_prefill_uses_independent_row_panels(n, k):
    """Exercise the 96-column vector tail and both 128-row accumulators."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core W4A8 prefill")
    from tileops.gemm import GEMMW4A8FwdOp

    m = 4096
    op = GEMMW4A8FwdOp()
    dtype = torch.float8_e4m3fn
    # All ones in A. The two nibbles sum to one, and each group has 64 pairs.
    a = torch.full((m, k), 0x38, dtype=torch.uint8, device=device).view(dtype)
    packed = op.repack(torch.full((n, k // 2), 0x2F, dtype=torch.uint8, device=device))
    scales = torch.arange(n) % 5 - 2
    gs = scales[:, None].float().expand(n, k // 128).contiguous().to(dtype).to(device)
    token = torch.arange(m, dtype=torch.float32) % 7 - 3
    channel = torch.arange(n, dtype=torch.float32) % 3 - 1
    result = op(a, packed, gs, channel.to(device), token.to(device))
    expected = (token[:, None] * (channel * scales)[None, :] * (k // 2)).bfloat16()
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("n", "k", "span"), [(8192, 81920, 64), (8192, 81920, 32), (8192, 16384, 32), (7168, 20480, 32)]
)
def test_w4a16_decode_reloads_metadata_sections(n, k, span):
    """Vary both the scale and zero point across section boundaries."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_name(device.index) != "Ascend950DT_9582":
        pytest.skip("Ascend 9582 long-K decode")
    from tileops.gemm import GEMMW4A16FwdOp

    op = GEMMW4A16FwdOp()
    a = torch.ones(1, k, dtype=torch.float16, device=device)
    packed = op.repack(torch.full((n, k // 2), 0x33, dtype=torch.uint8, device=device))
    row = torch.arange(n, dtype=torch.int32)[:, None]
    group = torch.arange(k // 128, dtype=torch.int32)
    scale = ((group // span + row) % 5 + 1).half() / 256
    zero = ((row + 2 * (group // span) + group) % 7).byte()
    expected = ((3 - zero.float()) * scale.float() * 128).sum(dim=1).half().view(1, n)
    actual = op(a, packed, scale.to(device), zero.to(device))
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("m", [384, 385, 512, 513, 576])
def test_w4a8_two_row_panels(m):
    """Distinct signed row and column scales across the two vector halves."""
    _check_w4a8_scales(m, 7168, 18432)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 3584, 8192),
        (33, 3584, 8192),
        (65, 7168, 2304),
        (129, 7168, 2304),
        (256, 7168, 2304),
        (129, 8192, 3584),
        (256, 8192, 3584),
        (33, 2304, 7168),
        (256, 7168, 18432),
        (193, 8192, 28672),
        (513, 18432, 7168),
        (33, 18432, 7168),
        (129, 18432, 7168),
        (64, 28672, 8192),
    ],
)
def test_w4a8_short_writeback(m, n, k):
    """Cover a dormant vector half, clipped rows and the final 96 scale entries."""
    _check_w4a8_scales(m, n, k)


def _check_w4a8_scales(m, n, k):
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core W4A8 panels")
    from tileops.gemm import GEMMW4A8FwdOp

    op = GEMMW4A8FwdOp()
    dtype = torch.float8_e4m3fn
    a = torch.full((m, k), 0x38, dtype=torch.uint8, device=device).view(dtype)
    packed = op.repack(torch.full((n, k // 2), 0x2F, dtype=torch.uint8, device=device))
    scales = (torch.arange(n)[:, None] + torch.arange(k // 128)) % 7 - 3
    gs = scales.float().to(dtype).to(device)
    channel = torch.arange(n).float() % 5 - 2
    token = torch.arange(m).float() % 13 - 6
    y = op(a, packed, gs, channel.to(device), token.to(device))
    expected = (token[:, None] * (channel * scales.sum(1) * 64)[None, :]).bfloat16()
    torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 8192, 16384),
        (1, 7168, 20480),
        (1, 8192, 81920),
        (1, 8192, 8192),
        (32, 8192, 8192),
        (128, 8192, 8192),
        (128, 5120, 25600),
    ],
)
def test_w4a16_nibbles_use_their_own_group_parameters(m, n, k):
    """Use different signed activations, zero points and scales in every K group."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_name(device.index) != "Ascend950DT_9582":
        pytest.skip("Ascend 9582 paired weight groups")
    from tileops.gemm import GEMMW4A16FwdOp

    op = GEMMW4A16FwdOp()
    group = torch.arange(k // 128)
    col = torch.arange(n)[:, None]
    codes = (col + group * 5) % 16
    packed = (codes * 17).byte().repeat_interleave(64, dim=1)
    weight = op.repack(packed.to(device))
    scales = (((col + group) % 4 + 1).float() / 64).half()
    zeros = ((col * 3 + group) % 16).byte()
    coeff = ((torch.arange(m)[:, None] + group) % 5 - 2).float()
    a = coeff.half().repeat_interleave(128, dim=1).to(device)
    actual = op(a, weight, scales.to(device), zeros.to(device))
    expected = (coeff @ ((codes - zeros.long()).float() * scales.float()).T * 128).half()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.smoke
def test_grouped_k_empty_groups_and_panel_boundaries():
    """Every column panel must reset its reduction, including the final empty group."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend grouped K panels")
    from tileops.gemm import GroupedGEMMFwdOp

    n = 4096
    counts = [0, 1, 15, 16, 17, 0, 63, 64, 65, 127, 128, 129, 255, 257]
    sizes = torch.tensor(counts + [n - sum(counts), 0], dtype=torch.int32)
    offsets = sizes.cumsum(0, dtype=torch.int32) - sizes
    # Use independent row and column patterns so a swapped panel is visible.
    rows = torch.arange(n, dtype=torch.float32) % 5 - 2
    cols = torch.arange(n, dtype=torch.float32) % 7 - 3
    a = rows.half().expand(n, n).contiguous().to(device)
    b = cols.half().expand(n, n).contiguous().to(device)
    op = GroupedGEMMFwdOp(trans_a=True, trans_b=False)
    result = op(a, b, sizes.to(device), offsets.to(device)).cpu()
    for g, count in enumerate(sizes.tolist()):
        expected = ((rows * count)[:, None] * cols[None, :]).half()
        torch.testing.assert_close(result[g], expected, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_square_nn_wave_visits_all_tiles(dtype):
    """A shifted identity checks the K boundaries, B layout and output coordinates."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core square GEMM")
    from tileops.gemm import GEMMFwdOp

    op = GEMMFwdOp(trans_a=False, trans_b=False)
    rows = torch.arange(1024)
    matrix = ((rows[:, None] * 13 + rows[None, :] * 7) % 251 - 125).to(dtype)
    for shift in (0, 129):
        idx = (rows + shift) % 1024
        a = torch.eye(1024)[idx].to(dtype)
        y = op(a.to(device), matrix.to(device))
        torch.testing.assert_close(y.cpu(), matrix[idx], rtol=0, atol=0)


@pytest.mark.smoke
def test_short_down_prefetch_all_k_steps():
    """Read the start and end of every prefetched K block on all 32 cores."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("32-core Ascend NT projection")
    from tileops.gemm import GEMMFwdOp

    op = GEMMFwdOp(trans_b=True)
    cols = torch.arange(7168)[:, None]
    k = torch.arange(2048)
    b = ((cols * 5 + k * 3 + k // 128) % 251 - 125).bfloat16()
    ids = (torch.arange(64) // 4) * 128 + torch.tensor([0, 1, 126, 127]).repeat(16)
    a = torch.zeros((64, 2048), dtype=torch.bfloat16)
    a[torch.arange(64), ids] = 1
    got = op(a.to(device), b.to(device))
    torch.testing.assert_close(got.cpu(), b[:, ids].T, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("m", [129, 192, 193])
def test_w4a8_scale_storage_reuse(m):
    """Verify both output halves after the temporary scale views expire."""
    _check_w4a8_scales(m, 7168, 18432)


def _register_decode_program(bk, direct, paired):
    import tilelang.ascend.language as T

    from tileops._kernels.ascend.gemm.w4a8_stream import (
        _register_lookup,
        build_weight_table,
        weight_table_offsets,
    )

    rows, cols = 16, 8

    @T.prim_func
    def main(
        W: T.Tensor((64, rows, bk // 2), "uint8"),
        S: T.Tensor((64, rows, cols), "float8_e4m3fn"),
        D: T.Tensor((64, bk // 32, rows, 32), "uint8"),
    ):
        with T.Kernel(64) as core:
            x = T.alloc_shared((rows, bk // 2), "uint8")
            s = T.alloc_shared((rows, cols), "float8_e4m3fn")
            if not direct:
                offsets = T.alloc_shared((rows, cols), "uint16")
            grid = T.alloc_shared((4096,), "float32")
            table = T.alloc_shared((4096,), "uint8")
            y = T.alloc_shared((bk // 32, rows + 1, 32), "uint8")
            build_weight_table(grid, table, direct, direct)
            T.copy(W[core, :, :], x)
            T.copy(S[core, :, :], s)
            if direct:
                sc = T.view(s, (rows, cols), dtype="uint8")
            else:
                weight_table_offsets(s, offsets, rows, cols)
            _register_lookup(
                x,
                sc if direct else offsets,
                table,
                y,
                rows,
                bk,
                cols - bk // 128,
                cols,
                direct,
                paired,
            )
            T.copy(y[:, :rows, :], D[core, :, :, :])

    return main


@pytest.mark.smoke
@pytest.mark.parametrize("bk", [256, 512])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("paired", [False, True])
def test_w4a8_register_decode(bk, direct, paired):
    """Check all 65,536 pairs of E4M3 scale bytes and packed INT4 bytes."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).vector_core_num != 64:
        pytest.skip("Ascend 64-vector W4A8 lookup")
    import tilelang

    fn = tilelang.compile(
        _register_decode_program(bk, direct, paired),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False, "tl.disable_shared_memory_reuse": True},
    )
    groups = 64 * 16 * (bk // 128)
    g = torch.arange(groups)
    # Scramble neighboring scale codes. Each code sees four distinct
    # groups of 64 packed bytes, including both signs and both zeroes.
    scales = (g * 73 + 17) % 256
    packed = (g[:, None] // 256 * 64 + torch.arange(64)) % 256
    assert (256 * scales[:, None] + packed).unique().numel() == 65536
    inputs = torch.zeros((64, 16, 8), dtype=torch.uint8)
    inputs[:, :, -(bk // 128) :] = scales.byte().view(64, 16, -1)
    got = fn(packed.byte().view(64, 16, -1).to(device), inputs.to(device).view(torch.float8_e4m3fn))
    actual = got.cpu().transpose(1, 2).reshape(groups, 128)
    # E4M3FN magnitudes are integer multiples of 2^-9. Round to the
    # nearest encoding, breaking ties toward an even significand.
    units = [i if i < 8 else (8 + i % 8) << (i // 8 - 1) for i in range(128)]

    def product(c, q):
        if c % 128 == 127:
            return 127
        w = q if q < 8 else q - 16
        mag = abs(w) * units[c % 128]
        code = min(range(128), key=lambda j: (abs(units[j] - mag), j % 2))
        if code == 127:
            return 127
        return code | ((c & 128) ^ (128 if w < 0 else 0))

    lut = torch.tensor([[product(c, q) for q in range(16)] for c in range(256)], dtype=torch.uint8)
    codes = torch.stack([packed % 16, packed // 16], dim=2).reshape(groups, 128)
    torch.testing.assert_close(actual, lut[scales[:, None], codes], atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 2304, 7168),
        (1, 7168, 2304),
        (1, 8192, 3584),
        (64, 2304, 7168),
        (64, 3584, 8192),
        (64, 7168, 2304),
        (65, 7168, 2304),
        (128, 7168, 2304),
        (129, 18432, 7168),
        (144, 18432, 7168),
        (192, 8192, 3584),
        (65, 7168, 18432),
        (128, 7168, 18432),
        (65, 8192, 28672),
        (80, 8192, 28672),
        (65, 18432, 7168),
        (80, 18432, 7168),
    ],
)
def test_w4a8_direct_grid_edges(m, n, k):
    """Check signed groups and the first and last active rows of the direct grids."""
    _check_w4a8_scales(m, n, k)


@pytest.mark.smoke
@pytest.mark.parametrize("m", [1024, 4096])
def test_w4a8_prefill_group_origins(m):
    """Locate every live row, K phase, and 112-column output tile with exact scales."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core W4A8 prefill")
    from tileops.gemm import GEMMW4A8FwdOp

    op = GEMMW4A8FwdOp()
    n, k = 7168, 18432
    row = torch.arange(m)
    col = torch.arange(n)
    pos = (137 * row + 29 * (row // 512) + 15) % k
    raw = torch.zeros((m, k), dtype=torch.uint8)
    raw[row, pos] = 0x38
    activations = raw.to(device).view(torch.float8_e4m3fn)
    # Each byte carries two signed nibbles. Vary both the input and the
    # output column, including the boundary between the two 32-core waves.
    pattern = (11 * col[:, None] + 7 * torch.arange(128)[None, :]) % 256
    packed = op.repack(pattern.byte().to(device).repeat(1, k // 256))
    scale_code = (col[:, None] + 3 * torch.arange(k // 128)[None, :]) % 5 - 2
    scales = (2.0**scale_code).to(torch.float8_e4m3fn).to(device)
    channels = col.float() % 9 - 4
    tokens = row.float() % 13 - 6
    out = op(activations, packed, scales, channels.to(device), tokens.to(device)).cpu()
    for start in range(0, m, 128):
        idx = pos[start : start + 128]
        words = pattern[:, (idx // 2) % 128].T
        unsigned = (words >> ((idx % 2) * 4)[:, None]) & 15
        signed = (unsigned + 8) % 16 - 8
        weights = signed.float() * (2.0 ** scale_code[:, idx // 128].T)
        ref = weights * channels[None, :] * tokens[start : start + 128, None]
        torch.testing.assert_close(out[start : start + 128], ref.bfloat16(), atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (129, 7168, 18432),
        (144, 7168, 18432),
        (257, 7168, 18432),
        (272, 7168, 18432),
        (385, 7168, 18432),
        (400, 7168, 18432),
        (129, 8192, 28672),
        (144, 8192, 28672),
        (257, 8192, 28672),
        (272, 8192, 28672),
        (257, 18432, 7168),
        (272, 18432, 7168),
    ],
)
def test_w4a8_medium_direct_boundaries(m, n, k):
    """Cover the clipped last row and the last full row of each direct tile."""
    _check_w4a8_scales(m, n, k)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("n", "k"),
    [
        (576, 7168),
        (2112, 7168),
        (7168, 16384),
        (4096, 7168),
        (24576, 1536),
        (32768, 512),
        (4096, 16384),
    ],
)
def test_fp8_scale_grid_preserves_every_bit(n, k):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend FP32 scale transpose")
    from tileops._kernels.ascend.gemm.fp8 import (
        _BLOCK_GRID_WIDTH,
        _VECTOR_SCALES,
        _blocked_scale_grid,
        _vector_scale_grid,
    )

    groups = k // 128
    shape = (4096, n, k) if (4096, n, k) in _VECTOR_SCALES else (128, n, k)
    raw = (torch.arange(n * groups, dtype=torch.int64) * 2654435761).int().reshape(n, groups)
    raw.reshape(-1)[:6] = torch.tensor(
        [0, -2147483648, 2143289345, 2139095040, -8388608, 1], dtype=torch.int32
    )
    # The long activation grid has one scale row per token.
    pad = 8 if (n, k) == (4096, 16384) else _VECTOR_SCALES[shape]
    # Exercise both sides of each 64-row boundary with non-finite
    # payloads, subnormals, and signed zero in alternating scale groups.
    raw[63::64, ::2] = -2147483648
    raw[64::64, 1::2] = 2143289345
    raw[-1, ::2] = 1
    fn = _vector_scale_grid(n, groups, pad)
    actual = fn(raw.npu().view(torch.float32)).view(torch.int32).cpu()
    padded = -(-n // 256) * 256
    expected = torch.zeros((groups, padded), dtype=torch.int32)
    expected[:, :n] = raw.T
    assert torch.equal(actual, expected)
    if (n, groups) in _BLOCK_GRID_WIDTH:
        blocked = _blocked_scale_grid(n, groups, pad)
        result = blocked(raw.npu().view(torch.float32)).view(torch.int32).cpu()
        assert torch.equal(result, expected)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k", "out_dtype"),
    [
        (64, 6144, 4096, "bfloat16"),
        (128, 6144, 4096, "bfloat16"),
        (1, 10240, 8192, "bfloat16"),
        (64, 10240, 8192, "bfloat16"),
        (1, 8192, 28672, "bfloat16"),
        (64, 8192, 28672, "bfloat16"),
        (1, 8192, 29568, "bfloat16"),
        (64, 8192, 29568, "bfloat16"),
        (1, 3584, 18944, "bfloat16"),
        (64, 3584, 18944, "bfloat16"),
        (64, 4096, 14336, "float16"),
        (1, 4096, 14336, "bfloat16"),
        (64, 4096, 14336, "bfloat16"),
    ],
)
def test_long_int8_decode_boundaries(m, n, k, out_dtype):
    """Cover both edges of every K32 slice with signed, exactly scaled products."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend INT8 decode")
    from tileops.gemm import GEMMINT8W8A8FwdOp

    dtype = getattr(torch, out_dtype)
    g = torch.Generator().manual_seed(29568 + m)
    pos = torch.arange(0, k, 32)
    pos = torch.stack((pos, pos + 31), dim=1).flatten()
    x = torch.randint(-8, 9, (m, len(pos)), dtype=torch.int8, generator=g)
    y = torch.randint(-8, 9, (n, len(pos)), dtype=torch.int8, generator=g)
    x[:, 0], x[:, -1] = -128, 127
    y[::2, 0], y[1::2, -1] = 127, -128
    a = torch.zeros((m, k), dtype=torch.int8)
    b = torch.zeros((n, k), dtype=torch.int8)
    a[:, pos] = x
    b[:, pos] = y
    sa = (torch.arange(m).remainder(7) - 3).float().reshape(m, 1) * 0.5
    sb = (torch.arange(n).remainder(9) - 4).float().reshape(1, n) * 0.25
    # With fewer than 2048 terms of magnitude <=64 plus two extreme
    # products, every partial sum is exactly representable in FP32.
    expected = ((x.float() @ y.float().T) * sa * sb).to(dtype)
    actual = GEMMINT8W8A8FwdOp(out_dtype=dtype)(a.npu(), b.npu(), sa.npu(), sb.npu())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.smoke
def test_masked_expert_activation_stripes():
    """Verify signed products on both sides of 64 live rows and preserve masked storage."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend masked BF16 projection")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMFwdOp

    e, m, n, k = 32, 128, 4096, 7168
    op = MoEGroupedGEMMFwdOp(layout=MaskedLayoutSpec(max_m=m))
    rows = torch.arange(e * m)
    pos = (rows * 379 + 127) % k
    pos[::128] = 0
    pos[63::128] = k - 1
    pos[64::128] = 128
    signs = (rows % 2 * 2 - 1).bfloat16()
    a = torch.zeros((e * m, k), dtype=torch.bfloat16)
    a[rows, pos] = signs
    a = a.reshape(e, m, k).npu()
    channel = torch.arange(n)
    table = ((torch.arange(127)[:, None] * 5 + torch.arange(k)[None, :] * 7) % 31 - 15).bfloat16()
    b = torch.empty((e, n, k), dtype=torch.bfloat16, device=a.device)
    ids = (channel * 3 + channel // 512 + torch.arange(e)[:, None] * 17) % 127
    for g in range(e):
        b[g].copy_(table.index_select(0, ids[g]))
    sizes = torch.tensor(
        [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 97, 126, 127, 128] * 2, dtype=torch.int32
    )
    for counts in (sizes, sizes.flip(0)):
        out = torch.full((e, m, n), float("nan"), dtype=a.dtype, device=a.device)
        ret = op(a, b, counts.npu(), out=out)
        assert ret.data_ptr() == out.data_ptr()
        actual = ret.cpu()
        for g, live in enumerate(counts.tolist()):
            sl = slice(g * m, g * m + live)
            want = table[ids[g][None, :], pos[sl, None]] * signs[sl, None]
            torch.testing.assert_close(actual[g, :live], want, rtol=0, atol=0)
            assert torch.isnan(actual[g, live:]).all()


@pytest.mark.smoke
@pytest.mark.parametrize("gated", [False, True])
def test_biased_expert_weight_stripes(gated):
    _check_biased_expert_stripes(4096, 32, gated)


@pytest.mark.smoke
def test_biased_expert_wide_down_stripes():
    _check_biased_expert_stripes(16384, 128, False)


@pytest.mark.smoke
def test_biased_expert_wide_gate_stripes():
    _check_biased_expert_stripes(16384, 128, True)


@pytest.mark.smoke
@pytest.mark.parametrize("m,e", [(4096, 32), (16384, 128)])
@pytest.mark.parametrize("gated", [False, True])
def test_biased_expert_output_rows(m, e, gated):
    cut = 48 if gated else 80
    counts = [0, 1, 127, 128, 129, 255, 256, 257]
    for boundary in (cut // 2, cut, cut + (128 - cut) // 2):
        counts.extend((boundary - 1, boundary, boundary + 1))
    _check_biased_expert_stripes(m, e, gated, counts)


@pytest.mark.smoke
@pytest.mark.parametrize(("m", "e"), [(4096, 32), (16384, 128)])
def test_biased_expert_in_place_down(m, e):
    """Cover both sides of the 24/48/88-row cuts and the final 32-column mask."""
    counts = [0, 1, 23, 24, 25, 47, 48, 49, 87, 88, 89, 127, 128, 129, 255, 256, 257]
    _check_biased_expert_stripes(m, e, False, counts)


@pytest.mark.smoke
def test_biased_expert_in_place_gate():
    """Check repeated output reuse with empty experts and nonuniform final stripes."""
    counts = [0, 1, 23, 24, 25, 47, 48, 49, 87, 88, 89, 127, 128, 129, 255, 256, 257] * 7
    _check_biased_expert_stripes(16384, 128, True, counts)


@pytest.mark.smoke
@pytest.mark.parametrize("m,e", [(4096, 32), (16384, 128)])
def test_gate_weight_prefetch_expert_transitions(m, e):
    # The first eight row tiles give each core three jobs. The next
    # expert is empty, then 513 rows give some cores two jobs and
    # others only one. The two L1 indices must stay in step on both
    # sides of each transfer even when expert ownership changes.
    counts = [1024, 0, 513, 0, 1024, 127, 129, 256, 1, 0, 15, 16, 17]
    _check_biased_expert_stripes(m, e, True, counts)


def _check_biased_expert_stripes(m, e, gated, counts=None):
    """Check every output column across both weight stripe boundaries and K planes."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend mixed GEMM weight loader")
    from tileops.moe import ContiguousLayoutSpec, MoEGroupedGEMMFwdOp

    k = 2880
    n = 5760 if gated else 2880
    if counts is None:
        counts = [
            0,
            1,
            31,
            32,
            33,
            47,
            48,
            49,
            63,
            64,
            65,
            79,
            80,
            81,
            95,
            96,
            97,
            127,
            128,
            129,
            257,
        ]
    counts += [0] * (e - 1 - len(counts))
    counts.append(m - sum(counts))
    ends = torch.tensor(counts).cumsum(0, dtype=torch.int32)
    rows = torch.arange(m)
    pos = (rows * 137 + 191) % k
    signs = (rows % 2 * 2 - 1).bfloat16()
    a = torch.zeros((m, k), dtype=torch.bfloat16)
    a[rows, pos] = signs
    a = a.npu()
    channel = torch.arange(n)
    ids = (channel * 7 + channel // 16 + torch.arange(e)[:, None] * 19) % 127
    bias = ((ids % 5) - 2).bfloat16()
    table = ((torch.arange(127)[:, None] * 5 + torch.arange(k)[None, :] * 7) % 19 - 9).bfloat16()
    if gated:
        # Use +/-1 gates to avoid any near-boundary rounding from the exponential.
        bias[:, ::2] = 0
        ids[:, ::2] %= 2
        table[:2] = (torch.arange(k)[None, :] + torch.arange(2)[:, None]) % 2 * 2 - 1
    b = torch.empty((e, n, k), dtype=a.dtype, device=a.device)
    for g in range(e):
        b[g].copy_(table.index_select(0, ids[g]))
    op = MoEGroupedGEMMFwdOp(
        layout=ContiguousLayoutSpec.tight_physical_psum(), activation="swigluoai" if gated else None
    )
    out = torch.full((m, k), float("nan"), dtype=a.dtype, device=a.device)
    ret = op(a, b, ends.npu(), bias=bias.npu(), out=out)
    assert ret.data_ptr() == out.data_ptr()
    actual = ret.cpu()
    for g, end in enumerate(ends.tolist()):
        for lo in range(end - counts[g], end, 128):
            sl = slice(lo, min(lo + 128, end))
            value = table[ids[g][None, :], pos[sl, None]].float() * signs[sl, None] + bias[g]
            if gated:
                gate = value[:, ::2]
                value = gate * torch.sigmoid(1.702 * gate) * (1 + value[:, 1::2].clamp(-7, 7))
            torch.testing.assert_close(actual[sl], value.bfloat16(), rtol=0, atol=0)


@pytest.mark.smoke
def test_w4a8_direct_register_table():
    """Cover all FP8 scale codes and signed W4 values in direct byte order."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).vector_core_num != 64:
        pytest.skip("Ascend 64-vector W4A8 register lookup")
    import tilelang
    import tilelang.ascend.language as T

    from tileops._kernels.ascend.gemm.w4a8_stream import _direct_register_table

    @T.prim_func
    def test(D: T.Tensor((1, 4096), "uint8")):
        with T.Kernel(1) as core:
            table = T.alloc_shared((4096,), "uint8")
            _direct_register_table(table)
            T.copy(table, D[core, :])

    def magnitude(code):
        # E4M3 represented in integer units of 2**-9.
        exponent, fraction = divmod(code, 8)
        return fraction if not exponent else (8 + fraction) << (exponent - 1)

    sizes = [magnitude(code) for code in range(128)]

    def product(code, nibble):
        if code % 128 == 127:
            return 127
        weight = nibble if nibble < 8 else nibble - 16
        target = abs(weight) * sizes[code % 128]
        nearest = min(range(128), key=lambda x: (abs(target - sizes[x]), x % 2))
        if nearest == 127:
            return 127
        return nearest | ((code & 128) ^ (128 if weight < 0 else 0))

    ref = torch.tensor(
        [[product(code, q) for code in range(256) for q in range(16)]], dtype=torch.uint8
    )
    fn = tilelang.compile(
        test,
        target="ascend",
        out_idx=[],
        pass_configs={"tl.enable_fast_math": False, "tl.disable_shared_memory_reuse": True},
    )
    for fill in (0, 255):
        out = torch.full_like(ref, fill, device=device)
        fn(out)
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (384, 7168, 18432),
        (577, 7168, 18432),
        (513, 8192, 28672),
        (129, 8192, 28672),
        (193, 8192, 28672),
        (513, 7168, 18432),
        (576, 7168, 18432),
    ],
)
def test_w4a8_serial_panel_scales(m, n, k):
    _check_w4a8_scales(m, n, k)


@pytest.mark.smoke
@pytest.mark.parametrize("m", [1, 17, 32, 33, 48, 49, 64])
def test_w4a8_four_column_waves(m):
    _check_w4a8_scales(m, 28672, 8192)


@pytest.mark.smoke
@pytest.mark.parametrize("m", [1, 17, 32, 33, 48, 49, 64])
def test_w4a8_single_column_wave(m):
    _check_w4a8_scales(m, 8192, 28672)


@pytest.mark.smoke
@pytest.mark.parametrize(("n", "k"), [(5120, 25600), (4096, 14336)])
def test_affine_w4a16_k_pairs_at_nibble_and_tile_boundaries(n, k):
    """Sample K64 boundaries, all group pairs and the final byte."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_name(device.index) != "Ascend950DT_9582":
        pytest.skip("Ascend 9582 paired K groups")
    from tileops.gemm import GEMMW4A16FwdOp

    op = GEMMW4A16FwdOp()
    m = 128
    col = torch.arange(n)[:, None]
    group = torch.arange(k // 128)
    byte = torch.arange(k // 2).byte()
    packed = byte[None, :] * 37 + (col * 17).byte()
    weight = op.repack(packed.to(device))
    scale = (((col + group) % 5) - 2).half() / 16
    zero = ((col * 3 + group * 5) % 16).byte()
    row = torch.arange(m)
    offsets = torch.tensor([0, 1, 62, 63, 64, 65, 126, 127, 128, 129, 190, 191, 192, 193, 254, 255])
    pos = torch.stack(
        [
            row % (k // 256) * 256 + offsets[row % 16],
            (row * 37 % (k // 256)) * 256 + offsets[(row + 9) % 16],
            k - 1 - row % 128,
        ],
        dim=1,
    )
    # Accumulate repeated input positions exactly in both references.
    signs = torch.tensor([1.0, -1.0, 2.0]).expand(m, -1)
    a = torch.zeros((m, k))
    a.scatter_add_(1, pos, signs)
    expected = torch.zeros((m, n))
    for j in range(3):
        ix = pos[:, j]
        q = ((packed[:, ix // 2].long() >> ((ix % 2) * 4)) & 15).float()
        decoded = (q - zero[:, ix // 128].float()) * scale[:, ix // 128].float()
        expected += signs[:, j, None] * decoded.T
    out = op(a.half().to(device), weight, scale.to(device), zero.to(device))
    torch.testing.assert_close(out.cpu(), expected.half(), atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 7168, 18432),
        (16, 7168, 18432),
        (17, 7168, 18432),
        (32, 7168, 18432),
        (33, 7168, 18432),
        (48, 7168, 18432),
        (49, 7168, 18432),
        (64, 7168, 18432),
        (65, 7168, 18432),
        (80, 7168, 18432),
        (81, 7168, 18432),
        (96, 7168, 18432),
        (97, 7168, 18432),
        (112, 7168, 18432),
        (113, 7168, 18432),
        (128, 7168, 18432),
        (1, 18432, 7168),
        (16, 18432, 7168),
        (17, 18432, 7168),
        (32, 18432, 7168),
        (33, 18432, 7168),
        (48, 18432, 7168),
        (49, 18432, 7168),
        (64, 18432, 7168),
        (65, 8192, 28672),
        (80, 8192, 28672),
        (81, 8192, 28672),
        (65, 18432, 7168),
        (80, 18432, 7168),
        (81, 18432, 7168),
    ],
)
def test_w4a8_decode_projection_boundaries(m, n, k):
    _check_w4a8_scales(m, n, k)


@pytest.mark.smoke
@pytest.mark.parametrize("per_row", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp8_shifted_tail_column_values(per_row, dtype):
    _check_fp8_shifted_tail(4096, per_row, dtype)


@pytest.mark.smoke
@pytest.mark.parametrize("per_row", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp8_decode_tail_column_values(per_row, dtype):
    _check_fp8_shifted_tail(128, per_row, dtype)


def _check_fp8_shifted_tail(m, per_row, dtype):
    # Distinguish columns within the final scale block, including the
    # last 64 values of the final 128- or 256-column window.
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend block-scaled FP8")
    from tileops.gemm import GEMMFP8FwdOp

    n, k = 2112, 7168
    groups = k // 128
    row = torch.arange(m) % 5 - 2
    col = torch.arange(n) % 13 - 6
    a = row[:, None].expand(m, k).contiguous().to(torch.float8_e4m3fn).npu()
    b = col[:, None].expand(n, k).contiguous().to(torch.float8_e4m3fn).npu()
    sa = torch.zeros((m, groups), dtype=torch.float32)
    sa[:, -1] = 1
    factors = (torch.arange(n if per_row else -(-n // 128)) % 7 - 3).float()
    sb = factors[:, None].expand(-1, groups).contiguous()
    if not per_row:
        factors = factors.repeat_interleave(128)[:n]
    expected = (row[:, None] * (col * factors)[None, :] * 128).to(dtype)
    actual = GEMMFP8FwdOp(out_dtype=dtype)(a, b, sa.npu(), sb.npu())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("per_row", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("n", "k"), [(32768, 512), (24576, 1536), (7168, 2048), (7168, 16384), (4096, 7168)]
)
def test_fp8_short_pair_cancellation(per_row, dtype, n, k):
    # Rounding 4096 + 1 to BF16 or FP16 before subtracting 4096 loses one.
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend short FP8 projection")
    from tileops.gemm import GEMMFP8FwdOp

    m = 4096
    a = torch.full((m, k), 0x38, dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
    b = torch.full((n, k), 0x38, dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
    signs = (1 - 2 * (torch.arange(m) % 2)).float()
    columns = (1 - 2 * (torch.arange(n if per_row else n // 128) % 2)).float()
    factors = torch.zeros(k // 128)
    factors[:2] = torch.tensor([32.0, 1.0 / 128])
    factors[-2:] = torch.tensor([-32.0, 2.0 / 128])
    sa = signs[:, None] * factors
    sb = columns[:, None].expand(-1, k // 128).contiguous()
    actual = GEMMFP8FwdOp(out_dtype=dtype)(a, b, sa.npu(), sb.npu())
    if not per_row:
        columns = columns.repeat_interleave(128)
    for first in range(0, m, 256):
        expect = (3 * signs[first : first + 256, None] * columns[None, :]).to(dtype)
        torch.testing.assert_close(actual[first : first + 256].cpu(), expect, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("per_row", [False, True])
def test_fp8_k512_panel_positions(per_row):
    """Use a different nonzero at each K128 group and vary both N panels."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend FP8 panel transfers")
    from tileops.gemm import GEMMFP8FwdOp

    m, n, k = 4096, 32768, 512
    rows = torch.arange(m)[:, None]
    cols = torch.arange(n)[:, None]
    groups = torch.arange(4)[None, :]
    # E4M3 encodes 1, 2, 4, 8 at 0x38, 0x40, 0x48, 0x50.
    positions = 128 * groups + (13 * cols + cols // 64 + 17 * groups) % 128
    b = torch.zeros((n, k), dtype=torch.uint8)
    b[cols, positions] = (0x38 + 8 * groups).byte()
    powers = (rows + rows // 64 + torch.arange(k)[None, :]) % 3
    a = (0x38 + 8 * powers).byte()
    sa = ((rows + 3 * groups) % 5 - 2).float()
    scale_rows = n if per_row else n // 128
    sb = ((torch.arange(scale_rows)[:, None] + groups) % 3 - 1).float()
    actual = GEMMFP8FwdOp(out_dtype=torch.bfloat16)(
        a.npu().view(torch.float8_e4m3fn), b.npu().view(torch.float8_e4m3fn), sa.npu(), sb.npu()
    )
    # All terms and their sum fit exactly in BF16. Compare all output
    # positions without allocating a second full output on the device.
    channel = sb if per_row else sb.repeat_interleave(128, dim=0)
    terms = ((1 << powers).float() * sa.repeat_interleave(128, dim=1)).npu()
    factors = (channel * (1 << groups)).npu()
    indices = positions.npu()
    for first in range(0, m, 256):
        x = terms[first : first + 256]
        expected = torch.zeros((256, n), dtype=torch.float32, device="npu")
        for g in range(4):
            expected += x.index_select(1, indices[:, g].contiguous()) * factors[:, g]
        torch.testing.assert_close(actual[first : first + 256], expected.bfloat16(), atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (257, 7168, 18432),
        (193, 8192, 28672),
        (192, 7168, 18432),
        (385, 7168, 18432),
        (129, 18432, 7168),
        (257, 18432, 7168),
        (128, 7168, 2304),
        (129, 7168, 2304),
        (160, 7168, 2304),
        (161, 7168, 2304),
        (192, 7168, 2304),
        (193, 7168, 2304),
        (256, 7168, 2304),
        (129, 8192, 3584),
        (256, 8192, 3584),
        (513, 18432, 7168),
    ],
)
def test_w4a8_stripe_source_pitch(m, n, k):
    """Select a different K column on each row across both output stripes."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend two-stripe W4A8 projection")
    from tileops.gemm import GEMMW4A8FwdOp

    op = GEMMW4A8FwdOp()
    rows = torch.arange(m)
    positions = (rows * 97 + 13) % k
    x = torch.zeros((m, k), dtype=torch.uint8)
    x[rows, positions] = 0x38
    groups = torch.arange(k // 128)
    columns = torch.arange(n)[:, None]
    codes = (columns * 3 + groups * 5) % 16
    packed = (codes * 17).byte().repeat_interleave(64, dim=1)
    scales = ((groups + columns) % 3 - 1).float()
    activation = x.to(device).view(torch.float8_e4m3fn)
    b = op.repack(packed.to(device))
    actual = op(
        activation,
        b,
        scales.to(torch.float8_e4m3fn).to(device),
        torch.ones(n, device=device),
        torch.ones(m, device=device),
    )
    weights = torch.where(codes < 8, codes, codes - 16) * scales
    expected = weights[:, positions // 128].T.bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [(385, 7168, 18432), (257, 8192, 28672), (129, 18432, 7168), (257, 18432, 7168)],
)
def test_w4a8_cross_wave_groups(m, n, k):
    """Probe both sides of each wave's K prefix and both packed nibbles."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend multi-wave W4A8 projection")
    from tileops.gemm import GEMMW4A8FwdOp

    op = GEMMW4A8FwdOp()
    groups = torch.arange(k // 128)
    channels = torch.arange(n)
    wave = channels // (n // (3 if n == 18432 else 2))
    code = (channels[:, None] * 3 + groups * 7 + wave[:, None] * 5) % 16
    high = (code + 7) % 16
    packed = (code + 16 * high).byte().repeat_interleave(64, dim=1)
    weights = op.repack(packed.to(device))
    scales = ((groups + channels[:, None] * 3) % 5 - 2).float()
    token = ((torch.arange(m) % 2) * 2 - 1).float()
    channel = (wave * 2 - 1).float()
    rows = torch.arange(m)
    # Odd and even positions in every K group, including the last group.
    for flip in (0, 1):
        pos = (rows % (k // 128)) * 128 + ((rows + flip) % 2)
        a = torch.zeros((m, k), dtype=torch.uint8)
        a[rows, pos] = 0x38
        want = torch.where((pos % 2).bool(), high[:, pos // 128], code[:, pos // 128])
        want = (torch.where(want < 8, want, want - 16) * scales[:, pos // 128]).T
        got = op(
            a.to(device).view(torch.float8_e4m3fn),
            weights,
            scales.to(torch.float8_e4m3fn).to(device),
            channel.to(device),
            token.to(device),
        )
        torch.testing.assert_close(
            got.cpu(), (want * token[:, None] * channel).bfloat16(), rtol=0, atol=0
        )


@pytest.mark.smoke
def test_fp8_joint_scale_grid_bits():
    """Check both final 64-row tiles with signed zeros, NaNs and subnormals."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend joint FP32 scale transpose")
    from tileops._kernels.ascend.gemm.fp8 import _joint_scale_grid

    inputs = []
    for rows in (4096, 7168):
        raw = (
            (torch.arange(rows * 128, dtype=torch.int64) * 2654435761 + rows)
            .int()
            .reshape(rows, 128)
        )
        raw[-64:, :6] = torch.tensor(
            [0, -2147483648, 2143289345, 2139095040, -8388608, 1], dtype=torch.int32
        )
        inputs.append(raw)
    outputs = _joint_scale_grid()(*(x.to(device).view(torch.float32) for x in inputs))
    assert len(outputs) == 2
    for src, dst in zip(inputs, outputs, strict=True):
        assert torch.equal(dst.view(torch.int32).cpu(), src.T)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (385, 7168, 18432),
        (257, 8192, 28672),
        (577, 7168, 18432),
        (384, 7168, 18432),
        (257, 7168, 18432),
        (128, 7168, 18432),
        (193, 7168, 18432),
        (97, 7168, 18432),
        (129, 7168, 18432),
        (192, 7168, 18432),
        (256, 7168, 18432),
        (513, 8192, 28672),
        (128, 7168, 2304),
        (129, 7168, 2304),
        (160, 7168, 2304),
        (161, 7168, 2304),
        (192, 7168, 2304),
        (193, 7168, 2304),
        (256, 7168, 2304),
        (129, 8192, 3584),
        (256, 8192, 3584),
        (513, 7168, 18432),
        (576, 7168, 18432),
        (129, 18432, 7168),
        (257, 18432, 7168),
        (513, 18432, 7168),
    ],
)
def test_w4a8_activation_lane_edges(m, n, k):
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core W4A8")
    from tileops.gemm import GEMMW4A8FwdOp

    # Different signed activations in all rows. Rotate the selected byte
    # across all eight NZ planes, both nibbles, and the first and last K tiles.
    op = GEMMW4A8FwdOp()
    rows = torch.arange(m)
    ch = torch.arange(n)
    pos = (rows % 8) * 32 + ((rows // 8) % 32)
    pos += torch.where((rows % 3) == 0, k - 256, torch.where((rows % 3) == 1, 256, 0))
    signs = (1 - (rows % 2) * 2).float()
    a = torch.zeros((m, k), dtype=torch.uint8)
    a[rows, pos] = torch.where(signs > 0, 56, 184).byte()
    lut = (torch.arange(k // 2)[None, :] * 7 + torch.arange(16)[:, None]) % 16
    packed = (lut + 16 * ((lut + 3) % 16)).byte()[ch % 16]
    grid = ((torch.arange(k // 128)[None, :] + ch[:, None]) % 3 - 1).float()
    result = op(
        a.to(device).view(torch.float8_e4m3fn),
        op.repack(packed.to(device)),
        grid.to(torch.float8_e4m3fn).to(device),
        torch.ones(n, device=device),
        torch.ones(m, device=device),
    )
    selected = packed[:, pos // 2].int()
    code = torch.where((pos % 2).bool(), selected >> 4, selected & 15)
    expected = (torch.where(code >= 8, code - 16, code) * grid[:, pos // 128] * signs).T
    torch.testing.assert_close(result.cpu(), expected.bfloat16(), atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("split_edges", [False, True])
def test_moe_prefill_gate_weight_lanes(split_edges):
    """Trace individual K lanes through both projections and uneven experts."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core gated prefill")
    from tileops.moe import ContiguousLayoutSpec, MoEGroupedGEMMFwdOp

    m, e, k, n = 32768, 256, 7168, 2048
    counts = [0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 0, 513]
    if split_edges:
        counts = [
            0,
            31,
            32,
            33,
            63,
            64,
            65,
            79,
            80,
            81,
            95,
            96,
            97,
            111,
            112,
            113,
            127,
            128,
            129,
            191,
            192,
            193,
        ]
    counts += [128] * (e - 2 - len(counts)) + [0]
    counts += [m - sum(counts)]
    assert min(counts) >= 0 and len(counts) == e and sum(counts) == m
    ends = torch.tensor(counts).cumsum(0, dtype=torch.int32)
    rows = torch.arange(m)
    pos = (rows * 131 + 127) % k
    a = torch.zeros((m, k), dtype=torch.bfloat16)
    a[rows, pos] = 1
    a = a.to(device)
    code = torch.arange(2 * n)
    ids = (torch.arange(e)[:, None] * 17 + code * 7 + code // 128) % 61
    ids[:, :n] = 61 + (ids[:, :n] % 2)
    table = ((torch.arange(63)[:, None] * 3 + torch.arange(k)[None, :] * 5) % 31 - 15).bfloat16()
    # At 32 and 64 the FP32 sigmoid rounds to one exactly.
    table[61:] = 32 * (1 + (torch.arange(k)[None, :] + torch.arange(2)[:, None]) % 2)
    b = torch.empty((e, 2 * n, k), dtype=a.dtype, device=device)
    for g in range(e):
        b[g].copy_(table.index_select(0, ids[g]))
    op = MoEGroupedGEMMFwdOp(
        layout=ContiguousLayoutSpec.tight_physical_psum(), activation="silu_and_mul"
    )
    out = torch.full((m, n), float("nan"), dtype=a.dtype, device=device)
    ret = op(a, b, ends.to(device), out=out)
    assert ret.data_ptr() == out.data_ptr()
    actual = ret.cpu()
    begin = 0
    for g, end in enumerate(ends.tolist()):
        if begin < end:
            weights = table[ids[g][None, :], pos[begin:end, None]]
            expected = weights[:, :n] * weights[:, n:]
            torch.testing.assert_close(actual[begin:end], expected, rtol=0, atol=0)
        begin = end


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "k", "dst"),
    [(32768, 7168, torch.bfloat16), (4096, 2048, torch.bfloat16), (4096, 2048, torch.float32)],
)
def test_moe_weight_prefix_boundaries(m, k, dst):
    """Exercise all 512 columns including both transitions between producers."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core mixed projection")
    from tileops.moe import ContiguousLayoutSpec, MoEGroupedGEMMFwdOp

    e = 256
    n = 4096 if k == 7168 else 7168
    counts = [0, 1, 15, 16, 17, 127, 128, 129, 0, 256, 257]
    counts += [m // e] * (e - len(counts) - 64)
    counts += [0] * 63
    counts += [m - sum(counts)]
    assert len(counts) == e and sum(counts) == m and min(counts) >= 0
    ends = torch.tensor(counts).cumsum(0, dtype=torch.int32)
    rows = torch.arange(m)
    pos = (rows * 73 + 127) % k
    a = torch.zeros((m, k), dtype=torch.bfloat16)
    signs = (1 - 2 * (rows % 2)).bfloat16()
    a[rows, pos] = signs
    a = a.to(device)
    col = torch.arange(n)
    ids = (torch.arange(e)[:, None] * 19 + col * 7 + col // 16) % 127
    table = ((torch.arange(127)[:, None] * 5 + torch.arange(k)[None, :] * 17) % 61 - 30).bfloat16()
    b = torch.empty((e, n, k), device=device, dtype=a.dtype)
    for g in range(e):
        b[g].copy_(table.index_select(0, ids[g]))
    op = MoEGroupedGEMMFwdOp(
        layout=ContiguousLayoutSpec.tight_physical_psum(),
        out_dtype=None if dst == torch.bfloat16 else dst,
    )
    out = torch.full((m, n), float("nan"), device=device, dtype=dst)
    result = op(a, b, ends.to(device), out=out)
    assert result.data_ptr() == out.data_ptr()
    actual = result.cpu()
    first = 0
    for g, end in enumerate(ends.tolist()):
        for r in range(first, end, 256):
            sl = slice(r, min(r + 256, end))
            expected = table[ids[g][None, :], pos[sl, None]] * signs[sl, None]
            torch.testing.assert_close(actual[sl], expected.to(dst), atol=0, rtol=0)
        first = end


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("n", "k", "m"),
    [
        (32768, 512, 4096),
        (7168, 2048, 4096),
        (32768, 512, 128),
        (7168, 2048, 128),
        (24576, 1536, 128),
    ],
)
def test_fp8_inline_scale_columns(n, k, m):
    """Select each K128 product separately and check every scale and output position."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend FP8 inline scales")
    from tileops.gemm import GEMMFP8FwdOp

    groups = k // 128
    a = torch.full((m, k), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    b = torch.full((n, k), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    sa = torch.eye(groups, dtype=torch.float32)[torch.arange(m) % groups] / 128
    sb = ((torch.arange(n * groups).reshape(n, groups) * 37) % 1021 - 510).float() / 256
    actual = GEMMFP8FwdOp(out_dtype=torch.bfloat16)(a, b, sa.to(device), sb.to(device))
    for row in range(0, m, 128):
        expected = sb.T[torch.arange(row, row + 128) % groups].to(torch.bfloat16)
        torch.testing.assert_close(actual[row : row + 128].cpu(), expected, atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("per_row", [False, True])
def test_fp8_single_panel_scale_positions(per_row):
    """Make one K128 product nonzero in each row across all 32 column panels."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend FP8 single panel")
    from tileops.gemm import GEMMFP8FwdOp

    m, n, k = 128, 4096, 7168
    groups = k // 128
    a = torch.full((m, k), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    b = torch.full((n, k), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    active = torch.arange(m) % groups
    sa = torch.eye(groups, dtype=torch.float32)[active] / 128
    count = n if per_row else n // 128
    sb = ((torch.arange(count * groups).view(count, groups) * 19) % 251 - 125).float() / 128
    actual = GEMMFP8FwdOp(out_dtype=torch.bfloat16)(a, b, sa.to(device), sb.to(device))
    want = sb.T[active]
    if not per_row:
        want = want.repeat_interleave(128, dim=1)
    torch.testing.assert_close(actual.cpu(), want.bfloat16(), atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("dtype", "has_bias"), [(torch.float16, False), (torch.bfloat16, False), (torch.bfloat16, True)]
)
def test_fp8_tensor_decode_columns(dtype, has_bias):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend tensor-scaled FP8")
    from tileops.gemm import GEMMFP8FwdOp

    m, n, k = 128, 2112, 7168
    row = torch.arange(m) % 9 - 4
    col = torch.arange(n) % 13 - 6
    a = torch.zeros((m, k))
    b = torch.zeros((n, k))
    # Exercise both ends of every K tile and both halves of each vector strip.
    a[:, ::512] = row[:, None]
    a[:, 511::512] = 1
    b[:, ::512] = col[:, None]
    b[:, 511::512] = 2
    bias = (torch.arange(n) % 17 - 8).to(dtype) if has_bias else None
    expected = (row[:, None] * col[None, :] + 2).float() * (k // 512) * (-0.125)
    if has_bias:
        expected += bias.float()
    actual = GEMMFP8FwdOp(out_dtype=dtype)(
        a.to(torch.float8_e4m3fn).npu(),
        b.to(torch.float8_e4m3fn).npu(),
        torch.tensor([[0.5]]).npu(),
        torch.tensor([[-0.25]]).npu(),
        bias.npu() if has_bias else None,
    )
    torch.testing.assert_close(actual.cpu(), expected.to(dtype), rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize(("n", "k"), [(8192, 16384), (7168, 20480), (8192, 81920)])
def test_w4a16_zero_pair_order(n, k):
    _check_w4a16_zero_pairs(1, n, k)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [(1, 8192, 8192), (2, 8192, 8192), (8, 8192, 8192), (1, 4096, 14336), (1, 1024, 8192)],
)
def test_w4a16_decode_weight_width(m, n, k):
    _check_w4a16_zero_pairs(m, n, k)


def _check_w4a16_zero_pairs(m, n, k):
    """Check every pair of group bytes, including transitions between metadata tiles."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_name(device.index) != "Ascend950DT_9582":
        pytest.skip("Ascend 9582 W4A16 decode")
    from tileops.gemm import GEMMW4A16FwdOp

    op = GEMMW4A16FwdOp()
    packed = op.repack(torch.full((n, k // 2), 0x55, dtype=torch.uint8, device=device))
    group = torch.arange(k // 128, dtype=torch.int32)
    col = torch.arange(n, dtype=torch.int32)[:, None]
    zero = ((col + group * 37) % 256).byte()
    scale = (((col + group) % 3) + 1).half() / 256
    a = torch.zeros((m, k), dtype=torch.float16)
    a[:, ::256] = 1
    a[:, 255::256] = -2
    signs = torch.where(torch.arange(m) % 2 == 0, 1, -1).half()
    a *= signs[:, None]
    factors = a[0].view(-1, 128).float().sum(dim=1)
    expected = ((5 - zero.float()) * scale.float() * factors).sum(dim=1).half().view(1, n) * signs[
        :, None
    ]
    actual = op(a.to(device), packed, scale.to(device), zero.to(device))
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.smoke
def test_w4a16_joint_unpack_zero_bytes():
    _check_w4a16_zero_pairs(128, 5120, 25600)


@pytest.mark.smoke
def test_moe_gate_rounds_only_after_up_product():
    """Choose positive and negative gates that expose premature BF16 rounding."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core gated prefill")
    from tileops.moe import ContiguousLayoutSpec, MoEGroupedGEMMFwdOp

    m, experts, k, n = 32768, 256, 7168, 2048
    gate = torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.5, 1.0, 2.0, 3.0]).repeat(n // 8)
    up = torch.tensor([3.0, 7.0, 5.0, 7.0, 3.0, 9.0, 9.0, 11.0]).repeat(n // 8)
    act = gate * torch.sigmoid(gate)
    expected = (act * up).bfloat16()
    assert (expected != (act.bfloat16().float() * up).bfloat16()).all()
    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    x[:, -1] = 1
    weights = torch.zeros((experts, 2 * n, k), dtype=x.dtype, device=device)
    weights[:, :, -1] = torch.cat((gate, up)).bfloat16().to(device)
    ends = torch.arange(1, experts + 1, dtype=torch.int32, device=device) * 128
    op = MoEGroupedGEMMFwdOp(
        layout=ContiguousLayoutSpec.tight_physical_psum(), activation="silu_and_mul"
    )
    actual = op(x, weights, ends)
    torch.testing.assert_close(actual.cpu(), expected.expand(m, n), atol=0, rtol=0)


@pytest.mark.smoke
def test_masked_expert_weight_boundaries():
    """Distinguish consecutive columns across all producers and all 56 K tiles."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core masked projection")
    from tileops.moe import MaskedLayoutSpec, MoEGroupedGEMMFwdOp

    e, m, n, k = 32, 128, 4096, 7168
    op = MoEGroupedGEMMFwdOp(layout=MaskedLayoutSpec(max_m=m))
    counts = torch.tensor([128, 0, 1, 127, 64, 0, 33, 65] * 4, dtype=torch.int32)
    a = torch.zeros((e, m, k), dtype=torch.bfloat16, device=device)
    b = torch.zeros((e, n, k), dtype=torch.bfloat16, device=device)
    sign = (torch.arange(m) % 2 * 2 - 1).bfloat16()
    codes = ((torch.arange(e)[:, None] * 17 + torch.arange(n)[None, :]) % 31 - 15).bfloat16()
    a[:, :, 127::128] = sign[None, :, None].to(device)
    b[:, :, 127::128] = codes[:, :, None].to(device)
    out = torch.full((e, m, n), float("nan"), device=device, dtype=a.dtype)
    got = op(a, b, counts.to(device), out=out)
    assert got.data_ptr() == out.data_ptr()
    got = got.cpu()
    for g, live in enumerate(counts.tolist()):
        expected = (sign[:live, None].float() * codes[g, None, :].float() * 56).bfloat16()
        torch.testing.assert_close(got[g, :live], expected, rtol=0, atol=0)
        assert torch.isnan(got[g, live:]).all()


@pytest.mark.smoke
@pytest.mark.parametrize("dst", [torch.bfloat16, torch.float32])
def test_moe_decode_resident_activation_planes(dst):
    """Use each K index twice, on either side of changes in expert length."""
    device = torch.device(run_device())
    if device.type != "npu" or torch.npu.get_device_properties(device.index).cube_core_num != 32:
        pytest.skip("Ascend 32-core MoE down projection")
    from tileops.moe import ContiguousLayoutSpec, MoEGroupedGEMMFwdOp

    m, e, k, n = 4096, 256, 2048, 7168
    op = MoEGroupedGEMMFwdOp(
        layout=ContiguousLayoutSpec.tight_physical_psum(),
        out_dtype=None if dst == torch.bfloat16 else dst,
    )
    row = torch.arange(m)
    col = torch.arange(n)
    pos = (row * 127 + 31) % k
    x = torch.zeros((m, k), dtype=torch.bfloat16)
    x[row, pos] = 1
    x = x.to(device)
    # Vary the column coefficients so a repeated K32 plane is observable.
    codes = (
        torch.arange(k)[None, :] // 32 * (torch.arange(31)[:, None] + 1)
        + torch.arange(k)[None, :] * 3
    ) % 127 - 63
    table = codes.bfloat16()
    ids = (torch.arange(e)[:, None] + col + col // 512) % 31
    w = torch.empty((e, n, k), device=device, dtype=x.dtype)
    for g in range(e):
        w[g].copy_(table[ids[g]])
    counts = [0, 1, 15, 16, 17, 31, 32, 33, 0, 257] + [16] * 200
    counts += [0] * (255 - len(counts)) + [m - sum(counts)]
    ends = torch.tensor(counts).cumsum(0, dtype=torch.int32)
    output = torch.full((m, n), float("nan"), device=device, dtype=dst)
    y = op(x, w, ends.to(device), out=output)
    assert y.data_ptr() == output.data_ptr()
    y = y.cpu()
    start = 0
    for g, stop in enumerate(ends.tolist()):
        if start < stop:
            expected = table[ids[g][None, :], pos[start:stop, None]]
            torch.testing.assert_close(y[start:stop], expected.to(dst), rtol=0, atol=0)
        start = stop


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("n", "k", "per_row"),
    [
        (2112, 7168, True),
        (4096, 7168, True),
        (7168, 16384, True),
        (7168, 16384, False),
        (24576, 1536, True),
    ],
)
def test_fp8_column_rotation(n, k, per_row):
    """Vary both the weights and their scales across column tile boundaries."""
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend block-scaled FP8")
    from tileops.gemm import GEMMFP8FwdOp

    m = 4096
    groups = k // 128
    rows = torch.arange(m)
    cols = torch.arange(n)
    # One nonzero activation per row selects a different K128 group
    # for each tile and each half of the output row block.
    selected = (rows // 64 * 11 + rows % 64) % groups
    a = torch.zeros((m, k), dtype=torch.uint8)
    a[rows, selected * 128] = 0x38
    signs = (
        (cols[:, None] * 13 + cols[:, None] // 128 * 3 + torch.arange(groups)) % 13 - 6
    ).float()
    b = signs.to(torch.float8_e4m3fn).view(torch.uint8).repeat_interleave(128, dim=1)
    # Vary scales across both rows and K groups. Reusing an earlier window
    # must change the selected value even at the same offset within it.
    sa = ((rows[:, None] + 3 * torch.arange(groups)) % 7 - 3).float()
    channels = n if per_row else -(-n // 128)
    sb = ((torch.arange(channels)[:, None] * 5 + torch.arange(groups) * 7) % 11 - 5).float()
    actual = GEMMFP8FwdOp(out_dtype=torch.bfloat16)(
        a.npu().view(torch.float8_e4m3fn), b.npu().view(torch.float8_e4m3fn), sa.npu(), sb.npu()
    )
    factors = sb if per_row else sb.repeat_interleave(128, dim=0)[:n]
    expected = (signs * factors).T[selected] * sa[rows, selected, None]
    torch.testing.assert_close(actual.cpu(), expected.bfloat16(), rtol=0, atol=0)
