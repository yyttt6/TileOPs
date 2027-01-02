"""Boundary checks for the measured long rows, prime tail and radix windows."""

import pytest
import torch

from workloads.device import run_device


@pytest.fixture
def device():
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend route")
    return run_device()


def test_warp_digit_refinement_adjacent_keys_and_short_windows(device):
    from tileops.attention import TopKSelectFwdOp

    tokens, n, k = 4096, 1024, 512
    ordered = (torch.arange(n, dtype=torch.int32) + 0x3F800000).view(torch.float32)
    input = ordered.view(1, 1, n, 1).expand(1, tokens, n, 1).contiguous()
    # Equal values spanning the boundary, a partial window and a full window
    # of distinct FP32 values sharing the same BF16 representation.
    input[0, 1] = 1.0
    starts = torch.zeros((1, tokens), dtype=torch.int32)
    ends = torch.full_like(starts, n)
    starts[0, 2] = 99
    ends[0, 2] = 610
    starts[0, 3] = n
    op = TopKSelectFwdOp(top_k=k, fill_value=-1)
    result = (
        op(input.to(device), starts.to(device), ends.to(device))
        .cpu()
        .reshape(tokens, k)
        .sort()
        .values
    )
    ref = torch.arange(n - k, n, dtype=torch.int32)
    assert torch.equal(result[0], ref)
    assert torch.equal(result[4:], ref.expand(tokens - 4, k))
    assert result[1].unique().numel() == k and result[1].min() >= 0 and result[1].max() < n
    assert result[2, 0] == -1 and torch.equal(
        result[2, 1:], torch.arange(99, 610, dtype=torch.int32)
    )
    assert (result[3] == -1).all()


def test_segmented_prefix_carries(device):
    from tileops.reduction import CumsumFwdOp

    n = 65536
    x = (torch.arange(8 * n).reshape(8, n) % 15 - 7).float()
    x[:, 8191::8192] += 13
    x[:, 8192::8192] -= 11
    actual = CumsumFwdOp(dim=-1)(x.to(device))
    assert torch.equal(actual.cpu(), x.cumsum(-1))


def test_fp16_prime_division_tail(device):
    from tileops.elementwise import DivFwdOp

    n = 1_000_003
    x = (torch.arange(n) % 83 - 41).half()
    other = torch.tensor([1.0, -2.0, 4.0, 0.5], dtype=torch.float16).repeat(n // 4 + 1)[:n]
    x[-3:] = torch.tensor([-0.0, -10.0, 5.0], dtype=torch.float16)
    got = DivFwdOp()(x.to(device), other.to(device)).cpu()
    assert torch.equal(got.view(torch.int16), (x / other).view(torch.int16))


@pytest.mark.parametrize("heads", [32, 64])
def test_state_dma_suppresses_negative_slots_and_keeps_unselected_rows(device, heads):
    from tileops._kernels.ascend.linear_attention.pool_io import read_state, write_state

    # Use the same launch grid as decode, with holes in the middle of a wave.
    shape = 67, heads, 128, 128
    original = torch.arange(shape[0] * heads, device=device, dtype=torch.float32).view(
        67, heads, 1, 1
    )
    pool = original.expand(*shape).contiguous()
    slots = torch.arange(64, dtype=torch.int64).flip(0) + 2
    slots[::5] = -1
    selection = slots.to(device)
    gathered = read_state(pool, selection)
    expected = original.index_select(0, selection.clamp_min(0))
    expected.masked_fill_((selection < 0)[:, None, None, None], 0)
    assert torch.equal(gathered, expected.expand_as(gathered))
    write_state(pool, selection, gathered + 1.0)
    changed = torch.zeros(67, dtype=torch.float32)
    changed[slots[slots >= 0]] = 1.0
    final = original + changed.to(device).view(67, 1, 1, 1)
    assert torch.equal(pool, final.expand_as(pool))


def test_single_row_nucleus_keeps_tied_probabilities(device):
    from tileops.sampling import TopKTopPMaskFwdOp

    op = TopKTopPMaskFwdOp()
    x = torch.zeros((1, 128256), device=device, dtype=torch.bfloat16)
    # Two well-separated probability levels with a tie across each boundary.
    x[:, :2048] = 8.0
    p = torch.tensor([0.50], device=device)
    for prob, kept in [(0.5, 2048), (1.0, 128256), (0.0, 0), (0.999, 128256)]:
        p.fill_(prob)
        got = op(x, top_p=p)
        assert torch.equal(got[:, :kept], x[:, :kept])
        assert torch.isneginf(got[:, kept:]).all()


def test_nsa_decode_reuses_live_block_ids_and_counts(device):
    from tileops.attention import NSAVarlenFwdOp

    length = 262144
    op = NSAVarlenFwdOp(block_size=4, is_causal=True)
    q = torch.zeros((1, 24, 256), dtype=torch.bfloat16, device=device)
    k = torch.zeros((length, 2, 256), dtype=q.dtype, device=device)
    v = torch.zeros_like(k)
    v[:4] = 1
    v[-4:] = 4
    ids = torch.full((1, 2, 513), -1, dtype=torch.int32, device=device)
    count = torch.tensor([[2, 0]], device=device, dtype=torch.int32)
    qptr = torch.tensor([0, 1], device=device, dtype=torch.int32)
    tokens = torch.tensor([[0, 0]], device=device, dtype=torch.int32)
    kptr = torch.tensor([0, length], device=device, dtype=torch.int32)
    ids[:, :, :3] = torch.tensor([0, length // 4, 0], device=device, dtype=torch.int32)
    out = op(q, k, v, ids, count, qptr, tokens, cu_seqlens_k=kptr)
    assert torch.equal(out[:, :12], torch.ones_like(out[:, :12]))
    assert torch.equal(out[:, 12:], torch.zeros_like(out[:, 12:]))
    ids[:, :, 1] = length // 4 - 1
    ids[:, 1, 0] = length // 4 - 1
    count.copy_(torch.tensor([[3, 1]], device=device, dtype=torch.int32))
    out = op(q, k, v, ids, count, qptr, tokens, cu_seqlens_k=kptr)
    assert torch.equal(out[:, :12], torch.full_like(out[:, :12], 2))
    assert torch.equal(out[:, 12:], torch.full_like(out[:, 12:], 4))


@pytest.mark.parametrize("name", ["flash-next-decode", "decode-h24-g3", "decode-h32-g2"])
def test_gdn_decode_four_updates_from_benchmark_seed(device, name):
    """Seed before the binder materializes either of the two persistent states."""
    import hashlib

    from benchmarks._cases import entry
    from benchmarks.api import cases
    from benchmarks.ascend.torch_pair import npu_baselines
    from tileops.sequence_modeling import FusedGatedDeltaNetDecodeFwdOp
    from workloads.numerics import compare_outputs

    op = FusedGatedDeltaNetDecodeFwdOp.__name__
    case = next(item for item in cases(op) if item.id == name)
    seed = int.from_bytes(hashlib.sha256(f"{op}::{name}".encode()).digest()[:4], "little")
    torch.manual_seed(seed)
    args = case.inputs
    kernel = entry(op).binder(FusedGatedDeltaNetDecodeFwdOp(**case.arguments), case)
    pair = npu_baselines(op, case)
    for implementation in (kernel, *pair.values()):
        implementation.reset()
        inputs = list(args)
        states = implementation.args[3:5]
        for step in range(4):
            inputs[0] = args[0] if step % 2 == 0 else -args[0]
            expected = case.reference(*inputs)
            live = list(inputs)
            live[3:5] = states
            actual = implementation.run(*live)
            compare_outputs(actual, expected, case.workload.verification(*inputs))
            for state, written in zip(states, actual[1:], strict=True):
                assert state.data_ptr() == written.data_ptr()
            inputs[3:5] = expected[1:]
    evidence = pair["torch-compile-npugraph-ex"].run.evidence
    assert len(evidence.graphs) == 1 and evidence.executions == 4


def test_scaled_gqa_uses_live_per_group_query_key_and_value_scales(device):
    """Two equal, opposite populations of keys give a closed-form softmax."""
    from tileops.attention import GQADenseFwdOp

    op = GQADenseFwdOp(is_causal=True, out_dtype=torch.bfloat16)
    dtype = torch.float8_e4m3fn
    query = torch.ones((1, 1, 32, 128)).to(dtype).to(device)
    signs = torch.ones((1, 4096, 8, 128))
    signs[:, 2048:] = -1
    key = signs.to(dtype).to(device)
    value = key.clone()
    heads = torch.arange(1, 9, dtype=torch.float32).view(1, 8)
    q, k, v = (a.to(device) for a in (heads / 32, (9 - heads) / 16, heads / 8))
    for shift in (0, 3):
        rates = heads.roll(shift, dims=1)
        q.copy_((rates / 32).to(device))
        actual = op(query, key, value, q, k, v)
        expected = (rates / 32 * ((9 - heads) / 16) * (128**0.5)).tanh() * (heads / 8)
        by_query = expected.repeat_interleave(4, dim=1).view(1, 1, 32, 1)
        torch.testing.assert_close(
            actual.float().cpu(), by_query.expand(1, 1, 32, 128), rtol=0.01, atol=0.002
        )


@pytest.mark.parametrize("activation", [None, "silu_and_mul"])
def test_wide_gate_up_final_wave_covers_both_row_tiles(device, activation):
    """Distinct live rows and columns exercise the 16 output tiles left after eight waves."""
    from tileops.gemm import GEMMFwdOp

    m, n, k = 512, 34816, 5120
    left = torch.zeros((m, k), device=device, dtype=torch.bfloat16)
    right = torch.zeros((n, k), device=device, dtype=torch.bfloat16)
    row = (torch.arange(m) % 17 - 8).float() / 8
    col = (torch.arange(n) % 23 - 11).float() / 16
    left[:, -1].copy_(row.to(device))
    right[:, -1].copy_(col.to(device))
    op = GEMMFwdOp(activation=activation)
    actual = op(left, right)
    mat = (row[:, None] * col[None, :]).bfloat16()
    if activation is None:
        assert torch.equal(actual.cpu(), mat)
    else:
        gate, up = mat.float().chunk(2, dim=1)
        expected = (torch.nn.functional.silu(gate) * up).bfloat16()
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=0.008)


@pytest.mark.parametrize(
    ("m", "n", "k", "trans_a", "trans_b", "bias"),
    [
        (4096, 7168, 4096, True, False, False),
        (24576, 1536, 4096, True, False, False),
        (2112, 7168, 4096, True, False, False),
        (4096, 4096, 4096, True, True, False),
        (4096, 4608, 3584, False, True, True),
    ],
)
def test_projection_end_panels(device, m, n, k, trans_a, trans_b, bias):
    """Check both halves of every output, including successive writes to the same L0C tile."""
    from tileops.gemm import GEMMFwdOp

    dtype = torch.bfloat16
    a = torch.zeros((k, m) if trans_a else (m, k), dtype=dtype, device=device)
    b = torch.zeros((n, k) if trans_b else (k, n), dtype=dtype, device=device)
    x = a.T if trans_a else a
    w = b if trans_b else b.T
    i = torch.arange(m, device=device, dtype=torch.int32)
    j = torch.arange(n, device=device, dtype=torch.int32)
    for start, step in ((0, 7), (127, 11), (k // 2, 13), (k - 1, 17)):
        x[:, start].copy_((i % step - 5).float() / 16)
        w[:, start].copy_((j % (step + 2) - 7).float() / 8)
    offset = ((j % 29 - 9).float() / 32).bfloat16() if bias else None
    op = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b)
    result = op(a, b, offset)
    # Four powers-of-two-scaled products can be summed exactly in FP32.
    for row in range(0, m, 512):
        expected = sum(
            x[row : row + 512, p].float()[:, None] * w[:, p].float()[None, :]
            for p in (0, 127, k // 2, k - 1)
        )
        if offset is not None:
            expected += offset.float()
        assert torch.equal(result[row : row + 512], expected.bfloat16())
