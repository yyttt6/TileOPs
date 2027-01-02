"""Exercise the original and extended signatures together in one process."""

import pytest
import torch

from benchmarks.ascend.mxfp4 import _decode, _program, _segments
from workloads.quantization.quantize import unpack_e2m1


def test_fp8_index_and_grouped_calls_coexist():
    from tileops.quantization import FP8QuantPerTokenGroupFwdOp

    x = torch.empty((1, 32, 4, 128), dtype=torch.bfloat16, device="meta")
    current = FP8QuantPerTokenGroupFwdOp(group_size=64)
    classic = FP8QuantPerTokenGroupFwdOp(target=None)
    assert set(classic.compile_op_names).isdisjoint(current.compile_op_names)
    assert "tileops::quantization_fp8_quant_per_token_group_fwd" in classic.compile_op_names
    q, scale = classic(x)
    assert q.shape == x.shape and scale.shape == x.shape[:-1]
    packed, blocks, reconstruction = current(x)
    assert packed.shape == x.shape and blocks.shape == (*x.shape[:-1], 2)
    assert reconstruction is None
    assert len(classic(x)) == 2


def test_distinct_rotary_schemas(monkeypatch):
    from tileops._kernels.ascend.rope.rope import AscendRoPENeoxKernel
    from tileops.backend._registry import REGISTERED_KERNEL_TYPES

    current = REGISTERED_KERNEL_TYPES.get("RoPEFwdOp", {})
    monkeypatch.setitem(
        REGISTERED_KERNEL_TYPES, "RoPEFwdOp", {**current, "ascend": AscendRoPENeoxKernel}
    )
    from tileops.rope import RoPEFwdOp

    legacy = RoPEFwdOp()
    selected = RoPEFwdOp(128, 64, 512, 10000.0, True, torch.bfloat16)
    assert set(legacy.compile_op_names).isdisjoint(selected.compile_op_names)
    x = torch.empty((3, 128), dtype=torch.bfloat16, device="meta")
    ids = torch.empty(3, dtype=torch.long, device="meta")
    assert legacy(x).shape == x.shape
    result, key = selected(ids, x)
    assert result.shape == x.shape and key is None
    assert legacy(x).shape == x.shape


@pytest.mark.parametrize("exponent", range(120, 127))
def test_all_e2m1_bytes(exponent):
    packed = torch.arange(256, dtype=torch.int32).byte()
    scale = torch.full((16,), exponent, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    expected = unpack_e2m1(packed) * 2.0 ** (exponent - 127)
    assert torch.equal(_decode(packed, scale).view(torch.uint8), expected.view(torch.uint8))


def test_grouped_mx_keeps_empty_and_uneven_groups():
    sizes = [0, 2, 2, 0, 3, 1, 0]
    rng = torch.Generator().manual_seed(3120)
    rows = sum(sizes)
    a = torch.randn(rows, 128, generator=rng).to(torch.float8_e4m3fn)
    sa = torch.randint(120, 126, (rows, 1), dtype=torch.uint8, generator=rng).view(
        torch.float8_e8m0fnu
    )
    b = torch.randint(0, 256, (len(sizes), 32, 64), dtype=torch.uint8, generator=rng)
    sb = torch.randint(121, 127, (len(sizes), 32, 4), dtype=torch.uint8, generator=rng).view(
        torch.float8_e8m0fnu
    )
    ends = torch.tensor(sizes).cumsum(0)
    x = a.float() * sa.float()
    w = unpack_e2m1(b) * sb.float().repeat_interleave(32, -1)
    ref = torch.cat(
        [left @ right.T for left, right in zip(x.split(sizes), w, strict=True)]
    ).bfloat16()
    got = _program(_segments(ends.tolist()))(a, sa, b, sb, ends)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape,dt",
    [((8, 65536), torch.float32), ((2048, 4096), torch.bfloat16), ((2, 29), torch.float32)],
)
def test_inclusive_product_device_expression(shape, dt):
    from benchmarks.ascend.extensions import _prefix_products
    from workloads.numerics import compare_outputs
    from workloads.reduction import reduction_verification

    rng = torch.Generator().manual_seed(84)
    x = torch.rand(shape, generator=rng, dtype=dt) * 0.01 + 0.99
    x[0, ::3] *= -1
    x[0, 15] = 0
    ref = torch.cumprod(x.float(), -1)
    actual = _prefix_products(x, -1, torch.float32)
    compare_outputs(actual, ref, reduction_verification(dt, product=True))


def test_mxfp4_comparisons_include_per_expert_reference(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.ascend import mxfp4
    from benchmarks.ascend.extensions import comparisons

    op = "MoEGroupedGEMMMXFP4FwdOp"
    layout = SimpleNamespace(kind="contiguous", metadata_kind="physical_psum", alignment=1)
    call = SimpleNamespace(params={"layout": layout}, signature=SimpleNamespace(name=op))
    scale = torch.empty((1,), dtype=torch.float8_e8m0fnu)
    inputs = (torch.empty(1, 128), scale, torch.empty(2, 32, 64), scale, torch.tensor([0, 1]))
    case = SimpleNamespace(inputs=inputs, _call=call, reference=torch.add)

    def pair(c, *, program, backend):
        assert c is case and callable(program) and backend == "npugraph_ex"
        from benchmarks.api import Implementation

        program.evidence = None
        return {
            "torch": Implementation(program),
            "torch-compile-npugraph-ex": Implementation(program),
        }

    monkeypatch.setattr(mxfp4, "torch_pair", pair)
    entries = comparisons(op, case)
    assert set(entries) == {"torch", "torch-compile-npugraph-ex", "torch-ref"}
    assert entries["torch-ref"].run is case.reference


def test_w4a8_all_bytes_and_per_group_scaling():
    from benchmarks.ascend.extensions import _w4a8_matmul
    from workloads.gemm import gemm_w4a8_reference

    x = torch.eye(256).to(torch.float8_e4m3fn)
    packed = torch.arange(256).byte().reshape(2, 128)
    group = torch.tensor([[0.125, 0.5], [2.0, 0.25]])
    channel = torch.tensor([2.0, 0.25])
    token = torch.linspace(0.25, 1.0, 256)
    args = (x, packed, group, channel, token)
    got = _w4a8_matmul(*args, 128)
    torch.testing.assert_close(got, gemm_w4a8_reference(*args, group_size=128), rtol=0, atol=0)


def test_indexed_cache_gather_repeats_and_mask():
    from workloads.sequence_modeling.gated_decode import IndexedAttentionDecodeWorkload

    blocks = torch.tensor([[0, 0, -1], [2, 1, 0]])
    position = torch.tensor([3, 6])
    k = torch.arange(16).reshape(2, 2, 4).bfloat16()
    v = -k
    cache = torch.arange(128).reshape(2, 8, 2, 4).bfloat16()

    def gather(flat):
        left, right = cache.clone(), -cache
        outputs = IndexedAttentionDecodeWorkload._select(
            None, k, v, blocks, position, left, right, flat=flat
        )
        return (*outputs, left, right)

    torch.testing.assert_close(gather(True), gather(False), rtol=0, atol=0)


@pytest.mark.parametrize("dc,pe,pages", [(448, 64, 8320), (512, 0, 32768)])
def test_mla_cached_route_observes_live_token_count(monkeypatch, dc, pe, pages):
    from types import SimpleNamespace

    from tileops._kernels.ascend.attention import mla_cache_write as mla

    call = SimpleNamespace(
        quantized=False,
        fuse_rope=False,
        latent_dim=dc,
        rope_dim=pe,
        physical_tokens=pages * 64,
        dtype=torch.bfloat16,
        row_width=dc + pe,
    )
    seen = []

    def build(d, r, physical, dtype, batch=8):
        assert (d, r, physical, dtype) == (dc, pe, pages * 64, "bfloat16")
        return lambda *args: seen.append(batch)

    monkeypatch.setattr(mla, "build_plain_batch", build)
    kernel = SimpleNamespace(call=call, compiled=build(dc, pe, pages * 64, "bfloat16"))
    cache = torch.empty(pages, 64, dc + pe, device="meta", dtype=call.dtype)
    for n in (64, 4096, 63, 4095, 64):
        mla.AscendMLAKVCacheWriteKernel.forward(
            kernel,
            cache.new_empty(n, dc),
            cache.new_empty(n, pe),
            cache,
            torch.empty(n, device="meta", dtype=torch.long),
        )
    assert seen == [1, 32, 8, 8, 1]


@pytest.mark.parametrize("fail", [True, False])
def test_fla_toolkit_scope(monkeypatch, tmp_path, fail):
    import os
    import platform

    from benchmarks.api import Implementation
    from benchmarks.ascend.fla_toolkit import fla_toolkit

    sdk = tmp_path / "compiler-only"
    runtime = tmp_path / "full"
    info = runtime / (platform.machine() + "-linux") / "ascend_toolkit_install.info"
    info.parent.mkdir(parents=True)
    info.write_text("CANN")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(sdk))
    monkeypatch.delenv("ASCEND_TOOLKIT_HOME", raising=False)
    monkeypatch.setenv("ASCEND_RUNTIME_ROOT", str(runtime))
    before = dict(os.environ)

    def probe():
        assert os.environ["ASCEND_HOME_PATH"] == str(runtime)
        if fail:
            raise ValueError("compile failed")
        return 5

    original = Implementation(probe, args=(), reset=lambda: None)
    impl = fla_toolkit(original)
    assert impl.reset is original.reset and impl.args == ()
    if fail:
        with pytest.raises(ValueError, match="compile failed"):
            impl.run()
    else:
        assert impl.run() == 5
    assert dict(os.environ) == before
    monkeypatch.setenv("ASCEND_HOME_PATH", str(runtime))
    assert fla_toolkit(original) is original


def test_dense_dsa_ignores_repeated_selections_across_groups():
    from workloads.attention.selected_rows import DSADecodeWorkload

    w = DSADecodeWorkload(
        batch=2,
        heads=4,
        seq_len=3,
        seq_len_kv=7,
        dim=4,
        dim_tail=2,
        topk=5,
        stride_kv=2,
        heads_kv=2,
        q_start_index_s=6,
    )
    rng = torch.Generator().manual_seed(37)
    q = torch.randn(2, 3, 4, 6, generator=rng)
    kv = torch.randn(2, 7, 2, 6, generator=rng)
    picks = torch.tensor([[2, 2, 4, -1, 0], [0, 1, 1, 6, 7]], dtype=torch.int32).expand(
        2, 3, -1, -1
    )
    sink = torch.randn(4, generator=rng)
    args = (q, kv, picks, sink)
    torch.testing.assert_close(w.torch_program(*args), w.ref_program(*args), rtol=2e-5, atol=1e-6)


def test_paged_dsa_keeps_repeated_slots_and_uses_logical_page_order():
    from types import SimpleNamespace

    from workloads.attention.selected_rows import DSAPagedCall

    obj = SimpleNamespace(call=SimpleNamespace(params={"head_dim_v": 4}))
    cache = torch.arange(3 * 4 * 6).view(3, 4, 6).bfloat16()
    ids = torch.tensor([[[1, 2, 1, 4, -1]], [[4, 1, 5, 2, 5]]])
    table = torch.tensor([[2, 0], [1, 2]])
    lengths = torch.tensor([5, 6])
    args = (obj, cache, table, lengths, ids)
    ref = DSAPagedCall._rows(*args)
    actual = DSAPagedCall._rows(*args, flat=True)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    assert torch.equal(actual[0][0, 0, 0], actual[0][0, 0, 2])
    assert torch.equal(actual[0][1, 0, 0], cache[2, 0, :4].float())


def test_mx_graph_uses_the_same_input_bytes_and_runtime_values(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.api import Implementation
    from benchmarks.ascend import mxfp4

    x = torch.ones(2, 128).to(torch.float8_e4m3fn)
    sa = torch.full((2, 1), 124, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    b = torch.full((1, 32, 64), 34, dtype=torch.uint8)
    sb = torch.full((1, 32, 4), 122, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    args = (x, sa, b, sb, torch.tensor([2]))
    case = SimpleNamespace(inputs=args)

    def pair(c, *, program, backend):
        def graph(*inputs):
            assert all(x.data_ptr() == y.data_ptr() for x, y in zip(args, inputs, strict=True))
            assert all(y.dtype == torch.uint8 for y in inputs[:-1])
            return program(*inputs)

        graph.evidence = object()
        return {"torch-compile-npugraph-ex": Implementation(graph)}

    monkeypatch.setattr(mxfp4, "torch_pair", pair)
    ops = mxfp4._packed_pair(case, _program(_segments([2])))
    for code in (34, 17, 136):
        b.fill_(code)
        got = ops["torch-compile-npugraph-ex"].run(*args)
        torch.testing.assert_close(got, ops["torch"].run(*args), rtol=0, atol=0)


@pytest.mark.parametrize("causal", [True, False])
def test_packed_selected_blocks_mixed_requests(causal):
    from types import SimpleNamespace

    from benchmarks.ascend.nsa_selection import selected_blocks
    from workloads.attention.nsa import NSASelectedCall

    w = SimpleNamespace(scale=0.25, is_causal=causal, block_size=4)
    rng = torch.Generator().manual_seed(234)
    q = torch.randn(38, 4, 16, generator=rng)
    k = torch.randn(51, 2, 16, generator=rng)
    v = torch.randn(51, 2, 16, generator=rng)
    blocks = torch.randint(-2, 12, (38, 2, 5), generator=rng, dtype=torch.int32)
    blocks[..., 0] = 0
    blocks[6, 0, :3] = 1
    blocks[-1, :, -1] = 2**31 - 1
    counts = torch.full((38, 2), 5, dtype=torch.int32)
    counts[2] = 0
    counts[4] = 1
    q_ptr = torch.tensor([0, 3, 38], dtype=torch.int32)
    kv_ptr = torch.tensor([0, 9, 51], dtype=torch.int32)
    tokens = torch.tensor(
        [(i, j) for i, n in enumerate([3, 35]) for j in range(n)], dtype=torch.int32
    )
    args = (q, k, v, blocks, counts, q_ptr, tokens, kv_ptr)
    got = selected_blocks(w)(*args)
    ref = NSASelectedCall.ref_program(w, *args)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("sizes", [[0, 1, 0, 4, 1, 0], [0, 129, 0, 383, 128], [0, 256, 0, 0]])
def test_mxfp4_expert_panels_do_not_mix_groups(sizes):
    from tileops._kernels.ascend.moe.grouped_mxfp4 import _panel_indices

    counts = torch.tensor(sizes)
    source, expert, dest = _panel_indices(counts.cumsum(0), sum(sizes))
    expected = torch.arange(len(sizes)).repeat_interleave(counts)
    assert len(expert) % 512 == 0
    assert torch.equal(source[dest], torch.arange(len(expected)))
    assert torch.equal(expert[dest], expected)
    assert torch.all(expert.view(-1, 128) == expert.view(-1, 128)[:, :1])


def test_normal_ue8m0_exponents_cover_all_storage_codes():
    from tileops._ops.quantization.grouped_fp8 import _exponent_bytes

    exp = torch.arange(1, 255, dtype=torch.int32)
    scales = (exp * (1 << 23)).view(torch.float32)
    actual = _exponent_bytes(scales.view(torch.uint8).view(-1, 4))
    assert torch.equal(actual, exp.byte())
    assert torch.equal((scales.view(torch.int32).float() * (2.0**-23)).byte(), exp.byte())
