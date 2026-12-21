"""Host-only checks for the additional Ascend 950 schedules."""

import pytest

pytestmark = pytest.mark.smoke


def test_prefill_dispatch_is_board_specific(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.persistent import (
        compile_schedule,
        swizzled_persistent,
        tuned_36,
    )

    args = (4096, 4096, 7168, "bfloat16")
    monkeypatch.setattr(swizzled_persistent, "compile_kernel", lambda *args: ("original", args))
    monkeypatch.setattr(tuned_36, "compile_kernel", lambda *args: ("tuned", args))
    assert compile_schedule(*args) == compile_schedule(*args, cube_cores=32)
    assert compile_schedule(*args, cube_cores=32)[0] == "original"
    assert compile_schedule(*args, cube_cores=36) == ("tuned", (*args[:3], True, args[3]))
    # An unmeasured shape on the larger board still uses the original route.
    assert compile_schedule(16, 4096, 7168, "bfloat16", cube_cores=36)[0] == "original"


def test_tiled_bmm_has_complete_windows_and_fits_on_chip():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.bmm import _TILED_36

    for (batch, m, n, k, _), (bm, bn, bk, stages, blocks) in _TILED_36.items():
        assert m % bm == n % bn == k % bk == 0
        assert (m // bm) % min(4, m // bm) == 0
        assert 0 < blocks <= min(36, batch * (m // bm) * (n // bn))
        assert 2 * (bm + bn) * bk * stages <= 512 * 1024
        assert bm * bn * 4 <= 256 * 1024


def test_w4a8_unpack_has_complete_rows_and_separate_storage():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8 import _UNPACK_ROWS

    for (n, k), rows in _UNPACK_ROWS.items():
        assert n % rows == 0 and k % 128 == 0
        # Two versions each of packed bytes, FP8 weights and FP8/FP16 scales.
        buffers = 2 * rows * (k // 2 + k + 3 * (k // 128))
        assert buffers <= 176 * 1024
        # Include both the FP32 construction buffer and the rounded FP8 table.
        assert buffers + 4096 * (4 + 1) <= 232 * 1024


def test_w4a16_preserves_paired_packing_and_default_grid():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a16 import _TUNED_36, _tile_k_fits, _tiles

    for (m, n, k), config in _TUNED_36.items():
        bm, bn, bk, stages, blocks = config
        assert _tiles(m, n, k, 36) == config
        assert _tiles(m, n, k) == _tiles(m, n, k, 32)
        assert _tiles(m, n, k)[2] == bk == 256
        assert n % bn == 0 and k % bk == 0 and blocks == 36
        assert _tile_k_fits(m, bm, bn, k, stages, bk)


@pytest.mark.parametrize(
    ("n", "k", "expected_cols"),
    [
        (7168, 18432, 224),
        (7168, 2304, 224),
        (18432, 7168, 128),
        (2304, 7168, 64),
        (3584, 8192, 112),
        (8192, 3584, 128),
    ],
)
def test_streaming_unpack_budget(n, k, expected_cols):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import config

    for m in range(1, 257):
        bm = -(-m // 16) * 16
        bn, bk, stages, drain = config(m, n, k)
        assert bn == expected_cols
        assert n % bn == k % bk == bk % 256 == 0
        assert 2 <= stages <= 4
        assert bm * bn * 4 <= 256 * 1024
        assert (bm + bn) * bk * stages <= 512 * 1024
        rows = bn // 2
        # Two producers share L1 but own independent UB allocations.
        used = (rows * (bk // 2) + (rows + 1) * bk) * stages + 3 * rows * (k // 128)
        if drain:
            assert bn % 32 == 0
            used += bm * rows * 6 + 4 * (m + rows)
        assert used <= 176 * 1024
    assert config(257, n, k) is None
    assert config(64, n, k + 128) is None


@pytest.mark.parametrize(("n", "k"), [(18432, 7168), (28672, 8192), (8192, 28672)])
def test_streaming_unpack_whole_waves_on_32_cores(n, k):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _direct_scale_tile, config

    for m in range(1, 257):
        bn, bk, stages, drain = config(m, n, k, 32)
        assert n % (bn * 32) == k % bk == 0
        bm = -(-m // 16) * 16
        assert stages * (bm + bn) * bk <= 512 * 1024
        rows = bn // 2
        used = stages * (rows * bk // 2 + (rows + 1) * bk) + 3 * rows * (k // 128)
        if _direct_scale_tile(m, n, k, 32):
            _check_direct_w4a8(m, n, k, bn, bk, stages, drain)
            continue
        if (n, k) in _EXPECTED_DECODE and m <= _EXPECTED_DECODE[n, k][0]:
            _check_decode_storage(m, n, k, bn, bk, stages, drain)
            continue
        if (m, n, k) in ((129, 8192, 28672), (193, 8192, 28672)):
            assert drain and (bn, bk, stages) == (256, 256, 4)
            assert bm * bn * 4 <= 256 * 1024
            used = (
                4096
                + rows * (k // 128)
                + 4 * (bm * rows + bm + rows)
                + 2 * (rows * bk // 2 + (rows + 1) * bk)
            )
            assert used == (206400 if m == 129 else 239424) and used <= 244 * 1024
            continue
        elif drain:
            used += 6 * bm * rows + 4 * (m + rows)
        if bn == 288:
            assert (n, k) == (18432, 7168) and m <= 64
            assert used + 20480 + 4 * (bm - m) <= 210 * 1024
        else:
            assert used <= 176 * 1024


def test_medium_w4a8_streams_complete_l0c_rectangles_on_32_cores():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import (
        _MEDIUM_32,
        _SERIAL_PANELS,
        _medium_direct,
        _row_panels,
        config,
    )

    for n, k in _MEDIUM_32:
        assert config(593, n, k, 32) is None
        for m in range(257, 593):
            assert config(m, n, k, 36) is None
            bn, bk, stages, drain = config(m, n, k, 32)
            bm = -(-m // 16) * 16
            rows = bn // 2
            panels = _row_panels(m, n, k, 32)
            medium = _medium_direct(m, n, k, 32)
            if medium:
                assert panels is None
                _check_direct_w4a8(m, n, k, bn, bk, stages, drain)
            assert drain == (panels is not None or medium is not None)
            assert k % bk == 0
            if panels:
                seg, depth, count, columns = panels
                assert depth == stages and bn == columns and bk == 256
                if (m, n, k) in _SERIAL_PANELS:
                    assert count == (2 if m == 384 else 3)
                    assert (count - 1) * seg < m <= count * seg and seg % 16 == 0
                    assert bn * 32 == n and seg * bn * 4 <= 256 * 1024
                    assert (seg + bn) * bk * depth <= 512 * 1024
                    assert max(seg, bn) * 128 * 2 <= 65536
                    continue
                if (m, n, k) == (513, 18432, 7168):
                    assert (seg, depth, count, bn) == (176, 4, 3, 192)
                    assert (seg + bn) * depth * 256 <= 524288 and seg * bn * 4 <= 262144
                    continue
                assert bn in (80, 96, 112)
                assert count == (3 if m > 512 else 2)
                bm = count * seg
                assert bm - seg // 2 < m <= bm and seg % 16 == 0
                assert seg * 128 * 2 <= 64 * 1024
            if n % bn:
                assert (bn, n % bn) in ((80, 48), (96, 32))
                if bn == 80:
                    assert stages == (2 if m == 577 else 3) and 577 <= m <= 592
                assert -(-n // bn) <= 3 * 32
            assert bm * bn * 4 <= 256 * 1024
            assert (bm + bn) * bk * stages <= 512 * 1024
            if (m, n, k) == (257, 7168, 18432):
                # Four L1 slots, but only two packed and two NZ buffers in UB.
                assert (rows * bk // 2 + (rows + 1) * bk) * 2 + rows * (k // 128) == 102656
                assert _check_direct_w4a8(m, n, k, bn, bk, stages, drain) == 230592
            else:
                assert (rows * bk // 2 + (rows + 1) * bk) * stages + 3 * rows * (
                    k // 128
                ) <= 176 * 1024


def test_fp8_block_decode_uses_full_row_windows():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _DECODE_HEIGHT

    for (n, k), height in _DECODE_HEIGHT.items():
        assert 128 % height == 0 and height % 16 == 0
        assert n % 16 == k % 128 == 0
        groups = k // 128
        assert any(groups % chunk == 0 for chunk in (16, 12, 8, 4))
        assert 3 * (height + 256) * 128 <= 512 * 1024
        assert 2 * height * 256 * 4 <= 256 * 1024


def test_w4a16_9582_producer_budgets():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import w4a16 as w

    for (m, n, k), stages in w._STAGES_9582.items():
        bm, bn, bk, _, cores = w._tiles(m, n, k, 32)
        assert bk == 256 and n % bn == 0 and cores == 32
        assert (bm + bn) * bk * stages * 2 <= 512 * 1024
        rows = bn // 2
        resident = w._metadata_resident(bn, k, stages, bk, w._UB_9582)
        scale_bytes = 3 * rows * (k // 128 if resident else 2 * stages)
        used = (rows + 1) * (bk // 2 + 2 * bk) * stages + scale_bytes + 512
        assert used <= w._UB_9582 < 248 * 1024


def test_fp8_paired_k_tiles_fit_the_9582():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _DECODE_HEIGHT, _ROW_SPLIT

    assert _ROW_SPLIT[4096, 576, 7168, True][-1] == 56
    assert _ROW_SPLIT[4096, 576, 7168, False][-1] == 28
    for (m, n, k, per_row), (bn, window, stages, groups) in _ROW_SPLIT.items():
        bm = _DECODE_HEIGHT[n, k] if m == 128 else 128
        vm, vn = bm // 2, bn
        assert m % bm == n % bn == k % 256 == 0
        assert (m // bm) % window == (k // 128) % groups == groups % 2 == 0
        assert stages * (bm + bn) * 256 <= 512 * 1024
        assert 2 * bn * 128 <= 64 * 1024
        assert 2 * bm * bn * 4 <= 256 * 1024
        # Two partial products, an accumulator, the output and both scale grids.
        weight_scales = groups * vn if per_row else (-(-vn // 128)) * (k // 128)
        assert vm * vn * (3 * 4 + 2) + (vm * groups + weight_scales) * 4 <= 248 * 1024


def test_direct_expert_projection_keeps_the_input_dtype(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe import streaming_projection as kernel

    def direct(rows, cols, depth, bm, bk, stages, *, cores, dtype):
        assert 2 * (bm + 512) * bk * stages <= 512 * 1024
        assert 4 * bm * 512 <= 256 * 1024
        return rows, cols, depth, bm, cores, dtype

    monkeypatch.setattr(kernel, "_direct_projection", direct)
    monkeypatch.setattr(
        kernel,
        "_vector_projection",
        lambda dtype, k, dst, gated, *, rows: ("vector", dtype, k, dst, gated, rows),
    )
    # Bypass the JIT cache so a mock kernel cannot escape this test.
    build = kernel.projection.__wrapped__
    for dtype in ("bfloat16", "float16"):
        assert build(4096, 7168, False, dtype, 32) == ("vector", dtype, 7168, dtype, False, 4096)
    assert build(4096, 7168, True, "bfloat16", 32) == (
        "vector",
        "bfloat16",
        7168,
        "bfloat16",
        True,
        4096,
    )
    assert build(32768, 7168, False, "bfloat16", 32) == (
        "vector",
        "bfloat16",
        7168,
        "bfloat16",
        False,
        32768,
    )
    assert build(32768, 7168, False, "bfloat16", 36) == (32768, 4096, 7168, 128, 36, "bfloat16")
    assert build(32768, 2048, False, "bfloat16", 32) == (
        "vector",
        "bfloat16",
        2048,
        "bfloat16",
        False,
        32768,
    )
    assert build(32768, 2048, False, "bfloat16", 36) == (32768, 7168, 2048, 128, 36, "bfloat16")


def test_streamed_table_fits_alongside_all_live_weight_tiles():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8 import _UNPACK_ROWS
    from tileops._kernels.ascend.gemm.w4a8_stream import (
        _direct_scale_tile,
        _reuse_scale_storage,
        _row_panels,
        _split_drain,
        config,
    )

    for n, k in _UNPACK_ROWS:
        for m in range(1, 593):
            tile = config(m, n, k, 32)
            if tile is None:
                continue
            bn, bk, stages, drain = tile
            rows = bn // 2
            bm = -(-m // 16) * 16
            assert k % bk == bk % 256 == 0
            ub = 4096 * (4 + 1) + rows * (k // 128) * 3
            panels = _row_panels(m, n, k, 32)
            double = panels and panels[0] <= 208
            unpack = 2 if double else stages
            ub += unpack * (rows * (bk // 2) + (rows + 1) * bk)
            if (n, k) in _EXPECTED_DECODE and m <= _EXPECTED_DECODE[n, k][0]:
                _check_decode_storage(m, n, k, bn, bk, stages, drain)
                continue
            if panels and (m, n, k) == (513, 18432, 7168):
                assert (bn, bk, stages) == (192, 256, 4)
                ub = (
                    rows * (3 * k // 128 + bk)
                    + 4096
                    + 2 * (rows + 1) * bk
                    + 4 * (528 + 3 * rows + 176 * rows)
                )
                assert ub == 165312 and ub <= 244 * 1024
                continue
            if panels and bn in (224, 256):
                seg = panels[0]
                assert n == 32 * bn and bk == 256
                ub = (
                    4096
                    + rows * (k // 128)
                    + 4 * (seg * rows + panels[2] * seg + rows)
                    + 2 * (rows * (bk // 2) + (rows + 1) * bk)
                )
                assert ub <= 244 * 1024
                # This schedule has no SIMT table-building scratch.
                continue
            elif panels:
                seg = panels[0]
                if seg == 208 and bn == 112:
                    assert double and seg * bn >= 4096
                    ub -= 4096 * 4
                ub += (12 if double else 6) * (seg // 2) * bn + 4 * (panels[2] * seg + bn)
                assert ub <= 224 * 1024
            elif _direct_scale_tile(m, n, k, 32):
                # The packed and decoded buffers can have fewer slots
                # than L1. Count the active UB allocations just once.
                ub = _check_direct_w4a8(m, n, k, bn, bk, stages, drain)
            elif _reuse_scale_storage(m, n, k, 32):
                assert drain and n == 32 * bn and k == 18432 and rows == 112
                assert bm * rows >= rows * (k // 128) and rows * (k // 128) % 128 == 0
                depth = 2
                ub = (
                    4096
                    + stages * rows * bk // 2
                    + depth * (rows + 1) * bk
                    + (bm * rows * 6 if m <= 144 else bm * rows * 4 + 2 * rows * (k // 128))
                    + 4 * (bm + rows)
                )
                assert ub <= 214 * 1024
            elif _split_drain(m, n, k, 32):
                vm = -(-m // 32) * 16
                assert drain and vm <= 128 and vm < m <= 2 * vm
                assert stages * (2 * vm + bn) * bk <= 512 * 1024
                if k in (18432, 28672):
                    assert (m, n, k) == (256, 7168, 18432) and vm * rows >= 4096
                    # The first FP32 output buffer doubles as table scratch.
                    ub -= 4096 * 4 + (rows + 1) * bk
                ub += 6 * vm * rows + 4 * (2 * vm + rows)
                assert ub <= 224 * 1024
            elif drain:
                ub += 6 * bm * rows + 4 * (m + rows)
            if (m, n, k) == (256, 8192, 3584):
                assert ub == 239616 and ub <= 244 * 1024
            elif (m, n, k) == (193, 8192, 28672):
                # The register-only table initializer has no SIMT scratch.
                assert ub == 239424 and ub <= 244 * 1024
            elif (m, n, k) == (385, 7168, 18432):
                # The two output stripes are reused across waves. Count both
                # slots of the raw activation rows and their NZ layout.
                assert ub == 213696 and ub <= 244 * 1024
            else:
                assert ub <= 232 * 1024


def test_expert_up_tile_order_covers_each_column_once():
    # Adjacent cores read contiguous weights. Empty groups do not
    # advance the cyclic assignment and long groups can span waves.
    starts = range(32)
    counts = [0, 1, 128, 129, 511, 2, 0, 127, 256, 513]
    expected = [(g, t) for g, count in enumerate(counts) for t in range(8 * ((count + 127) // 128))]
    work = []
    for tile in starts:
        for g, count in enumerate(counts):
            jobs = 8 * ((count + 127) // 128)
            while tile < jobs:
                work.append((g, tile))
                tile += 32
            tile -= jobs
    assert sorted(work) == expected


def test_masked_fp8_projection_layouts_are_board_specific():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.moe_grouped_gemm_fp8 import _expert_schedule

    for groups, up, down in [
        (16, (3072, 4096), (4096, 1536)),
        (32, (4096, 7168), (7168, 2048)),
        (48, (4096, 7168), (7168, 2048)),
    ]:
        for n, k in (up, down):
            assert _expert_schedule(groups, 64, n, k, 36) is None
            assert _expert_schedule(groups, 64, n, k, 32) == (16, 3)
            assert _expert_schedule(groups, 256, n, k, 36) == (32 if groups == 16 else 16, 3)
            for m in (64, 256):
                bm, stages = _expert_schedule(groups, m, n, k, 32)
                assert m % bm == n % 256 == k % 256 == 0
                assert (bm + 256) * 256 * stages <= 512 * 1024
                assert 2 * bm * 256 * 4 <= 256 * 1024
                assert 2 * 256 * 128 <= 64 * 1024
    assert _expert_schedule(32, 256, 1024, 7168, 32) is None
    assert _expert_schedule(16, 128, 3072, 4096, 32) is None
    assert _expert_schedule(8, 128, 4096, 7168, 32) == (64, 4)
    assert _expert_schedule(8, 128, 7168, 2048, 32) == (128, 3)
    assert _expert_schedule(8, 128, 7168, 2048, 36) is None


def test_square_bmm_uses_split_columns_only_on_32_cores(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    import torch

    from tileops._kernels.ascend.gemm import bmm

    monkeypatch.setattr(bmm.Kernel, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(bmm, "_make_square_panels", lambda batch, size, dtype: ("split", dtype))
    monkeypatch.setattr(bmm, "_make_tiled_bmm_kernel", lambda *args: ("tiled", args[-1]))
    for cores, layout in [(32, "split"), (36, "tiled")]:
        monkeypatch.setattr(bmm, "get_num_cube_cores", lambda device_id, count=cores: count)
        for dtype in (torch.float16, torch.bfloat16):
            for batch, size in [(8, 1024), (16, 512), (32, 256)]:
                op = object.__new__(bmm.AscendBMMKernel)
                bmm.AscendBMMKernel.__init__(op, batch, size, size, size, dtype, 0)
                assert op._compiled_fn == (layout, str(dtype).removeprefix("torch."))


def test_w4a16_section_tiles_preserve_the_paired_contract():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import w4a16 as w

    assert w._SECTION_TILES.isdisjoint(w._STAGES_9582)
    assert w._WIDE_WEIGHT_READS <= w._SECTION_TILES
    for m, n, k in w._SECTION_TILES:
        _, _, packed_k, _, _ = w._tiles(m, n, k, 32)
        bn = n // 32
        bk, slab, stages, ub_stages = w._section_schedule(m, k)
        assert packed_k == 256 and bn % 32 == 0 and k % (128 * slab) == 0
        assert bk in (128, 256) and slab % 2 == 0
        bm = -(-m // 16) * 16
        assert (bm + bn) * bk * 2 * stages <= 512 * 1024
        rows = bn // 2
        packed_cols = 256 if (m, n, k) in w._WIDE_WEIGHT_READS else 128
        assert ub_stages * (rows + 1) * (packed_cols + 2 * bk) + rows * slab * 3 + 512 <= 224 * 1024
        if packed_cols == 256:
            assert m in (1, 2, 8) and bk == 256 and ub_stages == 2 and slab % 4 == 0
            assert [
                (chunk * 256 + pair * 128, chunk * 4 + pair * 2 + h)
                for chunk in range(slab // 4)
                for pair in range(2)
                for h in range(2)
            ] == [(q // 2 * 128, q) for q in range(slab)]
        reads = [
            (lo // 256 * 128, (lo // 128 + part) % 2)
            for lo in range(0, k, bk)
            for part in range(bk // 128)
        ]
        assert reads == [(i // 2 * 128, i % 2) for i in range(k // 128)]


@pytest.mark.parametrize("per_row", [False, True])
def test_fp8_shared_activation_window_covers_every_tile_once(per_row):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import (
        _DECODE_HEIGHT,
        _SHARED_ACTIVATION,
        _shared_schedule,
    )

    for m, n, k in _SHARED_ACTIVATION:
        _, window, flag = _shared_schedule(m, n, k, per_row)
        if (m, n, k) == (4096, 7168, 16384):
            assert (window, flag) == ((4, None) if per_row else (16, 3))
        elif (m, n, k) == (4096, 32768, 512):
            assert (window, flag) == (4, None)
        else:
            assert flag is None
        bm = _DECODE_HEIGHT[n, k] if m == 128 else 128
        nr, nc = m // bm, -(-n // 256)
        tiles = []
        for task in range(nr * nc):
            wave = task // (window * nc)
            r = wave * window + task % window
            c = task // window % nc
            tiles.append((r, nc - 1 - c if wave % 2 else c))
        assert sorted(tiles) == [(i, j) for i in range(nr) for j in range(nc)]


def test_shared_fp8_activation_covers_both_scale_layouts():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import (
        _DECODE_HEIGHT,
        _ROW_SPLIT,
        _SHARED_ACTIVATION,
        _shared_schedule,
    )

    for (m, n, k), (groups, window) in _SHARED_ACTIVATION.items():
        bm = _DECODE_HEIGHT[n, k] if m == 128 else 128
        vm = bm // 2
        assert m % (window * bm) == k % (groups * 128) == 0
        assert n % 256 == 0 or (n == 2112 and n % 256 == 64)
        assert groups % 2 == 0
        assert 4 * (bm + 256) * 256 <= 512 * 1024
        assert 4 * 128 * 128 == 64 * 1024
        assert 4 * bm * 128 * 4 <= 256 * 1024
        for row_scale in (False, True):
            assert (m, n, k, row_scale) not in _ROW_SPLIT
            groups, window, _ = _shared_schedule(m, n, k, row_scale)
            assert m % (bm * window) == k % (groups * 128) == groups % 2 == 0
            weights = 256 * groups if row_scale else 2 * (k // 128)
            assert vm * 128 * (6 * 4 + 2 * 2) + 4 * (vm * groups + weights) <= 248 * 1024
        slices = {
            (sid * vm + r, panel * 128 + vector * 64 + c)
            for sid in (0, 1)
            for panel in (0, 1)
            for vector in (0, 1)
            for r in range(vm)
            for c in range(64)
        }
        assert slices == {(r, c) for r in range(bm) for c in range(256)}


def test_expert_down_prefetch_and_tile_coverage():
    assert (128 + 512) * 3 * 128 * 2 <= 512 * 1024
    assert (2 * 256 + 257) * 128 * 2 <= 218 * 1024
    assert 128 * 512 * 4 == 256 * 1024
    counts = [0, 1, 128, 129, 255, 256, 1024]
    spans = [14 * ((m + 127) // 128) for m in counts]
    work = []
    for core in range(32):
        offset = core
        for g, jobs in enumerate(spans):
            while offset < jobs:
                work.append((g, offset))
                offset += 32
            offset -= jobs
    assert sorted(work) == [(g, j) for g, jobs in enumerate(spans) for j in range(jobs)]


def test_w4a8_flat_offsets_cover_every_code_and_cross_rows():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _vector_grid

    assert not _vector_grid(4, 16)
    assert not _vector_grid(9, 18)
    for rows, cols in (
        (112, 144),
        (64, 224),
        (64, 64),
        (96, 56),
        (56, 144),
        (32, 56),
        (64, 28),
        (112, 18),
        (48, 56),
    ):
        assert _vector_grid(rows, cols)
        size = rows * cols
        starts = list(range(0, size - 127, 128))
        if size % 128:
            starts.append(size - 128)
        assert all(start % 32 == 0 for start in starts)
        assert {i for start in starts for i in range(start, start + 128)} == set(range(size))
    for code in range(256):
        vector = ((code & 248) << 4) | (code & 7)
        assert vector == (code // 8) * 128 + code % 8
        for weight in range(16):
            assert vector | (weight << 3) == vector + weight * 8 < 4096


def test_striped_fp8_table_visits_each_code_once():
    offsets = []
    for thread in range(1024):
        code = thread // 32 * 8 + thread % 8
        for j in range(4):
            weight = j * 4 + thread % 32 // 8
            offsets.append(code // 8 * 128 + weight * 8 + code % 8)
    assert sorted(offsets) == list(range(4096))


def test_w4a8_short_writeback_covers_active_rows_and_columns():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _direct_scale_tile, config

    for n, k, limit in [(2304, 7168, 64), (3584, 8192, 64), (7168, 2304, 128), (8192, 3584, 192)]:
        for m in range(1, limit + 1):
            bn, bk, stages, drain = config(m, n, k, 32)
            assert drain
            align = 32 if bn in (96, 112) else 16
            bm = -(-m // align) * align
            vm, width = (bm // 2, bn) if bn in (96, 112) else (bm, bn // 2)
            direct = _direct_scale_tile(m, n, k, 32)
            assert width in ((64, 96, 112, 128) if direct else (64, 96, 112))
            assert n % bn == 0
            assert (bm + bn) * bk * stages <= 512 * 1024
            rows = bn // 2
            if direct:
                _check_direct_w4a8(m, n, k, bn, bk, stages, drain)
            else:
                used = 20480 + 3 * rows * (k // 128) + stages * (rows * bk // 2 + (rows + 1) * bk)
                assert used + vm * width * 6 + 4 * (bm + width) <= 224 * 1024
            per_core = sum(
                max(0, min(vm, m - sid * vm if bn in (96, 112) else m)) * width for sid in range(2)
            )
            assert per_core == m * bn
    assert not config(64, 3584, 8192, 36)[-1]


def test_w4a16_shared_left_covers_column_pairs():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import w4a16 as w

    m, n, k = w._COLUMN_PAIR
    assert w._COLUMN_PAIR not in w._SECTION_TILES
    assert w._tiles(m, n, k, 32)[2] == 256
    starts = [w._first_column_tile(block) for block in range(32)]
    assert sorted(first + offset for first in starts for offset in (0, 8)) == list(range(n // 128))
    assert 2 * 2 * 128 * 64 * 2 == 64 * 1024
    assert 4 * (m + 2 * 128) * 128 * 2 <= 512 * 1024


def test_three_panel_tail_clips_each_vector_half():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _ROLLING_PANELS, config

    for (m, n, k), (_, depth, _, width) in _ROLLING_PANELS.items():
        assert config(m, n, k, 32) == (width, 256, depth, True)
        assert config(m, n, k, 36) is None
        cols = []
        for first in range(0, n, width):
            for sid in (0, 1):
                start = first + sid * width // 2
                if start < n:
                    cols.extend(range(start, min(n, start + width // 2)))
        assert cols == list(range(n))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_square_schedule_uses_single_wave_only_on_32_cores(monkeypatch, dtype):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.persistent import compile_schedule, dynamic_tail, tuned_36

    args = (1024, 1024, 1024, dtype)
    monkeypatch.setattr(dynamic_tail, "compile_square", lambda dt: ("square", dt))
    monkeypatch.setattr(dynamic_tail, "compile_kernel", lambda *args: ("general", args))
    monkeypatch.setattr(tuned_36, "compile_kernel", lambda *args: ("tuned", args))
    assert compile_schedule(*args, cube_cores=32) == ("square", dtype)
    assert compile_schedule(*args, cube_cores=28) == ("general", (*args[:3], False, dtype))
    assert compile_schedule(*args, cube_cores=36)[0] != "square"


def test_short_down_prefetch_is_32_core_only(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.persistent import (
        compile_schedule,
        swizzled_persistent,
        tuned_36,
    )

    monkeypatch.setattr(swizzled_persistent, "compile_short_down", lambda: "prefetch")
    monkeypatch.setattr(swizzled_persistent, "compile_kernel", lambda *args: "original")
    monkeypatch.setattr(tuned_36, "compile_kernel", lambda *args: "tuned")
    case = (64, 7168, 2048, "bfloat16")
    assert compile_schedule(*case, cube_cores=32) == "prefetch"
    assert compile_schedule(*case, cube_cores=36) != "prefetch"
    assert compile_schedule(128, 7168, 2048, "bfloat16", cube_cores=32) == "original"


def test_biased_decode_tiles_cover_all_expert_columns():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _biased_tiles

    for gated, n in [(True, 5760), (False, 2880)]:
        for cores in (32, 36):
            bn, bk, da, db, perm = _biased_tiles(256, gated, cores)
            assert n % bn == 2880 % bk == 0
            assert (16 * da + bn * db) * bk * 2 <= 512 * 1024
            assert sorted(i * perm % cores for i in range(cores)) == list(range(cores))
            if cores == 36:
                assert (bn, bk, da, db, perm) == (192, 320, 2, 2, 1)
            else:
                assert bk % 128 == 64 and bn % 32 == 0
                # The masked first store contributes exactly 64 elements.
                spans = [(0, 64)] + [(k, k + 128) for k in range(64, bk, 128)]
                assert [k for i, j in spans for k in range(i, j)] == list(range(bk))
                assert all(i + 128 <= bk for i, _ in spans)
            width = bn // (4 if gated else 2)
            assert n // bn * 2 * width == 2880


def test_expert_decode_weight_layout_and_storage():
    # One vector loads 128 BF16/FP16 elements. The pitched planes in
    # UB omit one row each when they are copied to the L1 tile.
    for n, k, bn, depth, dx, dy in [(4096, 7168, 256, 4, 4, 2), (7168, 2048, 512, 3, 2, 1)]:
        vn = bn // 2
        assert n % bn == k % 128 == 0
        assert (bn + 16) * 128 * 2 * depth <= 512 * 1024
        assert (vn * dx + (vn + 1) * dy) * 128 * 2 <= 212 * 1024
        assert 16 * bn * 4 <= 256 * 1024
        columns = [
            t * bn + sid * vn + r for t in range(n // bn) for sid in (0, 1) for r in range(vn)
        ]
        assert columns == list(range(n))


def test_gated_experts_keep_channel_pairs_on_one_vector():
    for sid in (0, 1):
        for tile in range(8):
            col = (tile * 2 + sid) * 128
            panel = [col + lane for lane in range(128)] + [2048 + col + lane for lane in range(128)]
            assert all(panel[i + 128] == 2048 + panel[i] for i in range(128))
    assert (2 * 256 + 257) * 128 * 2 + 16 * 256 * 5 <= 218 * 1024


@pytest.mark.parametrize("cores,expected", [(32, True), (36, False)])
def test_vector_down_preserves_fp32_output_and_board_fallback(monkeypatch, cores, expected):
    from contextlib import nullcontext
    from types import SimpleNamespace

    pytest.importorskip("tilelang.ascend.language")
    import torch

    from tileops._kernels.ascend.moe import streaming_projection as kernel

    props = SimpleNamespace(cube_core_num=cores, vector_core_num=2 * cores)
    board = SimpleNamespace(get_device_properties=lambda _: props, device=lambda _: nullcontext())
    monkeypatch.setattr(torch, "npu", board, raising=False)
    record = []

    def capture(dtype, k, dst):
        record.append((dtype, k, dst))
        return lambda a, b, ends, out: record.append(out)

    monkeypatch.setattr(kernel, "_vector_projection", capture)
    a = SimpleNamespace(shape=(4096, 2048), device=SimpleNamespace(index=0), dtype=torch.bfloat16)
    call = SimpleNamespace(num_groups=256, n=7168, k=2048)
    out = SimpleNamespace(dtype=torch.float32)
    assert kernel.try_projection(call, a, object(), object(), out, None, None) is expected
    assert record == ([("bfloat16", 2048, "float32"), out] if expected else [])
    assert not kernel.try_projection(call, a, object(), object(), out, None, "silu_and_mul")


@pytest.mark.parametrize("rows", [4096, 32768])
def test_down_projection_clips_partial_experts(rows):
    import bisect

    # Both shapes use fourteen 512-column tiles for each group of live rows.
    bm = rows // 256
    counts = [0, 1, bm - 1, bm, bm + 1, 2 * bm - 1] + [bm] * 250
    counts[-1] += rows - sum(counts)
    assert len(counts) == 256 and min(counts) >= 0
    ends = [sum(counts[: i + 1]) for i in range(256)]
    ownership = [0] * rows
    for group, count in enumerate(counts):
        base = ends[group] - count
        for offset in range(0, count, bm):
            for r in range(base + offset, min(base + offset + bm, ends[group])):
                assert bisect.bisect_right(ends, r) == group
                ownership[r] += 1
    assert min(ownership) == max(ownership) == 1


@pytest.mark.parametrize("rows", [16, 32])
def test_short_up_only_routes_the_tuned_board(monkeypatch, rows):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.persistent import (
        compile_schedule,
        swizzled_persistent,
        tuned_36,
    )

    args = (rows, 4096, 7168, "bfloat16")
    monkeypatch.setattr(swizzled_persistent, "compile_short_up", lambda m: ("vector", m))
    monkeypatch.setattr(swizzled_persistent, "compile_kernel", lambda *args: "fallback")
    monkeypatch.setattr(tuned_36, "compile_kernel", lambda *args: "tuned")
    assert compile_schedule(*args, cube_cores=32) == ("vector", rows)
    assert compile_schedule(*args, cube_cores=36) == (
        "tuned" if args[:3] in tuned_36.SHAPES else "fallback"
    )
    assert compile_schedule(*args, cube_cores=34) == "fallback"


def test_vector_nt_covers_each_weight_column_once(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.persistent import swizzled_persistent as schedule

    monkeypatch.setattr(schedule, "compile_vector_nt", lambda *args: args)
    for m, n, k, bn, depth, raw_slots, nz_slots, perm, _ in (
        schedule.compile_short_down(),
        schedule.compile_short_up(16),
        schedule.compile_short_up(32),
    ):
        vn = bn // 2
        assert k % 128 == 0 and vn % 16 == 0
        assert 2 * (max(m, 16) + bn) * 128 * depth <= 512 * 1024
        assert 2 * (raw_slots * vn + nz_slots * (vn + 1)) * 128 <= 224 * 1024
        starts = [
            (wave * 32 + core * perm % 32) * bn + sid * vn
            for wave in range(n // (32 * bn))
            for core in range(32)
            for sid in range(2)
        ]
        assert sorted(starts) == list(range(0, n, vn))


@pytest.mark.parametrize("cores", [32, 34, 36])
def test_split_k_vector_weights_preserve_board_and_reduction(monkeypatch, cores):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.persistent import (
        compile_schedule,
        splitk_persistent,
        swizzled_persistent,
        tuned_36,
    )

    args = (128, 4096, 12288, "bfloat16")
    calls = []
    monkeypatch.setattr(tuned_36, "compile_kernel", lambda *args: calls.append("tuned"))
    monkeypatch.setattr(
        splitk_persistent.tilelang,
        "compile",
        lambda f, **kwargs: calls.append(str(f.attrs["global_symbol"])),
    )
    monkeypatch.setattr(
        swizzled_persistent, "compile_vector_nt", lambda *a, split_k: calls.append((a, split_k))
    )
    compile_schedule(*args, cube_cores=cores)
    if cores == 32:
        assert calls == [((128, 4096, 12288, 512, 3, 2, 1, 1, "NORMAL_LV"), 4), "stage2"]
    elif cores == 36 and args[:3] in tuned_36.SHAPES:
        assert calls == ["tuned"]
    else:
        assert calls == ["stage1", "stage2"]


def test_single_token_retains_the_direct_schedule(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.persistent import compile_schedule, l1_direct_tail

    monkeypatch.setattr(l1_direct_tail, "compile_kernel", lambda *args: args)
    assert compile_schedule(1, 24576, 4096, "bfloat16", cube_cores=32) == (
        1,
        24576,
        4096,
        True,
        "bfloat16",
    )


def test_biased_down_splits_live_activation_rows():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _biased_tiles

    bn, bk, da, db, perm = _biased_tiles(16384, False, 32)
    assert (bn, bk, da, db, perm) == (480, 192, 2, 2, 1)
    assert 2880 % bn == 2880 % bk == 0
    assert (128 * da + bn * db) * bk * 2 <= 512 * 1024
    assert _biased_tiles(16384, True, 32) == (480, 192, 2, 2, 1)
    assert _biased_tiles(16384, False, 36) == (480, 192, 2, 2, 1)
    assert _biased_tiles(4096, False, 32) == (480, 192, 2, 2, 1)
    for live in range(1, 129):
        consumed = []
        for sid in (0, 1):
            base = sid * 64 if live > sid * 64 else 0
            count = min(64, live - base)
            assert 0 < count <= 64 and base + count <= live
            if sid * 64 < live:
                consumed.extend(range(base, base + count))
        assert consumed == list(range(live))


@pytest.mark.parametrize("m", [4096, 16384])
def test_clipped_gate_vector_addresses_and_coverage(m):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _biased_tiles, _gate_layout

    storage, stride, share = _gate_layout(m)
    assert (storage, stride, share) == (66, 480, 160)

    bn, bk, da, db, _ = _biased_tiles(m, True, 32)
    assert (bn, bk, da, db) == (480, 192, 2, 2)
    pairs = bn // 2
    pitch = 2 * stride
    assert (pairs, pitch) == (240, 960)
    for row in range(64):
        written = []
        for off in (0, 64, 128, 192):
            assert (2 * (row * pitch + off)) % 32 == 0
            assert (4 * (row * stride + 2 * off)) % 32 == 0
            assert row * stride + 2 * off + 128 <= storage * stride
            assert 2 * min(off + 64, pairs) <= stride
            assert 2 * off + 128 <= 2 * pitch
            written.extend(range(off, min(pairs, off + 64)))
        assert written == list(range(pairs))
    assert (5760 // bn) * pairs == 2880


def test_fp32_scale_power_and_residual_cover_normal_exponents():
    import math
    import struct

    for e in range(-126, 128):
        for mantissa in (0, 1, (1 << 23) - 1):
            bits = ((e + 127) << 23) | mantissa
            power_bits = ((bits >> 1) + 0x1FC00000) & 0x7F800000
            power = struct.unpack("<f", struct.pack("<I", power_bits))[0]
            reciprocal = struct.unpack("<f", struct.pack("<I", 0x7F000000 - power_bits))[0]
            assert power == math.ldexp(1.0, e // 2)
            assert power * reciprocal == 1.0
            assert 2.0**-126 <= power * power <= 2.0**126
            value = struct.unpack("<f", struct.pack("<I", bits))[0]
            for x in (value, -value):
                low = struct.unpack("<f", struct.pack("<f", x * reciprocal))[0]
                assert low * power == x


def test_mxfp4_subblock_l0_ranges():
    # Both double buffers fit, and every K plane has its own FP32 tile.
    for m in (16, 128):
        offsets = [bank * m * 256 + part * m * 32 for bank in range(2) for part in range(8)]
        assert offsets == list(range(0, 2 * m * 256, m * 32))
        assert offsets[-1] + m * 32 <= 65536
    assert 8 * 16 * 128 * 4 <= 262144
    assert [z * 8 + base + j for z in range(16) for base in (0, 4) for j in range(4)] == list(
        range(128)
    )


@pytest.mark.parametrize("m", [4096, 16384])
def test_gated_activation_transfer_uses_padded_ub_pitch(m):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _biased_tiles, _gate_layout

    storage, stride, share = _gate_layout(m)
    assert (storage, stride, share) == (66, 480, 160)

    bn, bk, da, db, _ = _biased_tiles(m, True, 32)
    assert (128 * da + bn * db) * bk * 2 <= 512 * 1024
    aligned = (bn + 63) // 64 * 64
    assert aligned == 512
    scratch = (64 + share) * bk * 2
    assert (64 + share + 2) * bk * 2 <= storage * stride * 4
    epilogue = storage * stride * 4 + aligned * 2
    assert scratch + epilogue == 213760
    assert scratch + epilogue <= 244 * 1024
    for plane in range(bk // 16):
        for sid in (0, 1):
            first = (plane * 128 + 64 * sid) * 16
            assert first * 2 % 32 == 0 and first + 64 * 16 <= bk * 128


def test_masked_fp32_subblock_vector_tails():
    for count in range(-1, 258):
        active = min(256, max(0, count))
        covered = []
        for row in range(0, active, 16):
            live = min(16, active - row)
            vectors = (live + 1) // 2
            assert live * 32 <= vectors * 64 <= 16 * 32
            assert vectors * 64 - live * 32 == (live % 2) * 32
            covered.extend(row + r for r in range(live))
        assert covered == list(range(active))


def test_aligned_expert_bias_covers_each_vector():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _biased_tiles

    bn, bk, _, _, _ = _biased_tiles(2048, False, 32)
    assert bn == 320 and bk == 192
    assert _biased_tiles(4096, False, 36) == (480, 192, 2, 2, 1)
    assert [p + j for p in range(0, bn, 64) for j in range(64)] == list(range(320))
    for r in range(64):
        for j in range(0, bn, 64):
            assert 2 * (r * bn + j) % 32 == 0 and j + 64 <= bn


@pytest.mark.parametrize("k", [2048, 4096])
def test_mxfp4_inline_scale_layout(k):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.mx_expert import inline_activation_scales

    assert inline_activation_scales(4096, 4096, k, 0, 32)
    assert not inline_activation_scales(4096, 4096, k, 0, 36)
    assert not inline_activation_scales(4096, 4096, k, 128, 32)
    assert not inline_activation_scales(24576, 4096, k, 0, 32)
    # Each vector register maps four adjacent 128-wide activation groups
    # in 16 rows to 128 pairs of E8M0 codes.
    pitch = k // 128
    packed = []
    for block in range(4):
        for h in range(k // 512):
            for lane in range(128):
                index = (16 * block + lane % 16) * pitch + 4 * h + lane // 32
                packed.extend([index, index])
    assert sorted(packed) == [i // 4 for i in range(64 * k // 32)]
    # Replay the four bursts to each half of the scale-factor tile.
    bk = 256 if k == 2048 else 512
    sf = bk // 64
    for z in range(k // bk):
        for block in range(4):
            for h in range(sf):
                for row in range(16):
                    pos = ((block * k // 64 + z * sf + h) * 16 + row) * 2
                    code = (16 * block + row) * pitch + (z * sf + h) // 2
                    assert packed[pos : pos + 2] == [code, code]
    assert (
        (128 + 256) * bk * (4 if bk == 256 else 2)
        + 128 * bk
        + 384 * 2 * sf * (4 if bk == 256 else 2)
    ) <= 524288


def test_aligned_mxfp4_weight_scale_slices():
    # 16 row groups per Cube, eight columns over each group of rows.
    assert sorted(
        (group * 16 + core % 16, (core // 16 + wave * 2) * 5 % 16)
        for group in range(2)
        for core in range(32)
        for wave in range(8)
    ) == [(r, c) for r in range(32) for c in range(16)]
    # Verify every SF_K lane, including both ends of each 128-row AIV stripe.
    for sid in (0, 1):
        for z in range(8):
            indices = [
                group * 1024 + (lane % 16) * 64 + z * 8 + lane // 16
                for group in range(8)
                for lane in range(128)
            ]
            assert max(indices) < 128 * 64
            assert [divmod(sid * 128 * 64 + j, 64) for j in indices] == [
                (sid * 128 + 16 * group + r, z * 8 + c)
                for group in range(8)
                for c in range(8)
                for r in range(16)
            ]


def test_aligned_mxfp4_four_column_waves():
    assert sorted(
        (group * 8 + core % 8, (core // 8 + wave * 4) * 5 % 16)
        for group in range(4)
        for core in range(32)
        for wave in range(4)
    ) == [(r, c) for r in range(32) for c in range(16)]


@pytest.mark.parametrize("k", [2048, 4096])
def test_masked_mxfp4_scale_columns(k):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.mx_expert import inline_activation_scales

    for limit in (64, 256):
        assert inline_activation_scales(32 * limit, 4096, k, limit, 32)
        assert not inline_activation_scales(32 * limit, 4096, k, limit, 36)
        assert not inline_activation_scales(16 * limit, 4096, k, limit, 32)
    # Reconstruct the physical scale grid in L1, including the split
    # at the midpoint of each DMA and the K512 boundaries.
    resident = k == 4096
    pitch = k // 64 if resident else 8
    covered = []
    for sid in range(2):
        for h in range(k // 1024):
            for lane in range(128):
                group = lane // 32
                start = h * 4 + sid * (k // 256) if resident else h * 8 + 2 * sid + 2 * (group // 2)
                src = (lane % 16) * (k // 128) + group + start
                step, offset = divmod(h * 128 + lane, 8 * pitch)
                dst = (2 * step + sid) * 8 * pitch + offset
                col, row = divmod(dst, 16)
                assert divmod(src, k // 128) == (row, col // 2)
                covered.append(dst)
    assert sorted(covered) == list(range(16 * k // 64))


@pytest.mark.parametrize(
    ("rows", "bk", "cols"),
    [
        (112, 256, 144),
        (144, 256, 56),
        (64, 512, 224),
        (112, 256, 64),
        (48, 512, 56),
        (56, 512, 64),
        (128, 256, 18),
        (128, 256, 28),
    ],
)
def test_register_weight_lookup_indices(rows, bk, cols):
    # Each AIV builds 128 register entries for eight independent
    # groups of 128 values. Replay all row and K offsets.
    slab = 1024 // bk
    assert rows % slab == 0 and rows * cols < 65536
    for z in range(cols // (bk // 128)):
        for block in range(rows // slab):
            for group in range(8):
                row, part = divmod(group, bk // 128)
                index = block * slab * cols + z * (bk // 128) + group + row * (cols - bk // 128)
                assert divmod(index, cols) == (block * slab + row, z * (bk // 128) + part)
                assert index < rows * cols
    for pair in range(256):
        nibbles = (pair | (pair << 4)) & 0x0F0F
        for group in range(8):
            idx = nibbles | (group * 0x1010)
            assert (idx & 255, idx >> 8) == (16 * group + pair % 16, 16 * group + pair // 16)


def _check_direct_w4a8(m, n, k, bn, bk, stages, drain):
    """Reconstruct the simultaneous UB allocations for direct byte scales."""
    from tileops._kernels.ascend.gemm.w4a8_stream import (
        _ACTIVATION_ROWS,
        _WAVE_PREFIX,
        _WIDE_ROW_STRIPES,
        _medium_direct,
        _two_output_stripes,
    )

    medium = _medium_direct(m, n, k, 32)
    expected = 4 if (m, n, k) == (192, 7168, 18432) else (medium.l1_slots if medium else 2)
    if (m, n, k) == (129, 18432, 7168):
        expected = 4
    assert drain and stages == expected and bk in (256, 512)
    assert n % bn == k % bk == bk % 256 == 0
    wide = (m, n, k) in _WIDE_ROW_STRIPES
    split = wide or bn in (96, 112)
    align = 32 if split and not medium else 16
    bm = -(-m // align) * align
    rows = bn // 2
    height, width = (bm // 2, bn) if split else (bm, rows)
    assert height * width * 2 == bm * bn and bm * bn * 4 <= 256 * 1024
    assert (bm + bn) * bk * stages <= 512 * 1024
    assert rows % (1024 // bk) == 0 and rows * (k // 128) < 65536
    assert width in (64, 96, 112, 128, 144) or (wide and width == bn and width in (224, 256))
    striped = _two_output_stripes(m, n, k, 32)
    reuse = n // bn <= 32 and height * width >= 4096
    in_place = medium.compact if medium else reuse and width in (96, 112, 128)
    output = 4 if in_place or (striped and width > 64) else 6
    scratch = 0 if reuse or striped else 4096 * 4
    scales = rows * (k // 128)
    if medium and medium.share_scales:
        assert reuse and in_place and height * width * 4 >= scales and n // bn == 32
        scales = 0
    buffers = [scratch, 4096, scales, height * width * output, bm * 4, width * 4]
    buffers += [rows * bk // 2] * (medium.packed_slots if medium else 2)
    buffers += [(rows + 1) * bk] * 2
    deferred = (m, n, k) in _WAVE_PREFIX
    waves = n // (32 * bn)
    if deferred and waves == 3:
        assert striped and bn == 192 and not scratch
        buffers[:6] = [0, 4096, 3 * scales, 4 * height * width, bm * 4, width * 12]
    share = _ACTIVATION_ROWS.get((m, n, k), 0)
    two_waves = deferred and waves == 2
    if two_waves:
        assert striped and n == 64 * bn and not scratch
        outputs = 4 if share else 8
        buffers[:6] = [0, 4096, 2 * scales, outputs * height * width, bm * 4, width * 8]
        if share:
            buffers.extend([share * bk, (share + 1) * bk] * 2)
    used = sum(-(-v // 32) * 32 for v in buffers)
    if two_waves:
        expected = 245440 if bn == 112 else 223296
        if share:
            expected -= 4 * height * width
            expected += 2 * (2 * share + 1) * bk
        assert used == expected and used <= 244 * 1024
    elif deferred:
        assert waves == 3 and used == (151488 if m == 129 else 201152) and used <= 214 * 1024
    elif wide:
        assert (
            used
            == {
                (128, 7168, 18432): 165504,
                (97, 7168, 18432): 158272,
                (129, 7168, 18432): 172736,
                (192, 7168, 18432): 194432,
                (193, 7168, 18432): 201664,
                (256, 7168, 18432): 223360,
                (257, 7168, 18432): 230592,
                (128, 7168, 2304): 151392,
                (129, 7168, 2304): 158624,
                (160, 7168, 2304): 165856,
                (161, 7168, 2304): 173088,
                (192, 7168, 2304): 180320,
                (193, 7168, 2304): 187552,
                (256, 7168, 2304): 209248,
                (129, 8192, 3584): 181824,
                (256, 8192, 3584): 239616,
            }[m, n, k]
            and used <= 244 * 1024
        )
    elif striped and (m, n, k) == (193, 8192, 28672):
        assert used == 239424 and used <= 244 * 1024
    else:
        assert used <= 214 * 1024
    assert (
        sum(max(0, min(height, m - (sid * height if split else 0))) * width for sid in range(2))
        == m * bn
    )
    return used


@pytest.mark.parametrize(
    ("lo", "hi", "n", "k", "bn", "bk"),
    [
        (1, 64, 2304, 7168, 96, 512),
        (1, 64, 3584, 8192, 112, 512),
        (1, 64, 7168, 2304, 256, 256),
        (65, 128, 7168, 2304, 224, 256),
        (1, 192, 8192, 3584, 256, 256),
        (129, 144, 18432, 7168, 192, 256),
        (65, 128, 7168, 18432, 224, 256),
        (192, 192, 7168, 18432, 224, 256),
        (65, 80, 8192, 28672, 256, 256),
        (65, 80, 18432, 7168, 192, 512),
    ],
)
def test_direct_w4a8_tile_routing(lo, hi, n, k, bn, bk):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _direct_scale_tile, config

    for m in range(lo, hi + 1):
        assert _direct_scale_tile(m, n, k, 36) is None
        if (n, k) == (18432, 7168) and 65 <= m <= 80:
            assert _direct_scale_tile(m, n, k, 32) is None
            assert config(m, n, k, 32) == (192, 512, 3, True)
            continue
        if (m, n, k) == (97, 7168, 18432):
            assert _direct_scale_tile(m, n, k, 32) == (224, 256)
            assert config(m, n, k, 32) == (224, 256, 4, True)
            assert _check_direct_w4a8(m, n, k, 224, 256, 4, True) == 158272
            continue
        if (m, n, k) == (128, 7168, 18432):
            assert _direct_scale_tile(m, n, k, 32) == (224, 256)
            assert config(m, n, k, 32) == (224, 256, 4, True)
            assert _check_direct_w4a8(m, n, k, 224, 256, 4, True) == 165504
            continue
        if (n, k) in ((7168, 18432), (8192, 28672)) and 65 <= m <= 128:
            assert _direct_scale_tile(m, n, k, 32) is None
            assert config(m, n, k, 32) == (bn, 512 if m <= 96 else 256, 3 if m <= 96 else 4, True)
            continue
        if (m, n, k) in {
            (256, 7168, 2304),
            (193, 7168, 2304),
            (160, 7168, 2304),
            (256, 8192, 3584),
            (128, 7168, 2304),
            (192, 7168, 2304),
            (129, 8192, 3584),
            (129, 7168, 2304),
            (161, 7168, 2304),
        }:
            bn = n // 32
            assert config(m, n, k, 32) == (bn, 256, 4, True)
            _check_direct_w4a8(m, n, k, bn, 256, 4, True)
            continue
        depth = 4 if (m, n, k) == (192, 7168, 18432) else 2
        if (m, n, k) == (129, 18432, 7168):
            depth = 4
        assert config(m, n, k, 32) == (bn, bk, depth, True)
        _check_direct_w4a8(m, n, k, bn, bk, depth, True)


@pytest.mark.parametrize("m", [1024, 4096])
def test_w4a8_prefill_panel_visits(m):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _row_panels, config

    n, k = 7168, 18432
    assert _row_panels(m, n, k, 32) == (256, 3, 2, 112)
    assert config(m, n, k, 32) == (112, 256, 3, True)
    assert _row_panels(m, n, k, 36) is None
    for edge in (m - 1, m + 1):
        assert _row_panels(edge, n, k, 32) is None
    groups = m // 512
    tiles = n // 112
    assert groups * 512 == m and tiles == 64
    seen = []
    for t in range(groups * tiles):
        group, column = t // tiles, t % tiles
        for bank in range(2):
            for sid in range(2):
                first = group * 512 + bank * 256 + sid * 128
                seen.append((first, column))
    assert sorted(seen) == [(r, c) for r in range(0, m, 128) for c in range(tiles)]
    assert (512 + 112) * 256 * 3 <= 512 * 1024
    assert 2 * 256 * 128 * 4 == 256 * 1024
    ub = 20480 + 56 * 144 * 3 + 3 * (56 * 128 + 57 * 256) + 128 * 112 * 6 + 4 * (m + 112)
    assert ub <= 214 * 1024


@pytest.mark.parametrize(
    ("lo", "hi", "n", "k", "bn", "bk", "depth", "raw", "compact"),
    [
        (129, 144, 7168, 18432, 224, 256, 4, 2, True),
        (257, 272, 7168, 18432, 224, 256, 2, 2, True),
        (385, 400, 7168, 18432, 112, 256, 3, 2, False),
        (129, 144, 8192, 28672, 256, 256, 2, 2, True),
        (257, 272, 8192, 28672, 128, 256, 4, 2, False),
        (257, 272, 18432, 7168, 192, 256, 4, 2, True),
    ],
)
def test_medium_direct_schedule(lo, hi, n, k, bn, bk, depth, raw, compact):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _medium_direct, _row_panels, config

    for m in range(lo, hi + 1):
        assert _medium_direct(m, n, k, 36) is None
        if (m, n, k) == (129, 8192, 28672):
            assert _medium_direct(m, n, k, 32) is None
            assert _row_panels(m, n, k, 32) == (144, 4, 1, 256)
            assert config(m, n, k, 32) == (256, 256, 4, True)
            continue
        chosen = _medium_direct(m, n, k, 32)
        if (m, n, k) in {(257, 7168, 18432), (385, 7168, 18432)}:
            assert chosen.l1_slots == 4 and not chosen.share_scales
            expected_depth = 4
        else:
            expected_depth = depth
        assert chosen.packed_slots == raw and chosen.compact == compact
        assert config(m, n, k, 32) == (bn, bk, expected_depth, True)
        assert _row_panels(m, n, k, 32) is None
        _check_direct_w4a8(m, n, k, bn, bk, expected_depth, True)
        height = hi // 2 if bn == 112 else hi
        assert height % 8 == 0
        for sid in (0, 1):
            first = sid * height if bn == 112 else 0
            assert first < m and first + height <= hi
            assert first + min(height, m - first) <= m


def test_w4a8_compact_drain_three_waves():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _medium_direct

    for m in range(257, 273):
        schedule = _medium_direct(m, 18432, 7168, 32)
        assert schedule.compact and schedule.bn == 192 and schedule.bk == 256
        assert schedule.stream_weights and schedule.retain_activation
        assert 32 * 3 * schedule.bn == 18432
    # The first vector writes 32 values, the second writes 64. The next
    # row's FP32 input stays intact even at the last vector store.
    width = schedule.bn // 2
    for row in range(272):
        dst = 2 * row * width
        assert dst % 32 == 0 and (dst + 2 * (width - 64)) % 32 == 0
        assert dst + 2 * width <= 4 * (row + 1) * width


def test_masked_mxfp4_scale_groups_in_one_vector_call():
    # Each K256 iteration consumes two activation scale words and eight
    # weight scale words in the order of the 32-element dot products.
    pairs = [(2 * z + g, 8 * z + 4 * g + h) for z in range(16) for g in range(2) for h in range(4)]
    assert pairs == [(word // 4, word) for word in range(128)]
    for column in range(64):
        offsets = [column * 136 + word for _, word in pairs]
        assert offsets == list(range(column * 136, column * 136 + 128))
        assert offsets[-1] < 64 * 136


def test_three_panels_full_columns():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _row_panels

    seg, depth, count, bn = _row_panels(513, 18432, 7168, 32)
    assert (seg, depth, count, bn) == (176, 4, 3, 192)
    assert (seg + bn) * depth * 256 == 376832
    assert count * 32 * bn == 18432
    for wave in range(3):
        rows = []
        for panel in range(count):
            start = panel * seg
            for off, size in ((0, 80), (80, 96)):
                rows.extend(range(start + off, min(513, start + off + size)))
                assert off * 16 + (bn - 16) * seg + size * 16 <= seg * bn
        assert rows == list(range(513))
        assert (wave + 1) * 96 * 56 <= 65536
    assert 3 * 96 * 56 + 4096 + 2 * (96 * 128 + 97 * 256) + 4 * (528 + 288 + 176 * 96) == 165312


@pytest.mark.parametrize(
    ("m", "n", "k", "dtype", "bk", "depth", "raw", "nz", "keep", "ub"),
    [
        (64, 6144, 4096, "bfloat16", 256, 5, 3, 2, 1, 173312),
        (128, 6144, 4096, "bfloat16", 256, 4, 2, 2, 0, 198144),
        (1, 4096, 14336, "bfloat16", 512, 5, 3, 2, 1, 171328),
        (64, 4096, 14336, "bfloat16", 512, 4, 2, 2, 0, 157184),
        (1, 10240, 8192, "bfloat16", 256, 4, 2, 1, 0, 142400),
        (64, 10240, 8192, "bfloat16", 256, 4, 2, 1, 0, 197888),
        (1, 8192, 28672, "bfloat16", 512, 3, 2, 1, 0, 209984),
        (64, 8192, 28672, "bfloat16", 256, 4, 3, 2, 1, 214272),
        (1, 3584, 18944, "bfloat16", 512, 5, 3, 2, 1, 171328),
        (64, 3584, 18944, "bfloat16", 512, 4, 2, 2, 0, 157184),
        (1, 8192, 29568, "bfloat16", 384, 4, 2, 2, 0, 210240),
        (64, 8192, 29568, "bfloat16", 384, 4, 2, 1, 1, 197760),
        (64, 4096, 14336, "float16", 512, 3, 2, 1, 1, 123904),
    ],
)
def test_int8_streamed_weight_layout(m, n, k, dtype, bk, depth, raw, nz, keep, ub):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.int8 import _WEIGHT_STREAMS

    assert _WEIGHT_STREAMS[m, n, k, dtype] == (bk, depth, raw, nz, bool(keep))
    cores = 28 if n == 3584 else 32
    bn = n // cores
    bm = max(m, 16)
    vn = bn // 2
    pitch = (vn + 63) // 64 * 64
    assert k % bk == 0 and bn * cores == n and vn % 16 == 0
    assert sorted(
        core * bn + sid * vn + j
        for core in range(cores)
        for sid in (0, 1)
        for offset in range(0, pitch, 64)
        for j in range(offset, min(vn, offset + 64))
    ) == list(range(n))
    assert depth >= max(raw, nz) and min(raw, nz) > 0
    assert (bm + bn) * depth * bk <= 524288 and 4 * bm * bn <= 262144
    assert (vn * raw + (vn + 1) * nz) * bk + bm * pitch * 6 + (bm + pitch) * 4 == ub <= 232 * 1024
    spans = [(0, 128), (128, 256)] if bk == 384 else [(x, 256) for x in range(0, bk, 256)]
    assert [col for first, length in spans for col in range(first, first + length)] == list(
        range(bk)
    )
    for plane in range(bk // 32):
        # No guard row is copied; both subblocks fill one contiguous L1 plane.
        first = plane * (vn + 1) * 32
        assert first + vn * 32 <= (vn + 1) * bk
        left = plane * bn * 32
        assert left + 2 * vn * 32 == (plane + 1) * bn * 32 <= bn * bk


@pytest.mark.parametrize("bk", [256, 512])
def test_w4a8_interleaved_index_order(bk):
    # One block processes eight groups of 128 values. Each SIMD register
    # lookup returns the rows of one group before the scatter to NZ.
    slab = 1024 // bk
    stride = slab + 1
    recovered = {}
    for j in range(2):
        for lane in range(256):
            packed = j * 256 + lane
            group = 4 * j + lane // 64
            for nibble in (0, 1):
                reg, pos = divmod(lane * 2 + nibble, 256)
                row = (2 * j + reg) // (bk // 256)
                plane = (8 * reg if bk == 512 else 0) + pos // 32
                slot = (plane * stride + row) * 32 + pos % 32
                assert slot not in recovered and row < slab
                recovered[slot] = (packed, nibble, group)
    expected = {
        (plane * stride + row) * 32 + lane: (
            row * (bk // 2) + plane * 16 + lane // 2,
            lane % 2,
            row * (bk // 128) + plane // 4,
        )
        for row in range(slab)
        for plane in range(bk // 32)
        for lane in range(32)
    }
    assert recovered == expected


def test_masked_projection_selects_only_the_measured_grid(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe import streaming_projection as sp

    monkeypatch.setattr(sp, "_masked_projection", lambda: "streamed")
    monkeypatch.setattr(sp.tilelang, "compile", lambda *args, **kwargs: "regular")
    select = sp._direct_projection.__wrapped__
    assert select(4096, 4096, 7168, 128, 128, 3, cores=32, masked=True) == "streamed"
    assert select(4096, 4096, 7168, 128, 128, 3, cores=36, masked=True) == "regular"
    assert select(4096, 4096, 7168, 128, 128, 3, cores=32) == "regular"
    assert (
        select(4096, 4096, 7168, 128, 128, 3, cores=32, masked=True, dtype="float16") == "regular"
    )


def test_fp8_expert_pair_visits_each_active_row_tile():
    # Active row counts change how many column jobs each expert contributes.
    starts = [core % 2 * 16 + core // 2 for core in range(32)]
    assert sorted(starts) == list(range(32))
    assert all(starts[i] % 16 == starts[i + 1] % 16 for i in range(0, 32, 2))
    for counts in ([0, 1, 63, 64, 65, 96, 127, 128], [128, 64] * 4):
        tasks = []
        for first in starts:
            index = first
            for g, count in enumerate(counts):
                tiles = ((count + 63) // 64) * 16
                while index < tiles:
                    tasks.append((g, index // 16, index % 16))
                    index += 32
                index -= tiles
        assert sorted(tasks) == [
            (g, r, c)
            for g, count in enumerate(counts)
            for r in range((count + 63) // 64)
            for c in range(16)
        ]


@pytest.mark.parametrize(
    ("gated", "share"), [(True, 144), (True, 160), (False, 64), (False, 80), (False, 88)]
)
def test_mixed_weight_panel_has_no_gaps(gated, share):
    bn = 480 if gated else 320
    cube = bn - 2 * share
    for plane in range(12):
        blocks = list(range(cube))
        for sid in range(2):
            start = cube + sid * share
            blocks.extend(range(start, start + share))
            assert (plane * bn + start + share) * 16 <= 192 * bn
        assert blocks == list(range(bn))
    if gated:
        scratch = (share + 64) * 192 * 2
        # NZ stripes alias the FP32 result only until the last Cube read.
        base = 0
        for rows in (share, 64):
            for plane in range(12):
                first = base + plane * (rows + 1) * 16
                end = first + rows * 16
                assert first % 16 == 0 and end <= base + (plane + 1) * (rows + 1) * 16
            base += (rows + 1) * 192
        assert base * 2 <= (129 * 240 if share == 160 else 128 * 256) * 4
        assert all((r * 192 + 64 + 128) * 2 <= scratch for r in range(share + 64))
    else:
        scratch = (2 * (64 + 1) + 2 * share + 1) * 192 * 2
    epilogue = (157120 if share == 160 else 164352) if gated else 128 * 160 * 6 + 320
    assert scratch + epilogue <= 240 * 1024
    if not gated:
        assert [
            j for start, count in ((0, 64), (64, 32), (96, 64)) for j in range(start, start + count)
        ] == list(range(160))


@pytest.mark.parametrize(
    ("m", "n", "k", "depth"),
    [
        (384, 7168, 18432, 4),
        (513, 7168, 18432, 4),
        (576, 7168, 18432, 4),
        (577, 7168, 18432, 4),
        (513, 8192, 28672, 4),
        (129, 8192, 28672, 4),
        (193, 8192, 28672, 4),
    ],
)
def test_serial_row_panels_match_input_and_drain(m, n, k, depth):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _row_panels, config

    if (m, n, k) == (193, 8192, 28672):
        assert _row_panels(m, n, k, 32) is None
        bn, bk, stages, drain = config(m, n, k, 32)
        h, count = 208, 1
        assert _check_direct_w4a8(m, n, k, bn, bk, stages, drain) == 239424
    else:
        h, stages, count, bn = _row_panels(m, n, k, 32)
    assert count == (1 if m <= 193 else 2 if m == 384 else 3) and depth == stages
    if n == 7168 and m in (513, 576):
        assert (h, bn) == (176 if m == 513 else 192, 224)
        assert n == bn * 32 and h * bn * 4 <= 262144
        assert (h + bn) * 256 * depth <= 524288
    assert config(m, n, k, 32) == (bn, 256, depth, True)
    assert _row_panels(m, n, k, 36) is None
    if m == 577:
        from tileops._kernels.ascend.gemm.w4a8_stream import _ROW_SECTIONS

        assert _ROW_SECTIONS == ((0, 384, 192), (384, 577, 208))
        assert [idx for start, end, _ in _ROW_SECTIONS for idx in range(start, end)] == list(
            range(m)
        )
        assert h == max(item[2] for item in _ROW_SECTIONS)
    else:
        assert [j * h + r for j in range(count) for r in range(min(h, m - j * h))] == list(range(m))
    width = bn // 2
    assert [
        core * bn + sid * width + c for core in range(32) for sid in range(2) for c in range(width)
    ] == list(range(n))
    assert k % (256 * depth) == 0 and width % 4 == 0
    for r in range(h):
        base = r * width
        assert (base + width) * 2 <= (r + 1) * width * 4
        assert (base + width - 64) * 2 % 32 == 0


_EXPECTED_DECODE = {
    (7168, 18432): (128, 224),
    (8192, 28672): (80, 256),
    (28672, 8192): (64, 224),
    (18432, 7168): (80, 192),
}


def _check_decode_storage(m, n, k, bn, bk, stages, drain):
    h = -(-m // 16) * 16
    rows = bn // 2
    assert (
        drain and bn == _EXPECTED_DECODE[n, k][1] and bk == (256 if n == 7168 and m > 96 else 512)
    )
    assert h * bn * 4 <= 262144 and (bn + h) * bk * stages <= 524288 and stages in (2, 3, 4)
    assert k % bk == 0 and rows % (1024 // bk) == 0 and rows * (k // 128) < 65536
    scales = rows * (k // 128)
    values = h * rows * 4
    common = 4096 + 4 * (h + rows) + rows * bk + 2 * (rows + 1) * bk
    if (n == 8192 and h > 32) or (n == 7168 and h > 64):
        assert 32 * bn == n
        assert common + max(scales, values) <= 244 * 1024
    else:
        assert common + scales + values <= 244 * 1024


@pytest.mark.parametrize(("n", "k"), list(_EXPECTED_DECODE))
def test_decode_column_coverage(n, k):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _decode_tile, config

    limit, bn = _EXPECTED_DECODE[n, k]
    assert _decode_tile(0, n, k, 32) is None and _decode_tile(limit + 1, n, k, 32) is None
    rows = bn // 2
    assert [
        wave * 32 * bn + core * bn + sid * rows + c
        for wave in range(n // (32 * bn))
        for core in range(32)
        for sid in (0, 1)
        for c in range(rows)
    ] == list(range(n))
    for m in range(1, limit + 1):
        assert _decode_tile(m, n, k, 36) is None
        h = -(-m // 16) * 16
        width, bk, depth = _decode_tile(m, n, k, 32)
        assert width == bn and config(m, n, k, 32) == (bn, bk, depth, True)
        _check_decode_storage(m, n, k, bn, bk, depth, True)
        if (m, n, k) == (128, 7168, 18432):
            assert _check_direct_w4a8(m, n, k, bn, bk, depth, True) == 165504
        groups = bk // 128
        assert [z * groups + g for z in range(k // bk) for g in range(groups)] == list(
            range(k // 128)
        )
        # All waves use the same forward order in the producer and consumer.
        turns = k // bk
        for w in range(n // (32 * bn)):
            for z in range(turns):
                seq = w * turns + z
                slot = seq % depth
                assert seq % 2 == z % 2
                a_end = (slot + 1) * h * bk
                b_start = depth * h * bk + slot * bn * bk
                b_end = b_start + bn * bk
                assert a_end <= b_start and b_end <= 512 * 1024
                if depth == 2:
                    assert slot == z % 2


def _wide_decode_ub(bm, rows, k):
    if k == 28672 and bm > 32:
        return (
            4096
            + 2 * rows * 256
            + 2 * (rows + 1) * 512
            + 4 * (bm + rows)
            + max(4 * bm * rows, rows * (k // 128))
        )
    return (
        4096
        + rows * (k // 128)
        + 2 * rows * 256
        + 2 * (rows + 1) * 512
        + 4 * (bm + rows + bm * rows)
    )


@pytest.mark.parametrize("m", [1, 16, 17, 32, 33, 48, 49, 64])
def test_w4a8_512_decode_traversal(m):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _decode_tile, config

    n, k = 28672, 8192
    bn, bk, depth, drain = config(m, n, k, 32)
    assert (bn, bk, drain) == (224, 512, True) and depth == 3
    assert not _decode_tile(m, n, k, 36) and not _decode_tile(65, n, k, 32)
    assert [
        wave * 32 * bn + core * bn + sid * 112 + j
        for wave in range(4)
        for core in range(32)
        for sid in (0, 1)
        for j in range(112)
    ] == list(range(n))
    assert [4 * z + g for z in range(k // bk) for g in range(4)] == list(range(k // 128))
    assert _wide_decode_ub(-(-m // 16) * 16, 112, k) <= 244 * 1024


@pytest.mark.parametrize("m", [1, 16, 17, 32, 33, 48, 49, 64])
def test_w4a8_single_wave_decode_tile(m):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _decode_tile, config

    n, k = 8192, 28672
    assert config(m, n, k, 32) == (256, 512, [2, 2, 2, 3, 3][(m - 1) // 16], True)
    assert not _decode_tile(81, n, k, 32) and not _decode_tile(m, n, k, 36)
    h = -(-m // 16) * 16
    assert _wide_decode_ub(h, 128, k) <= 244 * 1024
    assert 2 * (h + 256) * 512 <= 512 * 1024 and n == 32 * 256 and k // 512 == 56


@pytest.mark.parametrize(("n", "k", "depth"), [(5120, 25600, 3), (4096, 14336, 4)])
def test_affine_k_pair_slots_and_group_order(n, k, depth):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a16 import _PAIRED_K

    m = 128
    slots = 3 if n == 5120 else 2
    assert _PAIRED_K[m, n, k] == (depth, slots)
    bn = n // 32
    assert bn in (128, 160) and k % 256 == 0
    assert depth * 2 * (m + bn) * 256 <= 512 * 1024
    assert slots * max(m, bn) * 64 * 2 <= 65536
    # The K64 counter is not reset when the K256 source advances.
    turns = [
        (4 * z + 2 * part + j) % slots for z in range(k // 256) for part in (0, 1) for j in (0, 1)
    ]
    assert turns == [q % slots for q in range(k // 64)]
    assert turns[::4][:3] == ([0, 1, 2] if slots == 3 else [0, 0, 0])
    assert [
        z * 256 + g * 128 + h * 64 for z in range(k // 256) for g in range(2) for h in range(2)
    ] == list(range(0, k, 64))
    assert sorted((i * 13) % 32 for i in range(32)) == list(range(32))
    assert [2 * z + j for z in range(k // 256) for j in range(2)] == list(range(k // 128))


def test_fp8_shared_scale_prefetch_buffers():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import (
        _SHARED_ACTIVATION,
        _scale_buffers,
        _shared_schedule,
    )

    for m, n, k in _SHARED_ACTIVATION:
        for per_row in (False, True):
            slots, outputs, strips = _scale_buffers(m, n, k, per_row)
            if not per_row or (m, n, k) not in {
                (4096, 2112, 7168),
                (4096, 4096, 7168),
                (4096, 7168, 16384),
            }:
                assert (slots, outputs, strips) == (1, 2, 1)
                continue
            span, _, _ = _shared_schedule(m, n, k, per_row)
            assert (slots, outputs) == (2, 1)
            assert (span, strips) == ((14, 1) if k == 7168 else (16, 2))
            height = 64 // strips
            assert [strip * height + r for strip in range(strips) for r in range(height)] == list(
                range(64)
            )
            # Four partials and two accumulators remain in FP32.
            live = 6 * 64 * 128 * 4 + outputs * height * 128 * 2 + slots * (64 + 256) * span * 4
            assert live == (248832 if k == 7168 else 245760) and live <= 244 * 1024
            rounds = k // 128 // span
            assert [j % slots for j in range(rounds)] == [0, 1] * (4 if k == 16384 else 2)
            assert [
                j * span + 2 * t + h
                for j in range(rounds)
                for t in range(span // 2)
                for h in (0, 1)
            ] == list(range(k // 128))


def test_fp8_shifted_weight_tail():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _shared_schedule

    n = 2112
    for per_row in (False, True):
        span, window, flag = _shared_schedule(4096, n, 7168, per_row)
        assert (span, window, flag) == ((14, 8, None) if per_row else (28, 16, None))
        seen = []
        for tile in range(9):
            start = min(tile * 256, n - 256)
            assert start >= 0 and start + 256 <= n
            for j in range(256) if tile < 8 else range(192, 256):
                col = start + j
                if not per_row:
                    assert min(2 * tile, 15) + j // 128 == col // 128 < 17
                seen.append(col)
        assert seen == list(range(n))


def test_short_fp8_scale_gather_coverage():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _VECTOR_SCALES

    for (_m, n, k), pad in _VECTOR_SCALES.items():
        padded = -(-n // 256) * 256
        width = 64 if padded != n else max(128, n // 64)
        assert padded % width == 0 and padded // width <= 64
        assert all(start + width <= n or start >= n for start in range(0, padded, width))
        groups = k // 128
        pitch = groups + pad
        assert n % width == 0 and n // width <= 64 and width % 64 == 0
        assert 4 * width * (pitch + groups) <= 232 * 1024
        for group in range(groups):
            indices = [
                (block * 64 + lane) * pitch + group
                for block in range(width // 64)
                for lane in range(64)
            ]
            assert indices == list(range(group, width * pitch, pitch))


def test_masked_fp32_expert_scale_blocks():
    # Each gather returns eight adjacent values from each of eight rows.
    pitch = 128 + 8
    for z in range(16):
        data = []
        for group in range(8):
            base = group * 8 * pitch + z * 8
            addresses = [base + lane * pitch for lane in range(8)]
            assert all((4 * pos) % 32 == 0 and pos + 8 <= 64 * pitch for pos in addresses)
            data.append([pos + i for pos in addresses for i in range(8)])
        for stride in (1, 2, 4):
            for first in range(0, 8, 2 * stride):
                for lane in range(first, first + stride):
                    merged = data[lane] + data[lane + stride]
                    data[lane] = merged[::2]
                    data[lane + stride] = merged[1::2]
        assert data == [[row * pitch + z * 8 + i for row in range(64)] for i in range(8)]


def test_masked_fp32_expert_scale_prefetch():
    # Each 64 by 128 scale table reserves 8 additional elements per row.
    pitch = 136
    table = 64 * pitch
    assert 63 * pitch + 127 < table
    assert (
        256 + 4 * 8192 + 2 * 18688 + 4 * (2 * table + 3 * 16 * 32) + 16 * 64 * (8 * 8 + 6)
        == 217856
        <= 214 * 1024
    )
    for tiles in range(1, 17):
        for tile in range(tiles):
            for z in range(16):
                assert (tile * 16 + z) % 4 == z & 3
                assert z & 3 != (z + 1) & 3
    for packed in range(256):
        # The 16 E2M1 codes are repeated in all 16 register segments.
        codebook = tuple(range(16)) * 16
        assert codebook[packed] == packed & 15
        assert codebook[packed >> 4] == packed // 16
    for counts in ([0, 1, 0, 5, 11, 16, 17, 255, 256], [11, 5] * 16):
        active = [g for g, count in enumerate(counts) if count > 0]
        reads = [(index % 2, g, r) for index, g in enumerate(active) for r in range(counts[g])]
        assert [(g, r) for _, g, r in reads] == [
            (g, r) for g, count in enumerate(counts) for r in range(count)
        ]
        assert [slot for slot, _, r in reads if r == 0] == [j % 2 for j in range(len(active))]


@pytest.mark.parametrize("per_row", [True, False])
def test_short_fp8_pair_drain(per_row):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _scale_buffers, _shared_schedule

    shape = (4096, 32768, 512)
    span, _, flag = _shared_schedule(*shape, per_row)
    assert (span, flag) == (4, None)
    assert _scale_buffers(*shape, per_row) == (1, 2, 1)
    for panel in (0, 1):
        assert [(2 * pair + j, 2 * panel + j) for pair in range(2) for j in range(2)] == [
            (h, 2 * panel + h % 2) for h in range(span)
        ]
    assert (
        6 * 64 * 128 * 4 + 2 * 64 * 128 * 2 + 4 * 64 * 4 + 4 * (4 * 256 if per_row else 8)
        <= 244 * 1024
    )


def test_fp8_pair_fusion_paths():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import (
        _SHARED_ACTIVATION,
        _pair_fusion,
        _scale_buffers,
        _shared_schedule,
    )

    for shape in _SHARED_ACTIVATION:
        for per_row in [True, False]:
            start, finish = _pair_fusion(*shape, per_row)
            if shape == (4096, 32768, 512):
                assert start and finish
            elif shape == (4096, 7168, 2048) and not per_row:
                assert start and not finish
            elif shape == (4096, 24576, 1536):
                assert (start, finish) == (not per_row, per_row)
            else:
                assert not start and not finish
                continue
            span, _, flag = _shared_schedule(*shape, per_row)
            assert flag is None and span * 128 == shape[2]
            assert _scale_buffers(*shape, per_row) == (1, 2, 1)
            ops = [(g, start and g == 0, finish and g == span // 2 - 1) for g in range(span // 2)]
            assert sum(x for _, x, _ in ops) == int(start)
            assert sum(x for _, _, x in ops) == int(finish)
            assert not any(x and y for _, x, y in ops)


def test_fp8_decode_scale_grid_matches_prefill():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _DECODE_HEIGHT, _VECTOR_SCALES

    selected = {(n, k) for m, n, k in _VECTOR_SCALES if m == 128}
    assert selected == {
        (32768, 512),
        (24576, 1536),
        (7168, 16384),
        (4096, 7168),
        (2112, 7168),
        (576, 7168),
    }
    for n, k in selected:
        assert (n, k) in _DECODE_HEIGHT
        if (4096, n, k) in _VECTOR_SCALES:
            assert _VECTOR_SCALES[128, n, k] == _VECTOR_SCALES[4096, n, k]
        else:
            assert n % 256 == 64 and _VECTOR_SCALES[128, n, k] == 0


def test_fp8_paired_transfers():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _PAIRED_TRANSFERS, _SHARED_ACTIVATION

    assert {(4096, 32768, 512, False)} == _PAIRED_TRANSFERS
    for m, n, k, _ in _PAIRED_TRANSFERS:
        assert (m, n, k) in _SHARED_ACTIVATION and m == 4096 and k % 256 == 0
    assert 2 * 128 * 256 * 4 == 256 * 1024
    for panel in range(2):
        for j in range(2):
            assert panel * 128 * 256 + j * 128 * 128 == (2 * panel + j) * 128 * 128
        assert sorted(
            r * 256 + j * 128 + h * 64 for j in range(2) for r in range(64) for h in range(2)
        ) == list(range(0, 64 * 256, 64))


def test_w4a8_register_table_shapes():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _REGISTER_TABLES, _direct_scale_tile

    assert {(1, 2304, 7168)} == _REGISTER_TABLES
    for shape in _REGISTER_TABLES:
        assert _direct_scale_tile(*shape, 36) is None
        bn, bk = _direct_scale_tile(*shape, 32)
        assert (bn, bk) == (96, 512)
        assert shape[1] % bn == shape[2] % bk == 0


def test_w4a8_two_stripe_drain():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _two_output_stripes

    assert _two_output_stripes(192, 7168, 18432, 32)
    assert not _two_output_stripes(192, 7168, 18432, 36)
    assert _two_output_stripes(193, 7168, 18432, 32)
    for m in [191, 194]:
        assert not _two_output_stripes(m, 7168, 18432, 32)
    # The L0C pointer advances in 16-element NZ rows, retaining the
    # full leading dimension for each of the fourteen column planes.
    cut = 96
    starts = [(plane * 192 + off) * 16 for plane in range(14) for off in (0, cut)]
    assert len(starts) == 28 and starts[-1] + (192 - cut) * 16 == 192 * 224
    assert starts == sorted(starts)
    assert 4 * (192 + 224) * 256 <= 512 * 1024
    assert (
        192 * 112 * 4 + 4096 + 112 * 144 + 4 * (192 + 224) + 2 * (112 * 128 + 113 * 256)
    ) == 194432


def test_w4a8_stripe_row_and_column_ownership():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import (
        _STRIPES,
        _WIDE_ROW_STRIPES,
        _two_output_stripes,
        config,
    )

    assert _STRIPES == {
        (128, 7168, 2304): (96, 4),
        (129, 7168, 2304): (64, 4),
        (160, 7168, 2304): (96, 4),
        (161, 7168, 2304): (96, 4),
        (192, 7168, 2304): (96, 4),
        (193, 7168, 2304): (96, 4),
        (256, 7168, 2304): (128, 4),
        (97, 7168, 18432): (32, 4),
        (128, 7168, 18432): (64, 4),
        (129, 7168, 18432): (64, 4),
        (192, 7168, 18432): (96, 4),
        (193, 7168, 18432): (96, 4),
        (256, 7168, 18432): (128, 4),
        (257, 7168, 18432): (160, 4),
        (385, 7168, 18432): (176, 4),
        (129, 8192, 3584): (64, 4),
        (256, 8192, 3584): (128, 4),
        (193, 8192, 28672): (112, 4),
        (257, 8192, 28672): (128, 4),
        (129, 18432, 7168): (64, 4),
        (257, 18432, 7168): (144, 4),
    }
    for (m, n, k), (cut, expected_depth) in _STRIPES.items():
        assert _two_output_stripes(m, n, k, 32)
        assert not _two_output_stripes(m, n, k, 36)
        bn, bk, depth, drain = config(m, n, k, 32)
        bm = -(-m // 16) * 16
        assert (
            depth == expected_depth
            and (bm + bn) * bk * depth <= 524288
            and 4 * bm * bn <= 262144
            and drain
        )
        assert cut % 16 == 0
        split = bn == 112 or (m, n, k) in _WIDE_ROW_STRIPES
        width = bn if split else bn // 2
        assert width in (64, 96, 112, 128, 224, 256) and n % (bn * 32) == 0
        nx = []
        for start, h in [(0, cut), (cut, bm - cut)]:
            count = h // 2 if split else h
            for sid in (0, 1):
                row = start + sid * count if split else start
                col = 0 if split else sid * width
                assert row < m and row + count <= bm
                nx.extend((r, col) for r in range(row, min(m, row + count)))
        assert sorted(nx) == [(r, c) for r in range(m) for c in range(0, bn, width)]
        scratch = (
            4096
            + (bn // 2) * (k // 128)
            + 4 * (bm + width)
            + 2 * ((bn // 2) * 128 + (bn // 2 + 1) * 256)
        )
        assert scratch + bm * bn * (3 if width == 64 else 2) <= 244 * 1024


def test_down_weight_stripe_alignment():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _biased_tiles, _down_weight_rows

    for m in (4096, 16384):
        bn, bk, _, _, _ = _biased_tiles(m, False, 32)
        share = _down_weight_rows(m)
        cube = bn - 2 * share
        assert (cube, share, bk) == (160, 160, 192)
        assert 2 * (64 + share) * bk + 66 * bn * 4 + 512 * 2 == 213760
        for plane in range(12):
            begin = (plane * bn + cube) * 32
            second = begin + share * 32
            assert begin % 32 == second % 32 == 0
            assert second + share * 32 == (plane + 1) * bn * 32
    assert _down_weight_rows(2048) == 80


def test_fp8_multi_product_banks():
    from tileops._kernels.ascend.gemm.fp8 import _MULTI_PRODUCT

    for (m, n, k, per_row), (step, span, window) in _MULTI_PRODUCT.items():
        assert m % (128 * window) == 0 and (n % 256 == 0 or n == 2112) and k % (128 * span) == 0
        assert step in (3, 4) and span % step == 0 and (span // step) % 2 == 0
        if step == 3:
            assert k == 1536 and span == 12
            if m == 128:
                assert per_row and window == 1 and n == 24576
            else:
                assert m == 4096 and window == 32
        assert 4 * 256 * step * 128 <= 524288
        assert step * 128 * 128 <= 65536 and step * 128 * 128 * 4 <= 262144
        versions = [2 if step == 3 or j < 2 else 1 for j in range(step)]
        assert sum(versions) == 6
        stream = per_row and span > 16
        sb = 2 * step * 128 if stream else (128 * span if per_row else k // 128)
        if k == 2048:
            assert (m, window) in ((4096, 32), (128, 1)) and n == 7168 and span == 16
            if m == 128:
                assert n // 128 == 2 * 28
            assert 128 * k + 4 * 128 * step * 128 == 512 * 1024
            sb *= 2
        if k == 1536:
            assert 128 * k + 4 * 128 * step * 128 == 384 * 1024
            assert n // 128 == 192
            sb = 2 * (-(-sb // 8) * 8)
        ub = 7 * 64 * 128 * 4 + 4 * (64 * span + sb)
        if (m, n, k, per_row) == (4096, 7168, 16384, False):
            assert span == 32
            ub += 64 * span * 4  # second activation-scale window
            assert ub == 246272
        if k == 1536:
            if m == 128:
                assert per_row and window == 1 and n // 128 == 6 * 32
                ub += 2 * 128 * (16 - span) * 4
                assert ub == 248832
            else:
                assert ub == (244736 if per_row else 232576)
        assert ub <= 244 * 1024
        if k == 2048:
            assert ub == (249856 if per_row else 233600)
        if stream:
            assert (
                ub
                == {
                    (4096, 2112, 7168): 242 * 1024,
                    (128, 2112, 7168): 242 * 1024,
                    (4096, 7168, 16384): 244 * 1024,
                    (4096, 4096, 7168): 242 * 1024,
                    (128, 4096, 7168): 242 * 1024,
                }[m, n, k]
            )

        count = -(-n // 128)
        columns = []
        for tile in range(count):
            start = min(n - 128, tile * 128)
            assert start >= 0 and start + 128 <= n
            for j in range(tile * 128 - start, 128):
                col = start + j
                assert col // 128 == tile
                columns.append(col)
        assert columns == list(range(n))


@pytest.mark.parametrize("per_row", [False, True])
def test_fp8_k512_resident_grid(per_row):
    from tileops._kernels.ascend.gemm.fp8 import _RESIDENT_K512

    width = _RESIDENT_K512[per_row]
    assert width in (2, 4, 8, 16)
    # 32 row tiles, 256 column tiles. Each column panel belongs to one core.
    assignments = [
        (slab * width + core % width, t * (32 // width) + core // width)
        for slab in range(32 // width)
        for core in range(32)
        for t in range(256 * width // 32)
    ]
    assert sorted(assignments) == [(r, c) for r in range(32) for c in range(256)]
    assert all(4 * c + 3 < 1024 for _, c in assignments)
    scale_bytes = 64 * 4 * 4 + 4096
    assert 6 * 64 * 128 * 4 + 2 * 64 * 128 * 2 + scale_bytes <= 244 * 1024


def test_w4a8_wave_prefix():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _WAVE_PREFIX, config

    assert _WAVE_PREFIX == {
        (129, 18432, 7168): (5, False),
        (257, 18432, 7168): (5, False),
        (385, 7168, 18432): (4, False),
        (257, 8192, 28672): (4, False),
    }
    for (m, n, k), (lead, paired) in _WAVE_PREFIX.items():
        bn, bk, depth, drain = config(m, n, k, 32)
        waves = n // (32 * bn)
        assert drain and waves in (2, 3) and n == waves * 32 * bn and bk == 256
        rows = bn // 2
        steps = k // bk
        assert steps % depth == 0 and 0 < lead < steps and (not paired or rows % 2 == 0)
        scales = []
        segments = [(0, 0, steps)]
        for w in range(1, waves):
            segments.extend([(w, 0, lead), (w, lead, steps)])
        for wave, first, end in segments:
            for z in range(first, end):
                for r in range(rows):
                    base = (wave * rows + r) * (k // 128) + 2 * z
                    scales.extend((base, base + 1))
        assert sorted(scales) == list(range(waves * rows * (k // 128)))
        _check_direct_w4a8(m, n, k, bn, bk, depth, drain)


def test_w4a8_three_wave_rows():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _STRIPES, config

    for m in (129, 257):
        shape = m, 18432, 7168
        bn, bk, depth, _ = config(*shape, 32)
        split, slots = _STRIPES[shape]
        bm = (m + 15) // 16 * 16
        assert (bn, bk, depth) == (192, 256, slots)
        rows = []
        for start, count in ((0, split), (split, bm - split)):
            half = count // 2
            for sid in range(2):
                r = start + sid * half
                rows.extend(range(r, min(m, r + half)))
        assert rows == list(range(m))
        fp32 = bm * bn // 2 + bm + 3 * bn
        weights = 3 * 96 * 56 + 4096 + 2 * (96 * 128 + 97 * 256)
        assert 4 * fp32 + weights <= 244 * 1024


def test_fp8_inline_weight_scales():
    from tileops._kernels.ascend.gemm.fp8 import _inline_weight_scales

    shape = (4096, 32768, 512, 32, True, "bfloat16")
    assert _inline_weight_scales(*shape)
    assert _inline_weight_scales(128, 24576, 1536, 32, True, "bfloat16")
    assert not _inline_weight_scales(128, 24576, 1536, 32, False, "bfloat16")
    assert not _inline_weight_scales(4096, 24576, 1536, 32, True, "bfloat16")
    assert _inline_weight_scales(128, 32768, 512, 32, True, "bfloat16")
    assert not _inline_weight_scales(128, 32768, 512, 36, True, "bfloat16")
    assert not _inline_weight_scales(128, 32768, 512, 32, False, "bfloat16")
    assert _inline_weight_scales(128, 7168, 2048, 32, True, "bfloat16") is True
    assert _inline_weight_scales(4096, 7168, 2048, 32, True, "bfloat16")
    assert not _inline_weight_scales(4096, 7168, 2048, 32, False, "bfloat16")
    assert not _inline_weight_scales(4096, 7168, 2048, 32, True, "float16")
    for i, x in enumerate((256, 7168, 2048, 36, False, "float16")):
        assert not _inline_weight_scales(*shape[:i], x, *shape[i + 1 :])

    # Check the order delivered by both layers of 64-lane deinterleaving.
    for start in (0, 256):
        blocks = [list(range(start + i, start + i + 64)) for i in range(0, 256, 64)]
        x, y = blocks[0] + blocks[1], blocks[2] + blocks[3]
        for parity in (0, 1):
            sequence = x[parity::2] + y[parity::2]
            for part in (0, 1):
                assert sequence[part::2] == list(range(start + parity + 2 * part, start + 256, 4))


def test_fp8_transposed_activation_grid():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _use_activation_grid

    shape = (4096, 7168, 16384, 32, True, "bfloat16")
    assert _use_activation_grid(*shape)
    for index, value in enumerate((128, 4096, 7168, 36, False, "float16")):
        assert not _use_activation_grid(*shape[:index], value, *shape[index + 1 :])
    # The four rows of each scale slab are contiguous for a 64-token half.
    assert 7 * 64 * 128 * 4 + 2 * 4 * (64 + 128) * 4 == 235520
    for sid in range(2):
        for block in range(32):
            start = 128 * block + 64 * sid
            for group in range(32):
                for part in range(4):
                    element = (group * 4 + part) * 4096 + start
                    assert element * 4 % 256 == 0
                    assert divmod(element + 63, 4096) == (group * 4 + part, start + 63)


def test_joint_fp8_scale_coverage():
    # Match the 192-row vector tiles and the padded gather row pitch.
    width, groups, pitch = 192, 128, 136
    assert width * (pitch + groups) * 4 == 202752
    assert width * (pitch + groups) * 4 <= 232 * 1024
    blocks = 0
    for rows in (4096, 7168):
        seen = []
        for lo in range(0, rows, width):
            blocks += 1
            valid = min(width, rows - lo)
            assert valid % 64 == 0
            for v in range(0, valid, 64):
                assert (v + 63) * pitch + groups - 1 < width * pitch
                seen.extend(range(lo + v, lo + v + 64))
        assert valid == 64 and seen == list(range(rows))
    assert blocks == 60


def test_expert_projection_split_ownership():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _DOWN_SPLIT, _GATE_SPLIT

    assert (_GATE_SPLIT, _DOWN_SPLIT) == (48, 80)
    for split in (_GATE_SPLIT, _DOWN_SPLIT):
        if not split:
            continue
        assert 0 < split < 128 and split % 16 == 0
        for live in range(129):
            chunks = [(0, min(live, split)), (split, max(0, live - split))]
            assert [a + r for a, b in chunks for r in range(b)] == list(range(live))
        for stride in (320, 480):
            for plane in range(stride // 16):
                left = plane * 128 * 16
                assert left + split * 16 + (128 - split) * 16 == (plane + 1) * 128 * 16
    for h, rows in [
        (max(_GATE_SPLIT, 128 - _GATE_SPLIT), 160),
        (min(_GATE_SPLIT, 128 - _GATE_SPLIT), 64),
    ]:
        assert (rows + 1) * 192 <= 2 * (h // 2 + 1) * 480
        assert (h // 2 - 1) * 480 + 512 <= (h // 2 + 1) * 480


def test_w4a8_activation_plane_ownership():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _ACTIVATION_ROWS, _WAVE_PREFIX, config

    assert _ACTIVATION_ROWS == {(385, 7168, 18432): 56, (257, 8192, 28672): 24}
    for (m, n, k), share in _ACTIVATION_ROWS.items():
        assert (m, n, k) in _WAVE_PREFIX
        bn, bk, depth, drain = config(m, n, k, 32)
        assert bn * 64 == n and bk == 256 and depth == 4 and drain
        bm = -(-m // 16) * 16
        assert share % 8 == 0 and 0 < 2 * share < m
        for plane in range(bk // 32):
            origin = plane * bm * 32
            dest = [origin + row * 32 for row in range(2 * share, m)]
            for sid in (0, 1):
                dest.extend(origin + (sid * share + row) * 32 for row in range(share))
            assert sorted(dest) == list(range(origin, origin + m * 32, 32))
        pitch = share + 1
        assert (7 * pitch + share) * 32 < 8 * pitch * 32
        _check_direct_w4a8(m, n, k, bn, bk, depth, drain)


def test_w4a8_section_handoffs():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _ROW_SECTIONS

    visits = []
    padded = 0
    for first, end, bm in _ROW_SECTIONS:
        panels = -(-(end - first) // bm)
        head = (bm // 32) * 16
        assert head % 16 == 0 and bm % 16 == 0 and first % 16 == 0
        assert (bm + 224) * 4 * 256 <= 524288
        assert bm * 224 * 4 <= 262144
        assert (
            112 * (144 + 256) + 4096 + 2 * 113 * 256 + 4 * (panels * bm + 112 + bm * 112)
            <= 244 * 1024
        )
        for panel in range(panels):
            origin = first + panel * bm
            for off, height in ((0, head), (head, bm - head)):
                visits.extend(range(origin + off, min(origin + off + height, end)))
                padded += height
                assert off * 16 + (224 - 16) * bm + height * 16 <= 224 * bm
    assert padded == 592 and visits == list(range(577))


def test_w4a8_panel_writeback():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _PANEL_LEAD, _row_panels

    for (m, n, k), lead in _PANEL_LEAD.items():
        bm, depth, count, bn = _row_panels(m, n, k, 32)
        assert 0 < lead < k // 256 and count in (2, 3)
        assert bm * bn * 4 <= 262144 and depth * (bm + bn) * 256 <= 524288
        head = bm // 32 * 16
        assert head and (bm - head) % 16 == 0
        rows = []
        for u in range(1, count + 1):
            start = u * bm - bm
            for off, height in ((0, head), (head, bm - head)):
                assert off * 16 + (bn - 16) * bm + height * 16 <= bm * bn
                rows.extend(range(start + off, min(start + off + height, m)))
        assert rows == list(range(m))


def test_w4a8_wide_output_lanes():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _STRIPES, _WIDE_ROW_STRIPES, config

    assert {
        (97, 7168, 18432),
        (128, 7168, 2304),
        (128, 7168, 18432),
        (129, 7168, 2304),
        (129, 7168, 18432),
        (129, 8192, 3584),
        (160, 7168, 2304),
        (161, 7168, 2304),
        (192, 7168, 2304),
        (192, 7168, 18432),
        (193, 7168, 2304),
        (193, 7168, 18432),
        (256, 7168, 2304),
        (256, 7168, 18432),
        (256, 8192, 3584),
        (257, 7168, 18432),
    } == _WIDE_ROW_STRIPES
    for m, n, k in _WIDE_ROW_STRIPES:
        bn, _, _, _ = config(m, n, k, 32)
        cut, _ = _STRIPES[m, n, k]
        assert bn == n // 32 and bn in (224, 256) and cut % 32 == 0
        lanes = []
        for pos, count in ((0, 64), (64, 64), (128, bn - 192), (bn - 64, 64)):
            assert pos + 64 <= bn
            lanes.extend(range(pos, pos + count))
        assert lanes == list(range(bn))


def test_w4a8_tp_stripe_selection():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8_stream import _WIDE_ROW_STRIPES, _split_drain, config

    for n, k, start in ((7168, 2304, 129), (8192, 3584, 193)):
        for m in range(start, 257):
            wide = (m, n, k) in _WIDE_ROW_STRIPES
            assert _split_drain(m, n, k, 32) == (not wide)
            assert not _split_drain(m, n, k, 36)
            if wide:
                assert config(m, n, k, 32) == (n // 32, 256, 4, True)


def test_prefill_gate_weight_ownership():
    bm, bn, bk = 128, 256, 128
    assert 3 * (bm + 2 * bn) * bk * 2 == 491520
    assert 2 * bm * bn * 4 == 262144
    # Verify the NZ order and that the two subblocks publish disjoint rows.
    used = set()
    for sid in range(2):
        for plane in range(8):
            for row in range(128):
                src = (plane * 129 + row) * 16
                assert src + 16 <= 129 * 128
                dst = (plane * 256 + sid * 128 + row) * 16
                assert dst not in used
                used.add(dst)
    assert sorted(used) == list(range(0, 256 * 128, 16))
    # Three cyclic L1 slots must rotate across the 56-step expert boundary.
    assert [(t * 56) % 3 for t in range(4)] == [0, 2, 1, 0]


def test_prefill_gate_activation_stripes():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _PREFILL_AIV_ROWS

    share = _PREFILL_AIV_ROWS
    assert share == 32
    assert 229632 + (2 * share + 1) * 256 == 246272
    assert 229632 + (2 * share + 1) * 256 <= 244 * 1024
    cube = 128 - 2 * share
    for live in range(1, 129):
        rows = list(range(min(live, cube)))
        for sid in range(2):
            start = cube + sid * share
            base = start if live > start else 0
            count = min(share, live - base)
            assert 0 < count <= share and base + count <= live
            rows.extend(range(start, min(live, start + share)))
            for plane in range(8):
                assert (plane * 128 + start + share) * 16 <= 128 * 128
                assert (plane * (share + 1) + share) * 16 <= (share + 1) * 128
        assert rows == list(range(live))


def test_expert_weight_prefix():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _cube_weight_prefix

    assert _cube_weight_prefix(32768, 2048, False) == 0
    assert _cube_weight_prefix(4096, 7168, False) == 0
    for rows, k in ((32768, 7168), (4096, 2048)):
        assert _cube_weight_prefix(rows, k, True) == 0
        prefix = _cube_weight_prefix(rows, k, False)
        assert prefix == 32
        share = (512 - prefix) // 2
        assert (3 * share + 1) * 256 == 184576
        for plane in range(8):
            a = plane * 512
            writes = list(range(a, a + prefix))
            for sid in (0, 1):
                start = a + prefix + sid * share
                writes.extend(range(start, start + share))
            assert writes == list(range(a, a + 512))


def test_fp8_decode_resident_panels():
    # K512 uses eight 128-column panels on every core.
    columns = [
        (32 * t + core) * 128 + j for t in range(8) for core in range(32) for j in range(128)
    ]
    assert columns == list(range(32768))


@pytest.mark.parametrize("cut", [48, 80])
def test_expert_output_row_splits(cut):
    for live in range(1, 129):
        rows = []
        for off, size in ((0, cut), (cut, 128 - cut)):
            half = size // 2
            for sid in range(2):
                start = off + sid * half
                if start < live:
                    rows.extend(range(start, start + min(live - start, half)))
        assert rows == list(range(live))


@pytest.mark.parametrize("per_row", [True, False])
def test_fp8_single_panel_decode(per_row):
    from tileops._kernels.ascend.gemm.fp8 import _MULTI_PRODUCT

    step, span, window = _MULTI_PRODUCT[128, 4096, 7168, per_row]
    assert (step, span, window) == (4, 56, 1)
    assert [block * 128 + j for block in range(32) for j in range(128)] == list(range(4096))
    assert [g * step + i for g in range(14) for i in range(step)] == list(range(56))
    assert 7 * 64 * 128 * 4 + 4 * (64 * span + (1024 if per_row else 56)) == (
        247808 if per_row else 243936
    )


def test_fp8_prefill_complete_row_mapping():
    chunks = []
    for step in range(16):
        for core in range(32):
            index = step * 32 + core
            for subblock in range(2):
                row = index % 2 * 2 + subblock
                for panel in range(2):
                    col = index // 2 % 2 * 2 + panel
                    chunks.append((index // 4, row, col))
    assert sorted(chunks) == [(b, r, c) for b in range(128) for r in range(4) for c in range(4)]
    assert 2 * 128 * 128 * 4 + 2 * 128 * 256 + 8 * 129 * 32 + 64 == 229696


def test_fp8_decode_shifted_last_panel():
    from tileops._kernels.ascend.gemm.fp8 import _MULTI_PRODUCT

    assert _MULTI_PRODUCT[128, 2112, 7168, False] == (4, 56, 1)
    positions = []
    for i in range(17):
        base = min(2112 - 128, 128 * i)
        assert 0 <= base <= 2112 - 128
        for j in range(64 if i == 16 else 0, 128):
            col = base + j
            assert col // 128 == i
            positions.append(col)
    assert positions == list(range(2112))


def test_fp8_tensor_decode_coverage():
    from tileops._kernels.ascend.gemm.fp8 import _TENSOR_DECODE_TILE

    bn, bk = _TENSOR_DECODE_TILE
    assert 7168 % bk == 0 and (128 + bn) * bk * 4 <= 512 * 1024
    assert 64 < bn <= 128 and bn % 16 == 0
    columns = []
    for tile in range(2112 // bn):
        for start, length in ((0, bn - 64), (bn - 64, 64)):
            assert start + 64 <= bn
            columns.extend(tile * bn + start + i for i in range(length))
    assert columns == list(range(2112))


def test_w4a16_decode_metadata_slots():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import w4a16 as w

    paired, stream, large = w._ZERO_WORDS, set(w._PREFETCH_META), w._FULL_META
    assert paired | stream | large <= w._SECTION_TILES
    assert w._PREFETCH_META == {(1, 8192, 16384): 3, (1, 8192, 81920): 2}
    assert stream <= w._WIDE_WEIGHT_READS
    assert not stream & large
    for shape in paired | stream | large:
        m, n, k = shape
        bk, slab, _, stages = w._section_schedule(m, k)
        assert m in (1, 2, 8) and bk == 256 and stages == 2
        if shape in large:
            slab = k // 128
        if shape in stream:
            slab = 32
        levels = w._PREFETCH_META.get(shape, 1)
        assert 1 <= levels <= k // (128 * slab)
        if shape in stream:
            assert levels >= 2
            assert [32 * j + v for j in range(k // 4096) for v in range(32)] == list(
                range(k // 128)
            )
        vn = n // 64
        assert (vn + 1) * 768 * stages + 3 * levels * vn * slab + 512 <= 244 * 1024
        assert (k // 128) % slab == 0 and slab % 4 == 0
        for section in range(k // 128 // slab):
            for row in range(vn):
                slot = (section % levels) * vn + row
                # Whole K14336 tables are copied contiguously. Only their
                # two-byte broadcasts need per-row alignment.
                if shape == (1, 4096, 14336):
                    assert slab == 112 and slot * slab % 2 == 0
                else:
                    assert slot * slab % 32 == 0
                assert (slot + 1) * slab <= levels * vn * slab


def test_w4a16_decode_transfer_widths():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import w4a16 as w

    widths = {
        (1, 8192, 8192): (256, 256),
        (2, 8192, 8192): (256, 256),
        (8, 8192, 8192): (256, 256),
        (1, 4096, 14336): (512, 256),
        (1, 1024, 8192): (512, 256),
    }
    for shape, (bk, transfer) in widths.items():
        m, n, k = shape
        assert shape in w._SECTION_TILES and k % bk == 0
        if bk == 512:
            assert shape in w._W4_K512_DEPTH
            depth = w._W4_K512_DEPTH[shape]
        else:
            assert shape in w._ZERO_WORDS
            assert (shape in w._WIDE_WEIGHT_READS) == (transfer == 256)
            depth = w._section_schedule(m, k)[2]
        assert (-(-m // 16) * 16 + n // 32) * bk * 2 * depth <= 524288
        vn = n // 64
        assert (vn + 1) * (transfer + 2 * bk) * 2 + vn * (k // 128) * 3 + 512 <= 224 * 1024
        assert [
            (base * transfer + j * 128, q)
            for base in range(k // (2 * transfer))
            for j in range(transfer // 128)
            for q in (0, 1)
        ] == [(g // 2 * 128, g % 2) for g in range(k // 128)]


def test_w4a16_joint_unpack_slots():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import w4a16 as w

    m, n, k = w._JOINT_K_UNPACK
    depth, local = w._PAIRED_K[m, n, k]
    assert (depth, local) == (3, 3)
    assert 256 * (m + n // 32) * depth * 2 <= 512 * 1024
    vn = n // 64
    assert 3 * vn * (k // 128) + (vn + 1) * 640 * depth == 203520
    for row in range(vn):
        for pair in range(k // 256):
            word = row * (k // 256) + pair
            assert 2 * word == row * (k // 128) + pair * 2
            assert 2 * word + 1 < vn * (k // 128)


def test_masked_prefill_weight_partition():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _MASKED_CUBE_COLUMNS

    prefix = _MASKED_CUBE_COLUMNS
    share = (512 - prefix) // 2
    assert prefix > 0 and prefix % 16 == share % 16 == 0
    assert (3 * share + 1) * 256 <= 232 * 1024
    pieces = [(0, prefix), (prefix, share), (prefix + share, share)]
    for plane in range(8):
        covered = []
        for start, count in pieces:
            base = (plane * 512 + start) * 16
            covered.extend(range(base, base + count * 16))
        assert covered == list(range(plane * 8192, (plane + 1) * 8192))


def test_expert_decode_resident_k32_planes():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _cube_weight_prefix

    prefix = _cube_weight_prefix(4096, 2048, False)
    share = (512 - prefix) // 2
    assert (3 * share + share + 1) * 128 * 2 == 246016 <= 244 * 1024
    assert (16 * 2048 + 3 * 512 * 128) * 2 == 458752 <= 512 * 1024
    assert 2 * 512 * 32 * 2 == 65536
    offset = [(z * 8 + 2 * j) * 16 + x for z in range(16) for j in range(4) for x in range(32)]
    assert offset == list(range(2048))


def test_w4a8_register_unpack_tiles():
    """Each vector core gets whole tiles with aligned scale DMAs and no tail."""
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.w4a8 import _REGISTER_UNPACK, _UNPACK_ROWS

    for (n, k), (size, stages) in _REGISTER_UNPACK.items():
        assert (n, k) in _UNPACK_ROWS and k % 128 == 0
        assert n * k % (64 * size) == 0
        assert size % 1024 == 0 and (size // 128) % 32 == 0
        assert (size // 2 + size // 128 + size) * stages + 4096 <= 224 * 1024


def test_wide_bias_in_place_columns():
    """Check the last partial mask and ensure FP32 data survives until its read."""
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.streaming_projection import _biased_tiles

    assert _biased_tiles(2048, False, 32) == (320, 192, 3, 3, 1)
    for m in (4096, 16384):
        bn, bk, da, db, _ = _biased_tiles(m, False, 32)
        assert (bn, bk, da, db) == (480, 192, 2, 2)
        assert m // 128 * (2880 // bn) % 32 == 0
        assert 128 * bn * 4 <= 256 * 1024
        for rows in (24, 40):
            written = set()
            for r in range(rows):
                for x in (0, 64, 128, 192, 256, 320, 384, 416):
                    assert x + 64 <= bn
                    first = 2 * (r * bn + x)
                    assert written.isdisjoint(range(first, first + 128))
                    output = 2 * r * bn + x
                    targets = range(output, output + (32 if x == 384 else 64))
                    assert written.isdisjoint(targets)
                    written.update(targets)
            assert written == {2 * r * bn + j for r in range(rows) for j in range(bn)}


def test_in_place_gate_stripe_reads_before_stores():
    # Count offsets in 16-bit units. The final vector reads 16 extra
    # pairs, covered by a guard row and masked from the BF16 store.
    for rows in (24, 40):
        written = set()
        for col in (0, 64, 128, 192):
            for r in range(rows):
                src = r * 960 + 4 * col
                assert src + 256 <= (rows + 1) * 960
                assert written.isdisjoint(range(src, src + min(256, 960 - 4 * col)))
                dst = r * 960 + col
                written.update(range(dst, dst + min(64, 240 - col)))
        assert written == {r * 960 + c for r in range(rows) for c in range(240)}


def test_mxfp4_scale_pair_exponents():
    """Rebuild K32 order and check the sign mask at exponent boundaries."""
    import struct

    halves = [None] * 8
    for pair in range(4):
        for half in (0, 1):
            slot = pair + 4 * half
            halves[slot] = list(range(slot, 512, 8))
    assert [col * 8 + j for col in range(64) for j in range(8)] == [
        halves[j][col] for col in range(64) for j in range(8)
    ]
    for sign in (0, 1):
        for exp in range(255):
            for fraction in (0, 1, 0x3FFFFF, 0x7FFFFF):
                bits = sign << 31 | exp << 23 | fraction
                value = struct.unpack("<f", struct.pack("<I", bits))[0]
                absolute = struct.unpack("<I", struct.pack("<f", abs(value)))[0]
                assert bits & 0x7FFFFFFF == absolute
                power = ((absolute >> 1) + 0x1FC00000) & 0x7F800000
                assert power == ((exp + 127) // 2) << 23


def test_fp8_block_scale_transpose_lanes():
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.fp8 import _BLOCK_GRID_WIDTH

    def split(x, y):
        joined = x + y
        return joined[::2], joined[1::2]

    for width in set(_BLOCK_GRID_WIDTH.values()) | {192}:
        assert width % 64 == 0
        for base in range(0, width, 64):
            rows = [[(base + 8 * j + r, c) for r in range(8) for c in range(8)] for j in range(8)]
            a = [v for j in range(0, 8, 2) for v in split(rows[j], rows[j + 1])]
            b = [None] * 8
            for j in (0, 1, 4, 5):
                b[j], b[j + 2] = split(a[j], a[j + 2])
            for j in range(4):
                low, high = split(b[j], b[j + 4])
                assert low == [(base + r, j) for r in range(64)]
                assert high == [(base + r, j + 4) for r in range(64)]


def test_fp8_prefill_activation_scale_reuse():
    from tileops._kernels.ascend.gemm.fp8 import _MULTI_PRODUCT

    for n, per_row, width in [
        (2112, True, 32),
        (4096, True, 32),
        (2112, False, 8),
        (4096, False, 8),
    ]:
        assert _MULTI_PRODUCT[4096, n, 7168, per_row] == (4, 56, width)
        columns = -(-n // 128)
        tiles = set()
        for core in range(32):
            current = None
            reads = 0
            for t in range(core, 32 * columns, 32):
                group, offset = divmod(t, columns * width)
                row = group * width + t % width
                col = offset // width
                if group % 2:
                    col = columns - 1 - col
                if offset < 32:
                    reads += 1
                    current = row
                assert current == row
                assert (row + 1) * 128 * 56 <= 4096 * 56
                tiles.add((row, col))
            assert reads == 32 // width
        assert tiles == {(r, c) for r in range(32) for c in range(columns)}


def test_w4a8_prefetched_down_stripes():
    from tileops._kernels.ascend.gemm.w4a8_stream import _WIDE_ROW_CUTS, config

    for (m, n, k), cut in {(128, 7168, 18432): 64}.items():
        assert _WIDE_ROW_CUTS[m, n, k] == cut
        assert config(m, n, k, 32) == (224, 256, 4, True)
        assert n == 224 * 32 and k == 256 * 72 and m % 16 == cut % 16 == 0
        assert 112 * (k // 128) <= (cut // 2) * 224 * 4
        assert m * 224 * 2 + 4096 + 4 * (m + 224) + 3 * 112 * 128 + 2 * 113 * 256 <= 244 * 1024
        published = []
        for offset, size in [(0, cut), (cut, m - cut)]:
            for sid in (0, 1):
                start = offset + sid * (size // 2)
                published.extend(range(start, start + size // 2))
        assert published == list(range(m))
        # Eight L1 slots for A and four independent slots for decoded B.
        assert (8 * m + 4 * 224) * 256 == 480 * 1024
        a_lead = 2
        active = {}
        for tick in range(72 + a_lead):
            if tick < 72:
                assert tick % 8 not in active
                active[tick % 8] = tick
            if tick >= a_lead:
                tile = tick - a_lead
                assert active.pop((tick + 8 - a_lead) % 8) == tile
                assert (tick + (-a_lead) % 4) % 4 == tile % 4
        assert not active
        slots = [None] * 3
        for tick in range(74):
            if tick >= 2:
                idx = (tick + 1) % 3
                assert slots[idx] == tick - 2
                slots[idx] = None
                assert (tick + 2) % 4 == (tick - 2) % 4
            if tick < 72:
                assert slots[tick % 3] is None
                slots[tick % 3] = tick
        assert slots == [None] * 3


def test_gate_weight_prefetch_slots():
    from tileops._kernels.ascend.moe.streaming_projection import _biased_tiles, _gate_layout

    for m in (4096, 16384):
        bn, bk, lhs_depth, rhs_depth, _ = _biased_tiles(m, True, 32)
        assert (bn, bk, lhs_depth, rhs_depth) == (480, 192, 2, 2)
        share = _gate_layout(m)[2]
        cube = bn - 2 * share
        assert cube % 16 == share % 8 == 0 and cube > 0
        assert (share + 1) * bk <= 41 * 960 and (64 + 1) * bk <= 25 * 960
        assert 2880 // bk == 15
        slots = [None, None]
        for count in (0, 1, 2, 0, 3):
            for t in range(count):
                for z in range(16):
                    if z < 15:
                        slot = (t * 15 + z) % 2
                        assert slots[slot] is None
                        slots[slot] = z
                    if z > 0:
                        slot = (t * 15 + z + 1) % 2
                        assert slots[slot] == z - 1
                        slots[slot] = None
            assert slots == [None, None]


def test_masked_mx_weight_nz_stride():
    gap = 9
    pitch = (64 + gap) * 32
    stride = 8 * pitch
    for version in (0, 1):
        # Both stores for each row pair scatter 32-byte blocks across K.
        written = {
            version * stride + k * pitch + (2 * pair + half) * 32
            for k in range(8)
            for pair in range(32)
            for half in (0, 1)
        }
        copied = {
            version * stride + k * (64 + gap) * 32 + 32 * r for r in range(64) for k in range(8)
        }
        assert written == copied and len(written) == 512
        assert max(written) + 32 <= (version + 1) * stride
    # Each subblock writes into its half of every plane in L1.
    destinations = {k * 128 + sid * 64 + r for k in range(8) for sid in (0, 1) for r in range(64)}
    assert destinations == set(range(1024))
    assert [group * 4 + lane for group in range(2) for lane in range(4)] == list(range(8))


def test_fp8_column_rotation_coverage():
    from tileops._kernels.ascend.gemm.fp8 import _COLUMN_ROTATIONS, _MULTI_PRODUCT

    assert _COLUMN_ROTATIONS == {
        (4096, 24576, 1536, True): (1, 4),
        (4096, 2112, 7168, True): (1, 2),
        (4096, 4096, 7168, True): (8, 4),
        (4096, 7168, 16384, True): (16, 2),
        (4096, 7168, 16384, False): (1, 4),
    }
    for shape, (size, starts) in _COLUMN_ROTATIONS.items():
        m, n, k, per = shape
        assert m // 128 == _MULTI_PRODUCT[shape][-1] == 32
        assert size * starts <= 32 and 32 % (size * starts) == 0
        visits = -(-n // 128)
        for core in range(32):
            shift = (core // size) % starts
            columns = []
            for step in range(visits):
                tile = step + shift
                if tile >= visits:
                    tile -= visits
                start = min(128 * tile, n - 128)
                skip = 128 * tile - start
                assert skip in (0, 64) and 0 <= start <= n - 128
                columns.extend(range(start + skip, start + 128))
            assert sorted(columns) == list(range(n))


def test_fp8_paired_load_weight_layout():
    # Two halves of 64 channels, each with 16 slots. The last four
    # slots in K1536 are padding and never enter the accumulation.
    for groups in (12, 16):
        for chunk in (0, 1):
            original = [
                (chunk * 64 + r, j) if j < groups else None for r in range(64) for j in range(16)
            ]
            columns = []
            for first in range(0, 1024, 128):
                pair = original[first : first + 128]
                columns.extend((pair[::2], pair[1::2]))
            for stride in (2, 4, 8):
                for start in range(0, 16, 2 * stride):
                    for j in range(start, start + stride):
                        combined = columns[j] + columns[j + stride]
                        columns[j], columns[j + stride] = combined[::2], combined[1::2]
            for j in range(groups):
                assert columns[j] == [(chunk * 64 + r, j) for r in range(64)]
