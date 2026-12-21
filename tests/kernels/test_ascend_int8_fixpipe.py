"""INT8 fixpipe routing and build metadata, without an accelerator allocation."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.smoke


def test_fixpipe_uses_the_selected_sdk(tmp_path):
    complete = tmp_path / "compiler-sdk"
    (complete / "asc/impl/c_api/reg_base_impl").mkdir(parents=True)
    older = tmp_path / "runtime-sdk"
    older.mkdir()
    command = [
        sys.executable,
        "-c",
        "from tileops.backend._ascend_int8_toolchain import supports_int8_fixpipe_dequant; "
        "print(int(supports_int8_fixpipe_dequant()))",
    ]
    for primary, secondary, expected in (
        (older, complete, "0"),
        (complete, older, "1"),
        ("", complete, "1"),
        ("", "", "0"),
    ):
        env = dict(
            os.environ,
            ASCEND_HOME_PATH=str(primary),
            ASCEND_TOOLKIT_HOME=str(secondary),
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        )
        assert (
            subprocess.check_output(command, env=env, text=True).strip().splitlines()[-1]
            == expected
        )


@pytest.mark.parametrize(
    ("m", "dtype", "row_scale", "column_scale", "bias", "capable", "fused"),
    [
        (128, "bfloat16", False, False, False, True, True),
        (128, "bfloat16", False, False, False, False, False),
        (128, "float16", False, False, False, True, False),
        (128, "bfloat16", True, False, False, True, False),
        (128, "bfloat16", False, True, False, True, False),
        (128, "bfloat16", False, False, True, True, False),
        (127, "bfloat16", False, False, False, True, False),
    ],
)
def test_precompile_matches_runtime(
    m, dtype, row_scale, column_scale, bias, capable, fused, monkeypatch
):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._csrc import csrc_include
    from tileops._kernels.ascend.gemm import int8

    monkeypatch.setattr(int8, "supports_int8_fixpipe_dequant", lambda: capable)
    n = k = 256
    tensors = {
        "a": ((m, k), "int8"),
        "b": ((n, k), "int8"),
        "a_scale": ((m if row_scale else 1, 1), "float32"),
        "b_scale": ((1, n if column_scale else 1), "float32"),
        "bias": ((n,), dtype) if bias else None,
    }
    plans = int8.AscendGEMMINT8Kernel.compilations(tensors, {"out_dtype": dtype})
    assert (
        int8._use_fixpipe(
            m, n, k, dtype, per_token=row_scale, per_channel=column_scale, has_bias=bias
        )
        == fused
    )
    if fused:
        (plan,) = plans
        assert plan.compile_flags == csrc_include("ascend_int8_dequant.h")
        monkeypatch.setattr(int8.tilelang, "compile", lambda program, **kwargs: (program, kwargs))
        assert int8._make_fused.__wrapped__(m, n, k, dtype) == plan.build()
    else:
        assert len(plans) == 2 and all(plan.compile_flags is None for plan in plans)


def test_prefill_compilations_match_device_specific_routes(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import int8

    tensors = {
        "a": ((4096, 4096), "int8"),
        "b": ((6144, 4096), "int8"),
        "a_scale": ((4096, 1), "float32"),
        "b_scale": ((1, 6144), "float32"),
    }
    plans = int8.AscendGEMMINT8Kernel.compilations(tensors, {"out_dtype": "bfloat16"})
    assert len(plans) == 2
    monkeypatch.setattr(int8.tilelang, "compile", lambda program, **kwargs: (program, kwargs))
    for grid, plan in zip((32, 36), plans, strict=True):
        program, kwargs = int8._make_mixed_scaled.__wrapped__(
            4096, 6144, 4096, "bfloat16", True, True, grid
        )
        assert program is plan.program
        assert kwargs == {key: value for key, value in plan.build()[1].items() if value is not None}


@pytest.mark.parametrize(
    ("n", "k", "bias", "rows", "depth", "plans"),
    [
        (4096, 14336, False, 208, 256, 2),
        (3584, 18944, False, 208, 256, 2),
        (4608, 3584, True, 256, 256, 4),
        (8192, 29568, False, 256, 256, 4),
    ],
)
def test_mixed_int8_prefill_boundaries(monkeypatch, n, k, bias, rows, depth, plans):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import int8

    tensors = {
        "a": ((4096, k), "int8"),
        "b": ((n, k), "int8"),
        "a_scale": ((4096, 1), "float32"),
        "b_scale": ((1, n), "float32"),
        "bias": ((n,), "bfloat16") if bias else None,
    }
    routes = int8.AscendGEMMINT8Kernel.compilations(tensors, {"out_dtype": "bfloat16"})
    assert len(routes) == plans
    assert int8._tuned_prefill(4096, n, k, "bfloat16", True, True, bias)
    assert not int8._tuned_prefill(4096, n, k, "bfloat16", True, True, not bias)
    bm, bk, stages, _ = int8._MIXED_36[4096, n, k]
    assert (bm, bk) == (rows, depth)
    prefix = k % bk
    assert prefix == (128 if k == 29568 else 0) and n % 256 == 0
    assert (bm + 256) * (bk * stages + prefix) <= 512 * 1024
    assert 4096 % bm == (144 if rows == 208 else 0)
    monkeypatch.setattr(int8.tilelang, "compile", lambda program, **kwargs: program)
    program = int8._make_mixed_scaled.__wrapped__(4096, n, k, "bfloat16", True, True, 36, bias)
    assert routes[-1].program is program
    assert routes[-2].program is int8._make_mixed_scaled.__wrapped__(
        4096, n, k, "bfloat16", True, True, 32, bias
    )
    assert len(program.params) == (6 if bias else 5)


@pytest.mark.parametrize(
    ("m", "n", "k", "bias", "tile_n"),
    [
        (1, 4096, 14336, False, 128),
        (64, 10240, 8192, False, 160),
        (64, 4608, 3584, True, 256),
        (128, 6144, 4096, False, 192),
        (64, 8192, 29568, False, 256),
    ],
)
def test_int8_small_batch_32_core_dispatch(monkeypatch, m, n, k, bias, tile_n):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import int8

    assert int8._decode_columns(m, n, k, True, True, bias) == tile_n
    assert n % tile_n == 0 and tile_n % 32 == 0
    assert (max(16, m) + tile_n) * (4 * 256 + k % 256) <= 512 * 1024
    tensors = {
        "a": ((m, k), "int8"),
        "b": ((n, k), "int8"),
        "a_scale": ((m, 1), "float32"),
        "b_scale": ((1, n), "float32"),
        "bias": ((n,), "bfloat16") if bias else None,
    }
    plans = int8.AscendGEMMINT8Kernel.compilations(tensors, {"out_dtype": "bfloat16"})
    monkeypatch.setattr(int8.tilelang, "compile", lambda program, **kwargs: program)
    assert plans[-1].program is int8._make_mixed_scaled.__wrapped__(
        m, n, k, "bfloat16", True, True, 32, bias
    )


def test_scalar_fixpipe_fills_one_wave(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import int8

    monkeypatch.setattr(int8, "_fused_program", lambda *args: args)
    plan = int8._fused_compilation(128, 10240, 8192, "bfloat16")
    _, _, _, bm, bn, bk, stages, blocks, _ = plan.program
    assert bn * blocks == 10240
    assert (bm + bn) * bk * stages <= 512 * 1024
    assert bm * bn * 4 <= 256 * 1024
    assert 2 * bn * 64 <= 64 * 1024


def test_scalar_qkv_precompiles_both_board_schedules(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import int8

    monkeypatch.setattr(int8, "supports_int8_fixpipe_dequant", lambda: True)
    m, n, k = int8._QKV_SHAPE
    tensors = {
        "a": ((m, k), "int8"),
        "b": ((n, k), "int8"),
        "a_scale": ((1, 1), "float32"),
        "b_scale": ((1, 1), "float32"),
    }
    general, tuned = int8.AscendGEMMINT8Kernel.compilations(tensors, {"out_dtype": "bfloat16"})
    assert general.compile_flags == tuned.compile_flags
    assert general.program is not tuned.program
    monkeypatch.setattr(int8.tilelang, "compile", lambda program, **kwargs: program)
    for cores, plan in [(36, general), (32, tuned)]:
        assert int8._make_fused.__wrapped__(m, n, k, "bfloat16", cores) is plan.program
