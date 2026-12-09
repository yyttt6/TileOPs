"""INT8 fixpipe routing and build metadata, without an accelerator allocation."""

import os
import subprocess
import sys
from pathlib import Path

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
        "from tileops.backend._ascend_toolchain import supports_int8_fixpipe_dequant; "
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
        assert Path(plan.compile_flags[1]).name == "ascend_int8_dequant.h"
        assert plan.compile_flags[0] == "-include"
        assert plan.compile_flags[-1].startswith("-DTILEOPS_CSRC_SHA256=")
        monkeypatch.setattr(int8.tilelang, "compile", lambda program, **kwargs: (program, kwargs))
        assert int8._make_fused.__wrapped__(m, n, k, dtype) == plan.build()
    else:
        assert len(plans) == 2 and all(plan.compile_flags is None for plan in plans)
