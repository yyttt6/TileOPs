"""Portable Ascend INT8 schedules and stacked projections."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize(
    ("n", "k", "bias"),
    [(1025, 4096, True), (1024, 513, False)],
)
def test_partial_tiles_precompile_without_dummy_parameters(n, k, bias):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm.int8 import AscendGEMMINT8Kernel

    tensors = {
        "a": ((512, k), "int8"),
        "b": ((n, k), "int8"),
        "a_scale": ((1, 1), "float32"),
        "b_scale": ((1, n), "float32"),
        "bias": ((n,), "bfloat16") if bias else None,
    }
    plans = AscendGEMMINT8Kernel.compilations(tensors, {"out_dtype": "bfloat16"})
    assert plans
    for plan in plans:
        assert len(plan.program.params) == 5 + int(bias)
        assert plan.compile_flags is None
        assert plan.pass_configs == {"tl.enable_fast_math": False}


def test_portable_kernel_uses_available_cube_vector_pairs(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.gemm import int8

    props = SimpleNamespace(vector_core_num=52)
    npu = SimpleNamespace(
        get_device_name=lambda index: "Ascend950PR",
        get_device_properties=lambda index: props,
    )
    monkeypatch.setattr(int8, "get_num_cube_cores", lambda device_id: 28)
    monkeypatch.setattr(int8, "make_quantized", lambda *args: lambda *inputs: args)
    call = int8.GEMMINT8W8A8Call(
        m=1024,
        n=3584,
        k=3584,
        out_dtype=torch.float16,
        per_channel=True,
        device=torch.device("cpu", 0),
    )
    with monkeypatch.context() as patch:
        patch.setattr(torch, "npu", npu, raising=False)
        kernel = int8.AscendGEMMINT8Kernel(call)
    assert kernel.forward(None, None, None, None) == (
        1024,
        3584,
        3584,
        "float16",
        False,
        True,
        None,
        26,
    )


def test_stacked_projection_adds_integer_bias_before_scaling():
    from workloads.device import run_device, run_device_available

    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires --tileops-device=npu")
    from tileops._kernels.ascend.gemm._int8_nt import make_quantized

    props = torch.npu.get_device_properties(0)
    cores = min(props.cube_core_num, props.vector_core_num // 2)
    m, n, k = 33, 160, 256
    kernel = make_quantized(
        m, n, k, "float16", True, True, "int32", cores, batches=2, scale_dtype="bfloat16"
    )
    rows = (torch.arange(2 * m).view(2, m, 1) % 5 - 2).to(torch.int8)
    cols = (torch.arange(2 * n).view(2, n, 1) % 7 - 3).to(torch.int8)
    a = rows.expand(-1, -1, k).contiguous()
    b = cols.expand(-1, -1, k).contiguous()
    sa = (torch.arange(m).float() % 3 + 1) / 4
    sb = ((torch.arange(n) % 4 + 1) / 8).bfloat16()
    bias = torch.arange(n, dtype=torch.int32) % 13 - 6
    expected = (a.float() @ b.float().mT + bias) * sa[:, None] * sb
    actual = kernel(*(t.to(run_device()) for t in (a, b, sa, sb, bias)))
    torch.testing.assert_close(actual.cpu(), expected.half(), rtol=0, atol=0)
