"""The grouped GEMM call cache intentionally ignores M. Select with live operands."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.smoke
def test_tight_projection_uses_live_rows_and_qualified_device(monkeypatch):
    pytest.importorskip("tilelang.ascend.language")
    from tileops._kernels.ascend.moe.grouped_gemm import _uses_tight_bf16_projection
    from tileops._kernels.moe.call_spec import MGroupedGEMMCall

    device = torch.device("meta")
    call = MGroupedGEMMCall(
        device=device,
        kind="contiguous",
        packing="tight",
        metadata_kind="physical_psum",
        ab_dtype=torch.bfloat16,
        cd_dtype=torch.bfloat16,
        num_groups=128,
        m=7,
        n=4096,
        k=1536,
    )
    # The same entry may see an unqualified M before or after a qualified M.
    limits = {"cube_core_num": 32, "vector_core_num": 64}
    npu = SimpleNamespace(
        get_device_properties=lambda _: SimpleNamespace(cube_core_num=32, vector_core_num=64),
        get_device_limit=lambda _: limits,
    )
    weight = torch.empty((128, 4096, 1536), dtype=torch.bfloat16, device=device)
    ends = torch.empty(128, dtype=torch.int32, device=device)

    def selected(rows, bias=None):
        a = torch.empty((rows, 1536), dtype=torch.bfloat16, device=device)
        out = torch.empty((rows, 4096), dtype=torch.bfloat16, device=device)
        return _uses_tight_bf16_projection(call, a, weight, ends, out, bias)

    with monkeypatch.context() as runtime:
        runtime.setattr(torch, "npu", npu, raising=False)
        assert not selected(7)
        assert selected(4096) and selected(32768)
        assert not selected(4095) and not selected(4096, bias=weight)
        limits["cube_core_num"] = 28
        assert not selected(4096)
