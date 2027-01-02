"""Ascend NSA coverage: manifest agreement, explicit refusal and the public device path."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tileops._kernels.ascend.attention.nsa_compressed_varlen import (
    AscendNSACompressedFwdVarlenKernel,
)
from tileops._kernels.ascend.attention.nsa_topk_varlen import AscendNSATopKVarlenKernel
from tileops._kernels.ascend.attention.nsa_varlen_unified import AscendNSAFwdVarlenKernel
from tileops._kernels.attention.call_spec import NSACall
from tileops.attention import NSACompressedVarlenFwdOp, NSATopKVarlenFwdOp, NSAVarlenFwdOp
from tileops.manifest import load_adts, load_manifest, load_workloads
from tileops.manifest._plan import entry_plan
from tileops.manifest._workload import instantiate
from workloads.attention.nsa import NSACompressedFwdCall, NSAFwdCall, NSATopKCall
from workloads.device import run_device, run_device_available
from workloads.numerics import compare_outputs

# Each op's Ascend implementation and the number of manifest dtype cases it accepts.
_SPECS = {
    "NSAVarlenFwdOp": (AscendNSAFwdVarlenKernel, 9),
    "NSATopKVarlenFwdOp": (AscendNSATopKVarlenKernel, 10),
    "NSACompressedVarlenFwdOp": (AscendNSACompressedFwdVarlenKernel, 3),
}

_WORKLOADS = {
    "NSAVarlenFwdOp": NSAFwdCall,
    "NSATopKVarlenFwdOp": NSATopKCall,
    "NSACompressedVarlenFwdOp": NSACompressedFwdCall,
}


def _cases(name: str):
    plan = entry_plan(name, load_manifest()[name], load_adts(), resolve=False)
    return [
        instantiate(plan, row, dtype_case)
        for row in load_workloads(name)
        for dtype_case in row["dtype_cases"]
    ]


def _request(name: str, case) -> NSACall:
    """The call the public op assembles from this case, before any tensor exists."""
    indices, params = case.indices, case.params
    dtype = getattr(torch, indices["T"])
    if name == "NSAVarlenFwdOp":
        return NSACall(
            batch=indices["N"],
            c_seq_len=indices["T_q"],
            heads=indices["H"],
            heads_kv=indices["H_kv"],
            dim=indices["D"],
            selected_blocks=indices["SEL"],
            separate_keys="cu_seqlens_k" in case.tensors,
            block_size=params["block_size"],
            scale=indices["D"] ** -0.5 if params["sm_scale"] is None else params["sm_scale"],
            is_causal=params["is_causal"],
            dtype=dtype,
        )
    if name == "NSATopKVarlenFwdOp":
        return NSACall(
            batch=indices["N"],
            c_seq_len=indices["T_q"],
            heads=indices["H"],
            heads_kv=indices["H_kv"],
            dim=indices["D"],
            chunk_num=indices["C"],
            selected_blocks=params["selected_block_num"],
            block_size=params["block_size"],
            scale=indices["D"] ** -0.5 if params["sm_scale"] is None else params["sm_scale"],
            dtype=dtype,
        )
    return NSACall(
        batch=indices["N"],
        c_seq_len=indices["T_q"],
        heads=indices["H"],
        heads_kv=indices["H_kv"],
        dim=indices["DK"],
        dim_v=indices["DV"],
        chunk_num=indices["C"],
        block_size=params["block_size"],
        scale=indices["DK"] ** -0.5 if params["sm_scale"] is None else params["sm_scale"],
        dtype=dtype,
    )


def _op(name: str, case):
    constructors = {
        "NSAVarlenFwdOp": NSAVarlenFwdOp,
        "NSATopKVarlenFwdOp": NSATopKVarlenFwdOp,
        "NSACompressedVarlenFwdOp": NSACompressedVarlenFwdOp,
    }
    return constructors[name](**case.params)


@pytest.mark.smoke
def test_every_manifest_case_has_an_ascend_candidate():
    for name, (kernel, expected) in _SPECS.items():
        cases = _cases(name)
        assert len(cases) == expected
        for case in cases:
            assert kernel.refusal(_request(name, case)) is None, case.case_id
    # Construction validates each registered kernel against its public interface.
    NSAVarlenFwdOp(is_causal=True, sm_scale=0.1, block_size=32)
    NSATopKVarlenFwdOp(sm_scale=1.0, selected_block_num=16, block_size=32)
    NSACompressedVarlenFwdOp(sm_scale=0.08838834764831845, block_size=32)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "name, changes",
    [
        ("NSAVarlenFwdOp", {"dtype": torch.float32}),
        ("NSAVarlenFwdOp", {"block_size": 64}),
        ("NSAVarlenFwdOp", {"selected_blocks": 2}),
        ("NSAVarlenFwdOp", {"is_causal": False}),
        ("NSATopKVarlenFwdOp", {"dtype": torch.float32}),
        ("NSATopKVarlenFwdOp", {"selected_blocks": 32}),
        ("NSATopKVarlenFwdOp", {"scale": 0.5}),
        ("NSACompressedVarlenFwdOp", {"dtype": torch.float32}),
        ("NSACompressedVarlenFwdOp", {"block_size": 64}),
        ("NSACompressedVarlenFwdOp", {"dim": 64}),
    ],
)
def test_unsupported_contracts_are_explicitly_refused(name: str, changes: dict):
    kernel, _ = _SPECS[name]
    assert kernel.refusal(dataclasses.replace(_request(name, _cases(name)[0]), **changes))


@pytest.mark.smoke
@pytest.mark.parametrize("name", _SPECS)
def test_mixed_npu_indices_are_rejected_before_launch(name: str):
    """Guard against accepting metadata on another NPU before a direct kernel launch."""
    kernel_type, _ = _SPECS[name]
    call = _request(name, _cases(name)[0])
    query = ((call.c_seq_len, call.heads, call.dim), call.dtype)
    offsets = ((call.batch + 1,), torch.int32)
    positions = ((call.c_seq_len, 2), torch.int32)
    if name == "NSAVarlenFwdOp":
        kv = ((call.c_seq_len, call.heads_kv, call.dim), call.dtype)
        arguments = (
            query,
            kv,
            kv,
            ((call.c_seq_len, call.heads_kv, call.selected_blocks), torch.int32),
            ((call.c_seq_len, call.heads_kv), torch.int32),
            offsets,
            positions,
        )
    else:
        arguments = (query, ((call.chunk_num, call.heads_kv, call.dim), call.dtype))
        if name == "NSACompressedVarlenFwdOp":
            arguments += (((call.chunk_num, call.heads_kv, call.dim_v), call.dtype),)
        arguments += (offsets, offsets, positions)

    # Metadata-only stubs exercise validation without building or running device code.
    inputs = []
    for shape, dtype in arguments:
        tensor = Mock(shape=shape, dtype=dtype, device=SimpleNamespace(type="npu", index=0))
        tensor.contiguous.return_value = tensor
        tensor.data_ptr.return_value = 0
        inputs.append(tensor)
    inputs[-1].device = SimpleNamespace(type="npu", index=1)
    kernel = object.__new__(kernel_type)
    kernel.call, kernel.dtype, kernel._compiled = call, call.dtype, Mock()
    kernel._selected = False

    with pytest.raises(ValueError, match="every input must be on"):
        kernel(*inputs)
    kernel._compiled.assert_not_called()


@pytest.mark.smoke
@pytest.mark.parametrize(
    "name, case",
    [
        pytest.param(name, case, id=f"{name}-{case.case_id}")
        for name in _SPECS
        for case in _cases(name)
    ],
)
def test_public_ascend_path_matches_the_reference(name: str, case):
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")
    if "cu_seqlens_k" in case.signature.inputs:
        from workloads.attention.nsa import NSASelectedCall

        workload = NSASelectedCall(case)
    else:
        workload = _WORKLOADS[name](case)
    inputs = workload.gen_inputs()
    expected = workload.ref_program(*inputs)
    args, kwargs = case.signature.forward_arguments(inputs)
    actual = _op(name, case)(*args, **kwargs)
    compare_outputs(actual, expected, workload.verification(*inputs))
    if name == "NSACompressedVarlenFwdOp":
        lse = actual[1]
        assert lse.shape == (inputs[0].shape[1], inputs[0].shape[0])
        assert lse.dtype == torch.float32 and lse.is_contiguous()
        no_closed_chunk = inputs[-1][:, 1] + 1 < case.params["block_size"]
        assert torch.isneginf(lse[:, no_closed_chunk]).all().item()


@pytest.mark.smoke
def test_nsa_compressed_partial_second_tile():
    """A 33rd closed chunk changes the value and LSE for just the last two tokens."""
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")
    device = run_device()
    n = 33 * 32 + 1
    q = torch.zeros((n, 32, 128), dtype=torch.float16, device=device)
    k = torch.zeros((34, 2, 128), dtype=q.dtype, device=device)
    v = torch.ones_like(k)
    v[32, 0] = 34
    v[32, 1] = 67
    v[33] = 100
    offsets = torch.tensor([0, n], dtype=torch.int32, device=device)
    chunks = torch.tensor([0, len(k)], dtype=torch.int32, device=device)
    positions = torch.arange(n, dtype=torch.int32, device=device)
    tokens = torch.stack((torch.zeros_like(positions), positions), 1)

    out, lse = NSACompressedVarlenFwdOp(block_size=32)(q, k, v, offsets, chunks, tokens)
    expected = torch.ones_like(out)
    expected[:31] = 0
    expected[-2:, :16] = 2
    expected[-2:, 16:] = 3
    torch.testing.assert_close(out, expected)
    closed = (positions + 1) // 32
    torch.testing.assert_close(lse, closed.float().log().expand_as(lse), rtol=1e-5, atol=1e-6)


@pytest.mark.smoke
@pytest.mark.parametrize("name", _SPECS)
def test_empty_npu_domain_uses_current_constructor_parameters(name: str, monkeypatch):
    from tileops._ops.op_base import Op
    from tileops._ops.typed.op_base import Op as TypedOp

    case = _cases(name)[0]
    op = _op(name, case)
    monkeypatch.setattr(
        TypedOp if isinstance(op, TypedOp) else Op, "_writes_no_elements", lambda self, call: True
    )
    # Resolve no device facts in this metadata-only test.
    monkeypatch.setattr(
        "tileops._ops.attention.nsa.NSACall", lambda **values: NSACall(**{**values, "device": None})
    )
    reject = Mock(side_effect=ValueError("unsupported empty domain"))
    monkeypatch.setattr(op, "key_for", reject)
    call = SimpleNamespace(indices=case.indices, device=SimpleNamespace(type="npu", index=0))
    with pytest.raises(ValueError, match="unsupported empty domain"):
        op._writes_no_elements(call)
    request = reject.call_args.args[1]
    assert request.block_size == op.block_size
    assert request.scale == _request(name, case).scale
