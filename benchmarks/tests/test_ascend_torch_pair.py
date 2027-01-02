"""Reject compiled comparison rows that never reach a native graph."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks.ascend import torch_pair


def test_reject_uncompiled_backend():
    with pytest.raises(ValueError, match="Unsupported NPU compiler"):
        torch_pair._compile(torch.sigmoid, torch_pair.GraphEvidence("eager"))


def test_captured_call_cannot_be_silently_skipped(monkeypatch):
    monkeypatch.setattr(torch._dynamo, "lookup_backend", lambda _: object())
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    run = torch_pair._compile(torch.sigmoid, torch_pair.GraphEvidence("npugraph_ex"))
    with pytest.raises(RuntimeError, match="graph execution"):
        run(torch.zeros(2))


def test_benchmark_missing_torch_program_does_not_compare_reference_to_itself():
    name = "Example"
    case = SimpleNamespace(
        _call=SimpleNamespace(signature=SimpleNamespace(name=name)),
        workload=SimpleNamespace(ref_program=torch.relu),
    )
    with pytest.raises(ValueError, match="separate PyTorch"):
        torch_pair.npu_baselines(name, case)


def test_written_inputs_have_independent_resets(monkeypatch):
    def update(x, state):
        return state.add_(x)

    monkeypatch.setattr(torch_pair, "_compile", lambda fn, evidence: fn)
    x = torch.ones(2)
    state = torch.tensor([1.0, 2.0])
    case = SimpleNamespace(torch=update, inputs=(x, state))
    eager, compiled = torch_pair.torch_pair(case, written=(1,)).values()
    assert len({state.data_ptr(), eager.args[1].data_ptr(), compiled.args[1].data_ptr()}) == 3
    for impl in (eager, compiled):
        for _ in range(2):
            impl.reset()
            torch.testing.assert_close(impl.run(*impl.args), torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(state, torch.tensor([1.0, 2.0]))
