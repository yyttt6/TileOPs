"""Host validation and runtime program selection for the packed Ascend KDA backend."""

from unittest.mock import Mock

import pytest
import torch

from tileops._kernels.ascend.linear_attention import kda_ascend as backend
from tileops._kernels.linear_attention.call_spec import KDAAscendCall
from tileops.linear_attention import KDAAscFwdOp
from workloads.linear_attention.kda_ascend import KDAAscendWorkload
from workloads.workload_base import manifest_call

pytestmark = pytest.mark.smoke


def _inputs(lengths=(64, 64), *, state=True, dtype="float32"):
    call = manifest_call(
        "KDAAscFwdOp",
        dtype_case={"A": dtype, "D": dtype},
        S=sum(lengths),
        H=2,
        seq_lens=list(lengths),
        some=["cu_seqlens"] + (["initial_state"] if state else []),
    )
    return list(KDAAscendWorkload(call, device="cpu").gen_inputs())


@pytest.mark.parametrize(
    "lengths,aligned", [([64, 64], True), ([63, 65], False), ([0, 64, 0], True), ([0, 1, 0], False)]
)
def test_normalize_reads_current_sequence_lengths(lengths, aligned):
    result = backend.normalize_inputs(*_inputs(lengths))
    assert result[-1] is aligned
    assert result[-2] == len(lengths)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_optional_inputs_and_gate_parameter_conversion(dtype):
    inputs = _inputs([64], state=False, dtype=dtype)
    inputs[-2] = None
    a_log, bias, offsets, initial, heads, sequences, aligned = backend.normalize_inputs(*inputs)
    assert a_log.dtype == bias.dtype == initial.dtype == torch.float32
    assert offsets.tolist() == [0, 64]
    assert (heads, sequences, aligned) == (2, 1, True)
    assert torch.count_nonzero(initial) == 0


@pytest.mark.parametrize(
    "slot,change,match",
    [
        (0, lambda x: x.expand(2, -1, -1, -1), "B=1"),
        (1, lambda x: x[:, :-1], "k must have shape"),
        (2, lambda x: x[..., :64], "K=V"),
        (3, lambda x: x.to(torch.bfloat16), "raw_g must be torch.float32"),
        (4, lambda x: x.float(), "q, k, v, and beta"),
        (5, lambda x: x.double(), "must be float32 or bfloat16"),
        (6, lambda x: x[:128], "a_log/dt_bias"),
        (7, lambda x: x.int(), "int64 vector"),
        (7, lambda x: torch.tensor([1, 64, 128]), "start at 0"),
        (7, lambda x: torch.tensor([0, 64, 129]), "end at total_tokens"),
        (7, lambda x: torch.tensor([0, 129, 128]), "nondecreasing"),
        (8, lambda x: x.to(torch.bfloat16), "initial_state must be float32"),
        (0, lambda x: x.transpose(-1, -2).contiguous().transpose(-1, -2), "contiguous"),
    ],
)
def test_invalid_inputs_rejected_before_compilation(slot, change, match):
    inputs = _inputs()
    inputs[slot] = change(inputs[slot])
    with pytest.raises((ValueError, TypeError), match=match):
        backend.normalize_inputs(*inputs)


@pytest.mark.parametrize(
    "heads,sequences,dtype",
    [
        (0, 1, torch.bfloat16),
        (3, 1, torch.bfloat16),
        (2, 0, torch.bfloat16),
        (2, 1025, torch.bfloat16),
        (2, 1, torch.float16),
        (2, 1, torch.float32),
    ],
)
def test_unsupported_call_refusal(heads, sequences, dtype):
    assert (
        backend.AscendKDAPrefillKernel.refusal(
            KDAAscendCall(heads=heads, sequences=sequences, dtype=dtype)
        )
        is not None
    )


def test_cached_op_reselects_alignment_from_offset_contents(monkeypatch):
    monkeypatch.setattr(backend.AscendKDAPrefillKernel, "devices", frozenset({"cpu"}))
    monkeypatch.setattr(backend, "get_num_cube_cores", lambda **kw: 32)
    stages = Mock()
    payload = [None] * 6
    prepare = Mock(return_value=payload)
    state = Mock(side_effect=lambda w, u, kg, dec, h0, cu: (None, None, h0.clone()))
    out = Mock(side_effect=lambda qg, aqk, h, vn, cu: torch.zeros_like(inputs[0]))
    stages.return_value = (prepare, state, out)
    monkeypatch.setattr(backend, "_compile_stages", stages)
    inputs = _inputs()
    op = KDAAscFwdOp()
    for offsets, aligned in [
        ([0, 64, 128], True),
        ([0, 63, 128], False),
        ([0, 0, 128], True),
        ([0, 64, 128], True),
    ]:
        inputs[-2].copy_(torch.tensor(offsets))
        result = op(*inputs)
        assert torch.equal(result[1], inputs[-1])
        assert stages.call_args.args == (2, 2, aligned, 32)
    assert len(op._entries_built("kda_ascend")) == 1
    assert prepare.call_count == state.call_count == out.call_count == 4


def test_inputs_on_different_devices_are_rejected():
    inputs = _inputs()
    inputs[1] = inputs[1].to("meta")
    with pytest.raises(ValueError, match="same device"):
        backend.normalize_inputs(*inputs)


def test_excess_sequence_count_rejected():
    inputs = _inputs()
    inputs[-2] = torch.zeros(1026, dtype=torch.int64)
    with pytest.raises(ValueError, match="num_seqs must be <= 1024"):
        backend.normalize_inputs(*inputs)


def test_unknown_core_count_fails_before_compilation(monkeypatch):
    monkeypatch.setattr(backend.AscendKDAPrefillKernel, "devices", frozenset({"cpu"}))
    monkeypatch.setattr(backend, "get_num_cube_cores", lambda **kw: 0)
    stages = Mock()
    monkeypatch.setattr(backend, "_compile_stages", stages)
    inputs = _inputs()
    with pytest.raises(RuntimeError, match="Cube core count"):
        KDAAscFwdOp()(*inputs)
    stages.assert_not_called()
