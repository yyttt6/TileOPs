"""Public packed raw-gate KDA correctness, schema, state and dynamic-shape coverage."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tileops.linear_attention import KDAAscFwdOp, KDAFwdOp
from tileops.manifest import load_adts, load_manifest, load_workloads
from tileops.manifest._plan import entry_plan
from tileops.manifest._workload import instantiate
from workloads.device import run_device, run_device_available
from workloads.linear_attention.kda_ascend import KDAAscendWorkload
from workloads.numerics import compare_outputs
from workloads.workload_base import manifest_call

pytestmark = pytest.mark.smoke


def _cases():
    plan = entry_plan("KDAAscFwdOp", load_manifest()["KDAAscFwdOp"], load_adts(), resolve=False)
    return [
        instantiate(plan, row, dtype)
        for row in load_workloads("KDAAscFwdOp")
        for dtype in row.get("dtype_cases", [{}])
    ]


def _workload(length, *, lengths=None, state=False, dtype="float32", device=None):
    some = (["cu_seqlens"] if lengths is not None else []) + (["initial_state"] if state else [])
    return KDAAscendWorkload(
        manifest_call(
            "KDAAscFwdOp",
            dtype_case={"A": dtype, "D": dtype},
            S=length,
            H=2,
            **({"seq_lens": lengths} if lengths is not None else {}),
            some=some,
        ),
        device=device,
    )


def _require_npu():
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")


def test_standalone_contract_and_manifest_cases():
    assert KDAAscFwdOp is not KDAFwdOp
    assert len(_cases()) == 46
    KDAAscFwdOp()


@pytest.mark.parametrize("length", [1, 31, 32, 33, 63, 64, 65, 127, 128, 129])
@pytest.mark.parametrize("state", [False, True], ids=["zero-state", "seeded-state"])
def test_torch_recurrence_agrees_with_independent_reference(length, state):
    workload = _workload(length, state=state, device="cpu")
    inputs = workload.gen_inputs()
    expected = workload.ref_program(*inputs)
    actual = workload.torch_program(*inputs)
    compare_outputs(actual, expected, workload.verification(*inputs))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_reference_preserves_empty_sequence_states(dtype):
    workload = _workload(129, lengths=[0, 64, 0, 65, 0], state=True, dtype=dtype, device="cpu")
    inputs = workload.gen_inputs()
    output, final = workload.ref_program(*inputs)
    assert output.shape == inputs[0].shape
    assert torch.equal(final[[0, 2, 4]], inputs[-1][[0, 2, 4]])
    compare_outputs(
        workload.torch_program(*inputs), (output, final), workload.verification(*inputs)
    )


@pytest.mark.parametrize("which", [0, 1], ids=["output", "final-state"])
def test_numerical_policy_rejects_cleared_results(which):
    workload = _workload(3, state=True, device="cpu")
    inputs = workload.gen_inputs()
    expected = workload.ref_program(*inputs)
    actual = list(expected)
    actual[which] = torch.zeros_like(actual[which])
    with pytest.raises(AssertionError):
        compare_outputs(tuple(actual), expected, workload.verification(*inputs))


@pytest.mark.parametrize("case", _cases(), ids=lambda case: case.case_id)
def test_manifest_cases_match_reference(case):
    _require_npu()
    workload = KDAAscendWorkload(case)
    inputs = workload.gen_inputs()
    saved = tuple(None if x is None else x.clone() for x in inputs)
    expected = workload.ref_program(*inputs)
    actual = KDAAscFwdOp(**workload.arguments())(*inputs)
    compare_outputs(actual, expected, workload.verification(*inputs))
    assert actual[0].is_contiguous() and actual[1].is_contiguous()
    assert actual[0].dtype == torch.bfloat16 and actual[1].dtype == torch.float32
    for original, before in zip(inputs, saved, strict=True):
        if original is not None:
            assert torch.equal(original, before)
    if inputs[-1] is not None:
        assert actual[1].data_ptr() != inputs[-1].data_ptr()


def test_alignment_reselected_when_offset_contents_change():
    _require_npu()
    op = KDAAscFwdOp()
    workload = _workload(128, lengths=[64, 64], state=True)
    inputs = list(workload.gen_inputs())
    for offsets in ([0, 64, 128], [0, 63, 128], [0, 0, 128], [0, 64, 128]):
        inputs[-2].copy_(torch.tensor(offsets, dtype=torch.int64, device=inputs[0].device))
        compare_outputs(op(*inputs), workload.ref_program(*inputs), workload.verification(*inputs))
    assert len(op._entries_built("kda_ascend")) == 1


def test_dynamic_tokens_reuse_one_kernel_entry():
    _require_npu()
    op = KDAAscFwdOp()
    for length in (64, 128, 65, 129, 130, 192, 1):
        workload = _workload(length, state=True)
        inputs = workload.gen_inputs()
        compare_outputs(op(*inputs), workload.ref_program(*inputs), workload.verification(*inputs))
    assert len(op._entries_built("kda_ascend")) == 1


def test_state_continuation_matches_full_prefill():
    _require_npu()
    workload = _workload(129, state=True)
    inputs = workload.gen_inputs()
    q, k, v, gate, beta, a_log, bias, _, state = inputs
    op = KDAAscFwdOp()
    full = op(*inputs)
    cut = 64
    first = [x[:, :cut].contiguous() for x in (q, k, v, gate, beta)]
    second = [x[:, cut:].contiguous() for x in (q, k, v, gate, beta)]
    first_o, carry = op(*first, a_log, bias, initial_state=state)
    second_o, final = op(*second, a_log, bias, initial_state=carry)
    compare_outputs(
        (torch.cat((first_o, second_o), dim=1), final), full, workload.verification(*inputs)
    )


register_compile_contract(KDAAscFwdOp)


@pytest.mark.usefixtures("isolated_dynamo")
def test_cold_fullgraph_compile_and_graph_ownership():
    _require_npu()
    workload = _workload(65, lengths=[0, 1, 64], state=True)
    inputs = workload.gen_inputs()
    expected = workload.ref_program(*inputs)
    op = KDAAscFwdOp()
    actual = torch.compile(op, backend="eager", fullgraph=True)(*inputs)
    compare_outputs(actual, expected, workload.verification(*inputs))
    assert_op_owns_graph_nodes(KDAAscFwdOp(), *inputs)


@pytest.mark.parametrize("batch,heads", [(1, 32), (2, 16)])
def test_kda_decode_full_vector_grid(batch, heads):
    """Exercise both value panels, independent heads and the returned FP32 state."""
    from workloads.linear_attention.kda import kda_ref, kda_verification

    _require_npu()
    rng = torch.Generator().manual_seed(2717)
    shape = (batch, 1, heads, 128)
    op = KDAFwdOp(use_qk_l2norm_in_kernel=True)
    state = torch.randn(batch, heads, 128, 128, generator=rng) * 0.01
    for _ in range(2):
        q, k, v = ((torch.randn(shape, generator=rng) * 0.1).bfloat16() for _ in range(3))
        g = -torch.rand(shape, generator=rng).bfloat16()
        beta = torch.rand(shape[:-1], generator=rng).bfloat16()
        inputs = q, k, v, g, beta, state
        expected = kda_ref(*inputs, l2norm=True)
        actual = tuple(x.cpu() for x in op(*(x.to(run_device()) for x in inputs)))
        compare_outputs(actual, expected, kda_verification(inputs))
        state = actual[1]
