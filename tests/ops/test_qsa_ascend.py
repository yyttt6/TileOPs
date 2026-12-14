"""Ascend QSA coverage: manifest agreement, explicit refusal and the public device path."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.compile_contract import (
    assert_fake_matches_eager,
    assert_op_owns_graph_nodes,
    assert_same_result,
    register_compile_contract,
)
from tileops._kernels.ascend.attention.qsa import PHYSICAL_TOP_K, AscendQSAKernel
from tileops._kernels.attention.call_spec import QSACall
from tileops.attention import QSAFwdOp
from tileops.manifest import load_adts, load_manifest, load_workloads
from tileops.manifest._plan import entry_plan
from tileops.manifest._workload import instantiate
from workloads.attention.qsa import QSAWorkload, qsa_torch_device
from workloads.device import run_device, run_device_available
from workloads.numerics import compare_outputs
from workloads.workload_base import manifest_call


def _cases():
    plan = entry_plan("QSAFwdOp", load_manifest()["QSAFwdOp"], load_adts(), resolve=False)
    return [instantiate(plan, row, {}) for row in load_workloads("QSAFwdOp")]


def _require_npu():
    device = torch.device(run_device())
    if device.type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")
    return device


def _make_block_indices(total_q: int, kv_length: int, *, seed: int = 0, sorted_blocks: bool = True):
    gen = torch.Generator().manual_seed(seed)
    num_blocks = kv_length // 4
    n_blocks = min(512, num_blocks)
    tail_len = kv_length % 4
    offsets = torch.arange(4, dtype=torch.int32)
    indices = torch.full((total_q, PHYSICAL_TOP_K), -1, dtype=torch.int32)
    for row in range(total_q):
        blocks = torch.randperm(num_blocks, generator=gen)[:n_blocks]
        if sorted_blocks:
            blocks, _ = blocks.sort()
        ids = (blocks.to(torch.int32).unsqueeze(1) * 4 + offsets.unsqueeze(0)).reshape(-1)
        indices[row, : n_blocks * 4] = ids
        if tail_len:
            tail = torch.arange(num_blocks * 4, kv_length, dtype=torch.int32)
            indices[row, n_blocks * 4 : n_blocks * 4 + tail_len] = tail
    return indices


@pytest.mark.smoke
def test_every_manifest_case_has_an_ascend_candidate():
    cases = _cases()
    assert len(cases) > 0
    for case in cases:
        assert AscendQSAKernel.refusal(QSACall(dtype=torch.bfloat16)) is None, case.case_id
    QSAFwdOp()


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_unsupported_dtypes_are_explicitly_refused(dtype):
    assert AscendQSAKernel.refusal(QSACall(dtype=dtype)) is not None


@pytest.mark.smoke
def test_mixed_npu_indices_are_rejected_before_launch():
    """Guard against accepting tensors on another NPU before launching the kernel."""
    shapes = (
        ((4, 24, 256), torch.bfloat16),
        ((64, 2, 256), torch.bfloat16),
        ((64, 2, 256), torch.bfloat16),
        ((4, PHYSICAL_TOP_K), torch.int32),
    )
    inputs = []
    for shape, dtype in shapes:
        tensor = Mock(shape=shape, dtype=dtype, device=SimpleNamespace(type="npu", index=0))
        tensor.contiguous.return_value = tensor
        inputs.append(tensor)
    inputs[-1].device = SimpleNamespace(type="npu", index=1)

    kernel = object.__new__(AscendQSAKernel)
    kernel.call = QSACall(dtype=torch.bfloat16)
    kernel.dtype = torch.bfloat16
    kernel._compiled = Mock()

    with pytest.raises(ValueError, match="every input must be on"):
        kernel(*inputs)
    kernel._compiled.assert_not_called()


@pytest.mark.smoke
@pytest.mark.parametrize("case", _cases(), ids=lambda case: case.case_id)
def test_qsa_manifest_cases_match_reference(case):
    _require_npu()
    workload = QSAWorkload(case)
    inputs = workload.gen_inputs()
    expected = workload.ref_program(*inputs)
    actual = QSAFwdOp()(*inputs)
    assert actual.shape == inputs[0].shape
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    compare_outputs(actual, expected, workload.verification(*inputs))


@pytest.mark.smoke
def test_qsa_contract_corners_and_unsorted_blocks():
    """Verify empty rows, invalid prefixes, partial tails and unsorted block indices."""
    device = _require_npu()
    total_q, kv_length = 8, 259
    gen = torch.Generator().manual_seed(11)
    q = torch.randn((total_q, 24, 256), generator=gen, dtype=torch.bfloat16).to(device)
    k = torch.randn((kv_length, 2, 256), generator=gen, dtype=torch.bfloat16).to(device)
    v = torch.randn((kv_length, 2, 256), generator=gen, dtype=torch.bfloat16).to(device)
    indices = _make_block_indices(total_q, kv_length, seed=11, sorted_blocks=False)
    # Row 0: completely empty selection -> exact zeros.
    indices[0] = -1
    # Row 1: invalid leading prefix -> exercises non-zero prefix corner.
    indices[1, :8] = -1
    # Row 2: trailing partial tail in final physical quad -> exercises tile 16 corner.
    indices[2, -4:] = torch.tensor(
        [kv_length - 3, kv_length - 2, kv_length - 1, -1], dtype=torch.int32
    )
    indices = indices.to(device)

    op = QSAFwdOp()
    workload = QSAWorkload(manifest_call("QSAFwdOp", T=total_q, S_kv=kv_length))
    expected = workload.ref_program(q, k, v, indices)
    actual = op(q, k, v, indices)

    compare_outputs(actual, expected, workload.verification(q, k, v, indices))
    assert torch.equal(actual[0], torch.zeros_like(actual[0]))


@pytest.mark.smoke
def test_qsa_two_tile_online_softmax_handoff():
    """Uniform weights across two 128-token tiles (V=0 on tile 0, V=1 on tile 1) average to 0.5."""
    device = _require_npu()
    total_q, kv_length = 2, 256
    q = torch.zeros((total_q, 24, 256), dtype=torch.bfloat16).to(device)
    k = torch.zeros((kv_length, 2, 256), dtype=torch.bfloat16).to(device)
    v_cpu = torch.zeros((kv_length, 2, 256), dtype=torch.bfloat16)
    v_cpu[128:] = 1.0
    v = v_cpu.to(device)
    indices = torch.full((total_q, PHYSICAL_TOP_K), -1, dtype=torch.int32)
    indices[:, :256] = torch.arange(256, dtype=torch.int32).unsqueeze(0)
    indices = indices.to(device)

    actual = QSAFwdOp()(q, k, v, indices)
    expected = torch.full((total_q, 24, 256), 0.5, dtype=torch.bfloat16).to(device)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.smoke
def test_qsa_dynamic_binary_reused_across_shapes():
    """One QSAFwdOp instance serves distinct (T, S_kv) shapes with a single compiled kernel."""
    device = _require_npu()
    op = QSAFwdOp()
    shapes = [(1, 2048), (4, 2051), (32, 4096)]
    for idx, (total_q, kv_length) in enumerate(shapes):
        gen = torch.Generator().manual_seed(100 + idx)
        q = torch.randn((total_q, 24, 256), generator=gen, dtype=torch.bfloat16).to(device)
        k = torch.randn((kv_length, 2, 256), generator=gen, dtype=torch.bfloat16).to(device)
        v = torch.randn((kv_length, 2, 256), generator=gen, dtype=torch.bfloat16).to(device)
        indices = _make_block_indices(total_q, kv_length, seed=100 + idx).to(device)

        workload = QSAWorkload(manifest_call("QSAFwdOp", T=total_q, S_kv=kv_length))
        expected = workload.ref_program(q, k, v, indices)
        actual = op(q, k, v, indices)
        compare_outputs(actual, expected, workload.verification(q, k, v, indices))
    assert len(op._entries_built("qsa_fwd")) == 1


@pytest.mark.smoke
def test_qsa_device_comparator_matches_cpu_oracle():
    """The on-device benchmark comparator stays on NPU and matches the CPU FP32 oracle."""
    device = _require_npu()
    total_q, kv_length = 4, 64
    gen = torch.Generator().manual_seed(17)
    q = torch.randn((total_q, 24, 256), generator=gen, dtype=torch.bfloat16).to(device)
    k = torch.randn((kv_length, 2, 256), generator=gen, dtype=torch.bfloat16).to(device)
    v = torch.randn((kv_length, 2, 256), generator=gen, dtype=torch.bfloat16).to(device)
    indices = _make_block_indices(total_q, kv_length, seed=17)
    indices[0] = -1
    indices = indices.to(device)

    workload = QSAWorkload(manifest_call("QSAFwdOp", T=total_q, S_kv=kv_length))
    expected = workload.ref_program(q, k, v, indices)
    actual = qsa_torch_device(q, k, v, indices)

    assert actual.device == q.device
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    assert torch.equal(actual[0], torch.zeros_like(actual[0]))
    compare_outputs(actual, expected, workload.verification(q, k, v, indices))


register_compile_contract(QSAFwdOp)


def _compile_contract_inputs():
    device = _require_npu()
    total_q, kv_length = 4, 32
    gen = torch.Generator().manual_seed(23)
    q = torch.randn((total_q, 24, 256), generator=gen, dtype=torch.bfloat16).to(device)
    k = torch.randn((kv_length, 2, 256), generator=gen, dtype=torch.bfloat16).to(device)
    v = torch.randn((kv_length, 2, 256), generator=gen, dtype=torch.bfloat16).to(device)
    indices = _make_block_indices(total_q, kv_length, seed=23).to(device)
    return q, k, v, indices


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_qsa_cold_traces_fullgraph_and_matches_eager():
    """A cold torch.compile(op, fullgraph=True) call matches eager QSAFwdOp."""
    inputs = _compile_contract_inputs()
    op = QSAFwdOp()
    compiled_inputs = tuple(t.detach().clone() for t in inputs)
    eager_inputs = tuple(t.detach().clone() for t in inputs)

    compiled = torch.compile(op, fullgraph=True)(*compiled_inputs)

    assert_same_result(compiled, op(*eager_inputs), exact=True)


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_qsa_fake_reports_what_op_returns():
    """Fake-tensor propagation matches the concrete output metadata of QSAFwdOp."""
    inputs = _compile_contract_inputs()
    assert_fake_matches_eager(QSAFwdOp(), *(t.detach() for t in inputs))


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_qsa_traced_graph_holds_only_own_operator():
    """Tracing QSAFwdOp with fullgraph=True keeps only its declared custom operator."""
    inputs = _compile_contract_inputs()
    assert_op_owns_graph_nodes(QSAFwdOp(), *(t.detach() for t in inputs))
