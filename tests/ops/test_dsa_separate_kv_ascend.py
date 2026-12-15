"""Correctness of the public per-head, separate-K/V DSA op."""

import pytest
import torch

from tileops.attention import DSASeparateKVFwdOp
from workloads.attention.dsa import DSASeparateKVWorkload
from workloads.device import run_device
from workloads.workload_base import manifest_call

# The mask keeps True; the op writes BSHD, so a fully dropped row is all zeros.
_MASKED_ROW, _KEPT_ROW = 0, 1


def _call_workload(batch, seq, kv_len):
    """The manifest call of one shape and its CPU workload."""
    call = manifest_call("DSASeparateKVFwdOp", B=batch, S=seq, S_kv=kv_len, K=min(2048, kv_len))
    return DSASeparateKVWorkload(call, device="cpu")


def _drop_first_row_and_keep_second(inputs):
    """One fully masked query row and one fully kept row, shared by every head."""
    inputs[-1][:, :, _MASKED_ROW].fill_(False)
    inputs[-1][:, :, _KEPT_ROW].fill_(True)
    return inputs


def _check(workload, inputs, batch, seq):
    """Run the op against the workload reference and check the output contract."""
    expected = workload.ref_program(*inputs)
    op = DSASeparateKVFwdOp()
    actual = op(*(tensor.to(torch.device(run_device())) for tensor in inputs))
    assert [type(kernel).__name__ for kernel in op.iter_kernels()] == ["AscendDSASeparateKVKernel"]
    actual = actual.cpu()
    assert actual.shape == (batch, seq, 64, 256)
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    assert torch.count_nonzero(actual[:, _MASKED_ROW]) == 0
    tolerance = workload.verification(*inputs).tolerance({})
    torch.testing.assert_close(actual, expected, **tolerance)


@pytest.mark.parametrize(
    "batch,seq,kv_len",
    [
        pytest.param(1, 8, 257, marks=pytest.mark.smoke, id="partial-index-tile"),
        pytest.param(1, 32, 96, marks=pytest.mark.smoke, id="single-index-tile"),
        pytest.param(1, 2, 256, marks=pytest.mark.smoke, id="aligned-vector-mask"),
        pytest.param(1, 2, 65536, marks=pytest.mark.full, id="sparse-decode-kv64k"),
        pytest.param(1, 32, 49152, marks=pytest.mark.full, id="sparse-prefill-kv48k"),
        pytest.param(1, 32, 2049, marks=pytest.mark.full, id="all-dma-row-offsets"),
        pytest.param(2, 3, 2050, marks=pytest.mark.full, id="two-batches"),
        pytest.param(1, 2, 32769, marks=pytest.mark.full, id="long-mask-cache"),
        # Partial index tiles: an odd tail row and a tail below the 128-wide tile.
        pytest.param(1, 16, 145, marks=pytest.mark.full, id="tail-145"),
        pytest.param(1, 16, 160, marks=pytest.mark.full, id="tail-160"),
        pytest.param(1, 16, 319, marks=pytest.mark.full, id="tail-319"),
        # 48 default head-group tasks over the device's core count leave a partial round.
        pytest.param(1, 3, 257, marks=pytest.mark.full, id="nondivisible-task-grid"),
    ],
)
def test_dsa_separate_kv_ascend(batch, seq, kv_len):
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("requires the Ascend backend")
    workload = _call_workload(batch, seq, kv_len)
    inputs = _drop_first_row_and_keep_second(workload.gen_inputs())
    _check(workload, inputs, batch, seq)


@pytest.mark.smoke
def test_dsa_separate_kv_both_halves_of_a_tile_contribute():
    """Uniform weights must average both AIV halves of one 128-wide selection tile.

    Q and K are zero, so every selected position carries the same weight, and V is
    0 over the first half of the tile and 1 over the second: the output is 0.5.
    A keep flag that only covers the half one AIV gathers returns 0 (or 1).
    """
    device = torch.device(run_device())
    if device.type != "npu":
        pytest.skip("requires the Ascend backend")
    batch, seq, kv_len = 1, 8, 128
    q = torch.zeros(batch, 64, seq, 256, dtype=torch.bfloat16, device=device)
    k = torch.zeros(batch, 64, kv_len, 256, dtype=torch.bfloat16, device=device)
    v = torch.zeros(batch, 64, kv_len, 256, dtype=torch.bfloat16, device=device)
    v[:, :, kv_len // 2 :, :] = 1.0
    indices = (
        torch.arange(kv_len, dtype=torch.int32, device=device)
        .view(1, 1, kv_len)
        .expand(batch, seq, kv_len)
        .contiguous()
    )
    attention_mask = torch.ones(batch, 1, seq, kv_len, dtype=torch.bool, device=device)
    actual = DSASeparateKVFwdOp()(q, k, v, indices, attention_mask)
    torch.testing.assert_close(actual, torch.full_like(actual, 0.5), rtol=1e-2, atol=1e-2)
