"""Exercise BF16 boundaries for the Ascend stream operators."""

import pytest
import torch

from tileops.sequence_modeling import GatedStreamMeanFwdOp, ResidualStreamInjectFwdOp
from workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.parametrize("tokens,streams,hidden", [(3, 4, 2560), (5, 4, 256), (2, 3, 131)])
def test_inject_rounds_before_adding(tokens, streams, hidden):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend stream test")
    rng = torch.Generator().manual_seed(11)
    branch = torch.randn(tokens, hidden, generator=rng).bfloat16()
    weight = torch.randn(tokens, streams, 1, generator=rng).bfloat16()
    product = (branch.float()[:, None] * weight.float()).bfloat16()
    residual = -product
    args = [t.to(run_device()) for t in (residual, branch, weight)]
    result = ResidualStreamInjectFwdOp()(*args)
    torch.testing.assert_close(result.cpu(), torch.zeros_like(residual), rtol=0, atol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("hidden", [2560, 256, 67])
def test_stream_mean_keeps_each_stream_separate(hidden):
    if torch.device(run_device()).type != "npu":
        pytest.skip("Ascend stream test")
    logits = torch.zeros(2, 4, hidden, dtype=torch.bfloat16)
    values = torch.arange(8).view(2, 4, 1).expand_as(logits).contiguous().bfloat16()
    expected = (values.float().mean(dim=1) * 0.5).bfloat16()
    result = GatedStreamMeanFwdOp()(logits.to(run_device()), values.to(run_device()))
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
