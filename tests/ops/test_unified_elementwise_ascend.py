"""The three public names dispatch each call by its argument members."""

import pytest
import torch

from tileops.elementwise import ClampFwdOp, LerpFwdOp, MaskedFillFwdOp
from workloads.device import run_device


@pytest.mark.smoke
def test_ascend_unified_scalar_and_tensor_calls_reuse_an_instance():
    device = run_device()
    if torch.device(device).type != "npu":
        pytest.skip("Ascend scalar/tensor compatibility")
    x = torch.linspace(-2, 2, 32, device=device).reshape(4, 8)
    other = x.flip([1]).contiguous()
    bound = torch.linspace(-0.5, 0.5, 8, device=device)
    clamp, lerp, fill = ClampFwdOp(), LerpFwdOp(), MaskedFillFwdOp()
    for lo, hi in [(-0.5, 0.5), (None, bound), (0.25, None)]:
        torch.testing.assert_close(clamp(x, lo, hi), torch.clamp(x, lo, hi))
    for weight in (0.25, bound, 0.75):
        torch.testing.assert_close(lerp(x, other, weight), torch.lerp(x, other, weight))
    mask = x > 0
    for value in (0.25, torch.tensor(-1.0, device=device), 0.75):
        torch.testing.assert_close(fill(x, mask, value), x.masked_fill(mask, value))
