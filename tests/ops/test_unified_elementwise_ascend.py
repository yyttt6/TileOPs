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


@pytest.mark.smoke
def test_ascend_broadcast_kernels_read_runtime_values():
    device = run_device()
    if torch.device(device).type != "npu":
        pytest.skip("Ascend broadcast kernels")

    # The 192-element row leaves a partial 128-lane vector in half precision.
    x = torch.linspace(-2, 2, 2 * 5 * 192, dtype=torch.float16, device=device).reshape(2, 5, 3, 64)
    end = -x
    bound = torch.tensor(
        [-0.5, 0.25, 0.5, 1.0, float("nan")], device=device, dtype=x.dtype
    ).reshape(5, 1, 1)
    upper = torch.flip(bound, (0,)).contiguous()
    clamp, lerp = ClampFwdOp(), LerpFwdOp()
    for _ in range(2):
        torch.testing.assert_close(
            clamp(x, bound, upper), torch.clamp(x, bound, upper), equal_nan=True
        )
        torch.testing.assert_close(lerp(x, end, bound), torch.lerp(x, end, bound), equal_nan=True)
        bound.neg_()
    # Reuse each mask over multiple rows and switch batches within one call.
    a = torch.arange(2 * 8192, dtype=torch.int32, device=device).reshape(2, 2, 16, 256)
    raw = torch.tensor([0, 1, 2, 127, 128, 255, 0, 1], dtype=torch.uint8, device=device)
    m = raw.repeat(64).reshape(2, 1, 1, 256).contiguous()
    m[1] = 0
    fill = MaskedFillFwdOp()
    value = torch.tensor(7, dtype=a.dtype, device=device)
    for _ in range(2):
        expected = torch.where(m != 0, value, a)
        torch.testing.assert_close(fill(a, m.view(torch.bool), value), expected)
        torch.testing.assert_close(fill(a, m.view(torch.bool), 7), torch.where(m != 0, 7, a))
        value.add_(3)
        m.copy_(m.flip([0]))
