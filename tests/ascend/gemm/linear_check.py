"""Check projection schedules against PyTorch on one device, outside the model."""

import torch
import torch_npu  # noqa: F401

from tileops._kernels.ascend.gemm.linear import linear
from tileops.elementwise import AddFwdOp


def main():
    torch.npu.set_device(0)
    torch.manual_seed(7)
    for m, n, k, mode in [
        (1, 151936, 1024, "logits"),
        (5, 2048, 1024, "bf16"),
        (1, 1024, 8192, "bias"),
        (21, 8192, 8192, "bias"),
        (21, 29568, 8192, "bf16"),
        (1, 8192, 29568, "bf16"),
        (1, 152064, 8192, "logits"),
    ]:

        def rand(*shape):
            return torch.randn(*shape, device="npu:0", dtype=torch.bfloat16) * 0.02

        x, w = rand(m, k), rand(n, k)
        bias = rand(n) if mode == "bias" else None
        actual = linear(x, w, fp32=mode != "bf16")
        if bias is not None:
            actual = AddFwdOp()(actual, bias.float()).bfloat16()
        ref = torch.nn.functional.linear(
            x.float(), w.float(), None if bias is None else bias.float()
        )
        diff = (actual.float() - ref).abs()
        print(m, n, k, mode, "max error", diff.max().item(), flush=True)
        torch.testing.assert_close(
            actual.float(), ref, atol=1e-5, rtol=1e-4 if mode == "logits" else 0.005
        )
    torch.npu.synchronize()


if __name__ == "__main__":
    main()
