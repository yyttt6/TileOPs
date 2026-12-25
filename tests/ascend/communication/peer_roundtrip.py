import torch
import torch_npu  # noqa: F401

from tileops.communication import PeerChannel


def main():
    torch.npu.set_device(0)
    forward = PeerChannel(0, 1, 262144)
    backward = PeerChannel(1, 0, 262144)
    try:
        for n in (1024, 8192, 262144, 16384, 1024):
            x = torch.randn(n, device="npu:0", dtype=torch.bfloat16)
            y = forward(x)
            assert y.device.index == 1
            z = backward(y)
            assert torch.equal(x, z)
            assert torch.equal(x.cpu(), y.cpu())  # independent check outside transport
            print("roundtrip", n, "bitwise match")
        print("bytes", forward.bytes, backward.bytes)
    finally:
        backward.close()
        forward.close()


if __name__ == "__main__":
    main()
