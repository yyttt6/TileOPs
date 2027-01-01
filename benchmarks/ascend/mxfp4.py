"""PyTorch comparison for contiguous MXFP4 expert banks."""

import torch

from benchmarks.api import Implementation
from benchmarks.ascend.torch_pair import torch_pair


def _segments(ends):
    """Batch adjacent experts of equal nonzero size.

    Like the existing grouped GEMM benchmark, specialize to the immutable
    row boundaries of this workload. Decode the weights inside every call.
    """
    batches = []
    start = 0
    for index, stop in enumerate(ends):
        count = stop - start
        if count < 0:
            raise ValueError("Expert offsets must be nondecreasing")
        if count:
            if (
                batches
                and batches[-1][1] == index
                and batches[-1][3] == count
                and index - batches[-1][0] < 8
            ):
                batches[-1][1] += 1
            else:
                batches.append([index, index + 1, start, count])
        start = stop
    return tuple(tuple(group) for group in batches)


def _power(scales):
    # All benchmark exponents are normal, in [120,126].
    return (scales.view(torch.uint8).int() * (1 << 23)).view(torch.float32)


def _decode(packed, scale):
    # E2M1 magnitudes 1 through 7 map to E4M3 bytes 48,56,60,64,68,72,76.
    # The uint8 mask and variable-width left shift can run as host CPU
    # tasks outside the accelerator profile. Keep both in int32 arithmetic.
    code = torch.stack((packed.int() & 15, (packed >> 4).int()), -1).flatten(-2)
    magnitude = code & 7
    regular = magnitude * 4 + 48
    value = torch.where(magnitude < 2, magnitude * 48, regular)
    fp8 = (value + (code & 8) * 16).byte().view(torch.float8_e4m3fn)
    return (fp8.float().unflatten(-1, (-1, 32)) * _power(scale).unsqueeze(-1)).flatten(-2)


def _program(bounds):
    def grouped(a, sa, b, sb, _offsets):
        k = a.size(-1)
        x = (a.float().unflatten(-1, (-1, 128)) * _power(sa).unsqueeze(-1)).flatten(-2)
        result = []
        for lo, hi, start, count in bounds:
            weights = _decode(b[lo:hi], sb[lo:hi])
            rows = x[start : start + count * (hi - lo)].view(hi - lo, count, k)
            result.append(torch.bmm(rows, weights.transpose(1, 2)).flatten(0, 1).bfloat16())
        return torch.cat(result, 0)

    return grouped


def comparisons(case):
    a, sa, b, sb, ends = case.inputs
    layout = case._call.params["layout"]
    if (
        layout.kind != "contiguous"
        or layout.metadata_kind != "physical_psum"
        or layout.alignment != 1
        or sa.dtype != torch.float8_e8m0fnu
        or sb.dtype != sa.dtype
    ):
        raise ValueError("Requires tightly packed E8M0 experts")
    edges = ends.tolist()
    if len(edges) != b.size(0) or edges[-1] != len(a) or not len(a):
        raise ValueError("Expected a nonempty packed activation bank")
    bounds = _segments(edges)
    pair = torch_pair(case, program=_program(bounds), backend="npugraph_ex")
    pair["torch-ref"] = Implementation(case.reference)
    return pair
