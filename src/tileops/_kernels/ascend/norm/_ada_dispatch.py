"""Adaptive LayerNorm candidate dispatcher; no production registration change."""

from tileops._kernels.ascend.norm import _ada_fp32_simd as simd
from tileops._kernels.ascend.norm import _ada_resident as resident

_MEASURED_LANES = {
    (4096, 1536, "bfloat16", 1e-05, False): 128,
    (4096, 1536, "bfloat16", 1e-05, True): 128,
}


def select_build(original, m, n, dtype, eps, gated):
    if dtype == "float32" and n % 64 == 0 and 0 < n and 10 * n * 4 < 208 * 1024:  # noqa: SIM300
        return simd.build(m, n, dtype, eps, gated)
    if 0 < n <= 4096:
        lanes = _MEASURED_LANES.get((m, n, dtype, eps, gated), 256)
        return resident.build(m, n, dtype, eps, gated, lanes=lanes)
    return original(m, n, dtype, eps, gated)
