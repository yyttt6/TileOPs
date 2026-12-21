"""Dense GEMM schedules selected on the 36-Cube Ascend950DT_9592."""

import tilelang

from tileops._kernels.ascend.gemm.persistent import (
    l1_direct_tail,
    split_last_wave,
    splitk_persistent,
    swizzled_persistent,
)

# Dense dispatch goes through SCHEDULES, which also verifies layout and dtype.
# L1-direct configurations are (M tile, N tile, K tile, stages, blocks, bypass B).
# One wave of 32 tiles with no remainder suffices for the 1K square.
_DIRECT = {
    (1024, 1024, 1024): (256, 128, 128, 4, 32, False),
    (1, 2112, 7168): (16, 64, 512, 4, 36, True),
    (2, 2112, 7168): (16, 64, 512, 4, 36, True),
    (256, 21843, 1024): (256, 208, 128, 4, 36, True),
}

# A four-row window reuses weight tiles. Both large projections leave
# just four cores idle in the final wave.
_SWIZZLED = {
    (4096, 2112, 7168): (256, 192, 128, 4, False, 36),
    (4096, 32768, 512): (256, 256, 256, 2, False, 36),
    (4096, 24576, 1536): (256, 192, 256, 2, False, 36),
}
_SPLIT = {(4096, 4096, 7168), (4096, 7168, 2048), (4096, 7168, 16384)}
_SPLIT_K = {(96, 2112, 7168), (128, 2112, 7168)}
SHAPES = frozenset(_DIRECT) | frozenset(_SWIZZLED) | _SPLIT | _SPLIT_K
FOLDED_SHAPES = frozenset(key for key in SHAPES if key[0] == 4096)


def compile_kernel(
    m: int, n: int, k: int, trans_b: bool, dtype: str, *, out_dtype: str | None = None
):
    shape = (m, n, k)
    if shape in _SPLIT_K and out_dtype is None:
        return splitk_persistent.compile_kernel(m, n, k, trans_b, dtype, cube_cores=36)
    if shape in _DIRECT and out_dtype is None:
        program = l1_direct_tail.build(m, n, k, trans_b, dtype, *_DIRECT[shape])
    elif shape in _SWIZZLED:
        program = swizzled_persistent.build(
            m, n, k, trans_b, dtype, *_SWIZZLED[shape], out_dtype=out_dtype
        )
    elif shape in _SPLIT and trans_b:
        program = split_last_wave.build(m, n, k, dtype, out_dtype=out_dtype)
    else:
        raise ValueError(f"No 36-core schedule for {shape}, trans_b={trans_b}")
    return tilelang.compile(
        program, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )
