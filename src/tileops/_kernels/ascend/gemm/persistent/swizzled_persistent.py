"""Persistent GEMM with row-window swizzling and L1-direct unit flags."""

import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout

# One entry per served shape; every field names a value the schedule fixes per case.
_CONFIGS = {
    (4096, 7168, 2048): {"tile_m": 256, "tile_n": 256},
    (4096, 4096, 7168): {"tile_m": 256, "tile_n": 256},
    (4096, 7168, 16384): {"tile_m": 256, "tile_n": 256},
    (4096, 24576, 1536): {"tile_m": 256, "tile_n": 256},
    (4096, 2112, 7168): {"tile_m": 256, "tile_n": 176, "tile_k": 128, "num_stages": 4},
    (128, 7168, 2048): {
        "tile_m": 128,
        "tile_n": 224,
        "tile_k": 128,
        "num_stages": 3,
        "notalloc": True,
    },
    (64, 7168, 2048): {
        "tile_m": 64,
        "tile_n": 224,
        "tile_k": 256,
        "num_stages": 2,
        "notalloc": True,
    },
    (32, 4096, 7168): {
        "tile_m": 32,
        "tile_n": 128,
        "tile_k": 256,
        "num_stages": 4,
        "notalloc": True,
    },
    (16, 4096, 7168): {
        "tile_m": 16,
        "tile_n": 128,
        "tile_k": 256,
        "num_stages": 4,
        "notalloc": True,
    },
    (32, 24576, 4096): {
        "tile_m": 32,
        "tile_n": 384,
        "tile_k": 128,
        "num_stages": 4,
        "notalloc": True,
    },
}


def build(
    m: int,
    n: int,
    k: int,
    trans_b: bool,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int = 256,
    num_stages: int = 2,
    notalloc: bool = False,
    num_blocks: int = 32,
    out_dtype: str | None = None,
):
    """Build one ``D = A @ B.T`` for shapes that are whole multiples of their tiles.

    Tiles are walked in a window of up to four M rows; every other row window
    walks N backwards, so neighbouring cores share the same weight tiles in L2.
    """
    if not trans_b:
        raise ValueError("this schedule serves trans_b=True only")
    if dtype not in ("bfloat16", "float16"):
        raise ValueError(f"this schedule serves 16-bit floats, got {dtype}")
    if any(type(value) is not int or value <= 0 for value in (m, n, k, tile_m, tile_n)):
        raise ValueError("dimensions and physical tiles must be positive integers")
    if any(tile % 16 for tile in (tile_m, tile_n, tile_k)):
        raise ValueError("16-aligned physical tiles required")
    if m % tile_m or n % tile_n or k % tile_k:
        raise ValueError("this schedule requires M, N and K to be whole multiples of their tiles")
    if 2 * (tile_m + tile_n) * tile_k * num_stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * tile_m * tile_n > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")
    result_dtype = out_dtype or dtype
    m_tiles = m // tile_m
    n_tiles = n // tile_n
    k_tiles = k // tile_k
    out_tiles = m_tiles * n_tiles
    window = min(4, m_tiles)
    # Reserve just the last (possibly partial) window. A wider tail would
    # reverse the column order partway through a window and skip outputs.
    main_row = (m_tiles - 1) // window
    tail_window = m_tiles - main_row * window
    unit_flag_2 = 2
    unit_flag_3 = 3

    # Serpentine N order per M-row window, so neighbouring cores share weight tiles.
    @T.macro
    def swizzle(tile_idx):
        m_tile = T.alloc_var("int32")
        n_tile = T.alloc_var("int32")
        row_idx = tile_idx // n_tiles // window
        if row_idx < main_row:
            m_tile = row_idx * window + tile_idx % window
            n_tile = tile_idx // window % n_tiles
        else:
            tail_idx = tile_idx - main_row * window * n_tiles
            m_tile = main_row * window + tail_idx % tail_window
            n_tile = tail_idx // tail_window % n_tiles
        if row_idx % 2 != 0:
            n_tile = n_tiles - 1 - n_tile
        return (m_tile, n_tile)

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        D: T.Tensor((m, n), result_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(num_blocks) as bx:
            acc = T.alloc_l0c((tile_m, tile_n), "float32")
            a_l1 = T.alloc_l1((tile_m, tile_k), dtype)
            b_l1 = T.alloc_l1((tile_n, tile_k), dtype)
            T.annotate_buffer_versions({a_l1: num_stages, b_l1: num_stages})
            # Persistent tiles in swizzled order; both operands come from L1.
            for tile_idx in T.Persistent([out_tiles], num_blocks, bx):
                m_tile, n_tile = swizzle(tile_idx)
                for kt in T.Pipelined(k_tiles, num_stages=num_stages):
                    T.copy(
                        A[
                            m_tile * tile_m : (m_tile + 1) * tile_m,
                            kt * tile_k : (kt + 1) * tile_k,
                        ],
                        a_l1,
                    )
                    if notalloc:
                        T.copy(
                            B[
                                n_tile * tile_n : (n_tile + 1) * tile_n,
                                kt * tile_k : (kt + 1) * tile_k,
                            ],
                            b_l1,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    else:
                        T.copy(
                            B[
                                n_tile * tile_n : (n_tile + 1) * tile_n,
                                kt * tile_k : (kt + 1) * tile_k,
                            ],
                            b_l1,
                        )
                    T.gemm(
                        a_l1,
                        b_l1,
                        acc,
                        transpose_B=True,
                        clear_accum=kt == 0,
                        unit_flag_ctrl=T.Select(kt == k_tiles - 1, unit_flag_3, unit_flag_2),
                    )
                T.copy(acc, D[m_tile * tile_m, n_tile * tile_n], unit_flag_ctrl=unit_flag_3)

    return main


def compile_kernel(m: int, n: int, k: int, trans_b: bool, dtype: str):
    """Compile the schedule configured for ``(m, n, k)``, its layout and dtype."""
    return tilelang.compile(
        build(m, n, k, trans_b=trans_b, dtype=dtype, **_CONFIGS[m, n, k]),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


def compile_short_down():
    """Spread consecutive weights over the 32 cores for M=64."""
    return compile_vector_nt(64, 7168, 2048, 224, 5, 4, 2, 13, "NORMAL_LV")


def compile_short_up(m: int):
    """Use a deeper NZ pipeline on the two small up projections."""
    assert m in (16, 32)
    return compile_vector_nt(m, 4096, 7168, 128, 6, 4, 3, 1, "NORMAL_FV")


def compile_vector_nt(
    m: int,
    n: int,
    k: int,
    bn: int,
    stages: int,
    raw_slots: int,
    nz_slots: int,
    perm: int,
    cache_a: str,
    *,
    split_k: int = 1,
):
    """Split each column tile evenly over the two vector cores of a Cube."""
    assert bn % 32 == n % bn == k % (split_k * 128) == 0 and perm % 2 == 1
    nt = n // bn
    assert nt * split_k == 32 and m % 16 == 0
    # A split writes its partials to a separate plane for FP32 reduction.
    shape = (m, n) if split_k == 1 else (split_k, m, n)
    dst = "bfloat16" if split_k == 1 else "float32"
    span = k // split_k
    bm, bk = m, 128
    vn = bn // 2
    dtype = "bfloat16"
    assert 4 * bm * bn <= 256 * 1024
    assert 2 * (bm + bn) * bk * stages <= 512 * 1024
    assert 2 * (raw_slots * vn + nz_slots * (vn + 1)) * bk <= 224 * 1024

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        D: T.Tensor(shape, dst),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((bm, bk), dtype)
            b = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            raw = T.alloc_shared((vn, bk), dtype)
            nz = T.alloc_shared((vn + 1, bk), dtype)
            T.annotate_layout({nz: make_ascend_compact_nz_layout(nz)})
            T.annotate_buffer_versions({a: stages, b: stages, acc: 1, raw: raw_slots, nz: nz_slots})
            task = core * perm % 32
            split = task // nt
            col = task % nt * bn
            start = col + sid * vn
            for z in T.Pipelined(span // bk, num_stages=stages):
                lo = split * span + z * bk
                T.copy(A[:, lo : lo + bk], a, l2_cache_ctrl=cache_a)
                T.copy(B[start : start + vn, lo : lo + bk], raw, l2_cache_ctrl="NOTALLOC_KEEP")
                with T.SimdVF():
                    mask = T.simd.pset(16, "PAT_ALL")
                    # Each vector covers one K tile. Skip the extra row of
                    # each 16-column plane when compacting NZ into L1.
                    for r in T.serial(vn):
                        T.simd.vsstb(
                            T.simd.vld(raw[r, 0], "NORM_B16"), nz[r, 0], (vn + 1) << 16, mask
                        )
                T.copy(nz[:vn, :], b[sid * vn : (sid + 1) * vn, :])
                T.gemm(
                    a,
                    b,
                    acc,
                    transpose_B=True,
                    clear_accum=z == 0,
                    unit_flag_ctrl=T.Select(z == span // bk - 1, 3, 2),
                )
            if split_k == 1:
                T.copy(acc, D[:, col : col + bn], unit_flag_ctrl=3, l2_cache_ctrl="NOTALLOC_CI")
            else:
                T.copy(acc, D[split, :, col : col + bn], unit_flag_ctrl=3)

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )
