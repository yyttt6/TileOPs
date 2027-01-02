"""Ascend 950 implementations for BmmFwdOp."""

import functools
from typing import Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.carver.arch.driver import get_num_cube_cores

import tileops.backend._registry
from tileops._kernels.gemm import BMMCall, BMMFwdInterface
from tileops._kernels.kernel_base import Entry, Kernel

_BLOCK_M = 128
_BLOCK_N = 128
_BLOCK_K = 128
_NUM_STAGES = 2


def _dtype_str(dtype: torch.dtype) -> str:
    return str(dtype).split(".")[-1]


@functools.lru_cache(maxsize=8)
def _calibrated_num_cube_cores(device_index: int, fallback: int = 36) -> int:
    """The Cube core count of ``device_index``, queried live (not hardcoded).

    The device is part of the key: a heterogeneous host can report a different count per
    card, and caching one card's answer for another would size the grid from the wrong
    board. A failed query falls back rather than refusing the call, so the diagnostic is
    lost; the fallback is the smallest 950 board these schedules were tuned on.
    """
    try:
        queried = get_num_cube_cores(device_id=device_index)
    except Exception:
        queried = None
    return int(queried) if queried else fallback


@functools.lru_cache(maxsize=64)
def _make_bmm_kernel(batch: int, m: int, n: int, k: int, dtype: str, device_index: int):
    """Build (and cache) the persistent batched-GEMM kernel for one ``(batch, m, n, k,
    dtype)`` combination."""
    block_m, block_n, block_k = (_BLOCK_M, _BLOCK_N, _BLOCK_K)
    if (batch, m, n, k, dtype) == (64, 1, 512, 256, "bfloat16"):
        # One token per matrix on the decode route.
        block_m = 16
    m_tiles = -(-m // block_m)
    n_tiles = -(-n // block_n)
    num_k_blocks = -(-k // block_k)
    total_tiles = batch * m_tiles * n_tiles
    num_blocks = min(_calibrated_num_cube_cores(device_index), total_tiles)

    @T.prim_func
    def main(
        A: T.Tensor((batch, m, k), dtype),
        B: T.Tensor((batch, k, n), dtype),
        D: T.Tensor((batch, m, n), dtype),
    ):
        with T.Kernel(num_blocks) as bx:
            sched = T.AscendBatchedTileScheduler(
                block_m=block_m,
                block_n=block_n,
                num_cores=num_blocks,
                shape_m=m,
                shape_n=n,
                num_groups=batch,
            )
            a_l1 = T.alloc_l1((block_m, block_k), dtype)
            b_l1 = T.alloc_l1((block_n, block_k), dtype)
            a_l0 = T.alloc_l0a((block_m, block_k), dtype)
            b_l0 = T.alloc_l0b((block_n, block_k), dtype)
            res = T.alloc_l0c((block_m, block_n), "float32")
            T.annotate_buffer_versions(
                {a_l1: _NUM_STAGES, b_l1: _NUM_STAGES, a_l0: _NUM_STAGES, b_l0: _NUM_STAGES}
            )
            sched.init(bx)
            while sched.valid():
                batch_idx = sched.batch()
                m_idx, n_idx, actual_m, actual_n = sched.tile()
                for k_block_idx in T.Pipelined(num_k_blocks, num_stages=_NUM_STAGES):
                    k_idx = k_block_idx * block_k
                    actual_k = T.min(k - k_idx, block_k)
                    T.copy(
                        A[batch_idx, m_idx : m_idx + actual_m, k_idx : k_idx + actual_k],
                        a_l1[0:actual_m, 0:actual_k],
                    )
                    T.copy(
                        B[batch_idx, k_idx : k_idx + actual_k, n_idx : n_idx + actual_n],
                        b_l1[0:actual_n, 0:actual_k],
                        transpose=True,
                    )
                    T.copy(a_l1[0:actual_m, 0:actual_k], a_l0[0:actual_m, 0:actual_k])
                    T.copy(b_l1[0:actual_n, 0:actual_k], b_l0[0:actual_n, 0:actual_k])
                    T.gemm(
                        a_l0[0:actual_m, 0:actual_k],
                        b_l0[0:actual_n, 0:actual_k],
                        res[0:actual_m, 0:actual_n],
                        transpose_B=True,
                        clear_accum=k_block_idx == 0,
                    )
                T.copy(
                    res[0:actual_m, 0:actual_n],
                    D[batch_idx, m_idx : m_idx + actual_m, n_idx : n_idx + actual_n],
                )
                sched.next_block()

    return tilelang.compile(main, target="ascend", out_idx=-1)


_L1_BLOCK_K = (128, 256)
_L1_NUM_STAGES = (1, 2, 3)
_MAX_CUBE_BLOCKS = 36


@functools.lru_cache(maxsize=64)
def _make_bmm_aligned_l1_kernel(
    batch: int,
    m: int,
    n: int,
    k: int,
    dtype: str,
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    num_blocks: int,
):
    """Build (and cache) one aligned L1-direct GEMM candidate."""
    if block_m not in (128, 256) or block_n not in (128, 256):
        raise ValueError(f"block_m/block_n must be 128 or 256, got {block_m}/{block_n}")
    if m % block_m or n % block_n or k % _BLOCK_K:
        raise ValueError(
            f"aligned L1 builder requires M, N and K divisible by {_BLOCK_K}, got M={m}, N={n}, K={k}"
        )
    if block_k not in _L1_BLOCK_K:
        raise ValueError(f"block_k must be one of {_L1_BLOCK_K}, got {block_k}")
    if k % block_k:
        raise ValueError(f"block_k={block_k} must divide K={k}")
    if num_stages not in _L1_NUM_STAGES:
        raise ValueError(f"num_stages must be one of {_L1_NUM_STAGES}, got {num_stages}")
    if not 1 <= num_blocks <= _MAX_CUBE_BLOCKS:
        raise ValueError(f"num_blocks must be in [1, {_MAX_CUBE_BLOCKS}], got {num_blocks}")
    m_tiles = m // block_m
    n_tiles = n // block_n
    num_k_blocks = k // block_k
    total_tiles = batch * m_tiles * n_tiles
    grid = min(num_blocks, total_tiles)
    if grid < 1:
        raise ValueError("aligned L1 builder has an empty output tile grid")

    @T.prim_func
    def main(
        A: T.Tensor((batch, m, k), dtype),
        B: T.Tensor((batch, k, n), dtype),
        D: T.Tensor((batch, m, n), dtype),
    ):
        with T.Kernel(grid) as bx:
            sched = T.AscendBatchedTileScheduler(
                block_m=block_m,
                block_n=block_n,
                num_cores=grid,
                shape_m=m,
                shape_n=n,
                num_groups=batch,
            )
            a_l1 = T.alloc_l1((block_m, block_k), dtype)
            b_l1 = T.alloc_l1((block_n, block_k), dtype)
            res = T.alloc_l0c((block_m, block_n), "float32")
            T.annotate_buffer_versions({a_l1: num_stages, b_l1: num_stages})
            sched.init(bx)
            while sched.valid():
                batch_idx = sched.batch()
                m_idx, n_idx, actual_m, actual_n = sched.tile()
                for k_block_idx in T.Pipelined(num_k_blocks, num_stages=num_stages):
                    k_idx = k_block_idx * block_k
                    T.copy(
                        A[batch_idx, m_idx : m_idx + actual_m, k_idx : k_idx + block_k],
                        a_l1[0:actual_m, 0:block_k],
                    )
                    T.copy(
                        B[batch_idx, k_idx : k_idx + block_k, n_idx : n_idx + actual_n],
                        b_l1[0:actual_n, 0:block_k],
                        transpose=True,
                    )
                    T.gemm(a_l1, b_l1, res, transpose_B=True, clear_accum=k_block_idx == 0)
                T.copy(
                    res[0:actual_m, 0:actual_n],
                    D[batch_idx, m_idx : m_idx + actual_m, n_idx : n_idx + actual_n],
                )
                sched.next_block()

    return tilelang.compile(main, target="ascend", out_idx=-1)


@functools.lru_cache(maxsize=1)
def _make_bmm_small_fp16_kernel():
    """Split each 128-square batch item into four independent Cube tiles."""

    @T.prim_func
    def main(
        A: T.Tensor((8, 128, 128), "float16"),
        B: T.Tensor((8, 128, 128), "float16"),
        D: T.Tensor((8, 128, 128), "float16"),
    ):
        with T.Kernel(32) as bx:
            a = T.alloc_l1((64, 128), "float16")
            b = T.alloc_l1((64, 128), "float16")
            acc = T.alloc_l0c((64, 64), "float32")
            batch = bx // 4
            mi = (bx % 4) // 2 * 64
            ni = bx % 2 * 64
            T.copy(A[batch, mi : mi + 64, 0:128], a)
            T.copy(B[batch, 0:128, ni : ni + 64], b, transpose=True)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, D[batch, mi : mi + 64, ni : ni + 64])

    return tilelang.compile(main, target="ascend", out_idx=-1)


@functools.lru_cache(maxsize=2)
def _make_bmm_square512_kernel(dtype: str):
    """Two full output tiles per core, with 64-wide K and double-buffered L0 operands."""
    block_m, block_n, block_k = 256, 256, 64
    stages = 3

    @T.prim_func
    def main_square512(
        A: T.Tensor((16, 512, 512), dtype),
        B: T.Tensor((16, 512, 512), dtype),
        C: T.Tensor((16, 512, 512), dtype),
    ):
        with T.Kernel(32) as bx:
            al = T.alloc_l1((block_m, block_k), dtype)
            bl = T.alloc_l1((block_n, block_k), dtype)
            a = T.alloc_l0a((block_m, block_k), dtype)
            b = T.alloc_l0b((block_n, block_k), dtype)
            c = T.alloc_l0c((block_m, block_n), "float32")
            T.annotate_buffer_versions({al: stages, bl: stages, a: 2, b: 2})
            for job in T.serial(2):
                block = job * 32 + bx
                batch = block // 4
                mi = (block // 2) % 2 * block_m
                ni = block % 2 * block_n
                for step in T.Pipelined(512 // block_k, num_stages=stages):
                    begin = step * block_k
                    T.copy(A[batch, mi : mi + block_m, begin : begin + block_k], al)
                    T.copy(B[batch, begin : begin + block_k, ni : ni + block_n], bl, transpose=True)
                    T.copy(al, a)
                    T.copy(bl, b)
                    T.gemm(a, b, c, transpose_B=True, clear_accum=step == 0)
                T.copy(c, C[batch, mi : mi + block_m, ni : ni + block_n])

    return tilelang.compile(main_square512, target="ascend", out_idx=-1)


@functools.lru_cache(maxsize=2)
def _make_bmm_mha_decode_qk_kernel(dtype: str):
    """Keep A resident in L1 per batch item and pipeline all 8 N-tiles of B."""

    @T.prim_func
    def main_mha_decode_qk(
        A: T.Tensor((64, 128, 128), dtype),
        B: T.Tensor((64, 128, 2048), dtype),
        D: T.Tensor((64, 128, 2048), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(32) as bx:
            a_l1 = T.alloc_l1((128, 128), dtype)
            b_l1 = T.alloc_l1((256, 128), dtype)
            res = T.alloc_l0c((128, 256), "float32")
            T.annotate_buffer_versions({a_l1: 2, b_l1: 2})
            for job in T.serial(2):
                batch = job * 32 + bx
                T.copy(A[batch, 0:128, 0:128], a_l1)
                for step in T.Pipelined(8, num_stages=2):
                    ni = step * 256
                    T.copy(
                        B[batch, 0:128, ni : ni + 256],
                        b_l1,
                        transpose=True,
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    T.gemm(a_l1, b_l1, res, transpose_B=True, clear_accum=True)
                    T.copy(res, D[batch, 0:128, ni : ni + 256])

    return tilelang.compile(main_mha_decode_qk, target="ascend", out_idx=-1)


_SQUARE_32 = {(8, 1024), (16, 512), (32, 256)}


@functools.lru_cache(maxsize=6)
def _make_square_panels(batch: int, size: int, dtype: str):
    """Compute two 128-column panels with one activation tile per K step."""
    cores, bm, bn, bk = 32, 256, 128, 128
    steps = size // bk
    stages = min(4, steps)
    axis = size // bm
    batches_per_wave = cores // (axis * axis)
    waves = batch // batches_per_wave
    assert (batch, size) in _SQUARE_32 and batch % batches_per_wave == 0
    assert (bm + 2 * bn) * bk * 2 * stages <= 512 * 1024
    assert 2 * bm * bn * 4 == 256 * 1024

    @T.prim_func
    def main(
        A: T.Tensor((batch, size, size), dtype),
        B: T.Tensor((batch, size, size), dtype),
        D: T.Tensor((batch, size, size), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(cores) as core:
            a = T.alloc_l1((bm, bk), dtype)
            left = T.alloc_l1((bn, bk), dtype)
            right = T.alloc_l1((bn, bk), dtype)
            c = T.alloc_l0c((bm, bn), "float32")
            d = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({a: stages, left: stages, right: stages, c: 1, d: 1})
            # Continue across batch boundaries and clear each panel on
            # its first MAD. Every wave covers complete matrices.
            for q in T.Pipelined(
                waves * steps, num_stages=stages, annotations={"enable_offset": True}
            ):
                i = core % axis * bm
                j = core // axis % axis * (2 * bn)
                g = q // steps * batches_per_wave + core // (axis * axis)
                z = q % steps
                lo = z * bk
                with T.Stage(0), T.Task():
                    T.copy(A[g, i : i + bm, lo : lo + bk], a)
                    T.copy(B[g, lo : lo + bk, j : j + bn], left, transpose=True)
                    T.copy(B[g, lo : lo + bk, j + bn : j + 2 * bn], right, transpose=True)
                with T.Stage(1), T.Task():
                    flag = T.Select(z == steps - 1, 3, 2)
                    T.gemm(a, left, c, transpose_B=True, clear_accum=z == 0, unit_flag_ctrl=flag)
                    T.gemm(a, right, d, transpose_B=True, clear_accum=z == 0, unit_flag_ctrl=flag)
                with T.Stage(1), T.Task():
                    if z == steps - 1:
                        T.copy(c, D[g, i, j], unit_flag_ctrl=3)
                        T.copy(d, D[g, i, j + bn], unit_flag_ctrl=3)

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=12)
def _make_tiled_bmm_kernel(batch: int, m: int, n: int, k: int, dtype: str):
    """Pipeline complete tiles in four-row windows on the selected grid."""
    bm, bn, bk, stages, cores = _TILED_36[batch, m, n, k, dtype]
    mt, nt, kt = m // bm, n // bn, k // bk
    window = min(mt, 4)
    if not window or mt % window or m % bm or n % bn or k % bk:
        raise ValueError("large BMM requires complete tiles and row windows")

    @T.prim_func
    def main(
        A: T.Tensor((batch, m, k), dtype),
        B: T.Tensor((batch, k, n), dtype),
        D: T.Tensor((batch, m, n), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(cores) as bx:
            a = T.alloc_l1((bm, bk), dtype)
            b = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({a: stages, b: stages})
            for t in T.Persistent([batch * mt * nt], cores, bx):
                bi = t // (mt * nt)
                row = t // (nt * window) % (mt // window)
                mi = (row * window + t % window) * bm
                col = t // window % nt
                ni = T.Select(row % 2 == 0, col, nt - 1 - col) * bn
                for z in T.Pipelined(kt, num_stages=stages):
                    T.copy(A[bi, mi : mi + bm, z * bk : (z + 1) * bk], a)
                    T.copy(B[bi, z * bk : (z + 1) * bk, ni : ni + bn], b, transpose=True)
                    T.gemm(
                        a,
                        b,
                        acc,
                        transpose_B=True,
                        clear_accum=z == 0,
                        unit_flag_ctrl=T.Select(z == kt - 1, 3, 2),
                    )
                T.copy(acc, D[bi, mi, ni], unit_flag_ctrl=3)

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


# The grid is capped at 32 for smaller batches that divide into whole
# waves on 32 cores. Dimensions are M, N, K, L1 stages and launched cores.
_TILED_36 = {
    (4, 4096, 4096, 4096, "bfloat16"): (256, 256, 256, 2, 36),
    (8, 2048, 2048, 2048, "float16"): (256, 256, 256, 2, 36),
    (8, 2048, 2048, 2048, "bfloat16"): (256, 256, 256, 2, 36),
    (128, 512, 512, 2048, "bfloat16"): (256, 256, 256, 2, 36),
    (8, 128, 128, 128, "bfloat16"): (64, 64, 128, 1, 32),
    **{
        (b, d, d, d, dt): (h, 256, 128, 4, 32)
        for b, d, h in ((8, 1024, 256), (16, 512, 256), (32, 256, 128))
        for dt in ("float16", "bfloat16")
    },
}


_ALIGNED_L1_SELECTIONS = {
    (64, 128, 2048, 128, "float16"): (128, 256, 128, 2, 32),
    (64, 128, 2048, 128, "bfloat16"): (128, 256, 128, 2, 32),
    (128, 512, 512, 2048, "bfloat16"): (256, 256, 128, 2, 32),
    (8, 1024, 1024, 1024, "float16"): (256, 256, 128, 2, 32),
    (8, 1024, 1024, 1024, "bfloat16"): (256, 256, 128, 2, 32),
    (8, 2048, 2048, 2048, "float16"): (256, 256, 128, 2, 32),
    (8, 2048, 2048, 2048, "bfloat16"): (256, 256, 128, 2, 32),
    (4, 4096, 4096, 4096, "bfloat16"): (256, 256, 128, 2, 32),
}


class AscendBMMKernel(Kernel, BMMFwdInterface):
    """Batched dense GEMM on Ascend NPUs: ``d[i] = a[i] @ b[i]`` per batch item."""

    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: BMMCall) -> Optional[str]:
        return None if call.k % 16 == 0 else f"requires k a multiple of 16, got k={call.k}"

    @classmethod
    def entry_for(cls, call: BMMCall) -> Entry:
        device_index = call.device.index if call.device is not None else None
        return (
            call,
            lambda: cls(call.batch, call.m, call.n, call.k, call.dtype, device_index),
        )

    def __init__(
        self,
        batch: int,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        device_index: Optional[int] = None,
    ):
        super().__init__(device_index=device_index)
        self.batch = batch
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        if k == 0:
            # An empty contraction produces zeros; no accumulator is initialized.
            self._compiled_fn = None
            return
        dtype_name = _dtype_str(dtype)
        key = batch, m, n, k, dtype_name
        selection = _ALIGNED_L1_SELECTIONS.get(key)
        tiled = key in _TILED_36
        cubes = get_num_cube_cores(device_id=device_index or 0) if tiled else None
        if cubes == 32 and m == n == k and (batch, m) in _SQUARE_32:
            self._compiled_fn = _make_square_panels(batch, m, dtype_name)
        elif tiled and (cubes == 36 or (batch, m, n, k) == (8, 1024, 1024, 1024)):
            self._compiled_fn = _make_tiled_bmm_kernel(batch, m, n, k, dtype_name)
        elif (batch, m, n, k) == (64, 128, 2048, 128) and dtype_name in ("float16", "bfloat16"):
            self._compiled_fn = _make_bmm_mha_decode_qk_kernel(dtype_name)
        elif (batch, m, n, k) == (16, 512, 512, 512) and dtype_name in ("float16", "bfloat16"):
            self._compiled_fn = _make_bmm_square512_kernel(dtype_name)
        elif (batch, m, n, k, dtype_name) == (8, 128, 128, 128, "float16"):
            self._compiled_fn = _make_bmm_small_fp16_kernel()
        elif selection is None:
            self._compiled_fn = _make_bmm_kernel(batch, m, n, k, dtype_name, device_index or 0)
        else:
            block_m, block_n, block_k, num_stages, num_blocks = selection
            self._compiled_fn = _make_bmm_aligned_l1_kernel(
                batch, m, n, k, dtype_name, block_m, block_n, block_k, num_stages, num_blocks
            )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.k == 0:
            return torch.zeros((self.batch, self.m, self.n), dtype=a.dtype, device=a.device)
        return self._compiled_fn(a, b)


tileops.backend._registry.register_kernel_type("BMMFwdOp", "ascend", AscendBMMKernel)
