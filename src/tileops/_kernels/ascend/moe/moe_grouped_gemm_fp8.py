"""Masked MoE grouped GEMM with FP8 block scales on Ascend 950.

Every expert owns one ``max_m``-row slab, and ``layout_metadata`` gives its valid
row count. ``a`` carries one float32 scale per row and 128 K columns, ``b`` one
per 128x128 block; the output is bfloat16 and shaped ``[E, max_m, N]``. Rows past an
expert's valid count have unspecified values.
"""

import functools
from typing import ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.moe.call_spec import MGroupedGEMMFP8Call, MGroupedGEMMFP8FwdInterface
from tileops.backend._registry import register_kernel_type

__all__ = ["AscendMoEGroupedGEMMFP8Kernel"]

# One fp32 scale per 128 K columns of A and per 128x128 block of B.
_SCALE_BLOCK = 128
# fp32 SIMD lanes in one vector register.
_VL = 64
# Scale blocks per K tile.
_K_GROUP = 4
# The persistent grid size.
_NUM_BLOCKS = 28
# The M tile choices, tallest first.
_TILE_M_CHOICES = (128, 64)
_NUM_STAGES = 2


def tile_m_for(max_m: int) -> Optional[int]:
    """The M tile this kernel uses for a slab of *max_m* rows, or ``None`` if none fits."""
    for tile_m in _TILE_M_CHOICES:
        if max_m >= tile_m and max_m % tile_m == 0:
            return tile_m
    return None


def make_grouped_gemm_fp8(num_groups: int, max_m: int, n: int, k: int, num_blocks: int):
    """Build the masked FP8 grouped GEMM over ``[E, max_m, ...]`` slabs."""
    # Short decode groups rarely fill a 64-row slab. Pair two 16-row
    # vector halves on the 32-core chip and advance over empty groups.
    short = (
        num_blocks == 32
        and max_m == 64
        and (
            (num_groups in (32, 48) and (n, k) in ((4096, 7168), (7168, 2048)))
            or (num_groups == 16 and (n, k) in ((3072, 4096), (4096, 1536)))
        )
    )
    tile_m = 32 if short else tile_m_for(max_m)
    if tile_m is None:
        raise ValueError(f"needs max_m divisible by one of {_TILE_M_CHOICES}, got {max_m}")
    tile_n = _SCALE_BLOCK
    if k % _SCALE_BLOCK or n % tile_n:
        raise ValueError(f"needs K and N multiples of {_SCALE_BLOCK}, got K={k}, N={n}")
    scale_k = k // _SCALE_BLOCK
    scale_n = n // _SCALE_BLOCK
    if scale_k % _K_GROUP:
        raise ValueError(f"needs (K / {_SCALE_BLOCK}) divisible by {_K_GROUP}, got K={k}")
    scale_k_pad = (scale_k + 7) // 8 * 8
    n_tiles = n // tile_n
    rows_per_aiv = tile_m // 2
    assert tile_n % _VL == 0

    @T.macro
    def consume(
        group,
        m_start,
        n_start,
        A,
        A_scale,
        B,
        B_scale,
        C,
        a_l1,
        b_l1,
        a_l0,
        b_l0,
        l0c,
        part_ub,
        acc_ub,
        sfa_ub,
        sfb_ub,
        out_ub,
        sizes,
        sid,
    ):
        T.assume(group >= 0 and group < num_groups)
        T.assume(m_start >= 0 and m_start + tile_m <= max_m)
        T.assume(n_start >= 0 and n_start + tile_n <= n)
        n_block = n_start // _SCALE_BLOCK
        T.dual_copy(
            A_scale[group, m_start : m_start + tile_m, 0:scale_k],
            sfa_ub[0:rows_per_aiv, 0:scale_k],
        )
        T.copy(B_scale[group, n_block, 0:scale_k], sfb_ub[0:scale_k])
        with T.SimdVF():
            T.fill(acc_ub, T.float32(0.0))
        for kg in T.Pipelined(scale_k // _K_GROUP, num_stages=_NUM_STAGES):
            T.copy(
                A[
                    group,
                    m_start : m_start + tile_m,
                    kg * _K_GROUP * _SCALE_BLOCK : (kg + 1) * _K_GROUP * _SCALE_BLOCK,
                ],
                a_l1,
            )
            T.copy(
                B[
                    group,
                    n_start : n_start + tile_n,
                    kg * _K_GROUP * _SCALE_BLOCK : (kg + 1) * _K_GROUP * _SCALE_BLOCK,
                ],
                b_l1,
            )
            for j in tuple(range(_K_GROUP)):
                kk = kg * _K_GROUP + j
                T.copy(a_l1[0:tile_m, j * _SCALE_BLOCK : (j + 1) * _SCALE_BLOCK], a_l0)
                T.copy(b_l1[0:tile_n, j * _SCALE_BLOCK : (j + 1) * _SCALE_BLOCK], b_l0)
                T.gemm(a_l0, b_l0, l0c[j % 2], transpose_B=True, clear_accum=True)
                T.dual_copy(l0c[j % 2], part_ub[j])
                with T.SimdVF():
                    fold_mask = S.pset(32, "PAT_ALL")
                    b_scale = S.vld(sfb_ub[kk], "BRC_B32")
                    for r in range(rows_per_aiv):
                        scale = S.vmul(S.vld(sfa_ub[r, kk], "BRC_B32"), b_scale, fold_mask)
                        for c in range(0, tile_n, _VL):
                            part = S.vld(part_ub[j][r, c], "NORM")
                            if short:
                                tmp = S.alloc_local(1, "float32")
                                tmp[0] = S.vld(acc_ub[r, c], "NORM")
                                S.vmula(tmp[0], part, scale, fold_mask)
                                S.vsts(acc_ub[r, c], tmp[0], fold_mask, "NORM_B32")
                            else:
                                prev = S.vld(acc_ub[r, c], "NORM")
                                S.vsts(
                                    acc_ub[r, c],
                                    S.vadd(prev, S.vmul(part, scale, fold_mask), fold_mask),
                                    fold_mask,
                                    "NORM_B32",
                                )
        with T.SimdVF():
            cast_mask = S.pset(32, "PAT_ALL")
            for r in range(rows_per_aiv):
                for c in range(0, tile_n, _VL):
                    S.vsts(
                        out_ub[r, c],
                        S.vcvt(S.vld(acc_ub[r, c], "NORM"), "bfloat16", cast_mask),
                        cast_mask,
                        "PK_B32",
                    )
        if short:
            first = m_start + sid * rows_per_aiv
            live = T.min(rows_per_aiv, T.min(max_m, T.max(0, sizes[group])) - first)
            if live > 0:
                T.copy(out_ub[:live, :], C[group, first : first + live, n_start : n_start + tile_n])
        else:
            T.dual_copy(out_ub, C[group, m_start : m_start + tile_m, n_start : n_start + tile_n])

    @T.prim_func
    def main(
        A: T.Tensor((num_groups, max_m, k), "float8_e4m3fn"),
        A_scale: T.Tensor((num_groups, max_m, scale_k), "float32"),
        B: T.Tensor((num_groups, n, k), "float8_e4m3fn"),
        B_scale: T.Tensor((num_groups, scale_n, scale_k), "float32"),
        sizes: T.Tensor((num_groups,), "int32"),
        C: T.Tensor((num_groups, max_m, n), "bfloat16"),
    ):
        with T.MixedKernel(num_blocks, sids=2) as (block_idx, _sub_id):
            a_l1 = T.alloc_l1((tile_m, _K_GROUP * _SCALE_BLOCK), "float8_e4m3fn")
            b_l1 = T.alloc_l1((tile_n, _K_GROUP * _SCALE_BLOCK), "float8_e4m3fn")
            a_l0 = T.alloc_l0a((tile_m, _SCALE_BLOCK), "float8_e4m3fn")
            b_l0 = T.alloc_l0b((tile_n, _SCALE_BLOCK), "float8_e4m3fn")
            l0c = [T.alloc_l0c((tile_m, tile_n), "float32") for _ in range(2)]
            part_ub = [T.alloc_shared((rows_per_aiv, tile_n), "float32") for _ in range(_K_GROUP)]
            acc_ub = T.alloc_shared((rows_per_aiv, tile_n), "float32")
            sfa_ub = T.alloc_shared((rows_per_aiv, scale_k_pad), "float32")
            sfb_ub = T.alloc_shared((scale_k_pad,), "float32")
            out_ub = T.alloc_shared((rows_per_aiv, tile_n), "bfloat16")
            versions = {
                a_l1: _NUM_STAGES,
                b_l1: _NUM_STAGES,
                acc_ub: 1,
                sfa_ub: 1,
                sfb_ub: 1,
                out_ub: 1,
            }
            for buf in part_ub:
                versions[buf] = 1
            for buf in l0c:
                versions[buf] = 1
            T.annotate_buffer_versions(versions)

            # A valid row count is clamped to [0, max_m], so an expert's tiles stay inside
            # its slab and empty ones are skipped.
            if num_blocks in (32, 36):
                # Each core walks the experts once. A job offset may span
                # several groups of zero or few rows, without rescanning sizes.
                tile = T.alloc_var("int32", init=block_idx)
                for group in T.serial(num_groups):
                    jobs = T.ceildiv(T.max(T.min(sizes[group], max_m), 0), tile_m) * n_tiles
                    while tile < jobs:
                        rem = tile
                        m_start = rem // n_tiles * tile_m
                        n_start = rem % n_tiles * tile_n
                        consume(
                            group,
                            m_start,
                            n_start,
                            A,
                            A_scale,
                            B,
                            B_scale,
                            C,
                            a_l1,
                            b_l1,
                            a_l0,
                            b_l0,
                            l0c,
                            part_ub,
                            acc_ub,
                            sfa_ub,
                            sfb_ub,
                            out_ub,
                            sizes,
                            _sub_id,
                        )
                        tile = tile + num_blocks
                    tile = tile - jobs
            else:
                total = T.alloc_var("int32", init=0)
                tile = T.alloc_var("int32", init=block_idx)
                group = T.alloc_var("int32")
                rem = T.alloc_var("int32")
                found = T.alloc_var("int32")
                m_tile = T.alloc_var("int32")
                n_tile = T.alloc_var("int32")
                m_start = T.alloc_var("int32")
                n_start = T.alloc_var("int32")
                for g in range(num_groups):
                    total = total + T.ceildiv(T.max(T.min(sizes[g], max_m), 0), tile_m)
                total = total * n_tiles
                while tile < total:
                    group = 0
                    rem = tile
                    found = 0
                    for g in range(num_groups):
                        if found == 0:
                            if rem >= T.ceildiv(T.max(T.min(sizes[g], max_m), 0), tile_m) * n_tiles:
                                rem = (
                                    rem
                                    - T.ceildiv(T.max(T.min(sizes[g], max_m), 0), tile_m) * n_tiles
                                )
                                group = group + 1
                            else:
                                found = 1
                    m_tile = rem // n_tiles
                    n_tile = rem % n_tiles
                    m_start = m_tile * tile_m
                    n_start = n_tile * tile_n
                    consume(
                        group,
                        m_start,
                        n_start,
                        A,
                        A_scale,
                        B,
                        B_scale,
                        C,
                        a_l1,
                        b_l1,
                        a_l0,
                        b_l0,
                        l0c,
                        part_ub,
                        acc_ub,
                        sfa_ub,
                        sfb_ub,
                        out_ub,
                        sizes,
                        _sub_id,
                    )
                    tile = tile + num_blocks

    return main


def _expert_schedule(groups: int, m: int, n: int, k: int, cores: int) -> tuple[int, int] | None:
    """Return the row tile and L1 stages for the measured two-column-block layouts."""
    wide = (n, k) in ((4096, 7168), (7168, 2048))
    narrow = (n, k) in ((3072, 4096), (4096, 1536))
    if cores == 32 and m == 128 and groups == 8 and wide:
        return (64, 4) if k == 7168 else (128, 3)
    if not ((groups in (32, 48) and wide) or (groups == 16 and narrow)):
        return None
    if cores == 32 and m == 64:
        return 16, 3
    if m == 256 and cores in (32, 36):
        if groups == 16:
            return 32, 4 if cores == 32 else 3
        return 16, 3
    return None


def _n_split_product(groups: int, m: int, n: int, k: int, bm: int, cores: int, stages: int):
    """Process two adjacent 128-column scale blocks with a shared activation tile.

    AIVs own separate column blocks. Reads stay within the padded expert slab
    while the vector loop updates only the live rows of the accumulator.
    """
    q = "float8_e4m3fn"
    bn, bk = 256, 128
    # A full 128-row expert needs two 64-row tiles. Pair the two
    # consumers of each weight block and request L2 retention.
    pair_rows = (groups, m, n, k, cores, bm) == (8, 128, 4096, 7168, 32, 64)
    nt = n // bn
    kt = k // bk
    pitch = (kt + 7) // 8 * 8
    paired = cores == 32
    tile_k = 2 * bk if paired else bk
    if paired:
        # Separate the two adjacent scale groups all the way through the
        # accumulator drain. Only the L1 transfers span both groups.
        assert k % tile_k == 0 and (bm + bn) * tile_k * stages <= 512 * 1024
        assert bm * 128 * 14 + (bm + 1) * pitch * 4 <= 240 * 1024
    if m % bm or n % bn or k % bk or bm not in (16, 32, 64, 128):
        raise ValueError("incomplete FP8 expert tile")

    @T.macro
    def accumulate(v, acc, sa, sb, z, live):
        with T.SimdVF():
            mask = S.pset(32)
            f = S.vld(sb[z], "BRC_B32")
            for r in T.serial(live):
                s = S.vmul(f, S.vld(sa[r, z], "BRC_B32"), mask)
                x = S.vmul(S.vld(v[r, 0]), s, mask)
                y = S.vmul(S.vld(v[r, 64]), s, mask)
                if z == 0:
                    S.vsts(acc[r, 0], x, mask)
                    S.vsts(acc[r, 64], y, mask)
                else:
                    S.vsts(acc[r, 0], S.vadd(S.vld(acc[r, 0]), x, mask), mask)
                    S.vsts(acc[r, 64], S.vadd(S.vld(acc[r, 64]), y, mask), mask)

    @T.prim_func
    def main(
        A: T.Tensor((groups, m, k), q),
        SA: T.Tensor((groups, m, kt), "float32"),
        B: T.Tensor((groups, n, k), q),
        SB: T.Tensor((groups, n // 128, kt), "float32"),
        sizes: T.Tensor((groups,), "int32"),
        D: T.Tensor((groups, m, n), "bfloat16"),
    ):
        with T.MixedKernel(cores, sids=2) as (bx, sid):
            a = T.alloc_l1((bm, tile_k), q)
            b = T.alloc_l1((bn, tile_k), q)
            if paired:
                ax = [T.alloc_l0a((bm, bk), q) for _ in range(2)]
                bx0 = [T.alloc_l0b((bn, bk), q) for _ in range(2)]
                parts = [T.alloc_l0c((bm, bn), "float32") for _ in range(2)]
                values = [T.alloc_shared((bm, 128), "float32") for _ in range(2)]
            else:
                part = T.alloc_l0c((bm, bn), "float32")
                v = T.alloc_shared((bm, 128), "float32")
            acc = T.alloc_shared((bm, 128), "float32")
            out = T.alloc_shared((bm, 128), "bfloat16")
            sa = T.alloc_shared((bm, pitch), "float32")
            sb = T.alloc_shared((pitch,), "float32")
            if paired:
                versions = {a: stages, b: stages, acc: 1, sa: 1, sb: 1, out: 1}
                for u in (0, 1):
                    versions[ax[u]] = 1
                    versions[bx0[u]] = 1
                    versions[parts[u]] = 1
                    versions[values[u]] = 1
                T.annotate_buffer_versions(versions)
            else:
                T.annotate_buffer_versions({a: stages, b: stages})
            t = T.alloc_var("int32", init=bx % 2 * 16 + bx // 2 if pair_rows else bx)
            for g in T.serial(groups):
                count = T.min(m, T.max(0, sizes[g]))
                jobs = T.ceildiv(count, bm) * nt
                while t < jobs:
                    i = t // nt * bm
                    j = t % nt * bn
                    live = T.min(bm, count - i)
                    col = j + sid * 128
                    T.assume(live >= 1 and live <= bm)
                    T.assume(i >= 0 and i + bm <= m)
                    T.assume(j >= 0 and j + bn <= n)
                    T.copy(SB[g, t % nt * 2 + sid, :], sb[:kt])
                    T.copy(SA[g, i : i + bm, :], sa[:, :kt])
                    if paired:
                        for group in T.Pipelined(kt // 2, num_stages=stages):
                            lo = group * tile_k
                            T.copy(A[g, i : i + bm, lo : lo + tile_k], a)
                            T.copy(
                                B[g, j : j + bn, lo : lo + tile_k],
                                b,
                                l2_cache_ctrl="NORMAL_LV" if pair_rows else "NOTALLOC_KEEP",
                            )
                            for u in (0, 1):
                                z = group * 2 + u
                                T.copy(a[:, u * bk : (u + 1) * bk], ax[u])
                                T.copy(b[:, u * bk : (u + 1) * bk], bx0[u])
                                T.gemm(ax[u], bx0[u], parts[u], transpose_B=True, clear_accum=True)
                                T.dual_copy(parts[u], values[u])
                                accumulate(values[u], acc, sa, sb, z, live)
                    else:
                        # Pipeline input transfer, FP8 product and the FP32 scale/reduction.
                        for z in T.Pipelined(
                            kt, num_stages=stages, annotations={"enable_offset": True}
                        ):
                            lo = z * bk
                            with T.Stage(0), T.Task():
                                T.copy(A[g, i : i + bm, lo : lo + bk], a)
                                T.copy(B[g, j : j + bn, lo : lo + bk], b)
                            with T.Stage(1), T.Task():
                                T.gemm(a, b, part, transpose_B=True, clear_accum=True)
                            with T.Stage(2):
                                T.dual_copy(part, v)
                                accumulate(v, acc, sa, sb, z, live)
                    with T.SimdVF():
                        mask = S.pset(32)
                        for r in T.serial(live):
                            S.vsts(out[r, 0], S.vcvt(S.vld(acc[r, 0]), "bfloat16"), mask, "PK_B32")
                            S.vsts(
                                out[r, 64], S.vcvt(S.vld(acc[r, 64]), "bfloat16"), mask, "PK_B32"
                            )
                    T.copy(out[:live, :], D[g, i : i + live, col : col + 128])
                    t = t + cores
                t = t - jobs

    return main


@functools.lru_cache(maxsize=None)
def _compile(num_groups: int, max_m: int, n: int, k: int, num_blocks: int):
    schedule = _expert_schedule(num_groups, max_m, n, k, num_blocks)
    if schedule is not None:
        height, stages = schedule
        return tilelang.compile(
            _n_split_product(num_groups, max_m, n, k, height, num_blocks, stages),
            target="ascend",
            out_idx=[],
            pass_configs={"tl.enable_fast_math": False},
        )
    return tilelang.compile(
        make_grouped_gemm_fp8(num_groups, max_m, n, k, num_blocks),
        target="ascend",
        out_idx=[],
    )


class AscendMoEGroupedGEMMFP8Kernel(Kernel, MGroupedGEMMFP8FwdInterface):
    """Block-scaled FP8 grouped GEMM over masked ``[E, max_m, ...]`` slabs."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: MGroupedGEMMFP8Call) -> str | None:
        if call.kind == "contiguous":
            if call.ab_dtype != torch.float8_e4m3fn or call.max_m is not None:
                return "contiguous experts need E4M3 input rows without a masked slab size"
            if len(call.a_scale_shape) != 2 or call.a_scale_shape[1] != call.k // 128:
                return "expected one activation scale per row and 128 input columns"
            if tuple(call.b_scale_shape) != (call.num_groups, call.n // 128, call.k // 128):
                return "expected one weight scale per 128 by 128 block"
            if call.k % 128 or call.n % 256:
                return "requires whole 128-column scale blocks and paired output panels"
            return super().refusal(call)
        if call.kind != "masked":
            return f"serves only the masked layout, got {call.kind}"
        if call.ab_dtype is not torch.float8_e4m3fn:
            return f"serves float8_e4m3fn operands, got {call.ab_dtype}"
        if call.max_m is None or tile_m_for(call.max_m) is None:
            return f"needs max_m divisible by one of {_TILE_M_CHOICES}, got {call.max_m}"
        if call.k % _SCALE_BLOCK or call.n % _SCALE_BLOCK:
            return f"needs K and N multiples of {_SCALE_BLOCK}, got K={call.k}, N={call.n}"
        if (call.k // _SCALE_BLOCK) % _K_GROUP:
            return f"needs (K / {_SCALE_BLOCK}) divisible by {_K_GROUP}, got K={call.k}"
        scale_k = call.k // _SCALE_BLOCK
        a_scale = (call.num_groups, call.max_m, scale_k)
        b_scale = (call.num_groups, call.n // _SCALE_BLOCK, scale_k)
        if tuple(call.a_scale_shape) != a_scale or tuple(call.b_scale_shape) != b_scale:
            return (
                f"reads a_scale {a_scale} and b_scale {b_scale}, got "
                f"{tuple(call.a_scale_shape)} and {tuple(call.b_scale_shape)}"
            )
        return super().refusal(call)

    def __init__(self, call: MGroupedGEMMFP8Call) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        if call.kind == "contiguous":
            return
        props = torch.npu.get_device_properties(call.device.index if call.device else None)
        blocks = (
            props.cube_core_num
            if (props.cube_core_num, props.vector_core_num) in {(32, 64), (36, 72)}
            else _NUM_BLOCKS
        )
        self._kernel = _compile(call.num_groups, call.max_m, call.n, call.k, blocks)

    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        c = self.call
        self._require_devices(
            a=a,
            a_scale=a_scale,
            b=b,
            b_scale=b_scale,
            layout_metadata=layout_metadata,
            out=out,
        )
        if c.kind == "contiguous":
            from tileops._kernels.ascend.moe.fp8_projections import grouped

            result = grouped(a, a_scale, b, b_scale, layout_metadata, c)
            return result if out is None else out.copy_(result)
        rows = (c.num_groups, c.max_m)
        if a.shape != (*rows, c.k) or a.dtype != c.ab_dtype:
            raise ValueError("a does not match the grouped GEMM specialization")
        if a_scale.shape != (*rows, c.k // _SCALE_BLOCK) or a_scale.dtype is not torch.float32:
            raise ValueError("a_scale must be one float32 scale per row and 128 columns of a")
        if b.shape != (c.num_groups, c.n, c.k) or b.dtype != c.ab_dtype:
            raise ValueError("b does not match the grouped GEMM specialization")
        if b_scale.shape != (c.num_groups, c.n // _SCALE_BLOCK, c.k // _SCALE_BLOCK):
            raise ValueError("b_scale must be one float32 scale per 128x128 block of b")
        if layout_metadata.shape != (c.num_groups,) or layout_metadata.dtype is not torch.int32:
            raise ValueError("layout_metadata must be one int32 valid-row count per slab")
        if out is None:
            out = torch.empty((*rows, c.n), dtype=torch.bfloat16, device=a.device)
        elif out.shape != (*rows, c.n) or out.dtype is not torch.bfloat16:
            raise ValueError("out must be bfloat16 and shaped like the return value")
        self._kernel(a, a_scale, b, b_scale, layout_metadata, out)
        return out


register_kernel_type("MoEGroupedGEMMFP8FwdOp", "ascend", AscendMoEGroupedGEMMFP8Kernel)
