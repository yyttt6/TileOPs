"""Ascend 950 projections with a single pass over expert boundaries.

Adapted from tileops._kernels.ascend.moe.tight_bf16_projection. Cube loads
the activation tile once for both halves of a gated projection. The vector
cores receive both accumulators directly and write only live rows.
"""

import functools

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.layout import make_ascend_compact_nz_layout

# (rows, depth, gated) -> (tile M, tile K, pipeline stages). Expert sizes
# remain device data and may be zero or span several M tiles.
_CONFIGS = {
    (4096, 7168, False): (16, 128, 4),
    (32768, 7168, False): (128, 128, 3),
    (32768, 2048, False): (128, 128, 3),
    (4096, 7168, True): (16, 128, 3),
    (32768, 7168, True): (128, 128, 3),
}


def supports(rows, depth, gated, dtype):
    return (rows, depth, gated) in _CONFIGS and (
        dtype == "bfloat16" or (dtype == "float16" and (rows, depth, gated) == (4096, 7168, False))
    )


_MASKED_CUBE_COLUMNS = 32


@functools.lru_cache(maxsize=1)
def _masked_projection():
    """Load all live activations on Cube and share weight loading with both AIVs."""
    cube = _MASKED_CUBE_COLUMNS
    da, db = 3, 3
    assert (128 * da + 512 * db) * 128 * 2 <= 512 * 1024
    share = (512 - cube) // 2
    assert cube % 16 == 0 and share % 16 == 0 and (3 * share + 1) * 256 <= 232 * 1024
    assert 128 * 512 * 4 <= 256 * 1024

    @T.prim_func
    def main(
        A: T.Tensor((4096, 7168), "bfloat16"),
        B: T.Tensor((32, 4096, 7168), "bfloat16"),
        ends: T.Tensor((32,), "int32"),
        C: T.Tensor((4096, 4096), "bfloat16"),
    ):
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((128, 128), "bfloat16")
            b = T.alloc_l1((512, 128), "bfloat16")
            acc = T.alloc_l0c((128, 512), "float32")
            x = T.alloc_shared((share, 128), "bfloat16")
            y = T.alloc_shared((share + 1, 128), "bfloat16")
            T.annotate_layout({y: make_ascend_compact_nz_layout(y)})
            T.annotate_buffer_versions({a: da, b: db, x: 2, y: 1, acc: 1})
            for task in T.Persistent([256], 32, core):
                w = task // 32
                g = w * 4 + core // 8
                row = g * 128
                col = core % 8 * 512
                live = T.max(0, T.min(128, ends[g]))
                if live > 0:
                    T.assume(live > 0 and live <= 128)
                    # Each producer writes disjoint rows of the same L1 slot.
                    # Every weight tile is full even when only one output row is live.
                    first = col + cube + sid * share
                    for z in T.Pipelined(56, num_stages=da):
                        lo = z * 128
                        T.copy(A[row : row + live, lo : lo + 128], a[:live, :])
                        T.copy(
                            B[g, col : col + cube, lo : lo + 128],
                            b[:cube, :],
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                        T.copy(
                            B[g, first : first + share, lo : lo + 128],
                            x,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                        with T.SimdVF():
                            mask = T.simd.pset(16, "PAT_ALL")
                            for r in T.serial(share):
                                T.simd.vsstb(
                                    T.simd.vld(x[r, 0], "NORM_B16"),
                                    y[r, 0],
                                    (share + 1) << 16,
                                    mask,
                                )
                        T.copy(y[:share, :], b[cube + sid * share : cube + (sid + 1) * share, :])
                        T.gemm(a, b, acc, transpose_B=True, clear_accum=z == 0, unit_flag_ctrl=None)
                    # Explicit M/FIX events protect the whole accumulator
                    # across experts, including a clipped last row.
                    T.copy(acc, C[row : row + live, col : col + 512], unit_flag_ctrl=None)

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=10)
def _direct_projection(
    rows, cols, depth, bm, bk, stages, *, cores=36, masked=False, dtype="bfloat16"
):
    """Accumulate 512 columns in L0C and convert the live rows in Fixpipe."""
    if (
        masked
        and cores == 32
        and dtype == "bfloat16"
        and (rows, cols, depth, bm, bk, stages) == (4096, 4096, 7168, 128, 128, 3)
    ):
        return _masked_projection()
    bn = 512
    experts = 32 if masked else 256
    if masked:
        assert rows == experts * bm
    col_tiles = cols // bn
    assert (
        cols % bn == depth % bk == 0
        and bm * bn * 4 <= 262144
        and (bm * stages + bn * stages) * bk * 2 <= 524288
    )

    @T.macro
    def multiply(A, B, C, lhs, weight, acc, expert, row, col, live):
        T.assume(live > 0 and live <= bm)
        T.assume(row >= 0 and row + live <= rows)
        T.assume(col >= 0 and col + bn <= cols)
        for kt in T.Pipelined(depth // bk, num_stages=stages, annotations={"enable_offset": True}):
            k = kt * bk
            with T.Stage(0), T.Task():
                T.copy(A[row : row + live, k : k + bk], lhs[:live, :])
            with T.Stage(0), T.Task():
                T.copy(
                    B[expert, col : col + bn, k : k + bk],
                    weight,
                    l2_cache_ctrl="NOTALLOC_KEEP",
                )
            with T.Stage(1), T.Task():
                T.gemm(
                    lhs,
                    weight,
                    acc,
                    transpose_B=True,
                    clear_accum=kt == 0,
                )
        # Use the explicit M/FIX event pair even on short experts.
        # GEMM produced the full tile. Slice only the destination so
        # short experts retain the 128-row source stride in L0C.
        T.copy(
            acc,
            C[row : row + live, col : col + bn],
            l2_cache_ctrl=None,
        )

    @T.prim_func
    def main(
        A: T.Tensor((rows, depth), dtype),
        B: T.Tensor((experts, cols, depth), dtype),
        ends: T.Tensor((experts,), "int32"),
        C: T.Tensor((rows, cols), dtype),
    ):
        with T.Kernel(cores) as core:
            lhs = T.alloc_l1((bm, bk), dtype)
            weight = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({lhs: stages, weight: stages})
            if masked:
                # One 128-row slab per expert. Its live row count stays on
                # device, and the output past that count is untouched.
                for t in T.Persistent([experts * col_tiles], cores, core):
                    g = t // col_tiles
                    size = T.min(bm, T.max(0, ends[g]))
                    if size > 0:
                        multiply(A, B, C, lhs, weight, acc, g, g * bm, t % col_tiles * bn, size)
            else:
                tile = T.alloc_var("int32", init=core)
                begin = T.alloc_var("int32", init=0)
                for expert in T.serial(experts):
                    end = ends[expert]
                    jobs = T.ceildiv(end - begin, bm) * col_tiles
                    while tile < jobs:
                        row = begin + tile // col_tiles * bm
                        col = tile % col_tiles * bn
                        live = T.min(end - row, bm)
                        multiply(A, B, C, lhs, weight, acc, expert, row, col, live)
                        tile = tile + cores
                    tile = tile - jobs
                    begin = end

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


def _cube_weight_prefix(rows: int, k: int, gated: bool) -> int:
    # This split applies to the two bias-free 512-column projections
    # on 32 cores. Decode and prefill use different activation heights.
    return 32 if not gated and (rows, k) in ((32768, 7168), (4096, 2048)) else 0


@functools.lru_cache(maxsize=8)
def _vector_projection(dtype: str, k: int, dst: str, gated: bool = False, *, rows: int = 4096):
    """Stream a tight, bias-free 256-expert projection on the 32/64 device."""
    assert rows == 4096 or (rows == 32768 and not gated and dtype == dst == "bfloat16")
    m, bm, groups = rows, rows // 256, 256
    bk = 128
    resident = rows == 4096 and k == 2048 and not gated
    activation_k = k if resident else bk

    if gated or (rows == 32768 and k == 7168):
        assert dtype == dst == "bfloat16" and k == 7168
        n, bn, depth, dx, dy = 4096, 512, 3, 2, 1
    elif k == 7168:
        assert dst == dtype
        n, bn, depth, dx, dy = 4096, 256, 4, 4, 2
    else:
        assert k == 2048 and dtype == "bfloat16" and dst in ("bfloat16", "float32")
        n, bn, depth, dx, dy = 7168, 512, 3, (3 if resident else 2), 1
    activation_slots = 1 if resident else depth
    vn = bn // 2
    cube = _cube_weight_prefix(rows, k, gated)
    share = (bn - cube) // 2
    assert cube % 16 == share % 8 == 0 and cube + 2 * share == bn
    nt = n // bn
    width = vn // 2 if gated else vn
    out_cols = n // 2 if gated else n
    steps = k // bk
    assert dtype in ("bfloat16", "float16")
    assert bm * bn * 4 <= 262144
    assert (
        n % bn == k % bk == 0
        and (bm * activation_k * activation_slots + bn * bk * depth) * 2 <= 524288
    )
    epilogue = bm * (4 * vn + 2 * width) if gated else 0
    assert (dx * share + dy * (share + 1)) * bk * 2 + epilogue <= (244 if resident else 218) * 1024
    assert nt * width * 2 == out_cols and width % 64 == 0

    if resident:
        assert bm == 16 and steps == 16 and bn == 512
        assert max(bm, bn) * 32 * 2 * 2 <= 65536

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((groups, n, k), dtype),
        ends: T.Tensor((groups,), "int32"),
        C: T.Tensor((m, out_cols), dst),
    ):
        with T.MixedKernel(32, sids=2) as (core, sid):
            left = T.alloc_l1((bm, activation_k), dtype)
            weight = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            if gated:
                values = T.alloc_shared((bm, vn), "float32")
                output = T.alloc_shared((bm, width), dtype)
            raw = T.alloc_shared((share, bk), dtype)
            nz = T.alloc_shared((share + 1, bk), dtype)
            T.annotate_layout({nz: make_ascend_compact_nz_layout(nz)})
            versions = {left: activation_slots, weight: depth, raw: dx, nz: dy, acc: 1}
            if resident:
                a0 = T.alloc_l0a((bm, 32), dtype)
                b0 = T.alloc_l0b((bn, 32), dtype)
                versions[a0] = 2
                versions[b0] = 2
            if gated:
                versions[values] = 1
                versions[output] = 1
            T.annotate_buffer_versions(versions)
            tile = T.alloc_var("int32", init=core)
            begin = T.alloc_var("int32", init=0)
            for g in T.serial(groups):
                end = ends[g]
                jobs = T.ceildiv(end - begin, bm) * nt
                while tile < jobs:
                    row = begin + tile // nt * bm
                    col = tile % nt * (2 * width)
                    start = col + sid * width
                    first = col + cube + sid * share
                    live = T.min(end - row, bm)
                    T.assume(row >= 0 and row + live <= m and live > 0 and live <= bm)
                    T.assume(col >= 0 and col + 2 * width <= out_cols)
                    if resident:
                        # The full 16 x 2048 activation occupies 64 KiB,
                        # alongside three 128 KiB weight buffers in L1.
                        T.copy(A[row : row + live, :], left[:live, :])
                    for z in T.Pipelined(steps, num_stages=depth):
                        lo = z * bk
                        # The Cube reads the activation and any weight prefix.
                        # Each vector core then supplies its own disjoint NZ stripe.
                        if not resident:
                            T.copy(A[row : row + live, lo : lo + bk], left[:live, :])
                        if cube:
                            T.copy(
                                B[g, col : col + cube, lo : lo + bk],
                                weight[:cube, :],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                        if gated:
                            # Place gate and up side by side in each half.
                            # A single MAD tile then feeds both AIVs directly.
                            T.copy(
                                B[g, start : start + width, lo : lo + bk],
                                raw[:width, :],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            T.copy(
                                B[g, out_cols + start : out_cols + start + width, lo : lo + bk],
                                raw[width:, :],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                        else:
                            T.copy(
                                B[g, first : first + share, lo : lo + bk],
                                raw,
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                        with T.SimdVF():
                            mask = T.simd.pset(16, "PAT_ALL")
                            # One 256-byte vector spans an entire weight row.
                            # Each 16-element NZ plane has one extra row in UB.
                            for r in T.serial(share):
                                T.simd.vsstb(
                                    T.simd.vld(raw[r, 0], "NORM_B16"),
                                    nz[r, 0],
                                    (share + 1) << 16,
                                    mask,
                                )
                        T.copy(
                            nz[:share, :], weight[cube + sid * share : cube + (sid + 1) * share, :]
                        )
                        if resident:
                            # Load the K32 planes explicitly. A sliced L1 GEMM
                            # drops the activation's K offset on this backend.
                            for sub in T.serial(4):
                                T.copy(left[:, lo + sub * 32 : lo + (sub + 1) * 32], a0)
                                T.copy(weight[:, sub * 32 : (sub + 1) * 32], b0)
                                T.gemm(
                                    a0, b0, acc, transpose_B=True, clear_accum=z == 0 and sub == 0
                                )
                        else:
                            T.gemm(left, weight, acc, transpose_B=True, clear_accum=z == 0)
                    if gated:
                        T.dual_copy(acc, values)
                        with T.SimdVF():
                            mask = T.simd.pset(32)
                            one = T.simd.vdup(1.0, "float32", mask)
                            for v in T.serial(bm * width // 64):
                                i, j = v * 64 // width, v * 64 % width
                                x = T.simd.vld(values[i, j])
                                denom = T.simd.vadds(
                                    T.simd.vexp(T.simd.vneg(x, mask), mask), 1.0, mask
                                )
                                act = T.simd.vmul(x, T.simd.vdiv(one, denom, mask), mask)
                                y = T.simd.vmul(act, T.simd.vld(values[i, j + width]), mask)
                                T.simd.vsts(
                                    output[i, j], T.simd.vcvt(y, dtype), mask, dist="PK_B32"
                                )
                        T.copy(output[:live, :], C[row : row + live, start : start + width])
                    else:
                        T.copy(
                            acc, C[row : row + live, col : col + bn], l2_cache_ctrl="NOTALLOC_CI"
                        )
                    tile = tile + 32
                begin = end
                tile = tile - jobs

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


_PREFILL_AIV_ROWS = 32


def _gated_prefill():
    """Share each activation tile between the gate and up projections."""
    m, groups, n, k = 32768, 256, 4096, 7168
    bm, bk, bn = 128, 128, 256
    vn = bn // 2
    dtype = "bfloat16"
    # Cube reads the prefix of each 128-row activation tile. The AIVs
    # publish consecutive tail stripes into the same L1 slot before
    # either matrix multiply starts.
    share = _PREFILL_AIV_ROWS
    cube = bm - 2 * share
    slots = 1
    assert 3 * (bm + 2 * bn) * bk * 2 <= 512 * 1024
    assert 2 * bm * bn * 4 == 256 * 1024
    ub_outputs = 2 * bm * vn * 4 + bm * vn * 2
    ub_weights = (slots * vn + vn + 1) * bk * 2
    assert (
        cube > 0
        and share % 16 == 0
        and ub_outputs + ub_weights + (2 * share + 1) * bk * 2 <= 244 * 1024
    )

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((groups, n, k), dtype),
        ends: T.Tensor((groups,), "int32"),
        C: T.Tensor((m, 2048), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            left = T.alloc_l1((bm, bk), dtype)
            weight = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            values = T.alloc_shared((bm, vn), "float32")
            raw = T.alloc_shared((vn, bk), dtype)
            output = T.alloc_shared((bm, 128), dtype)
            versions = {left: 3, weight: 3, acc: 1, values: 1, raw: slots, output: 1}
            gate = T.alloc_l1((bn, bk), dtype)
            gate_acc = T.alloc_l0c((bm, bn), "float32")
            gate_values = T.alloc_shared((bm, vn), "float32")
            versions[gate] = 3
            versions[gate_acc] = 1
            versions[gate_values] = 1
            packed = T.alloc_shared((1, (vn + 1) * bk), dtype)
            versions[packed] = 1
            act = T.alloc_shared((share, 128), dtype)
            an = T.alloc_shared((1, (share + 1) * 128), dtype)
            versions[act] = 1
            versions[an] = 1
            T.annotate_buffer_versions(versions)
            tile = T.alloc_var("int32", init=core)
            begin = T.alloc_var("int32", init=0)
            for g in T.serial(groups):
                end = ends[g]
                jobs = T.ceildiv(end - begin, bm) * 8
                while tile < jobs:
                    row = begin + tile // 8 * bm
                    col = tile % 8 * 256
                    start = col + sid * 128
                    live = T.min(end - row, bm)
                    T.assume(row >= 0 and row + live <= m and live > 0 and live <= bm)
                    T.assume(col >= 0 and col + 256 <= 2048)
                    prefix = T.min(live, cube)
                    target = cube + sid * share
                    # Inactive stripes still participate in synchronization.
                    # Redirect their reads into this expert. Only live rows
                    # are written to the caller's output.
                    base = T.Select(live > target, target, 0)
                    count = T.min(share, live - base)
                    for z in T.Pipelined(56, num_stages=3):
                        lo = z * bk
                        T.copy(A[row : row + prefix, lo : lo + bk], left[:prefix, :])
                        T.copy(
                            A[row + base : row + base + count, lo : lo + bk],
                            act[:count, :],
                            l2_cache_ctrl="NORMAL_LV",
                        )
                        with T.SimdVF():
                            full = T.simd.pset(16, "PAT_ALL")
                            for r in T.serial(share):
                                T.simd.vsstb(
                                    T.simd.vld(act[r, 0], "NORM_B16"),
                                    an[0, r * 16],
                                    (share + 1) << 16,
                                    full,
                                )
                        T.evaluate(
                            T.call_intrin(
                                "void",
                                tilelang.tvm.ir.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
                                T.access_ptr(left[target, 0], "w", extent=(bm * 7 + share) * 16),
                                T.access_ptr(an[0, 0], "r", extent=(share + 1) * 128),
                                0,
                                8,
                                share,
                                1,
                                bm - share,
                            )
                        )
                        # Cube reads the gate weights. Each vector core packs
                        # half of the up projection into the shared L1 tile.
                        T.copy(
                            B[g, col : col + 256, lo : lo + bk], gate, l2_cache_ctrl="NOTALLOC_KEEP"
                        )
                        T.copy(
                            B[g, 2048 + start : 2048 + start + 128, lo : lo + bk],
                            raw,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                        with T.SimdVF():
                            half = T.simd.pset(16, "PAT_ALL")
                            for r in T.serial(vn):
                                T.simd.vsstb(
                                    T.simd.vld(raw[r, 0], "NORM_B16"),
                                    packed[0, r * 16],
                                    (vn + 1) << 16,
                                    half,
                                )
                        T.evaluate(
                            T.call_intrin(
                                "void",
                                tilelang.tvm.ir.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
                                T.access_ptr(weight[sid * vn, 0], "w", extent=(bn * 7 + vn) * 16),
                                T.access_ptr(packed[0, 0], "r", extent=(vn + 1) * 128),
                                0,
                                8,
                                vn,
                                1,
                                bn - vn,
                            )
                        )
                        T.gemm(left, gate, gate_acc, transpose_B=True, clear_accum=z == 0)
                        T.gemm(left, weight, acc, transpose_B=True, clear_accum=z == 0)
                    # Start SiLU when FIX publishes the gate. Keep the
                    # activation in FP32 until the up projection is ready.
                    T.dual_copy(gate_acc, gate_values)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        one = T.simd.vdup(1.0, "float32", mask)
                        for t in T.serial(256):
                            i, j = t // 2, t % 2 * 64
                            x = T.simd.vld(gate_values[i, j])
                            denom = T.simd.vadds(T.simd.vexp(T.simd.vneg(x, mask), mask), 1.0, mask)
                            act = T.simd.vmul(x, T.simd.vdiv(one, denom, mask), mask)
                            T.simd.vsts(gate_values[i, j], act, mask)
                    T.dual_copy(acc, values)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for t in T.serial(256):
                            i, j = t // 2, t % 2 * 64
                            y = T.simd.vmul(
                                T.simd.vld(gate_values[i, j]), T.simd.vld(values[i, j]), mask
                            )
                            T.simd.vsts(output[i, j], T.simd.vcvt(y, dtype), mask, dist="PK_B32")
                    T.copy(output[:live, :], C[row : row + live, start : start + 128])
                    tile = tile + 32
                begin = end
                tile = tile - jobs

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=12)
def projection(rows: int, depth: int, gated: bool, dtype: str, cores: int = 36):
    if (rows, depth, gated, dtype, cores) == (32768, 7168, True, "bfloat16", 32):
        return _gated_prefill()
    experts, bn = 256, 256
    bm, bk, stages = _CONFIGS[rows, depth, gated]
    weights_n = 4096 if depth == 7168 else 7168
    if cores == 32 and ((rows == 4096 and depth == 7168) or (rows == 32768 and not gated)):
        return _vector_projection(dtype, depth, dtype, gated, rows=rows)
    if not gated and rows == 32768:
        return _direct_projection(rows, weights_n, depth, bm, bk, 3, cores=cores, dtype=dtype)
    cols = weights_n // 2 if gated else weights_n
    vm, vn = bm, bn // 2
    col_tiles = cols // bn

    @T.prim_func
    def main(
        A: T.Tensor((rows, depth), dtype),
        B: T.Tensor((experts, weights_n, depth), dtype),
        ends: T.Tensor((experts,), "int32"),
        C: T.Tensor((rows, cols), dtype),
    ):
        with T.MixedKernel(cores, sids=2) as (core, sid):
            lhs = T.alloc_l1((bm, bk), dtype)
            weight = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            values = T.alloc_shared((vm, vn), "float32")
            output = T.alloc_shared((vm, vn), dtype)
            T.annotate_buffer_versions({lhs: stages, weight: stages})
            if gated:
                up_weight = T.alloc_l1((bn, bk), dtype)
                up_acc = T.alloc_l0c((bm, bn), "float32")
                up_values = T.alloc_shared((vm, vn), "float32")
                T.annotate_buffer_versions({up_weight: stages})
            # After each expert, retain the residual offset into the next one.
            tile = T.alloc_var("int32", init=core)
            begin = T.alloc_var("int32", init=0)
            for expert in T.serial(experts):
                end = ends[expert]
                jobs = T.ceildiv(end - begin, bm) * col_tiles
                while tile < jobs:
                    row = begin + tile // col_tiles * bm
                    col = tile % col_tiles * bn
                    live = T.min(end - row, bm)
                    T.assume(live > 0 and live <= bm)
                    T.assume(row >= 0 and row + live <= rows)
                    for kt in T.Pipelined(
                        depth // bk, num_stages=stages, annotations={"enable_offset": True}
                    ):
                        k = kt * bk
                        with T.Stage(0), T.Task():
                            T.copy(A[row : row + live, k : k + bk], lhs[:live, :])
                            T.copy(
                                B[expert, col : col + bn, k : k + bk],
                                weight,
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            if gated:
                                T.copy(
                                    B[expert, cols + col : cols + col + bn, k : k + bk],
                                    up_weight,
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                        with T.Stage(1), T.Task():
                            T.gemm(lhs, weight, acc, transpose_B=True, clear_accum=kt == 0)
                            if gated:
                                T.gemm(
                                    lhs, up_weight, up_acc, transpose_B=True, clear_accum=kt == 0
                                )
                    T.dual_copy(acc, values)
                    if gated:
                        T.dual_copy(up_acc, up_values)
                    start = col + sid * vn
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for vec in T.serial(vm * vn // 64):
                            i, j = vec * 64 // vn, vec * 64 % vn
                            value = T.simd.vld(values[i, j])
                            if gated:
                                one = T.simd.vdup(1.0, "float32", mask)
                                denom = T.simd.vadds(
                                    T.simd.vexp(T.simd.vneg(value, mask), mask), 1.0, mask
                                )
                                activated = T.simd.vmul(value, T.simd.vdiv(one, denom, mask), mask)
                                value = T.simd.vmul(activated, T.simd.vld(up_values[i, j]), mask)
                            T.simd.vsts(
                                output[i, j], T.simd.vcvt(value, dtype), mask, dist="PK_B32"
                            )
                    T.copy(output[:live, :], C[row : row + live, start : start + vn])
                    tile = tile + cores
                tile = tile - jobs
                begin = end

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


# GPT-OSS uses interleaved gate/up columns and a separate bias per expert.
_BIASED_SHAPES = {(256, 128), (16384, 128), (4096, 32)}


def _biased_tiles(m: int, gated: bool, cores: int):
    """Return N and K extents, A/B slot counts and the core permutation."""
    if m == 256:
        if cores == 32:
            return 160, 320, 4, 4, 1
        return 192, 320, 2, 2, 1
    if cores == 32 and not gated and m not in (4096, 16384):
        return 320, 192, 3, 3, 1
    return 480, 192, 2, 2, 1


@T.macro
def _clipped_gate(val, bias, y, vm: int, width: int):
    # Each load retrieves 64 interleaved gate/up pairs. The final 16
    # lanes are padding, so only 48 results enter the last output store.
    with T.SimdVF():
        full = T.simd.pset(32)
        full16 = T.simd.pset(16)
        head = T.simd.update_mask(width - 192, 32)
        one = T.simd.vdup(1.0, "float32", full)
        for h in (0, 1, 2, 3):
            off = h * 64
            both = T.simd.vld(bias[2 * off], "NORM_B16")
            bg = T.simd.vcvt(both, "float32", full16, part=0)
            bu = T.simd.vcvt(both, "float32", full16, part=1)
            for r in T.serial(vm):
                even, odd = T.simd.vld2(val[r, 2 * off], "DINTLV_B32")
                gate = T.simd.vmins(T.simd.vadd(even, bg, full), 7.0, full)
                up = T.simd.vmaxs(T.simd.vmins(T.simd.vadd(odd, bu, full), 7.0, full), -7.0, full)
                neg = T.simd.vmuls(gate, -1.702, full)
                den = T.simd.vadds(T.simd.vexp(neg, full, precision="ftz_true"), 1.0, full)
                sig = T.simd.vdiv(one, den, full, precision="ftz_true")
                res = T.simd.vmul(T.simd.vmul(gate, sig, full), T.simd.vadds(up, 1.0, full), full)
                T.simd.vsts(
                    y[r, off],
                    T.simd.vcvt(res, "bfloat16", full, round="ROUND_R", sat=False),
                    full if h < 3 else head,
                    dist="PK_B32",
                )


@T.macro
def _add_bias(val, bias, y, vm: int, width: int):
    # Five vectors cover all 320 columns of the current row.
    with T.SimdVF():
        full = T.simd.pset(32)
        for h in (0, 1, 2, 3, 4):
            off = h * 64
            low = T.simd.vld(bias[off], "UNPK_B16")
            add = T.simd.vcvt(low, "float32", full, part=0)
            for r in T.serial(vm):
                high = T.simd.vadd(T.simd.vld(val[r, off]), add, full)
                T.simd.vsts(
                    y[r, off],
                    T.simd.vcvt(high, "bfloat16", full, round="ROUND_R", sat=False),
                    full,
                    dist="PK_B32",
                )


@T.macro
def _add_bias_wide(val, bias, y, vm: int):
    # Store BF16 into the first half of each consumed FP32 row. The
    # last 64-lane load starts at column 416. Limit the preceding store
    # to columns 384..415 so the two writes are disjoint.
    with T.SimdVF():
        mask = T.simd.pset(32)
        half = T.simd.update_mask(32, 32)
        bias32 = T.simd.alloc_local(8, "float32")
        for h in (0, 1, 2, 3, 4, 5, 6, 7):
            x = h * 64 if h < 7 else 416
            bias32[h] = T.simd.vcvt(T.simd.vld(bias[x], "UNPK_B16"), "float32", mask, part=0)
        for r in T.serial(vm):
            for h in (0, 1, 2, 3, 4, 5, 6, 7):
                x = h * 64 if h < 7 else 416
                value = T.simd.vadd(T.simd.vld(val[r, x]), bias32[h], mask)
                T.simd.vsts(
                    y[r, x],
                    T.simd.vcvt(value, "bfloat16", mask, round="ROUND_R", sat=False),
                    half if h == 6 else mask,
                    "PK_B32",
                )


@T.macro
def _pack_192(source, packed, rows: int, start: int = 0):
    # The first 64 entries and the final 128 entries are disjoint.
    # Both vector loads stay within one row.
    with T.SimdVF():
        first = T.simd.pset(16, "PAT_VL64")
        full = T.simd.pset(16, "PAT_ALL")
        for r in T.serial(rows):
            T.simd.vsstb(
                T.simd.vld(source[start + r, 0], "NORM_B16"), packed[r, 0], (rows + 1) << 16, first
            )
            T.simd.vsstb(
                T.simd.vld(source[start + r, 64], "NORM_B16"), packed[r, 64], (rows + 1) << 16, full
            )


@T.macro
def _send_gate_panel(
    inputs, packed, dst, rows: int, source_row: int, base: int, column, leading: int
):
    # Pack twelve planes of 16 BF16 elements. Leave one extra row per
    # plane to distribute the vector stores across UB banks.
    with T.SimdVF():
        first = T.simd.pset(16, "PAT_VL64")
        full = T.simd.pset(16, "PAT_ALL")
        for r in T.serial(rows):
            T.simd.vsstb(
                T.simd.vld(inputs[source_row + r, 0], "NORM_B16"),
                packed[0, base + r * 16],
                (rows + 1) << 16,
                first,
            )
            T.simd.vsstb(
                T.simd.vld(inputs[source_row + r, 64], "NORM_B16"),
                packed[0, base + r * 16 + (rows + 1) * 64],
                (rows + 1) << 16,
                full,
            )
    # The L1 pointer uses logical indices. The UB view uses BF16 offsets.
    T.evaluate(
        T.call_intrin(
            "void",
            tilelang.tvm.ir.Op.get("tl.ascend_copy_ubuf_to_cbuf"),
            T.access_ptr(dst[column, 0], "w", extent=(leading * 11 + rows) * 16),
            T.access_ptr(packed[0, base], "r", extent=(rows + 1) * 192),
            0,
            12,
            rows,
            1,
            leading - rows,
        )
    )


# The first stripe can be consumed while FIX transfers the second one.
_GATE_SPLIT = 48
_DOWN_SPLIT = 80


def _gate_layout(m: int):
    """FP32 rows, pitch and weight columns supplied by each AIV."""
    if m in (4096, 16384):
        return 66, 480, 160
    return 128, 256, 144


def _down_weight_rows(m: int) -> int:
    # Each vector core also moves 64 rows of activations. For the
    # 480-column panel, the Cube and two AIVs each move 160 columns.
    return 160 if m in (4096, 16384) else 80


@functools.lru_cache(maxsize=12)
def biased_projection(m: int, groups: int, gated: bool, cores: int = 36):
    """Fuse the bias and optional clipped SwiGLU into the accumulator drain."""
    k = 2880
    use_vectors = cores == 32
    vector_rows = use_vectors and m != 256
    simd_gate = vector_rows and gated
    wide_bias = vector_rows and not gated and m in (4096, 16384)
    simd_bias = vector_rows and not gated and not wide_bias
    wide = simd_gate or wide_bias
    # Keep the FP32 row pitch when reusing the two FIX destinations.
    # For SwiGLU each 64-value store follows the read of its 128 inputs.
    prefetch_gate = simd_gate and m in (4096, 16384)
    in_place = wide_bias or (simd_gate and m in (4096, 16384))
    bn, bk, stages, weight_stages, perm = _biased_tiles(m, gated, cores)
    bm = 16 if m == 256 else 128
    n = 5760 if gated else 2880
    assert (bm * stages + bn * weight_stages) * bk * 2 <= 512 * 1024 and n % bn == k % bk == 0
    # The 32-core expert path splits each L0C stripe by row. Both
    # vector cores receive every column and handle disjoint row ranges.
    vm, vn = (bm // 2, bn) if vector_rows else (bm, bn // 2)
    nt = n // bn
    cols = 2880
    width = vn // 2 if gated else vn
    dtype = "bfloat16"
    out_pitch = 256 if simd_gate else width
    bias_pitch = 512 if wide else vn
    val_rows, in_pitch, gate_share = _gate_layout(m) if wide else (vm, vn, 0)
    cut = (_GATE_SPLIT if wide else _DOWN_SPLIT) if vector_rows else 0
    rest = bm - cut
    front_rows = cut // 2
    back_rows = rest // 2 if vector_rows else rest
    if cut:
        assert cut % 16 == rest % 16 == 0 and 0 < cut < bm and front_rows + back_rows == vm
    if wide_bias:
        assert width == vn == 480 and vm == 64 and cut == 48
    if simd_bias:
        assert width == vn == 320 and vm == 64
    if simd_gate:
        assert width == 240 and vn == 480 and vm == 64
        assert val_rows == vm + 2 and cut > 0
        for count in (front_rows, back_rows):
            # One guard row keeps the last 512-element read inside UB.
            assert (count - 1) * in_pitch + 512 <= (count + 1) * in_pitch

    # For large experts, Cube loads the first weight rows. Each AIV
    # supplies a separate stripe at the end, plus half the activation.
    share = (gate_share if gated else _down_weight_rows(m)) if vector_rows else 0
    cube = bn - 2 * share
    if vector_rows:
        # The Cube starts on a 16-column boundary. Each vector core
        # writes full 32-byte rows into every NZ plane.
        assert cube > 0 and cube % 16 == 0 and share % 8 == 0 and stages == weight_stages

    vrows = bm // 2 if vector_rows else vn
    slots = 1 if vector_rows else 3
    raw_rows = vrows + 1 if vector_rows else vrows
    if use_vectors:
        assert bk % 128 == 64
        ub = 2 * bk * (raw_rows * slots + vrows + 1)
        if wide:
            # The two NZ panels leave UB via MTE3 before Cube can use
            # them. Fixpipe can then write val. The vector epilogue reads
            # val before the next pack, while MTE2 can refill inputs.
            assert bk == 192 and (share + 1) * bk <= 2 * (max(front_rows, back_rows) + 1) * in_pitch
            assert (vrows + 1) * bk <= 2 * (min(front_rows, back_rows) + 1) * in_pitch
            ub = 2 * bk * (vrows + share)
        elif vector_rows:
            ub += 2 * bk * (2 * share + 1)
        epilogue = 4 * val_rows * in_pitch + 2 * ((0 if in_place else vm * out_pitch) + bias_pitch)
        assert (
            ub + epilogue <= (244 if simd_gate else 240 if simd_bias or wide_bias else 218) * 1024
        )

    @T.macro
    def drain(acc, front, back, Bias, bias, y0, y1, D, expert, row, live, col, sid):
        u = col
        out_col = col // 2 if gated else col
        T.copy(Bias[expert, u : u + vn], bias[:vn])
        for j in (0, 1):
            off = j * cut
            height = (cut, rest)[j]
            T.evaluate(
                T.call_intrin(
                    "void",
                    tilelang.tvm.ir.Op.get("tl.ascend_copy_matrix_cc_to_ub"),
                    T.access_ptr((front, back)[j], "w"),
                    T.access_ptr(acc[off, 0], "r", extent=(bn - 16) * bm + height * 16),
                    0,
                    bn,
                    height,
                    vn,
                    bm,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            )
            count = height // 2
            startrow = off + sid * count
            if wide_bias:
                _add_bias_wide((front, back)[j], bias, (y0, y1)[j], count)
            elif simd_gate:
                _clipped_gate((front, back)[j], bias, (y0, y1)[j], count, width)
            else:
                _add_bias((front, back)[j], bias, (y0, y1)[j], count, width)
            if live > startrow:
                h = T.min(live - startrow, count)
                T.copy(
                    (y0, y1)[j][:h, :width],
                    D[row + startrow : row + startrow + h, out_col : out_col + width],
                )

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((groups, n, k), dtype),
        ends: T.Tensor((groups,), "int32"),
        Bias: T.Tensor((groups, n), dtype),
        D: T.Tensor((m, cols), dtype),
    ):
        with T.MixedKernel(cores, sids=2) as (bx, sid):
            lhs = T.alloc_l1((bm, bk), dtype)
            rhs = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            if cut:
                pad = 1 if wide else 0
                front = T.alloc_shared((front_rows + pad, in_pitch), "float32")
                back = T.alloc_shared((back_rows + pad, in_pitch), "float32")
                if in_place:
                    y0 = T.view(front, (front_rows + pad, 2 * in_pitch), dtype=dtype)
                    y1 = T.view(back, (back_rows + pad, 2 * in_pitch), dtype=dtype)
                else:
                    y0 = T.alloc_shared((front_rows, out_pitch), dtype)
                    y1 = T.alloc_shared((back_rows, out_pitch), dtype)
            else:
                val = T.alloc_shared((val_rows, in_pitch), "float32")
                y = T.alloc_shared((vm, out_pitch), dtype)
            bias = T.alloc_shared((bias_pitch,), dtype)
            if wide:
                inputs = T.alloc_shared((share + vrows, bk), dtype)
                # Keep the larger packed weight panel in the taller output stripe.
                if cut >= 64:
                    pack_b = T.view(front, (1, (front_rows + 1) * 2 * in_pitch), dtype=dtype)
                    pack_a = T.view(back, (1, (back_rows + 1) * 2 * in_pitch), dtype=dtype)
                else:
                    pack_b = T.view(back, (1, (back_rows + 1) * 2 * in_pitch), dtype=dtype)
                    pack_a = T.view(front, (1, (front_rows + 1) * 2 * in_pitch), dtype=dtype)
                versions = {
                    lhs: stages,
                    rhs: weight_stages,
                    inputs: 1,
                    acc: 1,
                    front: 1,
                    back: 1,
                    bias: 1,
                }
                if not in_place:
                    versions[y0] = 1
                    versions[y1] = 1
                T.annotate_buffer_versions(versions)
            elif use_vectors:
                raw = T.alloc_shared((raw_rows, bk), dtype)
                T.annotate_buffer_versions({raw: slots})
                nz = T.alloc_shared((vrows + 1, bk), dtype)
                if vector_rows:
                    bytes_b = T.alloc_shared((share, bk), dtype)
                    T.annotate_buffer_versions({bytes_b: 1})
                    planes = T.alloc_shared((share + 1, bk), dtype)
                    T.annotate_layout(
                        {
                            nz: make_ascend_compact_nz_layout(nz),
                            planes: make_ascend_compact_nz_layout(planes),
                        }
                    )
                    T.annotate_buffer_versions({planes: 1})
                else:
                    T.annotate_layout({nz: make_ascend_compact_nz_layout(nz)})
                if cut:
                    T.annotate_buffer_versions(
                        {
                            lhs: stages,
                            rhs: weight_stages,
                            nz: 1,
                            acc: 1,
                            front: 1,
                            back: 1,
                            bias: 1,
                            y0: 1,
                            y1: 1,
                        }
                    )
                else:
                    T.annotate_buffer_versions(
                        {lhs: stages, rhs: weight_stages, nz: 1, acc: 1, val: 1, bias: 1, y: 1}
                    )
            else:
                T.annotate_buffer_versions({lhs: stages, rhs: weight_stages})
            tile = T.alloc_var("int32", init=bx * perm % cores if perm != 1 else bx)
            start = T.alloc_var("int32", init=0)
            for expert in T.serial(groups):
                end = ends[expert]
                jobs = T.ceildiv(end - start, bm) * nt
                while tile < jobs:
                    row = start + tile // nt * bm
                    col = tile % nt * bn
                    live = T.min(end - row, bm)
                    T.assume(live > 0 and live <= bm)
                    T.assume(row >= 0 and row + live <= m)
                    if m != 256 or use_vectors:
                        T.assume(col >= 0 and col + bn <= n)
                    if prefetch_gate:
                        # Load the Cube prefix of the next weight tile while
                        # both vector cores pack their current NZ stripes.
                        base = T.Select(live > sid * vrows, sid * vrows, 0)
                        count = T.min(vrows, live - base)
                        for z in T.Pipelined(
                            k // bk, num_stages=stages, annotations={"enable_offset": True}
                        ):
                            lo = z * bk
                            with T.Stage(0), T.Task():
                                T.copy(
                                    B[expert, col : col + cube, lo : lo + bk],
                                    rhs[:cube, :],
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                            with T.Stage(1):
                                start_col = col + cube + sid * share
                                T.copy(
                                    B[expert, start_col : start_col + share, lo : lo + bk],
                                    inputs[:share, :bk],
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                                T.copy(
                                    A[row + base : row + base + count, lo : lo + bk],
                                    inputs[share : share + count, :bk],
                                    l2_cache_ctrl="NORMAL_LV",
                                )
                                _send_gate_panel(
                                    inputs, pack_b, rhs, share, 0, 0, cube + sid * share, bn
                                )
                                _send_gate_panel(
                                    inputs, pack_a, lhs, vrows, share, 0, sid * vrows, bm
                                )
                                T.gemm(lhs, rhs, acc, transpose_B=True, clear_accum=z == 0)
                    elif use_vectors:
                        if vector_rows:
                            # Even an inactive second half must participate
                            # in the transfer. Read only rows in this expert.
                            base = T.Select(live > sid * vrows, sid * vrows, 0)
                            count = T.min(vrows, live - base)
                        for z in T.Pipelined(k // bk, num_stages=stages):
                            lo = z * bk
                            if vector_rows:
                                T.copy(
                                    B[expert, col : col + cube, lo : lo + bk],
                                    rhs[:cube, :],
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                                start_col = col + cube + sid * share
                                if wide:
                                    T.copy(
                                        B[expert, start_col : start_col + share, lo : lo + bk],
                                        inputs[:share, :bk],
                                        l2_cache_ctrl="NOTALLOC_KEEP",
                                    )
                                    T.copy(
                                        A[row + base : row + base + count, lo : lo + bk],
                                        inputs[share : share + count, :bk],
                                        l2_cache_ctrl="NORMAL_LV",
                                    )
                                    _send_gate_panel(
                                        inputs, pack_b, rhs, share, 0, 0, cube + sid * share, bn
                                    )
                                else:
                                    T.copy(
                                        B[expert, start_col : start_col + share, lo : lo + bk],
                                        bytes_b,
                                        l2_cache_ctrl="NOTALLOC_KEEP",
                                    )
                                    T.copy(
                                        A[row + base : row + base + count, lo : lo + bk],
                                        raw[:count, :],
                                        l2_cache_ctrl="NORMAL_LV",
                                    )
                                    _pack_192(bytes_b, planes, share)
                                    T.copy(
                                        planes[:share, :],
                                        rhs[cube + sid * share : cube + (sid + 1) * share, :],
                                    )
                            else:
                                T.copy(A[row : row + live, lo : lo + bk], lhs[:live, :])
                                T.copy(
                                    B[expert, col + sid * vn : col + (sid + 1) * vn, lo : lo + bk],
                                    raw[:vn, :],
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                            if wide:
                                _send_gate_panel(
                                    inputs,
                                    pack_a,
                                    lhs,
                                    vrows,
                                    share,
                                    0,
                                    sid * vrows,
                                    bm,
                                )
                            elif vector_rows:
                                _pack_192(raw, nz, vrows)
                            else:
                                # Each K tile starts with 64 elements, then full 128-element
                                # vectors. Masking the first store keeps the last load
                                # entirely within its row, including the last expert.
                                with T.SimdVF():
                                    first = T.simd.pset(16, "PAT_VL64")
                                    all16 = T.simd.pset(16, "PAT_ALL")
                                    for r in T.serial(vrows):
                                        T.simd.vsstb(
                                            T.simd.vld(raw[r, 0], "NORM_B16"),
                                            nz[r, 0],
                                            (vrows + 1) << 16,
                                            first,
                                        )
                                        for q in T.serial(bk // 128):
                                            h = 64 + q * 128
                                            T.simd.vsstb(
                                                T.simd.vld(raw[r, h], "NORM_B16"),
                                                nz[r, h],
                                                (vrows + 1) << 16,
                                                all16,
                                            )
                            if simd_bias:
                                T.copy(nz[:vrows, :], lhs[sid * vrows : (sid + 1) * vrows, :])
                            elif not vector_rows:
                                T.copy(nz[:vn, :], rhs[sid * vn : (sid + 1) * vn, :])
                            T.gemm(
                                lhs,
                                rhs,
                                acc,
                                transpose_B=True,
                                clear_accum=z == 0,
                                unit_flag_ctrl=None,
                            )
                    else:
                        for z in T.Pipelined(
                            k // bk, num_stages=stages, annotations={"enable_offset": True}
                        ):
                            lo = z * bk
                            with T.Stage(0), T.Task():
                                T.copy(A[row : row + live, lo : lo + bk], lhs[:live, :])
                                T.copy(
                                    B[expert, col : col + bn, lo : lo + bk],
                                    rhs,
                                    l2_cache_ctrl="NOTALLOC_KEEP",
                                )
                            with T.Stage(stages - 1), T.Task():
                                T.gemm(lhs, rhs, acc, transpose_B=True, clear_accum=z == 0)
                    if cut:
                        # The raw L0C pointer advances by 16 elements per row.
                        # Each stripe retains the full 128-row source pitch.
                        if wide:
                            with T.Stage(0):
                                drain(
                                    acc,
                                    front,
                                    back,
                                    Bias,
                                    bias,
                                    y0,
                                    y1,
                                    D,
                                    expert,
                                    row,
                                    live,
                                    col,
                                    sid,
                                )
                        else:
                            drain(
                                acc, front, back, Bias, bias, y0, y1, D, expert, row, live, col, sid
                            )
                    else:
                        T.dual_copy(acc, val[:vm, :vn], unit_flag_ctrl=None)
                        u = col + sid * vn
                        # Each gate and its up value are adjacent, so an AIV owns whole pairs.
                        out_col = (col // bn * 2 + sid) * width
                        T.copy(Bias[expert, u : u + vn], bias[:vn])
                        if simd_bias:
                            _add_bias(val, bias, y, vm, width)
                        else:
                            with T.SimtVF(threads=256):
                                for i, j in T.Parallel(vm, width):
                                    if gated:
                                        x = T.min(
                                            val[i, 2 * j] + T.cast(bias[2 * j], "float32"), 7.0
                                        )
                                        up = T.max(
                                            -7.0,
                                            T.min(
                                                7.0,
                                                val[i, 2 * j + 1]
                                                + T.cast(bias[2 * j + 1], "float32"),
                                            ),
                                        )
                                        y[i, j] = T.cast(x * T.sigmoid(1.702 * x) * (1 + up), dtype)
                                    else:
                                        y[i, j] = T.cast(
                                            val[i, j] + T.cast(bias[j], "float32"), dtype
                                        )
                        T.copy(y[:live, :width], D[row : row + live, out_col : out_col + width])
                    tile = tile + cores
                tile = tile - jobs
                start = end

    return tilelang.compile(
        main, target="ascend", out_idx=[], pass_configs={"tl.enable_fast_math": False}
    )


def try_projection(call, a, b, ends, out, bias, activation):
    """Use the tuned schedules only for the matching tight layouts and board."""
    m = a.shape[0]
    dtype = str(a.dtype).removeprefix("torch.")
    if (
        (m, call.num_groups, call.n, call.k) == (4096, 256, 7168, 2048)
        and bias is None
        and activation is None
        and a.dtype == torch.bfloat16
        and out.dtype in (torch.bfloat16, torch.float32)
    ):
        props = torch.npu.get_device_properties(a.device.index)
        if (props.cube_core_num, props.vector_core_num) != (32, 64):
            return False
        with torch.npu.device(a.device):
            _vector_projection(dtype, call.k, str(out.dtype).removeprefix("torch."))(
                a, b, ends, out
            )
        return True
    if a.dtype != out.dtype:
        return False
    gated = activation is not None
    if bias is None:
        eligible = (
            call.num_groups == 256
            and activation in (None, "silu_and_mul")
            and (call.n, call.k) in ((4096, 7168), (7168, 2048))
            and supports(m, call.k, gated, dtype)
        )
    else:
        eligible = (
            (m, call.num_groups) in _BIASED_SHAPES
            and dtype == "bfloat16"
            and call.k == 2880
            and (call.n, activation) in ((5760, "swigluoai"), (2880, None))
            and bias.dtype == a.dtype
            and bias.is_contiguous()
            and bias.storage_offset() == 0
        )
    if not eligible:
        return False
    props = torch.npu.get_device_properties(a.device.index)
    if (props.cube_core_num, props.vector_core_num) not in {(32, 64), (36, 72)}:
        return False
    with torch.npu.device(a.device):
        if bias is None:
            projection(m, call.k, gated, dtype, props.cube_core_num)(a, b, ends, out)
        else:
            biased_projection(m, call.num_groups, gated, props.cube_core_num)(a, b, ends, bias, out)
    return True
