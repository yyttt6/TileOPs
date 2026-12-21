"""Batched FP8 contraction on Ascend Cube and per-tensor scaling in FP32."""

import functools

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.ascend.gemm.fp8 import _make_epilogue
from tileops._kernels.gemm.call_spec import (
    BMMFP8Call,
    BMMFP8FwdInterface,
    BMMFP8TransposeCall,
    BMMFP8TransposeFwdInterface,
)
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.backend._registry import register_kernel_type


@functools.lru_cache(maxsize=32)
def _contract(batch, m, n, k):
    bm = min(128, (m + 15) // 16 * 16)
    bn = min(128, (n + 15) // 16 * 16)
    bk = next(v for v in (256, 128, 64, 32) if k % v == 0)
    mad = min(64, bk)
    mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
    jobs = batch * mt * nt
    grid = min(32, jobs)
    dtype = "float8_e4m3fn"

    @T.prim_func
    def main(
        a: T.Tensor((batch, m, k), dtype),
        b: T.Tensor((batch, n, k), dtype),
        output: T.Tensor((batch, m, n), "float32"),
    ):
        with T.Kernel(grid) as bx:
            lhs = T.alloc_l1((bm, bk), dtype)
            rhs = T.alloc_l1((bn, bk), dtype)
            l0a = T.alloc_l0a((bm, mad), dtype)
            l0b = T.alloc_l0b((bn, mad), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({lhs: 2, rhs: 2, l0a: 2, l0b: 2})
            for wave in T.serial(T.ceildiv(jobs, grid)):
                task = wave * grid + bx
                if task < jobs:
                    bi = task // (mt * nt)
                    row = (task // nt % mt) * bm
                    col = task % nt * bn
                    rows, cols = T.min(bm, m - row), T.min(bn, n - col)
                    for step in T.Pipelined(k // bk, num_stages=2):
                        first = step * bk
                        T.copy(a[bi, row : row + rows, first : first + bk], lhs[:rows, :])
                        T.copy(b[bi, col : col + cols, first : first + bk], rhs[:cols, :])
                        for part in T.serial(bk // mad):
                            base = part * mad
                            T.copy(lhs[:rows, base : base + mad], l0a[:rows, :])
                            T.copy(rhs[:cols, base : base + mad], l0b[:cols, :])
                            T.gemm(
                                l0a[:rows, :],
                                l0b[:cols, :],
                                acc[:rows, :cols],
                                transpose_B=True,
                                clear_accum=(step == 0 and part == 0),
                            )
                    T.copy(
                        acc[:rows, :cols],
                        output[bi, row : row + rows, col : col + cols],
                    )

    return tilelang.compile(main, target="ascend", out_idx=[2])


@functools.lru_cache(maxsize=32)
def _transpose(batch, rows, cols):
    tile = 64
    rm, cn = (rows + tile - 1) // tile, (cols + tile - 1) // tile
    jobs = batch * rm * cn
    grid = min(64, jobs)

    @T.prim_func
    def main(
        src: T.Tensor((batch, rows, cols), "uint8"),
        dst: T.Tensor((batch, cols, rows), "uint8"),
    ):
        with T.Kernel(grid) as bx:
            x = T.alloc_shared((tile, tile), "uint8")
            y = T.alloc_shared((tile, tile), "uint8")
            for wave in T.serial(T.ceildiv(jobs, grid)):
                job = wave * grid + bx
                if job < jobs:
                    bi = job // (rm * cn)
                    r = job // cn % rm * tile
                    c = job % cn * tile
                    nr, nc = T.min(tile, rows - r), T.min(tile, cols - c)
                    T.copy(src[bi, r : r + nr, c : c + nc], x[:nr, :nc])
                    with T.SimtVF(threads=256):
                        for i, j in T.Parallel(tile, tile):
                            if i < nc and j < nr:
                                y[i, j] = x[j, i]
                    T.copy(y[:nc, :nr], dst[bi, c : c + nc, r : r + nr])

    return tilelang.compile(main, target="ascend", out_idx=[1])


# Both input layouts have a single-launch kernel for these aligned shapes.
_FUSED_SHAPES = {
    (4, 1024, 1024, 1024),
    (8, 2048, 2048, 2048),
    (32, 128, 128, 2048),
    (64, 128, 2048, 128),
    (128, 512, 512, 2048),
}


def _kn_prefill_panels():
    """Load adjacent 128-column KN panels and keep both FP32 products on chip."""
    gap = 2
    stages, bk = 4, 256
    inp = "float8_e4m3fn"
    bm, bn = 256, 128
    vm, vn = bm // 2, bn
    kt = 2048 // bk
    assert stages * 512 * bk <= 524288 and bm * bn * 8 == 262144

    @T.macro
    def write(val, out, sa, sb):
        with T.SimdVF():
            mask = T.simd.pset(32)
            fa = T.simd.vld(sa[0], "BRC_B32")
            fb = T.simd.vld(sb[0], "BRC_B32")
            for r in T.serial(vm):
                x0 = T.simd.vld(val[r, 0])
                x1 = T.simd.vld(val[r, 64])
                y0 = T.simd.vmul(T.simd.vmul(x0, fa, mask), fb, mask)
                y1 = T.simd.vmul(T.simd.vmul(x1, fa, mask), fb, mask)
                T.simd.vsts(out[r, 0], T.simd.vcvt(y0, "bfloat16"), mask, dist="PK_B32")
                T.simd.vsts(out[r, 64], T.simd.vcvt(y1, "bfloat16"), mask, dist="PK_B32")

    @T.prim_func
    def main(
        A: T.Tensor((128, 512, 2048), inp),
        B: T.Tensor((128, 2048, 512), inp),
        SA: T.Tensor((1,), "float32"),
        SB: T.Tensor((1,), "float32"),
        D: T.Tensor((128, 512, 512), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (bx, sid):
            a = T.alloc_l1((bm, bk), inp)
            b = T.alloc_l1((bn, bk), inp)
            twin = T.alloc_l1((128, bk), inp)
            c = T.alloc_l0c((bm, bn), "float32")
            c1 = T.alloc_l0c((bm, bn), "float32")
            v = T.alloc_shared((vm, vn), "float32")
            v1 = T.alloc_shared((vm, vn), "float32")
            # Both halves of an FP32 row are loaded before storing its
            # BF16 result. Narrowed rows advance by 128 elements.
            y = T.view(v, (2 * vm, vn), dtype="bfloat16")
            y1 = T.view(v1, (2 * vm, vn), dtype="bfloat16")
            # Each vector core supplies half of the activation rows.
            # The extra 32 bytes per NZ plane separate consecutive planes.
            x = T.alloc_shared((128, 256), inp)
            raw = T.view(x, (128, 256), dtype="uint8")
            nz = T.alloc_shared((8, 129, 32), "uint8")
            sa = T.alloc_shared((1,), "float32")
            sb = T.alloc_shared((1,), "float32")
            T.annotate_buffer_versions(
                {
                    a: stages,
                    b: stages,
                    twin: stages,
                    c: 1,
                    c1: 1,
                    v: 1,
                    v1: 1,
                    sa: 1,
                    sb: 1,
                    x: 2,
                    nz: 1,
                }
            )
            T.copy(SA, sa)
            T.copy(SB, sb)
            # Four tiles per matrix. Each AIV handles 128 complete rows.
            for t in T.Persistent([512], 32, bx):
                row = t % 2 * 256
                col = t // 2 % 2 * 256
                bi = t // 4
                start = col
                output_row = row + sid * vm
                for z in T.Pipelined(kt, num_stages=stages, annotations={"enable_offset": True}):
                    lo = z * bk
                    with T.Stage(0), T.Task():
                        T.copy(B[bi, lo : lo + bk, col : col + bn], b, transpose=True)
                        T.copy(B[bi, lo : lo + bk, col + 128 : col + 256], twin, transpose=True)
                    with T.Stage(0), T.Task():
                        T.copy(A[bi, row + sid * 128 : row + sid * 128 + 128, lo : lo + bk], x)
                    with T.Stage(1):
                        with T.SimdVF():
                            mask = T.simd.pset(8)
                            for r in T.serial(128):
                                data = T.simd.vld(raw[r, 0], "NORM_B8")
                                T.simd.vsstb(data, nz[0, r, 0], 129 << 16, mask)
                        T.evaluate(
                            T.call_intrin(
                                "void",
                                tilelang.tvm.ir.Op.get("tl.ascend_nd2nz_post_copy"),
                                T.access_ptr(a[sid * 128, 0], "w"),
                                T.access_ptr(nz, "r"),
                                128,
                                bk // 2,
                                bm,
                                "half",
                            )
                        )
                    with T.Stage(gap):
                        T.gemm(a, b, c, transpose_B=True, clear_accum=z == 0)
                        T.gemm(a, twin, c1, transpose_B=True, clear_accum=z == 0)
                # MTE3 finishes the output before the next activation upload.
                # Both halves must arrive before the Cube can reuse L0C.
                T.dual_copy(c, v)
                T.dual_copy(c1, v1)
                write(v, y, sa, sb)
                T.copy(y[:vm, :vn], D[bi, output_row : output_row + vm, start : start + vn])
                write(v1, y1, sa, sb)
                T.copy(
                    y1[:vm, :vn],
                    D[bi, output_row : output_row + vm, start + 128 : start + 128 + vn],
                )

    return main


_QK_DECODE = (64, 128, 2048, 128)


def _decode_qk_program(nt: bool):
    """Keep one query matrix in L1 for all eight column tiles of a head."""
    batch, m, n, k = _QK_DECODE
    bn, vn = 256, 128
    stages = 3 if nt else 2
    fp8 = "float8_e4m3fn"
    assert (m + bn * stages) * k <= 512 * 1024
    assert m * bn * 2 * 4 <= 256 * 1024
    assert m * vn * 2 * 6 + 64 <= 220 * 1024

    @T.prim_func
    def main(
        A: T.Tensor((batch, m, k), fp8),
        B: T.Tensor((batch, n, k) if nt else (batch, k, n), fp8),
        SA: T.Tensor((1,), "float32"),
        SB: T.Tensor((1,), "float32"),
        D: T.Tensor((batch, m, n), "bfloat16"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(32, sids=2) as (core, sid):
            a = T.alloc_l1((m, k), fp8)
            b = T.alloc_l1((bn, k), fp8)
            c = T.alloc_l0c((m, bn), "float32")
            val = T.alloc_shared((m, vn), "float32")
            out = T.alloc_shared((m, vn), "bfloat16")
            sa = T.alloc_shared((1,), "float32")
            sb = T.alloc_shared((1,), "float32")
            T.annotate_buffer_versions({a: 1, b: stages, c: 2, val: 2, out: 2, sa: 1, sb: 1})
            T.copy(SA, sa)
            T.copy(SB, sb)
            for w in T.serial(batch // 32):
                g = w * 32 + core
                T.copy(A[g, :, :], a)
                for j in T.Pipelined(n // bn, num_stages=stages):
                    first = j * bn
                    if nt:
                        T.copy(B[g, first : first + bn, :], b, l2_cache_ctrl="NOTALLOC_KEEP")
                    else:
                        T.copy(
                            B[g, :, first : first + bn],
                            b,
                            transpose=True,
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                    T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                    T.dual_copy(c, val)
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        fa = T.simd.vld(sa[0], "BRC_B32")
                        fb = T.simd.vld(sb[0], "BRC_B32")
                        for off in T.serial(m * vn // 64):
                            row = off // (vn // 64)
                            col = off % (vn // 64) * 64
                            prod = T.simd.vmul(
                                T.simd.vmul(T.simd.vld(val[row, col]), fa, mask), fb, mask
                            )
                            T.simd.vsts(
                                out[row, col], T.simd.vcvt(prod, "bfloat16"), mask, "PK_B32"
                            )
                    T.copy(out, D[g, :, first + sid * vn : first + (sid + 1) * vn])

    return main


@functools.lru_cache(maxsize=20)
def _fused(batch: int, m: int, n: int, k: int, nt: bool, out_dtype: str, cube_cores: int = 36):
    """Stream either B layout into NZ and hand the FP32 result to both AIVs."""
    if (batch, m, n, k) == _QK_DECODE and cube_cores == 32 and out_dtype == "bfloat16":
        return tilelang.compile(
            _decode_qk_program(nt),
            target="ascend",
            out_idx=-1,
            pass_configs={"tl.enable_fast_math": False},
        )
    if (
        (batch, m, n, k) == (128, 512, 512, 2048)
        and not nt
        and cube_cores == 32
        and out_dtype == "bfloat16"
    ):
        return tilelang.compile(
            _kn_prefill_panels(),
            target="ascend",
            out_idx=-1,
            pass_configs={"tl.enable_fast_math": False},
        )
    bm, bn, bk = min(m, 256), min(n, 256), min(k, 256)
    # These two shapes have 512 output tiles. Split only the eight
    # remaining after fourteen waves, into four 64-row pieces each.
    large = (batch, m, n, k) in {(8, 2048, 2048, 2048), (128, 512, 512, 2048)}
    split = large and cube_cores == 36
    stages = 4 if large else (2 if k <= 256 else 3)
    mt, ntiles, kt = -(-m // bm), n // bn, k // bk
    jobs = batch * mt * ntiles
    cores = cube_cores if jobs >= 256 else 32
    inp = "float8_e4m3fn"
    win = min(4, mt)
    assert mt % win == 0
    limit = jobs // cores * cores
    parts = 4 if split else 1
    if split:
        assert bm == bn == bk == 256 and (jobs - limit) * parts <= cores
    tasks = limit + (jobs - limit) * parts
    bshape = (batch, n, k) if nt else (batch, k, n)
    vn = bn // 2

    @T.prim_func
    def main(
        A: T.Tensor((batch, m, k), inp),
        B: T.Tensor(bshape, inp),
        SA: T.Tensor((1,), "float32"),
        SB: T.Tensor((1,), "float32"),
        D: T.Tensor((batch, m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(cores, sids=2) as (bx, sid):
            a = T.alloc_l1((bm, bk), inp)
            b = T.alloc_l1((bn, bk), inp)
            if split:
                ax = T.alloc_l0a((bm, 128), inp)
                bx0 = T.alloc_l0b((bn, 128), inp)
                T.annotate_buffer_versions({ax: 2, bx0: 2})
            d = T.alloc_l0c((bm, bn), "float32")
            val = T.alloc_shared((bm, vn), "float32")
            out = T.alloc_shared((bm, vn), out_dtype)
            sa = T.alloc_shared((1,), "float32")
            sb = T.alloc_shared((1,), "float32")
            T.annotate_buffer_versions({a: stages, b: stages})
            T.copy(SA, sa)
            T.copy(SB, sb)
            for t in T.Persistent([tasks], cores, bx):
                if split:
                    idx = T.Select(t < limit, t, limit + (t - limit) // parts)
                    bi = idx // (mt * ntiles)
                    mi = (idx // ntiles % mt) * bm + T.Select(t < limit, 0, t % parts * 64)
                    ni = idx % ntiles * bn
                    # Keep the height in a scalar variable. With a Select
                    # expression the backend fixes the L0 pitches at 256
                    # even though the final MAD writes only 64 rows.
                    live = T.alloc_var("int32", init=bm)
                    if t >= limit:
                        live = 64
                    T.assume(live >= 64 and live <= bm)
                    T.assume(mi >= 0 and mi + live <= m and bi >= 0 and bi < batch)
                    for z in T.Pipelined(kt, num_stages=stages):
                        lo = z * bk
                        T.copy(A[bi, mi : mi + live, lo : lo + bk], a[:live, :])
                        if nt:
                            T.copy(B[bi, ni : ni + bn, lo : lo + bk], b)
                        else:
                            T.copy(B[bi, lo : lo + bk, ni : ni + bn], b, transpose=True)
                        for j in range(bk // 128):
                            T.copy(a[:live, j * 128 : j * 128 + 128], ax[:live, :])
                            T.copy(b[:, j * 128 : j * 128 + 128], bx0)
                            T.gemm(
                                ax[:live, :],
                                bx0,
                                d[:live, :],
                                transpose_B=True,
                                clear_accum=z == 0 and j == 0,
                                unit_flag_ctrl=T.Select(z == kt - 1 and j == bk // 128 - 1, 3, 2),
                            )
                    T.dual_copy(d[:live, :], val[:live, :], unit_flag_ctrl=3)
                else:
                    bi = t // (mt * ntiles)
                    row = t // (ntiles * win) % (mt // win)
                    mi = (row * win + t % win) * bm
                    live = bm
                    col = t // win % ntiles
                    ni = T.Select(row % 2 == 0, col, ntiles - 1 - col) * bn
                    for z in T.Pipelined(
                        kt, num_stages=stages, annotations={"enable_offset": True}
                    ):
                        lo = z * bk
                        with T.Stage(0), T.Task():
                            T.copy(A[bi, mi : mi + live, lo : lo + bk], a[:live, :])
                            if nt:
                                T.copy(B[bi, ni : ni + bn, lo : lo + bk], b)
                            else:
                                T.copy(B[bi, lo : lo + bk, ni : ni + bn], b, transpose=True)
                        with T.Stage(1), T.Task():
                            T.gemm(
                                a,
                                b,
                                d,
                                transpose_B=True,
                                clear_accum=z == 0,
                                unit_flag_ctrl=T.Select(z == kt - 1, 3, 2) if large else None,
                            )
                    T.dual_copy(d, val, unit_flag_ctrl=3 if large else None)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    fa = T.simd.vld(sa[0], "BRC_B32")
                    fb = T.simd.vld(sb[0], "BRC_B32")
                    for r in T.serial(live):
                        for j in T.unroll(vn // 64, explicit=True):
                            x = T.simd.vld(val[r, j * 64])
                            y = T.simd.vmul(T.simd.vmul(x, fa, mask), fb, mask)
                            T.simd.vsts(
                                out[r, j * 64], T.simd.vcvt(y, out_dtype), mask, dist="PK_B32"
                            )
                start = ni + sid * vn
                T.copy(out[:live, :], D[bi, mi : mi + live, start : start + vn])

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


class AscendBMMFP8Kernel(Kernel, BMMFP8FwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: BMMFP8Call):
        if call.dtype != torch.float8_e4m3fn:
            return "requires float8_e4m3fn"
        if call.k % 32:
            return f"requires K a multiple of 32, got {call.k}"
        if call.out_dtype not in (torch.float16, torch.bfloat16):
            return "requires a float16 or bfloat16 output"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: BMMFP8Call) -> Entry:
        return call, lambda: cls(call)

    def __init__(self, call: BMMFP8Call):
        super().__init__(device_index=call.device.index)
        self.call = call
        if (call.batch, call.m, call.n, call.k) in _FUSED_SHAPES:
            props = torch.npu.get_device_properties(call.device.index)
            self.cubes = props.cube_core_num
            self.accepts_kn_view = (self.cubes, props.vector_core_num) in {(32, 64), (36, 72)}

    def forward(self, a, b, a_scale, b_scale):
        c = self.call
        shape = (c.batch, c.m, c.n)
        if self.accepts_kn_view:
            nt = b.is_contiguous()
            fn = _fused(
                c.batch, c.m, c.n, c.k, nt, str(c.out_dtype).removeprefix("torch."), self.cubes
            )
            return fn(a, b if nt else b.transpose(-2, -1), a_scale, b_scale)
        if min(shape) == 0:
            return torch.empty(shape, device=a.device, dtype=c.out_dtype)
        if c.k:
            acc = _contract(c.batch, c.m, c.n, c.k)(a, b)
        else:
            acc = torch.zeros(shape, device=a.device, dtype=torch.float32)
        epilogue = _make_epilogue(
            c.batch * c.m, c.n, str(c.out_dtype).removeprefix("torch."), False
        )
        return epilogue(acc.view(-1, c.n), a_scale.reshape(1, 1), b_scale.reshape(1, 1)).view(shape)


class AscendBMMFP8TransposeKernel(Kernel, BMMFP8TransposeFwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call: BMMFP8TransposeCall) -> Entry:
        return call, lambda: cls(call)

    def __init__(self, call: BMMFP8TransposeCall):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, src):
        c = self.call
        if not src.numel():
            return src.new_empty((c.batch, c.cols, c.rows))
        return _transpose(c.batch, c.rows, c.cols)(src.view(torch.uint8)).view(src.dtype)


register_kernel_type("BMMFP8FwdOp", "ascend", AscendBMMFP8Kernel)
register_kernel_type("BMMFP8FwdOp", "ascend_transpose", AscendBMMFP8TransposeKernel)
