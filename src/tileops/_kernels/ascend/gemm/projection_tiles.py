"""Shape-specific Cube pipelines for BF16 projections."""

import functools

import tilelang
import tilelang.ascend.language as T


def project(c, a, b, bias, family, tiles):
    """Run only a schedule registered for the exact shape, layout and epilogue."""
    if family == "direct":
        return _pipeline(c.m, c.n, c.k, c.trans_a, c.trans_b, *tiles, "bfloat16")(a, b)
    if family == "bias":
        return _qkv_bias(c.m, *tiles)(a, b, bias)
    if family == "swizzled":
        return _persistent_nt(c.m, c.n, c.k, *tiles, "bfloat16")(a, b)
    if family == "column":
        return _pipeline(c.m, c.n, c.k, c.trans_a, c.trans_b, *tiles[:4], "bfloat16", tiles[4])(
            a, b
        )
    if family == "stream":
        program = _stream(c.m, c.n, c.k, c.trans_a, c.trans_b, c.has_bias, *tiles)
        return program(a, b, bias) if c.has_bias else program(a, b)
    raise ValueError(f"Unknown projection schedule {family}")


@functools.lru_cache(maxsize=64)
def _pipeline(m, n, k, ta, tb, bm, bn, bk, stages, out_dtype, column_stride=0):
    mt = (m + bm - 1) // bm
    nt = n // bn
    nk = k // bk
    grid = min(32, mt * nt)
    left_shape = (k, m) if ta else (m, k)
    right_shape = (n, k) if tb else (k, n)
    assert (
        n % bn == 0 and k % bk == 0 and 2 * (bm + bn) * bk * stages <= 524288 and bm * bn <= 65536
    )
    dtype = "bfloat16"

    @T.prim_func
    def main(
        a: T.Tensor(left_shape, dtype),
        b: T.Tensor(right_shape, dtype),
        y: T.Tensor((m, n), out_dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(grid) as core:
            left = T.alloc_l1((bm, bk), dtype)
            right = T.alloc_l1((bn, bk), dtype)
            acc = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({left: stages, right: stages})
            for task in T.Persistent([mt * nt], grid, core):
                if column_stride:
                    cell = task // 32 * 32 + task * column_stride % 32
                    row = cell % mt * bm
                    col = cell // mt * bn
                else:
                    row = task // nt * bm
                    col = task % nt * bn
                count = T.min(m - row, bm)
                for step in T.Pipelined(nk, num_stages=stages):
                    start = step * bk
                    if ta:
                        T.copy(
                            a[start : start + bk, row : row + count],
                            left[:count, :],
                            transpose=True,
                        )
                    else:
                        T.copy(a[row : row + count, start : start + bk], left[:count, :])
                    if tb:
                        if m <= 128:
                            T.copy(
                                b[col : col + bn, start : start + bk],
                                right,
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                        else:
                            T.copy(b[col : col + bn, start : start + bk], right)
                    else:
                        T.copy(b[start : start + bk, col : col + bn], right, transpose=True)
                    T.gemm(
                        left,
                        right,
                        acc,
                        transpose_B=True,
                        clear_accum=step == 0,
                        unit_flag_ctrl=T.Select(step == nk - 1, 3, 2),
                    )
                T.copy(acc[:count, :], y[row : row + count, col : col + bn], unit_flag_ctrl=3)

    return tilelang.compile(
        main, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=8)
def _qkv_bias(m, bm, bk, stages):
    n, k, bn = 4608, 3584, 144
    vm = bm // 2
    nr = max(1, m // bm)
    dt = "bfloat16"

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dt),
        B: T.Tensor((n, k), dt),
        Bias: T.Tensor((n,), dt),
        D: T.Tensor((m, n), dt),
    ):
        with T.MixedKernel(32, sids=2) as (core, sid):
            lhs = T.alloc_l1((bm, bk), dt)
            rhs = T.alloc_l1((bn, bk), dt)
            acc = T.alloc_l0c((bm, bn), "float32")
            values = T.alloc_shared((vm, bn), "float32")
            offset = T.alloc_shared((bn,), dt)
            output = T.alloc_shared((vm, bn), dt)
            T.annotate_buffer_versions(
                {lhs: stages, rhs: stages, acc: 1, values: 1, offset: 1, output: 1}
            )
            col = core * bn
            T.copy(Bias[col : col + bn], offset)
            for row_tile in T.serial(nr):
                row = row_tile * bm
                for z in T.Pipelined(k // bk, num_stages=stages):
                    start = z * bk
                    if m == 1:
                        T.copy(A[:, start : start + bk], lhs[:1, :])
                    else:
                        T.copy(A[row : row + bm, start : start + bk], lhs)
                    T.copy(B[col : col + bn, start : start + bk], rhs)
                    T.gemm(lhs, rhs, acc, transpose_B=True, clear_accum=z == 0)
                T.dual_copy(acc, values)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    edge = T.simd.update_mask(16, 32)
                    for j in T.unroll(3, explicit=True):
                        off = T.min(j * 64, 80)
                        bias = T.simd.vcvt(
                            T.simd.vld(offset[off], "UNPK_B16"), "float32", mask, part=0
                        )
                        for r in T.serial(vm):
                            val = T.simd.vadd(T.simd.vld(values[r, off]), bias, mask)
                            if j == 1:
                                T.simd.vsts(
                                    output[r, off],
                                    T.simd.vcvt(val, dt, round="ROUND_R", sat=False, part=0),
                                    edge,
                                    dist="PK_B32",
                                )
                            else:
                                T.simd.vsts(
                                    output[r, off],
                                    T.simd.vcvt(val, dt, round="ROUND_R", sat=False, part=0),
                                    mask,
                                    dist="PK_B32",
                                )
                if m == 1:
                    if sid == 0:
                        T.copy(output[:1, :], D[:1, col : col + bn])
                else:
                    base = row + sid * vm
                    T.copy(output, D[base : base + vm, col : col + bn])

    return tilelang.compile(
        main, target="ascend", out_idx=[3], pass_configs={"tl.enable_fast_math": False}
    )


@functools.lru_cache(maxsize=32)
def _persistent_nt(m, n, k, bm, bn, bk, stages, out):
    from tileops._kernels.ascend.gemm.persistent import swizzled_persistent

    return tilelang.compile(
        swizzled_persistent.build(m, n, k, True, "bfloat16", bm, bn, bk, stages, out_dtype=out),
        target="ascend",
        out_idx=-1,
        pass_configs={"tl.enable_fast_math": False},
    )


# Compose the fixed prologue and drain with the measured first and last
# K-step schedule. Preserve each exact prelude in the TileLang cache key.
_PANEL_HEAD = r"""
// Overlap half of a completed tile with the next matrix operation. All cores
// cover short final waves by splitting their output columns in half.
template<int M, int N, int K, int R, int C, int D, int Depth,
         bool TA, bool TB, bool Bias, int Window>
__aicore__ inline void stream_projection(
    __gm__ bfloat16_t *a, __gm__ bfloat16_t *b, __gm__ bfloat16_t *bias,
    __gm__ bfloat16_t *dst, __cbuf__ bfloat16_t *l1, __cc__ float *s, int core) {
    constexpr int P = M/R, Q = N/C, Steps = K/D;
    constexpr int BlockK = (R <= 128 && C <= 128) ? 128 : 64;
    constexpr int Slots = (R*C <= 32768) ? 2 : 1;
    constexpr int residual = (P*Q)%32;
    static_assert(M%R==0 && N%C==0 && K%D==0 && P%Window==0);
    static_assert(residual==0 || (residual==16 && P==2 && Window==2 && !Bias && TB));
    static_assert(Depth*(R+C)*D+(Bias?N:0)<=262144 && Slots*R*C<=65536);
    static_assert(D%BlockK==0 && R*BlockK<=16384 && C*BlockK<=16384);
    auto left = (__ca__ bfloat16_t*)0;
    auto right = (__cb__ bfloat16_t*)0;
    auto offsets = l1 + Depth*(R+C)*D;
    if constexpr (Bias) {
        asc_copy_gm2l1((__cbuf__ void*)offsets,(__gm__ void*)bias,1,N/16,(asc_channel_pad_mode)0,0,0);
    }
    for (int j=0;j<Depth;j++) asc_sync_notify(PIPE_MTE1,PIPE_MTE2,(event_t)j);

    for (int h=0;h<2;h++) asc_sync_notify(PIPE_FIX,PIPE_M,(event_t)h);
    asc_set_l0c_copy_nz_para(1,0,0);
    for (int wave=0;wave<(P*Q+31)/32;wave++) {
        int tid=32*wave+core;
        int row=(tid/(Q*Window)*Window+tid%Window)*R;
        int col=tid/Window%Q*C;
        int live = C;
        if constexpr (residual != 0) {
            if (wave==P*Q/32) {
                row=(core%2)*R; live=C/2;
                col=(Q-8)*C+core/2*live;
            }
        }
        int bank=wave%Slots;
        auto out=s+bank*R*C;
        for (int i=0;i<Steps;i++) {
            int z=(wave*Steps+i)%Depth;
            auto lhs=l1+z*R*D;
            auto rhs=l1+(R*Depth+z*C)*D;
            asc_sync_wait(PIPE_MTE1,PIPE_MTE2,(event_t)z);
            asc_set_gm2l1_nz_para(1,1,R,0);
            if constexpr(TA) asc_copy_gm2l1_dn2nz(lhs,a+i*D*M+row,2*M,(asc_load_l2_cache_mode)0,R,D,0,0);
            else asc_copy_gm2l1_nd2nz(lhs,a+row*K+i*D,2*K,(asc_load_l2_cache_mode)0,R,D,0,0);
            asc_set_gm2l1_nz_para(1,1,live,0);
            if constexpr(TB) asc_copy_gm2l1_nd2nz(rhs,b+col*K+i*D,2*K,(asc_load_l2_cache_mode)0,live,D,0,0);
            else asc_copy_gm2l1_dn2nz(rhs,b+i*D*N+col,2*N,(asc_load_l2_cache_mode)0,live,D,0,0);
            asc_sync_notify(PIPE_MTE2,PIPE_MTE1,(event_t)z);
            asc_sync_wait(PIPE_MTE2,PIPE_MTE1,(event_t)z);
"""

_PANEL_DRAIN = r"""            asc_sync_notify(PIPE_MTE1,PIPE_MTE2,(event_t)z);
        }


    }
    for (int h=0;h<2;h++) asc_sync_wait(PIPE_FIX,PIPE_M,(event_t)h);
    for (int j=0;j<Depth;j++) asc_sync_wait(PIPE_MTE1,PIPE_MTE2,(event_t)j);

}
"""

_PANEL_SCHEDULES = {
    "stream_store": r"""
            // Complete the first column panel early on the last K step.
            // The matching wait is delayed until the same panel is reused.
            if (i==0 || i==Steps-1) {
                int part=live/2;
                #pragma unroll
                for (int h=0;h<2;h++) {
                    auto result=out+h*R*part;
                    #pragma unroll
                    for(int p=0;p<D/BlockK;p++) {
                        int slot=p%2;
                        auto l=left+slot*R*BlockK;
                        auto r=right+slot*C*BlockK;
                        asc_lock(PIPE_MTE1,slot,ASC_LOCK_BLOCK);
                        if constexpr(Bias) {
                            if(i==0 && p==0 && h==0) asc_copy_l12bt(0,offsets+col,1,1,C/16,0,0);
                        }
                        asc_copy_l12l0a(l,lhs,0,p*(BlockK/16),R/16,BlockK/16,R/16,R/16);
                        asc_copy_l12l0b(r,rhs,h*part/16,p*(BlockK/16),part/16,BlockK/16,live/16,part/16);
                        asc_unlock(PIPE_MTE1,slot,ASC_LOCK_BLOCK);
                        asc_lock(PIPE_M,slot,ASC_LOCK_BLOCK);
                        bool first=i==0 && p==0;
                        if(first) asc_sync_wait(PIPE_FIX,PIPE_M,(event_t)h);
                        if(first && Bias)
                            asc_mmad(result,l,r,(uint64_t)(h*part*4),R,BlockK,part,(asc_unit_flag_mode)0,true);
                        else
                            asc_mmad(result,l,r,R,BlockK,part,(asc_unit_flag_mode)0,true,false,first);
                        asc_unlock(PIPE_M,slot,ASC_LOCK_BLOCK);
                    }
                    if (i==Steps-1) {
                        asc_sync_notify(PIPE_M,PIPE_FIX,(event_t)h);
                        asc_sync_wait(PIPE_M,PIPE_FIX,(event_t)h);
                        asc_copy_l0c2gm(dst+row*N+col+h*part,result,part,R,N,R,
                            (asc_store_l2_cache_mode)4,(asc_unit_flag_mode)0,
                            (asc_quant_mode)16,(asc_relu_pre_mode)0,0,1,0,0);
                        asc_sync_notify(PIPE_FIX,PIPE_M,(event_t)h);
                    }
                }
            } else {
                #pragma unroll
                for(int p=0;p<D/BlockK;p++) {
                    int slot=p%2;
                    auto l=left+slot*R*BlockK;
                    auto r=right+slot*C*BlockK;
                    asc_lock(PIPE_MTE1,slot,ASC_LOCK_BLOCK);
                    asc_copy_l12l0a(l,lhs,0,p*(BlockK/16),R/16,BlockK/16,R/16,R/16);
                    asc_copy_l12l0b(r,rhs,0,p*(BlockK/16),live/16,BlockK/16,live/16,live/16);
                    asc_unlock(PIPE_MTE1,slot,ASC_LOCK_BLOCK);
                    asc_lock(PIPE_M,slot,ASC_LOCK_BLOCK);
                    asc_mmad(out,l,r,R,BlockK,live,(asc_unit_flag_mode)0,true,false,false);
                    asc_unlock(PIPE_M,slot,ASC_LOCK_BLOCK);
                }
            }
""",
    "edge_slice": r"""
            #pragma unroll
            for (int p=0;p<D/BlockK;p++) {
                int slot=(i*(D/BlockK)+p)%2;
                auto l=left+slot*R*BlockK;
                auto r=right+slot*C*BlockK;
                bool first=i==0 && p==0;
                asc_lock(PIPE_MTE1,slot,ASC_LOCK_BLOCK);
                if constexpr (Bias) {
                    if (first) asc_copy_l12bt(0, offsets+col, 1,1,C/16,0,0);
                }
                asc_copy_l12l0a(l,lhs,0,p*(BlockK/16),R/16,BlockK/16,R/16,R/16);
                bool last=i+1==Steps && p+1==D/BlockK;
                bool fringe=last || first;
                int half_cols=live/2;
                if (fringe) {
                    #pragma unroll
                    for (int h=0;h<2;h++)
                        asc_copy_l12l0b(r+h*half_cols*BlockK,rhs,h*half_cols/16,p*(BlockK/16),
                                       half_cols/16,BlockK/16,live/16,half_cols/16);
                } else {
                    asc_copy_l12l0b(r,rhs,0,p*(BlockK/16),live/16,BlockK/16,live/16,live/16);
                }
                asc_unlock(PIPE_MTE1,slot,ASC_LOCK_BLOCK);
                asc_lock(PIPE_M,slot,ASC_LOCK_BLOCK);
                if (fringe) {
                    #pragma unroll
                    for (int h=0;h<2;h++) {
                        auto partition=out+h*R*half_cols;
                        auto panel=r+h*half_cols*BlockK;
                        if(first) asc_sync_wait(PIPE_FIX,PIPE_M,(event_t)h);
                        if(Bias && first) {
                            asc_mmad(partition,l,panel,(uint64_t)(h*half_cols*4),
                                     R,BlockK,half_cols,(asc_unit_flag_mode)0,true);
                        } else {
                            asc_mmad(partition,l,panel,R,BlockK,half_cols,
                                     (asc_unit_flag_mode)0,true,false,first);
                        }
                        if (last) {
                            asc_sync_notify(PIPE_M,PIPE_FIX,(event_t)h);
                            asc_sync_wait(PIPE_M,PIPE_FIX,(event_t)h);
                            asc_copy_l0c2gm(dst+row*N+col+h*half_cols,partition,half_cols,R,N,R,
                                (asc_store_l2_cache_mode)0,(asc_unit_flag_mode)0,
                                (asc_quant_mode)16,(asc_relu_pre_mode)0,0,1,0,0);
                            asc_sync_notify(PIPE_FIX,PIPE_M,(event_t)h);
                        }
                    }
                } else {
                    asc_mmad(out,l,r,R,BlockK,live,(asc_unit_flag_mode)0,true,false,false);
                }
                asc_unlock(PIPE_M,slot,ASC_LOCK_BLOCK);
            }
""",
}


@functools.lru_cache(maxsize=24)
def _stream(m, n, k, ta, tb, bias, r, c, d, depth, window, schedule="edge_slice"):
    prelude = _PANEL_HEAD + _PANEL_SCHEDULES[schedule] + _PANEL_DRAIN
    assert m % r == n % c == k % d == 0
    args = (m, n, k, r, c, d, depth, int(ta), int(tb), int(bias), window)
    name = "stream_projection<" + ",".join(map(str, args)) + ">"
    capacity = (r + c) * d * depth + (n if bias else 0)
    banks = 2 if r * c <= 32768 else 1
    shape_a = (k, m) if ta else (m, k)
    shape_b = (n, k) if tb else (k, n)
    dt = "bfloat16"

    @T.prim_func
    def main(
        x: T.Tensor(shape_a, dt),
        wt: T.Tensor(shape_b, dt),
        offset: T.Tensor((n,), dt) if bias else None,
        y: T.Tensor((m, n), dt),
    ):
        with T.Kernel(32, prelude=prelude) as core:
            work = T.alloc_l1((capacity,), dt)
            acc = T.alloc_l0c((banks, r, c), "float32")
            T.call_extern(
                "handle",
                name,
                T.address_of(x[0, 0]),
                T.address_of(wt[0, 0]),
                T.address_of(offset[0]) if bias else T.address_of(x[0, 0]),
                T.address_of(y[0, 0]),
                T.address_of(work[0]),
                T.address_of(acc[0, 0, 0]),
                core,
            )

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=[3 if bias else 2],
        pass_configs={"tl.enable_fast_math": False},
    )
