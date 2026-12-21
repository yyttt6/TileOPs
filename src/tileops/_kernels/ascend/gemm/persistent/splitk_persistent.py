"""Split-K persistent GEMM for small-M, deep-K shapes on Ascend 950."""

import tilelang
import tilelang.ascend.language as T

_CONFIGS = {
    (96, 2112, 7168): {
        "block_m": 96,
        "block_n": 272,
        "block_k": 128,
        "stages": 3,
        "split_k": 4,
        "reduce_vec": 256,
    },
    (128, 4096, 12288): {
        "block_m": 128,
        "block_n": 512,
        "block_k": 128,
        "stages": 3,
        "split_k": 4,
        "reduce_vec": 1024,
    },
}


def compile_kernel(m: int, n: int, k: int, trans_b: bool, dtype: str, *, cube_cores: int = 32):
    """Compile the two-stage split-K BF16 NT schedule serving ``(m, n, k)``."""
    if not trans_b or dtype != "bfloat16":
        raise ValueError(f"splitk_persistent serves bfloat16 NT only, got {dtype}, {trans_b}")
    if cube_cores in (32, 36) and (m, n, k) in ((96, 2112, 7168), (128, 2112, 7168)):
        # Eight or nine column tiles times four K slices fill the board in one wave.
        # Reduce four FP32 partials at once, including any final short chunk.
        bm, bn, bk, stages, sk, rvec = (
            m,
            (240 if cube_cores == 36 else 272),
            128,
            4,
            4,
            (4096 if cube_cores == 36 else 4224),
        )
        cubes, vectors = cube_cores, 2 * cube_cores
    else:
        cubes, vectors = 32, 64
        cfg = _CONFIGS[m, n, k]
        bm = cfg["block_m"]
        bn = cfg["block_n"]
        bk = cfg["block_k"]
        stages = cfg["stages"]
        sk = cfg["split_k"]
        rvec = cfg["reduce_vec"]
    vector_weights = cube_cores == 32 and (m, n, k) == (128, 4096, 12288)
    if vector_weights:
        rvec = 4096
    if m > bm or k % (sk * bk) != 0 or sk not in (2, 4):
        raise ValueError(f"invalid split-K geometry for ({m}, {n}, {k})")
    if 2 * (bm + bn) * bk * stages > 512 * 1024:
        raise ValueError("L1 operand versions exceed the 512 KiB capacity")
    if 4 * bm * bn > 256 * 1024:
        raise ValueError("FP32 accumulator exceeds the 256 KiB L0C capacity")

    n_tiles = (n + bn - 1) // bn
    k_per_split = k // sk
    k_tiles = k_per_split // bk
    total = n_tiles * sk
    grid = min(cubes, total)
    mn = m * n
    nblk = (mn + rvec - 1) // rvec

    @T.prim_func
    def stage1(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        P: T.Tensor((sk, m, n), "float32"),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(grid) as bx:
            acc = T.alloc_l0c((bm, bn), "float32")
            a_l1 = T.alloc_l1((bm, bk), dtype)
            b_l1 = T.alloc_l1((bn, bk), dtype)
            T.annotate_buffer_versions({a_l1: stages, b_l1: stages})
            for tile_idx in T.Persistent([total], grid, bx):
                s = tile_idx // n_tiles
                nt = tile_idx % n_tiles
                ni = nt * bn
                an = T.min(bn, n - ni)
                k0 = s * k_per_split
                for kt in T.Pipelined(k_tiles, num_stages=stages):
                    ks = k0 + kt * bk
                    T.copy(A[0:m, ks : ks + bk], a_l1[:m, :])
                    T.copy(
                        B[ni : ni + an, ks : ks + bk],
                        b_l1[:an, :],
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    T.gemm(
                        a_l1,
                        b_l1,
                        acc,
                        transpose_B=True,
                        clear_accum=(kt == 0),
                        unit_flag_ctrl=T.Select(kt == k_tiles - 1, 3, 2),
                    )
                T.copy(acc[:m, :an], P[s, 0:m, ni : ni + an], unit_flag_ctrl=3)

    @T.prim_func
    def stage2(
        P: T.Tensor((sk, mn), "float32"),
        D: T.Tensor((mn,), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.Kernel(vectors) as bx:
            p_ub = T.alloc_shared((sk, rvec), "float32")
            o_ub = T.alloc_shared((rvec,), dtype)
            T.annotate_buffer_versions({p_ub: 2, o_ub: 2})
            for idx in T.Persistent([nblk], vectors, bx, num_stages=2):
                off = idx * rvec
                cnt = T.min(rvec, mn - off)
                for s in T.unroll(sk, explicit=True):
                    T.copy(P[s, off : off + cnt], p_ub[s, :cnt])
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for part in T.serial(rvec // 64):
                        po = part * 64
                        if sk == 2:
                            s01 = T.simd.vadd(
                                T.simd.vld(p_ub[0, po]), T.simd.vld(p_ub[1, po]), mask
                            )
                            T.simd.vsts(o_ub[po], T.simd.vcvt(s01, dtype), mask, dist="PK_B32")
                        else:
                            s01 = T.simd.vadd(
                                T.simd.vld(p_ub[0, po]), T.simd.vld(p_ub[1, po]), mask
                            )
                            s23 = T.simd.vadd(
                                T.simd.vld(p_ub[2, po]), T.simd.vld(p_ub[3, po]), mask
                            )
                            T.simd.vsts(
                                o_ub[po],
                                T.simd.vcvt(T.simd.vadd(s01, s23, mask), dtype),
                                mask,
                                dist="PK_B32",
                            )
                T.copy(o_ub[:cnt], D[off : off + cnt])

    if vector_weights:
        from tileops._kernels.ascend.gemm.persistent.swizzled_persistent import compile_vector_nt

        f1 = compile_vector_nt(m, n, k, bn, stages, 2, 1, 1, "NORMAL_LV", split_k=sk)
    else:
        f1 = tilelang.compile(
            stage1, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
        )
    f2 = tilelang.compile(
        stage2, target="ascend", out_idx=-1, pass_configs={"tl.enable_fast_math": False}
    )

    def run(a, b):
        return f2(f1(a, b).view(sk, mn)).view(m, n)

    return run
