"""Portable W8A8 NT GEMM for Ascend 950.

A persistent mixed block owns each output tile. The Cube accumulates INT32,
then one or two Vector cores consume it in UB and apply both scales. The
launch scales with the available Cube/Vector pairs, including boards with
fewer than 32 Cube cores.
"""

import tilelang.ascend.language as T

from tileops._kernels.kernel_base import Compilation


def _tile(m, n, k, batches, cores):
    if m <= 16 and batches == 1 and k >= 1024 and k % 512 == 0:
        width = min(256, max(64, (n + cores * 64 - 1) // (cores * 64) * 64))
        if m == 1 and width == 192 and n % 256 == 0 and k >= 4096:
            width = 256
        return 16, width, 128
    if m >= 128 and m % 128 == 0 and k >= 1024 and k % 256 == 0 and n >= 1024:
        # Pick a tile that minimizes idle cores in the last wave.
        def cost(bm, bn):
            tiles = batches * ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
            waves = (tiles + cores - 1) // cores
            work = waves * (bm * bn + 16 * (bm + bn))
            # Wide rows amortize a 256-row L0C transfer. Short column
            # blocks need extra vector masks and unused UB lanes.
            if bm == 256 and bn == 256:
                work *= 1.08
            if bn == 224 and tiles % cores:
                work *= 1.06
            if bn == 160:
                work *= 1.10
            return work

        best = (128, 256)
        for bm, bn in [(256, 256), (256, 224), (256, 160), (160, 256)]:
            if bm > m or (bm == 160 and (n > 2560 or batches > 1)) or (bm == 256 and m % 256):
                continue
            if cost(bm, bn) < cost(*best):
                best = (bm, bn)
        return best[0], best[1], 128
    configs = []
    for bm in (16, 32, 64, 96, 128):
        for bn in (64, 128, 192, 256):
            if bm * bn > 32768 or (m % bm and bm * bn > 16384):
                continue
            total = batches * ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
            waves = (total + cores - 1) // cores
            cost = waves * (bm * bn + 80 * (bm + bn) + 2048)
            configs.append((cost, bm, bn))
    _, bm, bn = min(configs)
    bk = 256 if max(bm, bn) <= 128 and k >= 256 else 128
    return bm, bn, bk


def nt_compilation(
    m, n, k, dtype, token, channel, bias_dtype, cores, batches=1, scale_dtype="float32"
):
    """Build the mixed kernel and return its padded output row count."""
    # When only the final M tile is short, the two vector cores can
    # still share the epilogue. The caller slices away the padded rows.
    pad_rows = not token and batches == 1 and m >= 128 and m % 128 >= 96
    physical_m = (m + 127) // 128 * 128 if pad_rows else m
    bm, bn, bk = _tile(physical_m, n, k, batches, cores)
    # For stacked, nonuniform tiles avoid a short final column when an
    # aligned divisor can cover the same rows with full-panel transfers.
    if (
        batches > 1
        and bm < 128
        and m >= 128
        and m % bm == 0
        and k >= 1024
        and k % 256 == 0
        and n % bn
    ):
        exact = [w for w in (128, 192, 256) if w <= bn and n % w == 0]
        if exact:

            def issued(w):
                jobs = batches * (m // bm) * (n // w)
                return ((jobs + cores - 1) // cores) * w

            bn = min(exact, key=lambda w: (issued(w), -w))
    # Repartition a short final row of column tiles over idle Cube cores.
    # Use a static L0B pitch for each width, even when GM needs a tail mask.
    rem = batches * (physical_m // 128) * (n // 256) % cores
    narrow = ((rem * 256 + cores * 32 - 1) // (cores * 32)) * 32
    if n < 3072:
        narrow = max(narrow, 128)
    split = (
        physical_m >= 128
        and physical_m % 128 == 0
        and n >= 2048
        and n % 256 == 0
        and k >= 1024
        and k % 256 == 0
        and 0 < rem <= n // 256
        and 64 <= narrow <= 160
    )
    if split:
        bm, bn, bk = 128, 256, 128
    if bm == 160:
        if token or batches > 1:
            bm = 128
        else:
            physical_m = (m + bm - 1) // bm * bm
    compact = (
        pad_rows
        and k >= 1024
        and k % 256 == 0
        and n % 256 == 0
        and ((m + 143) // 144) * (n // 256) % cores == 0
        and ((m + 143) // 144) * 144 < physical_m
    )
    if compact:
        physical_m = ((m + 143) // 144) * 144
        split = False
        bm, bn, bk = 144, 256, 128
    odd_short = (
        not split and physical_m % 128 == 0 and n % 256 == 0 and 256 <= k < 1024 and k % 128 != 0
    )
    if odd_short:
        bm, bn, bk = 128, 256, 128
    # For single-wave irregular shapes, partition the rectangle using all
    # cores. Balance partial M and N work before scheduling the K pipeline.
    one_wave = False
    if (
        not split
        and not token
        and not pad_rows
        and batches == 1
        and 64 <= m < 640
        and m % 16 != 0
        and n >= 512
        and n % 256 == 0
        and k >= 1024
        and k % 256 == 0
    ):
        choices = []
        for height in range(32, 129, 16):
            row_tiles = (m + height - 1) // height
            available = cores // row_tiles
            if not available:
                continue
            span = max(64, (n + available * 32 - 1) // (available * 32) * 32)
            if span <= 256:
                choices.append((height * span + 32 * (height + span), height, span))
        if choices:
            _, bm, bn = min(choices)
            physical_m = (m + bm - 1) // bm * bm
            bk = 128
            one_wave = True
    # A full short K panel fits in L0. Keep each small row tile on one AIV.
    micro = (
        m <= 32
        and 32 <= k <= 256
        and k % 32 == 0
        and n % 128 == 0
        and batches * ((m + 15) // 16) * (n // 128) <= cores
    )
    if micro:
        bm, bn, bk = 16, 128, k
    mt, nt, kt = (m + bm - 1) // bm, (n + bn - 1) // bn, (k + bk - 1) // bk
    # Reuse each L1 fetch across two or four L0 chunks. Keep short K
    # and partial panels on the one-step path.
    panel = 512 if k % 512 == 0 and k >= 1024 and m >= 32 else bk
    if panel == bk and bk == 128 and k % 384 == 0 and k >= 1536 and m >= 128:
        panel = 384
    bulk = (
        m >= 128 and n >= 1024 and k >= 1024 and k % 256 == 0 and bk == 128 and physical_m % bm == 0
    )
    if bulk or compact or m <= 16 and k >= 1024 and k % 512 == 0 and bk == 128:
        panel = 256
    decode = m < 16 and batches == 1 and k >= 4096 and k % 512 == 0
    gemm_m = m if decode else bm
    rotation = 1 if decode else ((4 if n < 4096 else 2) if bulk else 0)
    wide = bulk and bm == 128 and n >= 8192
    pair_rows = wide and not split and (m // bm) % 2 == 0 and mt % 2 == 0
    # Traverse all M tiles of a column band before fetching new weights.
    band_cols = max(1, cores // 2)
    stripe = pair_rows and batches == 1 and nt % band_cols == 0
    stages = 4 if split or wide else (3 if bulk or decode else 2)
    if odd_short:
        bk, panel, stages, rotation = 96, 192, 3, 0
    deep = bulk and bm == 128 and bn == 256 and m >= 2048 and n <= 8192
    deep = deep or (split and n <= 8192) or (bulk and n < 4096 and bm == 128 and bn == 256)
    if deep:
        stages = 5
    if one_wave:
        bk, panel, stages, rotation = 128, 256, 4, 1
    if deep and not split and n < 4096:
        rotation = 1
    if compact:
        rotation, stages = 4, 4
    if n % 256:
        rotation = 2 if bulk else 0
    store_hint = "NOTALLOC_CI" if bulk and not n % 256 else "NORMAL_FV"
    # Feed the wide projection in shorter L0 chunks to overlap loads.
    inner_stages = 2
    if wide and bn == 256:
        bk = 64
        if split:
            inner_stages = 4
    elif split and n < 3072 and k <= 2048:
        bk, inner_stages = 64, 3
    if decode and bn < 256:
        stages = 4
    steps = panel // bk
    panels = (k + panel - 1) // panel
    tiles = batches * mt * nt
    normal = tiles - rem if split else tiles
    width = narrow if split else bn
    jobs = normal + ((rem * bn + width - 1) // width if split else 0)
    # Cover complete column bands first. If every M block has the
    # same remainder, strip-mine those final columns over all cores.
    bands = (
        split
        and wide
        and batches == 1
        and mt % 2 == 0
        and mt <= cores
        and rem % mt == 0
        and nt > rem // mt
    )
    full = nt
    if bands:
        left = rem // mt
        full = nt - left
        width = ((left * bn + (cores // mt) * 32 - 1) // ((cores // mt) * 32)) * 32
        jobs = normal + ((left * bn + width - 1) // width) * mt
    # A single row can split into more tasks than the original grid.
    # Size the launch after partitioning to use the idle cores.
    # Spread the complete batches over the cores before subdividing
    # the columns of the final batch. Tail jobs still map to its last tile.
    interleave = split and mt == 1 and batches > 1 and rem == nt
    blocks = min(cores, jobs)
    dual = not micro and physical_m % bm == 0
    rows = bm // 2 if dual else bm
    bp = (bn + 63) // 64 * 64
    has_bias = bias_dtype is not None
    bias_type = bias_dtype or dtype
    sa = m if token else 1
    sb = n if channel else 1

    @T.prim_func
    def quantized(
        A: T.Tensor((batches, m, k), "int8"),
        B: T.Tensor((batches, n, k), "int8"),
        Token: T.Tensor((sa,), "float32"),
        Scale: T.Tensor((sb,), scale_dtype),
        Bias: T.Tensor((n,), bias_type) if has_bias else None,
        Y: T.Tensor((batches, physical_m, n), dtype),
    ):
        T.func_attr({"tilelang_callee_allocated_outputs": 0})
        with T.MixedKernel(blocks, sids=2 if dual else 1) as (core, sid):
            a = T.alloc_l1((bm, panel), "int8")
            b = T.alloc_l1((bn, panel), "int8")
            a0 = T.alloc_l0a((bm, bk), "int8")
            b0 = T.alloc_l0b((bn, bk), "int8")
            if steps > 1:
                T.annotate_buffer_versions(
                    {a: stages, b: stages, a0: inner_stages, b0: inner_stages}
                )
            c = T.alloc_l0c((bm, bn), "int32")
            if bm * bn > 32768:
                T.annotate_buffer_versions({c: 1})
            acc = T.alloc_shared((rows, bp), "int32")
            out = T.alloc_shared((rows, bp), dtype)
            sc = T.alloc_shared((bp,), scale_dtype)
            tok = T.alloc_shared((rows if token else 8,), "float32")
            if has_bias:
                bias = T.alloc_shared((bp,), bias_type)
            pipe = bulk and bm <= 128 and tiles > cores
            if pipe:
                T.annotate_buffer_versions({c: 2, acc: 2, out: 2, sc: 2})
            for job in T.Persistent(
                [jobs],
                blocks,
                core,
                group_size=1,
                num_stages=2 if pipe else 0,
                annotations={"multi_buffer_eligible": [c]} if pipe else {},
            ):
                if interleave:
                    tile = T.Select(
                        job < normal, job % (batches - 1) * nt + job // (batches - 1), tiles - 1
                    )
                else:
                    tile = T.min(job, tiles - 1) if split else job
                batch_idx = tile // (mt * nt)
                if bands:
                    i = (
                        T.Select(job < normal, job // (2 * full) * 2 + job % 2, (job - normal) % mt)
                        * bm
                    )
                elif stripe:
                    i = (tile // (2 * band_cols) * 2 + tile % 2) % mt * bm
                elif pair_rows:
                    i = (tile // (2 * nt) * 2 + tile % 2) % mt * bm
                else:
                    i = tile // nt % mt * bm
                if bands:
                    j = T.Select(
                        job < normal, job // 2 % full * bn, full * bn + (job - normal) // mt * width
                    )
                    jn = T.min(n - j, T.Select(job < normal, bn, width))
                elif split:
                    j = T.Select(
                        job < normal, tile % nt * bn, n - rem * bn + (job - normal) * width
                    )
                    jn = T.min(n - j, T.Select(job < normal, bn, width))
                else:
                    if stripe:
                        j = (tile // (mt * band_cols) * band_cols + tile // 2 % band_cols) * bn
                    else:
                        j = tile // 2 % nt * bn if pair_rows else tile % nt * bn
                    jn = T.min(n - j, bn)
                im = T.min(m - i, bm)
                if channel:
                    T.copy(Scale[j : j + jn], sc[:jn])
                else:
                    T.copy(Scale[:], sc[:1])
                if has_bias:
                    T.copy(Bias[j : j + jn], bias[:jn])
                if not token:
                    T.copy(Token[:], tok[:1])
                elif dual:
                    T.dual_copy(Token[i : i + bm], tok)
                else:
                    T.copy(Token[i : i + im], tok[:im])
                if steps > 1:
                    for p in T.Pipelined(
                        panels, num_stages=stages, annotations={"enable_offset": True}
                    ):
                        with T.Stage(0):
                            depth = (
                                (p + (core // 2 * 4 if bands else core * rotation)) % panels
                            ) * panel
                            if split:
                                T.copy(
                                    B[batch_idx, j : j + jn, depth : depth + panel],
                                    b[:jn, :],
                                    l2_cache_ctrl="NORMAL_FV",
                                )
                            else:
                                T.copy(B[batch_idx, j, depth], b, l2_cache_ctrl="NORMAL_FV")
                            T.copy(
                                A[
                                    batch_idx,
                                    i,
                                    ((p + (core // 2 * 4 if bands else core * rotation)) % panels)
                                    * panel,
                                ],
                                a,
                                l2_cache_ctrl="NORMAL_FV",
                            )
                        with T.Stage(3 if deep else stages - 1):
                            for sub in T.Pipelined(steps, num_stages=inner_stages):
                                T.copy(a[:, sub * bk : (sub + 1) * bk], a0)
                                if split:
                                    if job < normal:
                                        T.copy(b[:, sub * bk : (sub + 1) * bk], b0)
                                    else:
                                        T.copy(b[:width, sub * bk : (sub + 1) * bk], b0[:width, :])
                                    pitch = T.Select(job < normal, bn, width)
                                    T.gemm(
                                        a0,
                                        b0[:pitch, :],
                                        c[:, :pitch],
                                        transpose_B=True,
                                        clear_accum=(p == 0) & (sub == 0),
                                        unit_flag_ctrl=0
                                        if wide
                                        else T.Select((p == panels - 1) & (sub == steps - 1), 3, 2),
                                    )
                                else:
                                    T.copy(b[:, sub * bk : (sub + 1) * bk], b0)
                                    T.gemm(
                                        a0[:gemm_m, :],
                                        b0,
                                        c[:gemm_m, :],
                                        transpose_B=True,
                                        clear_accum=(p == 0) & (sub == 0),
                                        unit_flag_ctrl=T.Select(
                                            (p == panels - 1) & (sub == steps - 1), 3, 2
                                        ),
                                    )
                else:
                    for t in (
                        T.Unroll(kt, explicit=True) if micro else T.Pipelined(kt, num_stages=2)
                    ):
                        T.copy(A[batch_idx, i, t * bk], a)
                        T.copy(B[batch_idx, j, t * bk], b)
                        T.copy(a, a0)
                        T.copy(b, b0)
                        valid_k = T.min(bk, (k + 31) // 32 * 32 - t * bk)
                        T.gemm(
                            a0[:, :valid_k],
                            b0[:, :valid_k],
                            c,
                            transpose_B=True,
                            clear_accum=t == 0,
                            unit_flag_ctrl=T.Select(t == kt - 1, 3, 2),
                        )
                if dual:
                    if split:
                        cw = T.Select(job < normal, bn, width)
                        T.dual_copy(c[:, :cw], acc[:, :cw], unit_flag_ctrl=0 if wide else 3)
                    else:
                        T.dual_copy(c, acc[:, :bn], unit_flag_ctrl=3)
                else:
                    if decode:
                        T.copy(c[:m, :], acc[:m, :bn], unit_flag_ctrl=3)
                    else:
                        T.copy(c, acc[:, :bn], unit_flag_ctrl=0 if split else 3)
                with T.SimdVF():
                    for q in (
                        T.serial((jn + 63) // 64)
                        if split and not wide
                        else T.Unroll(bp // 64, explicit=True)
                    ):
                        col = q * 64
                        if scale_dtype == "bfloat16":
                            if not channel:
                                sr = T.simd.vld(sc[0], dist="BRC_B16")
                            else:
                                sr = T.simd.vld(sc[col], dist="UNPK_B16")
                            scale = T.simd.vcvt(sr, "float32", part=0)
                        elif not channel:
                            scale = T.simd.vld(sc[0], dist="BRC_B32")
                        else:
                            scale = T.simd.vld(sc[col])
                        if has_bias:
                            if bias_type == "int32":
                                bias_v = T.simd.vld(bias[col])
                            else:
                                half_bias = T.simd.vld(bias[col], dist="UNPK_B16")
                                bias_v = T.simd.vcvt(half_bias, "float32", part=0)
                        for r in T.serial(m if decode else rows):
                            value = T.simd.vld(acc[r, col])
                            if has_bias and bias_type == "int32":
                                value = T.simd.vadd(value, bias_v)
                            row_scale = T.simd.vld(tok[r if token else 0], dist="BRC_B32")
                            y = T.simd.vmul(T.simd.vcvt(value, "float32"), row_scale)
                            y = T.simd.vmul(y, scale)
                            if has_bias and bias_type != "int32":
                                y = T.simd.vadd(y, bias_v)
                            T.simd.vsts(out[r, col], T.simd.vcvt(y, dtype), dist="PK_B32")
                if dual:
                    T.dual_copy(
                        out[:, :jn], Y[batch_idx, i : i + bm, j : j + jn], l2_cache_ctrl=store_hint
                    )
                else:
                    T.copy(out[:im, :jn], Y[batch_idx, i : i + im, j : j + jn])

    return Compilation(quantized, pass_configs={"tl.enable_fast_math": False}), physical_m


def make_quantized(
    m, n, k, dtype, per_token, per_channel, bias_dtype, cores, batches=1, scale_dtype="float32"
):
    """Compile a projection. The caller owns the kernel for its call specialization.

    Stacked projections share the scales and bias. An integer bias belongs to
    the accumulator, whereas an output-precision bias follows both scales.
    """
    plan, physical_m = nt_compilation(
        m, n, k, dtype, per_token, per_channel, bias_dtype, cores, batches, scale_dtype
    )
    compiled = plan.build()

    def project(a, b, scale_a, scale_b, bias=None):
        args = (a.view(batches, m, k), b.view(batches, n, k), scale_a.view(-1), scale_b.view(-1))
        out = compiled(*args) if bias is None else compiled(*args, bias)
        visible = out[:, :m] if physical_m != m else out
        return visible.view(*a.shape[:-1], n)

    return project
