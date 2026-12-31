from functools import lru_cache
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.ascend.attention._mha_query_lanes import FwdTiling, flash_attention_fwd
from tileops._kernels.attention.call_spec import DenseMHACall, DenseMHAFwdInterface
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.backend._registry import register_kernel_type


def _merge_partials(q_len, kv_len, cores):
    S = T.simd
    rows, dim, tile = 64, 128, 128
    q_tiles = T.ceildiv(q_len, tile)
    kv_tiles = kv_len // tile
    tasks = q_tiles * kv_tiles
    # The binder cannot recover q_len from the padded workspace extent.
    partial_rows = (
        T.dynamic("partial_rows") if not isinstance(q_len, int) else (q_tiles + cores - 1) * tile
    )

    @T.prim_func
    def merge(
        P: T.Buffer((partial_rows, dim), "float32"),
        LSE: T.Buffer((partial_rows,), "float32"),
        K: T.Buffer((kv_len, dim), "bfloat16"),
        O: T.Buffer((q_len, dim), "float32"),
    ):
        with T.Kernel(T.ceildiv(q_len, rows)) as bx:
            accum = T.alloc_shared((rows, dim), "float32")
            part = T.alloc_shared((rows, dim), "float32")
            merged_lse = T.alloc_shared((rows,), "float32")
            part_lse = T.alloc_shared((rows,), "float32")
            mt = bx // 2
            first = ((mt * kv_tiles + 1) * cores - 1) // tasks
            last = ((mt + 1) * kv_tiles * cores - 1) // tasks
            start = (mt + first) * tile + bx % 2 * rows
            T.copy(P[start : start + rows, 0:dim], accum)
            # Each core owns at least one Q tile's worth of KV blocks, so
            # a tile can span at most two consecutive cores.
            if first != last:
                step = start + tile
                T.copy(P[step : step + rows, 0:dim], part)
                T.copy(LSE[start : start + rows], merged_lse)
                T.copy(LSE[step : step + rows], part_lse)
                with T.SimdVF():
                    mask = S.pset(32)
                    a = S.vld(merged_lse[0])
                    b = S.vld(part_lse[0])
                    common = S.vmax(a, b, mask)
                    wa = S.vexpdif(a, common, mask)
                    wb = S.vexpdif(b, common, mask)
                    S.vsts(part_lse[0], S.vdiv(wb, S.vadd(wa, wb, mask), mask), mask)
                    S.mem_bar("VST_VLD")
                    for r in range(rows):
                        weight = S.vld(part_lse[r], "BRC_B32")
                        for c in range(0, dim, rows):
                            previous = S.vld(accum[r, c])
                            delta = S.vsub(S.vld(part[r, c]), previous, mask)
                            S.vsts(
                                accum[r, c],
                                S.vadd(previous, S.vmul(weight, delta, mask), mask),
                                mask,
                            )
            T.copy(accum, O[bx * rows : (bx + 1) * rows, 0:dim])

    return merge


# Matrix and vector work retain the two-stage pipeline. The third L1
# slot lets the next K/V transfer start before the older tile is retired.
_TRIPLE_BUFFER_SHAPES = frozenset(
    {
        (4096, 4096),
        (8192, 16384),
        (32768, 32768),
        (65536, 65536),
    }
)


def _kv_slots(q_len, kv_len, cores, split):
    # A 56 by 56 tile grid gives each core exactly 98 key visits.
    # Keep the third K/V load in flight across split boundaries.
    if cores == 32 and split and (q_len, kv_len) == (7168, 7168):
        return 3
    if cores == 32 and not split and (q_len, kv_len) in _TRIPLE_BUFFER_SHAPES:
        return 3
    return 2


@lru_cache(maxsize=32)
def _compile_mha(q_len, kv_len, num_blocks):
    """Build a launcher with a direct path and a balanced split-KV path."""
    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["-fno-jump-tables"],
    }
    q_dim = T.dynamic("q_len") if q_len is None else q_len
    kv_dim = T.dynamic("kv_len") if kv_len is None else kv_len

    @lru_cache(maxsize=None)
    def compile_path(cores, split):
        kv_slots = _kv_slots(q_len, kv_len, cores, split)
        program = flash_attention_fwd(
            q_dim,
            kv_dim,
            out_dtype="float32",
            num_blocks=cores,
            tiling=FwdTiling(num_stages=2, kv_slots=kv_slots),
            split_kv=split,
        )
        forward = tilelang.compile(
            program, out_idx=None if split else -1, target="ascend", pass_configs=pass_configs
        )
        merge = (
            tilelang.compile(
                _merge_partials(q_dim, kv_dim, cores), target="ascend", pass_configs=pass_configs
            )
            if split
            else None
        )
        return forward, merge

    def run(Q, K, V):
        if (q_len is not None and Q.shape[0] != q_len) or (
            kv_len is not None and K.shape[0] != kv_len
        ):
            raise ValueError("Input lengths must match the compiled MHA shape")
        if Q.shape[0] < 1 or K.shape[0] < 128 or K.shape[0] % 128:
            raise ValueError(
                "MHA requires a positive Q length and a positive, 128-aligned KV length"
            )
        q_tiles = (Q.shape[0] + 127) // 128
        cores = (
            num_blocks
            if num_blocks is not None
            else torch.npu.get_device_properties(Q.device.index).cube_core_num
        )
        if cores < 1:
            raise ValueError("num_blocks must be positive")
        # One or two KV tiles save less work than the extra merge costs.
        split = q_tiles > cores and q_tiles % cores != 0 and K.shape[0] > 256
        even_static_grid = q_len is not None and q_tiles % cores == 0
        launch_cores = cores if split or even_static_grid else None
        forward, merge = compile_path(launch_cores, split)
        if merge is None:
            return forward(Q, K, V)

        partial_rows = (q_tiles + cores - 1) * 128
        partial = torch.empty((partial_rows, Q.shape[1]), dtype=torch.float32, device=Q.device)
        lse = torch.empty((partial_rows,), dtype=torch.float32, device=Q.device)
        forward(Q, K, V, partial, lse)
        output = torch.empty(Q.shape, dtype=torch.float32, device=Q.device)
        merge(partial, lse, K, output)
        return output

    return run


class AscendDenseMHAKernel(Kernel, DenseMHAFwdInterface):
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def entry_for(cls, call: DenseMHACall) -> Entry:
        index = call.device.index if call.device is not None else None
        return (index,), lambda: cls(device_index=index)

    def forward(self, q, k, v):
        self._require_devices(q=q, k=k, v=v)
        cores = torch.npu.get_device_properties(q.device.index).cube_core_num
        lengths = (None, None) if q.shape[0] % 128 else (q.shape[0], k.shape[0])
        return _compile_mha(*lengths, cores)(q.contiguous(), k.contiguous(), v.contiguous())


register_kernel_type("DenseMHAFwdOp", "ascend", AscendDenseMHAKernel)
