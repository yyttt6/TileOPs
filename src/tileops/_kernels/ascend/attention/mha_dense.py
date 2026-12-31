"""Single-head, noncausal dense prefill and cross-attention on Ascend 950DT.

Q, K and V are BF16 with head size 128. Query length M may have a tail.
KV length N is a positive multiple of 128. Output and accumulation are FP32.
The manifest covers square M=N in {128, 1024, 4096, 7168, 32768, 65536},
rectangular (8192, 16384), and tail (4097, 4096) and (4097, 256).

Use the device's Cube count C (e.g. 28 or 32). An undersubscribed static
grid such as 1024 x 1024 uses 64-row tiles if it still fits in one wave.
Other grids use 128-row tiles. For longer KV with an uneven grid larger than C,
split a flattened query/KV grid across C cores and merge partial rows.
Thus 4096 x 4096 splits on 28 cores but runs directly on 32 cores.

For useful Cube throughput count QK and PV as 512*M*N FLOPs. Short grids
are limited by tile granularity and pipeline startup. On 28 cores, even
the 16 query tiles at 1024 x 1024 can use at most 16/28 of the Cubes
before accounting for softmax and the latency of short KV loops.
"""

from functools import lru_cache
from typing import ClassVar

import tilelang
import tilelang.ascend.language as T
import torch

from tileops._kernels.ascend.attention._mha_query_lanes import (
    SPLIT_OVERHEAD,
    FwdTiling,
    flash_attention_fwd,
)
from tileops._kernels.attention.call_spec import DenseMHACall, DenseMHAFwdInterface
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.backend._registry import register_kernel_type


def _merge_partials(q_len, kv_len, cores):
    S = T.simd
    rows, dim, tile = 64, 128, 128
    q_tiles = T.ceildiv(q_len, tile)
    kv_tiles = kv_len // tile
    span = kv_tiles + SPLIT_OVERHEAD
    tasks = q_tiles * span
    partial_rows = 2 * (cores - 1) * tile

    @T.prim_func
    def merge(
        P: T.Buffer((partial_rows, dim), "float32"),
        LSE: T.Buffer((partial_rows,), "float32"),
        K: T.Buffer((kv_len, dim), "bfloat16"),
        O: T.Buffer((q_len, dim), "float32"),
    ):
        with T.Kernel(2 * (cores - 1)) as bx:
            accum = T.alloc_shared((rows, dim), "float32")
            part = T.alloc_shared((rows, dim), "float32")
            merged_lse = T.alloc_shared((rows,), "float32")
            part_lse = T.alloc_shared((rows,), "float32")
            # Two Vector blocks cover the two halves of a 128-row boundary.
            # Skip cuts at tile boundaries or in the virtual overhead slots.
            boundary = bx // 2
            cut = (boundary + 1) * tasks // cores
            if cut % span > 0 and cut % span < kv_tiles:
                mt = cut // span
                offset = bx % 2 * rows
                start = 2 * boundary * tile + offset
                step = start + tile
                T.copy(P[start : start + rows, 0:dim], accum)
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
                dst = mt * tile + offset
                T.copy(accum, O[dst : dst + rows, 0:dim])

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
    # A 56 by 56 tile grid averages 98 key visits per core.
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
    def compile_path(cores, split, block_q):
        kv_slots = _kv_slots(q_len, kv_len, cores, split)
        program = flash_attention_fwd(
            q_dim,
            kv_dim,
            out_dtype="float32",
            num_blocks=cores,
            tiling=FwdTiling(block_q=block_q, kv_slots=kv_slots),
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
        # Narrowing Q doubles parallelism without adding a second wave.
        # Keep one and two KV tiles on the short-KV path.
        narrow = q_len is not None and 2 * q_tiles <= cores and K.shape[0] > 256
        forward, merge = compile_path(launch_cores, split, 64 if narrow else 128)
        if merge is None:
            return forward(Q, K, V)

        partial_rows = 2 * (cores - 1) * 128
        partial = torch.empty((partial_rows, Q.shape[1]), dtype=torch.float32, device=Q.device)
        lse = torch.empty((partial_rows,), dtype=torch.float32, device=Q.device)
        output = torch.empty(Q.shape, dtype=torch.float32, device=Q.device)
        forward(Q, K, V, partial, lse, output)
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
