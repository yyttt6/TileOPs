"""Prepare QSA queries and the key completing each four-token block on Ascend."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T

from tileops._kernels.attention.call_spec import BlockIndexPrepareFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._registry import register_kernel_type


@lru_cache(maxsize=64)
def _prepare(batch, heads, capacity, positions_count, rotary, table_dtype, eps, threads):
    jobs = batch * (heads + 1)
    grid = min(64, jobs)
    half = rotary // 2
    bf = "bfloat16"

    @T.prim_func
    def main(
        q: T.Tensor((batch, heads, 128), bf),
        raw_key: T.Tensor((batch, 128), bf),
        q_weight: T.Tensor((128,), bf),
        k_weight: T.Tensor((128,), bf),
        positions: T.Tensor((batch,), "int64"),
        cos_sin: T.Tensor((positions_count, rotary), table_dtype),
        raw_ring: T.Tensor((batch, 4, 128), bf),
        block_keys: T.Tensor((batch, capacity, 128), bf),
        query: T.Tensor((batch, heads, 128), bf),
        starts: T.Tensor((batch, 1), "int32"),
        ends: T.Tensor((batch, 1), "int32"),
        tail: T.Tensor((batch, 1), "int32"),
    ):
        with T.Kernel(grid) as bx:
            source = T.alloc_shared((128,), bf)
            weight = T.alloc_shared((128,), bf)
            norm = T.alloc_shared((128,), bf)
            out = T.alloc_shared((128,), bf)
            prior = T.alloc_shared((3, 128), bf)
            table = T.alloc_shared((rotary,), table_dtype)
            for job in T.serial(bx, jobs, grid):
                b = job // (heads + 1)
                head = job % (heads + 1)
                pos = positions[b]
                slot = T.cast(pos % 4, "int32")
                if head == heads:
                    # The sole writer reads the current token from the input so the
                    # pooled row is independent of the order of the ring DMA.
                    T.copy(raw_key[b, :], source)
                    T.copy(source, raw_ring[b, slot, :])
                    with T.SimtVF(threads=32):
                        for i in T.Parallel(1):
                            end = T.cast((pos + 1) // 4, "int32")
                            starts[b, i] = 0
                            ends[b, i] = end
                            tail[b, i] = T.if_then_else(slot == 3, -1, end)
                    if slot == 3:
                        T.copy(raw_ring[b, :3, :], prior)
                        T.copy(k_weight, weight)
                        T.copy(cos_sin[pos - 3, :], table)
                        with T.SimtVF(threads=threads):
                            for i in T.Parallel(128):
                                even = T.cast(prior[0, i], "float32") + T.cast(
                                    prior[2, i], "float32"
                                )
                                odd = T.cast(prior[1, i], "float32") + T.cast(source[i], "float32")
                                source[i] = T.cast((even + odd) * 0.25, bf)
                else:
                    T.copy(q[b, head, :], source)
                    T.copy(q_weight, weight)
                    T.copy(cos_sin[pos, :], table)
                if (head < heads) or (slot == 3):
                    with T.SimtVF(threads=threads):
                        xf = T.alloc_fragment((1, 128), "float32")
                        sum_sq = T.alloc_reducer((1,), "float32", op="sum")
                        T.reducer_init(sum_sq)
                        for row, i in T.Parallel(1, 128):
                            xf[row, i] = T.cast(source[i], "float32")
                            T.reducer_update(sum_sq[row], xf[row, i] * xf[row, i])
                        inv = T.alloc_fragment((1,), "float32")
                        T.finalize_reducer(sum_sq, inv)
                        for row in T.Parallel(1):
                            inv[row] = T.rsqrt(inv[row] * (1.0 / 128) + eps)
                        for row, i in T.Parallel(1, 128):
                            w = T.cast(weight[i], "float32") + 1.0
                            norm[i] = T.cast(xf[row, i] * inv[row] * w, bf)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(128):
                            if i < rotary:
                                j = T.if_then_else(i < half, i + half, i - half)
                                a = T.cast(norm[i], "float32")
                                other = T.cast(norm[j], "float32")
                                c = T.cast(table[i % half], bf)
                                s = T.cast(table[half + i % half], bf)
                                first = T.cast(a * T.cast(c, "float32"), bf)
                                second = T.cast(other * T.cast(s, "float32"), bf)
                                out[i] = T.cast(first, "float32") + T.if_then_else(
                                    i < half, -T.cast(second, "float32"), T.cast(second, "float32")
                                )
                            else:
                                out[i] = norm[i]
                    if head == heads:
                        if capacity > 0:
                            T.copy(out, block_keys[b, pos // 4, :])
                    else:
                        T.copy(out, query[b, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[8, 9, 10, 11])


class AscendBlockIndexPrepareKernel(Kernel, BlockIndexPrepareFwdInterface):
    devices = frozenset({"npu"})

    @classmethod
    def refusal(cls, call):
        if call.dim != 128 or call.ratio != 4:
            return "requires width 128 and four ring slots"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, q, raw_key, q_weight, k_weight, positions, cos_sin, raw_ring, block_keys):
        c = self.call
        program = _prepare(
            q.shape[0],
            c.heads,
            block_keys.shape[1],
            cos_sin.shape[0],
            c.rotary_dim,
            self.dtype_to_str(c.table_dtype),
            c.eps,
            128,
        )
        return program(q, raw_key, q_weight, k_weight, positions, cos_sin, raw_ring, block_keys)


register_kernel_type("BlockIndexPrepareFwdOp", "ascend", AscendBlockIndexPrepareKernel)
