"""Transfer whole FP32 state heads for live decode slots."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T


@lru_cache(maxsize=16)
def _transfer_state(capacity, batch, heads, read):
    size = 128 * 128

    @T.prim_func
    def main(
        pool: T.Tensor((capacity, heads, size), "float32"),
        slots: T.Tensor((batch,), "int64"),
        state: T.Tensor((batch, heads, size), "float32"),
    ):
        with T.Kernel(64) as core:
            tile = T.alloc_shared((size,), "float32")
            T.annotate_buffer_versions({tile: 2})
            for step in T.Pipelined(batch * heads // 64, num_stages=2):
                task = step * 64 + core
                row = task // heads
                head = task % heads
                slot = slots[row]
                if read:
                    if slot >= 0:
                        T.copy(pool[slot, head, :], tile)
                    else:
                        T.clear(tile)
                    T.copy(tile, state[row, head, :])
                else:
                    if slot >= 0:
                        T.copy(state[row, head, :], tile)
                        T.copy(tile, pool[slot, head, :])

    return tilelang.compile(main, target="ascend", out_idx=[2] if read else [])


def read_state(pool, slots):
    cap, heads, _, _ = pool.shape
    return _transfer_state(cap, len(slots), heads, True)(pool.flatten(2), slots.contiguous()).view(
        len(slots), heads, 128, 128
    )


def write_state(pool, slots, state):
    cap, heads, _, _ = pool.shape
    _transfer_state(cap, len(slots), heads, False)(
        pool.flatten(2), slots.contiguous(), state.contiguous().flatten(2)
    )
