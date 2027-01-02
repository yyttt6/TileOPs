"""Batch-order recurrent calls over explicit serving slots and draft tokens."""

import torch


def _read(pool, slots):
    selected = pool.index_select(0, slots.clamp_min(0))
    return selected.masked_fill((slots < 0)[:, None, None, None], 0)


def _write(pool, slots, state):
    valid = (slots >= 0).nonzero().flatten()
    pool.index_copy_(0, slots.index_select(0, valid), state.index_select(0, valid))


def run_pooled(
    dense,
    q,
    k,
    v,
    g,
    beta,
    pool,
    cu,
    cu_cpu,
    a_log,
    dt_bias,
    indices,
    accepted,
    *,
    direct_state_io=False,
):
    """Use the same native recurrence and update only the assigned slots.

    Read the full starting batch before writing any draft. Slots are unique
    across sequences, and a starting slot of -1 suppresses all writes.
    """
    if direct_state_io:
        from tileops._kernels.ascend.linear_attention.pool_io import read_state, write_state
    else:
        read_state, write_state = _read, _write
    slots = indices.long()
    if accepted is None:
        initial = read_state(pool, slots)
        y, final = dense(q, k, v, g, beta, initial, cu, cu_cpu, a_log, dt_bias)
        write_state(pool, slots, final)
        return y, pool

    batch, capacity = slots.shape
    first = slots.gather(1, (accepted.long() - 1)[:, None]).flatten()
    state = read_state(pool, first)
    if cu is None:
        starts = torch.arange(batch, device=q.device, dtype=torch.long) * q.size(1)
        lengths = torch.full_like(starts, q.size(1))
        steps = q.size(1)
    else:
        starts = cu[:-1].long()
        lengths = cu[1:].long() - starts
        steps = capacity
    inputs = tuple(t.flatten(0, 1) for t in (q, k, v, g, beta))
    out = torch.empty_like(inputs[2])
    if out.size(0) == 0:
        return out.view_as(v), pool
    for step in range(steps):
        active = lengths > step
        # Preserve a fixed kernel batch even for ragged prefixes. Finished rows
        # are discarded and never advance their cache or output.
        index = (starts + step).clamp_max(out.size(0) - 1)
        values = tuple(t.index_select(0, index).unsqueeze(1) for t in inputs)
        y, state = dense(*values, state, None, None, a_log, dt_bias)
        live = active.nonzero().flatten()
        out.index_copy_(0, index.index_select(0, live), y[:, 0].index_select(0, live))
        target = slots[:, step].masked_fill((first < 0) | ~active, -1)
        write_state(pool, target, state)
    return out.view_as(v), pool
