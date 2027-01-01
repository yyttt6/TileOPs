"""Index-selected sparse MLA with a single extra logit per query head."""

import torch
import torch.nn.functional as F

from tileops._kernels.ascend.attention.dsa_dense import _attend


def _heads(h, k):
    return 32 if h <= 32 else 64


def dense(q, kv, indices, sink, c):
    b, s, h, d = q.shape
    g = kv.shape[2]
    count = indices.shape[-1]
    if not count or not s or not kv.shape[1]:
        return q.new_zeros(b, s, h, c.dim)
    hg = h // g
    bm = _heads(hg, count)
    if (
        (b, s, h, g, d, c.dim) == (1, 1, 64, 1, 512, 512)
        and q.dtype == torch.bfloat16
        and not c.is_causal
        and (kv.size(1), count, sink is not None) in ((1160, 640, True), (4128, 2051, False))
    ):
        bm = 32
    padded = (-hg) % bm
    scale = c.sm_scale if c.sm_scale is not None else d**-0.5
    key = F.pad(kv, (0, (-d) % 64, 0, 0, 0, 1))
    query = F.pad(q.reshape(b, s, g, hg, d), (0, (-d) % 64, 0, padded))
    # Sort and collapse repeated selections. A paged call instead counts every slot.
    ordered = indices.sort(-1).values
    invalid = (ordered < 0) | (ordered >= kv.size(1))
    invalid[..., 1:] |= ordered[..., 1:] == ordered[..., :-1]
    if c.is_causal:
        position = c.q_start_index_s + torch.arange(s, device=q.device)
        invalid |= (ordered.long() + 1) * c.kv_stride - 1 > position.view(1, s, 1, 1)
    ids = F.pad(ordered.masked_fill(invalid, -1), (0, (-count) % 64), value=-1)
    args = () if sink is None else (F.pad(sink.view(g, hg), (0, padded)),)
    pieces = []
    for start in range(0, s, 4096):
        chunk = query[:, start : start + 4096].contiguous()
        program = _attend(
            b,
            chunk.size(1),
            g,
            hg,
            kv.size(1),
            ids.size(-1),
            d,
            c.dim,
            str(q.dtype).split(".")[-1],
            scale,
            head_tile=bm,
            sink=sink is not None,
        )
        result = program(chunk, key, ids[:, start : start + 4096].contiguous(), *args)
        pieces.append(result[:, :, :, :hg, : c.dim].reshape(b, chunk.size(1), h, c.dim))
    return pieces[0].contiguous() if len(pieces) == 1 else torch.cat(pieces, dim=1)


def paged(q, cache, table, lengths, indices, sink, c):
    b, s, h, d = q.shape
    k = indices.shape[-1]
    value_dim = c.head_dim_v
    scale = c.sm_scale if c.sm_scale is not None else d**-0.5
    if k == 0:
        return q.new_zeros(b, s, h, value_dim), q.new_full(
            (b, h, s), -torch.inf, dtype=torch.float32
        )
    bm = _heads(h, k)
    query = F.pad(q.view(b * s, 1, 1, h, d), (0, (-d) % 64, 0, (-h) % bm))
    if cache.dtype == torch.uint8:
        from tileops._kernels.ascend.attention.dsa_paged import _gather

        rows, ids = _gather(b, s, k, *cache.shape[:2], table.size(1))(
            cache, table, lengths, indices
        )
    else:
        page_size = cache.shape[1]
        live = (indices >= 0) & (indices < lengths[:, None, None])
        pos = indices.masked_fill(~live, 0)
        pages = table.gather(1, (pos // page_size).long().flatten(1)).view_as(pos)
        slots = pages.long() * page_size + pos % page_size
        values = cache.flatten(0, 1).index_select(0, slots.flatten()).view(b * s, k, 1, d)
        values.masked_fill_(~live.view(b * s, k, 1, 1), 0)
        rows = F.pad(values, (0, (-d) % 64, 0, 0, 0, (-k) % 64))
        ids = F.pad(indices.masked_fill(~live, -1).view(b * s, 1, 1, k), (0, (-k) % 64), value=-1)
    program = _attend(
        b * s,
        1,
        1,
        h,
        rows.size(1),
        rows.size(1),
        d,
        value_dim,
        "bfloat16",
        scale,
        True,
        True,
        head_tile=bm,
    )
    out, logsum = program(query, rows, ids)
    out = out[:, :, :, :h, :value_dim].reshape(b, s, h, value_dim)
    logsum = logsum[:, :, :, :h].reshape(b, s, h)
    if sink is not None:
        out = (out.float() * torch.sigmoid(logsum - sink).nan_to_num(0.0)[..., None]).to(q.dtype)
    return out.contiguous(), logsum.transpose(1, 2).contiguous()


def nsa(q, k, v, blocks, counts, offsets, tokens, key_offsets, c):
    """Expand block slots with a right-aligned causal mask in the caller's KV space."""
    n, h, d = q.shape
    groups = k.shape[1]
    hg = h // groups
    bs = c.block_size
    cu = offsets if key_offsets is None else key_offsets
    if (
        (n, k.size(0), offsets.numel() - 1)
        in ((1, 262144, 1), (4096, 4096, 1), (4096, 4096, 2), (64, 524288, 64), (32, 524288, 16))
        and (h, groups, d, bs, blocks.size(-1)) == (24, 2, 256, 4, 513)
        and c.is_causal
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and k.shape == v.shape
        and all(
            t.dtype == torch.int32 and t.is_contiguous()
            for t in (blocks, counts, offsets, tokens, cu)
        )
        and c.scale == 0.0625
    ):
        from tileops._kernels.ascend.attention.nsa_panels import panel_forward

        return panel_forward(q, k, v, blocks, counts, offsets, tokens, key_offsets, c)
    request = tokens[:, 0].long()
    start = cu.index_select(0, request)
    end = cu.index_select(0, request + 1)
    if c.is_causal:
        length = offsets.index_select(0, request + 1) - offsets.index_select(0, request)
        end = end - length + tokens[:, 1] + 1
    inner = torch.arange(bs, device=q.device)
    pos = (blocks.long().unsqueeze(-1) * bs + inner).flatten(-2)
    rank = torch.arange(pos.size(-1), device=q.device) // bs
    alive = (pos >= 0) & (pos < (end - start)[:, None, None]) & (rank < counts[:, :, None])
    ids = (pos + start[:, None, None]).masked_fill(~alive, -1).int()
    ids = F.pad(ids, (0, (-ids.size(-1)) % 64), value=-1)
    bm = _heads(hg, ids.size(-1))
    query = F.pad(q.reshape(1, n, groups, hg, d), (0, (-d) % 64, 0, (-hg) % bm))
    keys, values = (F.pad(x, (0, (-d) % 64, 0, 0, 0, 1)).unsqueeze(0) for x in (k, v))
    result = []
    for first in range(0, n, 4096):
        segment = query[:, first : first + 4096]
        program = _attend(
            1,
            segment.size(1),
            groups,
            hg,
            k.size(0),
            ids.size(-1),
            d,
            d,
            str(q.dtype).split(".")[-1],
            c.scale,
            head_tile=bm,
            separate_values=True,
        )
        y = program(segment, keys, ids[None, first : first + 4096], values)
        result.append(y[0, :, :, :hg, :d].reshape(segment.size(1), h, d))
    return torch.cat(result) if result else torch.empty_like(q)
