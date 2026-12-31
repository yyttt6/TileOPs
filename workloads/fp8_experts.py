"""Independent block-wise oracles and traceable PyTorch expert projections."""

from collections.abc import Iterable, Iterator

import torch
import torch.nn.functional as F

from workloads.gemm import dequantize_block_scaled
from workloads.moe import _gate_up_swapped, _moe_close, valid_rows
from workloads.numerics import Custom, Exact, zeroed_input
from workloads.rotary_rows import fp8_quant_per_group
from workloads.workload_base import CallWorkload


def _silu_and_mul_torch(
    a: dict, x: torch.Tensor, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """silu(gate) * value, the halves clamped under a positive ``swiglu_limit``, as torch
    computes it in *x*'s dtype; a ``scale`` multiplies each row in float32 before one cast."""
    half = x.shape[-1] // 2
    gate, value = x[..., :half], x[..., half:]
    limit = a.get("swiglu_limit", 0.0)
    if limit > 0:
        gate, value = gate.clamp(max=limit), value.clamp(-limit, limit)
    out = F.silu(gate) * value
    return out if scale is None else (out.float() * scale.float().unsqueeze(-1)).to(out.dtype)


def silu_and_mul(a: dict, x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`_silu_and_mul_torch` in float32, rounded once to *x*'s dtype."""
    return _silu_and_mul_torch(a, x.float(), scale).to(x.dtype)


def fp8_matmul_verification(k):
    """FP8 accumulation noise grows with the square root of the reduction length."""
    return Exact(
        atol=2e-2 * max(1.0, k / 1024) ** 0.5,
        rtol=2e-2,
        controls=(zeroed_input(0, "left-operand-zeroed"),),
    )


def _dequantized(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP8 rows times the scale of each 128 columns, in float32."""
    return codes.float() * scale.repeat_interleave(128, dim=-1)


def _dequantized_expert(weight: torch.Tensor, scale: torch.Tensor, expert: int) -> torch.Tensor:
    """One expert's FP8 weight under its 128x128 block scales, in float32."""
    return dequantize_block_scaled(weight[expert : expert + 1], scale[expert : expert + 1])[0]


def _fp8_gate_up_verification(input_name: str, mask: torch.Tensor | None = None) -> Custom:
    """FP8 SwiGLU codes and scales, on the rows of *mask* if given: scales to rtol 2e-2 and
    values to one e4m3 step; the controls zero input 0, named *input_name*, and swap the gate
    and up halves of input 2."""

    def validate(got, expected):
        if mask is not None:
            got = [t.float()[mask] for t in got]
            expected = [t.float()[mask] for t in expected]
        torch.testing.assert_close(got[1], expected[1], rtol=2e-2, atol=0)
        # Two roundings to adjacent e4m3 codes are at most 1/8 of the value apart.
        _moe_close(_dequantized(*got), _dequantized(*expected), 0.13, 1e-4)

    return Custom(
        validate,
        ("" if mask is None else "valid rows: ")
        + "scales to rtol 2e-2, values to one e4m3 step and normalized squared error <= 1e-4",
        controls=(zeroed_input(0, f"{input_name}-zeroed"), _gate_up_swapped(2)),
    )


def ref_indexed_gate_up_fp8(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_gate_up_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    swiglu_limit: float = 0.0,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each route's gate/up projection and SwiGLU, each rounded to bfloat16, then its FP8 codes
    and scales per 128 columns."""
    rows = _dequantized(x, x_scale)
    gate_up = torch.stack(
        [
            torch.stack([_dequantized_expert(w_gate_up, w_gate_up_scale, e) @ row for e in ids])
            for row, ids in zip(rows, topk_ids.tolist(), strict=True)
        ]
    ).to(torch.bfloat16)
    hidden = silu_and_mul({"swiglu_limit": swiglu_limit}, gate_up)
    return fp8_quant_per_group(hidden, 128, eps, False, torch.float32, False)


def ref_indexed_down_fp8(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """The weighted sum over each token's routes of its down projections, plus the residual, in
    float32 and cast once to bfloat16."""
    rows = _dequantized(x, x_scale)
    out = torch.zeros(x.shape[0], w_down.shape[1], device=x.device)
    for token, ids in enumerate(topk_ids.tolist()):
        for slot, expert in enumerate(ids):
            projected = _dequantized_expert(w_down, w_down_scale, expert) @ rows[token, slot]
            out[token] += topk_weights[token, slot] * projected
    return (out if residual is None else out + residual.float()).to(torch.bfloat16)


def _fp8_operands(tensors: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
    """Alternating FP8 values and scales as a quantizer would produce them: values well inside
    e4m3's range and positive scales of order one."""
    for codes, scale in zip(*[iter(tensors)] * 2, strict=True):
        yield (codes.float() * 0.25).to(codes.dtype)
        yield torch.rand_like(scale).add_(0.5)


class IndexedExpertGateUpFP8Workload(CallWorkload):
    """One token's FP8 row, the experts' gate/up weights, their block scales and the routes."""

    def gen_inputs(self) -> tuple[torch.Tensor, ...]:
        *operands, topk_ids = super().gen_inputs()
        return (*_fp8_operands(operands), topk_ids)

    def ref_program(self, *inputs) -> tuple[torch.Tensor, torch.Tensor]:
        params = self.call.params
        return ref_indexed_gate_up_fp8(*inputs, params["swiglu_limit"], params["eps"])

    def torch_program(self, x, x_scale, w_gate_up, w_gate_up_scale, topk_ids):
        p = self.call.params
        rows = _dequantized(x, x_scale).repeat_interleave(topk_ids.shape[1], dim=0)
        weight = _weights(w_gate_up, w_gate_up_scale, topk_ids.flatten())
        dots = torch.bmm(weight, rows.unsqueeze(-1)).view(*topk_ids.shape, weight.shape[1])
        return _activate(dots, p["swiglu_limit"], p["eps"])

    def verification(self, *inputs):
        return _fp8_gate_up_verification("x")


def ref_moe_grouped_gate_up_fp8(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    layout_metadata: torch.Tensor,
    layout,
    swiglu_limit: float = 0.0,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each expert's gate/up projection of its rows and its SwiGLU, each rounded to bfloat16,
    then their FP8 codes and scales per 128 columns; rows no expert owns project to zero."""
    gate_up = _ref_moe_grouped_gemm_fp8(a, a_scale, b, b_scale, layout_metadata, layout)
    hidden = silu_and_mul({"swiglu_limit": swiglu_limit}, gate_up)
    return fp8_quant_per_group(hidden, 128, eps, False, torch.float32, False)


class MoEGroupedGateUpFP8Workload(CallWorkload):
    """FP8 expert rows, the experts' gate/up weights, their block scales, and generated layout
    metadata; checked on the valid rows."""

    def gen_inputs(self) -> tuple[torch.Tensor, ...]:
        *operands, metadata = super().gen_inputs()
        return (*_fp8_operands(operands), metadata)

    def ref_program(self, *inputs) -> tuple[torch.Tensor, torch.Tensor]:
        params = self.call.params
        return ref_moe_grouped_gate_up_fp8(
            *inputs, params["layout"], params["swiglu_limit"], params["eps"]
        )

    def torch_program(self, a, a_scale, b, b_scale, layout_metadata):
        p = self.call.params
        dots = grouped_torch(a, a_scale, b, b_scale, layout_metadata, p["layout"])
        return _activate(dots, p["swiglu_limit"], p["eps"])

    def verification(self, *inputs):
        a, b, metadata = inputs[0], inputs[2], inputs[-1]
        mask = valid_rows(self.call.params["layout"], metadata, a.shape[0], b.shape[0])
        return _fp8_gate_up_verification("a", mask)


class IndexedExpertDownFP8Workload(CallWorkload):
    """The routes' FP8 rows, the experts' down weights, their block scales, the routing and an
    optional residual."""

    def gen_inputs(self) -> tuple[torch.Tensor | None, ...]:
        x, x_scale, w, w_scale, weights, ids, residual = super().gen_inputs()
        return (*_fp8_operands((x, x_scale, w, w_scale)), weights.softmax(-1), ids, residual)

    def ref_program(self, *inputs) -> torch.Tensor:
        return ref_indexed_down_fp8(*inputs)

    def torch_program(
        self, x, x_scale, w_down, w_down_scale, topk_weights, topk_ids, residual=None
    ):
        rows = _dequantized(x, x_scale).flatten(0, 1)
        weight = _weights(w_down, w_down_scale, topk_ids.flatten())
        dots = torch.bmm(weight, rows.unsqueeze(-1)).view(*topk_ids.shape, weight.shape[1])
        out = (dots * topk_weights.unsqueeze(-1)).sum(1)
        if residual is not None:
            out = out + residual.float()
        return out.bfloat16()

    def verification(self, *inputs):
        return fp8_matmul_verification(inputs[0].shape[-1])


def _weights(b, sb, experts):
    ids = experts.long()
    codes = b.view(torch.uint8).index_select(0, ids).view(b.dtype)
    scale = sb.index_select(0, ids)
    return (
        codes.float().view(ids.shape[0], b.shape[1] // 128, 128, b.shape[2] // 128, 128)
        * scale[:, :, None, :, None]
    ).reshape_as(codes)


def _activate(projected, limit, eps):
    gate, up = projected.bfloat16().float().chunk(2, -1)
    if limit > 0:
        gate = torch.minimum(gate, gate.new_full((), limit))
        up = torch.clamp(up, -limit, limit)
    y = (F.silu(gate) * up).bfloat16().float().unflatten(-1, (-1, 128))
    factors = y.abs().amax(-1).clamp_min(eps) / 448.0
    q = (y / factors[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.flatten(-2), factors


def _ref_moe_grouped_gemm_fp8(a, a_scale, b, b_scale, metadata, layout):
    """Independent activation and weight dequantization, one expert at a time."""
    inputs = _dequantized(a, a_scale)
    out = torch.zeros(a.shape[0], b.shape[1], device=a.device, dtype=torch.bfloat16)
    owners = metadata.cpu()
    start = 0
    for i in range(b.shape[0]):
        if layout.metadata_kind == "per_row":
            index = torch.where(owners == i)[0]
            if not index.numel():
                continue
            rows = index.to(a.device)
        else:
            end = int(owners[i])
            offset = (start + layout.alignment - 1) // layout.alignment * layout.alignment
            start = end
            if end <= offset:
                continue
            rows = slice(offset, end)
        out[rows] = (inputs[rows] @ _dequantized_expert(b, b_scale, i).T).bfloat16()
    return out


def grouped_torch(a, sa, b, sb, metadata, layout):
    """Pack a fixed upper bound of blocks to keep all routing decisions on device."""
    rows, k = a.shape
    experts, n, _ = b.shape
    if layout.metadata_kind == "per_row":
        owner = metadata.long()
    else:
        positions = torch.arange(rows, device=a.device)
        owner = (positions[:, None] >= metadata[None, :]).sum(1)
        if layout.alignment > 1:
            prev = torch.cat((metadata.new_zeros(1), metadata))
            starts = ((prev + layout.alignment - 1) // layout.alignment) * layout.alignment
            owner = torch.where(positions >= starts.index_select(0, owner), owner, experts)
    invalid = (owner >= experts) | (owner < 0)
    order = torch.argsort(owner.masked_fill(invalid, experts))
    ordered = owner.index_select(0, order)
    counts = (ordered[:, None] == torch.arange(experts, device=a.device)[None]).sum(0)
    offsets = torch.cumsum(counts, dim=0) - counts
    size = 128
    chunks = (counts + size - 1) // size
    ends = chunks.cumsum(dim=0)
    starts = ends - chunks
    blocks = experts + (rows + size - 1) // size
    block_ids = torch.arange(blocks, device=a.device)
    expert = (block_ids[:, None] >= ends[None]).sum(1).clamp_max(experts - 1)
    begin = offsets.index_select(0, expert) + size * (block_ids - starts.index_select(0, expert))
    lanes = torch.arange(size, device=a.device)
    indices = (begin[:, None] + lanes).clamp(0, rows - 1)
    x = _dequantized(a, sa).index_select(0, order)
    x = x.index_select(0, indices.flatten()).reshape(blocks, size, k)
    # Bound live dequantized weights on all of the expert layouts.
    pieces = []
    for i in range(0, blocks, 16):
        w = _weights(b, sb, expert[i : i + 16])
        pieces.append(torch.bmm(x[i : i + 16], w.transpose(1, 2)))
    tiled = torch.cat(pieces, dim=0).view(blocks * size, n)
    index = owner.clamp(0, experts - 1)
    dst = (
        starts.index_select(0, index) * size + torch.argsort(order) - offsets.index_select(0, index)
    )
    return tiled.index_select(0, dst.masked_fill(invalid, 0)).masked_fill(invalid[:, None], 0)
