"""Independent references and PyTorch implementations for rotary head preparation."""

import itertools
import math

import torch
import torch.nn.functional as F

from workloads.numerics import Custom, zeroed_input
from workloads.quantization.quantize import fp4_quant_per_group, round_up_to_power_of_two
from workloads.workload_base import CallWorkload


def magnitude_step(x: torch.Tensor, step: int) -> torch.Tensor:
    """The bfloat16 *x* one representable value larger in magnitude (*step* 1) or smaller
    (*step* -1, a zero staying zero), its sign kept; infinities and NaNs as they are."""
    bits = x.view(torch.int16).int() & 0xFFFF
    sign, magnitude = bits & 0x8000, bits & 0x7FFF
    finite = magnitude < 0x7F80
    stepped = torch.where(finite, (magnitude + step).clamp(min=0), magnitude) | sign
    return torch.where(stepped >= 0x8000, stepped - 0x10000, stepped).to(torch.int16).view(x.dtype)


def rotate_trailing_pairs(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seqlen_offsets: int | torch.Tensor
) -> torch.Tensor:
    """*x* ``[S, H, D]`` with its trailing ``2 * Rh`` columns rotated by adjacent pairs, each value
    rounded to its dtype.

    Token ``s`` reads table row ``s + seqlen_offsets``, the nearest row where that falls
    outside. A pair ``(lo, hi)`` becomes ``lo * c - hi * s`` and ``lo * s + hi * c`` with the
    second product of each rounded to float32 first, as a fused multiply-add takes it: the rest
    is exact in float64 and rounds to float32, then to the dtype.
    """
    seqlen, _, dim = x.shape
    offset = seqlen_offsets.long() if isinstance(seqlen_offsets, torch.Tensor) else seqlen_offsets
    rows = (torch.arange(seqlen, device=x.device) + offset).clamp(0, cos.shape[0] - 1)
    c, s = cos[rows].double().unsqueeze(1), sin[rows].double().unsqueeze(1)
    rotated = x.clone()
    pairs = rotated[..., dim - 2 * cos.shape[1] :]
    lo, hi = pairs[..., 0::2].double(), pairs[..., 1::2].double()
    pairs[..., 0::2] = (lo * c - (hi * s).float().double()).float().to(x.dtype)
    pairs[..., 1::2] = (lo * s + (hi * c).float().double()).float().to(x.dtype)
    return rotated


def fp8_quant_per_group(
    x: torch.Tensor,
    group_size: int,
    eps: float,
    use_ue8m0: bool | None,
    scale_dtype: torch.dtype,
    inplace: bool,
):
    """Per ``group_size`` elements of the last axis: ``scale = max(amax, eps) / 448``, under
    ``use_ue8m0`` rounded up to a power of two no smaller than ``2 ** -126``, and
    ``q = clamp(x / scale, -448, 448)`` in e4m3. Returns ``(q, scale)``, or with ``inplace``
    ``x`` overwritten by ``q * scale``."""
    groups = x.float().unflatten(-1, (-1, group_size))
    scale = groups.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / 448.0
    if use_ue8m0:
        scale = round_up_to_power_of_two(scale.clamp(min=2.0**-126))
    q = torch.clamp(groups / scale, min=-448.0, max=448.0).to(torch.float8_e4m3fn)
    if inplace:
        return x.copy_((q.float() * scale).flatten(-2))
    return q.flatten(-2), scale.squeeze(dim=-1).to(scale_dtype)


def hadamard_transform(x: torch.Tensor, base_order: int = 1) -> torch.Tensor:
    """``x @ kron(B, H_m) / sqrt(n)`` over the last axis in float32, rounded to ``x``'s dtype;
    B the op's base matrix of ``base_order``, H_m the Sylvester matrix by butterflies."""
    n = x.shape[-1]
    base, m = base_order, n // base_order
    v = x.float().reshape(-1, base, m)
    h = 1
    while h < m:
        pairs = v.reshape(-1, base, m // (2 * h), 2, h)
        a, b = pairs[..., 0, :], pairs[..., 1, :]
        v = torch.stack([a + b, a - b], dim=-2).reshape(-1, base, m)
        h *= 2
    if base > 1:
        from tileops.transform import HadamardTransformFwdOp

        v = torch.einsum("rak,ac->rck", v, HadamardTransformFwdOp.base_matrix(base).to(v.device))
    return (v / math.sqrt(n)).reshape(x.shape).to(x.dtype)


def _transform(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seqlen_offsets: int | torch.Tensor
) -> torch.Tensor:
    """:func:`rotate_trailing_pairs`, then :func:`hadamard_transform`: the bfloat16 rows the FP4
    fake quantization reads."""
    return hadamard_transform(rotate_trailing_pairs(q, cos, sin, seqlen_offsets))


def _quantize(transformed: torch.Tensor, weights: torch.Tensor) -> tuple:
    """The codes and folded weights of the bfloat16 rows *transformed*:
    :func:`fp4_quant_per_group` per 32 columns, then :func:`fp8_quant_per_group` of each row
    under a power-of-two scale, its maximum floored at ``1e-4``, the scale times ``weights`` in
    float32."""
    seqlen, heads, dim = transformed.shape
    fake = fp4_quant_per_group(transformed.clone(), 32, inplace=True)[2]
    codes, scale = fp8_quant_per_group(fake, dim, 1e-4, True, torch.float32, False)
    return codes, weights.float() * scale.view(seqlen, heads)


def index_query(
    q: torch.Tensor,
    weights: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen_offsets: int | torch.Tensor = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``FP8LightningIndexQueryFwdOp``'s reference: :func:`_quantize` of :func:`_transform`."""
    return _quantize(_transform(q, cos, sin, seqlen_offsets), weights)


def index_query_verification(
    q: torch.Tensor,
    weights: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen_offsets: int | torch.Tensor = 0,
) -> Custom:
    """Each product of a folded weight and its code equals the reference's computed from the
    reference's bfloat16 transformed rows, or from those rows all one bfloat16 step larger or
    all one smaller in magnitude; each folded weight is its weight times a positive power of
    two.

    The transform's float32 sums run in another order than the reference's, so a transformed
    value may round to its bfloat16 neighbour: that moves its FP4 code where the value sits
    one step from an e2m1 tie, and a block's or a row's scale where its maximum sits one step
    from a scale edge. A product the indexer reads, the weight times the fake-quantized value, is
    what is compared, so a row scale moved by the same step and its codes are accepted. A
    call without a query row has no output a zeroed query could change, and no control.
    """
    transformed = _transform(q, cos, sin, seqlen_offsets)
    candidates = [
        _quantize(rows, weights)
        for rows in (transformed, *(magnitude_step(transformed, s) for s in (1, -1)))
    ]

    def products(codes: torch.Tensor, folded: torch.Tensor) -> torch.Tensor:
        return folded.unsqueeze(-1) * codes.float()

    def validate(got, expected) -> None:
        codes, folded = got
        nonzero = weights != 0
        ratio = (folded / weights.float())[nonzero]
        mantissa, _ = torch.frexp(ratio)
        assert bool(((ratio > 0) & (mantissa == 0.5)).all()), (
            "a folded weight is not its weight times a positive power of two"
        )
        made = products(codes, folded)
        matched = torch.zeros_like(made, dtype=torch.bool)
        for candidate in candidates:
            matched |= made == products(*candidate)
        assert bool(matched.all()), (
            f"{int((~matched).sum())} of {made.numel()} products match no rounding of the "
            "reference's transformed rows"
        )

    return Custom(
        validate,
        "products as the reference's from its transformed rows or their bfloat16 neighbours",
        controls=(zeroed_input(0, "q-zeroed"),) if q.numel() else (),
    )


def _rotate_and_quantize(rows, cos, sin, seqlen_offsets, group_size, floor):
    """The normalized bfloat16 *rows* with their trailing columns rotated and, with *group_size*,
    the columns before them fake-quantized per group under power-of-two scales."""
    out = rotate_trailing_pairs(rows, cos, sin, seqlen_offsets)
    if group_size is not None:
        head = out[..., : out.shape[-1] - 2 * cos.shape[1]]
        fp8_quant_per_group(head, group_size, floor, True, torch.float32, True)
    return out


def _normalized_rows(x, weight, eps):
    """torch's RMSNorm of each row in float32, rounded to *x*'s dtype."""
    wide = None if weight is None else weight.float()
    return F.rms_norm(x.float(), x.shape[-1:], wide, eps).to(x.dtype)


def fused_rms_norm_rope(
    x, weight, cos, sin, seqlen_offsets, eps=1e-6, quant_group_size=None, quant_eps=1e-10
):
    """``FusedRMSNormRoPEFwdOp``'s reference: torch's RMSNorm of each row in float32, rounded to
    bfloat16, then :func:`_rotate_and_quantize`."""
    rows = _normalized_rows(x, weight, eps)
    return _rotate_and_quantize(rows, cos, sin, seqlen_offsets, quant_group_size, quant_eps)


def fused_rms_norm_rope_verification(
    x, weight, cos, sin, seqlen_offsets, eps=1e-6, quant_group_size=None, quant_eps=1e-10
):
    """Each value equals the reference's computed from its normalized bfloat16 rows, or from
    those rows with their even columns, their odd columns or both one bfloat16 step larger or
    smaller in magnitude.

    The kernel's float32 sum runs in another order and its reciprocal root is approximate, so a
    normalized value may round to its bfloat16 neighbour, either value of a rotated pair apart
    from the other.
    """
    rows = _normalized_rows(x, weight, eps)
    candidates = []
    for even, odd in itertools.product((0, 1, -1), repeat=2):
        stepped = rows.clone()
        for first, step in ((0, even), (1, odd)):
            if step:
                stepped[..., first::2] = magnitude_step(rows[..., first::2].contiguous(), step)
        candidates.append(
            _rotate_and_quantize(stepped, cos, sin, seqlen_offsets, quant_group_size, quant_eps)
        )

    def validate(got, expected) -> None:
        matched = torch.zeros_like(got, dtype=torch.bool)
        for candidate in candidates:
            matched |= got == candidate
        assert bool(matched.all()), (
            f"{int((~matched).sum())} of {got.numel()} values match no rounding of the "
            "reference's normalized rows"
        )

    return Custom(
        validate,
        "values as the reference's from its normalized rows or their bfloat16 neighbours",
        controls=(zeroed_input(0, "x-zeroed"),) if x.numel() else (),
    )


def _host(args):
    return tuple(x.cpu() if isinstance(x, torch.Tensor) else x for x in args)


def _validate_on_host(policy):
    def validate(got, expected):
        if isinstance(got, tuple):
            policy.validator(_host(got), _host(expected))
        else:
            policy.validator(got.cpu(), expected.cpu())

    return Custom(validate, policy.reason, controls=policy.controls)


def _bf16_fma(x, y, z):
    # NPU addcmul can round the product first. Split the FP32 coefficient
    # so each product with a promoted BF16 input fits in 24 bits. Recover
    # the addition error before rounding the final sum.
    hi = (y.contiguous().view(torch.int32) & -256).view(torch.float32)
    leading = x * hi
    trailing = x * (y - hi)
    total = leading + z
    used = total - leading
    error = (leading - (total - used)) + (z - used)
    return total + (error + trailing)


def _rotate_torch(x, cos, sin, offset):
    start = x.shape[-1] - 2 * cos.shape[1]
    positions = torch.arange(x.shape[0], device=x.device, dtype=torch.int32) + offset
    idx = positions.clamp(0, cos.shape[0] - 1).long()
    c = torch.index_select(cos, 0, idx)[:, None]
    s = torch.index_select(sin, 0, idx)[:, None]
    lo, hi = x[..., start:].float().unflatten(-1, (-1, 2)).unbind(-1)
    even = _bf16_fma(lo, c, -(hi * s))
    odd = _bf16_fma(lo, s, hi * c)
    pairs = torch.stack((even, odd), dim=-1).flatten(-2)
    return torch.cat((x[..., :start], pairs.bfloat16()), dim=-1)


def _scale(peak):
    # The floor on the input ensures a normal positive FP32 scale.
    bits = peak.contiguous().view(torch.int32)
    return ((bits + 0x7FFFFF) & -0x800000).view(torch.float32)


def _eight(x, eps):
    scale = _scale((x.abs().amax(-1, keepdim=True).clamp_min(eps) / 448.0).clamp_min(2.0**-126))
    codes = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return codes, scale


class FusedRMSNormRoPECall(CallWorkload):
    """Retain the double-precision rotation oracle on devices without FP64."""

    def ref_program(self, *inputs):
        return fused_rms_norm_rope(*_host(inputs), **self.call.params).to(inputs[0].device)

    def verification(self, *inputs):
        return _validate_on_host(
            fused_rms_norm_rope_verification(*_host(inputs), **self.call.params)
        )

    def torch_program(self, x, weight, cos, sin, seqlen_offsets):
        params = self.call.params
        normalized = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + params["eps"]
        )
        if weight is not None:
            normalized = normalized * weight.float()
        out = _rotate_torch(normalized.bfloat16(), cos, sin, seqlen_offsets)
        group = params["quant_group_size"]
        if group is None:
            return out
        end = x.shape[-1] - 2 * cos.shape[1]
        head = out[..., :end].float().unflatten(-1, (-1, group))
        codes, scale = _eight(head, params["quant_eps"])
        return torch.cat(((codes.float() * scale).flatten(-2).bfloat16(), out[..., end:]), dim=-1)


def _fp4_round(x):
    groups = x.float().unflatten(-1, (-1, 32))
    amax = groups.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0**-126)
    scale = _scale(amax * (1 / 6))
    magnitude = groups.abs() / scale
    # E2M1 spacing is 1/2 below 2, 1 below 4 and 2 thereafter.
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    rounded = ((magnitude / step).round() * step).clamp_max(6)
    return (torch.where(groups < 0, -rounded, rounded) * scale).flatten(-2).bfloat16()


class FP8LightningIndexQueryCall(CallWorkload):
    """FP8 query codes and folded weights compared in their product domain."""

    def ref_program(self, *inputs):
        return tuple(x.to(inputs[0].device) for x in index_query(*_host(inputs)))

    def verification(self, *inputs):
        return _validate_on_host(index_query_verification(*_host(inputs)))

    def torch_program(self, q, weights, cos, sin, seqlen_offsets=0):
        rows = _rotate_torch(q, cos, sin, seqlen_offsets)
        mixed = hadamard_transform(rows)
        codes, scale = _eight(_fp4_round(mixed).float(), 1e-4)
        return codes, weights.float() * scale.squeeze(-1)
