"""Reference for pooled and dilated causal convolutions."""

import torch
import torch.nn.functional as F

from workloads.workload_base import CallWorkload


def _dilated_taps(history, x, weight, bias, dilation, silu, round_products=False):
    """Each token of ``x [q, D]`` convolved in float32 with the ``(W - 1) * dilation`` tokens of
    ``history [D, ...]`` before it, taps ``dilation`` apart, and that history followed by ``x``.
    ``round_products`` rounds each tap product to ``weight``'s dtype before the sum."""
    width = weight.shape[1]
    xp = torch.cat([history.float().t(), x.float()])
    w = weight.float()
    taps = [w[:, j] * xp[j * dilation : j * dilation + x.shape[0]] for j in range(width)]
    if round_products:
        taps = [tap.to(weight.dtype).float() for tap in taps]
    acc = sum(taps)
    if bias is not None:
        acc = acc + bias.float()
    return (F.silu(acc) if silu else acc), xp


def causal_conv1d_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    bias: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    silu: bool = True,
    cache_indices: torch.Tensor | None = None,
    dilation: int = 1,
) -> torch.Tensor:
    """Float32 reference of CausalConv1dFwdOp (vLLM causal_conv1d_fn; dilation as transformers
    Qwen4ExpTextPLELayer's F.conv1d); overwrites *conv_state* as the op does.

    A sequence on tokens ``[a, e)`` is preceded by its state, ``conv_state[cache_indices[s]]``
    or ``conv_state[s]``, where ``has_initial_state`` is set and by zeros otherwise; the first
    ``(W - 1) * dilation`` columns of its state become its last tokens of that history and
    ``x[a:e]``. An empty sequence keeps its state. A slot of -1 is never written; its
    sequence's outputs are unspecified and left zero.
    """
    span = (weight.shape[1] - 1) * dilation
    if conv_state.shape[2] < span or weight.shape[0] != x.shape[1]:
        raise ValueError("the state holds the dilated window of x's channels")
    out = torch.empty_like(x)
    bounds = cu_seqlens.tolist()
    for s, (a, e) in enumerate(zip(bounds, bounds[1:], strict=False)):
        slot = int(cache_indices[s]) if cache_indices is not None else s
        if slot < 0:
            out[a:e] = 0
            continue
        history = conv_state[slot, :, :span]
        zeros = torch.zeros_like(history)
        history = (
            zeros
            if has_initial_state is None
            else torch.where(has_initial_state[s], history, zeros)
        )
        acc, xp = _dilated_taps(history, x[a:e], weight, bias, dilation, silu)
        out[a:e] = acc.to(x.dtype)
        if e > a:
            conv_state[slot, :, :span] = xp[e - a :].t().to(conv_state.dtype)
    return out


def causal_conv1d_update_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    bias: torch.Tensor | None = None,
    silu: bool = True,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    dilation: int = 1,
    round_products: bool = False,
) -> torch.Tensor:
    """Float32 reference of CausalConv1dUpdateFwdOp (vLLM causal_conv1d_update with
    num_accepted_tokens); advances *conv_state* as the op does. A slot of -1 is never
    written; its sequence's outputs are unspecified and left zero."""
    span = (weight.shape[1] - 1) * dilation
    if weight.shape[0] != x.shape[1]:
        raise ValueError("weight must have x's channels")
    if query_start_loc is not None:
        bounds = query_start_loc.tolist()
    else:
        bounds = list(range(x.shape[0] + 1))
    out = torch.empty_like(x)
    for s, (a, e) in enumerate(zip(bounds, bounds[1:], strict=False)):
        slot = int(conv_state_indices[s]) if conv_state_indices is not None else s
        if slot < 0:
            out[a:e] = 0
            continue
        first = int(num_accepted_tokens[s]) - 1 if num_accepted_tokens is not None else 0
        history = conv_state[slot, :, first : first + span]
        acc, xp = _dilated_taps(history, x[a:e], weight, bias, dilation, silu, round_products)
        out[a:e] = acc.to(x.dtype)
        kept = span + (e - a - 1 if num_accepted_tokens is not None else 0)
        if e > a:
            conv_state[slot, :, :kept] = xp[xp.shape[0] - kept :].t().to(conv_state.dtype)
    return out


def _torch_conv(params, x, w, state, bias, starts, slots, accepted, initial, update):
    """Vectorized per-sequence windows with all state writes included in the call."""
    dilation = params["dilation"]
    span = (w.size(1) - 1) * dilation
    bounds = starts.tolist() if starts is not None else list(range(x.size(0) + 1))
    batch = len(bounds) - 1
    addresses = slots.tolist() if slots is not None else range(batch)
    offsets = (accepted - 1).tolist() if accepted is not None else [0] * batch
    enabled = initial.tolist() if initial is not None else [update] * batch
    y = torch.zeros_like(x)
    weight = w.t().float()
    for i, slot in enumerate(addresses):
        lo, hi = bounds[i : i + 2]
        if slot < 0 or hi == lo:
            continue
        first = offsets[i]
        history = state[slot, :, first : first + span].t()
        joined = torch.cat((history if enabled[i] else torch.zeros_like(history), x[lo:hi]))
        windows = joined.unfold(0, span + 1, 1)[..., ::dilation].float()
        products = windows * weight.t()
        if params.get("round_products"):
            products = products.to(w.dtype).float()
        summed = products.sum(-1)
        if bias is not None:
            summed = summed + bias.float()
        y[lo:hi].copy_(F.silu(summed) if params["activation"] else summed)
        count = span if accepted is None else span + hi - lo - 1
        state[slot, :, :count].copy_(joined[-count:].t())
    return y, state


class CausalConv1dFwdCall(CallWorkload):
    """A manifest call of CausalConv1dFwdOp: filters in (-0.5, 0.5), every other sequence
    carrying a state."""

    def gen_inputs(self):
        x, weight, conv_state, cu_seqlens, bias, has_initial_state, cache_indices = (
            super().gen_inputs()
        )
        if has_initial_state is not None:
            has_initial_state = torch.arange(has_initial_state.numel(), device=x.device) % 2 == 0
        return x, weight * 0.25, conv_state, cu_seqlens, bias, has_initial_state, cache_indices

    def torch_program(
        self, x, weight, conv_state, cu_seqlens, bias, has_initial_state, cache_indices
    ):
        return _torch_conv(
            self.call.params,
            x,
            weight,
            conv_state,
            bias,
            cu_seqlens,
            cache_indices,
            None,
            has_initial_state,
            False,
        )

    def ref_program(
        self, x, weight, conv_state, cu_seqlens, bias, has_initial_state, cache_indices=None
    ):
        conv_state = conv_state.clone()
        arguments = self.call.params
        silu = arguments.get("activation", "silu") is not None
        output = causal_conv1d_ref(
            x,
            weight,
            conv_state,
            cu_seqlens,
            bias,
            has_initial_state,
            silu,
            cache_indices,
            arguments.get("dilation", 1),
        )
        return output, conv_state


class CausalConv1dUpdateFwdCall(CallWorkload):
    """A manifest call of CausalConv1dUpdateFwdOp: filters in (-0.5, 0.5)."""

    def gen_inputs(self):
        x, weight, conv_state, bias, *serving = super().gen_inputs()
        return x, weight * 0.25, conv_state, bias, *serving

    def torch_program(
        self, x, weight, conv_state, bias, conv_state_indices, num_accepted_tokens, query_start_loc
    ):
        return _torch_conv(
            self.call.params,
            x,
            weight,
            conv_state,
            bias,
            query_start_loc,
            conv_state_indices,
            num_accepted_tokens,
            None,
            True,
        )

    def ref_program(
        self,
        x,
        weight,
        conv_state,
        bias,
        conv_state_indices=None,
        num_accepted_tokens=None,
        query_start_loc=None,
    ):
        conv_state = conv_state.clone()
        arguments = self.call.params
        silu = arguments.get("activation", "silu") is not None
        output = causal_conv1d_update_ref(
            x,
            weight,
            conv_state,
            bias,
            silu,
            conv_state_indices,
            num_accepted_tokens,
            query_start_loc,
            arguments.get("dilation", 1),
            arguments.get("round_products", False),
        )
        return output, conv_state
