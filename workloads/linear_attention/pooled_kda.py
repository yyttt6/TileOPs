import torch
import torch.nn.functional as F

from workloads.linear_attention.pool_reference import (
    GatedDeltaCall,
    in_call_order,
    key_chunks,
    longest_first,
    sequences,
)
from workloads.numerics import Custom, assert_close, assert_normalized_error, zeroed_input


def _channel_log_gates(like: torch.Tensor) -> torch.Tensor:
    """Per-channel log decays in ``(log sigmoid(0), log sigmoid(1))``, as FLA's tests draw them."""
    return F.logsigmoid(torch.rand(like.shape, device=like.device)).to(like.dtype)


def _decay_parameters(a_log: torch.Tensor, dt_bias: torch.Tensor | None) -> tuple:
    """Log decay rates in ``[1, 16]`` shaped like *a_log*; *dt_bias* around zero, as a trained
    layer holds it."""
    a_log = torch.empty_like(a_log).uniform_(1.0, 16.0).log()
    return a_log, None if dt_bias is None else torch.randn_like(dt_bias) * 0.1


class KDAFwdCall(GatedDeltaCall):
    """A manifest call sharing the focused workload's FP64 recurrence and verification."""

    extra_flags = ("lower_bound",)
    gates = staticmethod(_channel_log_gates)
    decay_parameters = staticmethod(_decay_parameters)

    @staticmethod
    def reference(*inputs, **flags):
        return kda_ref(*inputs, **flags)

    def verification(self, *inputs):
        return kda_verification(inputs)


def kda_ref(
    q,
    k,
    v,
    g,
    beta,
    initial_state=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    a_log=None,
    dt_bias=None,
    *,
    scale=None,
    raw_gate=False,
    lower_bound=None,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    l2norm=False,
    state_v_first=False,
):
    """``(o, final_state)`` of the KDA recurrence in FP64 over the sequences the call's offsets
    bound: per token the state decays by ``exp(g)`` along its key axis, the delta rule writes
    ``beta * (v - k^T S)`` along ``k``, and the output reads ``q^T S``. A sequence with no
    token ends on the state it started from."""
    dtype = torch.float64
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    rows, starts, lengths = sequences(q, cu_seqlens, cu_seqlens_cpu)
    g = g.to(dtype)
    if raw_gate:
        heads, dim = v.shape[2], q.shape[-1]
        x = g + (0.0 if dt_bias is None else dt_bias.to(dtype).view(heads, dim))
        rate = a_log.to(dtype).exp()[:, None]
        g = (
            lower_bound * torch.sigmoid(rate * x)
            if lower_bound is not None
            else -rate * F.softplus(x)
        )
    beta = beta.to(dtype)
    if beta_sigmoid:
        beta = torch.sigmoid(beta) * (2.0 if allow_neg_eigval else 1.0)
    longest = max(lengths, default=0)
    # The exact per-channel decay gap is [sequences, value heads, chunk, chunk, K] in FP64,
    # which bounds the chunk; capping it at the longest sequence keeps a call of only short
    # sequences from padding each to 16.
    chunk = min(16, max(longest, 1))
    order, row, start, length, state = longest_first(
        q, v, rows, starts, lengths, initial_state, state_v_first, dtype
    )
    output = torch.zeros_like(v)
    inclusive = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    strict = inclusive.tril(-1)
    for running, r, t, valid, mask, q_c, k_c in key_chunks(
        q, k, v, lengths, order, row, start, length, chunk=chunk, dtype=dtype, l2norm=l2norm
    ):
        # [running, value heads, chunk, ...]. Padding carries no key, value, step or decay.
        q_c = (q_c * scale).transpose(1, 2)
        k_c = (k_c * mask[..., None]).transpose(1, 2)
        v_c = (v[r, t].to(dtype) * mask[..., None]).transpose(1, 2)
        step = (beta[r, t] * mask).transpose(1, 2)
        log_decay = (g[r, t] * mask[..., None]).transpose(1, 2).cumsum(2)
        live = state[:running]
        # gap[i, j, c] = log_decay[i, c] - log_decay[j, c], used only where j <= i.
        gap = log_decay[..., :, None, :] - log_decay[..., None, :, :]
        weight = gap.masked_fill(~inclusive[..., None], -torch.inf).exp()
        system = step[..., None] * torch.einsum("nhic,nhijc,nhjc->nhij", k_c, weight, k_c)
        system = system.masked_fill(~strict, 0.0)
        decayed = log_decay.exp()
        rhs = step[..., None] * (v_c - (k_c * decayed) @ live)
        written = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        attention = torch.einsum("nhic,nhijc,nhjc->nhij", q_c, weight, k_c)
        out = ((q_c * decayed) @ live + attention @ written).transpose(1, 2)
        carry = (log_decay[..., -1:, :] - log_decay).exp()
        live = decayed[..., -1, :, None] * live + (k_c * carry).transpose(-1, -2) @ written
        state[:running] = live
        output[r.expand_as(t)[valid], t[valid]] = out[valid].to(v.dtype)
    return output, in_call_order(state, order, state_v_first)


def kda_verification(inputs):
    q = inputs[0]
    atol = rtol = 2e-3 if q.dtype == torch.float16 else 1.6e-2

    def validate(got, expected):
        assert_close(got[0], expected[0], atol=atol, rtol=rtol)
        assert_close(got[1], expected[1], atol=atol, rtol=rtol)
        # Absolute bounds can exceed small outputs; the shared normalized-error budget
        # (1e-3 of combined energy) rejects a cleared or scaled tensor whatever its size.
        assert_normalized_error(got, expected)

    return Custom(
        validate,
        "output and FP32 recurrence state, including input transforms",
        controls=(zeroed_input(0, "query-zeroed"),),
    )
