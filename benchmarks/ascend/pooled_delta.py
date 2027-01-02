"""Run the existing FLA recurrence on the slots of a serving call."""

import torch
import torch.nn.functional as F

from benchmarks._cases.linear_attention import private_pool
from benchmarks.baselines import baseline_module
from tileops._ops.linear_attention.state_pool import run_pooled


def fla_comparison(op_name, case):
    params = case.params
    fn = _gdn(params) if op_name == "GDNFwdOp" else _kda(params)
    return {"fla": private_pool(lambda *args: run_pooled(fn, *args), case)}


def _gdn(params):
    def fla_fn(q, k, v, g, beta, state, cu, cu_cpu, a_log, dt_bias):
        fla_rule = baseline_module("fla.ops.gated_delta_rule", "fla")
        chunk_gated_delta_rule = fla_rule.chunk_gated_delta_rule
        fused_recurrent_gated_delta_rule = fla_rule.fused_recurrent_gated_delta_rule

        # FLA caches derived metadata by tensor identity; snapshot the live call.
        cu = None if cu is None else cu.clone()
        cu_cpu = None if cu_cpu is None else cu_cpu.clone()
        if params["use_gate_in_kernel"]:
            g = -torch.exp(a_log) * F.softplus(g.float() + dt_bias)
        if params["use_beta_sigmoid_in_kernel"]:
            beta = torch.sigmoid(beta.float()) * (2.0 if params["allow_neg_eigval"] else 1.0)
        arguments = dict(
            scale=q.shape[-1] ** -0.5 if params["scale"] is None else params["scale"],
            initial_state=state,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=params["use_qk_l2norm_in_kernel"],
            state_v_first=params["state_v_first"],
        )
        # For a packed state pool keep the live recurrence in FP32. FLA's
        # chunked prefill failed the normalized-error check on ragged groups
        # with three value heads sharing each query head.
        if q.shape[1] == 1 or (cu is not None and v.shape[2] == 3 * q.shape[2]):
            return fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, **arguments)
        return chunk_gated_delta_rule(q, k, v, g=g, beta=beta, cu_seqlens_cpu=cu_cpu, **arguments)

    return fla_fn


def _kda(params):
    def fla_fn(q, k, v, g, beta, state, cu, cu_cpu, a_log, dt_bias):
        fla_kda = baseline_module("fla.ops.kda", "fla")
        chunk_kda, fused_recurrent_kda = fla_kda.chunk_kda, fla_kda.fused_recurrent_kda

        # FLA caches derived metadata by tensor identity; snapshot the live call.
        cu = None if cu is None else cu.clone()
        cu_cpu = None if cu_cpu is None else cu_cpu.clone()
        arguments = dict(
            scale=params["scale"],
            use_gate_in_kernel=params["use_gate_in_kernel"],
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=params["lower_bound"],
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=params["use_qk_l2norm_in_kernel"],
            use_beta_sigmoid_in_kernel=params["use_beta_sigmoid_in_kernel"],
            allow_neg_eigval=params["allow_neg_eigval"],
            state_v_first=params["state_v_first"],
            cu_seqlens=cu,
        )
        if q.shape[1] == 1:
            return fused_recurrent_kda(q, k, v, g, beta, **arguments)
        lower_bound = params["lower_bound"]
        # FLA applies the lower-bound gate either way; safe_gate only selects its faster
        # intra-chunk path, which FLA accepts for a lower bound in [-5, 0) alone.
        safe_gate = (
            params["use_gate_in_kernel"] and lower_bound is not None and -5 <= lower_bound < 0
        )
        return chunk_kda(q, k, v, g, beta, cu_seqlens_cpu=cu_cpu, safe_gate=safe_gate, **arguments)

    return fla_fn
