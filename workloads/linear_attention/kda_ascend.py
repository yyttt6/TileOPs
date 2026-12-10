"""Inputs and independent recurrence reference for packed raw-gate Ascend KDA."""

import torch
import torch.nn.functional as F

from workloads.linear_attention.kda import kda_ref, kda_verification
from workloads.workload_base import CallWorkload

__all__ = ["KDAAscendWorkload"]


class KDAAscendWorkload(CallWorkload):
    """Packed BF16 KDA inputs with FP32 raw gates and key-major recurrent states."""

    def gen_inputs(self):
        tensors = self.call.materialize("cpu")
        rng = self.rng()
        shape = tensors["q"].shape
        # Q/K preprocessing belongs to the caller. Normalized draws match model inputs.
        values = {}
        for name in ("q", "k"):
            values[name] = F.normalize(torch.randn(shape, generator=rng), dim=-1).to(torch.bfloat16)
        values["v"] = (torch.randn(shape, generator=rng) * 0.1).to(torch.bfloat16)
        values["raw_g"] = torch.randn(shape, generator=rng) * 0.5
        values["beta"] = (
            torch.randn(tensors["beta"].shape, generator=rng).sigmoid().to(torch.bfloat16)
        )
        values["a_log"] = (
            torch.empty(tensors["a_log"].shape)
            .uniform_(0.5, 2.0, generator=rng)
            .log()
            .to(tensors["a_log"].dtype)
        )
        values["dt_bias"] = (torch.randn(tensors["dt_bias"].shape, generator=rng) * 0.1).to(
            tensors["dt_bias"].dtype
        )
        initial = tensors["initial_state"]
        values["initial_state"] = (
            None if initial is None else torch.randn(initial.shape, generator=rng) * 0.01
        )
        values["cu_seqlens"] = tensors["cu_seqlens"]
        return tuple(
            None if values[name] is None else values[name].to(self.device)
            for name in self.call.signature.inputs
        )

    def ref_program(
        self, q, k, v, raw_g, beta, a_log, dt_bias, cu_seqlens=None, initial_state=None
    ):
        return kda_ref(
            q,
            k,
            v,
            raw_g,
            beta,
            initial_state,
            cu_seqlens,
            a_log=a_log,
            dt_bias=dt_bias,
            raw_gate=True,
            lower_bound=-5.0,
            l2norm=False,
        )

    def torch_program(
        self, q, k, v, raw_g, beta, a_log, dt_bias, cu_seqlens=None, initial_state=None
    ):
        """FP32 token recurrence baseline, independent of the chunked FP64 oracle."""
        heads = q.shape[2]
        bounds = [0, q.shape[1]] if cu_seqlens is None else cu_seqlens.cpu().tolist()
        result = torch.empty_like(v)
        states = []
        rates = a_log.float().exp().view(heads, 1)
        bias = dt_bias.float().view(heads, 128)
        for sequence, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            state = (
                torch.zeros((heads, 128, 128), dtype=torch.float32, device=q.device)
                if initial_state is None
                else initial_state[sequence].float().clone()
            )
            for token in range(start, end):
                key = k[0, token].float()
                decay = (-5.0 * torch.sigmoid(rates * (raw_g[0, token] + bias))).exp()
                state = state * decay.unsqueeze(-1)
                predicted = torch.matmul(key.unsqueeze(-2), state).squeeze(-2)
                delta = beta[0, token].float().unsqueeze(-1) * (v[0, token].float() - predicted)
                state = state + key.unsqueeze(-1) * delta.unsqueeze(-2)
                read = torch.matmul(q[0, token].float().unsqueeze(-2), state).squeeze(-2)
                result[0, token] = (read * (128**-0.5)).to(q.dtype)
            states.append(state)
        return result, torch.stack(states)

    def verification(self, *inputs):
        return kda_verification(inputs)
