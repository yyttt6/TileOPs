"""Ascend backend registration for the standalone packed raw-gate KDA op."""

import functools
from typing import ClassVar

import tilelang
import torch
from tilelang.carver.arch.driver import get_num_cube_cores

from tileops._kernels.ascend.linear_attention.kda_prefill import (
    BLOCK_T,
    DIM_K,
    DIM_V,
    MAX_SEQS,
    output,
    prepare,
    state,
)
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.linear_attention.call_spec import KDAAscendCall, KDAAscendFwdInterface
from tileops.backend._registry import register_kernel_type


@functools.lru_cache(maxsize=128)
def _compile_stages(heads: int, sequences: int, aligned: bool, cores: int):
    common = dict(
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )
    return (
        tilelang.compile(
            prepare(heads, heads, sequences, aligned, cores),
            out_idx=[-6, -5, -4, -3, -2, -1],
            **common,
        ),
        tilelang.compile(state(heads, sequences, aligned, cores), out_idx=[-3, -2, -1], **common),
        tilelang.compile(output(heads, sequences, aligned, cores), out_idx=[-1], **common),
    )


def _as_fp32(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.dtype == torch.float32:
        return tensor
    if tensor.dtype == torch.bfloat16:
        return tensor.float()
    raise TypeError(f"{name} must be float32 or bfloat16")


def normalize_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    initial_state: torch.Tensor | None,
):
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("q must be packed BSND with B=1")
    total = q.shape[1]
    if total <= 0 or total > 2**31 - 1:
        raise ValueError("total_tokens must be in 1..2147483647")
    heads = q.shape[2]
    if k.shape != q.shape:
        raise ValueError(f"k must have shape {tuple(q.shape)}")
    if v.shape != (1, total, heads, DIM_V) or q.shape[3] != DIM_K:
        raise ValueError(f"q/k/v must have K=V={DIM_K} and H=HV")
    if raw_g.shape != (1, total, heads, DIM_K):
        raise ValueError(f"raw_g must have shape {(1, total, heads, DIM_K)}")
    if beta.shape != (1, total, heads):
        raise ValueError(f"beta must have shape {(1, total, heads)}")
    if heads <= 0 or heads % 2:
        raise ValueError("value-head count must be even")
    if any(tensor.dtype != torch.bfloat16 for tensor in (q, k, v, beta)):
        raise TypeError("q, k, v, and beta must be torch.bfloat16")
    if raw_g.dtype != torch.float32:
        raise TypeError("raw_g must be torch.float32")
    if a_log.shape != (heads,) or dt_bias.shape != (heads * DIM_K,):
        raise ValueError(f"a_log/dt_bias must have shapes {(heads,)} and {(heads * DIM_K,)}")
    a_log = _as_fp32(a_log, "a_log")
    dt_bias = _as_fp32(dt_bias, "dt_bias")
    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, total], dtype=torch.int64, device=q.device)
    if cu_seqlens.dtype != torch.int64 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be an int64 vector of length num_seqs + 1")
    num_seqs = cu_seqlens.numel() - 1
    if num_seqs > MAX_SEQS:
        raise ValueError(f"num_seqs must be <= {MAX_SEQS}")
    host_cu = [int(value) for value in cu_seqlens.detach().to("cpu").tolist()]
    if host_cu[0] != 0 or host_cu[-1] != total:
        raise ValueError("cu_seqlens must start at 0 and end at total_tokens")
    if any(host_cu[i] > host_cu[i + 1] for i in range(num_seqs)):
        raise ValueError("cu_seqlens must be nondecreasing")
    if initial_state is None:
        initial_state = torch.zeros(
            (num_seqs, heads, DIM_K, DIM_V), dtype=torch.float32, device=q.device
        )
    elif (
        initial_state.shape != (num_seqs, heads, DIM_K, DIM_V)
        or initial_state.dtype != torch.float32
    ):
        raise ValueError(
            f"initial_state must be float32 with shape {(num_seqs, heads, DIM_K, DIM_V)}"
        )
    tensors = (q, k, v, raw_g, beta, a_log, dt_bias, cu_seqlens, initial_state)
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("all inputs must be contiguous")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all inputs must reside on the same device")
    aligned = all((host_cu[index + 1] - host_cu[index]) % BLOCK_T == 0 for index in range(num_seqs))
    return a_log, dt_bias, cu_seqlens, initial_state, heads, num_seqs, aligned


class AscendKDAPrefillKernel(Kernel, KDAAscendFwdInterface):
    """Three-stage Cube KDA with dynamic token counts and runtime alignment selection."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: KDAAscendCall) -> str | None:
        if call.dtype != torch.bfloat16:
            return "requires bfloat16 activations"
        if call.heads <= 0 or call.heads % 2:
            return "requires a positive even head count"
        if not 1 <= call.sequences <= MAX_SEQS:
            return f"requires 1..{MAX_SEQS} packed sequences"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: KDAAscendCall) -> Entry:
        return call, lambda: cls(call)

    def __init__(self, call: KDAAscendCall) -> None:
        """Bind head and sequence counts; compile stages when alignment is observed.

        Args:
            call: BF16 activation type, head count, sequence count and device.
        """
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.cores = int(get_num_cube_cores(device_id=self.device_index) or 0)
        if self.cores <= 0:
            raise RuntimeError("cannot determine the Ascend Cube core count")

    def forward(
        self, q, k, v, raw_g, beta, a_log, dt_bias, cu_seqlens=None, initial_state=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate the current offsets and run prepare, state propagation and output.

        Args:
            q: BF16 [1, S, H, 128] queries.
            k: BF16 keys shaped like q.
            v: BF16 values shaped like q.
            raw_g: FP32 raw gates shaped like q.
            beta: BF16 [1, S, H] update strengths.
            a_log: FP32 or BF16 [H] log rates.
            dt_bias: FP32 or BF16 [H * 128] biases.
            cu_seqlens: INT64 [N + 1] offsets or None for one sequence.
            initial_state: FP32 [N, H, 128, 128] state or None for zero.

        Returns:
            Fresh attention output and final state, without modifying any input.
        """
        tensors = dict(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            beta=beta,
            a_log=a_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
        )
        self._require_devices(
            **{name: value for name, value in tensors.items() if value is not None}
        )
        a_log, dt_bias, cu_seqlens, initial_state, heads, sequences, aligned = normalize_inputs(
            q, k, v, raw_g, beta, a_log, dt_bias, cu_seqlens, initial_state
        )
        if (heads, sequences) != (self.call.heads, self.call.sequences):
            raise ValueError("input heads and sequence count disagree with the call specification")
        # A short two-head sequence has too few independent tiles for the full grid.
        # The same entry can later receive more tokens, so choose at call time.
        cores = self.cores
        if cores == 32 and heads == 2 and sequences == 1 and q.shape[1] <= 129:
            cores = 16
        # Alignment depends on offset values, which may change without changing tensor metadata.
        prepare_kernel, state_kernel, output_kernel = _compile_stages(
            heads, sequences, aligned, cores
        )
        w, u, qg, kg, aqk, dec = prepare_kernel(q, k, v, raw_g, beta, cu_seqlens, a_log, dt_bias)
        h, vn, final_state = state_kernel(w, u, kg, dec, initial_state, cu_seqlens)
        output_tensor = output_kernel(qg, aqk, h, vn, cu_seqlens)
        return output_tensor, final_state


register_kernel_type("KDAAscFwdOp", "ascend", AscendKDAPrefillKernel)
