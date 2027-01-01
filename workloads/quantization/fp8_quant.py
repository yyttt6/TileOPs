from dataclasses import dataclass
from typing import Any

import torch

from workloads.device import run_device
from workloads.numerics import Custom, assert_quantized
from workloads.quantization.quantize import bitwise_verification, round_up_to_power_of_two
from workloads.workload_base import WorkloadBase


class FP8QuantWorkload(WorkloadBase):
    def __init__(
        self, batch: int, seq_len_kv: int, kv_group: int, index_dim: int, in_dtype: torch.dtype
    ):
        self.batch = batch
        self.seq_len_kv = seq_len_kv
        self.kv_group = kv_group
        self.index_dim = index_dim
        self.in_dtype = in_dtype

    @classmethod
    def from_call(cls, call: Any) -> "FP8QuantWorkload":
        """The workload of one manifest call of ``FP8QuantPerTokenGroupFwdOp``."""
        if call.params.get("group_size"):
            return GroupedFP8Workload.from_call(call)
        shape, dtype = call.tensors["x"]
        return cls(*shape, getattr(torch, dtype))

    def gen_inputs(self) -> tuple[torch.Tensor]:
        x = torch.randn(
            self.batch,
            self.seq_len_kv,
            self.kv_group,
            self.index_dim,
            dtype=self.in_dtype,
            device=run_device(),
        )
        return (x,)

    def ref_program(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len_kv, kv_group, index_dim)
        x = x.float()
        amax_value = torch.abs(x).amax(dim=-1, keepdim=True).clamp(min=1e-4)
        scale = amax_value / 448.0
        q = torch.clamp(x / scale, min=-448.0, max=448.0).to(torch.float8_e4m3fn)
        return q, scale.squeeze(dim=-1)

    def verification(self, *inputs):
        from workloads.numerics import Custom, assert_quantized

        return Custom(assert_quantized, "FP8 codes and scales")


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


@dataclass(eq=False)
class GroupedFP8Workload(WorkloadBase):
    """Group-wise FP8 quantization of a ``shape`` tensor, groups of ``group_size`` columns."""

    shape: tuple[int, ...]
    group_size: int
    in_dtype: torch.dtype
    eps: float = 1e-10
    out_q: bool = False
    use_ue8m0: bool | None = None
    scale_dtype: torch.dtype = torch.float32
    inplace: bool = False

    def __post_init__(self) -> None:
        self.shape = tuple(self.shape)

    @classmethod
    def from_call(cls, call: Any) -> "GroupedFP8Workload":
        """The workload of one manifest call of ``FP8QuantPerTokenGroupFwdOp``."""
        shape, dtype = call.tensors["x"]
        params = call.params
        return cls(
            shape,
            params["group_size"],
            getattr(torch, dtype),
            params["eps"],
            call.specs["out_q"] is not None,
            params["use_ue8m0"],
            getattr(torch, params["scale_dtype"]),
            params["inplace"],
        )

    def gen_inputs(self) -> tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape, dtype=self.in_dtype, device=run_device())
        if not self.out_q:
            return (x,)
        return x, torch.empty(self.shape, dtype=torch.float8_e4m3fn, device=run_device())

    def ref_program(self, x: torch.Tensor, out_q: torch.Tensor | None = None) -> tuple:
        """:func:`fp8_quant_per_group`, filling ``(q, scale, None)`` or ``(None, None, x)``."""
        # NPU casts to E8M0 and device frexp need not exist. Use independent
        # host arithmetic for the exact UE8M0 oracle only. The timed program
        # below stays entirely on the device.
        if self.use_ue8m0 and x.device.type == "npu":
            result = fp8_quant_per_group(
                x.cpu(), self.group_size, self.eps, True, self.scale_dtype, self.inplace
            )
            if self.inplace:
                return None, None, result.to(x.device)
            return (*(t.view(torch.uint8).to(x.device).view(t.dtype) for t in result), None)
        out = fp8_quant_per_group(
            x.clone() if self.inplace else x,
            self.group_size,
            self.eps,
            self.use_ue8m0,
            self.scale_dtype,
            self.inplace,
        )
        return (None, None, out) if self.inplace else (*out, None)

    def verification(self, *inputs):
        if not self.use_ue8m0:

            def check(actual, expected):
                assert actual[2] is expected[2] is None
                assert_quantized(actual[:2], expected[:2])

            return Custom(check, "FP8 codes, scales and empty reconstruction")

        # A power-of-two scale makes x / scale exact, so only the rounding to e4m3 remains.
        return bitwise_verification("UE8M0 codes, scales and fake-quantized values, bit for bit")

    def torch_program(self, x, out_q=None):
        """Quantize on the input device, including all requested writes."""
        groups = x.float().reshape(-1, self.group_size)
        peak = torch.amax(groups.abs(), 1, keepdim=True).clamp_min(self.eps)
        scale = peak / 448.0
        if self.use_ue8m0:
            bits = scale.clamp_min(2.0**-126).view(torch.int32)
            scale = ((bits + 8388607) & 2139095040).view(torch.float32)
        q = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        if self.inplace:
            x.copy_((q.float() * scale).view_as(x))
            return None, None, x
        q = q.view_as(x)
        if out_q is not None:
            out_q.view(torch.uint8).copy_(q.view(torch.uint8))
            q = out_q
        if self.scale_dtype == torch.float8_e8m0fnu:
            # Each rounded bit pattern is exactly e * 2**23. The FP32 cast
            # and power-of-two scaling retain all eight bits of e.
            scale = (scale.view(torch.int32).float() * (2.0**-23)).byte().view(self.scale_dtype)
        return q, scale.view(*x.shape[:-1], x.shape[-1] // self.group_size), None
