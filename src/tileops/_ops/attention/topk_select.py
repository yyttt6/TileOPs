from typing import ClassVar, Mapping

import torch

from tileops._kernels.attention.topk_select import (
    TopKSelectCall,
    TopKSelectFwdInterface,
    TopKSelectKernel,
)
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops.typed.op_base import Op
from tileops.backend import Target

__all__ = ["TopKSelectFwdOp"]


class TopKSelectFwdOp(Op):
    """The ``top_k`` highest-scoring key positions of each query row's own window.

    It returns attention key positions only, where ``FusedTopKFwdOp`` returns routing
    weights and expert ids from router logits and ``TopKMaskFwdOp`` returns the logits
    with every entry outside the top k set to ``-inf``.

    Row ``(b, s, g)`` selects from ``logits[b, s, starts[b, s]:ends[b, s], g]``.

    Two deviations from ``torch.topk``, which returns its indices sorted:

    - The indices come back in no particular order along the ``top_k`` axis. Two calls on
      one input select the same positions and may place them in different slots.
    - A window holding fewer than ``top_k`` positions fills the rest with ``seq_len_kv``,
      one past the last key, which selects nothing.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"topk_select_kernel": TopKSelectKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "topk_select": TopKSelectFwdInterface
    }

    def roofline_data_terms(self) -> "dict[str, int]":
        """The scores this call's windows hold, which its flops and score reads follow."""
        from tileops._perf.formulas import topk_select_window_scores

        return {"window_scores": topk_select_window_scores(self.last_call)}

    def __init__(
        self,
        top_k: int,
        *,
        fill_value: int | None = None,
        pool_size: int = 1,
        tail_align: int | None = None,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            top_k: Manifest ``params.top_k``, ``int``.
            fill_value: Value for unused slots. None selects the expanded key count.
            pool_size: Positions represented by each selected key.
            tail_align: Alignment of a supplied tail relative to the live selection.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.top_k = top_k
        self.fill_value = fill_value
        self.pool_size = pool_size
        self.tail_align = tail_align
        self.out_dtype = torch.int32

        super().__init__(target=target)

    def forward(
        self,
        logits: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        *,
        offset: int | torch.Tensor = 0,
        tail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select each query row's ``top_k`` highest-scoring keys inside its window.

        Args:
            logits: Scores [batch, seq_len, seq_len_kv, kv_group], ``float32``.
            starts: First key of each row's window [batch, seq_len], ``int32``.
            ends: One past the last key of each row's window [batch, seq_len], ``int32``.

            offset: Scalar or per-batch offset for selected positions.
            tail: Per-query indices to splice after the selected positions.

        Returns:
            Expanded indices and optional tail with shape [batch, seq_len, kv_group, width].
        """
        batch, seq_len, seq_len_kv, kv_group = logits.shape
        original_keys = seq_len_kv
        if seq_len_kv < self.top_k:
            # Keep the physical score extent legal for the selector. The caller's
            # window stays unchanged, so the added positions remain unreachable.
            logits = torch.nn.functional.pad(logits, (0, 0, 0, self.top_k - seq_len_kv))
            seq_len_kv = self.top_k
        logits = logits.contiguous()
        starts, ends = starts.contiguous(), ends.contiguous()
        kernel = self.kernel_for(
            "topk_select",
            lambda: TopKSelectCall(
                batch=batch,
                seq_len=seq_len,
                seq_len_kv=seq_len_kv,
                kv_group=kv_group,
                topk=self.top_k,
                dtype=logits.dtype,
                out_dtype=self.out_dtype,
                device=logits.device,
            ),
        )
        selected = kernel(logits, starts, ends)
        if (
            original_keys == seq_len_kv
            and self.pool_size == 1
            and self.fill_value is None
            and isinstance(offset, int)
            and offset == 0
            and tail is None
        ):
            return selected
        width = self.top_k * self.pool_size
        fill = original_keys * self.pool_size if self.fill_value is None else self.fill_value
        shift = offset.reshape(-1, 1, 1, 1) if isinstance(offset, torch.Tensor) else offset
        expanded = (selected * self.pool_size + shift).unsqueeze(-1)
        within = torch.arange(self.pool_size, device=logits.device, dtype=torch.int32)
        result = torch.where((selected < original_keys).unsqueeze(-1), expanded + within, fill)
        positions = result.flatten(-2)
        if tail is None:
            return positions
        extra = tail.reshape(batch, seq_len, 1, -1).expand(-1, -1, kv_group, -1)
        joined = torch.cat((positions, extra), dim=-1)
        if self.tail_align is None:
            return joined
        live = (ends - starts).clamp(0, self.top_k) * self.pool_size
        cut = ((live + self.tail_align - 1) // self.tail_align * self.tail_align).clamp_max(width)
        cut = cut[:, :, None, None]
        slots = torch.arange(joined.shape[-1], device=logits.device)
        source = torch.where(
            slots < cut,
            slots,
            torch.where(
                slots < cut + extra.shape[-1], width + slots - cut, slots - extra.shape[-1]
            ),
        )
        return joined.gather(-1, source.expand_as(joined))
