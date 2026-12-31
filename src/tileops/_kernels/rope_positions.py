"""Ascend kernels for token-indexed, flattened queries and keys."""

import dataclasses
from abc import abstractmethod

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import Kernel, KernelInterface


@dataclasses.dataclass(frozen=True)
class RoPECall(CallSpec):
    """One rotation of a query and a key whose heads are flattened, at each token's row.

    The token count is not a fact of the call: a kernel serves any. ``key_heads`` is 0 for a
    call without a key.
    """

    interleaved: bool = False
    query_heads: int = 0
    key_heads: int = 0
    head_size: int = 0
    rotary_dim: int = 0
    max_position: int = 0
    dtype: torch.dtype | None = None
    position_dtype: torch.dtype = torch.int64
    # None for a call without offsets.
    offset_dtype: torch.dtype | None = None
    # In place, the elements from one token's query row to the next and from one key row to
    # the next (0 without a key); None for a call that writes new tensors.
    row_strides: tuple[int, int] | None = None


class RoPEPositionsFwdInterface(KernelInterface):
    """The contract both rotation conventions share; only the pairing differs."""

    request = RoPECall

    @abstractmethod
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        offsets: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Rotate each token's leading rotary columns, in place where ``call.row_strides`` is set.

        Token ``t`` reads table row ``positions[t] + offsets[t]`` (``positions[t]`` without
        offsets) and rotates the first
        ``call.rotary_dim`` columns of each head of ``call.head_size`` columns; the remaining
        columns are copied, or in place left as they are. A position outside
        ``[0, call.max_position)`` is clamped to the table rather than read out of bounds.

        Args:
            positions: ``[*S]`` in ``call.position_dtype``, ``int32`` or ``int64``, on
                ``call.device``, contiguous.
            query: ``[*S, call.query_heads * call.head_size]`` in ``call.dtype`` on
                ``call.device``; contiguous, or in place viewable as rows
                ``call.row_strides[0]`` elements apart of contiguous columns.
            key: ``[*S, call.key_heads * call.head_size]`` in the same dtype and device, laid
                out as ``query`` with rows ``call.row_strides[1]`` apart in place, or None;
                with ``call.key_heads`` 0 it may still be present, and empty.
            offsets: ``[*S]`` in ``call.offset_dtype``, ``int32`` or ``int64``, on
                ``call.device``, contiguous, or None where ``call.offset_dtype`` is. A call
                with offsets has a key.
            cos: The cosine table, ``(call.max_position, call.rotary_dim // 2)`` in
                ``call.dtype`` on ``call.device``, contiguous, row-major.
            sin: The sine table, in the same shape, dtype, device and layout.

        Returns:
            ``(query_out, key_out)``: ``query`` and ``key`` themselves in place, otherwise new
            contiguous tensors on ``call.device`` shaped and typed as them; ``key_out`` is None
            where ``key`` is.
        """


class AscendPositionKernel(Kernel, RoPEPositionsFwdInterface):
    devices = frozenset({"npu"})

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call

    def forward(self, positions, query, key, offsets, cos, sin):
        from tileops._kernels.ascend.rope.cos_sin import _rotate

        c = self.call
        index = positions.long().reshape(-1)
        if offsets is not None:
            index = index + offsets.reshape(-1).long()
        index = index.clamp(0, c.max_position - 1)

        def rotate(x, heads):
            if x is None:
                return None
            if x.numel() == 0:
                return x if c.row_strides is not None else x.clone()
            dtype = self.dtype_to_str(x.dtype)
            program = _rotate(
                index.numel(),
                heads,
                c.head_size,
                c.rotary_dim // 2,
                c.max_position,
                dtype,
                dtype,
                dtype,
                c.interleaved,
            )
            result = program(x.contiguous().view(-1), cos, sin, index).view_as(x)
            if c.row_strides is None:
                return result
            view = x.unflatten(-1, (heads, c.head_size))
            view[..., : c.rotary_dim].copy_(result.view_as(view)[..., : c.rotary_dim])
            return x

        return rotate(query, c.query_heads), rotate(key, c.key_heads)
