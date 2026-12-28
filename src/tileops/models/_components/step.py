"""One dense text request. Only the caller owns persistent KV storage."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Step:
    positions: torch.Tensor
    cache_length: int
    decode: bool
    cos_sin: tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class AttentionState:
    """Flat token views of a layer's pool, with physical row IDs for this call."""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    block_table: torch.Tensor
    kv_slots: torch.Tensor

    def update(self, k, v):
        """Write new rows in place, then gather dense GQA inputs in logical order."""
        self.k_cache.index_copy_(0, self.kv_slots, k)
        self.v_cache.index_copy_(0, self.kv_slots, v)
        return (
            self.k_cache.index_select(0, self.block_table),
            self.v_cache.index_select(0, self.block_table),
        )
