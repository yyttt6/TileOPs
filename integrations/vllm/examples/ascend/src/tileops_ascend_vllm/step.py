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
    """Paged NHD views of a layer's pool, with physical row IDs for this call."""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    block_table: torch.Tensor
    kv_slots: torch.Tensor

    def update(self, k, v):
        """Write new rows in place, then gather dense GQA inputs in logical order."""
        # Physical pages can include gaps between K and V. Flattening with
        # reshape would silently redirect writes into temporary storage.
        page_size = self.k_cache.shape[1]
        dst = (self.kv_slots // page_size, self.kv_slots % page_size)
        src = (self.block_table // page_size, self.block_table % page_size)
        self.k_cache[dst] = k
        self.v_cache[dst] = v
        return self.k_cache[src], self.v_cache[src]
