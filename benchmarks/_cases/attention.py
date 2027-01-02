"""Case factories of the attention family."""

from typing import Any

from benchmarks._cases import Entry, default_binder
from benchmarks.api import Implementation
from benchmarks.baselines import private_inputs
from workloads.attention.block_index_prepare import BlockIndexPrepareCall
from workloads.attention.dsa import DSADecodeCall, DSAPagedCall, DSASeparateKVWorkload
from workloads.attention.expanded_topk import ExpandedTopKCall
from workloads.attention.fp8_lightning_indexer import FP8LightningIndexerCall
from workloads.attention.gated_pool_compress import (
    GatedPoolCompressFwdCall,
    gated_pool_compress_result,
)
from workloads.attention.gqa.bwd import GQABwdCall
from workloads.attention.gqa.dense import (
    GQADenseDecodeCall,
    GQADensePrefillCall,
    GQADenseWithLSECall,
)
from workloads.attention.gqa.paged import GQAPagedCall
from workloads.attention.gqa.varlen import GQAVarlenCall, GQAVarlenScaledCall
from workloads.attention.merge_states import MergeAttentionStatesCall
from workloads.attention.mha import DenseMHAWorkload, MHADecodePagedCall
from workloads.attention.mla import (
    MLADecodeCall,
    MLADenseBwdCall,
    MLAPagedCall,
    MLAVarlenBwdCall,
    MLAVarlenCall,
)
from workloads.attention.mla_cache_write import MLAKVCacheWriteCall, mla_cache_write_result
from workloads.attention.nsa import NSACompressedFwdCall, NSAFwdCall, NSATopKCall
from workloads.attention.paged_cache_gather import PagedKVCacheGatherCall
from workloads.attention.paged_cache_write import (
    PagedKVCacheWriteCall,
    paged_cache_write_result,
)
from workloads.attention.relu_index_scores import ReLUIndexScoresCall
from workloads.attention.topk_select import TopKSelectCall
from workloads.rotary_rows import FP8LightningIndexQueryCall


def _gqa_dense_workload(call: Any) -> Any:
    """Use the full dense reference for prefill, windows, or optional inputs."""
    if (
        call.indices["S_q"] != 1
        or call.present("q_scale")
        or call.present("rope_cos")
        or call.present("sinks")
        or call.params["window_size_left"] >= 0
        or call.params["window_size_right"] >= 0
    ):
        return GQADensePrefillCall(call)
    return GQADenseDecodeCall(call)


def _gqa_varlen_workload(call: Any) -> Any:
    """A call passing the FP8 scales takes the scaled reference.

    A rotating 16-bit call keeps the unscaled one: its rotation is a baseline concern, not a
    different reference.
    """
    if call.present("q_scale"):
        return GQAVarlenScaledCall(call)
    return GQAVarlenCall(call)


def _paged_cache_gather_binder(op, case):
    """Time the write-only gather on its private destination."""
    return private_inputs(default_binder(op, case).run, case.inputs, len(case.inputs) - 1)


def _paged_cache_write_binder(op: Any, case: Any) -> Implementation:
    """The op on private pages it scatters k and v into, returning both caches."""
    return private_inputs(lambda *args: paged_cache_write_result(op, *args), case.inputs, 2, 3)


def _mla_cache_write_binder(op: Any, case: Any) -> Implementation:
    """The op on a private cache it writes kv_c and k_pe into, returning the cache."""
    return private_inputs(lambda *args: mla_cache_write_result(op, *args), case.inputs, 2)


def _topk_select_workload(call):
    if (
        call.params["fill_value"] is not None
        or call.params["pool_size"] != 1
        or call.params["tail_align"] is not None
        or call.present("tail")
        or "offset" in call.tensors
        or call.scalars.get("offset", 0)
        or call.indices["S_kv"] < call.indices["top_k"]
    ):
        return ExpandedTopKCall(call)
    return TopKSelectCall(call)


def _block_index_prepare(op, case):
    def run(*args):
        return (*op(*args), args[6], args[7])

    return private_inputs(run, case.inputs, 6, 7)


def _nsa_case(call):
    if "cu_seqlens_k" in call.signature.inputs:
        from workloads.attention.nsa import NSASelectedCall

        return NSASelectedCall(call)
    return NSAFwdCall(call)


def _dense_case(call):
    if "attn_sink" in call.signature.inputs:
        from workloads.attention.selected_rows import DSADecodeCall as Selected

        return Selected(call)
    return DSADecodeCall(call)


def _paged_case(call):
    if "attn_sink" in call.signature.inputs:
        from workloads.attention.selected_rows import DSAPagedCall as Paged

        return Paged(call)
    return DSAPagedCall(call)


ENTRIES = {
    "PagedKVCacheGatherFwdOp": Entry(
        PagedKVCacheGatherCall, binder=_paged_cache_gather_binder, count_copies=True
    ),
    "MergeAttentionStatesFwdOp": Entry(MergeAttentionStatesCall, count_copies=True),
    "GQADenseBwdOp": Entry(GQABwdCall),
    "GQADenseFwdOp": Entry(_gqa_dense_workload, count_copies=True),
    "GQADenseWithLSEFwdOp": Entry(GQADenseWithLSECall),
    "GQAVarlenFwdOp": Entry(_gqa_varlen_workload),
    "GQAPagedFwdOp": Entry(GQAPagedCall),
    "PagedKVCacheWriteFwdOp": Entry(PagedKVCacheWriteCall, binder=_paged_cache_write_binder),
    "MHAPagedFwdOp": Entry(MHADecodePagedCall),
    "DenseMHAFwdOp": Entry(DenseMHAWorkload, count_copies=True),
    "MLADenseDecodeFwdOp": Entry(MLADecodeCall, count_copies=True),
    "MLAVarlenFwdOp": Entry(MLAVarlenCall),
    "MLADenseBwdOp": Entry(MLADenseBwdCall),
    "MLAVarlenBwdOp": Entry(MLAVarlenBwdCall),
    "MLAKVCacheWriteFwdOp": Entry(MLAKVCacheWriteCall, binder=_mla_cache_write_binder),
    "MLAPagedFwdOp": Entry(MLAPagedCall),
    "DSADenseFwdOp": Entry(_dense_case),
    "DSAPagedFwdOp": Entry(_paged_case),
    "DSASeparateKVFwdOp": Entry(DSASeparateKVWorkload),
    "NSACompressedVarlenFwdOp": Entry(NSACompressedFwdCall),
    "NSATopKVarlenFwdOp": Entry(NSATopKCall),
    "NSAVarlenFwdOp": Entry(_nsa_case),
    "ReLUIndexScoresFwdOp": Entry(ReLUIndexScoresCall),
    "BlockIndexPrepareFwdOp": Entry(BlockIndexPrepareCall, binder=_block_index_prepare),
    "TopKSelectFwdOp": Entry(_topk_select_workload),
    "FP8LightningIndexerFwdOp": Entry(FP8LightningIndexerCall, count_copies=True),
}


def _gated_pool_compress_binder(op: Any, case: Any) -> Implementation:
    """The op on private rings it writes, returning its entries, valid flags and both rings."""
    return private_inputs(lambda *args: gated_pool_compress_result(op, *args), case.inputs, 3, 4)


ENTRIES.update(
    {
        "GatedPoolCompressFwdOp": Entry(
            GatedPoolCompressFwdCall, binder=_gated_pool_compress_binder
        ),
    }
)


ENTRIES["FP8LightningIndexQueryFwdOp"] = Entry(FP8LightningIndexQueryCall)
