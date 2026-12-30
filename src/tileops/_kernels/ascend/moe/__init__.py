"""Ascend implementations of MoE routing boundaries."""

from tileops._kernels.ascend.moe.fused_topk import AscendFusedTopKKernel
from tileops._kernels.ascend.moe.grouped_gemm import AscendMoEGroupedGEMMKernel
from tileops._kernels.ascend.moe.grouped_mxfp4 import AscendMoEGroupedMXFP4Kernel
from tileops._kernels.ascend.moe.grouped_swiglu_quant import AscendGroupedSwiGLUQuantKernel
from tileops._kernels.ascend.moe.indexed_expert import (
    AscendIndexedExpertDownKernel,
    AscendIndexedExpertGateUpKernel,
    AscendIndexedRouteStatsKernel,
    AscendIndexedRouteStatsParallelKernel,
    AscendIndexedWeightedReduceKernel,
)
from tileops._kernels.ascend.moe.indexed_expert_fused import (
    AscendIndexedExpertDownFusedKernel,
    AscendIndexedExpertGateUpFusedKernel,
)
from tileops._kernels.ascend.moe.indexed_expert_grouped import (
    AscendIndexedExpertDownGroupedKernel,
    AscendIndexedExpertDownVectorWeightsKernel,
    AscendIndexedExpertGateUpGroupedKernel,
    AscendIndexedExpertGateUpVectorWeightsKernel,
)
from tileops._kernels.ascend.moe.indexed_expert_packed import (
    AscendIndexedExpertDownPackedKernel,
    AscendIndexedExpertGateUpPackedKernel,
)
from tileops._kernels.ascend.moe.indexed_expert_preload import (
    AscendIndexedExpertGateUpPreloadKernel,
)
from tileops._kernels.ascend.moe.large_pre_permute import AscendLargePrePermuteKernel
from tileops._kernels.ascend.moe.moe_grouped_gemm_fp8 import AscendMoEGroupedGEMMFP8Kernel
from tileops._kernels.ascend.moe.permute_align import AscendMoEPermuteAlignKernel
from tileops._kernels.ascend.moe.post_permute import AscendMoEPostPermuteKernel
from tileops._kernels.ascend.moe.pre_permute import AscendMoEPrePermuteKernel
from tileops._kernels.ascend.moe.shared_expert_mlp import AscendSharedExpertMLPKernel

__all__ = [
    "AscendFusedTopKKernel",
    "AscendGroupedSwiGLUQuantKernel",
    "AscendIndexedExpertDownFusedKernel",
    "AscendIndexedExpertDownGroupedKernel",
    "AscendIndexedExpertDownKernel",
    "AscendIndexedExpertDownPackedKernel",
    "AscendIndexedExpertDownVectorWeightsKernel",
    "AscendIndexedExpertGateUpFusedKernel",
    "AscendIndexedExpertGateUpGroupedKernel",
    "AscendIndexedExpertGateUpKernel",
    "AscendIndexedExpertGateUpPackedKernel",
    "AscendIndexedExpertGateUpPreloadKernel",
    "AscendIndexedExpertGateUpVectorWeightsKernel",
    "AscendIndexedRouteStatsKernel",
    "AscendIndexedRouteStatsParallelKernel",
    "AscendIndexedWeightedReduceKernel",
    "AscendLargePrePermuteKernel",
    "AscendMoEGroupedGEMMFP8Kernel",
    "AscendMoEGroupedGEMMKernel",
    "AscendMoEGroupedMXFP4Kernel",
    "AscendMoEPermuteAlignKernel",
    "AscendMoEPostPermuteKernel",
    "AscendMoEPrePermuteKernel",
    "AscendSharedExpertMLPKernel",
]
