"""Case factories of the moe family."""

import torch

from benchmarks._cases import Entry
from benchmarks.api import Implementation
from workloads.fp8_experts import (
    IndexedExpertDownFP8Workload,
    IndexedExpertGateUpFP8Workload,
    MoEGroupedGateUpFP8Workload,
)
from workloads.moe import (
    FusedMoESharedExpertWorkload,
    FusedMoEWorkload,
    FusedTopKWorkload,
    IndexedExpertMLPWorkload,
    MoEExpertMLPWorkload,
    MoEExpertsWorkload,
    MoEGroupedGEMMFP8Workload,
    MoEGroupedGEMMMXFP4Workload,
    MoEGroupedGEMMWorkload,
    MoEPermuteAlignWorkload,
    MoEPostPermuteWorkload,
    MoEPrePermuteWithScalesWorkload,
    MoEPrePermuteWorkload,
    SharedExpertMLPWorkload,
)


def _private_output(op, case) -> Implementation:
    """The op writing a private ``out`` buffer, which it overwrites whole, so no reset."""
    output = torch.empty_like(case.inputs[0])

    def run(*args):
        return op(*args, out=output)

    return Implementation(run=run, args=case.inputs)


def _topk_inputs(workload) -> tuple:
    """The router logits, and the correction bias only where the call passes one."""
    gating_output, correction_bias, expert_ids = workload.gen_inputs()
    if expert_ids is not None:
        return gating_output, correction_bias, expert_ids
    return (gating_output,) if correction_bias is None else (gating_output, correction_bias)


ENTRIES = {
    "FusedTopKFwdOp": Entry(FusedTopKWorkload, inputs=_topk_inputs),
    "MoEPermuteAlignFwdOp": Entry(MoEPermuteAlignWorkload),
    "IndexedExpertGateUpFP8FwdOp": Entry(IndexedExpertGateUpFP8Workload),
    "IndexedExpertDownFP8FwdOp": Entry(IndexedExpertDownFP8Workload),
    "MoEGroupedGateUpFP8FwdOp": Entry(MoEGroupedGateUpFP8Workload),
    "MoEPrePermuteWithScalesFwdOp": Entry(MoEPrePermuteWithScalesWorkload),
    "MoEPrePermuteFwdOp": Entry(MoEPrePermuteWorkload),
    "MoEPostPermuteFwdOp": Entry(MoEPostPermuteWorkload),
    "MoEGroupedGEMMFwdOp": Entry(MoEGroupedGEMMWorkload),
    "MoEGroupedGEMMFP8FwdOp": Entry(MoEGroupedGEMMFP8Workload),
    "MoEExpertMLPFwdOp": Entry(MoEExpertMLPWorkload),
    "FusedMoEExpertsFwdOp": Entry(MoEExpertsWorkload, count_copies=True, binder=_private_output),
    "IndexedExpertMLPFwdOp": Entry(
        IndexedExpertMLPWorkload, count_copies=True, binder=_private_output
    ),
    "FusedMoEFwdOp": Entry(FusedMoEWorkload, count_copies=True),
    "FusedMoESharedExpertFwdOp": Entry(FusedMoESharedExpertWorkload, count_copies=True),
    "SharedExpertMLPFwdOp": Entry(SharedExpertMLPWorkload, count_copies=True),
}

ENTRIES.update(
    {
        "MoEGroupedGEMMMXFP4FwdOp": Entry(MoEGroupedGEMMMXFP4Workload),
    }
)
