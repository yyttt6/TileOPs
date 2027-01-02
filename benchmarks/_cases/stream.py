"""Benchmark calls for residual stream operations."""

from benchmarks._cases import Entry
from benchmarks.baselines import private_inputs
from workloads.sequence_modeling.gated_decode import (
    FusedGatedDeltaNetDecodeWorkload,
    GatedResidualMixWorkload,
    GatedResidualProjectionWorkload,
    IndexedAttentionDecodeWorkload,
    IndexedMoEResidualWorkload,
    MoEResidualMergeWorkload,
)
from workloads.sequence_modeling.gated_stream_mean import GatedStreamMeanWorkload
from workloads.sequence_modeling.residual_stream_inject import ResidualStreamInjectWorkload


def _states(*positions):
    def bind(op, case):
        def execute(*args):
            return op(*args), *(args[i] for i in positions)

        return private_inputs(execute, case.inputs, *positions)

    return bind


ENTRIES = {
    "GatedResidualMixFwdOp": Entry(GatedResidualMixWorkload),
    "GatedResidualProjectionFwdOp": Entry(GatedResidualProjectionWorkload),
    "FusedGatedDeltaNetDecodeFwdOp": Entry(FusedGatedDeltaNetDecodeWorkload, binder=_states(3, 4)),
    "MoEResidualMergeFwdOp": Entry(MoEResidualMergeWorkload),
    "IndexedMoEResidualFwdOp": Entry(IndexedMoEResidualWorkload),
    "IndexedAttentionDecodeFwdOp": Entry(IndexedAttentionDecodeWorkload, binder=_states(6, 7)),
    "GatedStreamMeanFwdOp": Entry(GatedStreamMeanWorkload),
    "ResidualStreamInjectFwdOp": Entry(ResidualStreamInjectWorkload),
}
