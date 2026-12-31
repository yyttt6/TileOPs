"""Cold graph-boundary tests for the added Ascend operators."""

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes, register_compile_contract
from tileops.attention import (
    BlockIndexPrepareFwdOp,
    FP8LightningIndexQueryFwdOp,
    ReLUIndexScoresFwdOp,
)
from tileops.gemm import BMMW8A16FwdOp
from tileops.moe import (
    IndexedExpertDownFP8FwdOp,
    IndexedExpertGateUpFP8FwdOp,
    MoEGroupedGateUpFP8FwdOp,
    MoEPrePermuteWithScalesFwdOp,
)
from tileops.norm import FusedRMSNormRoPEFwdOp
from tileops.sequence_modeling import (
    FusedGatedDeltaNetDecodeFwdOp,
    GatedResidualMixFwdOp,
    GatedResidualProjectionFwdOp,
    GatedStreamMeanFwdOp,
    HyperConnectionPostPreFwdOp,
    IndexedAttentionDecodeFwdOp,
    IndexedMoEResidualFwdOp,
    MoEResidualMergeFwdOp,
    ResidualStreamInjectFwdOp,
)
from workloads.device import run_device
from workloads.numerics import compare_outputs

_EXAMPLES = (
    (BlockIndexPrepareFwdOp, "decode-small-cache-float32"),
    (FP8LightningIndexQueryFwdOp, "dsv4-flash-decode-bfloat16"),
    (ReLUIndexScoresFwdOp, "decode-512"),
    (BMMW8A16FwdOp, "ds-v4-flash-wo-a-decode"),
    (IndexedExpertGateUpFP8FwdOp, "qwen3-235b-b1-dec"),
    (IndexedExpertDownFP8FwdOp, "qwen3-235b-b1-dec"),
    (MoEPrePermuteWithScalesFwdOp, "decode-t32-ids-only-float16"),
    (MoEGroupedGateUpFP8FwdOp, "ds-v3-ep8-prefill-up"),
    (FusedRMSNormRoPEFwdOp, "dsv4-flash-kv-decode"),
    (HyperConnectionPostPreFwdOp, "dsv4-flash-t1-float32"),
    (GatedStreamMeanFwdOp, "flash-next-512"),
    (GatedResidualMixFwdOp, "decode-2048-r192"),
    (GatedResidualProjectionFwdOp, "decode-2048-k3072"),
    (FusedGatedDeltaNetDecodeFwdOp, "decode-h24-g3"),
    (MoEResidualMergeFwdOp, "decode-2048-s2"),
    (IndexedMoEResidualFwdOp, "decode-k1"),
    (IndexedAttentionDecodeFwdOp, "two-splits"),
    (ResidualStreamInjectFwdOp, "flash-next-512"),
)
for cls, _ in _EXAMPLES:
    register_compile_contract(cls)


@pytest.mark.smoke
@pytest.mark.parametrize("op_type,case_id", _EXAMPLES)
def test_ascend_operator_boundary(op_type, case_id):
    from benchmarks.api import cases

    if torch.device(run_device()).type != "npu":
        pytest.skip("Requires the Ascend backend")
    case = next(c for c in cases(op_type) if c.id == case_id)
    try:
        call = case._call
        ref = case.reference(*case.inputs)

        def inputs():
            return tuple(
                x.clone() if key in call.written else x
                for key, x in zip(call.signature.inputs, case.inputs, strict=True)
            )

        torch._dynamo.reset()
        op = op_type(**case.arguments)
        compiled = torch.compile(op, backend="npugraph_ex", fullgraph=True, dynamic=False)
        for fn in (compiled, op):
            values = inputs()
            args, kw = call.signature.forward_arguments(values)
            output = fn(*args, **kw)
            if call.written:
                states = tuple(
                    x
                    for key, x in zip(call.signature.inputs, values, strict=True)
                    if key in call.written
                )
                output = (*(output if isinstance(output, tuple) else (output,)), *states)
            compare_outputs(output, ref, case.verification)
        assert_op_owns_graph_nodes(op, *args, **kw)
    finally:
        case._release()
        torch._dynamo.reset()
