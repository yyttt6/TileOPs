"""Case factories of the rope family."""

from benchmarks._cases import Entry, default_binder
from benchmarks.api import Implementation
from benchmarks.baselines import private_inputs
from workloads.rope import RoPECall, RoPECosSinCall


def _rope_case(call):
    if "positions" in call.signature.inputs:
        from workloads.positioned_rope import RoPECall as Positioned

        return Positioned(call)
    return RoPECall(call)


def _rotation(op, case):
    bound = default_binder(op, case)
    if not case.arguments.get("inplace"):
        return bound
    return private_inputs(bound.run, case.inputs, 1, 2)


ENTRIES = {
    name: Entry(_rope_case, binder=_rotation)
    for name in (
        "RoPEFwdOp",
        "RoPELlama31FwdOp",
        "YaRNFwdOp",
        "LongRoPEFwdOp",
        "RoPENeoxPositionIdsFwdOp",
    )
}


def _rope_cos_sin(op, case) -> Implementation:
    """The op on a private ``x`` where it rotates ``x`` in place."""
    if not case.arguments["inplace"]:
        return default_binder(op, case)
    return private_inputs(op, case.inputs, 0)


ENTRIES.update(
    {
        "RoPECosSinFwdOp": Entry(RoPECosSinCall, binder=_rope_cos_sin),
    }
)
