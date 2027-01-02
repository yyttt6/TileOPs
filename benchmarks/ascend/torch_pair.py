"""Use a native NPU graph backend for the compiled PyTorch comparison."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from benchmarks.api import Implementation
from benchmarks.baselines import private_inputs


@dataclass
class GraphEvidence:
    backend: str
    graphs: list[str] = field(default_factory=list)
    executions: int = 0


def _compile(fn: Callable, evidence: GraphEvidence) -> Callable:
    if torch._dynamo.config.suppress_errors:
        raise RuntimeError("Disable Dynamo error suppression for NPU benchmarks")
    if evidence.backend == "torchair":
        import torchair

        target = torchair.get_npu_backend()
    elif evidence.backend == "npugraph_ex":
        target = torch._dynamo.lookup_backend("npugraph_ex")
    else:
        raise ValueError(f"Unsupported NPU compiler: {evidence.backend}")

    def compile_graph(gm, inputs):
        if not any(node.op.startswith("call_") for node in gm.graph.nodes):
            raise RuntimeError("The NPU comparison captured no computation")
        executable = target(gm, inputs)
        if executable is gm or executable == gm.forward:
            raise RuntimeError("The backend returned the eager graph")
        evidence.graphs.append(gm.code)

        def execute(*args):
            out = executable(*args)
            evidence.executions += 1
            return out

        return execute

    compiled = torch.compile(fn, backend=compile_graph, fullgraph=True, dynamic=False)

    @torch.no_grad()
    def run(*args):
        count = evidence.executions
        out = compiled(*args)
        if not evidence.graphs or evidence.executions != count + 1:
            raise RuntimeError("Expected one NPU graph execution per call")
        return out

    run.evidence = evidence
    return run


def torch_pair(case, *, backend="torchair", program=None, written=()):
    """Give eager and compiled calls distinct, resettable state and the same input data."""
    fn = case.torch if program is None else program
    if not callable(fn):
        raise ValueError(f"Missing PyTorch implementation for {case.id}")
    torch._dynamo.reset()
    compiled = _compile(fn, GraphEvidence(backend))

    def wrap(run):
        if written:
            return private_inputs(run, case.inputs, *written)
        return Implementation(run)

    return {"torch": wrap(fn), "torch-compile-" + backend.replace("_", "-"): wrap(compiled)}


def npu_baselines(op_name, case):
    """Pass this factory to the public Ascend benchmark runner.

    TorchAir GE and TileLang load incompatible TVM modules in this process.
    Use NPU graph replay with explicit graph execution checks.
    """
    if op_name != case._call.signature.name:
        raise ValueError("Mismatched manifest call")
    if not callable(getattr(case.workload, "torch_program", None)):
        raise ValueError(f"{op_name} needs a separate PyTorch implementation")
    writes = getattr(case._call, "written", ())
    positions = tuple(i for i, name in enumerate(case._call.signature.inputs) if name in writes)
    return torch_pair(case, backend="npugraph_ex", written=positions)
