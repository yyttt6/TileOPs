"""Device comparisons for extended workload signatures.

Use with --implementation-factory benchmarks.ascend.extensions:comparisons.
Every private state is restored by the runner outside the timed invocation.
"""

from benchmarks.api import Implementation
from benchmarks.ascend.torch_pair import torch_pair
from benchmarks.ascend.weight_only import w4a16_baselines
from benchmarks.baselines import private_inputs


def _qk(case):
    from workloads.norm import fused_qk_norm_rope_heads

    p = case.arguments
    n = p["num_heads"] + p["num_kv_heads"]

    def update(qkv, q_weight, k_weight, cache, positions):
        columns = n * q_weight.size(0)
        qkv[:, :columns].copy_(
            fused_qk_norm_rope_heads(
                qkv,
                q_weight,
                k_weight,
                cache,
                positions,
                p["num_heads"],
                p["num_kv_heads"],
                p["eps"],
                p["rope_layout"],
                p.get("zero_centered", False),
                p.get("mrope_section"),
                p.get("mrope_interleaved", False),
            )
        )
        return qkv

    return torch_pair(case, program=update, backend="npugraph_ex", written=(0,))


def comparisons(op_name, case):
    """Use a case's own call contract, including optional inputs and mutations."""
    call = case._call
    if op_name != call.signature.name:
        raise ValueError("Mismatched workload")
    if op_name == "GEMMW4A16FwdOp":
        return w4a16_baselines(op_name, case)
    if op_name == "GEMMFwdOp":
        return {"torch-matmul": Implementation(case.torch)}
    if op_name == "FusedQKNormRoPEFwdOp":
        return _qk(case)
    if op_name in {"CausalConv1dFwdOp", "CausalConv1dUpdateFwdOp"}:
        return {"torch-ref": private_inputs(case.torch, case.inputs, 2)}
    if op_name in {"DSADenseFwdOp", "DSAPagedFwdOp"} and "attn_sink" in call.signature.inputs:
        return {"torch-gather": Implementation(case.torch)}
    if op_name == "FusedTopKFwdOp":
        return {"torch-ref": Implementation(case.torch)}
    if op_name in {
        "FP8QuantPerTokenGroupFwdOp",
        "TopKTopPMaskFwdOp",
        "TopKSelectFwdOp",
        "RMSNormFwdOp",
        "FusedAddRMSNormFwdOp",
        "Mamba2FwdOp",
        "RoPEFwdOp",
        "RoPELlama31FwdOp",
        "LongRoPEFwdOp",
        "YaRNFwdOp",
    }:
        writes = getattr(call, "written", ())
        positions = tuple(i for i, name in enumerate(call.signature.inputs) if name in writes)
        return torch_pair(case, backend="npugraph_ex", written=positions)
    raise ValueError(f"Missing comparison for {op_name}/{case.id}")
