"""Device comparisons for extended workload signatures.

Use with --implementation-factory benchmarks.ascend.extensions:comparisons.
Every private state is restored by the runner outside the timed invocation.
"""

from benchmarks.api import Implementation
from benchmarks.ascend.fla_toolkit import fla_toolkit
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


def _prefix_products(x, dim, dtype):
    """Compute every inclusive prefix by merging disjoint consecutive spans."""
    import torch

    current = x.movedim(dim, -1).float()
    count = current.shape[-1]
    distance = 1
    while distance < count:
        # Each lane merges the preceding span with its own, doubling the
        # covered length on each pass. No logarithms or sign assumptions.
        current = torch.cat(
            (current[..., :distance], current[..., :-distance] * current[..., distance:]), dim=-1
        )
        distance *= 2
    return current.movedim(-1, dim).to(dtype or x.dtype)


def _w4a8_matmul(activation, packed, group, channel, token, group_size):
    """Unpack low first with int32 masks on devices lacking uint8 bitwise-and."""
    import torch

    codes = torch.stack((packed.int() & 15, (packed >> 4).int()), dim=-1).flatten(1)
    signed = torch.where(codes < 8, codes, codes - 16)
    weight = signed.float() * group.float().repeat_interleave(group_size, dim=1)
    weight = weight.to(torch.float8_e4m3fn).float()
    product = activation.float() @ weight.T
    return (product * token[:, None] * channel[None, :]).bfloat16()


def comparisons(op_name, case):
    """Use a case's own call contract, including optional inputs and mutations."""
    call = case._call
    if op_name != call.signature.name:
        raise ValueError("Mismatched workload")
    if op_name in ("AdaLayerNormFwdOp", "AdaLayerNormZeroFwdOp"):
        # Native 16-bit layer_norm would round before modulation. Promote
        # until the final store to match the operator's single rounding.
        import torch

        def modulated(x, scale, shift, gate=None):
            rows = torch.nn.functional.layer_norm(
                x.float(), (x.size(-1),), eps=case.arguments["eps"]
            )
            out = scale.float() * rows + shift.float()
            if gate is not None:
                out = out * gate.float()
            return out.to(x.dtype)

        return torch_pair(case, backend="npugraph_ex", program=modulated)
    if op_name in ("GroupNormFwdOp", "FusedAddLayerNormFwdOp"):
        return torch_pair(case, backend="npugraph_ex")
    if op_name == "GQADenseFwdOp":
        from workloads.attention.gqa.dense import GQADensePrefillCall

        if isinstance(case.workload, GQADensePrefillCall):
            return torch_pair(case, backend="npugraph_ex", program=case.reference)
        return {"torch-ref": Implementation(case.reference)}
    if op_name in {"GQAVarlenFwdOp", "GQADenseWithLSEFwdOp", "GQAPagedFwdOp", "MHAPagedFwdOp"}:
        return {"torch-ref": Implementation(case.reference)}
    if op_name == "MLAKVCacheWriteFwdOp":

        def write(latent, rope, cache, slots, *_):
            rows = torch.cat((latent, rope), dim=-1)
            valid = slots >= 0
            cache.view(-1, rows.size(-1)).index_copy_(0, slots[valid].long(), rows[valid])
            return cache

        import torch

        if case.inputs[4] is not None or case.inputs[5] is not None:
            return {"torch-ref": Implementation(case.reference)}
        return {
            "torch-ref": Implementation(case.reference),
            "torch-index-copy": private_inputs(write, case.inputs, 2),
        }
    if op_name == "NSAVarlenFwdOp":
        from benchmarks.ascend.nsa_selection import comparisons as nsa_comparisons

        return nsa_comparisons(case)
    if op_name == "MoEGroupedGEMMFP8FwdOp":
        from workloads.fp8_experts import grouped_torch

        layout = call.params["layout"]

        def product(*a):
            return grouped_torch(*a, layout).bfloat16()

        return {"torch-grouped": Implementation(product)}
    if op_name == "MoEGroupedGEMMMXFP4FwdOp":
        from benchmarks.ascend.mxfp4 import comparisons as mx_pair

        return mx_pair(case)
    if op_name == "MoEPostPermuteFwdOp":
        return {"torch-ref": Implementation(case.reference)}
    if op_name == "CumprodFwdOp":
        # The native cumulative-product op can emit only STARS records on
        # Ascend 950. Keep it as the oracle and time this PyTorch device scan.
        dim, dtype = case.workload.dim, case.workload.out_dtype

        def scan(x):
            return _prefix_products(x, dim, dtype)

        return torch_pair(case, backend="npugraph_ex", program=scan)
    if op_name == "BMMFwdOp":
        return {"torch-bmm": Implementation(case.torch)}
    if op_name == "GroupedGEMMFwdOp":
        import torch

        # As in bench_grouped_gemm, specialize only the compiled Torch loop
        # to group boundaries that the manifest fixes.
        sizes = case.inputs[2].tolist()
        starts = case.inputs[3].tolist()
        bounds = tuple(
            (i, start, start + n)
            for i, (start, n) in enumerate(zip(starts, sizes, strict=True))
            if n
        )
        if case.arguments.get("trans_a") or not case.arguments.get("trans_b"):
            raise ValueError("The skew routing comparison expects NT")

        def loop(a, b, *_):
            return torch.cat([a[start:end] @ b[i].t().contiguous() for i, start, end in bounds])

        pair = torch_pair(case, backend="npugraph_ex", program=loop)
        pair["torch"] = Implementation(case.torch)
        return pair
    if op_name in ("GDNFwdOp", "KDAFwdOp") and "state_indices" in call.signature.inputs:
        from benchmarks.ascend.pooled_delta import fla_comparison

        pair = fla_comparison(op_name, case)
        pair["fla"] = fla_toolkit(pair["fla"])
        return pair
    if op_name == "GEMMFP8FwdOp":
        return {"torch-fp32-ref": Implementation(case.reference)}
    if op_name == "GEMMINT8W8A8FwdOp":
        import torch
        import torch_npu

        unit = case.inputs[2].new_ones((1,))
        dtype = case.workload.out_dtype

        def quant(a, b, sa, sb, bias=None):
            prod = torch_npu.npu_quant_matmul(a, b.T, unit, output_dtype=torch.int32).float()
            result = prod * sa * sb
            if bias is not None:
                result = result + bias.float()
            return result.to(dtype)

        return {"npu-quant-matmul": Implementation(quant)}
    if op_name == "GEMMW4A8FwdOp":

        def matmul(*args):
            return _w4a8_matmul(*args, case.workload.group_size)

        return {"torch-unpack-matmul": Implementation(matmul)}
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
        "DivFwdOp",
        "WhereFwdOp",
        "SiLUAndMulFwdOp",
        "ArgmaxFwdOp",
        "ArgminFwdOp",
        "CumsumFwdOp",
        "StdFwdOp",
        "VarFwdOp",
        "VarMeanFwdOp",
        "VectorNormFwdOp",
        "FP8QuantPerTokenGroupFwdOp",
        "TopKTopPMaskFwdOp",
        "TopKSelectFwdOp",
        "RMSNormFwdOp",
        "FusedAddRMSNormFwdOp",
        "Mamba2FwdOp",
        "RoPECosSinFwdOp",
        "RoPEFwdOp",
        "RoPELlama31FwdOp",
        "LongRoPEFwdOp",
        "YaRNFwdOp",
    }:
        if op_name == "FP8QuantPerTokenGroupFwdOp" and "inplace" in case.arguments:
            # Match _quantize_binder, including a caller-supplied output buffer.
            positions = (0,) if case.arguments["inplace"] else tuple(range(1, len(case.inputs)))
            return torch_pair(case, backend="npugraph_ex", written=positions)
        writes = getattr(call, "written", ())
        positions = tuple(i for i, name in enumerate(call.signature.inputs) if name in writes)
        return torch_pair(case, backend="npugraph_ex", written=positions)
    raise ValueError(f"Missing comparison for {op_name}/{case.id}")
