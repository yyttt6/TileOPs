"""Benchmark for the FP8 quantization op.

Workload shapes and dtypes come from the ops manifest; roofline FLOP and
byte counts come from the op's ``eval_roofline()``.
"""

import pytest

from benchmarks import api as bench
from benchmarks.baselines import (
    TORCH_COMPILE_TAG,
    VLLM_TAG,
    compiled_reference,
    private_inputs,
    vllm_op,
)
from tileops.quantization import FP8QuantPerTokenGroupFwdOp


@pytest.mark.parametrize("case", bench.cases(FP8QuantPerTokenGroupFwdOp), ids=lambda case: case.id)
def test_fp8_quant_bench(case) -> None:
    op = FP8QuantPerTokenGroupFwdOp(**case.arguments)
    op.request_tune()

    quantize = vllm_op(
        "per_token_group_quant_fp8", "model_executor.layers.quantization.utils.fp8_utils"
    )

    if case.arguments.get("group_size") is not None:
        params = case.arguments

        def grouped(x, out_q=None):
            rows = x.reshape(-1, x.size(-1))
            q, scales = quantize(
                rows,
                params["group_size"],
                eps=params["eps"],
                use_ue8m0=bool(params["use_ue8m0"]),
                out_q=None if out_q is None else out_q.view_as(rows),
            )
            return q.view_as(x), scales.view(*x.shape[:-1], -1).to(params["scale_dtype"]), None

        programs = {"torch-ref": case.torch, TORCH_COMPILE_TAG: compiled_reference(case.torch)}
        if not params["inplace"]:
            programs[VLLM_TAG] = grouped
        positions = (0,) if params["inplace"] else tuple(range(1, len(case.inputs)))
        bench.Runner(op, case).compare(
            {k: private_inputs(fn, case.inputs, *positions) for k, fn in programs.items()}
        )
        return

    def vllm_fn(x):
        values, scales = quantize(
            x.reshape(-1, x.shape[-1]), x.shape[-1], eps=1e-4, use_ue8m0=False
        )
        return values.reshape_as(x), scales.reshape(x.shape[:-1])

    bench.Runner(op, case).compare(
        {
            VLLM_TAG: vllm_fn,
            "torch-ref": case.reference,
            TORCH_COMPILE_TAG: compiled_reference(case.reference),
        }
    )
