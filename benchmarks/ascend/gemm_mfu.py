"""Count useful GEMM operations and score device interval unions across precisions.

The activation dtype selects the model's dense Cube rate. In particular, a kernel
expanding FP8 into FP16 does not get a smaller denominator. Padding, redundant
work, scale conversion and epilogues consume time but earn no extra products.
"""

import math
from dataclasses import dataclass
from statistics import fmean


@dataclass(frozen=True)
class Product:
    operations: int
    activation_dtype: str

    def ideal_us(self, *, cubes: int, rated_mhz: int) -> float:
        """Peak time for the useful work, at the board's rated clock."""
        if self.operations <= 0 or cubes <= 0 or rated_mhz <= 0:
            raise ValueError("Expected positive work, core count and rated frequency")
        if self.activation_dtype in ("float16", "bfloat16"):
            depth = 16
        elif self.activation_dtype in ("float8_e4m3fn", "int8"):
            depth = 32
        else:
            raise ValueError(f"Unknown Cube rate for {self.activation_dtype}")
        return self.operations / (2 * 16 * 16 * depth * cubes * rated_mhz)


def _valid_rows(layout, metadata, groups, capacity):
    """Count the rows defined by the actual MoE call, excluding holes and alignment."""
    if metadata is None:
        raise ValueError("MoE scoring requires the measured call's layout metadata")
    if "masked" in layout:
        limit = layout["masked"]["max_m"]
        if len(metadata) != groups or any(not 0 <= size <= limit for size in metadata):
            raise ValueError("Invalid expert counts")
        return sum(metadata)
    spec = layout["contiguous"]
    if spec["metadata_kind"] == "per_row":
        if len(metadata) != capacity:
            raise ValueError("Missing expert IDs")
        return sum(0 <= index < groups for index in metadata)
    if spec["metadata_kind"] != "physical_psum" or len(metadata) != groups:
        raise ValueError("Unknown grouped GEMM metadata")
    alignment = spec["alignment"]
    valid = previous = 0
    for end in metadata:
        start = -(-previous // alignment) * alignment
        if not previous <= end <= capacity:
            raise ValueError("Invalid expert offset")
        valid += max(0, end - start)
        previous = end
    return valid


def product(op: str, params: dict, *, metadata=None) -> Product:
    """Use benchmark Case.params and, for MoE only, layout_metadata.tolist()."""
    if op in ("GEMMW8A16FwdOp", "MoEGroupedGEMMSwiGLUQuantFwdOp"):
        # Packed experts have no alignment holes. The weight width counts both
        # projections even though SwiGLU returns only half as many channels.
        (rows, k), dtype = params["x"]
        return Product(2 * rows * k * params["weight"][0][-1], dtype)
    shape, dtype = params["a"] if "a" in params else params["activation"]
    if op.startswith("MoEGroupedGEMM"):
        groups, n, _ = params["b"][0]
        rows = _valid_rows(params["layout"], metadata, groups, math.prod(shape[:-1]))
        # Both halves of a gated projection are computed, even on fused routes.
        return Product(2 * rows * n * shape[-1], dtype)
    if op == "GroupedGEMMFwdOp" and params["trans_a"]:
        # M is partitioned among groups. Each partial reduction contributes once.
        return Product(2 * shape[0] * math.prod(params["d"][0][-2:]), dtype)
    if op not in {
        "GroupedGEMMFwdOp",
        "GEMMFwdOp",
        "GEMMFP8FwdOp",
        "GEMMINT8W8A8FwdOp",
        "GEMMW4A16FwdOp",
        "GEMMW4A8FwdOp",
        "BMMFwdOp",
        "BMMFP8FwdOp",
    }:
        raise ValueError(f"Unsupported op {op}")
    k = shape[-2] if params.get("trans_a") else shape[-1]
    return Product(2 * math.prod(params["d"][0]) * k, dtype)


def summarize(samples: list[tuple[Product, float]], *, cubes: int, rated_mhz: int) -> dict:
    """Each case contributes its arithmetic mean device busy time in microseconds."""
    if not samples or any(not math.isfinite(t) or t <= 0 for _, t in samples):
        raise ValueError("Expected at least one case and finite positive durations")
    ideal = [work.ideal_us(cubes=cubes, rated_mhz=rated_mhz) for work, _ in samples]
    actual = [t for _, t in samples]
    ratios = [a / b for a, b in zip(ideal, actual, strict=True)]
    return {
        "count": len(samples),
        "passed": sum(value >= 0.90 for value in ratios),
        "mean_mfu": fmean(ratios),
        "overall_mfu": math.fsum(ideal) / math.fsum(actual),
    }


def engineering_target(
    work: Product,
    *,
    cubes: int,
    rated_mhz: int,
    logical_bytes: int,
    bandwidth_tb_s: float,
    fixed_us: float,
) -> float:
    """Estimate a shape-specific target without changing the 90% pass threshold.

    Model a single pass over the inputs and outputs with perfect overlap
    between transfers and compute, plus a fixed cost. Bandwidth is decimal
    TB/s. Both bandwidth and fixed cost are assumptions for the measured board.
    Cache reuse, conversion kernels and repeated reads can change actual time.
    """
    if logical_bytes <= 0 or not math.isfinite(bandwidth_tb_s) or bandwidth_tb_s <= 0:
        raise ValueError("Expected positive logical bytes and finite positive bandwidth")
    if not math.isfinite(fixed_us) or fixed_us < 0:
        raise ValueError("Expected a finite nonnegative fixed cost")
    ideal = work.ideal_us(cubes=cubes, rated_mhz=rated_mhz)
    transfer = logical_bytes / (bandwidth_tb_s * 1e6)
    return min(0.90, ideal / (fixed_us + max(ideal, transfer)))
