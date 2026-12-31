"""CPU checks for useful work accounting and mixed-precision aggregation."""

import pytest

pytestmark = pytest.mark.smoke


def test_dense_and_batched_rates():
    from benchmarks.ascend.gemm_mfu import product

    half = product("GEMMFwdOp", {"a": ((4096, 7168), "bfloat16"), "d": ((4096, 4096), "bfloat16")})
    assert half.operations == 2 * 4096**2 * 7168
    assert half.ideal_us(cubes=36, rated_mhz=1650) == pytest.approx(half.operations / 486604800)
    batch = product(
        "BMMFP8FwdOp", {"a": ((2, 4096, 7168), "float8_e4m3fn"), "d": ((2, 4096, 4096), "bfloat16")}
    )
    assert batch.ideal_us(cubes=36, rated_mhz=1650) == half.ideal_us(cubes=36, rated_mhz=1650)


def test_low_bit_weights_and_grouped_reduction():
    from benchmarks.ascend.gemm_mfu import product

    packed = product(
        "GEMMW4A8FwdOp", {"activation": ((3, 128), "float8_e4m3fn"), "d": ((3, 24), "bfloat16")}
    )
    assert packed.operations == 2 * 3 * 24 * 128
    grouped = product(
        "GroupedGEMMFwdOp",
        {"a": ((17, 24), "float16"), "trans_a": True, "d": ((4, 24, 32), "float16")},
    )
    assert grouped.operations == 2 * 17 * 24 * 32


@pytest.mark.parametrize(
    ("layout", "metadata", "count"),
    [
        ({"masked": {"max_m": 4}}, [4, 1], 5),
        ({"contiguous": {"alignment": 4, "metadata_kind": "physical_psum"}}, [1, 6], 3),
        ({"contiguous": {"alignment": 4, "metadata_kind": "per_row"}}, [0, 0, 2, 2, 1, 1, 1, 2], 5),
    ],
)
def test_moe_counts_valid_rows_and_both_projection_halves(layout, metadata, count):
    from benchmarks.ascend.gemm_mfu import product

    p = {
        "a": ((8, 128), "bfloat16"),
        "b": ((2, 64, 128), "bfloat16"),
        "output": ((8, 32), "bfloat16"),
        "layout": layout,
        "activation": "silu_and_mul",
    }
    with pytest.raises(ValueError, match="metadata"):
        product("MoEGroupedGEMMFwdOp", p)
    assert product("MoEGroupedGEMMFwdOp", p, metadata=metadata).operations == 2 * count * 128 * 64


def test_summary_does_not_average_performance_ratios_for_total():
    from benchmarks.ascend.gemm_mfu import Product, summarize

    samples = [(Product(8192 * 9, "float16"), 10.0), (Product(16384, "int8"), 4.0)]
    result = summarize(samples, cubes=1, rated_mhz=1)
    assert result["passed"] == 1
    assert result["mean_mfu"] == pytest.approx(0.575)
    assert result["overall_mfu"] == pytest.approx(10 / 14)
    with pytest.raises(ValueError):
        summarize([(samples[0][0], 0.0)], cubes=1, rated_mhz=1)


def test_estimate_is_separate_from_the_pass_threshold():
    from benchmarks.ascend.gemm_mfu import Product, engineering_target, summarize

    board = {"cubes": 36, "rated_mhz": 1650}
    model = {"bandwidth_tb_s": 3.5, "fixed_us": 1.5}
    decode = Product(2 * 2112 * 7168, "bfloat16")
    traffic = 2 * (2112 * 7168 + 7168 + 2112)
    target = engineering_target(decode, logical_bytes=traffic, **board, **model)
    assert target == pytest.approx(decode.ideal_us(**board) / (1.5 + traffic / 3.5e6))
    assert 0 < target < 0.01
    assert summarize([(decode, decode.ideal_us(**board) / target)], **board)["passed"] == 0
    prefill = Product(2 * 4096**3, "float16")
    assert engineering_target(prefill, logical_bytes=6 * 4096**2, **board, **model) == 0.90
    with pytest.raises(ValueError):
        engineering_target(decode, logical_bytes=traffic, bandwidth_tb_s=0, fixed_us=0, **board)


@pytest.mark.parametrize(
    ("op", "dtype", "weight"),
    [
        ("GEMMW8A16FwdOp", "bfloat16", (256, 512)),
        ("MoEGroupedGEMMSwiGLUQuantFwdOp", "int8", (4, 256, 512)),
    ],
)
def test_weight_only_and_packed_int8_work(op, dtype, weight):
    from benchmarks.ascend.gemm_mfu import product

    work = product(op, {"x": ((65, 256), dtype), "weight": (weight, "int8")})
    assert work.operations == 2 * 65 * 256 * 512
    assert work.activation_dtype == dtype
