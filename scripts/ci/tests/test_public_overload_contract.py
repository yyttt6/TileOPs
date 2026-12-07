import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_contracts import comparison_identity as identity


@pytest.mark.smoke
def test_scalar_and_zero_dim_tensor_are_distinct_and_missing_bound_is_explicit():
    tensor = [[32, 8], "float16"]
    old = {"input": tensor, "max": tensor, "output": tensor}
    assert identity("ClampTensorFwdOp", "small", old) == identity(
        "ClampFwdOp", "small", {**old, "min": None}
    )
    scalar = {"input": tensor, "value": 0.0}
    assert identity("MaskedFillScalarFwdOp", "16M-float16", scalar) == identity(
        "MaskedFillFwdOp", "16M-number-float16", scalar
    )
    assert identity("MaskedFillFwdOp", "small", scalar) != identity(
        "MaskedFillFwdOp", "small", {**scalar, "value": [[], "float16"]}
    )
    assert identity("LerpFwdOp", "small", {"weight": 0.25}) != identity(
        "LerpScalarFwdOp", "small", {"weight": 0.5}
    )
