import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ascend_public_scope import OVERLOADS, PUBLIC_OPERATORS, require_full_inventory, select_public


@pytest.mark.smoke
def test_retirements_and_both_positional_overloads():
    assert len(PUBLIC_OPERATORS) == 212
    assert len(OVERLOADS) == 6
    assert set(OVERLOADS).isdisjoint(PUBLIC_OPERATORS)
    retired = ["RoPENeoxPositionIdsFwdOp", "MHCPreFwdOp", "MHCPostFwdOp"]
    assert select_public([*OVERLOADS, *retired, "NotInReleaseOp"]) == [
        "ClampFwdOp",
        "LerpFwdOp",
        "MaskedFillFwdOp",
    ]
    require_full_inventory(PUBLIC_OPERATORS)
    with pytest.raises(ValueError, match="ClampFwdOp"):
        require_full_inventory(PUBLIC_OPERATORS - {"ClampFwdOp"})


@pytest.mark.smoke
def test_unified_overloads_are_the_only_public_names():
    from benchmarks._cases.elementwise import ENTRIES
    from tileops import elementwise
    from tileops.manifest import load_manifest

    manifest = load_manifest()
    for legacy, public in OVERLOADS.items():
        assert not hasattr(elementwise, legacy)
        assert legacy not in manifest and legacy not in ENTRIES
        assert public in elementwise.__all__ and public in manifest and public in ENTRIES
