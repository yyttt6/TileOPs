"""Cross-check both generations of manifest rows without initializing a device."""

import pytest

from scripts.ci.ascend_compare_inventory import _json_value, differences
from tileops.manifest import entry_plan, instantiate, load_adts, load_manifest
from tileops.manifest._dialect import split_overload


@pytest.mark.parametrize(
    "name", [name for name, entry in load_manifest().items() if "overload" in entry]
)
def test_both_signatures(name):
    entry = load_manifest()[name]
    key, old, new = split_overload(entry)
    assert len(old["workloads"]) + len(new["workloads"]) == len(entry["workloads"])
    plan = entry_plan(name, entry, load_adts(), resolve=False)
    ids = set()
    for item, typed in ((old, False), (new, True)):
        assert item["workloads"]
        for row in item["workloads"]:
            assert (key in row) == typed
            for dtype in row.get("dtype_cases") or [{}]:
                call = instantiate(plan, row, dtype, metadata=False)
                assert call.signature.name == name
                assert tuple(call.signature.inputs) == tuple(item["signature"]["inputs"])
                assert call.case_id not in ids
                ids.add(call.case_id)


def test_diff_distinguishes_omission_and_null():
    row = {"params": {}, "tensors": {}, "scalars": {}}
    before = {"Sample": {"x": row}}
    after = {"Sample": {"x": dict(row, scalars={"optional": None})}}
    changes = list(differences(after, before))
    assert len(changes) == 1
    assert changes[0]["in_current"] and not changes[0]["in_required"]
    assert _json_value((0.0, float("inf"))) == [0.0, "inf"]
