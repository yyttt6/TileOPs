"""Compare resolved public workload inventories without creating device tensors.

Run once in each checkout to produce a JSON inventory. In the integrated tree,
pass the original and upstream inventories to verify the union of their IDs and
the shape/dtype contracts. An inventory result does not certify device support.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from tileops.manifest import entry_plan, instantiate, load_adts, load_manifest


def _tensor(spec):
    if isinstance(spec, tuple):
        return [_tensor(x) for x in spec]
    values = spec.values
    digest = None
    if values is not None:
        encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()
    return [list(spec.shape), spec.dtype, getattr(spec, "cpu", False), digest]


def _literal(value):
    if hasattr(value, "kind") and hasattr(value, "fields"):
        return {value.kind: value.fields}
    raise TypeError(f"Unknown manifest literal: {type(value)}")


def _json_value(value):
    """Normalize non-finite scalar arguments such as the unbounded norm order."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if hasattr(value, "kind") and hasattr(value, "fields"):
        return _json_value(_literal(value))
    return value


def inventory():
    result = {}
    adts = load_adts()
    for name, item in load_manifest().items():
        plan = entry_plan(name, item, adts, resolve=False)
        cases = {}
        for row in item["workloads"]:
            for dtype in row.get("dtype_cases") or [{}]:
                call = instantiate(plan, row, dtype)
                if call.case_id in cases:
                    raise ValueError(f"Duplicate {name}/{call.case_id}")
                tensors = {k: _tensor(v) for k, v in call.specs.items() if v is not None}
                cases[call.case_id] = {
                    "tensors": tensors,
                    "params": call.params,
                    "scalars": getattr(call, "scalars", {}),
                }
        result[name] = cases
    return _json_value(result)


def differences(current, required):
    for name, rows in required.items():
        if name not in current:
            yield {"op": name, "missing": "operator"}
        for case_id, before in rows.items():
            after = current.get(name, {}).get(case_id)
            if after is None:
                yield {"op": name, "case_id": case_id, "missing": "workload"}
                continue
            for field in ("tensors", "params", "scalars"):
                left, right = before[field], after[field]
                for key in sorted(set(left) | set(right)):
                    if key not in left or key not in right or left[key] != right[key]:
                        yield {
                            "op": name,
                            "case_id": case_id,
                            "field": field,
                            "key": key,
                            "in_required": key in left,
                            "in_current": key in right,
                            "required": left.get(key),
                            "current": right.get(key),
                        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--upstream", type=Path)
    args = parser.parse_args()
    data = json.dumps(inventory(), default=_literal, sort_keys=True)
    args.output.write_text(data + "\n")
    current = json.loads(data)
    print(f"{len(current)} operators, {sum(map(len, current.values()))} workloads")
    failed = False
    for name, path in (("original", args.original), ("upstream", args.upstream)):
        if not path:
            continue
        changes = list(differences(current, _json_value(json.loads(path.read_text()))))
        args.output.with_suffix(f".{name}.json").write_text(json.dumps(changes, indent=2) + "\n")
        print(f"{name}: {len(changes)} differences")
        failed |= any("missing" in change or change["field"] == "tensors" for change in changes)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
