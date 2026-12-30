"""Guard receipt rules shared by nightly and PR CI. Pure CPU, no device imports."""

import hashlib
import json
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = 2
RESOLVED = "ssh_transport_verified_by_lineage_and_dsmi"


def fd_visibility_failure(code, guard):
    """Allow one new reservation only for a successful workload with a pure observation gap."""
    if not isinstance(guard, dict) or guard.get("observation_schema", 1) not in (1, SCHEMA):
        return False
    if guard.get("observation_schema") == SCHEMA and guard.get("observation_reason") not in (
        None,
        "fd_visibility",
        "probe_failure",
    ):
        return False
    failure = guard.get("failure_snapshot") or {}
    sample = failure.get("sample") or {}
    if not (
        code == guard.get("exit_code") == 78
        and guard.get("phase") == "finished"
        and guard.get("visibility_lost") is True
        and guard.get("conflict_detected") is False
        and guard.get("performance_valid") is False
        and guard.get("workload_completed") is True
        and guard.get("workload_exit_code") == 0
        and not guard.get("nonretryable_observation")
        and not guard.get("external_pids")
        and not sample.get("external_pids")
        and not sample.get("external_fd_pids")
        and not sample.get("errors")
        and failure.get("kind") == "device_visibility_lost"
    ):
        return False
    if sample.get("probe_error"):
        return (
            sample.get("state") == "unknown"
            and sample["probe_error"].get("type") == "TimeoutExpired"
            and sample.get("health") is None
            and sample.get("pid_query_rc") is None
            and not sample.get("unreadable_proc_pids")
        )
    errors = [e for e in sample.get("proc_fd_errors", []) if e.get("decision") != RESOLVED]
    return (
        sample.get("health") == {"rc": 0, "value": 0}
        and sample.get("pid_query_rc") == 0
        and sample.get("errors") == []
        and bool(errors)
        and all(e.get("errno") in (1, 13) and type(e.get("pid")) is int for e in errors)
        and {e["pid"] for e in errors} == set(sample.get("unreadable_proc_pids", []))
    )


def valid_segment(g, op):
    """A per-operator receipt remains distinct from the invalid batch receipt."""
    if g.get("observation_schema") != SCHEMA or not fd_visibility_failure(78, g):
        return False
    span = g.get("segments", {}).get(op, {})
    gaps = g.get("observation_gaps_ns", [])
    a, b = span.get("begin_ns"), span.get("end_ns")
    if not (
        span.get("valid") is True
        and type(a) is int
        and type(b) is int
        and 0 < a < b
        and len(g.get("summary_sha256", "")) == 64
        and gaps
        and g.get("reserved_logical_devices")
        == g.get("observed_workload_cards")
        == g.get("visible_logical_devices")
        == [5]
    ):
        return False
    for start, end in gaps:
        if (
            type(start) is not int
            or start <= 0
            or (end is not None and (type(end) is not int or end < start))
        ):
            return False
        if b >= start and (end is None or a <= end):
            return False
    return True


def valid_guard(g):
    return (
        g.get("observation_schema", 1) in (1, SCHEMA)
        and g.get("phase") == "finished"
        and g.get("workload_completed") is True
        and g.get("workload_exit_code") == g.get("exit_code") == 0
        and g.get("performance_valid") is True
        and g.get("visibility_lost") is False
        and g.get("conflict_detected") is False
        and (
            g.get("observation_schema", 1) == 1
            or (
                not g.get("observation_gaps_ns")
                and g.get("reserved_logical_devices")
                == g.get("observed_workload_cards")
                == g.get("visible_logical_devices")
                == [5]
            )
        )
    )


def verify_report(report, path, owner):
    g = report["guard"]
    if g.get("observation_schema") != SCHEMA or g.get("owner") != owner:
        raise ValueError("Incompatible guard version or reservation owner")
    code = report["code"]
    if (
        g.get("reserved_logical_devices") != [5]
        or g.get("visible_logical_devices") != [5]
        or g.get("observed_workload_cards") != [5]
    ):
        raise ValueError(f"Missing or wrong device for {owner}")
    if not (code == 0 and valid_guard(g) or fd_visibility_failure(code, g)):
        raise ValueError(f"Invalid reservation {owner}: {code}")
    if g.get("segments"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != g["summary_sha256"]:
            raise ValueError("Worker interval evidence changed")
    if code:
        print(f"::warning::Visibility gap in {owner}. Recheck affected operators only.", flush=True)


def verify_environment():
    result = json.loads(subprocess.check_output(["npu-guard", "protocol"], timeout=10))
    if (
        result.get("version") != SCHEMA
        or not result.get("segments")
        or not result.get("parent_watch")
    ):
        raise RuntimeError("Guard capability mismatch")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        folder = Path(os.environ["TILELANG_CACHE_DIR"])
        if not folder.is_dir() or not os.access(folder, os.W_OK | os.X_OK):
            raise RuntimeError("Compiler cache unavailable")
    if (
        os.environ.get("GITHUB_ACTIONS") == "true"
        and os.environ.get("GITHUB_REPOSITORY") == "yyttt6/TileOPs.github.io"
    ):
        cache = Path("/opt/tileops-ci/nightly-server2-20261103/evidence") / (
            "official-950-"
            + os.environ["GITHUB_RUN_ID"]
            + "-"
            + os.environ["GITHUB_RUN_ATTEMPT"]
            + "-cache.json"
        )
        identity = json.loads(cache.read_bytes())
        key = identity.pop("key")
        if key != hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest() or folder.resolve() != Path("/opt/tileops-ci/server2-20261030/cache") / (
            "tilelang-v1-" + key
        ):
            raise ValueError("Nightly compiler cache identity mismatch")
    sample = {
        "health": {"rc": 0, "value": 0},
        "pid_query_rc": 0,
        "errors": [],
        "unreadable_proc_pids": [3],
        "proc_fd_errors": [{"pid": 1, "errno": 13, "decision": RESOLVED}, {"pid": 3, "errno": 13}],
    }
    fixture = dict(
        phase="finished",
        exit_code=78,
        visibility_lost=True,
        conflict_detected=False,
        performance_valid=False,
        workload_completed=True,
        workload_exit_code=0,
        failure_snapshot=dict(kind="device_visibility_lost", sample=sample),
    )
    if not fd_visibility_failure(78, fixture) or fd_visibility_failure(
        78, dict(fixture, conflict_detected=True)
    ):
        raise RuntimeError("Guard recovery preflight failed")


def event(root, kind, **attrs):
    payload = {"time": time.time(), "event": kind, **attrs}
    with (Path(root) / "guard-events.jsonl").open("a") as f:
        f.write(json.dumps(payload) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if kind in ("observation", "retry", "failed", "cancelled"):
        severity = "warning" if kind in ("observation", "retry") else "error"
        print(f"::{severity}::{kind}: {json.dumps(attrs)}", flush=True)


@contextmanager
def cancellation(root):
    """A runner cancellation must not leave a separate device session behind."""
    previous = {}

    def stop(sig, frame):
        for s in previous:
            signal.signal(s, signal.SIG_IGN)
        event(root, "cancelled", signal=sig)
        raise SystemExit(128 + sig)

    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, stop)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def guarded(command, **kw):
    """Forward cancellation to the guard. It alone signals its owned process tree."""
    command = [*command[:2], "--parent-pid", str(os.getpid()), *command[2:]]
    proc = subprocess.Popen(command, **kw)
    try:
        while True:
            try:
                return subprocess.CompletedProcess(command, proc.wait(timeout=2))
            except subprocess.TimeoutExpired:
                # Guard owns cancellation and process supervision. This loop only
                # forwards its first warning to the Actions console in real time.
                if "--receipt" not in command or getattr(proc, "reported_gap", False):
                    continue
                try:
                    lock = json.loads(Path("/run/lock/ascend-npu/card-5.lock").read_bytes())
                    if (
                        lock["pid"] != proc.pid
                        or lock.get("owner") != command[command.index("--owner") + 1]
                    ):
                        continue
                    if lock.get("visibility_lost") or lock.get("conflict_detected"):
                        proc.reported_gap = True
                        receipt = Path(command[command.index("--receipt") + 1])
                        event(
                            receipt.parent,
                            "observation",
                            owner=lock["owner"],
                            reason=lock.get("observation_reason", "conflict"),
                        )
                except (ValueError, KeyError, OSError):
                    continue
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        raise


if __name__ == "__main__":
    verify_environment()
