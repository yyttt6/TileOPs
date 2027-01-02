"""Benchmark case factories for hyper_connection."""

from benchmarks._cases import Entry
from workloads.sequence_modeling.hyper_connection import (
    HyperConnectionHeadWorkload,
    HyperConnectionPostPreCall,
    HyperConnectionPostWorkload,
    HyperConnectionPreCall,
)

ENTRIES = {"HyperConnectionPostPreFwdOp": Entry(HyperConnectionPostPreCall)}

ENTRIES.update(
    {
        "HyperConnectionHeadFwdOp": Entry(HyperConnectionHeadWorkload.from_call),
        "HyperConnectionPostFwdOp": Entry(HyperConnectionPostWorkload.from_call),
        "HyperConnectionPreFwdOp": Entry(HyperConnectionPreCall),
    }
)
