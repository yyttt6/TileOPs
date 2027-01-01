"""Contracts imported from the typed upstream manifest revision."""

TYPED_OPS = frozenset(
    {
        "GatedStreamMeanFwdOp",
        "ResidualStreamInjectFwdOp",
        "ReLUIndexScoresFwdOp",
        "BMMW8A16FwdOp",
        "BlockIndexPrepareFwdOp",
        "FusedRMSNormRoPEFwdOp",
        "FP8LightningIndexQueryFwdOp",
        "MoEPrePermuteWithScalesFwdOp",
        "GatedResidualMixFwdOp",
        "GatedResidualProjectionFwdOp",
        "FusedGatedDeltaNetDecodeFwdOp",
        "MoEResidualMergeFwdOp",
        "IndexedMoEResidualFwdOp",
        "IndexedAttentionDecodeFwdOp",
        "HyperConnectionPostPreFwdOp",
        "IndexedExpertGateUpFP8FwdOp",
        "IndexedExpertDownFP8FwdOp",
        "MoEGroupedGateUpFP8FwdOp",
        "GEMMFwdOp",
        "RMSNormFwdOp",
        "FusedAddRMSNormFwdOp",
        "MoEGroupedGEMMFP8FwdOp",
        "TopKSelectFwdOp",
        "SiLUAndMulFwdOp",
        "MoEPostPermuteFwdOp",
        "FP8QuantPerTokenGroupFwdOp",
        "TopKTopPMaskFwdOp",
        "FusedTopKFwdOp",
        "Mamba2FwdOp",
        "ClampFwdOp",
        "ConcatFwdOp",
        "LerpFwdOp",
        "MaskedFillFwdOp",
        "EmbeddingFwdOp",
        "FP4QuantPerGroupFwdOp",
        "GatedPoolCompressFwdOp",
        "HyperConnectionHeadFwdOp",
        "HyperConnectionPostFwdOp",
        "HyperConnectionPreFwdOp",
        "MaskedScatterFwdOp",
        "MoEGroupedGEMMMXFP4FwdOp",
        "NGramHashFwdOp",
        "RMSNormGatedFwdOp",
        "RoPECosSinFwdOp",
    }
)


def split_overload(entry):
    """Separate the two signatures while keeping one ordered public workload list.

    A required row field unique to the additional constructor identifies its
    rows. The existing entry and call parser keep their original behavior.
    """
    original = dict(entry)
    extra = original.pop("overload")
    key = extra["on"]
    rows = entry.get("workloads", [])
    original["workloads"] = [r for r in rows if key not in r]
    typed = {
        **original,
        "signature": extra["signature"],
        "roofline": extra["roofline"],
        "workloads": [r for r in rows if key in r],
    }
    return key, original, typed


def typed_entry(name, entry):
    """Use the registered dialect for full entries, not anonymous signature fragments.

    The legacy public signature checker also accepts fragments carrying only
    a signature. A name used for diagnostics need not denote a registry entry.
    """
    return name in TYPED_OPS and "family" in entry
