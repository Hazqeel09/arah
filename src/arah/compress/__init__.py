"""Weight compression formats, plans, partition certificates, and compiled artifacts."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from arah.compress.error import ExactError, HalfStepViolation, exact_error, half_step_violations
from arah.compress.formats import (
    AliasOf,
    Cast,
    CastDtype,
    ComputeDtype,
    Dequant,
    Drop,
    GroupSize,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    LowRank,
    LowRankConstruction,
    MethodClass,
    PackedTensors,
    QuantRTN,
    ScaleDtype,
    TensorFormat,
    bytes_of,
    format_from_json,
    pack,
    unpack,
)

if TYPE_CHECKING:
    from arah.compress.artifact import (
        FORMAT,
        MANIFEST_FILE,
        MANIFEST_MAX_BYTES,
        WEIGHTS_FILE,
        CompiledArtifact,
        EmbeddedModuleSpec,
        EmbeddedTensorMeta,
        PackedBlobMeta,
        commit_compiled,
        read_compiled,
        write_compiled,
    )
    from arah.compress.certificate import (
        CERT_FORMAT,
        UNACCOUNTED_SAMPLE_LIMIT,
        ModuleErrorSummary,
        PackedBlobSpec,
        PartitionCertificate,
        TensorCertEntry,
        certify,
    )
    from arah.compress.pareto import (
        ALLOCATION_FORMAT,
        CANDIDATE_TABLE_FORMAT,
        SELECTION_FORMAT,
        Allocation,
        ArmOutcome,
        CandidateRow,
        CandidateTable,
        FormatSelection,
        SelectionRule,
        candidate_table,
        frontier,
        hypervolume,
        measure,
        module_sensitivity,
        random_allocation,
        select,
    )
    from arah.compress.plan import (
        PLAN_FORMAT,
        CompressionPlan,
        PlanRule,
    )

__all__ = [
    "ALLOCATION_FORMAT",
    "CANDIDATE_TABLE_FORMAT",
    "CERT_FORMAT",
    "FORMAT",
    "MANIFEST_FILE",
    "MANIFEST_MAX_BYTES",
    "PLAN_FORMAT",
    "SELECTION_FORMAT",
    "UNACCOUNTED_SAMPLE_LIMIT",
    "WEIGHTS_FILE",
    "AliasOf",
    "Allocation",
    "ArmOutcome",
    "CandidateRow",
    "CandidateTable",
    "Cast",
    "CastDtype",
    "CompiledArtifact",
    "CompressionPlan",
    "ComputeDtype",
    "Dequant",
    "Drop",
    "EmbeddedModuleSpec",
    "EmbeddedTensorMeta",
    "ExactError",
    "FormatSelection",
    "GroupSize",
    "HalfStepViolation",
    "Int4Group",
    "Int8Channel",
    "Int8Group",
    "Keep",
    "LowRank",
    "LowRankConstruction",
    "MethodClass",
    "ModuleErrorSummary",
    "PackedBlobMeta",
    "PackedBlobSpec",
    "PackedTensors",
    "PartitionCertificate",
    "PlanRule",
    "QuantRTN",
    "ScaleDtype",
    "SelectionRule",
    "TensorCertEntry",
    "TensorFormat",
    "bytes_of",
    "candidate_table",
    "certify",
    "commit_compiled",
    "exact_error",
    "format_from_json",
    "frontier",
    "half_step_violations",
    "hypervolume",
    "measure",
    "module_sensitivity",
    "pack",
    "random_allocation",
    "read_compiled",
    "select",
    "unpack",
    "write_compiled",
]

# Lazy PEP 562 exports so importing `arah.compress` or `arah.compress.formats`
# does not eagerly import POSIX-only modules (`artifact.py`, `arah.store.repo`).
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PLAN_FORMAT": ("arah.compress.plan", "PLAN_FORMAT"),
    "CompressionPlan": ("arah.compress.plan", "CompressionPlan"),
    "PlanRule": ("arah.compress.plan", "PlanRule"),
    "CERT_FORMAT": ("arah.compress.certificate", "CERT_FORMAT"),
    "UNACCOUNTED_SAMPLE_LIMIT": ("arah.compress.certificate", "UNACCOUNTED_SAMPLE_LIMIT"),
    "ModuleErrorSummary": ("arah.compress.certificate", "ModuleErrorSummary"),
    "PackedBlobSpec": ("arah.compress.certificate", "PackedBlobSpec"),
    "PartitionCertificate": ("arah.compress.certificate", "PartitionCertificate"),
    "TensorCertEntry": ("arah.compress.certificate", "TensorCertEntry"),
    "certify": ("arah.compress.certificate", "certify"),
    "FORMAT": ("arah.compress.artifact", "FORMAT"),
    "MANIFEST_FILE": ("arah.compress.artifact", "MANIFEST_FILE"),
    "MANIFEST_MAX_BYTES": ("arah.compress.artifact", "MANIFEST_MAX_BYTES"),
    "WEIGHTS_FILE": ("arah.compress.artifact", "WEIGHTS_FILE"),
    "CompiledArtifact": ("arah.compress.artifact", "CompiledArtifact"),
    "EmbeddedModuleSpec": ("arah.compress.artifact", "EmbeddedModuleSpec"),
    "EmbeddedTensorMeta": ("arah.compress.artifact", "EmbeddedTensorMeta"),
    "PackedBlobMeta": ("arah.compress.artifact", "PackedBlobMeta"),
    "commit_compiled": ("arah.compress.artifact", "commit_compiled"),
    "read_compiled": ("arah.compress.artifact", "read_compiled"),
    "write_compiled": ("arah.compress.artifact", "write_compiled"),
    "ALLOCATION_FORMAT": ("arah.compress.pareto", "ALLOCATION_FORMAT"),
    "CANDIDATE_TABLE_FORMAT": ("arah.compress.pareto", "CANDIDATE_TABLE_FORMAT"),
    "SELECTION_FORMAT": ("arah.compress.pareto", "SELECTION_FORMAT"),
    "Allocation": ("arah.compress.pareto", "Allocation"),
    "ArmOutcome": ("arah.compress.pareto", "ArmOutcome"),
    "CandidateRow": ("arah.compress.pareto", "CandidateRow"),
    "CandidateTable": ("arah.compress.pareto", "CandidateTable"),
    "FormatSelection": ("arah.compress.pareto", "FormatSelection"),
    "SelectionRule": ("arah.compress.pareto", "SelectionRule"),
    "candidate_table": ("arah.compress.pareto", "candidate_table"),
    "frontier": ("arah.compress.pareto", "frontier"),
    "hypervolume": ("arah.compress.pareto", "hypervolume"),
    "measure": ("arah.compress.pareto", "measure"),
    "module_sensitivity": ("arah.compress.pareto", "module_sensitivity"),
    "random_allocation": ("arah.compress.pareto", "random_allocation"),
    "select": ("arah.compress.pareto", "select"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
