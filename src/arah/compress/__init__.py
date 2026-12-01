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
    from arah.compress.plan import (
        PLAN_FORMAT,
        CompressionPlan,
        PlanRule,
    )
    from arah.compress.runtime import (
        DEFAULT_BLOCK_BYTES,
        BF16Linear,
        DroppedParameter,
        FP16Linear,
        Int4GroupLinear,
        Int8ChannelLinear,
        Int8GroupLinear,
        LowRankLinear,
        build_runtime,
        load_compiled,
        verify_runtime_effective,
    )

__all__ = [
    "CERT_FORMAT",
    "DEFAULT_BLOCK_BYTES",
    "FORMAT",
    "MANIFEST_FILE",
    "MANIFEST_MAX_BYTES",
    "PLAN_FORMAT",
    "UNACCOUNTED_SAMPLE_LIMIT",
    "WEIGHTS_FILE",
    "AliasOf",
    "BF16Linear",
    "Cast",
    "CastDtype",
    "CompiledArtifact",
    "CompressionPlan",
    "ComputeDtype",
    "Dequant",
    "Drop",
    "DroppedParameter",
    "EmbeddedModuleSpec",
    "EmbeddedTensorMeta",
    "ExactError",
    "FP16Linear",
    "GroupSize",
    "HalfStepViolation",
    "Int4Group",
    "Int4GroupLinear",
    "Int8Channel",
    "Int8ChannelLinear",
    "Int8Group",
    "Int8GroupLinear",
    "Keep",
    "LowRank",
    "LowRankConstruction",
    "LowRankLinear",
    "MethodClass",
    "ModuleErrorSummary",
    "PackedBlobMeta",
    "PackedBlobSpec",
    "PackedTensors",
    "PartitionCertificate",
    "PlanRule",
    "QuantRTN",
    "ScaleDtype",
    "TensorCertEntry",
    "TensorFormat",
    "build_runtime",
    "bytes_of",
    "certify",
    "commit_compiled",
    "exact_error",
    "format_from_json",
    "half_step_violations",
    "load_compiled",
    "pack",
    "read_compiled",
    "unpack",
    "verify_runtime_effective",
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
    "DEFAULT_BLOCK_BYTES": ("arah.compress.runtime", "DEFAULT_BLOCK_BYTES"),
    "BF16Linear": ("arah.compress.runtime", "BF16Linear"),
    "FP16Linear": ("arah.compress.runtime", "FP16Linear"),
    "Int8ChannelLinear": ("arah.compress.runtime", "Int8ChannelLinear"),
    "Int8GroupLinear": ("arah.compress.runtime", "Int8GroupLinear"),
    "Int4GroupLinear": ("arah.compress.runtime", "Int4GroupLinear"),
    "LowRankLinear": ("arah.compress.runtime", "LowRankLinear"),
    "DroppedParameter": ("arah.compress.runtime", "DroppedParameter"),
    "build_runtime": ("arah.compress.runtime", "build_runtime"),
    "load_compiled": ("arah.compress.runtime", "load_compiled"),
    "verify_runtime_effective": ("arah.compress.runtime", "verify_runtime_effective"),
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
