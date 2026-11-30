"""Donors: pretrained third-party checkpoints that arah reads, never executes.

Public entry points:

* :func:`open`: open a safetensors file, sharded safetensors index/sequence, torch zip
  checkpoint, or TorchScript archive as a lazy, digest-pinned, memory-budgeted
  :class:`Donor` handle.
* :func:`convert`: stream a :class:`Donor` handle to a safetensors file with a canonical
  JSON sidecar (``arah-convert-v1``).
* :class:`Donor`, :class:`DonorExposure`, :class:`RootSummary`, :class:`AliasGroup`,
  :class:`AliasReport`, :class:`TensorInfo`, :class:`WalkBudget`.
* Layout adapters and edit reach: :class:`LayoutSpec`, :class:`ReachSet`,
  :func:`register_layout`, :func:`get_layout`, :func:`registered_layouts`,
  :func:`fused_qkv`, :func:`gate_up_glu`, :func:`moe_expert_stack`, :func:`tied`,
  :func:`block_scaled`, :func:`reach`.
* :class:`ImportedLazy`, :func:`imported_lazy`, :class:`DonorResolver`: lazy recipe
  constructions backed by pinned donor handles.
* Descriptive inspection: :func:`inspect`, :class:`InspectionRecord`,
  :class:`UnitSummary`, :class:`UnitStats`.

The format readers live in private modules: :mod:`arah.donor._safetensors`,
:mod:`arah.donor._pickle`, and :mod:`arah.donor._torchzip`. They describe where every
tensor's bytes are without executing code or loading tensor payloads.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.donor._pickle import WalkBudget
    from arah.donor._safetensors import TensorInfo
    from arah.donor.convert import convert
    from arah.donor.handle import (
        AliasGroup,
        AliasKind,
        AliasReport,
        Donor,
        DonorExposure,
        DonorFormat,
        DonorLoader,
        ExposedKind,
        RootSummary,
        open,
    )
    from arah.donor.inspect import (
        InspectionRecord,
        SpectrumKind,
        SVDKind,
        UnitStats,
        UnitSummary,
        inspect,
    )
    from arah.donor.layout import (
        BlockScaledLayout,
        FusedQKVLayout,
        GateUpGLULayout,
        GLUOrder,
        LayoutSpec,
        MoEExpertStackLayout,
        QKVOrder,
        ReachSet,
        TiedLayout,
        block_scaled,
        fused_qkv,
        gate_up_glu,
        get_layout,
        moe_expert_stack,
        reach,
        register_layout,
        registered_layouts,
        tied,
    )
    from arah.donor.lazy import DonorResolver, ImportedLazy, imported_lazy

__all__ = [
    "AliasGroup",
    "AliasKind",
    "AliasReport",
    "BlockScaledLayout",
    "Donor",
    "DonorExposure",
    "DonorFormat",
    "DonorLoader",
    "DonorResolver",
    "ExposedKind",
    "FusedQKVLayout",
    "GLUOrder",
    "GateUpGLULayout",
    "ImportedLazy",
    "InspectionRecord",
    "LayoutSpec",
    "MoEExpertStackLayout",
    "QKVOrder",
    "ReachSet",
    "RootSummary",
    "SVDKind",
    "SpectrumKind",
    "TensorInfo",
    "TiedLayout",
    "UnitStats",
    "UnitSummary",
    "WalkBudget",
    "block_scaled",
    "convert",
    "fused_qkv",
    "gate_up_glu",
    "get_layout",
    "imported_lazy",
    "inspect",
    "moe_expert_stack",
    "open",
    "reach",
    "register_layout",
    "registered_layouts",
    "tied",
]

# Lazy PEP 562 exports so importing `arah.donor.lazy` (e.g. during `import arah` to
# register the `imported_lazy` construction kind) does not eagerly import `arah.donor.handle`
# or execute POSIX-only open-flag probes on non-POSIX platforms.
_EXPORTS: dict[str, tuple[str, str | None]] = {
    "WalkBudget": ("arah.donor._pickle", "WalkBudget"),
    "TensorInfo": ("arah.donor._safetensors", "TensorInfo"),
    "convert": ("arah.donor.convert", None),
    "AliasGroup": ("arah.donor.handle", "AliasGroup"),
    "AliasKind": ("arah.donor.handle", "AliasKind"),
    "AliasReport": ("arah.donor.handle", "AliasReport"),
    "Donor": ("arah.donor.handle", "Donor"),
    "DonorExposure": ("arah.donor.handle", "DonorExposure"),
    "DonorFormat": ("arah.donor.handle", "DonorFormat"),
    "DonorLoader": ("arah.donor.handle", "DonorLoader"),
    "ExposedKind": ("arah.donor.handle", "ExposedKind"),
    "RootSummary": ("arah.donor.handle", "RootSummary"),
    "open": ("arah.donor.handle", "open"),
    "InspectionRecord": ("arah.donor.inspect", "InspectionRecord"),
    "SVDKind": ("arah.donor.inspect", "SVDKind"),
    "SpectrumKind": ("arah.donor.inspect", "SpectrumKind"),
    "UnitStats": ("arah.donor.inspect", "UnitStats"),
    "UnitSummary": ("arah.donor.inspect", "UnitSummary"),
    "inspect": ("arah.donor.inspect", None),
    "BlockScaledLayout": ("arah.donor.layout", "BlockScaledLayout"),
    "FusedQKVLayout": ("arah.donor.layout", "FusedQKVLayout"),
    "GateUpGLULayout": ("arah.donor.layout", "GateUpGLULayout"),
    "GLUOrder": ("arah.donor.layout", "GLUOrder"),
    "LayoutSpec": ("arah.donor.layout", "LayoutSpec"),
    "MoEExpertStackLayout": ("arah.donor.layout", "MoEExpertStackLayout"),
    "QKVOrder": ("arah.donor.layout", "QKVOrder"),
    "ReachSet": ("arah.donor.layout", "ReachSet"),
    "TiedLayout": ("arah.donor.layout", "TiedLayout"),
    "block_scaled": ("arah.donor.layout", "block_scaled"),
    "fused_qkv": ("arah.donor.layout", "fused_qkv"),
    "gate_up_glu": ("arah.donor.layout", "gate_up_glu"),
    "get_layout": ("arah.donor.layout", "get_layout"),
    "moe_expert_stack": ("arah.donor.layout", "moe_expert_stack"),
    "reach": ("arah.donor.layout", "reach"),
    "register_layout": ("arah.donor.layout", "register_layout"),
    "registered_layouts": ("arah.donor.layout", "registered_layouts"),
    "tied": ("arah.donor.layout", "tied"),
    "DonorResolver": ("arah.donor.lazy", "DonorResolver"),
    "ImportedLazy": ("arah.donor.lazy", "ImportedLazy"),
    "imported_lazy": ("arah.donor.lazy", "imported_lazy"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
