"""Donors: pretrained third-party checkpoints that arah reads, never executes.

Public entry points:

* :func:`open`: open a safetensors file, sharded safetensors index/sequence, torch zip
  checkpoint, or TorchScript archive as a lazy, digest-pinned, memory-budgeted
  :class:`Donor` handle.
* :class:`Donor`, :class:`DonorExposure`, :class:`RootSummary`, :class:`AliasGroup`,
  :class:`AliasReport`, :class:`TensorInfo`, :class:`WalkBudget`.
* :class:`ImportedLazy`, :func:`imported_lazy`, :class:`DonorResolver`: lazy recipe
  constructions backed by pinned donor handles.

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
    from arah.donor.lazy import DonorResolver, ImportedLazy, imported_lazy

__all__ = [
    "AliasGroup",
    "AliasKind",
    "AliasReport",
    "Donor",
    "DonorExposure",
    "DonorFormat",
    "DonorLoader",
    "DonorResolver",
    "ExposedKind",
    "ImportedLazy",
    "RootSummary",
    "TensorInfo",
    "WalkBudget",
    "imported_lazy",
    "open",
]

# Lazy PEP 562 exports so importing `arah.donor.lazy` (e.g. during `import arah` to
# register the `imported_lazy` construction kind) does not eagerly import `arah.donor.handle`
# or execute POSIX-only open-flag probes on non-POSIX platforms.
_EXPORTS: dict[str, tuple[str, str]] = {
    "WalkBudget": ("arah.donor._pickle", "WalkBudget"),
    "TensorInfo": ("arah.donor._safetensors", "TensorInfo"),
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
    "DonorResolver": ("arah.donor.lazy", "DonorResolver"),
    "ImportedLazy": ("arah.donor.lazy", "ImportedLazy"),
    "imported_lazy": ("arah.donor.lazy", "imported_lazy"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
