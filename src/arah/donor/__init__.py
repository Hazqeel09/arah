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
