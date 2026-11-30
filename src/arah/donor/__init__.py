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

The format readers live in private modules: :mod:`arah.donor._safetensors`,
:mod:`arah.donor._pickle`, and :mod:`arah.donor._torchzip`. They describe where every
tensor's bytes are without executing code or loading tensor payloads.
"""

from __future__ import annotations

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

__all__ = [
    "AliasGroup",
    "AliasKind",
    "AliasReport",
    "BlockScaledLayout",
    "Donor",
    "DonorExposure",
    "DonorFormat",
    "DonorLoader",
    "ExposedKind",
    "FusedQKVLayout",
    "GLUOrder",
    "GateUpGLULayout",
    "LayoutSpec",
    "MoEExpertStackLayout",
    "QKVOrder",
    "ReachSet",
    "RootSummary",
    "TensorInfo",
    "TiedLayout",
    "WalkBudget",
    "block_scaled",
    "convert",
    "fused_qkv",
    "gate_up_glu",
    "get_layout",
    "moe_expert_stack",
    "open",
    "reach",
    "register_layout",
    "registered_layouts",
    "tied",
]
