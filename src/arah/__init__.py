"""arah: weights that are written, not trained.

The public surface is exactly ``arah.__all__``. Importing arah has no side effects: it
registers no global torch hooks and changes no process-wide state.

* authoring: :class:`Module`, :func:`weight`, :func:`buffer`, :func:`author`
* inspection: :func:`records`, :func:`aliases`, :func:`audit`, :class:`AuditReport`,
  :class:`WeightRecord`, :class:`Basis`, :func:`drift`, :func:`drift_report`,
  :class:`DriftEntry`, :func:`cast`
* evaluation: :class:`EvalBudget` (limits checked before any recipe is evaluated)
* checkpoints: :func:`save`, :func:`load`, :func:`verify`, :class:`Manifest`,
  :class:`VerifyReport`
* claims: :class:`Claim`, :class:`Status`, :class:`Exactness`, :func:`exact`,
  :func:`approximate`, :func:`empirical`, :func:`speculative`
* subpackage :mod:`arah.recipe` (the construction algebra) and module :mod:`arah.errors`
"""

__version__ = "0.1.0"

from arah import errors, recipe
from arah.checkpoint import Manifest, VerifyReport, load, save, verify
from arah.claims import (
    Claim,
    Exactness,
    Status,
    approximate,
    empirical,
    exact,
    speculative,
)
from arah.drift import DriftEntry, cast, drift, drift_report
from arah.module import (
    AuditReport,
    Basis,
    BufferDecl,
    Module,
    WeightDecl,
    WeightRecord,
    aliases,
    audit,
    author,
    buffer,
    records,
    weight,
)
from arah.recipe import EvalBudget, Overlay, Recipe, Region
from arah.tensor_id import digest

__all__ = [
    "AuditReport",
    "Basis",
    "BufferDecl",
    "Claim",
    "DriftEntry",
    "EvalBudget",
    "Exactness",
    "Manifest",
    "Module",
    "Overlay",
    "Recipe",
    "Region",
    "Status",
    "VerifyReport",
    "WeightDecl",
    "WeightRecord",
    "__version__",
    "aliases",
    "approximate",
    "audit",
    "author",
    "buffer",
    "cast",
    "digest",
    "drift",
    "drift_report",
    "empirical",
    "errors",
    "exact",
    "load",
    "recipe",
    "records",
    "save",
    "speculative",
    "verify",
    "weight",
]
