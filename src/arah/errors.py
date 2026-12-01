"""Error hierarchy for arah. Every arah error derives from :class:`ArahError`.

Every error carries optional structured fields for tools and LLM authors, next to its
human-readable message:

* ``code``: a stable dotted identifier of the failure (for example ``"budget.exceeded"``,
  ``"checkpoint.invalid"``, ``"drift"``), or None;
* ``path``: where the failure is (a manifest path such as ``records['w'].recipe``, or a
  tensor name), or None;
* ``hint``: what to do about it, or None.

``str(err)`` is the message, followed by ``"; "`` and the hint when a hint is set and the
message does not already contain it.
"""

from __future__ import annotations

from typing import Any


class ArahError(Exception):
    """Base class for all errors raised by arah (see the module docstring for the fields).

    A subclass may set ``default_code``, used as ``code`` when the raise site gives none.
    """

    default_code: str | None = None

    def __init__(
        self,
        *args: Any,
        code: str | None = None,
        path: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(*args)
        self.code = code if code is not None else self.default_code
        self.path = path
        self.hint = hint

    def __str__(self) -> str:
        message = super().__str__()
        if self.hint and self.hint not in message:
            return f"{message}; {self.hint}" if message else self.hint
        return message


class RecipeError(ArahError):
    """A recipe is malformed, unknown, or cannot be evaluated."""


class BudgetError(RecipeError):
    """Evaluating a recipe would exceed its evaluation budget (memory or element operations).

    Raised before anything is evaluated; ``code`` is ``"budget.exceeded"``.
    """


class RegionError(ArahError):
    """A region (slice/index selection) is invalid for its tensor."""


class ClaimError(ArahError):
    """A claim about a weight is invalid or failed verification."""


class AuthoringError(ArahError):
    """A module was authored incorrectly (for example, a weight written twice)."""


class DriftError(ArahError):
    """A weight no longer matches the recipe that wrote it."""


class CheckpointError(ArahError):
    """A checkpoint cannot be saved or loaded."""


class UnsupportedPlatformError(ArahError):
    """The host platform cannot guarantee arah's exactness (for example, big-endian)."""


class CanonicalFormError(ArahError, ValueError):
    """A value or text is not representable in, or is not, canonical JSON."""


class CanonicalTypeError(ArahError, TypeError):
    """An object of an unsupported type was passed to the canonical JSON codec."""


class CheckpointBudgetError(CheckpointError, BudgetError):
    """A checkpoint's recipes would exceed their evaluation budget (raised by
    :func:`arah.load` and :func:`arah.verify` before anything is evaluated). It is both a
    :class:`CheckpointError` and a :class:`BudgetError`, so either handler catches it."""


class StoreError(ArahError):
    """A weight store cannot be read or written (codes ``store.*``)."""

    default_code = "store.error"


class StoreConflictError(StoreError):
    """The store changed under the caller, or an id already exists (code ``store.conflict``)."""

    default_code = "store.conflict"


class StoreCorruptError(StoreError):
    """A store's files are damaged or inconsistent (code ``store.corrupt``)."""

    default_code = "store.corrupt"


class TransactionError(ArahError):
    """An edit transaction was refused or failed (codes ``edit.audit``, ``edit.drift``,
    ``edit.out_of_band``, ``edit.claims``, ``edit.limits``, ``edit.alarm``, ``edit.empty``,
    ``edit.untracked``, ``edit.dirty``, ``edit.staging``, ``edit.stats`` (bad statistics input
    or policy), ``edit.tracked`` (already tracked elsewhere), ``edit.invalid`` (a bad
    argument); default ``edit.error``)."""

    default_code = "edit.error"


class ReachError(ArahError):
    """Reach tracing was refused or its result cannot be trusted (codes ``reach.invalid``
    (a bad argument), ``reach.unsupported``, ``reach.unsupported_state``, ``reach.mutated``,
    ``reach.nondeterministic``, ``reach.drift``, ``reach.budget``, ``reach.blind_spot``;
    default ``reach.invalid``)."""

    default_code = "reach.invalid"


class RollbackError(TransactionError):
    """A failed transaction could not be rolled back (default code ``edit.rollback``)."""

    default_code = "edit.rollback"


class CertificationError(ArahError):
    """:func:`arah.training_free.certify_training_free` was called wrongly (default code
    ``training_free.invalid``)."""

    default_code = "training_free.invalid"


# --- Donor compiler (INH 7a): donor reading, compression, forward budgets, dataset roles ---


class DonorError(ArahError):
    """A donor checkpoint cannot be read, trusted or imported (codes ``donor.*``)."""

    default_code = "donor.error"


class UnsafeFormatError(DonorError):
    """A donor file is in a format arah refuses to parse because reading it could run code
    or hide data (legacy tar or raw pickle checkpoints, unknown pickle opcodes, compressed
    zip entries); code ``donor.unsafe_format``. Convert it in a sandbox with a trusted
    reader, then import the converted file."""

    default_code = "donor.unsafe_format"


class DonorDigestError(DonorError):
    """A donor tensor's bytes do not match the recorded digest (code ``donor.digest``)."""

    default_code = "donor.digest"


class ResidentBudgetError(DonorError, BudgetError):
    """Importing donor tensors would exceed the resident-memory budget (code
    ``donor.resident_budget``). It is both a :class:`DonorError` and a :class:`BudgetError`,
    so either handler catches it."""

    default_code = "donor.resident_budget"


class CompressionError(ArahError):
    """A compression plan, format or exact error computation failed (codes ``compress.*``)."""

    default_code = "compress.error"


class CertificateError(CompressionError):
    """A compression certificate does not account for every donor parameter, or does not
    verify (code ``compress.certificate``)."""

    default_code = "compress.certificate"


class ForwardBudgetError(BudgetError):
    """A model was asked for more forward passes than its forward budget allows (code
    ``budget.forward``); raised before the forward that would exceed it."""

    default_code = "budget.forward"


class RoleError(ArahError):
    """A dataset was used in a role it was not registered for, or its role is unknown
    (codes ``role.*``)."""

    default_code = "role.error"


# --- Evaluation & evidence-gated claims (EVAL / CLAIM) ---


class EvalError(ArahError):
    """An evaluation contract, sequential gate, tier split, shift check, or comparison
    failed or was called with invalid arguments (codes ``eval.*``)."""

    default_code = "eval.error"


class OracleError(EvalError):
    """An evaluation oracle failed independence or falsifiability gating (codes
    ``eval.oracle*``)."""

    default_code = "eval.oracle"


class HoldoutError(EvalError):
    """A data tier or holdout guard invariant was violated (codes ``eval.holdout*``)."""

    default_code = "eval.holdout"


class ShiftError(EvalError):
    """A distribution-shift, conformal ESS, or applicability-domain barrier was triggered
    (codes ``eval.shift*``)."""

    default_code = "eval.shift"


class ComparisonError(EvalError):
    """A multi-arm or multi-factor comparison was invalid or under-identified (codes
    ``eval.compare*``)."""

    default_code = "eval.compare"


# --- Located feedback, capacity diagnostics & authoring runner (FB / CAP / RUN) ---


class FeedbackError(ArahError):
    """A located-feedback ablation, closed-form solver, or active-probe step failed or
    received invalid inputs (codes ``fb.*``)."""

    default_code = "fb.error"


class CapacityError(ArahError):
    """A capacity diagnosis, scaling analysis, or diagnostic experiment plan failed or
    received invalid inputs (codes ``cap.*``)."""

    default_code = "cap.error"


class RunnerError(ArahError):
    """An authoring run, exploratory branch, brief, or behavioral bisect failed or
    violated protocol invariants (codes ``run.*``)."""

    default_code = "run.error"


# --- Benchmarks & hardware targets (BENCH / TGT) ---


class BenchError(ArahError):
    """A benchmark task, scorecard, or external WSP adapter failed or received invalid
    inputs (codes ``bench.*``)."""

    default_code = "bench.error"


class TargetError(ArahError):
    """A hardware target profile, roofline model, DAG live-buffer schedule, or
    step-aware precision plan failed or received invalid inputs (codes ``tgt.*``)."""

    default_code = "tgt.error"


# --- Architecture search, cross-model transfer & compiled sources (ARCH / XFER / SRC) ---


class ArchError(ArahError):
    """An architecture specification, typed structural mutation, attention-geometry
    diagnostic, shortcut router, or matched-capacity shootout failed or received
    invalid inputs (codes ``arch.*``)."""

    default_code = "arch.error"


class XferError(ArahError):
    """A cross-model geometry audit, Procrustes/causal-interface alignment,
    null-space weight imprint, or residual rotation failed or received invalid
    inputs (codes ``xfer.*``)."""

    default_code = "xfer.error"


class SourceError(ArahError):
    """A compiled/decompiled circuit, CEGIS loop, repair-procedure library,
    automated authoring driver, or MCP server call failed or received invalid
    inputs (codes ``src.*``)."""

    default_code = "src.error"
