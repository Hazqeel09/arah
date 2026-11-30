"""Lazy donor-backed constructions and donor-aware import resolution.

:func:`imported_lazy` builds an :class:`ImportedLazy` construction that pins a tensor
(or :class:`~arah.region.Region` slice) inside a digest-pinned :class:`~arah.donor.Donor`
without keeping the tensor bytes in memory. Serialization records only the donor digest,
tensor name, optional region, slice digest, and :class:`~arah.tensor_id.TensorSpec`.

Deserialization through :func:`arah.recipe.from_json` or :meth:`arah.Recipe.from_json`
requires a :class:`DonorResolver` as ``resolve_import``. :class:`DonorResolver` subclasses
:class:`~arah.recipe.ImportCache`, so existing ``from_json(..., resolve_import=...)``
callers and stores work without signature changes while supporting both regular
:class:`~arah.recipe.Imported` blobs and lazy :class:`ImportedLazy` donor references.
"""

from __future__ import annotations

import hmac
import math
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from arah import tensor_id
from arah._util import HEX64_RE
from arah.errors import ArahError, DonorDigestError, DonorError, RecipeError, RegionError
from arah.recipe.base import (
    Construction,
    FieldError,
    ParamReader,
    Shape,
    register,
)
from arah.recipe.cost import EvalCost
from arah.recipe.external import ImportCache, _check_exact
from arah.region import Region
from arah.tensor_id import TensorSpec

if TYPE_CHECKING:
    from arah.donor.handle import Donor

__all__ = [
    "DonorResolver",
    "ImportedLazy",
    "imported_lazy",
]

_WIDE_INTS = frozenset({torch.int64, torch.uint64})


def _donor_cls() -> type[Donor]:
    """Import :class:`arah.donor.handle.Donor` lazily to keep module import platform-neutral."""
    from arah.donor.handle import Donor as _Donor

    return _Donor


def _check_donor_open(donor: Donor) -> None:
    """Fail fast with ``donor.closed`` when ``donor`` is a closed handle."""
    if getattr(donor, "_closed", False):
        donor._check_open()


def _clear_exc_frames(exc: BaseException) -> None:
    """Clear unwound frame locals on ``exc`` and its cause/context chain.

    Ensures a donor mmap view cannot stay pinned in a traceback frame while an exception
    object is alive inside a caller's ``except`` block.
    """
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if cur.__traceback__ is not None:
            traceback.clear_frames(cur.__traceback__)
        stack.append(cur.__cause__)
        stack.append(cur.__context__)


def _check_hex64(value: object, field: str) -> str:
    if type(value) is not str or not HEX64_RE.fullmatch(value):
        raise FieldError(field, f"{field} must be 64 lowercase hex characters, got {value!r}")
    return value


def _check_tensor_name(value: object, field: str = "name") -> str:
    if type(value) is not str or "\x00" in value:
        raise FieldError(
            field,
            f"{field} must be a string without NUL bytes, got {value!r}",
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise FieldError(field, f"{field} contains a lone surrogate; must be valid UTF-8") from None
    return value


def _no_blob_resolver(digest: str) -> torch.Tensor:
    raise RecipeError(
        f"DonorResolver has no tensor-blob resolver for imported blob {digest}; "
        "pass resolver=... to DonorResolver(...) to load non-lazy Imported tensors",
        code="recipe.no_blob_resolver",
        path="digest",
        hint="pass resolver=<digest -> torch.Tensor> to DonorResolver(..., resolver=...)",
    )


class DonorResolver(ImportCache):
    """A :class:`~arah.recipe.ImportCache` that also resolves pinned :class:`Donor` handles.

    Pass a :class:`DonorResolver` as ``resolve_import`` to :func:`arah.recipe.from_json`,
    :meth:`arah.Recipe.from_json`, :meth:`arah.WeightRecord.from_json`, or
    :meth:`arah.store.Store.load_record` to deserialize recipes containing
    :class:`ImportedLazy` nodes (and optionally regular :class:`~arah.recipe.Imported`
    blobs via ``resolver=``).

    Internally holds an immutable read-only mapping ``{donor_digest: Donor}``, safe for
    concurrent reads across threads.
    """

    def __init__(
        self,
        donors: Mapping[str, Donor] | Sequence[Donor] = (),
        *,
        resolver: Callable[[str], torch.Tensor] | None = None,
    ) -> None:
        super().__init__(_no_blob_resolver if resolver is None else resolver)
        if isinstance(donors, (str, bytes, bytearray)):
            raise DonorError(
                "DonorResolver expects a mapping {digest: Donor} or sequence of Donor handles, "
                f"not {type(donors).__name__}",
                code="donor.invalid",
            )
        validated: dict[str, Donor] = {}
        if isinstance(donors, Mapping):
            donor_cls = _donor_cls() if donors else None
            for key, d in donors.items():
                if type(key) is not str:
                    raise DonorError(
                        f"DonorResolver mapping keys must be str digests, got {type(key).__name__}",
                        code="donor.invalid",
                    )
                if donor_cls is None or not isinstance(d, donor_cls):
                    raise DonorError(
                        f"DonorResolver value for key {key!r} must be a Donor, "
                        f"got {type(d).__name__}",
                        code="donor.invalid",
                    )
                _check_donor_open(d)
                if not HEX64_RE.fullmatch(key) or not hmac.compare_digest(key, d.digest):
                    raise DonorDigestError(
                        f"DonorResolver key {key!r} does not match donor.digest {d.digest!r}",
                        code="donor.digest",
                        path=key,
                        hint=f"key the donor under its verified digest {d.digest!r}",
                    )
                validated[key] = d
        elif isinstance(donors, Sequence):
            donor_cls = _donor_cls() if donors else None
            for i, d in enumerate(donors):
                if donor_cls is None or not isinstance(d, donor_cls):
                    raise DonorError(
                        f"DonorResolver donors[{i}] must be a Donor, got {type(d).__name__}",
                        code="donor.invalid",
                    )
                _check_donor_open(d)
                dg = d.digest
                if type(dg) is not str or not HEX64_RE.fullmatch(dg):
                    raise DonorDigestError(
                        f"DonorResolver donors[{i}].digest must be 64 lowercase hex characters, "
                        f"got {dg!r}",
                        code="donor.digest",
                        path=f"donors[{i}]",
                    )
                existing = validated.get(dg)
                if existing is not None and existing is not d:
                    raise DonorError(
                        f"DonorResolver received two distinct Donor handles with the same "
                        f"digest {dg!r}",
                        code="donor.conflict",
                        path=dg,
                        hint="pass a single Donor handle per digest",
                    )
                validated[dg] = d
        else:
            raise DonorError(
                "DonorResolver expects a mapping {digest: Donor} or sequence of Donor handles, "
                f"got {type(donors).__name__}",
                code="donor.invalid",
            )
        self._donors: Mapping[str, Donor] = MappingProxyType(validated)

    @classmethod
    def of(
        cls,
        *donors: Donor,
        resolver: Callable[[str], torch.Tensor] | None = None,
    ) -> DonorResolver:
        """Build a :class:`DonorResolver` from positional :class:`Donor` handles."""
        return cls(donors, resolver=resolver)

    @property
    def donors(self) -> Mapping[str, Donor]:
        """Read-only mapping of ``donor_digest -> Donor``."""
        return self._donors

    def donor(self, digest: str) -> Donor:
        """Return the registered :class:`Donor` pinned to ``digest``.

        Raises :class:`~arah.errors.DonorDigestError` if ``digest`` is malformed, missing,
        or disagrees with the handle's digest, or :class:`~arah.errors.DonorError`
        (``donor.closed``) if the handle has been closed.
        """
        if type(digest) is not str or not HEX64_RE.fullmatch(digest):
            raise DonorDigestError(
                f"donor digest must be 64 lowercase hex characters, got {digest!r}",
                code="donor.digest",
                path="donor",
            )
        d = self._donors.get(digest)
        if d is None:
            raise DonorDigestError(
                f"donor with digest {digest!r} is not registered in DonorResolver",
                code="donor.digest",
                path="donor",
                hint=(
                    f"open the donor with arah.donor.open(..., digest={digest!r}) "
                    "and register it in DonorResolver"
                ),
            )
        _check_donor_open(d)
        if not hmac.compare_digest(d.digest, digest):
            raise DonorDigestError(
                f"registered donor handle digest {d.digest!r} does not match expected {digest!r}",
                code="donor.digest",
                path="donor",
            )
        return d


@register
@dataclass(frozen=True, eq=False)
class ImportedLazy(Construction):
    """A lazy reference to a tensor (or region slice) inside a pinned :class:`Donor`.

    No tensor bytes are held on the construction. Evaluation reads through
    :meth:`Donor.view` (charged to the donor's resident budget), verifies that the slice
    matches :attr:`spec` and :attr:`tensor_digest` (raising
    :class:`~arah.errors.DonorDigestError` on any mismatch), converts to a contiguous
    float64 CPU tensor, and releases the donor view promptly before returning.

    Equality and hashing follow the canonical JSON representation (``donor``, ``name``,
    ``region``, ``digest``, ``spec``) and exclude the live donor handle reference.
    """

    kind: ClassVar[str] = "imported_lazy"
    donor_digest: str
    name: str
    region: Region | None
    tensor_digest: str
    spec: TensorSpec
    donor: InitVar[Donor | None] = None

    def __post_init__(self, donor: Donor | None) -> None:
        _check_hex64(self.donor_digest, "donor")
        _check_tensor_name(self.name, "name")
        if self.region is not None and not isinstance(self.region, Region):
            raise FieldError(
                "region",
                f"region must be a Region or None, got {type(self.region).__name__}",
            )
        _check_hex64(self.tensor_digest, "digest")
        if not isinstance(self.spec, TensorSpec):
            raise FieldError(
                "spec",
                f"spec must be a TensorSpec, got {type(self.spec).__name__}",
            )
        if self.spec.dtype.is_complex:
            raise FieldError(
                "spec",
                f"donor tensor {self.name!r} has complex dtype {self.spec.dtype}: complex "
                "tensors cannot be recipe values (recipes are real-valued); split into real "
                "and imaginary parts separately",
            )
        if self.region is not None:
            reg_shape = tuple(ax.count for ax in self.region.axes)
            if reg_shape != self.spec.shape:
                raise FieldError(
                    "spec",
                    f"region block shape {reg_shape} disagrees with spec shape {self.spec.shape}",
                )
        if donor is None:
            raise FieldError(
                "donor",
                "ImportedLazy requires a bound Donor handle (dataclasses.replace is unsupported); "
                "build one with imported_lazy(donor, name, region) or deserialize via "
                "from_json(..., resolve_import=DonorResolver(...))",
            )
        if not isinstance(donor, _donor_cls()):
            raise FieldError(
                "donor",
                f"ImportedLazy donor must be a Donor, got {type(donor).__name__}",
            )
        _check_donor_open(donor)
        if not hmac.compare_digest(donor.digest, self.donor_digest):
            raise DonorDigestError(
                f"bound donor digest {donor.digest!r} does not match pinned "
                f"donor_digest {self.donor_digest!r}",
                code="donor.digest",
                path="donor",
            )
        try:
            info = donor.info(self.name)
        except DonorError as e:
            if e.code == "donor.closed":
                raise
            raise FieldError("name", str(e)) from None
        if info.dtype.is_complex:
            raise FieldError(
                "spec",
                f"donor tensor {self.name!r} has complex dtype {info.dtype}: complex "
                "tensors cannot be recipe values (recipes are real-valued); split into real "
                "and imaginary parts separately",
            )
        if self.region is None:
            out_shape = info.shape
        else:
            try:
                out_shape = self.region.shape(info.shape)
            except RegionError as e:
                raise FieldError("region", str(e)) from None
        try:
            actual_spec = TensorSpec(out_shape, info.dtype)
        except ArahError as e:
            raise FieldError("spec", str(e)) from None
        if actual_spec != self.spec:
            raise FieldError(
                "spec",
                f"donor tensor {self.name!r} has spec {actual_spec.to_json()} "
                f"but imported_lazy pins {self.spec.to_json()}",
            )
        object.__setattr__(self, "_donor_handle", donor)

    def __repr__(self) -> str:
        reg = f", region={self.region!r}" if self.region is not None else ""
        return (
            f"ImportedLazy(donor_digest={self.donor_digest[:12]!r}, name={self.name!r}"
            f"{reg}, tensor_digest={self.tensor_digest[:12]!r}, spec={self.spec!r})"
        )

    def __replace__(self, **changes: Any) -> ImportedLazy:
        raise RecipeError(
            "replace() is unsupported on imported_lazy constructions (the donor handle is "
            "private); build a new one with imported_lazy(donor, name, region)"
        )

    def __copy__(self) -> ImportedLazy:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> ImportedLazy:
        return self

    def _donor(self) -> Donor:
        d: Donor = self.__dict__["_donor_handle"]
        return d

    def _shape(self, expected: Shape | None) -> Shape | None:
        return self.spec.shape

    def _evaluate(self, shape: Shape) -> torch.Tensor:
        donor = self._donor()
        if not hmac.compare_digest(donor.digest, self.donor_digest):
            raise DonorDigestError(
                f"bound donor digest {donor.digest!r} does not match pinned {self.donor_digest!r}",
                code="donor.digest",
                path=self.name,
            )
        val = donor.view(self.name, self.region)
        try:
            got_spec = TensorSpec(tuple(val.shape), val.dtype)
            if got_spec != self.spec:
                raise DonorDigestError(
                    f"donor tensor {self.name!r} has spec {got_spec.to_json()} "
                    f"but imported_lazy pins {self.spec.to_json()}",
                    code="donor.digest",
                    path=self.name,
                )
            actual = tensor_id.digest(val)
            if not hmac.compare_digest(actual, self.tensor_digest):
                raise DonorDigestError(
                    f"donor tensor {self.name!r} digest mismatch: got {actual}, "
                    f"expected {self.tensor_digest}; donor bytes differ from pinned slice",
                    code="donor.digest",
                    path=self.name,
                    hint="verify the donor file and re-pin with imported_lazy(donor, name, region)",
                )
            _check_exact(val, f"donor tensor {self.name!r}")
            return val.to(torch.float64, copy=True, memory_format=torch.contiguous_format)
        except BaseException as exc:
            _clear_exc_frames(exc)
            raise
        finally:
            del val

    def _cost(self, shape: Shape) -> EvalCost:
        n = math.prod(shape)
        itemsize = self.spec.dtype.itemsize
        exact_scratch = 3 * n if self.spec.dtype in _WIDE_INTS else 0
        return EvalCost((8 + itemsize) * n + exact_scratch, 4 * n)

    def params(self) -> dict[str, Any]:
        return {
            "donor": self.donor_digest,
            "name": self.name,
            "region": None if self.region is None else self.region.to_json(),
            "digest": self.tensor_digest,
            "spec": self.spec.to_json(),
        }

    @classmethod
    def _from_params(cls, r: ParamReader) -> dict[str, Any]:
        donor_dg = r.raw("donor")
        if type(donor_dg) is not str or not HEX64_RE.fullmatch(donor_dg):
            raise r.error("donor", f"must be 64 lowercase hex characters, got {donor_dg!r}")
        raw_name = r.raw("name")
        try:
            name = _check_tensor_name(raw_name, "name")
        except FieldError as e:
            raise r.error("name", str(e)) from None
        raw_region = r.raw("region")
        if raw_region is None:
            region: Region | None = None
        elif type(raw_region) is not dict:
            raise r.error(
                "region",
                f"must be a JSON object or null, got {type(raw_region).__name__}",
            )
        else:
            try:
                region = Region.from_json(raw_region)
            except ArahError as e:
                raise r.error("region", str(e)) from None
        tensor_dg = r.raw("digest")
        if type(tensor_dg) is not str or not HEX64_RE.fullmatch(tensor_dg):
            raise r.error("digest", f"must be 64 lowercase hex characters, got {tensor_dg!r}")
        raw_spec = r.raw("spec")
        if type(raw_spec) is not dict:
            raise r.error("spec", f"must be a JSON object, got {type(raw_spec).__name__}")
        try:
            spec = TensorSpec.from_json(raw_spec)
        except ArahError as e:
            raise r.error("spec", str(e)) from None
        if spec.dtype.is_complex:
            raise r.error(
                "spec",
                f"complex dtype {spec.dtype} cannot be a recipe value (recipes are real-valued)",
            )
        if region is not None:
            reg_shape = tuple(ax.count for ax in region.axes)
            if reg_shape != spec.shape:
                raise r.error(
                    "spec",
                    f"region block shape {reg_shape} disagrees with spec shape {spec.shape}",
                )
        # Reject unknown keys before checking resolver so malformed JSON fails structurally.
        r.check_all_used()
        if not isinstance(r.resolve_import, DonorResolver):
            got = "None" if r.resolve_import is None else type(r.resolve_import).__name__
            raise RecipeError(
                f"{r.path('donor')}: imported_lazy tensor {name!r} (donor {donor_dg[:12]}) "
                f"requires a DonorResolver as resolve_import, got {got}",
                code="recipe.donor_resolver_required",
                path=r.path("donor"),
                hint="pass resolve_import=arah.donor.DonorResolver([donor, ...]) to from_json",
            )
        donor = r.resolve_import.donor(donor_dg)
        try:
            info = donor.info(name)
        except DonorError as e:
            if e.code == "donor.closed":
                raise
            raise r.error("name", str(e)) from None
        if info.dtype.is_complex:
            raise r.error(
                "spec",
                f"donor tensor {name!r} has complex dtype {info.dtype}: complex tensors cannot "
                "be recipe values (recipes are real-valued)",
            )
        if region is None:
            out_shape = info.shape
        else:
            try:
                out_shape = region.shape(info.shape)
            except RegionError as e:
                raise r.error("region", str(e)) from None
        try:
            actual_spec = TensorSpec(out_shape, info.dtype)
        except ArahError as e:
            raise r.error("spec", str(e)) from None
        if actual_spec != spec:
            raise r.error(
                "spec",
                f"donor tensor {name!r} has spec {actual_spec.to_json()} "
                f"but imported_lazy pins {spec.to_json()}",
            )
        return {
            "donor_digest": donor_dg,
            "name": name,
            "region": region,
            "tensor_digest": tensor_dg,
            "spec": spec,
            "donor": donor,
        }


def imported_lazy(donor: Donor, name: str, region: object = None) -> ImportedLazy:
    """Create a lazy :class:`ImportedLazy` construction for ``name`` (and optional ``region``).

    Reads the tensor (or slice) once through :meth:`Donor.view` under ``donor``'s resident
    budget to compute its :class:`~arah.tensor_id.TensorSpec` and content digest, verifies
    exact float64 representability (refusing complex tensors and 64-bit integers with
    ``|v| >= 2**53``), and drops the view immediately so no tensor bytes stay resident.
    """
    if not isinstance(donor, _donor_cls()):
        raise DonorError(
            f"imported_lazy needs a Donor handle, got {type(donor).__name__}",
            code="donor.invalid",
        )
    if type(name) is not str or "\x00" in name:
        raise DonorError(
            f"tensor name must be a string without NUL bytes, got {name!r}",
            code="donor.invalid",
        )
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        raise DonorError(
            "tensor name contains a lone surrogate; must be valid UTF-8",
            code="donor.invalid",
        ) from None
    info = donor.info(name)
    if info.dtype.is_complex:
        raise RecipeError(
            f"donor tensor {name!r} is {info.dtype}: complex tensors cannot be recipe values "
            "(recipes are real-valued); split into real and imaginary parts separately"
        )
    if region is None:
        reg: Region | None = None
    elif isinstance(region, Region):
        region.shape(info.shape)
        reg = region
    else:
        reg = Region.parse(region, info.shape)

    val = donor.view(name, reg)
    try:
        _check_exact(val, f"donor tensor {name!r}")
        spec = TensorSpec(tuple(val.shape), val.dtype)
        dg = tensor_id.digest(val)
    except BaseException as exc:
        _clear_exc_frames(exc)
        raise
    finally:
        del val

    return ImportedLazy(
        donor_digest=donor.digest,
        name=name,
        region=reg,
        tensor_digest=dg,
        spec=spec,
        donor=donor,
    )
