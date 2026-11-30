"""Error hierarchy for arah. Every arah error derives from :class:`ArahError`."""


class ArahError(Exception):
    """Base class for all errors raised by arah."""


class RecipeError(ArahError):
    """A recipe is malformed, unknown, or cannot be evaluated."""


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
