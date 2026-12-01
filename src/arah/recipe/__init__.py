"""Recipes: the construction algebra that writes weights."""

from arah.recipe.base import (
    MAX_DEPTH,
    MAX_NODES,
    MAX_RANK,
    Add,
    Construction,
    ImportResolver,
    Neg,
    Scale,
    Transpose,
    depth,
    from_json,
    node_count,
    register,
    registered_kinds,
    to_json,
)
from arah.recipe.composite import (
    Block,
    Dft,
    Givens,
    Kron,
    block,
    dft,
    givens,
    kron,
)
from arah.recipe.cost import EvalBudget, EvalCost
from arah.recipe.elementary import (
    LITERAL_MAX_ELEMENTS,
    Diag,
    Eye,
    Full,
    Literal,
    OneHot,
    Permutation,
    Zeros,
    diag,
    eye,
    full,
    literal,
    one_hot,
    permutation,
    zeros,
)
from arah.recipe.external import (
    FromFunction,
    ImportCache,
    Imported,
    from_function,
    imported,
    registered_functions,
    weight_function,
)
from arah.recipe.recipe import FORMAT, OVERLAY_OPS, Overlay, OverlayOp, Recipe
from arah.region import Region

__all__ = [
    "FORMAT",
    "LITERAL_MAX_ELEMENTS",
    "MAX_DEPTH",
    "MAX_NODES",
    "MAX_RANK",
    "OVERLAY_OPS",
    "Add",
    "Block",
    "Construction",
    "Dft",
    "Diag",
    "EvalBudget",
    "EvalCost",
    "Eye",
    "FromFunction",
    "Full",
    "Givens",
    "ImportCache",
    "ImportResolver",
    "Imported",
    "Kron",
    "Literal",
    "Neg",
    "OneHot",
    "Overlay",
    "OverlayOp",
    "Permutation",
    "Recipe",
    "Region",
    "Scale",
    "Transpose",
    "Zeros",
    "block",
    "depth",
    "dft",
    "diag",
    "eye",
    "from_function",
    "from_json",
    "full",
    "givens",
    "imported",
    "kron",
    "literal",
    "node_count",
    "one_hot",
    "permutation",
    "register",
    "registered_functions",
    "registered_kinds",
    "to_json",
    "weight_function",
    "zeros",
]

# Register built-in external/compression construction kinds (`imported_lazy`,
# `quant_rtn`, `dequant`, `low_rank`) without eagerly importing POSIX-specific donor
# handle modules, `arah.store`, or `fcntl`.
import importlib as _importlib

_importlib.import_module("arah.donor.lazy")
_importlib.import_module("arah.compress.formats")
del _importlib
