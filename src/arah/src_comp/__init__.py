"""Compiled/decompiled exact circuits, statistical CEGIS, reusable repair procedure library,
turnkey authoring loop, and sandboxed JSON-RPC 2.0 MCP server (SRC).

Uses PEP 562 lazy exports so importing ``arah.src_comp`` never eagerly loads submodules,
``arah.store``, ``torch``, or POSIX-only modules (off-POSIX safe, zero import-time side effects).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arah.src_comp.cegis import (
        CEGISResult,
        CounterexampleRegion,
        run_cegis,
    )
    from arah.src_comp.circuits import (
        DecompiledCircuitResult,
        FiniteStateTransitionCircuit,
        FourierModAddCircuit,
        InverseCompileResult,
        IRKind,
        LinearThresholdCircuit,
        LQRCircuit,
        LQRCompileResult,
        POCSConvergenceReport,
        POCSProjectionLayer,
        RecompileTarget,
        SE3EquivarianceReport,
        SE3FrameCircuit,
        SymbolicProgramIR,
        compile_lqr_circuit,
        decompile_mod_add_circuit,
        decompile_to_symbolic_ir,
        pocs_convergence_certificate,
        recompile_portable,
        verify_se3_equivariance,
    )
    from arah.src_comp.mcp_server import (
        DEFAULT_MAX_PAYLOAD_BYTES,
        MCP_PROTOCOL_VERSION,
        ArahMCPServer,
        ToolSpec,
        run_authoring_loop,
        verify_run_protocol,
    )
    from arah.src_comp.procedures import (
        DiagnosticPrecondition,
        ProcedureLibrary,
        RepairProcedure,
        compute_procedure_digest,
    )

__all__ = [
    "DEFAULT_MAX_PAYLOAD_BYTES",
    "MCP_PROTOCOL_VERSION",
    "ArahMCPServer",
    "CEGISResult",
    "CounterexampleRegion",
    "DecompiledCircuitResult",
    "DiagnosticPrecondition",
    "FiniteStateTransitionCircuit",
    "FourierModAddCircuit",
    "IRKind",
    "InverseCompileResult",
    "LQRCircuit",
    "LQRCompileResult",
    "LinearThresholdCircuit",
    "POCSConvergenceReport",
    "POCSProjectionLayer",
    "ProcedureLibrary",
    "RecompileTarget",
    "RepairProcedure",
    "SE3EquivarianceReport",
    "SE3FrameCircuit",
    "SymbolicProgramIR",
    "ToolSpec",
    "compile_lqr_circuit",
    "compute_procedure_digest",
    "decompile_mod_add_circuit",
    "decompile_to_symbolic_ir",
    "pocs_convergence_certificate",
    "recompile_portable",
    "run_authoring_loop",
    "run_cegis",
    "verify_run_protocol",
    "verify_se3_equivariance",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # circuits
    "DecompiledCircuitResult": ("arah.src_comp.circuits", "DecompiledCircuitResult"),
    "FiniteStateTransitionCircuit": ("arah.src_comp.circuits", "FiniteStateTransitionCircuit"),
    "FourierModAddCircuit": ("arah.src_comp.circuits", "FourierModAddCircuit"),
    "IRKind": ("arah.src_comp.circuits", "IRKind"),
    "InverseCompileResult": ("arah.src_comp.circuits", "InverseCompileResult"),
    "LQRCircuit": ("arah.src_comp.circuits", "LQRCircuit"),
    "LQRCompileResult": ("arah.src_comp.circuits", "LQRCompileResult"),
    "LinearThresholdCircuit": ("arah.src_comp.circuits", "LinearThresholdCircuit"),
    "POCSConvergenceReport": ("arah.src_comp.circuits", "POCSConvergenceReport"),
    "POCSProjectionLayer": ("arah.src_comp.circuits", "POCSProjectionLayer"),
    "RecompileTarget": ("arah.src_comp.circuits", "RecompileTarget"),
    "SE3EquivarianceReport": ("arah.src_comp.circuits", "SE3EquivarianceReport"),
    "SE3FrameCircuit": ("arah.src_comp.circuits", "SE3FrameCircuit"),
    "SymbolicProgramIR": ("arah.src_comp.circuits", "SymbolicProgramIR"),
    "compile_lqr_circuit": ("arah.src_comp.circuits", "compile_lqr_circuit"),
    "decompile_mod_add_circuit": ("arah.src_comp.circuits", "decompile_mod_add_circuit"),
    "decompile_to_symbolic_ir": ("arah.src_comp.circuits", "decompile_to_symbolic_ir"),
    "pocs_convergence_certificate": ("arah.src_comp.circuits", "pocs_convergence_certificate"),
    "recompile_portable": ("arah.src_comp.circuits", "recompile_portable"),
    "verify_se3_equivariance": ("arah.src_comp.circuits", "verify_se3_equivariance"),
    # cegis
    "CEGISResult": ("arah.src_comp.cegis", "CEGISResult"),
    "CounterexampleRegion": ("arah.src_comp.cegis", "CounterexampleRegion"),
    "run_cegis": ("arah.src_comp.cegis", "run_cegis"),
    # procedures
    "DiagnosticPrecondition": ("arah.src_comp.procedures", "DiagnosticPrecondition"),
    "ProcedureLibrary": ("arah.src_comp.procedures", "ProcedureLibrary"),
    "RepairProcedure": ("arah.src_comp.procedures", "RepairProcedure"),
    "compute_procedure_digest": ("arah.src_comp.procedures", "compute_procedure_digest"),
    # mcp_server
    "DEFAULT_MAX_PAYLOAD_BYTES": ("arah.src_comp.mcp_server", "DEFAULT_MAX_PAYLOAD_BYTES"),
    "MCP_PROTOCOL_VERSION": ("arah.src_comp.mcp_server", "MCP_PROTOCOL_VERSION"),
    "ArahMCPServer": ("arah.src_comp.mcp_server", "ArahMCPServer"),
    "ToolSpec": ("arah.src_comp.mcp_server", "ToolSpec"),
    "run_authoring_loop": ("arah.src_comp.mcp_server", "run_authoring_loop"),
    "verify_run_protocol": ("arah.src_comp.mcp_server", "verify_run_protocol"),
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
    return list(__all__)
