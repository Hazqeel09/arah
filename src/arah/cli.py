"""Command-line interface for inspecting and checking an arah weight store.

Entry point: :func:`main` (exposed as the ``arah`` console script). Uses only the Python
standard library (:mod:`argparse`). Output is plain text, deterministic (UTC timestamps,
sorted names, bounded length, control characters sanitized) and never emits ANSI colour
codes.

Exit codes:

* ``0``: command succeeded;
* ``1``: a verification or integrity check failed (``verify`` or ``fsck`` not ok);
* ``2``: an :class:`~arah.errors.ArahError`, argument/usage error, or ``--import`` error.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import os
import re
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from arah.errors import ArahError
from arah.history.blame import HistoryBlame, blame
from arah.history.checkout import StoreVerifyReport, verify_commit
from arah.history.diff import diff
from arah.history.log import _fit_max_chars, _format_utc, _sanitize_line, log, show
from arah.recipe.base import MAX_RANK
from arah.store.repo import STORE_DIR, Store

__all__ = ["main"]

_DEFAULT_MAX_CHARS = 4000
_DEFAULT_MAX_COMMITS = 20
_ERR_PATH_MAX = 200
_ERR_MSG_MAX = 1000
_VERIFY_LIST_MAX = 50

# Canonical decimal integer (rejects leading zeros like "01", "-0", "+", underscores,
# spaces, floats, and >19-digit numbers).
_INDEX_INT_RE = re.compile(r"^(?:0|-?[1-9][0-9]{0,18})$")

# Strictly dotted Python module name (rejects empty segments, relative imports, paths, etc.).
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")

_BLAME_VALUE_OPTS = frozenset({"--store", "--rev", "--max-chars"})


def _normalize_blame_args(argv: list[str]) -> list[str]:
    """Ensure negative ``INDEX`` arguments (like ``-1,2`` or ``-1``) after ``blame`` are
    passed to argparse as positional arguments without using private argparse internals."""
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            return argv
        if tok == "--store":
            i += 2
            continue
        if tok.startswith("--store=") or tok in ("-h", "--help"):
            i += 1
            continue
        if tok.startswith("-"):
            return argv
        break
    if i >= n or argv[i] != "blame":
        return argv

    prefix = argv[: i + 1]
    rest = argv[i + 1 :]
    opts: list[str] = []
    pos: list[str] = []
    j = 0
    m = len(rest)
    while j < m:
        tok = rest[j]
        if tok == "--":
            pos.extend(rest[j + 1 :])
            break
        if tok in _BLAME_VALUE_OPTS:
            opts.append(tok)
            if j + 1 < m:
                opts.append(rest[j + 1])
                j += 2
            else:
                j += 1
            continue
        if any(tok.startswith(f"{opt}=") for opt in _BLAME_VALUE_OPTS) or tok in ("-h", "--help"):
            opts.append(tok)
            j += 1
            continue
        if (
            tok.startswith("-")
            and not tok.startswith("--")
            and ("," in tok or (len(tok) >= 2 and tok[1].isdigit()))
        ):
            pos.append(tok)
            j += 1
            continue
        if tok.startswith("-"):
            opts.append(tok)
            j += 1
            continue
        pos.append(tok)
        j += 1
    if not pos:
        return argv
    return [*prefix, *opts, "--", *pos]


class _CliUsageError(Exception):
    """Internal usage/argument error converted into a single-line stderr message (exit 2)."""

    def __init__(self, message: str, *, code: str = "cli.usage", path: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.path = path


class _Parser(argparse.ArgumentParser):
    """ArgumentParser that raises :class:`_CliUsageError` instead of printing multi-line usage."""

    def error(self, message: str) -> NoReturn:
        raise _CliUsageError(message)

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        if status == 0:
            if message:
                sys.stdout.write(_sanitize_output(message))
            raise SystemExit(0)
        raise _CliUsageError(message.strip() if message else "invalid arguments")


# --------------------------------------------------------------------------- sanitization


def _sanitize_output(text: str) -> str:
    """Replace non-newline control characters (including ANSI ESC) while preserving lines."""
    out: list[str] = []
    for ch in text:
        if ch == "\n":
            out.append(ch)
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Zl", "Zp"):
            out.append(" " if ch in "\t\r\v\f\x85\u2028\u2029" else "?")
        else:
            out.append(ch)
    return "".join(out)


def _format_error(code: str, path: str | None, message: str) -> str:
    safe_code = _sanitize_line(code, 80) or "arah.error"
    safe_msg = _sanitize_line(message, _ERR_MSG_MAX)
    if path:
        safe_path = _sanitize_line(path, _ERR_PATH_MAX)
        return f"error[{safe_code}] {safe_path}: {safe_msg}"
    return f"error[{safe_code}]: {safe_msg}"


# --------------------------------------------------------------------------- argument parsing


def _positive_int(raw: str) -> int:
    if not re.fullmatch(r"[1-9][0-9]{0,8}", raw):
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {raw!r:.40}")
    return int(raw)


def _parse_index(raw: str) -> tuple[int, ...]:
    """Strictly parse a comma-separated tuple of integers such as ``0,1``, ``-1,2``,
    or ``()`` for a 0-d scalar tensor."""
    if raw == "()":
        return ()
    if not raw:
        raise _CliUsageError(
            "INDEX must be comma-separated integers (e.g. '0,1') or '()' for scalars, "
            "got empty string",
            path="index",
        )
    parts = raw.split(",")
    if len(parts) > MAX_RANK:
        raise _CliUsageError(
            f"INDEX has {len(parts)} coordinates, exceeding maximum rank {MAX_RANK}",
            path="index",
        )
    coords: list[int] = []
    for i, seg in enumerate(parts):
        if _INDEX_INT_RE.fullmatch(seg) is None:
            raise _CliUsageError(
                f"invalid integer at INDEX[{i}]: {seg!r:.40}",
                path="index",
            )
        coords.append(int(seg))
    return tuple(coords)


def _validate_module_name(mod: str) -> str:
    if _MODULE_RE.fullmatch(mod) is None:
        raise _CliUsageError(
            "invalid module name; expected a dotted Python module identifier",
            code="cli.import",
            path=mod,
        )
    return mod


def _build_parser() -> _Parser:
    # Shared parent allowing --store after the subcommand as well as before it.
    store_parent = _Parser(add_help=False)
    store_parent.add_argument(
        "--store",
        dest="sub_store",
        action="append",
        default=None,
        metavar="PATH",
        help="path to the project directory (or .arah store); defaults to Store.discover()",
    )

    parser = _Parser(
        prog="arah",
        description="Inspect and verify an arah weight store.",
    )
    parser.add_argument(
        "--store",
        dest="store",
        action="append",
        default=None,
        metavar="PATH",
        help="path to the project directory (or .arah store); defaults to Store.discover()",
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    p_log = sub.add_parser("log", parents=[store_parent], help="show commit log")
    p_log.add_argument("rev", nargs="?", default="HEAD", metavar="REV")
    p_log.add_argument(
        "-n",
        "--max-commits",
        dest="max_commits",
        type=_positive_int,
        default=_DEFAULT_MAX_COMMITS,
        metavar="N",
        help=f"maximum number of commits to show (default {_DEFAULT_MAX_COMMITS})",
    )
    p_log.add_argument(
        "--max-chars",
        dest="max_chars",
        type=_positive_int,
        default=_DEFAULT_MAX_CHARS,
        metavar="C",
        help=f"maximum output length in characters (default {_DEFAULT_MAX_CHARS})",
    )

    p_show = sub.add_parser("show", parents=[store_parent], help="show details of one commit")
    p_show.add_argument("rev", nargs="?", default="HEAD", metavar="REV")
    p_show.add_argument(
        "--max-chars",
        dest="max_chars",
        type=_positive_int,
        default=_DEFAULT_MAX_CHARS,
        metavar="C",
        help=f"maximum output length in characters (default {_DEFAULT_MAX_CHARS})",
    )

    p_diff = sub.add_parser("diff", parents=[store_parent], help="diff two commits")
    p_diff.add_argument("a", metavar="A")
    p_diff.add_argument("b", metavar="B")
    p_diff.add_argument(
        "--no-values",
        dest="no_values",
        action="store_true",
        help="compare trees, records and overlays without materializing tensors",
    )
    p_diff.add_argument(
        "--max-chars",
        dest="max_chars",
        type=_positive_int,
        default=_DEFAULT_MAX_CHARS,
        metavar="C",
        help=f"maximum output length in characters (default {_DEFAULT_MAX_CHARS})",
    )

    p_blame = sub.add_parser(
        "blame", parents=[store_parent], help="blame one tensor element across history"
    )
    p_blame.add_argument("name", metavar="NAME")
    p_blame.add_argument("index", metavar="INDEX")
    p_blame.add_argument("--rev", default="HEAD", metavar="REV")
    p_blame.add_argument(
        "--max-chars",
        dest="max_chars",
        type=_positive_int,
        default=_DEFAULT_MAX_CHARS,
        metavar="C",
        help=f"maximum output length in characters (default {_DEFAULT_MAX_CHARS})",
    )

    p_checkout = sub.add_parser(
        "checkout", parents=[store_parent], help="move store HEAD to a branch or commit"
    )
    p_checkout.add_argument("rev", metavar="REV")

    p_verify = sub.add_parser(
        "verify", parents=[store_parent], help="rebuild and verify every record in a commit"
    )
    p_verify.add_argument("rev", nargs="?", default="HEAD", metavar="REV")
    p_verify.add_argument(
        "--import",
        dest="imports",
        action="extend",
        nargs="+",
        default=[],
        metavar="MODULE",
        help="explicitly import dotted Python module(s) to register @weight_function code",
    )
    p_verify.add_argument(
        "--max-chars",
        dest="max_chars",
        type=_positive_int,
        default=_DEFAULT_MAX_CHARS,
        metavar="C",
        help=f"maximum output length in characters (default {_DEFAULT_MAX_CHARS})",
    )

    p_fsck = sub.add_parser("fsck", parents=[store_parent], help="check store integrity")
    p_fsck.add_argument(
        "--quick",
        action="store_true",
        help="skip streaming re-digests of tensor blobs",
    )
    p_fsck.add_argument(
        "--max-chars",
        dest="max_chars",
        type=_positive_int,
        default=_DEFAULT_MAX_CHARS,
        metavar="C",
        help=f"maximum output length in characters (default {_DEFAULT_MAX_CHARS})",
    )

    return parser


# --------------------------------------------------------------------------- store + formatting


def _open_store(store_path: str | None) -> Store:
    if store_path is None:
        return Store.discover()
    if not store_path:
        raise _CliUsageError("--store path must not be empty", path="store")
    p = Path(store_path)
    # Accept either <project_dir> or <project_dir>/.arah directly.
    if p.name == STORE_DIR and not os.path.lexists(p / STORE_DIR):
        return Store.open(p.parent)
    return Store.open(p)


def _format_blame(store: Store, b: HistoryBlame, *, max_chars: int) -> str:
    intro = store.commit(b.introduced_by)
    intro_ts = _format_utc(intro.time_ns)
    intro_author = _sanitize_line(intro.author, 40)
    intro_why = _sanitize_line(intro.why, 120)

    idx_str = "(" + ", ".join(str(i) for i in b.index) + ")"
    lines: list[str] = [
        f"tensor: {_sanitize_line(b.name, 200)}",
        f"index: {idx_str}",
    ]
    if b.overlay_position is None:
        lines.append("source: base")
    else:
        assert b.overlay_json is not None
        op = _sanitize_line(str(b.overlay_json.get("op", "")), 40)
        ov_author = _sanitize_line(str(b.overlay_json.get("author", "")), 40)
        basis = _sanitize_line(str(b.overlay_json.get("basis", "")), 40)
        ov_why = _sanitize_line(str(b.overlay_json.get("why", "")), 200)
        lines.append(
            f"source: overlay {b.overlay_position} (op={op}, author={ov_author}, basis={basis})"
        )
        lines.append(f"why: {ov_why}")
    lines.append(f"introduced_by: {b.introduced_by} ({intro_ts} {intro_author}: {intro_why})")
    if b.chain:
        chain_items = ", ".join(f"{pos}@{oid[:12]}" for pos, oid in b.chain)
        lines.append(f"chain: {chain_items}")
    else:
        lines.append("chain: base")
    return _fit_max_chars("\n".join(lines), max_chars)


def _format_verify(report: StoreVerifyReport, *, max_chars: int) -> str:
    status = "OK" if report.ok else "FAILED"
    lines: list[str] = [f"verify {report.commit_id[:12]}: {status}"]
    for label, items in (
        ("mismatched", report.mismatched),
        ("pinned_only", report.pinned_only),
        ("not_portable", report.not_portable),
        ("missing_functions", report.missing_functions),
    ):
        if not items:
            continue
        shown = ", ".join(_sanitize_line(x, 120) for x in items[:_VERIFY_LIST_MAX])
        more = len(items) - _VERIFY_LIST_MAX
        suffix = f", ...(+{more})" if more > 0 else ""
        lines.append(f"{label} ({len(items)}): {shown}{suffix}")
    return _fit_max_chars("\n".join(lines), max_chars)


def _run_checkout(store: Store, rev: str) -> str:
    branches = store.branches()
    if rev in branches:
        store.set_head(rev)
        tip = branches[rev]
        safe_branch = _sanitize_line(rev, 120)
        if tip is None:
            return f"HEAD -> branch {safe_branch} (unborn)"
        return f"HEAD -> branch {safe_branch} ({tip[:12]})"
    oid = store.resolve(rev)
    store.set_head(oid)
    return f"HEAD -> detached {oid[:12]}"


def _run_verify(
    store: Store, rev: str, imports: Sequence[str], *, max_chars: int
) -> tuple[int, str]:
    # Validate store revision and every module name before executing any user import.
    oid = store.resolve(rev)
    validated = [_validate_module_name(m) for m in imports]
    for mod in validated:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                importlib.import_module(mod)
        except ArahError:
            raise
        except SystemExit as exc:
            raise _CliUsageError(
                f"SystemExit: {exc.code}",
                code="cli.import",
                path=mod,
            ) from None
        except Exception as exc:
            raise _CliUsageError(
                f"{type(exc).__name__}: {exc}",
                code="cli.import",
                path=mod,
            ) from None
    report = verify_commit(store, oid)
    return (0 if report.ok else 1), _format_verify(report, max_chars=max_chars)


# --------------------------------------------------------------------------- entry point


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``arah`` CLI and return its process exit code (0, 1 or 2)."""
    parser = _build_parser()
    try:
        raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
        try:
            args = parser.parse_args(_normalize_blame_args(raw_argv))
        except SystemExit as exc:
            if exc.code in (0, None):
                return 0
            sys.stderr.write(_format_error("cli.usage", None, str(exc.code)) + "\n")
            return 2

        stores: list[str] = (args.store or []) + (args.sub_store or [])
        if len(stores) > 1:
            raise _CliUsageError("duplicate --store option", code="cli.usage", path="store")
        store_path: str | None = stores[0] if stores else None

        # Validate CLI-level arguments before touching the store.
        index_coords: tuple[int, ...] | None = None
        if args.command == "blame":
            index_coords = _parse_index(args.index)

        with _open_store(store_path) as store:
            if args.command == "log":
                out = log(store, args.rev, max_commits=args.max_commits, max_chars=args.max_chars)
                code = 0
            elif args.command == "show":
                out = show(store, args.rev, max_chars=args.max_chars)
                code = 0
            elif args.command == "diff":
                d = diff(store, args.a, args.b, values=not args.no_values)
                out = d.summary(max_chars=args.max_chars)
                code = 0
            elif args.command == "blame":
                assert index_coords is not None
                b = blame(store, args.name, index_coords, rev=args.rev)
                out = _format_blame(store, b, max_chars=args.max_chars)
                code = 0
            elif args.command == "checkout":
                out = _run_checkout(store, args.rev)
                code = 0
            elif args.command == "verify":
                code, out = _run_verify(store, args.rev, args.imports, max_chars=args.max_chars)
            elif args.command == "fsck":
                report = store.fsck(full=not args.quick)
                out = report.summary(max_chars=args.max_chars)
                code = 0 if report.ok else 1
            else:  # pragma: no cover
                raise _CliUsageError(f"unknown command: {args.command!r}")

        sys.stdout.write(_sanitize_output(out) + "\n")
        return code
    except _CliUsageError as exc:
        sys.stderr.write(_format_error(exc.code, exc.path, str(exc)) + "\n")
        return 2
    except ArahError as exc:
        sys.stderr.write(_format_error(exc.code or "arah.error", exc.path, str(exc)) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
