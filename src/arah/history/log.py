"""Bounded, deterministic history views: :func:`commits`, :func:`log` and :func:`show`.

Every text output is strictly deterministic (UTC timestamps only, no locale dependence,
control characters and newlines sanitized in single-line fields) and bounded to at most
``max_chars`` characters.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator
from datetime import UTC, datetime

from arah.errors import StoreCorruptError, StoreError
from arah.store.objects import Changes, Commit, TensorChange, changes_parts_problem
from arah.store.repo import Store

__all__ = ["commits", "log", "show"]

_OLDER_MARKER = "...(older commits not shown)"
_TRUNCATED_MARKER = "...(truncated)"
_SHOW_MAX_TENSORS = 50
_SHOW_MAX_ALARMS = 20
_SHOW_MAX_FINDINGS = 5
_SHOW_WHY_MAX = 500
_SHOW_MSG_MAX = 1000
_SHOW_NOTE_MAX = 500
_SHOW_FINDING_MAX = 200


# --------------------------------------------------------------------------- shared helpers


def _invalid(message: str, path: str | None = None) -> StoreError:
    return StoreError(message, code="store.invalid", path=path)


def _check_store(store: object) -> Store:
    if not isinstance(store, Store):
        raise _invalid(f"store must be an arah Store, got {type(store).__name__}", "store")
    return store


def _check_pos_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise _invalid(f"{name} must be an int >= 1, got {value!r:.40}", name)
    return value


def _format_utc(time_ns: int) -> str:
    """UTC ISO-8601 timestamp (``YYYY-MM-DDTHH:MM:SSZ``), locale-independent."""
    secs = time_ns // 1_000_000_000
    try:
        dt = datetime.fromtimestamp(secs, tz=UTC)
    except (OverflowError, OSError, ValueError) as e:
        raise StoreCorruptError(
            f"commit timestamp {time_ns} is out of range: {e}",
            path="time_ns",
            hint="the commit object is damaged; run fsck",
        ) from None
    return (
        f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}Z"
    )


def _sanitize_line(text: str, max_len: int | None = None) -> str:
    """Collapse newlines/whitespace and replace non-whitespace control characters for safe
    single-line output, then clip to ``max_len`` characters if given."""
    chars: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Zl", "Zp"):
            chars.append(" " if ch.isspace() or ch in "\r\n\t\v\f\x85\u2028\u2029" else "?")
        else:
            chars.append(ch)
    cleaned = " ".join("".join(chars).split())
    if max_len is not None and len(cleaned) > max_len:
        if max_len <= 3:
            return cleaned[:max_len]
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _fmt_float(x: float) -> str:
    """Locale-independent compact representation of a non-negative float."""
    return f"{x:.6g}"


def _fit_max_chars(text: str, max_chars: int) -> str:
    """Ensure ``text`` is at most ``max_chars`` characters, marking truncation when cut."""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNCATED_MARKER):
        return text[:max_chars]
    return text[: max_chars - len(_TRUNCATED_MARKER)] + _TRUNCATED_MARKER


def _load_changes_parts(store: Store, commit: Commit) -> tuple[Changes, ...]:
    """Load all :class:`~arah.store.objects.Changes` parts of ``commit`` and verify their
    cross-object ordering and disjointness."""
    if not commit.changes:
        return ()
    parts = tuple(store.changes(part_oid) for part_oid in commit.changes)
    problem = changes_parts_problem(parts)
    if problem is not None:
        raise StoreCorruptError(
            f"commit {commit.oid} has inconsistent changes parts: {problem}",
            path=commit.oid,
            hint="the store is damaged; run fsck",
        )
    return parts


def _format_tensor_change(name: str, tc: TensorChange) -> str:
    """One bounded line describing a stored :class:`~arah.store.objects.TensorChange`."""
    safe_name = _sanitize_line(name)
    ov_k = tc.overlays["kept"]
    ov_a = tc.overlays["added"]
    ov_r = tc.overlays["removed"]
    ov_part = f" overlays=(+{ov_a}/-{ov_r}/={ov_k})" if (ov_k or ov_a or ov_r) else ""
    if tc.change == "modified" and tc.changed is not None:
        assert tc.max_abs_delta is not None
        assert tc.old_rms is not None
        assert tc.nonfinite_old is not None
        assert tc.nonfinite_new is not None
        assert tc.nonfinite_introduced is not None
        nf_part = (
            f" nonfinite=(old={tc.nonfinite_old}, new={tc.nonfinite_new}, "
            f"intro={tc.nonfinite_introduced})"
            if (tc.nonfinite_old or tc.nonfinite_new or tc.nonfinite_introduced)
            else ""
        )
        alarm_part = " [ALARM]" if tc.alarm else ""
        return (
            f"  {safe_name}: modified changed={tc.changed}/{tc.numel} "
            f"max|Δ|={_fmt_float(tc.max_abs_delta)} old_rms={_fmt_float(tc.old_rms)}"
            f"{nf_part}{ov_part}{alarm_part}"
        )
    return f"  {safe_name}: {tc.change} numel={tc.numel}{ov_part}"


# --------------------------------------------------------------------------- commits


def commits(store: Store, rev: str = "HEAD", *, limit: int | None = None) -> Iterator[Commit]:
    """Walk first-parent commits starting at ``rev`` (resolved via :meth:`Store.resolve`).

    Validates ``store``, ``limit`` and ``rev`` eagerly (raising :class:`StoreError` on an
    unborn HEAD or bad revision before iteration begins), then yields commits lazily one at
    a time. ``limit=None`` walks to the root commit; ``limit=0`` yields nothing.
    """
    s = _check_store(store)
    if limit is not None and (type(limit) is not int or limit < 0):
        raise _invalid(f"limit must be an int >= 0 or None, got {limit!r:.40}", "limit")
    start = s.resolve(rev)
    return _walk_commits(s, start, limit)


def _walk_commits(store: Store, start: str, limit: int | None) -> Iterator[Commit]:
    cur: str | None = start
    yielded = 0
    seen: set[str] = set()
    while cur is not None and (limit is None or yielded < limit):
        if cur in seen:
            raise StoreCorruptError(
                f"commit graph has a cycle at {cur}",
                path=cur,
                hint="the store is damaged; run fsck",
            )
        seen.add(cur)
        c = store.commit(cur)
        yield c
        yielded += 1
        cur = c.parents[0] if c.parents else None


# --------------------------------------------------------------------------- log


def _format_log_line(store: Store, commit: Commit) -> str:
    parts = _load_changes_parts(store, commit)
    changed = sum(len(p.tensors) for p in parts)
    ts = _format_utc(commit.time_ns)
    author = _sanitize_line(commit.author, 40)
    why = _sanitize_line(commit.why, 120)
    return (
        f"{commit.oid[:12]} {ts} {author} "
        f"grad={commit.gradient.label} alarms={len(commit.checks.alarms)} "
        f"changed={changed}: {why}"
    )


def log(store: Store, rev: str = "HEAD", *, max_commits: int = 20, max_chars: int = 4000) -> str:
    """Return a bounded, deterministic one-line-per-commit log starting at ``rev``.

    Walks first parents up to ``max_commits`` commits and at most ``max_chars`` characters.
    If older commits remain (because of ``max_commits`` or ``max_chars``), appends
    ``...(older commits not shown)``.
    """
    s = _check_store(store)
    mc = _check_pos_int(max_commits, "max_commits")
    cap = _check_pos_int(max_chars, "max_chars")

    lines: list[str] = []
    used = 0
    truncated = False
    first_line: str | None = None
    first_has_more = False

    for count, commit in enumerate(commits(s, rev, limit=mc), start=1):
        has_more = bool(commit.parents)
        line = _format_log_line(s, commit)
        if first_line is None:
            first_line = line
            first_has_more = has_more
        add_len = len(line) + (1 if lines else 0)
        reserve = (1 + len(_OLDER_MARKER)) if has_more else 0
        if used + add_len + reserve > cap:
            truncated = True
            break
        lines.append(line)
        used += add_len
        if count == mc and has_more:
            truncated = True

    if truncated:
        if not lines and first_line is not None and not first_has_more:
            return _fit_max_chars(first_line, cap)
        if lines and used + 1 + len(_OLDER_MARKER) <= cap:
            lines.append(_OLDER_MARKER)
            return "\n".join(lines)
        if not lines:
            return _OLDER_MARKER[:cap]
        return _fit_max_chars("\n".join(lines) + "\n" + _OLDER_MARKER, cap)

    return "\n".join(lines)


# --------------------------------------------------------------------------- show


def show(store: Store, rev: str = "HEAD", *, max_chars: int = 4000) -> str:
    """Return a bounded, deterministic detailed report of commit ``rev``.

    Includes the commit header, checks, gradient label, harness info, and up to the first
    50 changed tensors (merged across all ``Changes`` parts in sorted name order), always
    at most ``max_chars`` characters.
    """
    s = _check_store(store)
    cap = _check_pos_int(max_chars, "max_chars")
    oid = s.resolve(rev)
    c = s.commit(oid)
    parts = _load_changes_parts(s, c)
    total_changes = sum(len(p.tensors) for p in parts)

    parents_str = ", ".join(c.parents) if c.parents else "none"
    meta: list[str] = [
        f"commit {c.oid}",
        f"parents: {parents_str}",
        f"date: {_format_utc(c.time_ns)}",
        f"author: {_sanitize_line(c.author, 120)}",
        f"model_class: {_sanitize_line(c.model_class, 200)}",
        f"why: {_sanitize_line(c.why, _SHOW_WHY_MAX)}",
    ]
    if c.message is not None:
        meta.append(f"message: {_sanitize_line(c.message, _SHOW_MSG_MAX)}")

    # Checks
    chk = c.checks
    meta.append(
        f"checks: audit_ok={chk.audit_ok} drift_check={chk.drift_check} "
        f"on_alarm={chk.on_alarm} alarms={len(chk.alarms)}"
    )
    if chk.alarms:
        shown_alarms = ", ".join(_sanitize_line(a) for a in chk.alarms[:_SHOW_MAX_ALARMS])
        more_alarms = len(chk.alarms) - _SHOW_MAX_ALARMS
        suffix = f", ...(+{more_alarms})" if more_alarms > 0 else ""
        meta.append(f"  alarms: {shown_alarms}{suffix}")
    if chk.verifiers:
        for v in chk.verifiers:
            v_line = (
                f"  verifier {_sanitize_line(v.name)}@{_sanitize_line(v.version)} "
                f"({v.kind}): {v.status}"
            )
            if v.findings:
                shown_f = "; ".join(
                    _sanitize_line(f, _SHOW_FINDING_MAX) for f in v.findings[:_SHOW_MAX_FINDINGS]
                )
                more_f = len(v.findings) - _SHOW_MAX_FINDINGS
                f_suffix = f"; ...(+{more_f})" if more_f > 0 else ""
                v_line += f" [{shown_f}{f_suffix}]"
            meta.append(v_line)
    else:
        meta.append("  verifiers: none")

    # Gradient
    g = c.gradient
    g_line = (
        f"gradient: label={g.label} tracked={g.tracked} "
        f"hook_events={g.hook_events} grad_present={g.grad_present_total}"
    )
    if g.grad_present:
        gp = ", ".join(_sanitize_line(n) for n in g.grad_present)
        more_gp = g.grad_present_total - len(g.grad_present)
        g_line += f" ({gp}{f', ...(+{more_gp})' if more_gp > 0 else ''})"
    meta.append(g_line)
    if g.declared_note is not None:
        meta.append(f"  note: {_sanitize_line(g.declared_note, _SHOW_NOTE_MAX)}")

    # Harness
    h = c.harness
    if h.tools_allowed is None:
        tools = "none"
    elif not h.tools_allowed:
        tools = "[]"
    else:
        tools = "[" + ", ".join(_sanitize_line(t) for t in h.tools_allowed) + "]"
    fp = "none" if h.forward_passes is None else str(h.forward_passes)
    eq = "none" if h.eval_queries is None else str(h.eval_queries)
    meta.append(f"harness: tools_allowed={tools} forward_passes={fp} eval_queries={eq}")

    # Changes section
    if total_changes == 0:
        meta.append("changes: none")
        return _fit_max_chars("\n".join(meta), cap)

    meta.append(f"changes ({total_changes} tensors):")
    meta_text = "\n".join(meta)
    if len(meta_text) >= cap:
        return _fit_max_chars(meta_text, cap)

    # Collect up to the first 50 tensor changes in sorted order across all parts.
    change_lines: list[str] = []
    for part in parts:
        for name, tc in part.tensors.items():
            change_lines.append(_format_tensor_change(name, tc))
            if len(change_lines) >= _SHOW_MAX_TENSORS:
                break
        if len(change_lines) >= _SHOW_MAX_TENSORS:
            break

    out_lines = list(meta)
    used = len(meta_text)
    shown = 0
    for idx, line in enumerate(change_lines):
        remaining_after = total_changes - (idx + 1)
        tail = f"  ...(+{remaining_after})" if remaining_after > 0 else ""
        reserve = (1 + len(tail)) if tail else 0
        if used + 1 + len(line) + reserve > cap:
            break
        out_lines.append(line)
        used += 1 + len(line)
        shown += 1

    omitted = total_changes - shown
    if omitted > 0:
        tail = f"  ...(+{omitted})"
        if used + 1 + len(tail) <= cap:
            out_lines.append(tail)
        else:
            return _fit_max_chars("\n".join(out_lines) + "\n" + tail, cap)
    return "\n".join(out_lines)
