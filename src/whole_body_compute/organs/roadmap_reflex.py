"""Deterministic PreInvocation reflex for the live WBC Roadmap (`state.db`).

When the user says "roadmap" (even in a short <10-word prompt), query
``.agents/state.db`` read-only and inject a compact, bounded brief of active,
blocked, queued (core initiatives/pipelines/launches separated from noisy
``rec-*`` tasks), and recently shipped items — mirroring ``today_reflex``.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from whole_body_compute.core.env import wbc_bool_env

_DEFAULT_DB_TIMEOUT_SEC = 0.35
_MAX_CHARS_DEFAULT = 2000
_MAX_ACTIVE_ITEMS = 6
_MAX_QUEUED_ITEMS = 6
_MAX_BLOCKED_ITEMS = 4
_MAX_RECENT_DONE = 4

_PRI_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}

_STRONG_ROADMAP_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:the|our|my|current|product|wbc)\s+roadmap\b"
    r"|\broadmap\s+(?:status|items?|summary|priorities|next|update|details?|snapshot)\b"
    r"|['\"]roadmap['\"]"
    r"|/roadmap\b"
    r")"
)
_WORD_ROADMAP_RE = re.compile(r"(?i)\broadmap\b")
_INCLUDE_RECS_RE = re.compile(r"(?i)\b(?:recs?|rec-|tasks?|recommendations?)\b")


def matches_roadmap_prompt(user_text: str) -> str | None:
    """Return trigger mode (``'strong'`` or ``'short'``) if prompt references the roadmap."""
    text = (user_text or "").strip()
    if not text:
        return None
    if _STRONG_ROADMAP_RE.search(text):
        return "strong"
    if _WORD_ROADMAP_RE.search(text) and len(text.split()) <= 10:
        return "short"
    return None


def _resolve_state_db_path(
    payload: dict[str, Any] | None = None,
    explicit_path: Path | str | None = None,
) -> Path | None:
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.is_file() else None
    bases: list[Path] = []
    if isinstance(payload, dict):
        for key in ("workspacePath", "workspace_path", "cwd"):
            raw = str(payload.get(key) or "").strip()
            if raw:
                bases.append(Path(raw))
    bases.append(Path.cwd())

    # 1. Exact workspace root check
    for base in bases:
        cand = base / ".agents" / "state.db"
        if cand.is_file():
            return cand

    # 2. Shallow 1-level child check (e.g. running inside ~/hq when state.db is in ~/hq/practice)
    child_hits: list[tuple[float, Path]] = []
    seen: set[Path] = set()
    for base in bases:
        if not base.is_dir() or base.is_symlink():
            continue
        try:
            entries = list(base.iterdir())
        except OSError:
            continue
        for child in entries:
            if child.name.startswith(".") or child.name in {"Library", "node_modules", "Applications"}:
                continue
            if not child.is_dir() or child.is_symlink():
                continue
            cand = child / ".agents" / "state.db"
            if cand.is_file() and cand not in seen:
                seen.add(cand)
                try:
                    mtime = cand.stat().st_mtime
                except OSError:
                    mtime = 0.0
                child_hits.append((mtime, cand))
    if child_hits:
        child_hits.sort(key=lambda x: -x[0])
        return child_hits[0][1]

    # 3. Fallback to shared workspace auto-discovery
    with contextlib.suppress(Exception):
        from whole_body_compute.telemetry.roadmap_view import (
            discover_roadmap_workspaces,
        )

        discovered = discover_roadmap_workspaces(limit=1)
        if discovered:
            cand = Path(discovered[0]["path"]) / ".agents" / "state.db"
            if cand.is_file():
                return cand
    return None


def load_roadmap_snapshot(
    db_path: Path | str | None = None,
    *,
    timeout_sec: float = _DEFAULT_DB_TIMEOUT_SEC,
) -> list[dict[str, Any]] | None:
    """Load ``work_items`` read-only from ``.agents/state.db``; return ``None`` on error."""
    if db_path is None:
        return None
    target = Path(db_path)
    if not target.is_file():
        return None
    uri = f"file:{quote(str(target.resolve()))}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, title, kind, status, priority, pinned, receipt_ref, spec_path, updated_at "
            "FROM work_items"
        ).fetchall()
        return [dict(r) for r in rows]
    except (OSError, sqlite3.Error):
        return None
    finally:
        if conn is not None:
            conn.close()


def _truncate(text: str, limit: int = 56) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 3)].rstrip() + "..."


def _parse_iso_ts(raw: Any) -> float:
    text = str(raw or "").strip()
    if not text:
        return 0.0
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp()


def _is_rec_noise(item: dict[str, Any]) -> bool:
    item_id = str(item.get("id") or "")
    return item_id.startswith("rec-")


def _sort_key(item: dict[str, Any]) -> tuple[int, int, float, str]:
    pinned_rank = 0 if item.get("pinned") else 1
    pri_rank = _PRI_ORDER.get(str(item.get("priority") or "P3"), 9)
    updated_ts = _parse_iso_ts(item.get("updated_at"))
    return (pinned_rank, pri_rank, -updated_ts, str(item.get("id") or ""))


def _format_item_line(item: dict[str, Any], *, include_ref: bool = True) -> str:
    pri = str(item.get("priority") or "P?")
    item_id = _truncate(str(item.get("id") or ""), 40)
    kind = str(item.get("kind") or "item")
    title = _truncate(str(item.get("title") or item_id), 56)
    ref = str(item.get("receipt_ref") or item.get("spec_path") or "").strip()
    ref_suffix = f" | `{_truncate(ref, 36)}`" if (include_ref and ref) else ""
    return f"- [{pri}] `{item_id}` ({kind}) — {title}{ref_suffix}"


def format_roadmap_brief(
    items: list[dict[str, Any]],
    *,
    max_chars: int = _MAX_CHARS_DEFAULT,
    include_recs: bool = False,
    now_ts: float | None = None,
) -> tuple[str, int]:
    """Render a compact, bounded brief of the roadmap ``work_items`` snapshot.

    Returns ``(markdown_text, total_item_count)``.
    """
    counts: dict[str, int] = {
        "active": 0,
        "queued": 0,
        "blocked": 0,
        "backlog": 0,
        "frozen": 0,
        "done": 0,
    }
    by_status: dict[str, list[dict[str, Any]]] = {k: [] for k in counts}

    for item in items:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "").strip().lower()
        if status in counts:
            counts[status] += 1
            by_status[status].append(item)

    queued_all = by_status["queued"]
    queued_core = [it for it in queued_all if not _is_rec_noise(it)]
    queued_rec = [it for it in queued_all if _is_rec_noise(it)]

    queued_label = (
        f"queued={len(queued_core)} core (+{len(queued_rec)} rec)"
        if queued_rec and not include_recs
        else f"queued={counts['queued']}"
    )
    lines: list[str] = [
        (
            "WBC Roadmap Snapshot "
            f"(active={counts['active']} · {queued_label} · blocked={counts['blocked']} · "
            f"backlog={counts['backlog']} · frozen={counts['frozen']} · done={counts['done']}):"
        )
    ]

    active_sorted = sorted(by_status["active"], key=_sort_key)
    if active_sorted:
        lines.append("Active:")
        for it in active_sorted[:_MAX_ACTIVE_ITEMS]:
            lines.append(_format_item_line(it))
        if len(active_sorted) > _MAX_ACTIVE_ITEMS:
            lines.append(f"- ... +{len(active_sorted) - _MAX_ACTIVE_ITEMS} more active")

    blocked_sorted = sorted(by_status["blocked"], key=_sort_key)
    if blocked_sorted:
        lines.append("Blocked:")
        for it in blocked_sorted[:_MAX_BLOCKED_ITEMS]:
            lines.append(_format_item_line(it))

    queued_display = queued_all if include_recs else queued_core
    queued_sorted = sorted(queued_display, key=_sort_key)
    if queued_sorted:
        heading = "Queued:" if include_recs else "Queued (core):"
        lines.append(heading)
        for it in queued_sorted[:_MAX_QUEUED_ITEMS]:
            lines.append(_format_item_line(it))
        if len(queued_sorted) > _MAX_QUEUED_ITEMS:
            lines.append(f"- ... +{len(queued_sorted) - _MAX_QUEUED_ITEMS} more queued")
    elif queued_rec and not include_recs:
        lines.append(f"Queued: 0 core ({len(queued_rec)} rec tasks collapsed)")

    ref_now = time.time() if now_ts is None else now_ts
    cutoff_48h = ref_now - (48 * 3600)
    done_recent = [
        it for it in by_status["done"] if _parse_iso_ts(it.get("updated_at")) >= cutoff_48h
    ]
    done_recent.sort(key=lambda it: -_parse_iso_ts(it.get("updated_at")))
    if done_recent:
        lines.append("Shipped (48h):")
        for it in done_recent[:_MAX_RECENT_DONE]:
            lines.append(_format_item_line(it))

    if counts["backlog"] or counts["frozen"]:
        lines.append(
            f"Omitted: {counts['backlog']} backlog, {counts['frozen']} frozen (`body plan next`)"
        )

    lines.append(
        "Source: .agents/state.db (read-only) | Mutate via `body plan done|set|park|spark`"
    )

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text, len(items)


def evaluate_preinvocation_roadmap_reflex(
    payload: dict[str, Any] | None,
    *,
    transcript_path_str: str = "",
    items_override: list[dict[str, Any]] | None = None,
    db_path: Path | str | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Evaluate PreInvocation payload and inject live roadmap brief on match."""
    t0 = time.perf_counter()
    empty_res: dict[str, Any] = {
        "matched": False,
        "trigger_mode": "",
        "item_count": 0,
        "system_message": "",
        "latency_ms": 0.0,
        "tokens_saved": 0,
    }

    if not wbc_bool_env("WBC_ROADMAP_REFLEX", default=True):
        return empty_res

    from whole_body_compute.organs.command_reflex import extract_clean_user_prompt

    user_text, is_fresh = extract_clean_user_prompt(payload, transcript_path_str=transcript_path_str)
    if not is_fresh or not user_text:
        return empty_res

    mode = matches_roadmap_prompt(user_text)
    if not mode:
        return empty_res

    if items_override is not None:
        items = items_override
    elif (
        db_path is None
        and os.environ.get("PYTEST_CURRENT_TEST")
        and not wbc_bool_env("WBC_ROADMAP_REFLEX_ALLOW_DB", default=False)
    ):
        return empty_res
    else:
        resolved_db = _resolve_state_db_path(payload, explicit_path=db_path)
        items = load_roadmap_snapshot(resolved_db)

    if not items:
        return empty_res

    include_recs = bool(_INCLUDE_RECS_RE.search(user_text))
    system_msg, total_items = format_roadmap_brief(
        items,
        include_recs=include_recs,
        now_ts=now_ts,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "matched": True,
        "trigger_mode": mode,
        "item_count": total_items,
        "system_message": system_msg,
        "latency_ms": latency_ms,
        "tokens_saved": 800,
    }
