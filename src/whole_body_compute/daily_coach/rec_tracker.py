"""Persistent end-to-end tracking for WBC dashboard recommendations.

Links Dashboard prompt copies -> `.agents/state.db` Roadmap items -> agent
`PreInvocation` / `UserPromptSubmit` recognition -> completion & analysis.
"""

from __future__ import annotations

import contextlib
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from whole_body_compute.onboarding.work_state_store import (
    _iso_utc,
    _open_db,
    _row_to_dict,
    _utc_now,
    get_item,
    state_db_path,
)

REC_TAG_RE = re.compile(r"\[wbc-rec:([A-Za-z0-9._-]{3,80})\]")
_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def resolve_default_repo_root(explicit_root: Path | str | None = None) -> Path:
    """Resolve the workspace root containing `.agents/state.db`."""
    if explicit_root is not None:
        return Path(explicit_root).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if state_db_path(cwd).is_file():
        return cwd
    repo_candidate = Path(__file__).resolve().parents[3]
    if state_db_path(repo_candidate).is_file():
        return repo_candidate
    return cwd


def make_tracking_id(source_id: str, *, suffix: str | None = None) -> str:
    """Build a short, readable, URL/CLI-safe recommendation tracking ID."""
    raw = _SLUG_CLEAN_RE.sub("-", str(source_id or "rec").strip().lower()).strip("-")
    # Keep slugs concise while preserving recognizable prefixes like hot-monolith-read
    slug = raw[:36].strip("-") or "rec"
    tok = (str(suffix).strip().lower() if suffix else uuid.uuid4().hex[:6])
    tok = _SLUG_CLEAN_RE.sub("", tok)[:8] or uuid.uuid4().hex[:6]
    return f"rec-{slug}-{tok}"


def extract_rec_tracking_id(text: str) -> str:
    """Return the first `[wbc-rec:<id>]` tracking ID found in `text`, or `''`."""
    if not text or "[wbc-rec:" not in text:
        return ""
    m = REC_TAG_RE.search(text)
    return m.group(1) if m else ""


def append_rec_tag(
    prompt: str,
    tracking_id: str,
    *,
    source_id: str = "",
    registered: bool = True,
) -> str:
    """Append a persistent `[wbc-rec:<id>]` tie-back footer to `prompt`."""
    base = str(prompt or "").strip()
    if not base:
        return ""
    if base.startswith("/"):
        # Slash commands like `/model ...` must stay exact to remain runnable.
        return base
    if f"[wbc-rec:{tracking_id}]" in base:
        return base
    existing = extract_rec_tracking_id(base)
    if existing:
        return base
    ref_part = f"ref: {source_id}; " if source_id else ""
    if registered:
        tail = f"({ref_part}tracked in Roadmap; when done run `body plan done {tracking_id}`)"
    else:
        tail = f"({ref_part}not yet registered in a Roadmap DB; skip `body plan done {tracking_id}`)"
    footer = (
        "Note: Consider this feedback from Whole Body Compute and decide if it is worth doing "
        "before making changes (if not, explain why and skip it).\n"
        f"[wbc-rec:{tracking_id}] {tail}"
    )
    return f"{base}\n\n{footer}"


def _extract_display_path(prompt: str, source_id: str, explicit_path: str = "") -> str:
    if explicit_path and explicit_path.strip():
        return explicit_path.strip()
    if "`" in prompt:
        m = re.search(r"`([^`\s]+\.(?:py|js|ts|tsx|jsx|html|css|md|sh|swift|json|yml|yaml))`", prompt)
        if m:
            return m.group(1)
    if ":" in source_id:
        tail = source_id.split(":", 1)[1].strip()
        if "." in tail:
            return tail
    return ""


def register_rec_in_roadmap(
    *,
    source_type: str,
    source_id: str,
    title: str,
    prompt: str,
    tracking_id: str = "",
    severity: str = "warn",
    category: str = "",
    metric_value: float | None = None,
    estimated_tokens_per_day: int | None = None,
    spec_path: str = "",
    repo_root: Path | str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Create a Roadmap item in `.agents/state.db` and return the tagged prompt + metadata."""
    clean_source_id = str(source_id or "").strip() or "recommendation"
    clean_title = str(title or clean_source_id).strip()
    tid = str(tracking_id or "").strip() or make_tracking_id(clean_source_id)
    tagged_prompt = append_rec_tag(prompt, tid, source_id=clean_source_id)
    resolved_spec = _extract_display_path(prompt, clean_source_id, explicit_path=spec_path)
    root = resolve_default_repo_root(repo_root)
    ref_now = _utc_now(now)
    now_iso = _iso_utc(ref_now)
    pri = "P0" if str(severity or "").lower() in ("high", "critical", "p0") else "P1"

    meta = {
        "tracking_id": tid,
        "source_type": str(source_type or "leak").strip(),
        "source_id": clean_source_id,
        "category": str(category or "").strip(),
        "severity": str(severity or "warn").strip().lower(),
        "metric_value": metric_value,
        "estimated_tokens_per_day": estimated_tokens_per_day,
        "spec_path": resolved_spec,
    }

    registered = False
    roadmap_status = "queued"
    if state_db_path(root).is_file() or repo_root is not None:
        with contextlib.suppress(Exception):
            with _open_db(root) as conn:
                prev = conn.execute("SELECT * FROM work_items WHERE id = ?", (tid,)).fetchone()
                before = _row_to_dict(prev) if prev is not None else None
                paths = [resolved_spec] if resolved_spec else []
                conn.execute(
                    "INSERT INTO work_items ("
                    "id,title,kind,status,priority,parent_id,depends_on_json,phases_json,"
                    "spec_path,resume_prompt,due_at,expires_at,receipt_ref,updated_at,"
                    "last_touched_at,paths_json,origin,pinned"
                    ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(id) DO UPDATE SET "
                    "resume_prompt=excluded.resume_prompt, updated_at=excluded.updated_at, "
                    "last_touched_at=excluded.last_touched_at",
                    (
                        tid,
                        clean_title[:160],
                        "task",
                        roadmap_status,
                        pri,
                        None,
                        "[]",
                        "[]",
                        resolved_spec,
                        tagged_prompt,
                        None,
                        None,
                        clean_source_id,
                        now_iso,
                        now_iso,
                        json.dumps(paths),
                        "wbc_rec",
                        0,
                    ),
                )
                after = _row_to_dict(conn.execute("SELECT * FROM work_items WHERE id = ?", (tid,)).fetchone())
                after_event = {**after, "rec_meta": meta}
                conn.execute(
                    "INSERT INTO work_events (ts,item_id,source,before_json,after_json) VALUES (?,?,?,?,?)",
                    (
                        now_iso,
                        tid,
                        "dashboard_copy",
                        json.dumps(before) if before else None,
                        json.dumps(after_event),
                    ),
                )
            registered = True

    if not registered:
        tagged_prompt = append_rec_tag(prompt, tid, source_id=clean_source_id, registered=False)

    return {
        "tracking_id": tid,
        "roadmap_item_id": tid,
        "source_type": meta["source_type"],
        "source_id": clean_source_id,
        "tagged_prompt": tagged_prompt,
        "registered_in_roadmap": registered,
        "status": roadmap_status,
        "spec_path": resolved_spec,
    }


def record_rec_prompt_used(
    user_prompt: str,
    *,
    conv_id: str,
    harness: str = "",
    repo_root: Path | str | None = None,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Detect `[wbc-rec:<id>]` in a submitted agent prompt and record usage in `.agents/state.db`."""
    tid = extract_rec_tracking_id(user_prompt)
    if not tid:
        return None
    root = resolve_default_repo_root(repo_root)
    if not state_db_path(root).is_file():
        return {"tracking_id": tid, "found": False, "transitioned": False}
    existing = get_item(root, tid)
    if existing is None:
        return {"tracking_id": tid, "found": False, "transitioned": False}

    ref_now = _utc_now(now)
    now_iso = _iso_utc(ref_now)
    prev_status = str(existing.get("status") or "queued")
    new_status = "active" if prev_status in ("queued", "backlog", "frozen") else prev_status
    transitioned = new_status != prev_status
    clean_conv_id = str(conv_id or "").strip()
    clean_harness = str(harness or "").strip() or "unknown"
    usage_meta = {
        "conversation_id": clean_conv_id,
        "harness": clean_harness,
        "tracking_id": tid,
        "prev_status": prev_status,
        "new_status": new_status,
    }

    with _open_db(root) as conn:
        prev_row = conn.execute("SELECT * FROM work_items WHERE id = ?", (tid,)).fetchone()
        if prev_row is None:
            return {"tracking_id": tid, "found": False, "transitioned": False}
        if clean_conv_id:
            prior_rows = conn.execute(
                "SELECT after_json FROM work_events WHERE item_id = ? AND source = 'agent_prompt_submit'",
                (tid,),
            ).fetchall()
            for prow in prior_rows:
                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    pdata = json.loads(prow["after_json"] or "{}")
                    if (
                        isinstance(pdata, dict)
                        and isinstance(pdata.get("agent_usage"), dict)
                        and pdata["agent_usage"].get("conversation_id") == clean_conv_id
                    ):
                        return {
                            "tracking_id": tid,
                            "found": True,
                            "title": str(existing.get("title") or tid),
                            "prev_status": prev_status,
                            "status": prev_status,
                            "transitioned": False,
                            "deduped": True,
                            "conversation_id": clean_conv_id,
                            "harness": clean_harness,
                        }
        before = _row_to_dict(prev_row)
        conn.execute(
            "UPDATE work_items SET status = ?, updated_at = ?, last_touched_at = ? WHERE id = ?",
            (new_status, now_iso, now_iso, tid),
        )
        after = _row_to_dict(conn.execute("SELECT * FROM work_items WHERE id = ?", (tid,)).fetchone())
        conn.execute(
            "INSERT INTO work_events (ts,item_id,source,before_json,after_json) VALUES (?,?,?,?,?)",
            (
                now_iso,
                tid,
                "agent_prompt_submit",
                json.dumps(before),
                json.dumps({**after, "agent_usage": usage_meta}),
            ),
        )

    return {
        "tracking_id": tid,
        "found": True,
        "title": str(existing.get("title") or tid),
        "prev_status": prev_status,
        "status": new_status,
        "transitioned": transitioned,
        "conversation_id": usage_meta["conversation_id"],
        "harness": usage_meta["harness"],
    }


def mark_rec_done_by_source(
    source_id: str,
    *,
    repo_root: Path | str | None = None,
    now: datetime | None = None,
) -> list[str]:
    """Mark any open `wbc_rec` Roadmap items linked to `source_id` as `done`."""
    from whole_body_compute.onboarding.work_state_store import mark_done

    clean_source_id = str(source_id or "").strip()
    if not clean_source_id:
        return []
    root = resolve_default_repo_root(repo_root)
    if not state_db_path(root).is_file():
        return []
    matching_ids: list[str] = []
    with contextlib.suppress(Exception), _open_db(root, readonly=True) as conn:
        rows = conn.execute(
            "SELECT id FROM work_items "
            "WHERE origin = 'wbc_rec' AND receipt_ref = ? "
            "AND status NOT IN ('done', 'cancelled', 'archived')",
            (clean_source_id,),
        ).fetchall()
        matching_ids = [str(r["id"]) for r in rows if r["id"]]
    marked: list[str] = []
    for item_id in matching_ids:
        with contextlib.suppress(Exception):
            mark_done(root, item_id, source="dashboard_done", now=now)
            marked.append(item_id)
    return marked


def _fmt_tok_short(val: float) -> str:
    n = max(0.0, float(val))
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K" if n < 10_000 else f"{round(n / 1_000)}K"
    return f"{round(n)}"


def build_rec_impact_report(
    repo_root: Path | str | None = None,
    *,
    mcp_servers: list[dict[str, Any]] | None = None,
    limit: int = 15,
) -> dict[str, Any]:
    """Build before/after impact summary for tracked `wbc_rec` recommendations."""
    root = resolve_default_repo_root(repo_root)
    empty_summary = {
        "total_tracked": 0,
        "done_count": 0,
        "helped_count": 0,
        "open_count": 0,
        "est_tokens_per_day_verified": 0,
        "est_tokens_per_day_total": 0,
    }
    if not state_db_path(root).is_file():
        return {"status": "ok", "summary": empty_summary, "items": []}

    raw_items: list[dict[str, Any]] = []
    events_by_item: dict[str, list[dict[str, Any]]] = {}
    with contextlib.suppress(Exception), _open_db(root, readonly=True) as conn:
        rows = conn.execute(
            "SELECT * FROM work_items WHERE origin = 'wbc_rec' "
            "ORDER BY updated_at DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()
        raw_items = [_row_to_dict(r) for r in rows]
        if raw_items:
            ids = [str(it["id"]) for it in raw_items]
            placeholders = ",".join("?" for _ in ids)
            ev_rows = conn.execute(
                f"SELECT item_id, ts, source, after_json FROM work_events "
                f"WHERE item_id IN ({placeholders}) ORDER BY event_id ASC",
                tuple(ids),
            ).fetchall()
            for er in ev_rows:
                iid = str(er["item_id"])
                after_obj: dict[str, Any] = {}
                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    parsed = json.loads(er["after_json"] or "{}")
                    if isinstance(parsed, dict):
                        after_obj = parsed
                events_by_item.setdefault(iid, []).append({
                    "ts": str(er["ts"] or ""),
                    "source": str(er["source"] or ""),
                    "after": after_obj,
                })

    if not raw_items:
        return {"status": "ok", "summary": empty_summary, "items": []}

    # Snapshot active (non-pruned, non-dormant? actually currently active/enabled) MCP names
    # once when any tracked item references `unused_mcp:`.
    has_mcp_rec = any(str(it.get("receipt_ref") or "").startswith("unused_mcp:") for it in raw_items)
    active_mcp_names: set[str] | None = None
    if has_mcp_rec:
        servers: list[dict[str, Any]] = []
        if mcp_servers is not None:
            servers = mcp_servers
        else:
            with contextlib.suppress(Exception):
                from whole_body_compute.finops.leak_radar import _load_mcp_servers

                servers = _load_mcp_servers()
        active_mcp_names = {
            str(s.get("name") or "").strip()
            for s in servers
            if isinstance(s, dict) and s.get("name") and not s.get("disabled")
        }

    items_out: list[dict[str, Any]] = []
    done_count = helped_count = open_count = 0
    verified_tok_day = total_tok_day = 0

    for it in raw_items:
        iid = str(it.get("id") or "")
        status = str(it.get("status") or "queued")
        source_id = str(it.get("receipt_ref") or "")
        evs = events_by_item.get(iid, [])
        rec_meta: dict[str, Any] = {}
        done_ts = ""
        done_source = ""
        created_ts = str(evs[0]["ts"]) if evs else str(it.get("updated_at") or "")
        for ev in evs:
            after = ev["after"]
            if isinstance(after.get("rec_meta"), dict):
                rec_meta = dict(after["rec_meta"])
            if after.get("status") == "done":
                done_ts = ev["ts"]
                done_source = ev["source"]

        source_type = str(rec_meta.get("source_type") or ("leak" if ":" in source_id else "coach_card"))
        metric_val = rec_meta.get("metric_value")
        est_tok = rec_meta.get("estimated_tokens_per_day")
        est_tok_int = max(0, int(est_tok)) if isinstance(est_tok, (int, float)) else 0
        total_tok_day += est_tok_int

        baseline_label = "—"
        if isinstance(metric_val, (int, float)) and source_id.startswith("unused_mcp:"):
            baseline_label = f"{_fmt_tok_short(metric_val)} Turn-0 tok"
        elif est_tok_int > 0:
            baseline_label = f"~{_fmt_tok_short(est_tok_int)} tok/day"
        elif isinstance(metric_val, (int, float)):
            baseline_label = f"{metric_val:g}"

        verdict = "open"
        verdict_label = "Open"
        outcome_label = "Pending"
        savings_verified = False

        if status == "done":
            done_count += 1
            if source_id.startswith("unused_mcp:") and active_mcp_names is not None:
                mcp_name = source_id.split(":", 1)[1].strip()
                if mcp_name and mcp_name not in active_mcp_names:
                    verdict = "helped"
                    verdict_label = "Helped"
                    savings_verified = True
                    helped_count += 1
                    verified_tok_day += est_tok_int
                    outcome_label = (
                        f"Removed (-{_fmt_tok_short(metric_val)} Turn-0 tok)"
                        if isinstance(metric_val, (int, float)) and metric_val > 0
                        else "MCP removed"
                    )
                else:
                    verdict = "still_active"
                    verdict_label = "Still active"
                    outcome_label = f"{mcp_name} still enabled"
            else:
                verdict = "done"
                verdict_label = "Done"
                outcome_label = "Closed — tracking recurrence"
        elif status == "active":
            open_count += 1
            verdict = "in_progress"
            verdict_label = "In progress"
            outcome_label = "Prompt submitted"
        else:
            open_count += 1

        items_out.append({
            "id": iid,
            "title": str(it.get("title") or source_id or iid),
            "source_id": source_id,
            "source_type": source_type,
            "category": str(rec_meta.get("category") or ""),
            "status": status,
            "verdict": verdict,
            "verdict_label": verdict_label,
            "savings_verified": savings_verified,
            "baseline_label": baseline_label,
            "outcome_label": outcome_label,
            "metric_value": metric_val,
            "estimated_tokens_per_day": est_tok_int,
            "created_at": created_ts,
            "done_at": done_ts,
            "done_source": done_source,
        })

    return {
        "status": "ok",
        "summary": {
            "total_tracked": len(items_out),
            "done_count": done_count,
            "helped_count": helped_count,
            "open_count": open_count,
            "est_tokens_per_day_verified": verified_tok_day,
            "est_tokens_per_day_total": total_tok_day,
        },
        "items": items_out,
    }
