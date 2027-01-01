"""Read-only JSON payload builder for the Telemetry UI Roadmap tab (`.agents/state.db`)."""

from __future__ import annotations

import contextlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from whole_body_compute.onboarding.work_state_momentum import (
    SHIPPED_WINDOW_HOURS,
    _epoch,
)
from whole_body_compute.onboarding.work_state_store import (
    _PRI_RANK,
    VALID_STATUSES,
    _iso_utc,
    _open_db,
    _parse_iso,
    _utc_now,
    audit_state_health,
    list_items,
    state_db_path,
)
from whole_body_compute.telemetry.roadmap_costs import (
    attribute_roadmap_costs,
    empty_item_cost,
    empty_portfolio_costs,
)


def _compact_phases(raw: Any) -> list[dict[str, Any]]:
    phases: list[dict[str, Any]] = []
    for p in list(raw or []):
        if isinstance(p, dict):
            title = str(p.get("title") or "").strip()
            if title:
                phases.append({"title": title, "done": bool(p.get("done", False))})
    return phases


def _compact_item(
    it: dict[str, Any],
    cost_enrichment: dict[str, Any] | None = None,
    *,
    default_basis: str = "equiv_only",
    runtime_billed_usd_30d: float = 0.0,
) -> dict[str, Any]:
    phases = _compact_phases(it.get("phases"))
    done_phases = sum(1 for p in phases if p["done"])
    open_phase = next((p["title"] for p in phases if not p["done"]), "")
    paths = [str(p).strip() for p in (it.get("paths") or []) if str(p).strip()]
    depends_on = [str(d).strip() for d in (it.get("depends_on") or []) if str(d).strip()]
    fkeys = (
        list(cost_enrichment.get("feature_keys") or [])
        if cost_enrichment is not None
        else [str(k).strip() for k in (it.get("feature_keys") or []) if str(k).strip()]
    )
    linked = list(cost_enrichment.get("linked_features") or []) if cost_enrichment is not None else []
    cost_obj = (
        dict(cost_enrichment["cost"])
        if cost_enrichment is not None and isinstance(cost_enrichment.get("cost"), dict)
        else empty_item_cost(basis=default_basis, runtime_billed_usd_30d=runtime_billed_usd_30d)
    )
    return {
        "id": str(it.get("id") or ""),
        "title": str(it.get("title") or ""),
        "kind": str(it.get("kind") or "task"),
        "status": str(it.get("status") or "queued"),
        "priority": str(it.get("priority") or "P1"),
        "origin": str(it.get("origin") or "manual"),
        "pinned": bool(it.get("pinned", False)),
        "parent_id": str(it.get("parent_id") or ""),
        "depends_on": depends_on,
        "paths": paths,
        "feature_keys": fkeys,
        "linked_features": linked,
        "cost": cost_obj,
        "due_at": str(it.get("due_at") or ""),
        "expires_at": str(it.get("expires_at") or ""),
        "spec_path": str(it.get("spec_path") or ""),
        "receipt_ref": str(it.get("receipt_ref") or ""),
        "resume_prompt": str(it.get("resume_prompt") or ""),
        "last_touched_at": str(it.get("last_touched_at") or it.get("updated_at") or ""),
        "phases": phases,
        "phase_done": done_phases,
        "phase_total": len(phases),
        "active_phase": open_phase,
    }


def _safe_json_obj(raw: Any) -> dict[str, Any] | None:
    if not raw or not isinstance(raw, str):
        return None
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    return None


def _summarize_event_diff(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> tuple[str, list[dict[str, Any]]]:
    if not after:
        return "updated", []
    if not before:
        st = str(after.get("status") or "queued")
        pri = str(after.get("priority") or "P1")
        return f"created ({pri} · {st})", []
    changes: list[dict[str, Any]] = []
    for field in ("status", "priority", "pinned", "receipt_ref", "title", "due_at", "expires_at"):
        old_val = before.get(field)
        new_val = after.get(field)
        if old_val != new_val:
            changes.append({"field": field, "before": old_val, "after": new_val})
    old_phases = _compact_phases(before.get("phases"))
    new_phases = _compact_phases(after.get("phases"))
    if old_phases != new_phases:
        old_done = sum(1 for p in old_phases if p["done"])
        new_done = sum(1 for p in new_phases if p["done"])
        changes.append(
            {
                "field": "phases",
                "before": f"{old_done}/{len(old_phases)}",
                "after": f"{new_done}/{len(new_phases)}",
            }
        )
    if not changes:
        return "touched", []
    parts = [f"{c['field']}: {c['before'] or '—'} → {c['after'] or '—'}" for c in changes[:3]]
    if len(changes) > 3:
        parts.append(f"+{len(changes) - 3} more")
    return " · ".join(parts), changes


def get_roadmap_item_events(
    item_id: str,
    repo_root: Path | str | None = None,
    *,
    limit: int = 30,
) -> dict[str, Any]:
    """Return read-only work_events timeline for a single roadmap item."""
    clean_id = str(item_id or "").strip()
    if not clean_id:
        return {"ok": False, "has_state_db": False, "item_id": "", "events": []}
    root = (
        Path(repo_root).expanduser().resolve()
        if repo_root is not None
        else _resolve_default_repo_root()
    )
    if not state_db_path(root).is_file():
        return {"ok": True, "has_state_db": False, "item_id": clean_id, "events": []}
    bounded_limit = max(1, min(int(limit), 100))
    with _open_db(root, readonly=True) as conn:
        rows = conn.execute(
            "SELECT event_id, ts, item_id, source, before_json, after_json "
            "FROM work_events WHERE item_id = ? ORDER BY event_id DESC LIMIT ?",
            (clean_id, bounded_limit),
        ).fetchall()
    events: list[dict[str, Any]] = []
    for row in rows:
        before = _safe_json_obj(row["before_json"])
        after = _safe_json_obj(row["after_json"])
        summary, changes = _summarize_event_diff(before, after)
        events.append(
            {
                "event_id": int(row["event_id"]),
                "ts": str(row["ts"] or ""),
                "source": str(row["source"] or "unknown"),
                "summary": summary,
                "changes": changes,
            }
        )
    return {
        "ok": True,
        "has_state_db": True,
        "item_id": clean_id,
        "events": events,
    }


_WORKSPACE_SCAN_PARENTS = (
    "Projects",
    "projects",
    "work",
    "code",
    "dev",
    "src",
    "repos",
    "hq",
    "workspace",
    "workspaces",
)
_SKIP_SCAN_DIRS = frozenset({
    "Library",
    "node_modules",
    "Applications",
    "Pictures",
    "Movies",
    "Music",
    "Downloads",
    "Public",
})


def _iter_workspace_candidates(home: Path) -> list[Path]:
    """Yield shallow candidate project directories under *home* without walking deep trees."""
    candidates: list[Path] = []
    if state_db_path(home).is_file():
        candidates.append(home)
    for parent_name in _WORKSPACE_SCAN_PARENTS:
        parent = home / parent_name
        if not parent.is_dir() or parent.is_symlink():
            continue
        if state_db_path(parent).is_file():
            candidates.append(parent)
        try:
            entries = list(parent.iterdir())
        except OSError:
            continue
        for child in entries:
            if child.name.startswith(".") or child.name in _SKIP_SCAN_DIRS:
                continue
            if not child.is_dir() or child.is_symlink():
                continue
            if state_db_path(child).is_file():
                candidates.append(child)
    return candidates


def discover_roadmap_workspaces(
    *,
    home: Path | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Return user workspaces containing `.agents/state.db`, newest first."""
    base_home = (home if home is not None else Path.home()).expanduser().resolve()
    found: dict[tuple[int, int] | str, dict[str, Any]] = {}

    def _record(cand: Path) -> None:
        resolved = cand.resolve()
        db_file = state_db_path(resolved)
        if not db_file.is_file():
            return
        try:
            st = db_file.stat()
            mtime = st.st_mtime
            key: tuple[int, int] | str = (st.st_dev, st.st_ino)
        except OSError:
            mtime = 0.0
            key = os.path.normcase(str(resolved))
        if key in found:
            return
        found[key] = {"path": str(resolved), "name": resolved.name, "mtime": mtime}

    for env_key in ("WBC_ROADMAP_WORKSPACE", "WBC_WORKSPACE"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            _record(Path(raw).expanduser())

    for cand in _iter_workspace_candidates(base_home):
        _record(cand)

    ranked = sorted(found.values(), key=lambda w: (-float(w["mtime"]), w["name"].lower()))
    return [{"path": w["path"], "name": w["name"]} for w in ranked[: max(1, int(limit))]]


def _resolve_default_repo_root(*, home: Path | None = None, repo_candidate: Path | None = None) -> Path:
    for env_key in ("WBC_ROADMAP_WORKSPACE", "WBC_WORKSPACE"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            env_dir = Path(raw).expanduser().resolve()
            if state_db_path(env_dir).is_file():
                return env_dir
    cwd = Path.cwd().resolve()
    if state_db_path(cwd).is_file():
        return cwd
    candidate = (
        repo_candidate.expanduser().resolve()
        if repo_candidate is not None
        else Path(__file__).resolve().parents[3]
    )
    if state_db_path(candidate).is_file():
        return candidate
    discovered = discover_roadmap_workspaces(home=home, limit=1)
    if discovered:
        return Path(discovered[0]["path"])
    return cwd


def resolve_roadmap_workspace(
    requested: Path | str | None = None,
    *,
    home: Path | None = None,
) -> Path:
    """Resolve a requested workspace path safely (under *home* or with `.agents/state.db`), or auto-discover."""
    if requested is not None and str(requested).strip():
        cand = Path(requested).expanduser().resolve()
        if state_db_path(cand).is_file():
            return cand
        base_home = (home if home is not None else Path.home()).expanduser().resolve()
        if cand == base_home or base_home in cand.parents:
            return cand
    return _resolve_default_repo_root(home=home)


def build_roadmap_payload(
    repo_root: Path | str | None = None,
    *,
    now: datetime | None = None,
    dot_memory_path: Path | str | None = None,
    mint_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a compact, read-only JSON payload summarizing `.agents/state.db`."""
    discovered = discover_roadmap_workspaces()
    root = (
        Path(repo_root).expanduser().resolve()
        if repo_root is not None
        else _resolve_default_repo_root()
    )
    ref_now = _utc_now(now)
    db_file = state_db_path(root)
    empty_counts = {s: 0 for s in VALID_STATUSES}
    if not db_file.is_file():
        return {
            "ok": True,
            "has_state_db": False,
            "workspace_name": root.name,
            "workspace_path": str(root),
            "workspace_candidates": discovered,
            "generated_at": _iso_utc(ref_now),
            "counts": empty_counts,
            "strategic_counts": dict(empty_counts),
            "audit": {"ok": True, "errors": [], "warnings": [], "issues": []},
            "portfolio_costs": empty_portfolio_costs(mint_bundle=mint_bundle),
            "conv_to_roadmap": {},
            "now": [],
            "pinned_next": [],
            "shipped_48h": [],
            "strategic_items": [],
        }

    items = list_items(root)
    counts = dict(empty_counts)
    for it in items:
        st = str(it.get("status") or "queued")
        counts[st] = counts.get(st, 0) + 1

    now_items = sorted(
        (it for it in items if it.get("status") == "active"),
        key=lambda x: (-_epoch(x.get("last_touched_at") or x.get("updated_at")), _PRI_RANK.get(x.get("priority", "P3"), 9), x["id"]),
    )
    pinned_next = sorted(
        (it for it in items if it.get("status") == "queued"),
        key=lambda x: (0 if x.get("pinned") else 1, _PRI_RANK.get(x.get("priority", "P3"), 9), -_epoch(x.get("last_touched_at") or x.get("updated_at")), x["id"]),
    )
    done_sorted = sorted(
        (it for it in items if it.get("status") == "done"),
        key=lambda x: (-_epoch(x.get("last_touched_at") or x.get("updated_at")), x["id"]),
    )
    shipped_48h: list[dict[str, Any]] = []
    for it in done_sorted:
        with contextlib.suppress(ValueError):
            ts_dt = _parse_iso(str(it.get("last_touched_at") or it.get("updated_at") or ""))
            if ts_dt is not None and (ref_now - ts_dt).total_seconds() <= SHIPPED_WINDOW_HOURS * 3600:
                shipped_48h.append(it)

    strategic_items = [it for it in items if it.get("origin") not in ("auto_commit", "auto_flush")]
    s_counts = dict(empty_counts)
    for it in strategic_items:
        st = str(it.get("status") or "queued")
        s_counts[st] = s_counts.get(st, 0) + 1

    health = audit_state_health(root, now=ref_now)
    cost_data = attribute_roadmap_costs(
        root,
        items=items,
        dot_memory_path=dot_memory_path,
        mint_bundle=mint_bundle,
        use_cache=True,
    )
    item_costs = cost_data["items"]
    portfolio_costs = cost_data["portfolio_costs"]
    default_basis = str(portfolio_costs.get("basis") or "equiv_only")
    rt_billed = float(portfolio_costs.get("runtime_billed_usd_30d") or 0.0)

    def _pack(it: dict[str, Any]) -> dict[str, Any]:
        return _compact_item(
            it,
            item_costs.get(str(it.get("id") or "")),
            default_basis=default_basis,
            runtime_billed_usd_30d=rt_billed,
        )

    strategic_compact = [_pack(it) for it in strategic_items[:200]]
    return {
        "ok": True,
        "has_state_db": True,
        "workspace_name": root.name,
        "workspace_path": str(root),
        "workspace_candidates": discovered,
        "generated_at": _iso_utc(ref_now),
        "counts": counts,
        "strategic_counts": s_counts,
        "audit": {
            "ok": bool(health.get("ok", True)),
            "errors": list(health.get("errors") or []),
            "warnings": list(health.get("warnings") or []),
            "issues": list(health.get("issues") or []),
        },
        "portfolio_costs": portfolio_costs,
        "conv_to_roadmap": cost_data["conv_to_roadmap"],
        "now": [_pack(it) for it in now_items[:20]],
        "pinned_next": [_pack(it) for it in pinned_next[:12]],
        "shipped_48h": [_pack(it) for it in shipped_48h[:20]],
        "strategic_items": strategic_compact,
    }
