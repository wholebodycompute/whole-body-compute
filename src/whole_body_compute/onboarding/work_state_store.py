"""SQLite WAL Work-State Organ, Legacy Markdown Importer & <3ms Hot-Map Renderer."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from whole_body_compute.core.sqlite_db import connect_sqlite

if TYPE_CHECKING:
    from whole_body_compute.onboarding.work_state_momentum import (  # noqa: F401
        AUTO_COOL_HOURS,
        DEFAULT_PINNED_BETS,
        auto_cool_stale_items,
        declutter_work_queue,
        match_items_for_paths,
        park_item,
        record_commit_momentum,
        spark_item,
    )

GENERATED_HEADER = "<!-- WBC-GENERATED-STATE -->"
VALID_KINDS = ("initiative", "pipeline", "task", "launch", "gate")
VALID_STATUSES = ("backlog", "queued", "active", "blocked", "frozen", "done")
VALID_PRIORITIES = ("P0", "P1", "P2", "P3")
_PRI_RANK = {p: i for i, p in enumerate(VALID_PRIORITIES)}
_ST_RANK = {"active": 0, "queued": 1, "blocked": 2, "backlog": 3, "frozen": 4, "done": 5}
_H3_RE = re.compile(r"^###[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_H4_RE = re.compile(r"^####[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_ROW_RE = re.compile(r"^\|[ \t]*`?([A-Za-z0-9._-]+)`?[ \t]*\|[ \t]*(P[0-3])[ \t]*\|([^|]+)\|([^|]+)\|([^|]*)\|")
_RM_H3_RE = re.compile(r"^`?([A-Za-z0-9._-]+)`?\.[ \t]+(.+)$")
_PHASE_RE = re.compile(r"^[ \t]*[-*][ \t]+\[([ xX])\][ \t]+\*\*([^*\n]+)\*\*(?::[ \t]*(.*))?$", re.MULTILINE)
_YAML_FENCE_RE = re.compile(r"```yaml[ \t]+pipeline-state[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_GIT_TAG_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._-]+)\]|closes[ \t]+([A-Za-z0-9][A-Za-z0-9._-]+)", re.IGNORECASE)
_SPEC_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)|`([A-Za-z0-9_./-]+\.(?:py|md|sh|yml|yaml|html|swift)|[A-Za-z0-9_./-]+/)`")
_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS work_items (id TEXT PRIMARY KEY, title TEXT NOT NULL, "
    "kind TEXT NOT NULL CHECK(kind IN ('initiative','pipeline','task','launch','gate')), "
    "status TEXT NOT NULL CHECK(status IN ('backlog','queued','active','blocked','frozen','done')), "
    "priority TEXT NOT NULL CHECK(priority IN ('P0','P1','P2','P3')), parent_id TEXT REFERENCES work_items(id), "
    "depends_on_json TEXT NOT NULL DEFAULT '[]', phases_json TEXT NOT NULL DEFAULT '[]', "
    "spec_path TEXT NOT NULL DEFAULT '', resume_prompt TEXT NOT NULL DEFAULT '', "
    "due_at TEXT, expires_at TEXT, receipt_ref TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL, "
    "last_touched_at TEXT NOT NULL DEFAULT '', paths_json TEXT NOT NULL DEFAULT '[]', "
    "origin TEXT NOT NULL DEFAULT 'manual', pinned INTEGER NOT NULL DEFAULT 0, "
    "feature_keys_json TEXT NOT NULL DEFAULT '[]');"
    "CREATE TABLE IF NOT EXISTS work_events (event_id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "ts TEXT NOT NULL, item_id TEXT NOT NULL, source TEXT NOT NULL, before_json TEXT, after_json TEXT);"
    "CREATE INDEX IF NOT EXISTS idx_work_items_status_pri ON work_items(status, priority);"
    "CREATE INDEX IF NOT EXISTS idx_work_events_item ON work_events(item_id, event_id);"
)
def _utc_now(now: datetime | None = None) -> datetime:
    dt = now or datetime.now(timezone.utc)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
def _iso_utc(now: datetime | None = None) -> str:
    return _utc_now(now).replace(microsecond=0).isoformat().replace("+00:00", "Z")
def _parse_iso(raw: str | None) -> datetime | None:
    return _utc_now(datetime.fromisoformat(raw.strip()[:-1] + "+00:00" if raw.strip().endswith("Z") else raw.strip())) if raw else None
def state_db_path(repo_root: Path | str) -> Path:
    return Path(repo_root).expanduser() / ".agents" / "state.db"
def is_generated_view(path: Path | str) -> bool:
    p = Path(path).expanduser()
    with contextlib.suppress(OSError), p.open("r", encoding="utf-8", errors="ignore") as fh:
        return p.is_file() and GENERATED_HEADER in fh.read(512)
    return False


_MOMENTUM_COLUMNS = (
    ("last_touched_at", "TEXT NOT NULL DEFAULT ''"),
    ("paths_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("origin", "TEXT NOT NULL DEFAULT 'manual'"),
    ("pinned", "INTEGER NOT NULL DEFAULT 0"),
    ("feature_keys_json", "TEXT NOT NULL DEFAULT '[]'"),
)


def _ensure_momentum_columns(conn: sqlite3.Connection) -> None:
    existing = {str(r[1]) for r in conn.execute("PRAGMA table_info(work_items)").fetchall()}
    changed = False
    for col_name, col_def in _MOMENTUM_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE work_items ADD COLUMN {col_name} {col_def}")
            changed = True
    cur = conn.execute("UPDATE work_items SET last_touched_at = updated_at WHERE last_touched_at = ''")
    if changed or cur.rowcount:
        conn.commit()


def _open_db(repo_root: Path | str, *, readonly: bool = False) -> sqlite3.Connection:
    conn = connect_sqlite(state_db_path(repo_root), readonly=readonly, row_factory=sqlite3.Row, foreign_keys=True)
    if not readonly:
        conn.executescript(_SCHEMA_SQL)
        _ensure_momentum_columns(conn)
    return conn


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for src_k, dst_k in (
        ("depends_on_json", "depends_on"),
        ("phases_json", "phases"),
        ("paths_json", "paths"),
        ("feature_keys_json", "feature_keys"),
    ):
        d[dst_k] = []
        raw_val = d.pop(src_k, "[]")
        with contextlib.suppress(json.JSONDecodeError, TypeError):
            parsed = json.loads(raw_val or "[]")
            if isinstance(parsed, list):
                if dst_k == "paths":
                    d[dst_k] = [str(x) for x in parsed]
                elif dst_k == "feature_keys":
                    d[dst_k] = [str(x).strip() for x in parsed if str(x).strip()]
                else:
                    d[dst_k] = parsed
    d["last_touched_at"] = str(d.get("last_touched_at") or d.get("updated_at") or "")
    d["origin"] = str(d.get("origin") or "manual")
    d["pinned"] = bool(d.get("pinned", 0))
    return d


def _map_status(raw: str) -> str:
    u = raw.strip().lower()
    for keys, val in ((("complete", "shipped", "done"), "done"), (("frozen",), "frozen"), (("backlog",), "backlog"), (("block", "data-gated", "gated"), "blocked"), (("active", "in progress", "~85%", "live"), "active")):
        if any(k in u for k in keys):
            return val
    return "queued"


def _extract_spec(raw: str, root: Path) -> str:
    m = _SPEC_RE.search(raw)
    c = ((m.group(1) or m.group(2) or "").strip()) if m else ""
    if c.startswith("./"):
        return f".agents/{c[2:]}"
    return c[3:] if c.startswith("../") else (f".agents/{c}" if (c and not (root / c).exists() and (root / ".agents" / c).exists()) else c)


def _parse_legacy_markdown(root: Path, now_iso: str) -> list[dict[str, Any]]:
    ad, items = root / ".agents", {}
    rm_p, ap_p, lr_p = ad / "ROADMAP.md", ad / "ACTIVE_PIPELINES.md", ad / "LAUNCH_ROADMAP.md"
    def _base(iid: str, title: str, **kw: Any) -> dict[str, Any]:
        return {"id": iid, "title": title, "kind": "initiative", "status": "queued", "priority": "P1", "parent_id": None, "depends_on": [], "phases": [], "paths": [], "feature_keys": [], "spec_path": "", "resume_prompt": "", "due_at": None, "expires_at": None, "receipt_ref": "", "updated_at": now_iso, "last_touched_at": now_iso, "origin": "migration", "pinned": False, **kw}
    if rm_p.is_file() and not is_generated_view(rm_p):
        rm_t = rm_p.read_text(encoding="utf-8", errors="ignore")
        for line in rm_t.splitlines():
            m = _ROW_RE.match(line.strip())
            if m:
                rid, pri, title, st_s, sp_s = (g.strip() for g in m.groups())
                items[rid] = _base(rid, title, priority=pri, status=_map_status(st_s), spec_path=_extract_spec(sp_s, root))
        for hm in _H3_RE.finditer(rm_t):
            h3m = _RM_H3_RE.match(hm.group(1).strip())
            if h3m and h3m.group(1) not in items:
                items[h3m.group(1)] = _base(h3m.group(1), h3m.group(2).strip(), priority="P0")
    if ap_p.is_file() and not is_generated_view(ap_p):
        ap_t, next_p, queued_p, rm_fks = ap_p.read_text(encoding="utf-8", errors="ignore"), "", "", []
        ym = _YAML_FENCE_RE.search(ap_t)
        if ym:
            yb = ym.group(1)
            np_m, qp_m = re.search(r'^next_resume_prompt:\s*"([^"]*)"', yb, re.MULTILINE), re.search(r'^queued_resume_prompt:\s*"([^"]*)"', yb, re.MULTILINE)
            next_p, queued_p = (np_m.group(1) if np_m else ""), (qp_m.group(1) if qp_m else "")
            rfm = re.search(r"^roadmap_ids:\s*\[([^\]]*)\]", yb, re.MULTILINE)
            rm_fks = [t.strip().strip("\"'") for t in rfm.group(1).split(",") if t.strip()] if rfm else []
            em = re.search(r"resets_5h_at\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?Z)", yb)
            if em:
                items["subscription-quota-phase2c"] = _base("subscription-quota-phase2c", "Probe Antigravity Quota vs EOD Baseline (Phase 2C)", kind="task", priority="P2", spec_path=".agents/SUBSCRIPTION_QUOTA_PLAN.md", resume_prompt=next_p, expires_at=em.group(1))
        ms = list(_H3_RE.finditer(ap_t))
        for i, m in enumerate(ms):
            blk, head = ap_t[m.start() : (ms[i + 1].start() if i + 1 < len(ms) else len(ap_t))], re.sub(r"\([^)]*\)", "", m.group(1)).strip()
            stm = re.search(r"^-[ \t]+\*\*Current Status\*\*[ \t]*:[ \t]*`?([^\n`]+)`?", blk, re.MULTILINE)
            st, refm = _map_status(stm.group(1) if stm else m.group(1)), re.search(r"\b(main@[0-9a-f]{7,12}|v\d+\.\d+\.\d+)\b", blk)
            phases = [{"title": f"{p.group(2).strip()}: {p.group(3).strip()}" if p.group(3) else p.group(2).strip(), "done": p.group(1).lower() == "x"} for p in _PHASE_RE.finditer(blk)]
            slug = re.sub(r"[^a-z0-9]+", "-", head.lower()).strip("-")[:48] or "pipeline"
            mid = next((k for k in items if k in slug or slug in k or k in blk.lower()), None) or (rm_fks[i] if i < len(rm_fks) and rm_fks[i] in items else None)
            tid, prompt = (mid or slug), (next_p if (i == 0 and st in ("active", "queued")) else (queued_p if st == "queued" else ""))
            if tid in items:
                items[tid].update({"kind": "pipeline", "phases": phases or items[tid]["phases"], "spec_path": _extract_spec(blk, root) or items[tid]["spec_path"], "resume_prompt": prompt or items[tid]["resume_prompt"], **({"receipt_ref": refm.group(1)} if refm else {})})
            else:
                items[tid] = _base(tid, head, kind="pipeline", status=st, phases=phases, spec_path=_extract_spec(blk, root), resume_prompt=prompt, receipt_ref=refm.group(1) if refm else "")
    if lr_p.is_file():
        lr_t = lr_p.read_text(encoding="utf-8", errors="ignore")
        h4s = list(_H4_RE.finditer(lr_t))
        for i, m in enumerate(h4s):
            card = lr_t[m.start() : (h4s[i + 1].start() if i + 1 < len(h4s) else len(lr_t))]
            dm, im = re.search(r"^- \*\*Decision:\*\*[ \t]*(.+)$", card, re.MULTILINE), re.search(r"\*\*ID:\*\*[ \t]*`?([A-Za-z0-9._-]+)`?", card)
            if (dm and im) and "[x]" in dm.group(1).lower() and im.group(1) not in items:
                items[im.group(1)] = _base(im.group(1), re.sub(r"^\[[^\]]+\][ \t]*", "", m.group(1)).strip(), kind="launch", status="done" if "shipped" in dm.group(1).lower() else "queued", priority="P1" if "48h strike" in m.group(1).lower() else "P2", spec_path=".agents/LAUNCH_ROADMAP.md")
    return list(items.values())


def _write_item_tx(conn: sqlite3.Connection, data: dict[str, Any], *, source: str, now_iso: str) -> dict[str, Any]:
    iid = str(data["id"]).strip()
    kind, status, pri = str(data.get("kind") or "task"), str(data.get("status") or "queued"), str(data.get("priority") or "P1")
    if not iid or kind not in VALID_KINDS or status not in VALID_STATUSES or pri not in VALID_PRIORITIES:
        raise ValueError(f"Invalid work_item '{iid}': kind={kind} status={status} priority={pri}")
    prev = conn.execute("SELECT * FROM work_items WHERE id = ?", (iid,)).fetchone()
    before = _row_to_dict(prev) if prev is not None else None
    title = str(data.get("title") or (before["title"] if before else "")).strip()
    if not title:
        raise ValueError(f"work_item '{iid}' requires non-empty title")
    b = before or {}
    raw_paths = data.get("paths") if "paths" in data and data.get("paths") is not None else b.get("paths", [])
    paths_list = list(dict.fromkeys(str(p).strip() for p in raw_paths if str(p).strip()))
    raw_fkeys = data.get("feature_keys") if "feature_keys" in data and data.get("feature_keys") is not None else data.get("feature_keys_json", b.get("feature_keys", []))
    if isinstance(raw_fkeys, str):
        with contextlib.suppress(json.JSONDecodeError, TypeError):
            parsed_fkeys = json.loads(raw_fkeys)
            raw_fkeys = parsed_fkeys if isinstance(parsed_fkeys, list) else [raw_fkeys]
    feature_keys_list = list(dict.fromkeys(str(k).strip() for k in (raw_fkeys or []) if str(k).strip()))
    default_origin = "migration" if source == "migration" else ("plan_register" if source == "plan_register" else "manual")
    origin_val = str(data.get("origin") or b.get("origin") or default_origin).strip() or "manual"
    pinned_int = 1 if bool(data.get("pinned", b.get("pinned", False))) else 0
    explicit_touch = str(data.get("last_touched_at") or "").strip()
    if explicit_touch:
        last_touched = explicit_touch
    elif source in ("auto_cool", "hygiene"):
        last_touched = str(b.get("last_touched_at") or b.get("updated_at") or now_iso)
    else:
        last_touched = now_iso
    vals = (
        iid, title, kind, status, pri, data.get("parent_id", b.get("parent_id")) or None,
        json.dumps(list(data.get("depends_on", b.get("depends_on", [])))), json.dumps(list(data.get("phases", b.get("phases", [])))),
        str(data.get("spec_path", b.get("spec_path", "")) or ""), str(data.get("resume_prompt", b.get("resume_prompt", "")) or ""),
        data.get("due_at", b.get("due_at")) or None, data.get("expires_at", b.get("expires_at")) or None,
        str(data.get("receipt_ref", b.get("receipt_ref", "")) or ""), now_iso,
        last_touched, json.dumps(paths_list), origin_val, pinned_int, json.dumps(feature_keys_list),
    )
    conn.execute(
        "INSERT INTO work_items (id,title,kind,status,priority,parent_id,depends_on_json,phases_json,spec_path,resume_prompt,due_at,expires_at,receipt_ref,updated_at,last_touched_at,paths_json,origin,pinned,feature_keys_json) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title, kind=excluded.kind, status=excluded.status,"
        "priority=excluded.priority, parent_id=excluded.parent_id, depends_on_json=excluded.depends_on_json, phases_json=excluded.phases_json,"
        "spec_path=excluded.spec_path, resume_prompt=excluded.resume_prompt, due_at=excluded.due_at, expires_at=excluded.expires_at, receipt_ref=excluded.receipt_ref, updated_at=excluded.updated_at,"
        "last_touched_at=excluded.last_touched_at, paths_json=excluded.paths_json, origin=excluded.origin, pinned=excluded.pinned, feature_keys_json=excluded.feature_keys_json",
        vals,
    )
    after = _row_to_dict(conn.execute("SELECT * FROM work_items WHERE id = ?", (iid,)).fetchone())
    conn.execute("INSERT INTO work_events (ts,item_id,source,before_json,after_json) VALUES (?,?,?,?,?)", (now_iso, iid, source, json.dumps(before) if before else None, json.dumps(after)))
    return after


def get_item(repo_root: Path | str, item_id: str) -> dict[str, Any] | None:
    if not state_db_path(repo_root).is_file():
        return None
    with _open_db(repo_root, readonly=True) as conn:
        row = conn.execute("SELECT * FROM work_items WHERE id = ?", (item_id,)).fetchone()
        return _row_to_dict(row) if row is not None else None


def list_items(repo_root: Path | str, *, status: str | None = None, kind: str | None = None, priority: str | None = None) -> list[dict[str, Any]]:
    if not state_db_path(repo_root).is_file():
        return []
    clauses = [f"{c} = ?" for c, v in (("status", status), ("kind", kind), ("priority", priority)) if v is not None]
    params = [v for v in (status, kind, priority) if v is not None]
    with _open_db(repo_root, readonly=True) as conn:
        items = [_row_to_dict(r) for r in conn.execute(f"SELECT * FROM work_items{(' WHERE ' + ' AND '.join(clauses)) if clauses else ''}", params).fetchall()]
    return sorted(items, key=lambda x: (_PRI_RANK.get(x["priority"], 9), _ST_RANK.get(x["status"], 9), x["id"]))


def upsert_item(repo_root: Path | str, item: dict[str, Any] | None = None, *, source: str = "plan_cli", now: datetime | None = None, **fields: Any) -> dict[str, Any]:
    with _open_db(repo_root) as conn:
        res = _write_item_tx(conn, {**(item or {}), **fields}, source=source, now_iso=_iso_utc(now))
        conn.commit()
        return res


def set_item_features(
    repo_root: Path | str,
    item_id: str,
    feature_keys: Iterable[str],
    *,
    source: str = "plan_cli",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Pin feature stream keys onto an existing work_item while preserving momentum timestamps."""
    with _open_db(repo_root) as conn:
        row = conn.execute("SELECT * FROM work_items WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown work_item '{item_id}'")
        it = _row_to_dict(row)
        ts_keep = str(it.get("last_touched_at") or it.get("updated_at") or _iso_utc(now))
        cleaned = list(dict.fromkeys(str(k).strip() for k in feature_keys if str(k).strip()))
        res = _write_item_tx(
            conn,
            {**it, "feature_keys": cleaned, "last_touched_at": ts_keep},
            source=source,
            now_iso=_iso_utc(now),
        )
        conn.commit()
        return res


def get_next_items(
    repo_root: Path | str,
    limit: int = 5,
    *,
    mode: str = "momentum",
    touched_paths: Iterable[str | Path] | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    from whole_body_compute.onboarding.work_state_momentum import get_next_items as _impl  # noqa: I001

    return _impl(repo_root, limit=limit, mode=mode, touched_paths=touched_paths, now=now)


def get_capsule_goals(
    repo_root: Path | str,
    limit: int = 5,
    *,
    touched_paths: Iterable[str | Path] | None = None,
    last_focus: str | None = None,
    synthesize_if_unmatched: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    from whole_body_compute.onboarding.work_state_momentum import get_capsule_goals as _impl  # noqa: I001

    return _impl(
        repo_root,
        limit=limit,
        touched_paths=touched_paths,
        last_focus=last_focus,
        synthesize_if_unmatched=synthesize_if_unmatched,
        now=now,
    )


def _mutate_item_phase(repo_root: Path | str, item_id: str, phase: int | str | None, *, complete_all: bool, receipt_ref: str, source: str, now: datetime | None) -> dict[str, Any]:
    with _open_db(repo_root) as conn:
        row = conn.execute("SELECT * FROM work_items WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown work_item '{item_id}'")
        it = _row_to_dict(row)
        phases = [dict(p) for p in it["phases"]]
        if complete_all and phase is None:
            it["status"], it["phases"] = "done", [{**p, "done": True} for p in phases]
        else:
            idx = None
            if phases:
                if phase is None:
                    idx = next((i for i, p in enumerate(phases) if not p.get("done")), None)
                elif isinstance(phase, int) or (isinstance(phase, str) and phase.isdigit()):
                    idx = int(phase) - 1
                    if not (0 <= idx < len(phases)):
                        raise ValueError(f"Phase index {phase} out of range (1..{len(phases)})")
                else:
                    idx = next((i for i, p in enumerate(phases) if str(phase).strip().lower() in str(p.get("title", "")).lower()), None)
                    if idx is None:
                        raise ValueError(f"Phase '{phase}' not found")
            if idx is not None:
                phases[idx]["done"] = True
                it["phases"], it["status"] = phases, ("done" if all(p.get("done") for p in phases) else (it["status"] if complete_all else "active"))
            elif not complete_all:
                it["status"] = "active" if it["status"] in ("backlog", "queued") else "done"
        if receipt_ref:
            it["receipt_ref"] = receipt_ref
        it.pop("last_touched_at", None)
        res = _write_item_tx(conn, it, source=source, now_iso=_iso_utc(now))
        conn.commit()
        return res


def mark_done(repo_root: Path | str, item_id: str, phase: int | str | None = None, receipt_ref: str = "", *, source: str = "plan_cli", now: datetime | None = None) -> dict[str, Any]:
    return _mutate_item_phase(repo_root, item_id, phase, complete_all=True, receipt_ref=receipt_ref, source=source, now=now)
def advance_phase(repo_root: Path | str, item_id: str, phase: int | str | None = None, *, source: str = "plan_cli", now: datetime | None = None) -> dict[str, Any]:
    return _mutate_item_phase(repo_root, item_id, phase, complete_all=False, receipt_ref="", source=source, now=now)


def audit_state_health(repo_root: Path | str, *, now: datetime | None = None) -> dict[str, Any]:
    root, ref_now, errors, warnings, counts = Path(repo_root).expanduser(), _utc_now(now), [], [], {s: 0 for s in VALID_STATUSES}
    if not state_db_path(root).is_file():
        return {"ok": True, "total": 0, "counts": counts, "errors": [], "warnings": [], "issues": []}
    with _open_db(root, readonly=True) as conn:
        for r in conn.execute("PRAGMA foreign_key_check").fetchall():
            errors.append({"code": "fk_violation", "id": str(r[1]), "msg": f"FK violation in {r[0]}"})
        items = [_row_to_dict(r) for r in conn.execute("SELECT * FROM work_items").fetchall()]
    by_id = {it["id"]: it for it in items}
    for it in items:
        iid, st, sp = it["id"], it["status"], it["spec_path"]
        counts[st] = counts.get(st, 0) + 1
        if it["parent_id"] == iid:
            errors.append({"code": "self_parent", "id": iid, "msg": "Item cannot be its own parent"})
        for dep in it["depends_on"]:
            if dep == iid or dep not in by_id:
                errors.append({"code": "self_dependency" if dep == iid else "dangling_dependency", "id": iid, "msg": f"Invalid dependency '{dep}'"})
        if sp and not sp.startswith(("http://", "https://")) and st not in ("done", "frozen"):
            p = Path(sp).expanduser()
            if not (p.exists() if p.is_absolute() else ((root / sp).exists() or (root / ".agents" / sp).exists())):
                warnings.append({"code": "missing_spec", "id": iid, "msg": f"Missing spec_path '{sp}'"})
        for field, code, bucket in (("expires_at", "expired", errors), ("due_at", "past_due", warnings)):
            if not it[field] or st in ("done", "frozen"):
                continue
            try:
                ts = _parse_iso(it[field])
            except ValueError:
                errors.append({"code": "invalid_timestamp", "id": iid, "msg": f"Invalid {field} '{it[field]}'"})
                continue
            if ts and ts < ref_now:
                bucket.append({"code": code, "id": iid, "msg": f"{field} '{it[field]}' is in the past"})
    return {"ok": not errors, "total": len(items), "counts": counts, "errors": errors, "warnings": warnings, "issues": [f"[{x['code']}] {x['id']}: {x['msg']}" for x in (*errors, *warnings)]}


def reconcile_from_git_and_clock(repo_root: Path | str, *, now: datetime | None = None) -> dict[str, Any]:
    root = Path(repo_root).expanduser()
    if not state_db_path(root).is_file():
        return {"ok": True, "changed": False, "expired_ids": [], "git_stamped_ids": [], "cooled_ids": []}
    ref_now, now_iso, expired_ids, git_stamped_ids, git_hits = _utc_now(now), _iso_utc(now), [], [], {}
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(["git", "log", "-n", "15", "--oneline"], cwd=str(root), capture_output=True, text=True, timeout=2, check=False)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                parts = line.strip().split(" ", 1)
                if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{7,12}", parts[0]):
                    for m in _GIT_TAG_RE.finditer(parts[1]):
                        iid = (m.group(1) or m.group(2) or "").strip()
                        if iid and iid not in git_hits:
                            git_hits[iid] = (f"main@{parts[0]}", bool(m.group(2)))
    with _open_db(root) as conn:
        for it in [_row_to_dict(r) for r in conn.execute("SELECT * FROM work_items").fetchall()]:
            iid = it["id"]
            if it["status"] in ("active", "queued") and it["expires_at"]:
                with contextlib.suppress(ValueError):
                    if (exp_dt := _parse_iso(it["expires_at"])) is not None and exp_dt < ref_now:
                        it = _write_item_tx(conn, {**it, "status": "backlog"}, source="hygiene", now_iso=now_iso)
                        expired_ids.append(iid)
            if iid in git_hits and (not it["receipt_ref"] or (git_hits[iid][1] and it["status"] != "done")):
                ref_s, is_close = git_hits[iid]
                _write_item_tx(conn, {**it, "receipt_ref": it["receipt_ref"] or ref_s, "last_touched_at": now_iso, **({"status": "done"} if is_close else {})}, source="git_commit", now_iso=now_iso)
                git_stamped_ids.append(iid)
        conn.commit()
    from whole_body_compute.onboarding.work_state_momentum import auto_cool_stale_items

    cool_res = auto_cool_stale_items(root, now=ref_now)
    cooled_ids = list(cool_res.get("cooled_ids", []))
    return {"ok": True, "changed": bool(expired_ids or git_stamped_ids or cooled_ids), "expired_ids": expired_ids, "git_stamped_ids": git_stamped_ids, "cooled_ids": cooled_ids}
def _yaml_quote(text: str) -> str:
    return '"' + str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").strip() + '"'


def _sync_dot_memory_card(items: list[dict[str, Any]], counts: dict[str, int]) -> None:
    if os.environ.get("PYTEST_CURRENT_TEST") and not (os.environ.get("WBC_DOT_MEMORY_PATH") or os.environ.get("VOICEFI_DOT_MEMORY_DB")):
        return
    with contextlib.suppress(ImportError, AttributeError, OSError, sqlite3.Error, ValueError, TypeError):
        import whole_body_compute.local.dot_memory as dm
        if getattr(dm, "__wbc_pro_stub__", False):
            return
        store, top = dm.get_dot_store(), next((it for it in items if it["status"] in ("active", "queued")), None)
        head = f"WorkState: {counts['active']} active, {counts['queued']} queued, {counts['blocked']} blocked, {counts['done']} done."
        card = (f"{head} Next: [{top['priority']}] {top['id']} - {top['title']}" if top else f"{head} Queue clear.")[:390]
        with store._connect() as conn:
            row = conn.execute("SELECT id, fact FROM memories WHERE category = 'work_state' ORDER BY id DESC LIMIT 1").fetchone()
            if row and str(row[1]) == card:
                return
            if row:
                conn.execute("UPDATE memories SET fact = ?, created_at = strftime('%s','now') WHERE id = ?", (card, int(row[0])))
                conn.commit()
                return
        store.add_memory(fact=card, category="work_state", tags="work_state,hot_map", compute_embedding=False)


def _strip_md_inline(text: str) -> str:
    clean = str(text or "").replace("`", "")
    clean = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", clean)
    return " ".join(clean.split())


def _truncate_word_boundary(text: str, limit: int) -> str:
    clean = _strip_md_inline(text)
    if len(clean) <= limit:
        return clean
    if limit <= 1:
        return clean[:limit]
    head = clean[: limit - 1]
    cut = head.rfind(" ")
    if cut >= max(12, limit // 2):
        head = head[:cut]
    return head.rstrip(" ,;:.-/(") + "…"


def _touch_epoch(item: dict[str, Any]) -> float:
    raw = str(item.get("last_touched_at") or item.get("updated_at") or "")
    with contextlib.suppress(ValueError):
        dt = _parse_iso(raw)
        if dt is not None:
            return dt.timestamp()
    return 0.0


def render_generated_views(repo_root: Path | str, *, now: datetime | None = None) -> list[str]:
    from whole_body_compute.onboarding.registry_sync import _atomic_write_text
    from whole_body_compute.onboarding.work_state_momentum import SHIPPED_WINDOW_HOURS

    root, ref_now, items = Path(repo_root).expanduser(), _utc_now(now), list_items(repo_root)
    ad, counts = root / ".agents", {s: 0 for s in VALID_STATUSES}
    for it in items:
        counts[it["status"]] = counts.get(it["status"], 0) + 1
    nxt = get_next_items(root, limit=5, mode="momentum", now=ref_now)
    done_sorted = sorted((it for it in items if it["status"] == "done"), key=lambda x: (-_touch_epoch(x), x["id"]))
    now_items = sorted((it for it in items if it["status"] == "active"), key=lambda x: (-_touch_epoch(x), _PRI_RANK.get(x["priority"], 9), x["id"]))[:5]
    pinned_next = sorted((it for it in items if it["status"] == "queued"), key=lambda x: (0 if x.get("pinned") else 1, _PRI_RANK.get(x["priority"], 9), -_touch_epoch(x), x["id"]))[:4]
    shipped_48h: list[dict[str, Any]] = []
    for it in done_sorted:
        with contextlib.suppress(ValueError):
            ts_dt = _parse_iso(str(it.get("last_touched_at") or it.get("updated_at") or ""))
            if ts_dt is not None and (ref_now - ts_dt).total_seconds() <= SHIPPED_WINDOW_HOURS * 3600:
                shipped_48h.append(it)
    shipped_48h = shipped_48h[:5]

    done_ph = sum(1 for it in items for p in it["phases"] if p.get("done"))
    last_done = f"{done_sorted[0]['id']} ({done_sorted[0]['receipt_ref'] or 'done'})" if done_sorted else "None"
    banner = f"{counts['active']} active · {counts['queued']} queued · {counts['blocked']} blocked · {counts['done']} done"
    top_s = f"[{nxt[0]['priority']}] {nxt[0]['id']}: {nxt[0]['title']}" if nxt else "Queue clear"
    p1 = next((it["resume_prompt"] for it in nxt if it.get("resume_prompt")), top_s)
    p2 = next((it["resume_prompt"] for it in nxt[1:] if it.get("resume_prompt")), "")
    ap_lines = [
        GENERATED_HEADER, "# Active Workspace Pipelines (Generated)", "", "```yaml pipeline-state",
        f"current_status_banner: {_yaml_quote(banner)}", f"last_completed_milestone: {_yaml_quote(last_done)}",
        f"completed_milestones_count: {done_ph + len(done_sorted)}", f"up_next_summary: {_yaml_quote(top_s)}", "active_next_items:",
        *([f"- {_yaml_quote('[' + it['priority'] + '] ' + it['id'] + ': ' + it['title'])}" for it in nxt[:5]] if nxt else ['- "Queue clear"']),
        f"next_resume_prompt: {_yaml_quote(p1)}", f"queued_resume_prompt: {_yaml_quote(p2)}",
        f"roadmap_ids: {json.dumps([it['id'] for it in nxt[:5]])}", f"launch_ids: {json.dumps([it['id'] for it in nxt if it['kind'] == 'launch'][:5])}",
        "```", "", "## Now",
        *([f"- **`{it['id']}`** ({it['priority']}, `{it['status']}`): {_truncate_word_boundary(it['title'], 68)}" for it in now_items] if now_items else ["- _None active — run `body plan spark \"<task>\"`._"]),
        *([f"> … +{counts['active'] - len(now_items)} more active in `.agents/state.db` (`body plan next`)."] if counts["active"] > len(now_items) else []),
        "## Pinned Next",
        *([f"- **`{it['id']}`** ({it['priority']}{', pinned' if it.get('pinned') else ''}): {_truncate_word_boundary(it['title'], 66)}" for it in pinned_next] if pinned_next else ["- _None queued._"]),
        "## [OK] Shipped (48h)",
        *([f"- `{it['id']}` ({it['receipt_ref'] or 'done'}): {_truncate_word_boundary(it['title'], 64)}" for it in shipped_48h] if shipped_48h else ["- _No shipments in last 48h._"]),
        "> Read-only Momentum View from `.agents/state.db`. Mutate via `body plan spark/park/set/done`.",
    ]

    strategic_items = [it for it in items if it.get("origin") not in ("auto_commit", "auto_flush")]
    s_counts = {s: 0 for s in VALID_STATUSES}
    for it in strategic_items:
        s_counts[it["status"]] = s_counts.get(it["status"], 0) + 1
    rm_lines = [
        GENERATED_HEADER, "# Whole Body Compute Product Roadmap (Generated)", "",
        f"> **Totals ({_iso_utc(ref_now)[:10]}):** active={s_counts['active']} · queued={s_counts['queued']} · blocked={s_counts['blocked']} · backlog={s_counts['backlog']} · frozen={s_counts['frozen']} · done={s_counts['done']}",
        "", "## Status Index", "", "| ID | Pri | Status | Kind | Title | Spec / Receipt |", "| --- | --- | --- | --- | --- | --- |",
        *(
            f"| `{it['id']}` | {it['priority']} | {it['status']} | {it['kind']} | "
            f"{_truncate_word_boundary(it['title'], 88).replace('|', '/')} | "
            f"{f'`{ref}`' if (ref := (it['receipt_ref'] or it['spec_path'] or '').strip()) else '-'} |"
            for it in strategic_items[:48]
        ),
        *([f"> … +{len(strategic_items) - 48} additional items in `.agents/state.db` (`body plan next`)."] if len(strategic_items) > 48 else []),
    ]
    written: list[str] = []
    for p, txt in ((ad / "ACTIVE_PIPELINES.md", "\n".join(ap_lines[:50]) + "\n"), (ad / "ROADMAP.md", "\n".join(rm_lines[:60]) + "\n")):
        if (p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else None) != txt:
            _atomic_write_text(p, txt)
            written.append(str(p))
    _sync_dot_memory_card(items, counts)
    return written


def ensure_bootstrapped(repo_root: Path | str, *, now: datetime | None = None) -> dict[str, Any]:
    root, db_p = Path(repo_root).expanduser(), state_db_path(repo_root)
    ad = root / ".agents"
    rm_p, ap_p, lr_p = ad / "ROADMAP.md", ad / "ACTIVE_PIPELINES.md", ad / "LAUNCH_ROADMAP.md"
    if db_p.is_file() or not any(p.is_file() and not is_generated_view(p) for p in (rm_p, ap_p)):
        existed = db_p.is_file()
        with _open_db(root):
            pass
        return {"bootstrapped": not existed, "db_path": str(db_p), "imported": 0, "archive_dir": ""}
    ref_now, now_iso = _utc_now(now), _iso_utc(now)
    arch_dir = ad / "archive" / f"legacy_markdown_{ref_now.strftime('%Y%m%d')}"
    arch_dir.mkdir(parents=True, exist_ok=True)
    for src in (rm_p, ap_p, lr_p):
        if src.is_file() and not is_generated_view(src) and not (arch_dir / src.name).exists():
            shutil.copy2(src, arch_dir / src.name)
    parsed = _parse_legacy_markdown(root, now_iso)
    with _open_db(root) as conn:
        for it in parsed:
            _write_item_tx(conn, it, source="migration", now_iso=now_iso)
        conn.commit()
    reconcile_from_git_and_clock(root, now=ref_now)
    render_generated_views(root, now=ref_now)
    return {"bootstrapped": True, "db_path": str(db_p), "imported": len(parsed), "archive_dir": str(arch_dir)}


_MOMENTUM_REEXPORTS = {
    "AUTO_COOL_HOURS",
    "DEFAULT_PINNED_BETS",
    "auto_cool_stale_items",
    "declutter_work_queue",
    "match_items_for_paths",
    "park_item",
    "record_commit_momentum",
    "spark_item",
}


def __getattr__(name: str) -> Any:
    if name in _MOMENTUM_REEXPORTS:
        from whole_body_compute.onboarding import work_state_momentum

        return getattr(work_state_momentum, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
