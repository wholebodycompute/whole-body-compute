"""Momentum-first work-state engine: path clustering, 72h auto-cooling, commit receipts & flush continuity."""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from whole_body_compute.onboarding.work_state_store import (
    _GIT_TAG_RE,
    _PRI_RANK,
    _ST_RANK,
    _iso_utc,
    _open_db,
    _parse_iso,
    _row_to_dict,
    _utc_now,
    _write_item_tx,
    get_item,
    list_items,
    render_generated_views,
    state_db_path,
    upsert_item,
)

AUTO_COOL_HOURS = 72
SHIPPED_WINDOW_HOURS = 48
DEFAULT_PINNED_BETS = ("p0-activation", "cross-platform-core")

_IGNORED_GENERATED_FILES = {".agents/ACTIVE_PIPELINES.md", ".agents/ROADMAP.md"}
_EXCLUDED_SANDBOX_PREFIXES = ("benchmarks/", "scratch/", "tmp/", ".agents/archive/")
_MD_BACKTICK_PATH_RE = re.compile(r"`([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+/?)`")
_FEAT_FIX_RE = re.compile(r"^(feat|fix)(?:\([^)]+\))?!?:\s+(.+)", re.IGNORECASE)
_CHORE_PREFIX_RE = re.compile(r"^(chore|test|docs|ci|bench)(?:\([^)]+\))?!?:", re.IGNORECASE)
_WIP_RE = re.compile(r"\bwip\b", re.IGNORECASE)
_GENERIC_FOCUS = {"", "autonomous workspace task", "continuous execution"}
_META_FOCUS_RE = re.compile(
    r"^\s*(?:flushing\s+context|flush\s+context|handing\s+off|context\s+handoff|creating\s+(?:a\s+)?(?:state\s+)?capsule|starting\s+(?:a\s+)?new\s+(?:thread|conversation)|spawning\s+(?:a\s+)?new\s+(?:thread|conversation))\b",
    re.IGNORECASE,
)


def _is_generic_focus(raw: str) -> bool:
    clean = str(raw or "").strip()
    return clean.lower() in _GENERIC_FOCUS or bool(_META_FOCUS_RE.match(clean))


def _epoch(raw: str | None) -> float:
    if not raw:
        return 0.0
    with contextlib.suppress(ValueError):
        dt = _parse_iso(raw)
        if dt is not None:
            return dt.timestamp()
    return 0.0


def _is_ignored_generated(norm_path: str) -> bool:
    return (
        norm_path in _IGNORED_GENERATED_FILES
        or norm_path == ".agents/state.db"
        or norm_path.startswith(".agents/state.db-")
    )


def _to_repo_rel(root: Path, raw: str | Path, *, keep_trailing_slash: bool = False) -> str | None:
    s = str(raw or "").strip().replace("\\", "/")
    if not s or s.startswith(("http://", "https://")):
        return None
    had_slash = keep_trailing_slash and s.endswith("/")
    p = Path(s).expanduser() if s.startswith(("~/", "~\\")) or s == "~" else Path(s)
    if p.is_absolute():
        rel: Path | None = None
        for base, target in ((root, p), (root.resolve(), p.resolve())):
            with contextlib.suppress(ValueError):
                rel = target.relative_to(base)
                break
        if rel is None:
            return None
        s = rel.as_posix()
    while s.startswith("./"):
        s = s[2:]
    if not s or s == ".":
        return None
    s = s.rstrip("/")
    if not s or "/.gemini/" in f"/{s}/" or "/antigravity/brain/" in f"/{s}/" or re.match(r"^brain/[0-9a-f]{8}-", s):
        return None
    if _is_ignored_generated(s):
        return None
    return f"{s}/" if had_slash else s


def normalize_repo_paths(repo_root: Path | str, paths: Iterable[str | Path] | None) -> list[str]:
    """Normalize touched/committed paths to repo-relative POSIX strings, ignoring generated state files."""
    if not paths:
        return []
    root = Path(repo_root).expanduser()
    out: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        rel = _to_repo_rel(root, raw, keep_trailing_slash=False)
        if rel and rel not in seen:
            seen.add(rel)
            out.append(rel)
    return out


def _extract_item_patterns(root: Path, item: dict[str, Any]) -> list[tuple[str, bool]]:
    """Return [(pattern, from_markdown), ...] for an item, preserving order."""
    patterns: list[tuple[str, bool]] = []
    seen: set[str] = set()

    def _add(raw_pat: str, from_md: bool) -> None:
        pat = _to_repo_rel(root, raw_pat, keep_trailing_slash=True)
        if pat and pat not in seen:
            seen.add(pat)
            patterns.append((pat, from_md))

    for p in item.get("paths") or []:
        _add(str(p), False)

    sp = str(item.get("spec_path") or "").strip()
    if sp:
        _add(sp, False)
        sp_rel = _to_repo_rel(root, sp, keep_trailing_slash=False)
        if sp_rel and sp_rel.endswith(".md"):
            md_file = root / sp_rel
            with contextlib.suppress(OSError):
                if md_file.is_file() and md_file.stat().st_size <= 65536:
                    txt = md_file.read_text(encoding="utf-8", errors="ignore")
                    for m in _MD_BACKTICK_PATH_RE.finditer(txt):
                        cand = m.group(1)
                        if re.fullmatch(r"\d+(?:/\d+)+", cand):
                            continue
                        clean = cand.rstrip("/")
                        last_seg = clean.rsplit("/", 1)[-1]
                        if cand.endswith("/") or "." in last_seg or (root / clean).exists():
                            _add(cand, True)
    return patterns


def extract_item_paths(repo_root: Path | str, item: dict[str, Any]) -> list[str]:
    """Gather normalized path patterns from an item's paths, spec_path, and linked plan markdown."""
    return [pat for pat, _ in _extract_item_patterns(Path(repo_root).expanduser(), item)]


def score_items_for_paths(
    repo_root: Path | str,
    paths: Iterable[str | Path] | None,
    *,
    include_statuses: tuple[str, ...] = ("active", "queued"),
    items: list[dict[str, Any]] | None = None,
) -> list[tuple[dict[str, Any], int]]:
    """Score candidate work items against touched paths in <5ms."""
    root = Path(repo_root).expanduser()
    norm_paths = normalize_repo_paths(root, paths)
    if not norm_paths:
        return []
    candidates = items if items is not None else list_items(root)
    allowed = set(include_statuses)
    scored: list[tuple[dict[str, Any], int]] = []
    dir_cache: dict[str, bool] = {}

    def _is_dir(pat: str, pat_clean: str) -> bool:
        if pat.endswith("/"):
            return True
        if pat_clean not in dir_cache:
            dir_cache[pat_clean] = (root / pat_clean).is_dir()
        return dir_cache[pat_clean]

    for it in candidates:
        if it.get("status") not in allowed:
            continue
        pats = _extract_item_patterns(root, it)
        if not pats:
            continue
        total_score = 0
        for p in norm_paths:
            best_p = 0
            for pat, from_md in pats:
                pat_clean = pat.rstrip("/")
                if p == pat_clean and not pat.endswith("/"):
                    pts = 90 if from_md else 100
                elif _is_dir(pat, pat_clean) and (p == pat_clean or p.startswith(pat_clean + "/")):
                    pts = 70 if from_md else 80
                else:
                    pts = 0
                best_p = max(best_p, pts)
            total_score += best_p
        if total_score > 0:
            scored.append((it, total_score))

    status_order = {"active": 0, "queued": 1}
    scored.sort(
        key=lambda pair: (
            status_order.get(pair[0].get("status", ""), 2),
            -pair[1],
            -_epoch(pair[0].get("last_touched_at") or pair[0].get("updated_at")),
            _PRI_RANK.get(pair[0].get("priority", "P3"), 9),
            pair[0]["id"],
        )
    )
    return scored


def match_items_for_paths(
    repo_root: Path | str,
    paths: Iterable[str | Path] | None,
    *,
    include_statuses: tuple[str, ...] = ("active", "queued"),
    items: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return matched items sorted by active status, match score, recency, and priority."""
    return [it for it, _ in score_items_for_paths(repo_root, paths, include_statuses=include_statuses, items=items)]


def auto_cool_stale_items(
    repo_root: Path | str,
    *,
    touched_paths: Iterable[str | Path] | None = None,
    cool_hours: float = AUTO_COOL_HOURS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Touch active items matching touched_paths and cool stale unpinned active items to backlog."""
    root = Path(repo_root).expanduser()
    if not state_db_path(root).is_file():
        return {"ok": True, "changed": False, "cooled_ids": [], "touched_ids": []}
    ref_now, now_iso = _utc_now(now), _iso_utc(now)
    norm_touched = normalize_repo_paths(root, touched_paths)
    touched_ids: list[str] = []
    cooled_ids: list[str] = []

    with _open_db(root) as conn:
        all_items = [_row_to_dict(r) for r in conn.execute("SELECT * FROM work_items").fetchall()]
        by_id = {it["id"]: it for it in all_items}

        if norm_touched:
            for matched in match_items_for_paths(root, norm_touched, include_statuses=("active",), items=all_items):
                merged = list(dict.fromkeys([*matched.get("paths", []), *norm_touched]))[:24]
                updated = _write_item_tx(
                    conn,
                    {**matched, "paths": merged, "last_touched_at": now_iso},
                    source="touch",
                    now_iso=now_iso,
                )
                by_id[matched["id"]] = updated
                touched_ids.append(matched["id"])

        for iid, it in list(by_id.items()):
            if it["status"] != "active" or it.get("pinned"):
                continue
            ts_str = str(it.get("last_touched_at") or it.get("updated_at") or "")
            ts_dt = None
            with contextlib.suppress(ValueError):
                ts_dt = _parse_iso(ts_str)
            if ts_dt is not None and (ref_now - ts_dt).total_seconds() > cool_hours * 3600:
                _write_item_tx(
                    conn,
                    {**it, "status": "backlog", "last_touched_at": ts_str},
                    source="auto_cool",
                    now_iso=now_iso,
                )
                cooled_ids.append(iid)

        if touched_ids or cooled_ids:
            conn.commit()
    return {
        "ok": True,
        "changed": bool(cooled_ids or touched_ids),
        "cooled_ids": cooled_ids,
        "touched_ids": touched_ids,
    }


def _merge_feature_keys(
    existing: Iterable[str] | None, feature_keys: Iterable[str] | None = None, feature_key: str | None = None
) -> list[str]:
    raw = [*(existing or ()), *(feature_keys or ()), *([feature_key] if feature_key else ())]
    return list(dict.fromkeys(str(k).strip() for k in raw if str(k).strip()))


def _record_conv_pin_tx(conn: Any, item: dict[str, Any], conv_id: str | None, now_iso: str) -> None:
    clean = str(conv_id or "").strip()
    if clean:
        conn.execute(
            "INSERT INTO work_events (ts,item_id,source,before_json,after_json) VALUES (?,?,?,?,?)",
            (now_iso, item["id"], "auto_flush", json.dumps(item), json.dumps({**item, "conv_id": clean})),
        )


def record_commit_momentum(
    repo_root: Path | str,
    *,
    commit_sha: str,
    subject: str,
    committed_paths: Iterable[str | Path],
    feature_key: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Stamp matched items with main@<sha> or record compact done receipt for unmatched feat/fix commits."""
    root = Path(repo_root).expanduser()
    now_iso = _iso_utc(now)
    short_sha = str(commit_sha).strip()[:7]
    ref = f"main@{short_sha}"
    norm_paths = normalize_repo_paths(root, committed_paths)
    if not state_db_path(root).is_file():
        return {"ok": True, "matched_ids": [], "auto_receipt_id": None, "receipt_ref": ref}

    matched_ids: list[str] = []
    auto_id: str | None = None
    with _open_db(root) as conn:
        all_items = [_row_to_dict(r) for r in conn.execute("SELECT * FROM work_items").fetchall()]
        by_id = {it["id"]: it for it in all_items}

        explicit_hits: dict[str, bool] = {}
        for m in _GIT_TAG_RE.finditer(subject or ""):
            iid = (m.group(1) or m.group(2) or "").strip()
            if iid in by_id:
                explicit_hits[iid] = explicit_hits.get(iid, False) or bool(m.group(2))

        targets: list[tuple[dict[str, Any], bool]] = []
        if explicit_hits:
            targets = [(by_id[iid], is_close) for iid, is_close in explicit_hits.items()]
        elif norm_paths:
            targets = [
                (it, it.get("origin") == "auto_flush")
                for it in match_items_for_paths(root, norm_paths, include_statuses=("active", "queued"), items=all_items)
            ]

        clean_fk = str(feature_key or "").strip()
        for it, is_close in targets:
            merged_paths = list(dict.fromkeys([*it.get("paths", []), *norm_paths]))[:24]
            payload = {**it, "receipt_ref": ref, "last_touched_at": now_iso, "paths": merged_paths}
            if clean_fk:
                payload["feature_keys"] = _merge_feature_keys(it.get("feature_keys"), feature_key=clean_fk)
            if is_close:
                payload["status"] = "done"
            _write_item_tx(conn, payload, source="git_commit", now_iso=now_iso)
            matched_ids.append(it["id"])

        if not matched_ids:
            subj = (subject or "").strip()
            sandbox_only = bool(norm_paths) and all(p.startswith(_EXCLUDED_SANDBOX_PREFIXES) for p in norm_paths)
            if (
                _FEAT_FIX_RE.match(subj)
                and not _CHORE_PREFIX_RE.match(subj)
                and not _WIP_RE.search(subj)
                and not sandbox_only
                and short_sha
            ):
                auto_id = f"ship-{short_sha}"
                auto_item: dict[str, Any] = {
                    "id": auto_id, "title": subj[:88], "kind": "task", "status": "done", "priority": "P2",
                    "origin": "auto_commit", "receipt_ref": ref, "paths": norm_paths[:12], "last_touched_at": now_iso,
                }
                if clean_fk:
                    auto_item["feature_keys"] = [clean_fk]
                _write_item_tx(conn, auto_item, source="auto_commit", now_iso=now_iso)

        if matched_ids or auto_id:
            conn.commit()
    return {"ok": True, "matched_ids": matched_ids, "auto_receipt_id": auto_id, "receipt_ref": ref}


def spark_item(
    repo_root: Path | str,
    title_or_id: str,
    *,
    paths: Iterable[str | Path] | None = None,
    priority: str = "P1",
    pin: bool = False,
    resume_prompt: str = "",
    conv_id: str | None = None,
    feature_keys: Iterable[str] | None = None,
    feature_key: str | None = None,
    source: str = "plan_spark",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Promote an existing item or create a new active task in Now with optional paths, pins, and features."""
    root = Path(repo_root).expanduser()
    now_iso = _iso_utc(now)
    raw = str(title_or_id or "").strip()
    if not raw:
        raise ValueError("spark_item requires a non-empty title or item ID")
    norm_paths = normalize_repo_paths(root, paths)

    with _open_db(root) as conn:
        row = conn.execute("SELECT * FROM work_items WHERE id = ?", (raw,)).fetchone()
        if row is not None:
            it = _row_to_dict(row)
            merged_paths = list(dict.fromkeys([*it.get("paths", []), *norm_paths]))[:24]
            payload: dict[str, Any] = {
                **it, "status": "active", "paths": merged_paths, "last_touched_at": now_iso,
                "pinned": True if pin else bool(it.get("pinned", False)),
                "feature_keys": _merge_feature_keys(it.get("feature_keys"), feature_keys, feature_key),
            }
            if resume_prompt:
                payload["resume_prompt"] = resume_prompt
            res = _write_item_tx(conn, payload, source=source, now_iso=now_iso)
            _record_conv_pin_tx(conn, res, conv_id, now_iso)
            conn.commit()
            return res

        base_slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")[:44] or "spark"
        new_id = base_slug
        idx = 2
        while conn.execute("SELECT 1 FROM work_items WHERE id = ?", (new_id,)).fetchone() is not None:
            suffix = f"-{idx}"
            new_id = f"{base_slug[: 44 - len(suffix)]}{suffix}"
            idx += 1

        res = _write_item_tx(
            conn,
            {
                "id": new_id, "title": raw, "kind": "task", "status": "active", "priority": priority,
                "paths": norm_paths[:24], "spec_path": norm_paths[0] if norm_paths else "",
                "resume_prompt": resume_prompt, "pinned": pin, "origin": "manual", "last_touched_at": now_iso,
                "feature_keys": _merge_feature_keys(None, feature_keys, feature_key),
            },
            source=source,
            now_iso=now_iso,
        )
        _record_conv_pin_tx(conn, res, conv_id, now_iso)
        conn.commit()
        return res


def park_item(
    repo_root: Path | str,
    item_id: str,
    *,
    unpin: bool = True,
    source: str = "plan_park",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Transition an item to backlog (Parked) while preserving its last_touched_at timestamp."""
    root = Path(repo_root).expanduser()
    now_iso = _iso_utc(now)
    with _open_db(root) as conn:
        row = conn.execute("SELECT * FROM work_items WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown work_item '{item_id}'")
        it = _row_to_dict(row)
        ts_keep = str(it.get("last_touched_at") or it.get("updated_at") or now_iso)
        res = _write_item_tx(
            conn,
            {
                **it,
                "status": "backlog",
                "pinned": False if unpin else bool(it.get("pinned", False)),
                "last_touched_at": ts_keep,
            },
            source=source,
            now_iso=now_iso,
        )
        conn.commit()
        return res


def declutter_work_queue(
    repo_root: Path | str,
    *,
    pin_ids: Iterable[str] = DEFAULT_PINNED_BETS,
    cool_hours: float = AUTO_COOL_HOURS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Pin core bets, park unpinned queued items to backlog, and auto-cool stale active items."""
    root = Path(repo_root).expanduser()
    if not state_db_path(root).is_file():
        return {"ok": True, "pinned_ids": [], "parked_queued_ids": [], "cooled_active_ids": []}
    ref_now, now_iso = _utc_now(now), _iso_utc(now)
    pin_set = {str(x).strip() for x in pin_ids if str(x).strip()}
    pinned_ids: list[str] = []
    parked_queued_ids: list[str] = []

    with _open_db(root) as conn:
        all_items = [_row_to_dict(r) for r in conn.execute("SELECT * FROM work_items").fetchall()]
        changed = False
        for it in all_items:
            iid = it["id"]
            ts_keep = str(it.get("last_touched_at") or it.get("updated_at") or now_iso)
            if iid in pin_set:
                pinned_ids.append(iid)
                if not it.get("pinned"):
                    _write_item_tx(
                        conn,
                        {**it, "pinned": True, "last_touched_at": ts_keep},
                        source="queue_declutter",
                        now_iso=now_iso,
                    )
                    changed = True
            elif it["status"] == "queued" and not it.get("pinned"):
                _write_item_tx(
                    conn,
                    {**it, "status": "backlog", "last_touched_at": ts_keep},
                    source="queue_declutter",
                    now_iso=now_iso,
                )
                parked_queued_ids.append(iid)
                changed = True
        if changed:
            conn.commit()

    cool_res = auto_cool_stale_items(root, cool_hours=cool_hours, now=ref_now)
    return {
        "ok": True,
        "pinned_ids": pinned_ids,
        "parked_queued_ids": parked_queued_ids,
        "cooled_active_ids": cool_res["cooled_ids"],
    }


def get_next_items(
    repo_root: Path | str,
    limit: int = 5,
    *,
    mode: str = "momentum",
    touched_paths: Iterable[str | Path] | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Return unblocked, unexpired active/queued items ordered by momentum recency or strategic priority."""
    root = Path(repo_root).expanduser()
    items, ref_now = list_items(root), _utc_now(now)
    by_id, ready = {it["id"]: it for it in items}, []
    for it in items:
        if it["status"] not in ("active", "queued") or any(
            by_id.get(d, {}).get("status") != "done" for d in it["depends_on"] if d in by_id
        ):
            continue
        exp_dt = None
        if it["expires_at"]:
            with contextlib.suppress(ValueError):
                exp_dt = _parse_iso(it["expires_at"])
        if exp_dt is None or exp_dt >= ref_now:
            ready.append(it)

    matched_ids = (
        {it["id"] for it in match_items_for_paths(root, touched_paths, include_statuses=("active", "queued"), items=ready)}
        if touched_paths
        else set()
    )

    if mode == "strategic":
        ordered = sorted(
            ready,
            key=lambda x: (
                _PRI_RANK.get(x["priority"], 9),
                0 if x.get("pinned") else 1,
                _ST_RANK.get(x["status"], 9),
                -_epoch(x.get("last_touched_at") or x.get("updated_at")),
                x["due_at"] or x["expires_at"] or "9999-12-31T23:59:59Z",
                x["id"],
            ),
        )
    else:
        active_items = [it for it in ready if it["status"] == "active"]
        queued_items = [it for it in ready if it["status"] == "queued"]
        active_items.sort(
            key=lambda x: (
                0 if x["id"] in matched_ids else 1,
                -_epoch(x.get("last_touched_at") or x.get("updated_at")),
                _PRI_RANK.get(x["priority"], 9),
                x["due_at"] or x["expires_at"] or "9999-12-31T23:59:59Z",
                x["id"],
            )
        )
        queued_items.sort(
            key=lambda x: (
                0 if x["id"] in matched_ids else 1,
                0 if x.get("pinned") else 1,
                _PRI_RANK.get(x["priority"], 9),
                -_epoch(x.get("last_touched_at") or x.get("updated_at")),
                x["due_at"] or x["expires_at"] or "9999-12-31T23:59:59Z",
                x["id"],
            )
        )
        ordered = active_items + queued_items
    return ordered[: max(0, limit)]


def _is_build_artifact_path(path: str) -> bool:
    norm = str(path or "").replace("\\", "/")
    parts = norm.split("/")
    return "__pycache__" in parts or norm.endswith((".pyc", ".pyo"))


def _dirty_synth_paths(root: Path, norm_paths: list[str]) -> list[str]:
    """Keep only dirty/untracked paths when inside a git repo; skip already-committed clean paths."""
    candidates = [
        p
        for p in norm_paths
        if not p.startswith(_EXCLUDED_SANDBOX_PREFIXES) and not _is_build_artifact_path(p)
    ]
    if not candidates or not (root / ".git").exists():
        return candidates
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(["git", "status", "--porcelain", "--", *candidates], cwd=str(root), capture_output=True, text=True, timeout=2, check=False)
        if proc.returncode == 0:
            dirty = {ln[3:].split(" -> ", 1)[-1].strip('"') for ln in proc.stdout.splitlines() if len(ln) > 3}
            return [p for p in candidates if p in dirty]
    return candidates


def _derive_cluster_slug(norm_paths: list[str]) -> tuple[str, str]:
    generic_dirs = {"", ".", "src", "whole_body_compute", "tests", "scripts", ".agents"}
    dir_parts = [
        [seg for seg in Path(p).parent.parts if seg not in ("src", "whole_body_compute")]
        for p in norm_paths
    ]
    shared: list[str] = []
    if dir_parts and all(dir_parts):
        for segs in zip(*dir_parts):
            if len(set(segs)) == 1:
                shared.append(segs[0])
            else:
                break
    if shared and "/".join(shared) not in generic_dirs:
        raw_cluster = "-".join(shared[-2:])
    else:
        p0 = Path(norm_paths[0])
        stem = p0.stem or p0.name
        meaningful_parent = [seg for seg in p0.parent.parts if seg not in ("src", "whole_body_compute")]
        if meaningful_parent and meaningful_parent[-1] not in generic_dirs:
            raw_cluster = meaningful_parent[-1]
        elif meaningful_parent:
            raw_cluster = f"{meaningful_parent[-1]}-{stem}"
        else:
            raw_cluster = stem
    slug = re.sub(r"[^a-z0-9]+", "-", raw_cluster.lower()).strip("-")[:38] or "workspace"
    label = raw_cluster.replace("-", " ").replace("_", " ").strip() or slug
    return f"auto-{slug}"[:44], label


def _format_capsule_dict(
    top: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    matched_item_id: str | None = None,
    synthesized: bool = False,
) -> dict[str, Any]:
    open_p = [p["title"] for p in top.get("phases", []) if not p.get("done")]
    return {
        "goal": top["title"],
        "milestone": open_p[0] if open_p else f"{top['priority']} {top['status'].upper()}",
        "next_step": top.get("resume_prompt") or (f"Execute {top['id']}: {open_p[0]}" if open_p else top["title"]),
        "items": items,
        "active_item_id": top["id"],
        "origin": top.get("origin", "manual"),
        "feature_keys": list(top.get("feature_keys") or []),
        "matched_item_id": matched_item_id or top["id"],
        "synthesized": synthesized,
    }


def _finalize_capsule(
    root: Path, top: dict[str, Any], items: list[dict[str, Any]], *,
    matched_item_id: str | None, synthesized: bool, conv_id: str | None, feature_key: str | None, now_iso: str,
) -> dict[str, Any]:
    clean_fk, clean_conv = str(feature_key or "").strip(), str(conv_id or "").strip()
    if (clean_fk or clean_conv) and state_db_path(root).is_file():
        with _open_db(root) as conn:
            if clean_fk and clean_fk not in (top.get("feature_keys") or []):
                top = _write_item_tx(conn, {**top, "feature_keys": _merge_feature_keys(top.get("feature_keys"), feature_key=clean_fk)}, source="auto_flush", now_iso=now_iso)
            _record_conv_pin_tx(conn, top, clean_conv, now_iso)
            conn.commit()
    return _format_capsule_dict(top, items, matched_item_id=matched_item_id, synthesized=synthesized)


def get_capsule_goals(
    repo_root: Path | str,
    limit: int = 5,
    *,
    touched_paths: Iterable[str | Path] | None = None,
    last_focus: str | None = None,
    synthesize_if_unmatched: bool = False,
    conv_id: str | None = None,
    feature_key: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Resolve active capsule goals with organic path-cluster continuity and optional stream synthesis."""
    root = Path(repo_root).expanduser()
    ref_now, now_iso = _utc_now(now), _iso_utc(now)
    norm_touched = normalize_repo_paths(root, touched_paths)

    if norm_touched:
        matches = match_items_for_paths(root, norm_touched, include_statuses=("active", "queued", "backlog"))
        if matches:
            top = matches[0]
            merged_paths = [
                p
                for p in dict.fromkeys([*top.get("paths", []), *norm_touched])
                if not _is_build_artifact_path(p)
            ][:24]
            if top["status"] != "active" or merged_paths != top.get("paths", []) or top.get("last_touched_at") != now_iso:
                top = upsert_item(
                    root,
                    top,
                    status="active",
                    paths=merged_paths,
                    last_touched_at=now_iso,
                    source="auto_flush",
                    now=ref_now,
                )
                render_generated_views(root, now=ref_now)
            items = get_next_items(root, limit=limit, mode="momentum", touched_paths=norm_touched, now=ref_now)
            if not any(it["id"] == top["id"] for it in items):
                items = [top, *items][: max(1, limit)]
            return _finalize_capsule(root, top, items, matched_item_id=top["id"], synthesized=False, conv_id=conv_id, feature_key=feature_key, now_iso=now_iso)

        if synthesize_if_unmatched:
            synth_paths = _dirty_synth_paths(root, norm_touched)
            if synth_paths:
                auto_id, cluster_label = _derive_cluster_slug(synth_paths)
                focus_clean = str(last_focus or "").strip()
                title = focus_clean[:88] if not _is_generic_focus(focus_clean) else f"Active work: {cluster_label}"[:88]
                existing = get_item(root, auto_id)
                merged = list(dict.fromkeys([*synth_paths, *(existing.get("paths", []) if existing else [])]))[:12]
                synth = upsert_item(
                    root,
                    id=auto_id,
                    title=title,
                    kind="task",
                    status="active",
                    priority="P2",
                    origin="auto_flush",
                    paths=merged,
                    spec_path=synth_paths[0],
                    resume_prompt=f"Continue {title} ({', '.join(synth_paths[:3])})",
                    source="auto_flush",
                    now=ref_now,
                )
                render_generated_views(root, now=ref_now)
                items = get_next_items(root, limit=limit, mode="momentum", touched_paths=synth_paths, now=ref_now)
                if not any(it["id"] == synth["id"] for it in items):
                    items = [synth, *items][: max(1, limit)]
                return _finalize_capsule(root, synth, items, matched_item_id=auto_id, synthesized=True, conv_id=conv_id, feature_key=feature_key, now_iso=now_iso)

    focus_needle = str(last_focus or "").strip().lower()
    if focus_needle and not _is_generic_focus(focus_needle):
        candidates = get_next_items(root, limit=50, mode="momentum", now=ref_now)
        hit = next(
            (it for it in candidates if focus_needle in it["id"].lower() or focus_needle in it["title"].lower()),
            None,
        )
        if hit is not None:
            reordered = [hit, *(it for it in candidates if it["id"] != hit["id"])][: max(1, limit)]
            return _finalize_capsule(root, hit, reordered, matched_item_id=hit["id"], synthesized=False, conv_id=conv_id, feature_key=feature_key, now_iso=now_iso)

    items = get_next_items(root, limit=limit, mode="momentum", now=ref_now)
    if not items:
        return {
            "goal": "Autonomous Workspace Task",
            "milestone": "Continuous Execution",
            "next_step": "Inspect repository status and resume pending phase",
            "items": [],
        }
    return _finalize_capsule(root, items[0], items, matched_item_id=items[0]["id"], synthesized=False, conv_id=conv_id, feature_key=feature_key, now_iso=now_iso)
