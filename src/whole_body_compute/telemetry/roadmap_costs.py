"""Read-only Feature Streams -> Roadmap cost attribution joiner (<10ms)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing, wbc_path_env
from whole_body_compute.onboarding.work_state_momentum import (
    _extract_item_patterns,
    normalize_repo_paths,
)
from whole_body_compute.onboarding.work_state_store import (
    VALID_STATUSES,
    _open_db,
    _parse_iso,
    list_items,
    state_db_path,
)

_SHA_RE = re.compile(r"\b([0-9a-f]{7,40})\b", re.IGNORECASE)
_COST_CACHE_LOCK = threading.Lock()
_COST_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_COST_CACHE_TTL_SEC = 10.0


def _file_mtime_ns(path: Path | None) -> int:
    if path is None:
        return 0
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _safe_json_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    return {}


def _parse_epoch(raw: Any) -> float:
    text = str(raw or "").strip()
    if not text:
        return 0.0
    with contextlib.suppress(ValueError):
        dt = _parse_iso(text)
        if dt is not None:
            return dt.timestamp()
    with contextlib.suppress(ValueError):
        dt = _parse_iso(text.replace(" ", "T"))
        if dt is not None:
            return dt.timestamp()
    return 0.0


def _norm_slug(raw: str) -> str:
    return str(raw or "").strip().lower().replace("_", "-")


def _extract_sha(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if "@" in text:
        text = text.rsplit("@", 1)[-1]
    m = _SHA_RE.search(text.lower())
    return m.group(1) if m else ""


def _sha_matches(sha_a: str, sha_b: str) -> bool:
    if not sha_a or not sha_b or min(len(sha_a), len(sha_b)) < 7:
        return False
    return sha_a == sha_b or sha_a.startswith(sha_b) or sha_b.startswith(sha_a)


def resolve_dot_memory_path(dot_memory_path: Path | str | None = None) -> Path | None:
    """Resolve `dot_memory.db` without mutating or touching non-test DBs under pytest."""
    if dot_memory_path is not None:
        p = Path(dot_memory_path).expanduser()
        p = p / "dot_memory.db" if p.is_dir() else p
        return p if p.is_file() else None
    for env_key in ("WBC_DOT_MEMORY_PATH", "VOICEFI_DOT_MEMORY_DB"):
        env_p = wbc_path_env(env_key)
        if env_p is not None:
            cand = env_p / "dot_memory.db" if env_p.is_dir() else env_p
            if cand.is_file():
                return cand
    for env_key in ("WBC_FINOPS_DIR", "WBC_DATA_DIR"):
        env_dir = wbc_path_env(env_key)
        if env_dir is not None and (env_dir / "dot_memory.db").is_file():
            return env_dir / "dot_memory.db"
    base = (
        Path(tempfile.gettempdir()) / f"wbc_test_finops_{os.getuid()}"
        if wbc_is_testing(include_pytest=True)
        else Path.home() / ".whole_body_compute"
    )
    cand = base / "dot_memory.db"
    return cand if cand.is_file() else None


def _read_dot_memory_tables(db_path: Path | None) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if db_path is None or not db_path.is_file():
        return {}, []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        conn.row_factory = sqlite3.Row
        try:
            tables = {
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('features', 'feature_events')"
                ).fetchall()
            }
            if "features" not in tables or "feature_events" not in tables:
                return {}, []
            f_rows = conn.execute(
                "SELECT feature_key, feature_name, status, payload_json, last_activity_at, updated_at FROM features"
            ).fetchall()
            ev_rows = conn.execute(
                "SELECT event_hash, feature_key, source_kind, source_id, summary, confidence, "
                "tokens, tokens_saved, cost_usd, cost_saved_usd, bbb_intercepts, local_offloads, "
                "meta_json, created_at "
                "FROM feature_events ORDER BY created_at DESC, event_hash ASC"
            ).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return {}, []

    features: dict[str, dict[str, Any]] = {}
    for r in f_rows:
        fkey = str(r["feature_key"] or "").strip()
        if not fkey:
            continue
        features[fkey] = {
            "feature_key": fkey,
            "feature_name": str(r["feature_name"] or fkey),
            "status": str(r["status"] or "active"),
            "payload": _safe_json_obj(r["payload_json"]),
        }
    events = [dict(r) for r in ev_rows]
    return features, events


def _read_work_events(repo_root: Path) -> list[dict[str, Any]]:
    if not state_db_path(repo_root).is_file():
        return []
    try:
        with _open_db(repo_root, readonly=True) as conn:
            rows = conn.execute(
                "SELECT event_id, ts, item_id, source, after_json FROM work_events "
                "WHERE source IN ('agent_prompt_submit', 'auto_flush', 'git_commit', 'auto_commit') "
                "ORDER BY event_id DESC"
            ).fetchall()
            return [dict(r) for r in rows]
    except (sqlite3.Error, OSError):
        return []


def _extract_work_event_conv_id(after_obj: dict[str, Any]) -> str:
    for container in (after_obj, after_obj.get("agent_usage"), after_obj.get("meta")):
        if isinstance(container, dict):
            cid = str(container.get("conv_id") or container.get("conversation_id") or "").strip()
            if cid:
                return cid
    return ""


def _extract_fe_conv_id(ev: dict[str, Any], meta: dict[str, Any]) -> str:
    cid = str(meta.get("conv_id") or meta.get("conversation_id") or "").strip()
    if cid:
        return cid
    if str(ev.get("source_kind") or "").strip().lower() == "thread":
        return str(ev.get("source_id") or "").strip()
    return ""


def empty_portfolio_costs(*, mint_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return baseline `portfolio_costs` payload when no items or DBs exist."""
    warm = bool(isinstance(mint_bundle, dict) and isinstance(mint_bundle.get("spend"), dict) and not mint_bundle.get("degraded"))
    billed = 0.0
    if warm and mint_bundle is not None:
        spend = mint_bundle.get("spend") or {}
        dual = spend.get("dual_metric") or {}
        billed = float(dual.get("actual_billed_usd") or 0.0)
        if billed <= 0.0:
            billed = sum(float(t.get("pro_rated_billed_usd") or 0.0) for t in (spend.get("threads") or ()) if isinstance(t, dict))
    billed = round(max(0.0, billed), 4)
    return {
        "basis": "billed_and_equiv" if warm else "equiv_only",
        "attributed_billed_usd": 0.0,
        "attributed_api_equiv_usd": 0.0,
        "attributed_saved_usd": 0.0,
        "unattributed_billed_usd": billed,
        "unattributed_api_equiv_usd": 0.0,
        "runtime_billed_usd_30d": billed,
        "mint_cache_warm": warm,
    }


def empty_item_cost(*, basis: str = "equiv_only", runtime_billed_usd_30d: float = 0.0) -> dict[str, Any]:
    return {
        "has_spend": False,
        "basis": basis,
        "pro_rated_billed_usd": 0.0,
        "api_equiv_usd": 0.0,
        "saved_usd": 0.0,
        "cuttable_usd": 0.0,
        "runtime_billed_usd_30d": round(runtime_billed_usd_30d, 4),
        "tokens": 0,
        "tokens_saved": 0,
        "threads": 0,
        "commits": 0,
        "local_offloads": 0,
        "bbb_intercepts": 0,
        "cost_per_phase_usd": 0.0,
        "rollup_api_equiv_usd": 0.0,
        "recent_conv_ids": [],
    }


def attribute_roadmap_costs(
    repo_root: Path | str,
    *,
    items: list[dict[str, Any]] | None = None,
    work_events: list[dict[str, Any]] | None = None,
    dot_memory_path: Path | str | None = None,
    mint_bundle: dict[str, Any] | None = None,
    use_cache: bool | None = None,
) -> dict[str, Any]:
    """Run 4-rung read-only Feature Streams -> Roadmap attribution with strict spend conservation."""
    root = Path(repo_root).expanduser().resolve()
    dm_path = resolve_dot_memory_path(dot_memory_path)
    warm = bool(isinstance(mint_bundle, dict) and isinstance(mint_bundle.get("spend"), dict) and not mint_bundle.get("degraded"))
    cache_enabled = (items is None and work_events is None) if use_cache is None else bool(use_cache)
    cache_key: tuple[Any, ...] | None = None
    if cache_enabled:
        if warm and mint_bundle is not None:
            _spend = mint_bundle.get("spend") or {}
            _dual = _spend.get("dual_metric") or {}
            _threads = _spend.get("threads") or ()
            mint_sig: Any = (
                id(_spend),
                round(float(_dual.get("actual_billed_usd") or 0.0), 4),
                len(_threads),
            )
        else:
            mint_sig = 0
        s_path = state_db_path(root)
        cache_key = (
            str(root),
            _file_mtime_ns(s_path),
            _file_mtime_ns(s_path.with_name(s_path.name + "-wal")),
            str(dm_path) if dm_path else "",
            _file_mtime_ns(dm_path),
            _file_mtime_ns(dm_path.with_name(dm_path.name + "-wal")) if dm_path else 0,
            warm,
            mint_sig,
        )
        now = time.monotonic()
        with _COST_CACHE_LOCK:
            cached = _COST_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < _COST_CACHE_TTL_SEC:
                return cached[1]

    item_list = list(items) if items is not None else list_items(root)
    items_by_id = {str(it["id"]): it for it in item_list if str(it.get("id") or "")}
    children_by_parent: dict[str, list[str]] = {}
    for iid, it in items_by_id.items():
        pid = str(it.get("parent_id") or "").strip()
        if pid and pid in items_by_id and pid != iid:
            children_by_parent.setdefault(pid, []).append(iid)

    features_by_key, feature_events = _read_dot_memory_tables(dm_path)
    we_list = list(work_events) if work_events is not None else _read_work_events(root)
    basis = "billed_and_equiv" if warm else "equiv_only"

    # Build Rung 1 & Rung 2 lookup tables
    conv_pin_map: dict[str, str] = {}
    commit_refs: list[tuple[str, str]] = []
    for it in item_list:
        iid = str(it["id"])
        sha = _extract_sha(it.get("receipt_ref"))
        if sha:
            commit_refs.append((sha, iid))
    for we in we_list:
        iid = str(we.get("item_id") or "").strip()
        if iid not in items_by_id:
            continue
        src = str(we.get("source") or "").strip()
        after_obj = _safe_json_obj(we.get("after_json"))
        if src in ("agent_prompt_submit", "auto_flush"):
            cid = _extract_work_event_conv_id(after_obj)
            if cid and cid not in conv_pin_map:
                conv_pin_map[cid] = iid
        elif src in ("git_commit", "auto_commit"):
            for key in ("receipt_ref", "commit_sha", "sha"):
                sha = _extract_sha(after_obj.get(key))
                if sha:
                    commit_refs.append((sha, iid))
                    break

    feature_owners: dict[str, set[str]] = {}
    for it in item_list:
        iid = str(it["id"])
        for fk in it.get("feature_keys") or []:
            nfk = _norm_slug(str(fk))
            if nfk:
                feature_owners.setdefault(nfk, set()).add(iid)
    feature_pin_map = {fk: next(iter(owners)) for fk, owners in feature_owners.items() if len(owners) == 1}

    # Rung 3 lookup: canonical slug match without competing open items
    slug_groups: dict[str, list[dict[str, Any]]] = {}
    for it in item_list:
        slug_groups.setdefault(_norm_slug(str(it["id"])), []).append(it)
    slug_map: dict[str, str] = {}
    for slug, grp in slug_groups.items():
        if len(grp) == 1:
            slug_map[slug] = str(grp[0]["id"])
        else:
            open_grp = [it for it in grp if it.get("status") != "done"]
            if len(open_grp) == 1:
                slug_map[slug] = str(open_grp[0]["id"])

    # Precompute Rung 4 patterns and stem->path expansion
    item_patterns: dict[str, list[tuple[str, bool]]] = {}
    item_epochs: dict[str, float] = {}
    stem_to_paths: dict[str, list[str]] = {}
    for iid, it in items_by_id.items():
        pats = _extract_item_patterns(root, it)
        item_patterns[iid] = pats
        item_epochs[iid] = _parse_epoch(it.get("last_touched_at") or it.get("updated_at"))
        for pat, _ in pats:
            pat_clean = pat.rstrip("/")
            if not pat.endswith("/") and pat_clean:
                stem = Path(pat_clean).stem.lower()
                if stem:
                    stem_to_paths.setdefault(stem, [])
                    if pat_clean not in stem_to_paths[stem]:
                        stem_to_paths[stem].append(pat_clean)

    rung4_cache: dict[tuple[str, ...], list[tuple[dict[str, Any], int, int, int]]] = {}
    dir_cache: dict[str, bool] = {}
    allowed_statuses = set(VALID_STATUSES)
    precomputed_items: list[tuple[dict[str, Any], list[tuple[str, str, bool, bool]]]] = []
    for it in item_list:
        if it.get("status") not in allowed_statuses:
            continue
        raw_pats = item_patterns.get(str(it["id"]), [])
        if not raw_pats:
            continue
        entries: list[tuple[str, str, bool, bool]] = []
        for pat, from_md in raw_pats:
            pat_clean = pat.rstrip("/")
            trailing_slash = pat.endswith("/")
            if trailing_slash:
                is_dir = True
            else:
                if pat_clean not in dir_cache:
                    dir_cache[pat_clean] = (root / pat_clean).is_dir()
                is_dir = dir_cache[pat_clean]
            entries.append((pat_clean, pat, from_md, is_dir))
        precomputed_items.append((it, entries))

    def _resolve_rung4(ev_files: list[str], fkey: str, ev_epoch: float) -> str | None:
        raw_cands = ev_files
        if not raw_cands:
            stems = (features_by_key.get(fkey, {}).get("payload") or {}).get("file_stems") or []
            expanded: list[str] = []
            for s in stems:
                st = str(s).strip()
                if not st:
                    continue
                if "/" in st or "." in st:
                    expanded.append(st)
                else:
                    expanded.extend(stem_to_paths.get(st.lower(), []))
            raw_cands = expanded
        if not raw_cands:
            return None
        norm_cands = normalize_repo_paths(root, raw_cands) or [c for c in raw_cands if c]
        cache_key = tuple(dict.fromkeys(norm_cands))
        if not cache_key:
            return None
        if cache_key not in rung4_cache:
            enriched: list[tuple[dict[str, Any], int, int, int]] = []
            for it, entries in precomputed_items:
                base_score = 0
                exact_hits = 0
                longest_dir = 0
                for p in cache_key:
                    best_p = 0
                    for pat_clean, pat, from_md, is_dir in entries:
                        if p == pat_clean and not pat.endswith("/"):
                            pts = 90 if from_md else 100
                            exact_hits += 1
                            best_p = max(best_p, pts)
                        elif pat_clean and (p == pat_clean or p.startswith(pat_clean + "/")):
                            longest_dir = max(longest_dir, len(pat_clean))
                            if is_dir:
                                pts = 70 if from_md else 80
                                best_p = max(best_p, pts)
                    base_score += best_p
                if base_score > 0:
                    enriched.append((it, exact_hits, longest_dir, base_score))
            rung4_cache[cache_key] = enriched
        candidates = rung4_cache[cache_key]
        if not candidates:
            return None

        def _sort_key(entry: tuple[dict[str, Any], int, int, int]) -> tuple[int, int, int, float, str]:
            it, exact_hits, longest_dir, base_score = entry
            it_ep = item_epochs.get(str(it["id"]), 0.0)
            if ev_epoch > 0.0 and it_ep > 0.0:
                prox = abs(ev_epoch - it_ep)
            elif ev_epoch > 0.0:
                prox = 1e18
            else:
                prox = -it_ep
            return (-exact_hits, -longest_dir, -base_score, prox, str(it["id"]))

        best = min(candidates, key=_sort_key)
        return str(best[0]["id"])

    # Two-pass attribution over feature_events
    parsed_events: list[dict[str, Any]] = []
    conv_rung2_map: dict[str, str] = {}
    for ev in feature_events:
        meta = _safe_json_obj(ev.get("meta_json"))
        fkey = str(ev.get("feature_key") or "").strip()
        nfk = _norm_slug(fkey)
        cid = _extract_fe_conv_id(ev, meta)
        src_kind = str(ev.get("source_kind") or "").strip().lower()
        src_id = str(ev.get("source_id") or "").strip()
        ev_files = [str(f).strip() for f in (meta.get("files") or []) if str(f).strip()] if isinstance(meta.get("files"), list) else []
        ev_epoch = _parse_epoch(ev.get("created_at"))

        matched_iid: str | None = None
        rung = 99
        # Rung 1: Explicit Pin
        if cid and cid in conv_pin_map:
            matched_iid, rung = conv_pin_map[cid], 1
        elif nfk and nfk in feature_pin_map:
            matched_iid, rung = feature_pin_map[nfk], 1
        # Rung 2: Exact Commit SHA
        elif src_kind == "commit":
            ev_sha = _extract_sha(src_id)
            if ev_sha:
                sha_hits = [iid for ref_sha, iid in commit_refs if _sha_matches(ev_sha, ref_sha)]
                if sha_hits:
                    unique_hits = list(dict.fromkeys(sha_hits))
                    unique_hits.sort(
                        key=lambda iid: (
                            1 if iid in children_by_parent else 0,
                            -item_epochs.get(iid, 0.0),
                            iid,
                        )
                    )
                    matched_iid, rung = unique_hits[0], 2
                    if cid and cid not in conv_rung2_map:
                        conv_rung2_map[cid] = matched_iid

        parsed_events.append(
            {
                "ev": ev,
                "fkey": fkey,
                "nfk": nfk,
                "cid": cid,
                "src_kind": src_kind,
                "src_id": src_id,
                "files": ev_files,
                "epoch": ev_epoch,
                "item_id": matched_iid,
                "rung": rung,
            }
        )

    # Pass 2: Rung 2 same-thread inheritance, Rung 3 slug, Rung 4 path cluster
    for rec in parsed_events:
        if rec["item_id"] is not None:
            continue
        cid = rec["cid"]
        if cid and cid in conv_rung2_map:
            rec["item_id"], rec["rung"] = conv_rung2_map[cid], 2
            continue
        nfk = rec["nfk"]
        if nfk and nfk in slug_map:
            rec["item_id"], rec["rung"] = slug_map[nfk], 3
            continue
        r4_iid = _resolve_rung4(rec["files"], rec["fkey"], rec["epoch"])
        if r4_iid is not None:
            rec["item_id"], rec["rung"] = r4_iid, 4

    # Aggregate into per-item buckets + unattributed
    buckets: dict[str, dict[str, Any]] = {
        iid: {
            "api_equiv_usd": 0.0,
            "saved_usd": 0.0,
            "pro_rated_billed_usd": 0.0,
            "cuttable_usd": 0.0,
            "tokens": 0,
            "tokens_saved": 0,
            "local_offloads": 0,
            "bbb_intercepts": 0,
            "commits": set(),
            "conv_ids": [],
            "conv_seen": set(),
            "features": {},
        }
        for iid in items_by_id
    }
    unattr_api_equiv = 0.0
    conv_candidates: dict[str, tuple[int, float, str]] = {}

    for rec in parsed_events:
        ev = rec["ev"]
        iid = rec["item_id"]
        cost_u = max(0.0, float(ev.get("cost_usd") or 0.0))
        saved_u = max(0.0, float(ev.get("cost_saved_usd") or 0.0))
        tok = max(0, int(ev.get("tokens") or 0))
        tok_s = max(0, int(ev.get("tokens_saved") or 0))
        loc = max(0, int(ev.get("local_offloads") or 0))
        bbb = max(0, int(ev.get("bbb_intercepts") or 0))
        if iid is None or iid not in buckets:
            unattr_api_equiv += cost_u
            continue
        b = buckets[iid]
        b["api_equiv_usd"] += cost_u
        b["saved_usd"] += saved_u
        b["tokens"] += tok
        b["tokens_saved"] += tok_s
        b["local_offloads"] += loc
        b["bbb_intercepts"] += bbb
        if rec["src_kind"] == "commit" and rec["src_id"]:
            b["commits"].add(rec["src_id"])
        cid = rec["cid"]
        if cid:
            if cid not in b["conv_seen"]:
                b["conv_seen"].add(cid)
                b["conv_ids"].append(cid)
            prev_c = conv_candidates.get(cid)
            cand_rank = (rec["rung"], -cost_u, iid)
            if prev_c is None or cand_rank < prev_c:
                conv_candidates[cid] = cand_rank
        fkey = rec["fkey"]
        if fkey:
            f_entry = b["features"].setdefault(
                fkey,
                {
                    "key": fkey,
                    "status": str(features_by_key.get(fkey, {}).get("status") or "active"),
                    "events": 0,
                    "api_equiv_usd": 0.0,
                    "saved_usd": 0.0,
                },
            )
            f_entry["events"] += 1
            f_entry["api_equiv_usd"] += cost_u
            f_entry["saved_usd"] += saved_u

    # Build conv_to_roadmap (Rung 1 pins take precedence)
    conv_to_roadmap: dict[str, dict[str, str]] = {}
    for cid, (_, _, iid) in conv_candidates.items():
        it = items_by_id[iid]
        conv_to_roadmap[cid] = {"id": iid, "title": str(it.get("title") or ""), "priority": str(it.get("priority") or "P1")}
    for cid, iid in conv_pin_map.items():
        it = items_by_id[iid]
        conv_to_roadmap[cid] = {"id": iid, "title": str(it.get("title") or ""), "priority": str(it.get("priority") or "P1")}
        if cid not in buckets[iid]["conv_seen"]:
            buckets[iid]["conv_seen"].add(cid)
            buckets[iid]["conv_ids"].append(cid)

    # Overlay warm mint_bundle
    runtime_billed_usd_30d = 0.0
    if warm and mint_bundle is not None:
        spend = mint_bundle.get("spend") or {}
        dual = spend.get("dual_metric") or {}
        mint_threads = spend.get("threads") or []
        runtime_billed_usd_30d = float(dual.get("actual_billed_usd") or 0.0)
        mint_by_conv: dict[str, tuple[float, float]] = {}
        threads_billed_sum = 0.0
        for th in mint_threads:
            if not isinstance(th, dict):
                continue
            billed_t = max(0.0, float(th.get("pro_rated_billed_usd") or 0.0))
            cut_t = max(0.0, float(th.get("cuttable_usd") or 0.0))
            threads_billed_sum += billed_t
            cid = str(th.get("conv_id") or th.get("session_id") or th.get("id") or "").strip()
            if cid:
                prev_b, prev_c = mint_by_conv.get(cid, (0.0, 0.0))
                mint_by_conv[cid] = (prev_b + billed_t, prev_c + cut_t)
        if runtime_billed_usd_30d <= 0.0 and threads_billed_sum > 0.0:
            runtime_billed_usd_30d = threads_billed_sum
        for cid, (b_usd, c_usd) in mint_by_conv.items():
            mapping = conv_to_roadmap.get(cid)
            if mapping:
                iid = mapping["id"]
                buckets[iid]["pro_rated_billed_usd"] += b_usd
                buckets[iid]["cuttable_usd"] += c_usd
                if cid not in buckets[iid]["conv_seen"]:
                    buckets[iid]["conv_seen"].add(cid)
                    buckets[iid]["conv_ids"].append(cid)

    # Parent rollup (own + children) without double counting
    rollup_cache: dict[str, float] = {}

    def _compute_rollup(iid: str, visiting: set[str]) -> float:
        if iid in rollup_cache:
            return rollup_cache[iid]
        if iid in visiting:
            return buckets[iid]["api_equiv_usd"]
        visiting.add(iid)
        total = buckets[iid]["api_equiv_usd"] + sum(
            _compute_rollup(cid, visiting) for cid in children_by_parent.get(iid, [])
        )
        visiting.remove(iid)
        rollup_cache[iid] = total
        return total

    item_enrichments: dict[str, dict[str, Any]] = {}
    for iid, it in items_by_id.items():
        b = buckets[iid]
        own_eq = round(b["api_equiv_usd"], 4)
        own_saved = round(b["saved_usd"], 4)
        own_billed = round(b["pro_rated_billed_usd"], 4)
        own_cut = round(b["cuttable_usd"], 4)
        rollup_eq = round(_compute_rollup(iid, set()), 4)
        phases = [p for p in (it.get("phases") or []) if isinstance(p, dict)]
        phase_done = sum(1 for p in phases if p.get("done"))
        build_cost = own_billed if (warm and own_billed > 0.0) else (own_eq if own_eq > 0.0 else rollup_eq)
        cost_per_phase = round(build_cost / max(1, phase_done), 4) if phase_done > 0 else 0.0

        fkeys = [str(k).strip() for k in (it.get("feature_keys") or []) if str(k).strip()]
        for fk in fkeys:
            if fk not in b["features"] and fk in features_by_key:
                b["features"][fk] = {
                    "key": fk,
                    "status": str(features_by_key[fk].get("status") or "active"),
                    "events": 0,
                    "api_equiv_usd": 0.0,
                    "saved_usd": 0.0,
                }
        linked = sorted(
            (
                {
                    "key": fe["key"],
                    "status": fe["status"],
                    "events": int(fe["events"]),
                    "api_equiv_usd": round(float(fe["api_equiv_usd"]), 4),
                    "saved_usd": round(float(fe["saved_usd"]), 4),
                }
                for fe in b["features"].values()
            ),
            key=lambda x: (-x["api_equiv_usd"], -x["events"], x["key"]),
        )
        has_spend = bool(
            own_eq > 0.0
            or own_billed > 0.0
            or rollup_eq > 0.0
            or b["tokens"] > 0
            or b["conv_ids"]
            or b["commits"]
        )
        item_enrichments[iid] = {
            "feature_keys": fkeys,
            "linked_features": linked,
            "cost": {
                "has_spend": has_spend,
                "basis": basis,
                "pro_rated_billed_usd": own_billed,
                "api_equiv_usd": own_eq,
                "saved_usd": own_saved,
                "cuttable_usd": own_cut,
                "runtime_billed_usd_30d": round(runtime_billed_usd_30d, 4),
                "tokens": int(b["tokens"]),
                "tokens_saved": int(b["tokens_saved"]),
                "threads": len(b["conv_ids"]),
                "commits": len(b["commits"]),
                "local_offloads": int(b["local_offloads"]),
                "bbb_intercepts": int(b["bbb_intercepts"]),
                "cost_per_phase_usd": cost_per_phase,
                "rollup_api_equiv_usd": rollup_eq,
                "recent_conv_ids": list(b["conv_ids"][:5]),
            },
        }

    attr_eq = round(sum(b["api_equiv_usd"] for b in buckets.values()), 4)
    attr_saved = round(sum(b["saved_usd"] for b in buckets.values()), 4)
    attr_billed = round(sum(b["pro_rated_billed_usd"] for b in buckets.values()), 4) if warm else 0.0
    rt_billed = round(max(0.0, runtime_billed_usd_30d), 4) if warm else 0.0
    unattr_billed = round(max(0.0, rt_billed - attr_billed), 4) if warm else 0.0

    result = {
        "items": item_enrichments,
        "portfolio_costs": {
            "basis": basis,
            "attributed_billed_usd": attr_billed,
            "attributed_api_equiv_usd": attr_eq,
            "attributed_saved_usd": attr_saved,
            "unattributed_billed_usd": unattr_billed,
            "unattributed_api_equiv_usd": round(unattr_api_equiv, 4),
            "runtime_billed_usd_30d": rt_billed,
            "mint_cache_warm": warm,
        },
        "conv_to_roadmap": conv_to_roadmap,
    }
    if cache_key is not None:
        with _COST_CACHE_LOCK:
            if len(_COST_CACHE) > 16:
                _COST_CACHE.clear()
            _COST_CACHE[cache_key] = (time.monotonic(), result)
    return result
