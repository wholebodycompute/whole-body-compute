"""Pure signal reducer, green-seam split hints, and Daily Active Coach snapshot builder."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_is_testing

_SNAPSHOT_AUX_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="wbc-today-aux")


def _safe_detect_active_leaks(data_dir: str | Path | None, now_ts: float) -> list[dict[str, Any]]:
    try:
        from whole_body_compute.finops.leak_radar import detect_active_leaks

        return detect_active_leaks(data_dir=data_dir, now_ts=now_ts)
    except Exception:  # noqa: BLE001
        return []


def _safe_build_today_savings(data_dir: str | Path | None) -> dict[str, Any] | None:
    try:
        from .today_savings import build_today_savings_summary

        return build_today_savings_summary(data_dir=data_dir)
    except Exception:  # noqa: BLE001
        return None

from .antigravity_bridge import is_antigravity_available
from .outcome_tracker import (
    evaluate_active_watches,
    get_earlier_today_entries,
    get_earlier_today_features,
    get_recipe_threshold_offsets,
    is_snoozed,
    record_offered,
)
from .session_collectors import (
    _CACHE_LOCK,
    _GIT_STATUS_CACHE,
    _GIT_STATUS_TTL_SEC,
    _JSONL_CACHE_MAX,
    _JSONL_TAIL_CACHE,
    _MAX_FILE_SESSIONS,
    _TAIL_BYTES,
    _clean_name,
    _collect_grok_bot_sessions,
    _collect_grok_build_sessions,
    _discover_recent_session_files,
    _extract_text_content,
    _format_antigravity_name,
    _has_archived_ancestor,
    _is_archived_session,
    _join_immune_signals,
    _load_antigravity_archived_ids,
    _load_antigravity_summaries_meta,
    _parse_ts,
    _probe_local_metal,
    _probe_ram,
    _read_git_dirty_count,
    _tail_parse_antigravity_transcript,
    _tail_parse_jsonl,
    collect_active_harness_threads,
)
from .spend_signals import (
    _CODE_EXTS,
    _MONSTER_FILE_LINES,
    _SPLIT_FILE_LINES,
    _analyze_green_seam_split,
    _distinct_modules,
    _is_monster_file,
    _resolve_local_file,
    reduce_repo_spend_recipes,
)

__all__ = [
    "_CACHE_LOCK",
    "_CODE_EXTS",
    "_GIT_STATUS_CACHE",
    "_GIT_STATUS_TTL_SEC",
    "_JSONL_CACHE_MAX",
    "_JSONL_TAIL_CACHE",
    "_MAX_FILE_SESSIONS",
    "_MONSTER_FILE_LINES",
    "_SPLIT_FILE_LINES",
    "_TAIL_BYTES",
    "_analyze_green_seam_split",
    "_clean_name",
    "_collect_grok_bot_sessions",
    "_collect_grok_build_sessions",
    "_discover_recent_session_files",
    "_distinct_modules",
    "_extract_text_content",
    "_format_antigravity_name",
    "_has_archived_ancestor",
    "_is_archived_session",
    "_is_monster_file",
    "_join_immune_signals",
    "_load_antigravity_archived_ids",
    "_load_antigravity_summaries_meta",
    "_parse_ts",
    "_probe_local_metal",
    "_probe_ram",
    "_read_git_dirty_count",
    "_resolve_local_file",
    "_tail_parse_antigravity_transcript",
    "_tail_parse_jsonl",
    "build_daily_coach_snapshot",
    "collect_active_harness_threads",
    "reduce_repo_spend_recipes",
    "reduce_session_recipes",
    "replay_daily_coach_shadow",
]

from .coach_recipes import (
    _LEVEL_RANK,
    _detect_file_collisions,
    _session_project_name,
    reduce_session_recipes,
)
from .coach_thread_detail import (
    _apply_shield_quota_savings,
    _build_thread_detail,
    _compute_harness_fresh_baselines,
    _filter_recent_sessions,
    _load_quota_calibration_context,
    _load_thread_shield_savings_map,
    _local_midnight_ts,
)


def replay_daily_coach_shadow(
    hours: float = 24.0, *, sessions_7d: list[dict[str, Any]] | None = None, **kwargs: Any
) -> dict[str, Any]:
    """Read-only 24h + 7d shadow replay evaluating noise without persisting UI events."""
    ws_root, data_dir, now_ts = kwargs.get("workspace_root"), kwargs.get("data_dir"), kwargs.get("now_ts")
    resolved_ws = Path(ws_root).expanduser().resolve() if ws_root else Path.cwd().resolve()
    now = float(now_ts if now_ts is not None else time.time())
    collect_kw = {k: v for k, v in kwargs.items() if k != "data_dir"}
    if sessions_7d is None:
        all_sessions = collect_active_harness_threads(hours=max(float(hours), 168.0), **collect_kw)
        sessions = _filter_recent_sessions(all_sessions, hours=hours, now=now)
        pool_7d = [s for s in all_sessions if not s.get("is_hardware") and not _is_archived_session(s)]
    else:
        sessions = collect_active_harness_threads(hours=hours, **collect_kw)
        pool_7d = [s for s in sessions_7d if not s.get("is_hardware") and not _is_archived_session(s)]

    by_recipe = {"drift": 0, "blind": 0, "sunk": 0, "file_collision": 0, "overkill": 0, "workflow_toil": 0, "arch_friction": 0}
    noisy_sessions: list[dict[str, Any]] = []
    scanned = cards_emitted = 0
    for sess in [s for s in sessions if not s.get("is_hardware")]:
        scanned += 1
        res = reduce_session_recipes(sess, workspace_root=ws_root, data_dir=data_dir, now_ts=now_ts)
        for card in res["cards"]:
            by_recipe[card["recipe"]] += 1
            cards_emitted += 1
        if res["cards"] or res["level"] == "chip":
            noisy_sessions.append({"session_id": sess["id"], "harness": sess["harness_id"], "name": sess["name"], "level": res["level"], "recipes": [c["recipe"] for c in res["cards"]]})
    _, collision_cards = _detect_file_collisions(sessions, ws_root=resolved_ws, now_ts=now)
    for card in collision_cards:
        by_recipe["file_collision"] += 1
        cards_emitted += 1
        noisy_sessions.append({"session_id": card["thread_id"], "harness": card["harness_id"], "name": card["target"], "level": "card", "recipes": ["file_collision"]})
    repo_res = reduce_repo_spend_recipes(pool_7d, workspace_root=resolved_ws, data_dir=data_dir, now_ts=now)
    for rcard in repo_res["cards"]:
        by_recipe[rcard["recipe"]] += 1
        cards_emitted += 1
        noisy_sessions.append({"session_id": rcard["thread_id"], "harness": "repo", "name": rcard["target"], "level": "card", "recipes": [rcard["recipe"]]})
    return {"sessions_scanned": scanned, "cards_emitted": cards_emitted, "by_recipe": by_recipe, "noisy_sessions": noisy_sessions}


def build_daily_coach_snapshot(
    *, hours: float | None = None, now_ts: float | None = None, workspace_root: str | Path | None = None,
    data_dir: str | Path | None = None, ram_info: dict[str, Any] | None = None,
    sessions_override: list[dict[str, Any]] | None = None, sessions_7d: list[dict[str, Any]] | None = None,
    include_archived: bool = False,
    **collect_kwargs: Any,
) -> dict[str, Any]:
    """Build the `/api/coach/today` JSON payload with 2-card cap and watch evaluation.

    Defaults to the present local calendar day (since local midnight) when `hours` is omitted.
    """
    now = float(now_ts if now_ts is not None else time.time())
    since_ts = _local_midnight_ts(now) if hours is None else None
    ws_root = Path(workspace_root).expanduser().resolve() if workspace_root else Path.cwd().resolve()
    leaks_fut = savings_fut = None
    if not wbc_is_testing() and sessions_override is None:
        leaks_fut = _SNAPSHOT_AUX_POOL.submit(_safe_detect_active_leaks, data_dir, now)
        savings_fut = _SNAPSHOT_AUX_POOL.submit(_safe_build_today_savings, data_dir)
    if sessions_override is not None:
        raw_sessions = list(sessions_override)
        pool_7d = list(sessions_7d) if sessions_7d is not None else list(sessions_override)
    elif sessions_7d is not None:
        raw_sessions = collect_active_harness_threads(
            hours=float(hours) if hours is not None else 24.0,
            since_ts=since_ts,
            now_ts=now,
            workspace_root=workspace_root,
            include_archived=include_archived,
            **collect_kwargs,
        )
        pool_7d = list(sessions_7d)
    else:
        fetch_hours = max(float(hours), 168.0) if hours is not None else 168.0
        all_sessions = collect_active_harness_threads(
            hours=fetch_hours,
            active_since_ts=since_ts,
            now_ts=now,
            workspace_root=workspace_root,
            include_archived=include_archived,
            **collect_kwargs,
        )
        raw_sessions = _filter_recent_sessions(all_sessions, hours=hours, now=now, since_ts=since_ts)
        pool_7d = [s for s in all_sessions if not s.get("is_hardware") and not _is_archived_session(s)]
    display_sessions = list(raw_sessions) if include_archived else [s for s in raw_sessions if not _is_archived_session(s)]
    sessions = [s for s in raw_sessions if not _is_archived_session(s)]
    pool_7d = [s for s in pool_7d if not s.get("is_hardware") and not _is_archived_session(s)]
    offsets = get_recipe_threshold_offsets(data_dir=data_dir)
    collisions_by_sid, collision_cards = _detect_file_collisions(sessions, ws_root=ws_root, now_ts=now, offsets=offsets)
    annotated_sessions = []
    for s in sessions:
        sid = str(s.get("id") or "")
        if not s.get("is_hardware") and sid in collisions_by_sid:
            annotated_sessions.append({**s, "colliding_files": list(collisions_by_sid[sid]["files"])})
        elif not s.get("is_hardware"):
            annotated_sessions.append({**s, "colliding_files": []})
        else:
            annotated_sessions.append(s)
    sessions = annotated_sessions
    repo_res = reduce_repo_spend_recipes(pool_7d, workspace_root=ws_root, data_dir=data_dir, threshold_offsets=offsets, now_ts=now)
    repo_watch_sessions = [
        {
            "id": f"repo:{sub}", "name": f"Repo · {sub}",
            "spend_share_pct": float(d.get("spend_share_pct") or 0.0),
            "stack_size": int(d.get("stack_size") or 0),
            "file_lines": int(d.get("file_lines") or 0),
        }
        for sub, d in repo_res["sub_intents"].items()
    ]
    watching_map = evaluate_active_watches([*sessions, *repo_watch_sessions], data_dir=data_dir, now_ts=now)
    sess_by_id = {str(s["id"]): s for s in sessions if not s.get("is_hardware")}
    candidate_cards, reduced_levels, res_by_id = [], {}, {}

    for sess in sess_by_id.values():
        res = reduce_session_recipes(sess, workspace_root=workspace_root, data_dir=data_dir, threshold_offsets=offsets, now_ts=now)
        sid = str(sess["id"])
        if sid in collisions_by_sid:
            cinfo = collisions_by_sid[sid]
            partner_names = ", ".join(list(cinfo["partners"].values())[:2])
            res["recipes"]["file_collision"] = {"stack_size": 3, "signals": ["shared_file_edit", "recent_overlap", "multi_thread_active"]}
            res["signal_reasons"]["shared_file_edit"] = f"overlapping edits on {Path(cinfo['files'][0]).name} with {partner_names}"
            res["signal_reasons"]["recent_overlap"] = "edited within the last hour by multiple active threads"
            res["signal_reasons"]["multi_thread_active"] = f"{len(cinfo['partners']) + 1} active threads touching same file"
        res_by_id[sid] = res
        active = [c for c in res["cards"] if not is_snoozed(sid, c["recipe"], c["stack_size"], data_dir=data_dir, now_ts=now)]
        candidate_cards.extend(active)
        reduced_levels[sid] = "card" if active else ("chip" if res["level"] == "card" else res["level"])

    for ccard in collision_cards:
        csid = str(ccard["thread_id"])
        if not is_snoozed(csid, ccard["recipe"], ccard["stack_size"], data_dir=data_dir, now_ts=now):
            candidate_cards.append(ccard)
            if csid in res_by_id:
                res_by_id[csid]["cards"].append(ccard)
            reduced_levels[csid] = "card"
        elif reduced_levels.get(csid) in ("ok", "dot", None):
            reduced_levels[csid] = "chip"

    for csid in collisions_by_sid:
        if reduced_levels.get(csid) in ("ok", "dot", None):
            reduced_levels[csid] = "chip"

    repo_cards = [
        c for c in repo_res["cards"]
        if c["thread_id"] not in watching_map and not is_snoozed(c["thread_id"], c["recipe"], c["stack_size"], data_dir=data_dir, now_ts=now)
    ]
    candidate_cards.sort(key=lambda c: c["_rank"], reverse=True)
    repo_cards.sort(key=lambda c: c["_rank"], reverse=True)
    top_threads = candidate_cards[:2]
    top_cards = top_threads + repo_cards[: max(0, 2 - len(top_threads))]
    top_sids = {c["thread_id"] for c in top_cards}
    reduced_levels = {sid: ("chip" if lvl == "card" and sid not in top_sids else lvl) for sid, lvl in reduced_levels.items()}

    final_cards: list[dict[str, Any]] = []
    top_card_by_tid: dict[str, dict[str, Any]] = {}
    for card in top_cards:
        clean_card = {k: v for k, v in card.items() if k != "_rank"}
        if card.get("is_repo_level"):
            baseline = {
                "spend_share_pct": float(card.get("spend_share_pct") or 0.0),
                "spend_usd": float(card.get("spend_usd") or 0.0),
                "stack_size": int(card.get("stack_size") or 3),
                "file_lines": int(card.get("file_lines") or 0),
                "thread_count": int(card.get("thread_count") or 0),
            }
        else:
            sess = sess_by_id.get(card["thread_id"], {})
            baseline = {
                "ctx_pct": int(sess.get("ctx_pct") or 0), "uncommitted_files": int(sess.get("uncommitted_files") or 0),
                "retry_streak": int(sess.get("fix_loop_fail_streak") or 0), "turns": int(sess.get("turns") or 0),
                "compaction_count": int(sess.get("compaction_count") or 0), "has_plan": bool(sess.get("has_plan")),
                "colliding_files": list(sess.get("colliding_files") or []),
                "model": str(sess.get("model") or ""),
            }
            top_card_by_tid.setdefault(str(card["thread_id"]), clean_card)
        record_offered(clean_card, baseline, data_dir=data_dir, now_ts=now)
        final_cards.append(clean_card)

    harness_baselines = _compute_harness_fresh_baselines([*pool_7d, *sessions])
    harness_order = [("antigravity", "Antigravity"), ("claude_code", "Claude Code"), ("codex", "Codex"), ("hermes", "Hermes"), ("grok_build", "Grok Build"), ("grok_bot", "Grok Bot"), ("local_metal", "Local Metal")]
    buckets: dict[str, list[dict[str, Any]]] = {hid: [] for hid, _ in harness_order}
    pending_shield_details: list[tuple[str, str, dict[str, Any]]] = []
    active_subscriptions, calibration_profiles = _load_quota_calibration_context()
    for sess in display_sessions:
        hid = str(sess.get("harness_id") or "")
        if hid not in buckets:
            continue
        if sess.get("is_hardware"):
            buckets[hid].append({
                "id": str(sess["id"]),
                "name": str(sess["name"]),
                "level": "ok",
                "ok": True,
                "note": str(sess.get("note") or "warm"),
                "detail": _build_thread_detail(sess, level="ok", now_ts=now),
            })
        else:
            sid = str(sess["id"])
            is_arch = _is_archived_session(sess)
            lvl = "ok" if is_arch else reduced_levels.get(sid, "ok")
            run_state = str(sess.get("run_state") or "").strip()
            is_running = (not is_arch) and (bool(sess.get("is_running")) or run_state == "RUN_STATE_RUNNING")
            note = (
                "archived"
                if is_arch
                else ("watching" if sid in watching_map else (f"{int(sess['ctx_pct'])}%" if (sess.get("ctx_pct") is not None and int(sess["ctx_pct"]) >= 65) else "ok"))
            )
            thread_detail = _build_thread_detail(
                sess,
                res=None if is_arch else res_by_id.get(sid),
                level=lvl,
                is_watching=(not is_arch) and (sid in watching_map),
                active_card=None if is_arch else top_card_by_tid.get(sid),
                now_ts=now,
                fresh_baseline_tokens=harness_baselines.get(hid),
                ws_root=ws_root,
                active_subscriptions=active_subscriptions,
                calibration_profiles=calibration_profiles,
            )
            pending_shield_details.append((sid, hid, thread_detail))
            thread_entry: dict[str, Any] = {
                "id": sid,
                "name": str(sess["name"]),
                "project": _session_project_name(sess, ws_root),
                "project_id": str(sess.get("project_id") or "").strip(),
                "level": lvl,
                "ok": _LEVEL_RANK.get(lvl, 0) == 0,
                "note": note,
                "is_running": is_running,
                "detail": thread_detail,
            }
            if is_arch:
                thread_entry["archived"] = True
            if sess.get("is_benchmark"):
                thread_entry["is_benchmark"] = True
            if sess.get("tags"):
                thread_entry["tags"] = list(sess["tags"])
            if run_state:
                thread_entry["run_state"] = run_state
            if sess.get("is_side_question"):
                thread_entry["is_side_question"] = True
                if parent_cid := str(sess.get("parent_conversation_id") or "").strip():
                    thread_entry["parent_conversation_id"] = parent_cid
            if sess.get("is_subagent"):
                thread_entry["is_subagent"] = True
                if parent_cid := str(sess.get("parent_conversation_id") or "").strip():
                    thread_entry["parent_conversation_id"] = parent_cid
            buckets[hid].append(thread_entry)

    if pending_shield_details:
        shield_session_meta: dict[str, dict[str, Any]] = {
            sid: {
                "model": str(det.get("model") or ""),
                "context_tokens": int(det.get("tokens") or 0),
                "turn_count": int(det.get("turn_count") or 0),
            }
            for sid, _hid, det in pending_shield_details
        }
        shield_savings_by_sid = _load_thread_shield_savings_map(
            list(shield_session_meta.keys()),
            session_meta=shield_session_meta,
            data_dir=data_dir,
        )
        for sid, hid, det in pending_shield_details:
            if saved_info := shield_savings_by_sid.get(sid):
                det["saved_usd"] = round(float(saved_info.get("cost_saved_usd") or 0.0), 4)
                det["tokens_saved"] = int(saved_info.get("tokens_saved") or 0)
                det["bbb_intercepts"] = int(saved_info.get("bbb_intercepts") or 0)
                det["saved_rate_per_1m_usd"] = round(float(saved_info.get("rate_per_1m_usd") or 0.0), 4)
                det["saved_cliff_applied"] = bool(saved_info.get("cliff_applied"))
                det["saved_model"] = str(saved_info.get("model_name") or "")
                det["compounded_tokens_saved"] = int(saved_info.get("compounded_tokens_saved") or 0)
                det["compounded_saved_cached_usd"] = round(
                    float(saved_info.get("compounded_saved_cached_usd") or 0.0), 4
                )
                det["compounded_saved_uncached_usd"] = round(
                    float(saved_info.get("compounded_saved_uncached_usd") or 0.0), 4
                )
                _apply_shield_quota_savings(
                    det,
                    saved_info,
                    harness=hid,
                    active_subscriptions=active_subscriptions,
                    calibration_profiles=calibration_profiles,
                )

    active_agy_threads = [t for t in buckets["antigravity"] if not t.get("archived")]
    sync_info: dict[str, Any]
    try:
        from whole_body_compute.organs.thread_focus_sync import (
            resolve_focus_and_running,
        )

        sync_info = resolve_focus_and_running(
            active_agy_threads,
            poll_ax=not wbc_is_testing(),
            now_ts=now,
        )
        active_thread_id = sync_info["active_thread_id"]
        active_harness_id = sync_info["active_harness_id"]
        active_reason = sync_info["active_reason"]
    except Exception:  # noqa: BLE001
        running_agy = [
            t for t in active_agy_threads
            if bool(t.get("is_running"))
        ]
        if running_agy:
            running_agy.sort(
                key=lambda t: float((t.get("detail") or {}).get("updated_at") or 0.0),
                reverse=True,
            )
            active_thread_id = str(running_agy[0]["id"])
            active_harness_id = "antigravity"
            active_reason = "running"
        elif active_agy_threads:
            recent_agy = sorted(
                active_agy_threads,
                key=lambda t: float((t.get("detail") or {}).get("updated_at") or 0.0),
                reverse=True,
            )
            active_thread_id = str(recent_agy[0]["id"])
            active_harness_id = "antigravity"
            active_reason = "recent"
        else:
            active_thread_id = None
            active_harness_id = None
            active_reason = None
        fallback_running = [
            str(t["id"])
            for t in sorted(
                running_agy,
                key=lambda t: float((t.get("detail") or {}).get("updated_at") or 0.0),
                reverse=True,
            )
        ]
        sync_info = {
            "seq": 0,
            "ts": round(now, 3),
            "focused_thread_id": active_thread_id,
            "focused_harness_id": active_harness_id,
            "focus_source": active_reason,
            "active_thread_id": active_thread_id,
            "active_harness_id": active_harness_id,
            "active_reason": active_reason,
            "running_thread_ids": fallback_running,
            "running_count": len(fallback_running),
            "suppress_until_ts": 0.0,
        }

    active_leaks = leaks_fut.result() if leaks_fut is not None else _safe_detect_active_leaks(data_dir, now)
    today_savings = savings_fut.result() if savings_fut is not None else _safe_build_today_savings(data_dir)

    harnesses = [{"id": hid, "name": hname, "open": bool(buckets[hid]), "threads": buckets[hid]} for hid, hname in harness_order if buckets[hid] or hid in ("antigravity", "claude_code", "local_metal")]
    return {
        "status": "ok",
        "updated_at": round(now, 3),
        "ram": _probe_ram(ram_info),
        "antigravity_available": is_antigravity_available(probe_processes=False),
        "active_thread_id": active_thread_id,
        "active_harness_id": active_harness_id,
        "active_reason": active_reason,
        "running_thread_ids": sync_info["running_thread_ids"],
        "running_count": sync_info["running_count"],
        "thread_sync": sync_info,
        "harnesses": harnesses,
        "cards": final_cards,
        "active_leaks": active_leaks,
        "today_savings": today_savings,
        "earlier_today": get_earlier_today_entries(data_dir=data_dir, now_ts=now, limit=40),
        "earlier_today_features": get_earlier_today_features(data_dir=data_dir, now_ts=now),
    }
