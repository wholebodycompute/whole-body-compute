"""Copy-click outcome tracking and adaptive threshold tuning for Daily Active Coach."""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from whole_body_compute.finops.spend_categories import _is_overkill_model

from .key_area import normalize_repo_path, resolve_coach_data_dir, set_key_area_override

_WATCH_WINDOW_SEC = 1800.0
_REPO_SNOOZE_WINDOW_SEC = 7 * 86400.0
_WATCH_MAX_TURNS = 3
_RECIPES = ("drift", "blind", "sunk", "file_collision", "overkill", "workflow_toil", "arch_friction")
_RECIPE_LABELS = {
    "drift": "Drift Spiral",
    "blind": "Blind Build",
    "sunk": "Sunk-Cost Loop",
    "file_collision": "File Collision",
    "overkill": "Model Overkill",
    "workflow_toil": "Workflow Toil",
    "arch_friction": "Architecture Friction",
}
_LOCK = threading.Lock()


def _is_repo_recipe(recipe: str, session_id: str) -> bool:
    return recipe in ("workflow_toil", "arch_friction") or session_id.startswith("repo:")


def _events_path(data_dir: str | Path | None = None) -> Path:
    return resolve_coach_data_dir(data_dir) / "coach_events.jsonl"


def _watches_path(data_dir: str | Path | None = None) -> Path:
    return resolve_coach_data_dir(data_dir) / "coach_watches.json"


def _iso_utc(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_watches_state(data_dir: str | Path | None = None) -> dict[str, Any]:
    path = _watches_path(data_dir)
    empty: dict[str, Any] = {"watches": {}, "snoozes": {}}
    if path.is_symlink() or not path.is_file():
        return empty
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if not isinstance(loaded, dict):
        return empty
    return {
        "watches": dict(loaded["watches"]) if isinstance(loaded.get("watches"), dict) else {},
        "snoozes": dict(loaded["snoozes"]) if isinstance(loaded.get("snoozes"), dict) else {},
    }


def _save_watches_state(state: dict[str, Any], data_dir: str | Path | None = None) -> None:
    path = _watches_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    replaced = False
    try:
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        replaced = True
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp.unlink()


def _log_event(
    data_dir: str | Path | None,
    event_id: str,
    now: float,
    session_id: str,
    recipe: str,
    state: str,
    outcome: str,
    *,
    harness: str = "",
    summary: str = "",
    **extra: Any,
) -> None:
    path = _events_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "event_id": event_id,
        "ts": _iso_utc(now),
        "ts_epoch": round(now, 3),
        "session_id": session_id,
        "harness": harness,
        "recipe": recipe,
        "state": state,
        "outcome": outcome,
        **({"summary": summary} if summary else {}),
        **extra,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def _read_events(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    path = _events_path(data_dir)
    if path.is_symlink() or not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                s = raw.strip()
                if s.startswith("{"):
                    with contextlib.suppress(json.JSONDecodeError):
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            events.append(obj)
    except OSError:
        return []
    return events


def _split_card_id(card_id: str, recipe: str, session_id: str) -> tuple[str, str]:
    r, s = str(recipe or "").strip(), str(session_id or "").strip()
    if ":" in str(card_id or "") and (not r or not s):
        head, tail = str(card_id).split(":", 1)
        r, s = r or head, s or tail
    return r, s


def record_offered(
    card: dict[str, Any], baseline: dict[str, Any], *, data_dir: str | Path | None = None, now_ts: float | None = None
) -> str:
    """Record card offer deduplicated per `(session_id, recipe, epoch)`."""
    now = float(now_ts if now_ts is not None else time.time())
    recipe, session_id = str(card.get("recipe") or ""), str(card.get("thread_id") or "")
    card_id = str(card.get("id") or f"{recipe}:{session_id}")
    epoch = int(baseline.get("compaction_count") or 0)
    harness = str(card.get("harness_id") or "")

    with _LOCK:
        state = _load_watches_state(data_dir)
        existing = state["watches"].get(card_id)
        if (
            isinstance(existing, dict)
            and existing.get("state") in ("offered", "watching")
            and (existing.get("state") == "watching" or int(existing.get("epoch", -1)) == epoch)
        ):
            return str(existing.get("event_id") or "")

        event_id = uuid.uuid4().hex[:8]
        state["watches"][card_id] = {
            "event_id": event_id, "card_id": card_id, "session_id": session_id, "harness": harness, "recipe": recipe,
            "title": str(card.get("title") or ""), "target": str(card.get("target") or session_id),
            "state": "offered", "epoch": epoch, "stack_size": int(card.get("stack_size") or 3), "offered_ts": now, "baseline": dict(baseline),
        }
        _save_watches_state(state, data_dir)
        _log_event(data_dir, event_id, now, session_id, recipe, "offered", "offered", harness=harness, epoch=epoch, baseline=dict(baseline))
        return event_id


def record_daily_coach_action(
    action: str, card_id: str, *, session_id: str = "", recipe: str = "", file_path: str = "",
    harness: str = "", target: str = "", title: str = "", stack_size: int = 3,
    linked_conversation_id: str = "", link_source: str = "", override_kind: str = "",
    workspace_root: str | Path | None = None, data_dir: str | Path | None = None, now_ts: float | None = None,
) -> dict[str, Any]:
    """Handle `copy`, `start_chat`, `open_thread`, `ignore`, `not_key_area`, `ignore_split`, `undo_ignore`, and `undo_override` actions."""
    act = str(action or "").strip().lower()
    now = float(now_ts if now_ts is not None else time.time())
    eff_recipe, eff_session = _split_card_id(card_id, recipe, session_id)
    eff_card_id = card_id or f"{eff_recipe}:{eff_session}"
    r_label = _RECIPE_LABELS.get(eff_recipe, eff_recipe or "Coach")

    if act not in (
        "copy", "start_chat", "open_thread", "ignore", "done",
        "not_key_area", "ignore_split", "undo_ignore", "undo_override",
    ):
        return {"status": "error", "error": f"Unknown coach action: {action}"}

    if act == "undo_override":
        norm = normalize_repo_path(file_path, workspace_root=workspace_root) if file_path else ""
        if not norm:
            return {"status": "error", "error": "file_path is required for undo_override"}
        clear_kind = "clear_ignore_split" if str(override_kind or "").strip().lower() == "ignore_split" else "clear"
        set_key_area_override(norm, kind=clear_kind, workspace_root=workspace_root, data_dir=data_dir)
        with _LOCK:
            short_f = Path(norm).name
            summary = (
                f"Restored split hint on {short_f}"
                if clear_kind == "clear_ignore_split"
                else f"Restored key-area signal on {short_f}"
            )
            _log_event(
                data_dir, uuid.uuid4().hex[:8], now, eff_session, eff_recipe, "undone", "undo_override",
                harness=harness, summary=summary, file_path=norm, target=target or eff_session,
                override_kind=str(override_kind or "").strip().lower(),
            )
        return {"status": "ok", "action": act, "file_path": norm, "card_id": eff_card_id}

    if act == "undo_ignore":
        with _LOCK:
            state = _load_watches_state(data_dir)
            snoozes = state["snoozes"]
            removed = snoozes.pop(eff_card_id, None)
            if removed is None and eff_recipe and eff_session:
                alt_key = f"{eff_recipe}:{eff_session}"
                if alt_key != eff_card_id:
                    removed = snoozes.pop(alt_key, None)
            if removed is not None:
                _save_watches_state(state, data_dir)
            eff_target = target or eff_session or eff_card_id
            summary = f"Restored {r_label} on {eff_target}"
            _log_event(
                data_dir, uuid.uuid4().hex[:8], now, eff_session, eff_recipe, "undone", "undo_ignore",
                harness=harness, summary=summary, target=eff_target, card_id=eff_card_id,
            )
        return {
            "status": "ok",
            "action": act,
            "card_id": eff_card_id,
            "cleared": removed is not None,
        }

    if act in ("not_key_area", "ignore_split"):
        norm = normalize_repo_path(file_path, workspace_root=workspace_root) if file_path else ""
        if not norm:
            return {"status": "error", "error": f"file_path is required for {act}"}
        set_key_area_override(norm, kind=act, workspace_root=workspace_root, data_dir=data_dir)
        with _LOCK:
            state = _load_watches_state(data_dir)
            watch = state["watches"].pop(eff_card_id, None) if act == "not_key_area" else state["watches"].get(eff_card_id)
            if act == "not_key_area":
                _save_watches_state(state, data_dir)
            eff_target = target or (watch.get("target") if isinstance(watch, dict) else eff_session)
            eff_harness = harness or (watch.get("harness", "") if isinstance(watch, dict) else "")
            short_f = Path(norm).name
            summary = f"Marked {short_f} not a key area" if act == "not_key_area" else f"Ignored split hint on {short_f}"
            _log_event(
                data_dir, uuid.uuid4().hex[:8], now, eff_session, eff_recipe, "override", act,
                harness=eff_harness, summary=summary, file_path=norm, target=eff_target,
            )
        return {"status": "ok", "action": act, "file_path": norm, "card_id": eff_card_id}

    with _LOCK:
        state = _load_watches_state(data_dir)
        watches, snoozes = state["watches"], state["snoozes"]
        watch = watches.get(eff_card_id)
        if not isinstance(watch, dict):
            watch = {
                "event_id": uuid.uuid4().hex[:8], "card_id": eff_card_id, "session_id": eff_session,
                "harness": harness, "recipe": eff_recipe, "title": title, "target": target or eff_session,
                "state": "offered", "epoch": 0, "stack_size": int(stack_size), "offered_ts": now, "baseline": {},
            }

        eff_target = target or str(watch.get("target") or eff_session)
        eff_harness = harness or str(watch.get("harness") or "")
        event_id = str(watch.get("event_id") or uuid.uuid4().hex[:8])
        window_sec = _REPO_SNOOZE_WINDOW_SEC if _is_repo_recipe(eff_recipe, eff_session) else _WATCH_WINDOW_SEC

        if act in ("copy", "start_chat", "open_thread"):
            baseline = watch.get("baseline") if isinstance(watch.get("baseline"), dict) else {}
            linked_cid = str(linked_conversation_id or "").strip()
            eff_link_source = str(link_source or "").strip()
            watch["state"] = "watching"
            watch["watch_started_ts"] = now
            watch["expires_at"] = now + window_sec
            watch["baseline_turns"] = int(baseline["turns"]) if "turns" in baseline else None
            watch["remaining_turns"] = _WATCH_MAX_TURNS
            if linked_cid:
                watch["linked_conversation_id"] = linked_cid
            if eff_link_source:
                watch["link_source"] = eff_link_source
            watches[eff_card_id] = watch
            snoozes.pop(eff_card_id, None)
            _save_watches_state(state, data_dir)
            if act == "open_thread":
                summary = f"Opened thread for {r_label} on {eff_target}"
            elif act == "start_chat" and linked_cid:
                summary = f"Sent {r_label} on {eff_target} to Antigravity"
            else:
                summary = f"Watching {r_label} on {eff_target}"
            extra_event: dict[str, Any] = {}
            if linked_cid:
                extra_event["linked_conversation_id"] = linked_cid
            if eff_link_source:
                extra_event["link_source"] = eff_link_source
            _log_event(
                data_dir, event_id, now, eff_session, eff_recipe, "applied", "watching",
                harness=eff_harness, summary=summary, target=eff_target, **extra_event,
            )
            result: dict[str, Any] = {
                "status": "ok", "action": act, "watch_state": "watching",
                "card_id": eff_card_id, "event_id": event_id, "expires_at": watch["expires_at"],
            }
            if linked_cid:
                result["linked_conversation_id"] = linked_cid
            if eff_link_source:
                result["link_source"] = eff_link_source
            return result

        eff_stack = max(int(stack_size), int(watch.get("stack_size") or 3))
        watches.pop(eff_card_id, None)
        if act == "done":
            done_window_sec = 30 * 86400.0
            snoozes[eff_card_id] = {
                "snoozed_at": now, "expires_at": now + done_window_sec, "stack_size": eff_stack,
                "session_id": eff_session, "recipe": eff_recipe, "escalated": False, "resolved": True,
            }
            _save_watches_state(state, data_dir)
            _log_event(
                data_dir, event_id, now, eff_session, eff_recipe, "done", "done",
                harness=eff_harness, summary=f"Marked {r_label} done on {eff_target}",
                reverted=False, failure_escalation=False, stack_size=eff_stack, target=eff_target,
            )
            return {"status": "ok", "action": "done", "card_id": eff_card_id, "snoozed_until": now + done_window_sec}
        snoozes[eff_card_id] = {
            "snoozed_at": now, "expires_at": now + window_sec, "stack_size": eff_stack,
            "session_id": eff_session, "recipe": eff_recipe, "escalated": False,
        }
        _save_watches_state(state, data_dir)
        _log_event(
            data_dir, event_id, now, eff_session, eff_recipe, "ignored", "ignored",
            harness=eff_harness, summary=f"Ignored {r_label} on {eff_target}",
            reverted=False, failure_escalation=False, stack_size=eff_stack, target=eff_target,
        )
        return {"status": "ok", "action": "ignore", "card_id": eff_card_id, "snoozed_until": now + window_sec}


def is_snoozed(session_id: str, recipe: str, stack_size: int, *, data_dir: str | Path | None = None, now_ts: float | None = None) -> bool:
    """Return True while a `(session_id, recipe)` snooze watermark suppresses the card."""
    now = float(now_ts if now_ts is not None else time.time())
    snooze = _load_watches_state(data_dir)["snoozes"].get(f"{recipe}:{session_id}")
    if not isinstance(snooze, dict) or now >= float(snooze.get("expires_at") or 0.0):
        return False
    return int(stack_size) <= int(snooze.get("stack_size") or 3)


def get_repo_applied_cutoffs(
    *, data_dir: str | Path | None = None, now_ts: float | None = None
) -> dict[str, float]:
    """Return `{card_id: applied_ts}` cutoffs for repo-level cards marked `applied`/`watching` within 7d."""
    now = float(now_ts if now_ts is not None else time.time())
    earliest = now - _REPO_SNOOZE_WINDOW_SEC
    cutoffs: dict[str, float] = {}
    state = _load_watches_state(data_dir)
    for cid, watch in state["watches"].items():
        if not isinstance(watch, dict) or watch.get("state") != "watching":
            continue
        recipe = str(watch.get("recipe") or "")
        sess_id = str(watch.get("session_id") or "")
        if not _is_repo_recipe(recipe, sess_id):
            continue
        started = float(watch.get("watch_started_ts") or 0.0)
        expires = float(watch.get("expires_at") or (started + _REPO_SNOOZE_WINDOW_SEC))
        if started > 0.0 and started >= earliest and now < expires:
            cutoffs[cid] = max(cutoffs.get(cid, 0.0), started)
    for ev in _read_events(data_dir):
        if ev.get("state") != "applied":
            continue
        recipe = str(ev.get("recipe") or "")
        sess_id = str(ev.get("session_id") or "")
        if not _is_repo_recipe(recipe, sess_id):
            continue
        ts = float(ev.get("ts_epoch") or 0.0)
        if ts > 0.0 and ts >= earliest and ts <= now:
            cid = f"{recipe}:{sess_id}"
            cutoffs[cid] = max(cutoffs.get(cid, 0.0), ts)
    return cutoffs


def _score_watch_outcome(recipe: str, watch: dict[str, Any], session: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    baseline = watch.get("baseline") if isinstance(watch.get("baseline"), dict) else {}
    target = str(watch.get("target") or session.get("name") or session.get("id") or "")
    r_label = _RECIPE_LABELS.get(recipe, recipe)
    watch_started = float(watch.get("watch_started_ts") or 0.0)
    turns_delta = max(0, int(session.get("turns") or 0) - int(watch.get("baseline_turns") or 0))

    if recipe == "drift":
        base_ctx, cur_ctx = int(baseline.get("ctx_pct") or 0), int(session.get("ctx_pct") or 0)
        ctx_drop = base_ctx - cur_ctx
        compaction_up = int(session.get("compaction_count") or 0) > int(baseline.get("compaction_count") or 0)
        base_dirty, cur_dirty = int(baseline.get("uncommitted_files") or 0), int(session.get("uncommitted_files") or 0)
        committed = base_dirty > 0 and cur_dirty == 0
        improved = ctx_drop >= 30 or compaction_up or bool(session.get("flushed")) or committed
        reason = f"-{ctx_drop}% context" if ctx_drop >= 30 else ("clean commit" if committed else "context reset")
        return improved, {"ctx_pct": -ctx_drop, "uncommitted_files": cur_dirty - base_dirty, "reverted": False}, f"Cleared {r_label} on {target} ({reason})"

    if recipe == "blind":
        base_plan, cur_plan = bool(baseline.get("has_plan")), bool(session.get("has_plan"))
        test_ts, edit_ts = float(session.get("last_test_pass_ts") or 0.0), float(session.get("last_edit_ts") or 0.0)
        tested = test_ts >= watch_started and test_ts >= edit_ts
        improved = (not base_plan and cur_plan) or tested
        reason = "plan added" if (not base_plan and cur_plan) else "tests passed"
        return improved, {"has_plan": cur_plan, "tested": tested, "reverted": False}, f"Cleared {r_label} on {target} ({reason})"

    if recipe == "file_collision":
        base_files = list(baseline.get("colliding_files") or [])
        cur_files = list(session.get("colliding_files") or [])
        improved = bool(base_files) and not cur_files
        return improved, {"colliding_files": len(cur_files) - len(base_files), "reverted": False}, f"Cleared {r_label} on {target} (overlap resolved)"

    if recipe == "overkill":
        base_model = str(baseline.get("model") or "").strip()
        cur_model = str(session.get("model") or "").strip()
        improved = bool(cur_model) and not _is_overkill_model(cur_model)
        if base_model and _is_overkill_model(base_model):
            improved = improved and cur_model != base_model
        reason = f"switched to {cur_model}" if improved else "still on overkill model"
        return (
            improved,
            {"from_model": base_model, "to_model": cur_model, "reverted": False},
            f"Cleared {r_label} on {target} ({reason})",
        )

    if recipe in ("workflow_toil", "arch_friction"):
        base_share = float(baseline.get("spend_share_pct") or 0.0)
        cur_share = float(session.get("spend_share_pct") or 0.0)
        base_stack = int(baseline.get("stack_size") or 0)
        cur_stack = int(session.get("stack_size") if session.get("stack_size") is not None else base_stack)
        base_lines = int(baseline.get("file_lines") or 0)
        cur_lines = int(session.get("file_lines") or 0)
        split_improved = base_lines > 750 and 0 < cur_lines <= 750
        share_drop = (base_share - cur_share) >= 5.0
        stack_cleared = base_stack >= 3 and cur_stack < 3
        improved = bool(session.get("resolved")) or split_improved or share_drop or stack_cleared
        reason = "file split <=750L" if split_improved else ("spend share dropped" if share_drop else ("friction signals cleared" if stack_cleared else "workflow resolved"))
        return improved, {"spend_share_pct": round(cur_share - base_share, 2), "stack_size": cur_stack, "reverted": False}, f"Cleared {r_label} on {target} ({reason})"

    cur_streak, cur_qa = int(session.get("fix_loop_fail_streak") or 0), int(session.get("qa_fail_count") or 0)
    base_streak = int(baseline.get("retry_streak") or 0)
    improved = cur_streak == 0 and cur_qa == 0 and (turns_delta >= 1 or base_streak > 0)
    return improved, {"retry_streak": cur_streak - base_streak, "reverted": False}, f"Cleared {r_label} on {target} (streak reset)"


def evaluate_active_watches(
    current_sessions: dict[str, dict[str, Any]] | list[dict[str, Any]], *, data_dir: str | Path | None = None, now_ts: float | None = None
) -> dict[str, str]:
    """Evaluate active `watching` threads and snooze escalations; return `{session_id: 'watching'}`."""
    now = float(now_ts if now_ts is not None else time.time())
    sess_map = (
        {str(s["id"]): s for s in current_sessions if isinstance(s, dict) and s.get("id")}
        if isinstance(current_sessions, list)
        else dict(current_sessions)
    )
    watching_sessions: dict[str, str] = {}

    with _LOCK:
        state = _load_watches_state(data_dir)
        watches, snoozes = state["watches"], state["snoozes"]
        changed = False

        for skey, snz in list(snoozes.items()):
            if not isinstance(snz, dict):
                continue
            if now >= float(snz.get("expires_at") or 0.0):
                snoozes.pop(skey, None)
                changed = True
                continue
            sid = str(snz.get("session_id") or "")
            sess = sess_map.get(sid)
            if sess and not snz.get("escalated") and (bool(sess.get("reverted")) or int(sess.get("fix_loop_fail_streak") or 0) >= 3):
                snz["escalated"] = True
                changed = True
                _log_event(
                    data_dir, uuid.uuid4().hex[:8], now, sid, str(snz.get("recipe") or ""),
                    "escalation", "failure_escalation", reverted=True, failure_escalation=True,
                    summary=f"Failure escalated after ignored warning on {sess.get('name', sid)}",
                )

        for card_id, watch in list(watches.items()):
            if not isinstance(watch, dict) or watch.get("state") != "watching":
                continue
            sid, recipe = str(watch.get("session_id") or ""), str(watch.get("recipe") or "")
            expires_at = float(watch.get("expires_at") or 0.0)
            ev_id = str(watch.get("event_id") or uuid.uuid4().hex[:8])
            harness = str(watch.get("harness") or "")
            sess = sess_map.get(sid)
            if sess is None:
                if now >= expires_at:
                    watches.pop(card_id, None)
                    changed = True
                    _log_event(
                        data_dir, ev_id, now, sid, recipe, "closed", "unimproved",
                        harness=harness, reverted=False,
                        summary=f"{_RECIPE_LABELS.get(recipe, recipe)} expired on {watch.get('target', sid)}",
                    )
                else:
                    watching_sessions[sid] = "watching"
                continue

            if watch.get("baseline_turns") is None:
                watch["baseline_turns"] = int(sess.get("turns") or 0)
                changed = True
            turns_delta = max(0, int(sess.get("turns") or 0) - int(watch.get("baseline_turns") or 0))
            improved, delta, summary = _score_watch_outcome(recipe, watch, sess)
            if improved or now >= expires_at or (not _is_repo_recipe(recipe, sid) and turns_delta >= _WATCH_MAX_TURNS):
                watches.pop(card_id, None)
                changed = True
                outcome = "improved" if improved else "unimproved"
                msg = summary if improved else f"{_RECIPE_LABELS.get(recipe, recipe)} unchanged on {watch.get('target', sid)}"
                _log_event(
                    data_dir, ev_id, now, sid, recipe, "closed", outcome,
                    harness=harness, summary=msg, baseline=watch.get("baseline", {}), delta=delta, reverted=False,
                )
            else:
                rem = max(0, _WATCH_MAX_TURNS - turns_delta)
                if watch.get("remaining_turns") != rem:
                    watch["remaining_turns"] = rem
                    changed = True
                watching_sessions[sid] = "watching"

        if changed:
            _save_watches_state(state, data_dir)

    return watching_sessions


def get_recipe_threshold_offsets(*, data_dir: str | Path | None = None) -> dict[str, int]:
    """Increment threshold by +1 if last 5 closed decisions are clean `ignored`."""
    closed_by_recipe: dict[str, list[dict[str, Any]]] = {r: [] for r in _RECIPES}
    escalated_pairs: set[tuple[str, str]] = set()

    for ev in _read_events(data_dir):
        recipe, sid, outcome = str(ev.get("recipe") or ""), str(ev.get("session_id") or ""), str(ev.get("outcome") or "")
        if recipe not in closed_by_recipe:
            continue
        if outcome == "failure_escalation" or ev.get("reverted") or ev.get("failure_escalation"):
            escalated_pairs.add((sid, recipe))
        if outcome in ("improved", "unimproved", "ignored"):
            closed_by_recipe[recipe].append(ev)

    offsets: dict[str, int] = {}
    for recipe, closed in closed_by_recipe.items():
        trailing = 0
        for ev in reversed(closed):
            sid = str(ev.get("session_id") or "")
            if (
                ev.get("outcome") == "ignored" and not ev.get("reverted")
                and not ev.get("failure_escalation") and (sid, recipe) not in escalated_pairs
            ):
                trailing += 1
            else:
                break
        offsets[recipe] = min(2, trailing // 5)
    return offsets


def _resolve_feature_db_path(
    data_dir: str | Path | None = None, db_path: str | Path | None = None
) -> Path | None:
    """Resolve `dot_memory.db` safely without leaking host commits into isolated test dirs."""
    if db_path is not None:
        p = Path(db_path)
        return p if p.exists() else None
    if data_dir is not None:
        p = Path(data_dir) / "dot_memory.db"
        return p if p.exists() else None
    p = resolve_coach_data_dir(None) / "dot_memory.db"
    return p if p.exists() else None


def _parse_iso_epoch(raw: str) -> float:
    text = str(raw or "").strip()
    if not text:
        return 0.0
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


def _feature_events_columns(conn: sqlite3.Connection) -> set[str]:
    """Return available column names on `feature_events` for schema-safe read-only queries."""
    try:
        rows = conn.execute("PRAGMA table_info(feature_events)").fetchall()
    except sqlite3.Error:
        return set()
    return {str(r[1]) for r in rows if len(r) > 1}


def _read_feature_commits_today(
    *,
    day_start: float,
    data_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Read same-day `source_kind='commit'` rows from `feature_events` (best-effort)."""
    resolved = _resolve_feature_db_path(data_dir=data_dir, db_path=db_path)
    if resolved is None:
        return []
    cutoff_iso = datetime.datetime.fromtimestamp(
        day_start, tz=datetime.timezone.utc
    ).isoformat()
    try:
        with contextlib.closing(sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=0.5)) as conn:
            conn.row_factory = sqlite3.Row
            cols = _feature_events_columns(conn)
            cost_expr = "cost_usd" if "cost_usd" in cols else "0.0"
            offload_expr = "local_offloads" if "local_offloads" in cols else "0"
            bbb_expr = "bbb_intercepts" if "bbb_intercepts" in cols else "0"
            rows = conn.execute(
                f"""
                SELECT
                    feature_key,
                    source_id,
                    summary,
                    tokens_saved,
                    cost_saved_usd,
                    {cost_expr} AS cost_usd,
                    {offload_expr} AS local_offloads,
                    {bbb_expr} AS bbb_intercepts,
                    created_at
                FROM feature_events
                WHERE source_kind = 'commit' AND created_at >= ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (cutoff_iso, max(1, int(limit))),
            ).fetchall()
    except (sqlite3.Error, OSError):
        return []
    out: list[dict[str, Any]] = []
    for row in rows:
        ts_ep = _parse_iso_epoch(str(row["created_at"] or ""))
        if ts_ep < day_start:
            continue
        summary = str(row["summary"] or "").strip()
        if not summary:
            continue
        sha = str(row["source_id"] or "").strip()[:7]
        out.append({
            "_ts": ts_ep,
            "time": datetime.datetime.fromtimestamp(ts_ep).strftime("%H:%M"),
            "text": summary,
            "kind": "commit",
            "feature": str(row["feature_key"] or "").strip() or "general",
            "sha": sha,
            "tokens_saved": int(row["tokens_saved"] or 0),
            "cost_usd": round(float(row["cost_usd"] or 0.0), 4),
            "cost_saved_usd": round(float(row["cost_saved_usd"] or 0.0), 4),
            "local_offloads": int(row["local_offloads"] or 0),
            "bbb_intercepts": int(row["bbb_intercepts"] or 0),
        })
    return out


_GENERIC_JOIN_BASENAMES = frozenset(
    {
        "__init__.py",
        "__main__.py",
        "index.html",
        "readme.md",
        "skill.md",
        "agents.md",
        "changelog.md",
        "pyproject.toml",
        "conftest.py",
        "utils.py",
        "helpers.py",
        "constants.py",
        "config.py",
        "types.py",
        "models.py",
        "main.py",
        "app.py",
    }
)


def _estimate_shield_tokens_usd(tokens: int, model_name: str = "") -> float:
    tok = max(0, int(tokens or 0))
    if tok == 0:
        return 0.0
    try:
        from whole_body_compute.onboarding.pro_loader import load_pro_features_module

        feat_mod = load_pro_features_module()
        if feat_mod is None:
            return round((tok / 1_000_000.0) * 3.0, 6)
        return float(feat_mod._estimate_token_cost_usd(tok, model_name))
    except Exception:  # noqa: BLE001
        return round((tok / 1_000_000.0) * 3.0, 6)


def _enrich_unlinked_features_from_shield(
    conn: sqlite3.Connection,
    items: list[dict[str, Any]],
    *,
    day_start: float,
    cutoff_iso: str,
    cols: set[str],
) -> None:
    """Join unlinked commit-only feature rows to real `shield_savings_ledger` targets.

    Matches committed file basenames from `feature_events.meta_json.files` against
    same-day `shield_savings_ledger.target` rows with `tokens_saved > 0`, splitting
    shared hits evenly across matching features so nothing is double-counted.
    """
    if "meta_json" not in cols or not items:
        return
    unlinked_by_key = {
        str(it["feature"]): it
        for it in items
        if int(it.get("commits") or 0) > 0
        and int(it.get("tokens_saved") or 0) == 0
        and float(it.get("cost_saved_usd") or 0.0) == 0.0
    }
    if not unlinked_by_key:
        return
    try:
        has_shield = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shield_savings_ledger'"
        ).fetchone()
        if not has_shield:
            return
        commit_rows = conn.execute(
            """
            SELECT feature_key, meta_json
            FROM feature_events
            WHERE source_kind = 'commit' AND created_at >= ?
            """,
            (cutoff_iso,),
        ).fetchall()
    except sqlite3.Error:
        return

    feat_basenames: dict[str, set[str]] = {}
    for cr in commit_rows:
        fkey = str(cr["feature_key"] or "").strip() or "general"
        if fkey not in unlinked_by_key:
            continue
        try:
            meta = json.loads(cr["meta_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict):
            continue
        bns = feat_basenames.setdefault(fkey, set())
        for fp in meta.get("files") or []:
            bn = Path(str(fp)).name.lower()
            if len(bn) >= 5 and bn not in _GENERIC_JOIN_BASENAMES:
                bns.add(bn)
    if not feat_basenames:
        return

    try:
        shield_rows = conn.execute(
            """
            SELECT target, tokens_saved, model_name
            FROM shield_savings_ledger
            WHERE timestamp >= ? AND tokens_saved > 0 AND target IS NOT NULL
            """,
            (day_start,),
        ).fetchall()
    except sqlite3.Error:
        return

    add_tok: dict[str, int] = {}
    add_usd: dict[str, float] = {}
    add_events: dict[str, int] = {}
    for sh in shield_rows:
        tgt = str(sh["target"] or "").lower()
        if not tgt:
            continue
        hits = [fk for fk, bns in feat_basenames.items() if any(bn in tgt for bn in bns)]
        if not hits:
            continue
        tok = int(sh["tokens_saved"] or 0)
        usd = _estimate_shield_tokens_usd(tok, str(sh["model_name"] or ""))
        share_tok = tok // len(hits)
        share_usd = usd / len(hits)
        for fk in hits:
            add_tok[fk] = add_tok.get(fk, 0) + share_tok
            add_usd[fk] = add_usd.get(fk, 0.0) + share_usd
            add_events[fk] = add_events.get(fk, 0) + 1

    for fk, item in unlinked_by_key.items():
        tok = add_tok.get(fk, 0)
        ev_cnt = add_events.get(fk, 0)
        if tok <= 0 or ev_cnt <= 0:
            continue
        item["tokens_saved"] = tok
        item["cost_saved_usd"] = round(add_usd.get(fk, 0.0), 4)
        item["bbb_intercepts"] = int(item.get("bbb_intercepts") or 0) + ev_cnt
        item["events"] = int(item.get("events") or 0) + ev_cnt
        item["savings_source"] = "shield_file_join"


def get_earlier_today_features(
    *,
    data_dir: str | Path | None = None,
    now_ts: float | None = None,
    limit: int = 20,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return same-day feature rollups (commit count + cost/savings/offloads/BBB metrics) sorted by activity."""
    resolved = _resolve_feature_db_path(data_dir=data_dir, db_path=db_path)
    if resolved is None:
        return []
    now = float(now_ts if now_ts is not None else time.time())
    day_start = datetime.datetime.combine(
        datetime.datetime.fromtimestamp(now).date(), datetime.time.min
    ).timestamp()
    cutoff_iso = datetime.datetime.fromtimestamp(
        day_start, tz=datetime.timezone.utc
    ).isoformat()
    try:
        with contextlib.closing(sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=0.5)) as conn:
            conn.row_factory = sqlite3.Row
            cols = _feature_events_columns(conn)
            cost_expr = "cost_usd" if "cost_usd" in cols else "0.0"
            offload_expr = "local_offloads" if "local_offloads" in cols else "0"
            bbb_expr = "bbb_intercepts" if "bbb_intercepts" in cols else "0"
            meta_expr = "meta_json" if "meta_json" in cols else "'{}'"
            raw_rows = conn.execute(
                f"""
                SELECT
                    feature_key,
                    source_kind,
                    source_id,
                    COALESCE(tokens_saved, 0) AS tokens_saved,
                    COALESCE({cost_expr}, 0.0) AS cost_usd,
                    COALESCE(cost_saved_usd, 0.0) AS cost_saved_usd,
                    COALESCE({offload_expr}, 0) AS local_offloads,
                    COALESCE({bbb_expr}, 0) AS bbb_intercepts,
                    {meta_expr} AS meta_json
                FROM feature_events
                WHERE created_at >= ?
                """,
                (cutoff_iso,),
            ).fetchall()
            # Deduplicate `thread` vs `flush` rows belonging to the same conversation so a
            # flushed thread's cumulative savings are not counted twice under two feature keys.
            import json as _json

            best_by_conv: dict[str, tuple[tuple[int, int], sqlite3.Row]] = {}
            kept_rows: list[sqlite3.Row] = []
            for r in raw_rows:
                sk = str(r["source_kind"] or "").strip()
                if sk in ("thread", "flush"):
                    conv_key = ""
                    if sk == "thread":
                        conv_key = str(r["source_id"] or "").strip()
                    else:
                        raw_meta = r["meta_json"]
                        if raw_meta:
                            try:
                                meta_obj = _json.loads(str(raw_meta))
                                if isinstance(meta_obj, dict):
                                    conv_key = str(meta_obj.get("conv_id") or "").strip()
                            except (TypeError, ValueError):
                                conv_key = ""
                    if conv_key:
                        rank = (int(r["tokens_saved"] or 0), 1 if sk == "flush" else 0)
                        prev = best_by_conv.get(conv_key)
                        if prev is None or rank > prev[0]:
                            best_by_conv[conv_key] = (rank, r)
                        continue
                kept_rows.append(r)
            for _rank, r in best_by_conv.values():
                kept_rows.append(r)

            agg: dict[str, dict[str, Any]] = {}
            for r in kept_rows:
                fk = str(r["feature_key"] or "").strip() or "general"
                bucket = agg.setdefault(
                    fk,
                    {
                        "feature": fk,
                        "commits": 0,
                        "events": 0,
                        "tokens_saved": 0,
                        "cost_usd": 0.0,
                        "cost_saved_usd": 0.0,
                        "local_offloads": 0,
                        "bbb_intercepts": 0,
                    },
                )
                if str(r["source_kind"] or "").strip() == "commit":
                    bucket["commits"] += 1
                bucket["events"] += 1
                bucket["tokens_saved"] += int(r["tokens_saved"] or 0)
                bucket["cost_usd"] += float(r["cost_usd"] or 0.0)
                bucket["cost_saved_usd"] += float(r["cost_saved_usd"] or 0.0)
                bucket["local_offloads"] += int(r["local_offloads"] or 0)
                bucket["bbb_intercepts"] += int(r["bbb_intercepts"] or 0)

            items = [
                {
                    "feature": v["feature"],
                    "commits": v["commits"],
                    "events": v["events"],
                    "tokens_saved": v["tokens_saved"],
                    "cost_usd": round(v["cost_usd"], 4),
                    "cost_saved_usd": round(v["cost_saved_usd"], 4),
                    "local_offloads": v["local_offloads"],
                    "bbb_intercepts": v["bbb_intercepts"],
                }
                for v in agg.values()
                if v["commits"] > 0 or v["tokens_saved"] > 0
            ]
            items.sort(
                key=lambda r: (
                    0 if int(r["commits"]) > 0 else 1,
                    -float(r["cost_saved_usd"]),
                    -int(r["tokens_saved"]),
                    -int(r["commits"]),
                    str(r["feature"]),
                )
            )
            items = items[: max(1, int(limit))]
            _enrich_unlinked_features_from_shield(
                conn,
                items,
                day_start=day_start,
                cutoff_iso=cutoff_iso,
                cols=cols,
            )
    except (sqlite3.Error, OSError):
        return []
    items.sort(
        key=lambda r: (
            0 if int(r["commits"]) > 0 else 1,
            -float(r["cost_saved_usd"]),
            -int(r["tokens_saved"]),
            -int(r["commits"]),
            str(r["feature"]),
        )
    )
    return items


def get_earlier_today_entries(
    *,
    data_dir: str | Path | None = None,
    now_ts: float | None = None,
    limit: int = 40,
    include_commits: bool = True,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return formatted same-day coach outcomes (with live watch/snooze state) and feature commits newest-first."""
    now = float(now_ts if now_ts is not None else time.time())
    day_start = datetime.datetime.combine(datetime.datetime.fromtimestamp(now).date(), datetime.time.min).timestamp()
    watches_state = _load_watches_state(data_dir)
    active_watches_by_id: dict[str, dict[str, Any]] = {}
    active_watches_by_ev: dict[str, dict[str, Any]] = {}
    for cid, w in watches_state["watches"].items():
        if not isinstance(w, dict) or w.get("state") != "watching":
            continue
        expires_at = float(w.get("expires_at") or 0.0)
        if expires_at > 0.0 and now >= expires_at:
            continue
        active_watches_by_id[str(cid)] = w
        ev_id = str(w.get("event_id") or "")
        if ev_id:
            active_watches_by_ev[ev_id] = w

    active_snoozes_by_id: dict[str, dict[str, Any]] = {}
    for skey, snz in watches_state["snoozes"].items():
        if not isinstance(snz, dict):
            continue
        expires_at = float(snz.get("expires_at") or 0.0)
        if expires_at > 0.0 and now >= expires_at:
            continue
        active_snoozes_by_id[str(skey)] = snz

    entries: list[dict[str, Any]] = []
    seen_watch_cards: set[str] = set()
    undone_cards: set[str] = set()
    undone_files: set[tuple[str, str]] = set()
    undone_all_files: set[str] = set()

    for ev in reversed(_read_events(data_dir)):
        ts_ep = float(ev.get("ts_epoch") or 0.0)
        if ts_ep < day_start or ev.get("outcome") == "offered":
            continue
        summary = str(ev.get("summary") or "").strip()
        if not summary:
            continue
        ev_id = str(ev.get("event_id") or "")
        sess_id = str(ev.get("session_id") or "")
        recipe = str(ev.get("recipe") or "")
        state_val = str(ev.get("state") or "")
        outcome = str(ev.get("outcome") or "")
        card_id = str(ev.get("card_id") or (f"{recipe}:{sess_id}" if recipe and sess_id else ""))
        file_path = str(ev.get("file_path") or "")
        linked_cid = str(ev.get("linked_conversation_id") or "")

        if outcome == "undo_ignore" and card_id:
            undone_cards.add(card_id)
        if outcome == "undo_override" and file_path:
            ov_kind = str(ev.get("override_kind") or "").strip().lower()
            if ov_kind == "ignore_split":
                undone_files.add((file_path, "ignore_split"))
            else:
                undone_all_files.add(file_path)

        item: dict[str, Any] = {
            "_ts": ts_ep,
            "time": datetime.datetime.fromtimestamp(ts_ep).strftime("%H:%M"),
            "text": summary,
            "kind": "coach",
            "event_id": ev_id,
            "card_id": card_id,
            "session_id": sess_id,
            "recipe": recipe,
            "state": state_val,
            "outcome": outcome,
            "harness": str(ev.get("harness") or ""),
            "target": str(ev.get("target") or ""),
            "file_path": file_path,
            "linked_conversation_id": linked_cid,
        }
        if isinstance(ev.get("delta"), dict):
            item["delta"] = dict(ev["delta"])
        if ev.get("reverted") is not None:
            item["reverted"] = bool(ev.get("reverted"))
        if ev.get("failure_escalation") is not None:
            item["failure_escalation"] = bool(ev.get("failure_escalation"))
        if ev.get("link_source"):
            item["link_source"] = str(ev["link_source"])

        if outcome == "watching":
            live_w = (
                active_watches_by_ev.get(ev_id)
                if ev_id
                else (active_watches_by_id.get(card_id) if card_id else None)
            )
            if live_w is not None:
                seen_watch_cards.add(str(live_w.get("card_id") or card_id))
                item["watch_active"] = True
                item["remaining_turns"] = int(live_w.get("remaining_turns") if live_w.get("remaining_turns") is not None else _WATCH_MAX_TURNS)
                item["expires_at"] = float(live_w.get("expires_at") or 0.0)
                if not item["linked_conversation_id"] and live_w.get("linked_conversation_id"):
                    item["linked_conversation_id"] = str(live_w["linked_conversation_id"])
            else:
                item["watch_active"] = False
        elif outcome == "ignored" and card_id in active_snoozes_by_id and card_id not in undone_cards:
            snz = active_snoozes_by_id[card_id]
            item["snooze_active"] = True
            item["expires_at"] = float(snz.get("expires_at") or 0.0)
            item["escalated"] = bool(snz.get("escalated"))
        elif outcome == "ignored":
            item["snooze_active"] = False
        elif state_val == "override":
            item["override_active"] = bool(
                file_path
                and file_path not in undone_all_files
                and (file_path, outcome) not in undone_files
            )

        entries.append(item)

    # Surface any active watches in coach_watches.json that don't yet have a same-day watching event row
    for cid, w in active_watches_by_id.items():
        if cid in seen_watch_cards:
            continue
        started_ts = float(w.get("watch_started_ts") or w.get("offered_ts") or now)
        recipe = str(w.get("recipe") or "")
        sess_id = str(w.get("session_id") or "")
        target = str(w.get("target") or sess_id)
        r_label = _RECIPE_LABELS.get(recipe, recipe or "Coach")
        entries.append({
            "_ts": started_ts,
            "time": datetime.datetime.fromtimestamp(started_ts).strftime("%H:%M"),
            "text": f"Watching {r_label} on {target}",
            "kind": "coach",
            "event_id": str(w.get("event_id") or ""),
            "card_id": str(w.get("card_id") or cid),
            "session_id": sess_id,
            "recipe": recipe,
            "state": "applied",
            "outcome": "watching",
            "harness": str(w.get("harness") or ""),
            "target": target,
            "file_path": "",
            "linked_conversation_id": str(w.get("linked_conversation_id") or ""),
            **({"link_source": str(w["link_source"])} if w.get("link_source") else {}),
            "watch_active": True,
            "remaining_turns": int(w.get("remaining_turns") if w.get("remaining_turns") is not None else _WATCH_MAX_TURNS),
            "expires_at": float(w.get("expires_at") or 0.0),
        })

    if include_commits:
        entries.extend(
            _read_feature_commits_today(
                day_start=day_start, data_dir=data_dir, db_path=db_path, limit=limit
            )
        )
    entries.sort(key=lambda e: float(e.get("_ts") or 0.0), reverse=True)
    result: list[dict[str, Any]] = []
    for item in entries[: max(1, limit)]:
        item.pop("_ts", None)
        result.append(item)
    return result


def get_coach_stats(*, data_dir: str | Path | None = None) -> dict[str, dict[str, float | int]]:
    """Return per-recipe accept/improved/ignore/revert rates from `coach_events.jsonl`."""
    counts = {r: {"offered": 0, "applied": 0, "improved": 0, "unimproved": 0, "ignored": 0, "reverted": 0} for r in _RECIPES}
    for ev in _read_events(data_dir):
        recipe = str(ev.get("recipe") or "")
        if recipe not in counts:
            continue
        outcome, state = str(ev.get("outcome") or ""), str(ev.get("state") or "")
        if outcome == "offered":
            counts[recipe]["offered"] += 1
        elif state == "applied":
            counts[recipe]["applied"] += 1
        elif outcome in ("improved", "unimproved", "ignored"):
            counts[recipe][outcome] += 1
        if ev.get("reverted") or ev.get("failure_escalation"):
            counts[recipe]["reverted"] += 1

    stats: dict[str, dict[str, float | int]] = {}
    for r, c in counts.items():
        decisions, closed_evals = c["applied"] + c["ignored"], c["improved"] + c["unimproved"]
        stats[r] = {
            **c,
            "accept_rate": round(c["applied"] / decisions, 3) if decisions else 0.0,
            "improved_rate": round(c["improved"] / closed_evals, 3) if closed_evals else 0.0,
            "ignore_rate": round(c["ignored"] / decisions, 3) if decisions else 0.0,
            "revert_after_ignore_rate": round(c["reverted"] / c["ignored"], 3) if c["ignored"] else 0.0,
        }
    return stats
