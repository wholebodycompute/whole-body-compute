"""Sub-5ms Bidirectional Antigravity <-> Today Dashboard Thread Focus & Run-State Sync."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from whole_body_compute.core.env import wbc_is_testing

MANUAL_OPEN_SUPPRESS_SEC = 1.5
FRESH_HOOK_EDGE_SEC = 2.0
HOOK_RUNNING_GRACE_SEC = 15.0
HOOK_RUNNING_MAX_TTL_SEC = 90.0
HOOK_STOP_OVERRIDE_SEC = 2.5
HOOK_STOPPED_MAX_TTL_SEC = 30.0

_DASHBOARD_SELF_TITLES = frozenset({"whole body compute", "whole body compute telemetry dashboard", "body telemetry"})
_CONV_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
_RESERVED_CONV_IDS = frozenset({"local", "global", "default", "unknown"})
_SYNC_LOCK = threading.RLock()
_META_CACHE_LOCK = threading.Lock()
_META_CACHE: dict[str, dict[str, Any]] = {}
_META_CACHE_TS: float = 0.0
_META_CACHE_TTL_SEC = 2.0
_BRAIN_MTIMES_CACHE: dict[str, float] = {}
_BRAIN_MTIMES_CACHE_TS: float = 0.0
_BRAIN_MTIMES_CACHE_DIR: str | None = None
_BRAIN_MTIMES_CACHE_TTL_SEC = 10.0
_LAST_TITLE_REFRESH_TS: float = 0.0
_SUBAGENT_CACHE: dict[str, bool] = {}


def _is_valid_conv_id(conv_id: str) -> bool:
    return bool(conv_id and _CONV_ID_RE.fullmatch(conv_id) and conv_id.lower() not in _RESERVED_CONV_IDS)


def _sync_state_path(run_dir: Path | None = None) -> Path:
    base = run_dir if run_dir is not None else (os.environ.get("WBC_RUN_DIR") or (Path.home() / ".whole_body_compute" / "run"))
    return Path(base) / "agy_thread_sync.json"


@contextlib.contextmanager
def _sync_file_lock(run_dir: Path | None = None) -> Iterator[None]:
    """Serialize cross-process read-modify-write cycles on agy_thread_sync.json."""
    if fcntl is None:
        yield
        return
    path = _sync_state_path(run_dir)
    lock_path = path.parent / f".{path.name}.lock"
    with contextlib.ExitStack() as stack:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = stack.enter_context(open(lock_path, "a+", encoding="utf-8"))
        except OSError:
            yield
            return
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except OSError:
            yield
            return
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _prune_state(state: dict[str, Any], now: float) -> dict[str, Any]:
    hr = state.get("hook_running") if isinstance(state.get("hook_running"), dict) else {}
    hs = state.get("hook_stopped") if isinstance(state.get("hook_stopped"), dict) else {}
    state["hook_running"] = {str(k): float(v) for k, v in hr.items() if isinstance(v, (int, float)) and (now - float(v)) <= HOOK_RUNNING_MAX_TTL_SEC}
    state["hook_stopped"] = {str(k): float(v) for k, v in hs.items() if isinstance(v, (int, float)) and (now - float(v)) <= HOOK_STOPPED_MAX_TTL_SEC}
    for key in ("last_hook_focus", "manual_open", "last_ax_focus"):
        if not isinstance(state.get(key), dict):
            state[key] = {}
    state["seq"] = int(state.get("seq") or 0)
    return state


def _load_state(run_dir: Path | None, now: float) -> dict[str, Any]:
    empty: dict[str, Any] = {"seq": 0, "hook_running": {}, "hook_stopped": {}, "last_hook_focus": {}, "manual_open": {}, "last_ax_focus": {}}
    path = _sync_state_path(run_dir)
    if path.is_symlink() or not path.is_file():
        return empty
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return _prune_state(raw, now) if isinstance(raw, dict) else empty
    except Exception:  # noqa: BLE001
        return empty


def _save_state(state: dict[str, Any], run_dir: Path | None, now: float) -> None:
    path = _sync_state_path(run_dir)
    if path.is_symlink():
        return
    cleaned = _prune_state(state, now)
    with contextlib.suppress(OSError, TypeError, ValueError):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(cleaned, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)


def _notify_telemetry_loopback(conv_id: str, event: str, ts: float) -> None:
    with contextlib.suppress(Exception):
        from whole_body_compute.core.port_registry import resolve_service_port

        port = resolve_service_port("telemetry", default=9383)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.035)
        try:
            conn.request("POST", "/api/conversations/sync-event", body=json.dumps({"conv_id": conv_id, "event": event, "ts": ts, "already_recorded": True}), headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"})
            conn.getresponse().read()
        finally:
            conn.close()


def record_hook_thread_event(conv_id: str, event: str, *, now_ts: float | None = None, run_dir: Path | None = None, notify_server: bool = True) -> dict[str, Any]:
    """Record a root PreInvocation or Stop hook edge for an Antigravity thread (<1ms)."""
    cid = str(conv_id or "").strip()
    if not _is_valid_conv_id(cid):
        return {}
    ev_raw = str(event or "").strip().lower()
    norm_event = "pre_invocation" if ev_raw in ("pre_invocation", "preinvocation", "start", "running") else ("stop" if ev_raw in ("stop", "stopped", "end") else "")
    if not norm_event:
        return {}
    now = float(now_ts if now_ts is not None else time.time())
    with _SYNC_LOCK, _sync_file_lock(run_dir):
        state = _load_state(run_dir, now)
        if norm_event == "pre_invocation":
            state["hook_running"][cid] = now
            state["hook_stopped"].pop(cid, None)
            state["last_hook_focus"] = {"conv_id": cid, "event": "pre_invocation", "ts": now}
            if isinstance(mo := state.get("manual_open"), dict) and str(mo.get("conv_id") or "") == cid:
                mo["until_ts"] = 0.0
        else:
            state["hook_running"].pop(cid, None)
            state["hook_stopped"][cid] = now
        state["seq"] = int(state.get("seq") or 0) + 1
        _save_state(state, run_dir, now)
    if notify_server and not wbc_is_testing() and not os.environ.get("PYTEST_CURRENT_TEST"):
        _notify_telemetry_loopback(cid, norm_event, now)
    return state

def record_manual_open_intent(conv_id: str, *, suppress_sec: float = MANUAL_OPEN_SUPPRESS_SEC, now_ts: float | None = None, run_dir: Path | None = None) -> dict[str, Any]:
    """Hold focus briefly after clicking a thread so stale AX polls do not bounce it back."""
    cid = str(conv_id or "").strip()
    if not _is_valid_conv_id(cid):
        return {}
    now = float(now_ts if now_ts is not None else time.time())
    with _SYNC_LOCK, _sync_file_lock(run_dir):
        state = _load_state(run_dir, now)
        state["manual_open"] = {"conv_id": cid, "opened_at": now, "until_ts": now + max(0.0, float(suppress_sec))}
        state["seq"] = int(state.get("seq") or 0) + 1
        _save_state(state, run_dir, now)
        return state


def extract_antigravity_workbench_title(elements: list[dict[str, Any]] | None) -> str | None:
    """Extract the workbench title prefix from the outer Antigravity AXWebArea element."""
    for el in elements or ():
        if isinstance(el, dict) and str(el.get("role") or "") == "AXWebArea":
            raw = str(el.get("title") or el.get("label") or "").strip()
            if raw.endswith(" - Antigravity") and (rem := raw[: -len(" - Antigravity")].strip()):
                return rem
    return None


def match_ax_title_to_conversation(
    workbench_rem: str | None, candidates: list[dict[str, Any]], *, last_hook_conv_id: str | None = None
) -> tuple[str | None, str]:
    """Match Antigravity workbench title remainder to a conversation (longest-prefix + tie-break)."""
    if not workbench_rem or not str(workbench_rem).strip():
        return (None, "no_ax_title")
    rem = str(workbench_rem).strip()
    rem_lower = rem.lower()
    matches = [
        (len(t), cand, t)
        for cand in candidates
        if (t := str(cand.get("title") or cand.get("name") or "").strip()) and (rem == t or rem.startswith(t + " - "))
    ]
    if matches:
        max_len = max(item[0] for item in matches)
        top = [item for item in matches if item[0] == max_len]
        if top[0][2].lower() in _DASHBOARD_SELF_TITLES or (" - " not in rem and any(rem == str(c.get("project") or "").strip() for c in candidates if str(c.get("project") or "").strip())):
            return (None, "self_or_workspace_only")
        winner = max((item[1] for item in top), key=lambda c: (str(c.get("id") or c.get("conv_id") or "") == (last_hook_conv_id or ""), bool(c.get("is_running")), float(c.get("updated_at") or 0.0)))
        return (str(winner.get("id") or winner.get("conv_id") or ""), "matched")
    if rem_lower in _DASHBOARD_SELF_TITLES or rem_lower.split(" - ", 1)[0].strip() in _DASHBOARD_SELF_TITLES or (" - " not in rem and any(rem == str(c.get("project") or "").strip() for c in candidates if str(c.get("project") or "").strip())):
        return (None, "self_or_workspace_only")
    return (None, "unmatched")


def poll_antigravity_ax_workbench_rem(*, timeout_sec: float = 0.2) -> str | None:
    """Query Foveal Vision socket for the focused Antigravity AXWebArea title."""
    if wbc_is_testing():
        return None
    try:
        from whole_body_compute.integrations.foveal_vision import (
            send_foveal_socket_request,
        )
        resp = send_foveal_socket_request({"app_name": "Antigravity", "max_elements": 14, "passive": True}, timeout_sec=timeout_sec)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(resp, dict) or any(resp.get(k) for k in ("paused", "kill_switch", "security_blocked")) or resp.get("status") == "error":
        return None
    return extract_antigravity_workbench_title(resp.get("elements") or resp.get("interactive_elements") or [])


def resolve_focus_and_running(
    threads: list[dict[str, Any]],
    *,
    ax_workbench_rem: str | None = None,
    poll_ax: bool = False,
    refresh_titles_on_miss: Callable[[], list[dict[str, Any]]] | None = None,
    now_ts: float | None = None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve deterministic focused_thread_id and multi-thread running_thread_ids."""
    global _LAST_TITLE_REFRESH_TS
    now = float(now_ts if now_ts is not None else time.time())
    if ax_workbench_rem is None and poll_ax:
        ax_workbench_rem = poll_antigravity_ax_workbench_rem()

    with _SYNC_LOCK:
        state = _load_state(run_dir, now)
        state_dirty = False
        hook_running, hook_stopped = state["hook_running"], state["hook_stopped"]
        last_hook_focus, manual_open, last_ax_focus = state["last_hook_focus"], state["manual_open"], state["last_ax_focus"]
        last_hook_cid = str(last_hook_focus.get("conv_id") or "").strip() or None
        last_hook_event, last_hook_ts = str(last_hook_focus.get("event") or "").strip(), float(last_hook_focus.get("ts") or 0.0)
        prev_ax_cid = str(last_ax_focus.get("conv_id") or "").strip() or None

        candidates, running_pairs = [], []
        for thread in threads:
            cid = str(thread.get("id") or thread.get("conv_id") or "").strip()
            if not cid:
                continue
            updated_at = float((thread.get("detail") or {}).get("updated_at") or thread.get("updated_at") or thread.get("last_activity_ts") or 0.0)
            meta_running = bool(thread.get("is_running")) or str(thread.get("run_state") or "") == "RUN_STATE_RUNNING"
            stopped_ts, hook_run_ts = float(hook_stopped.get(cid) or 0.0), float(hook_running.get(cid) or 0.0)
            eff_running = (meta_running and not (stopped_ts > 0.0 and (now - stopped_ts) < HOOK_STOP_OVERRIDE_SEC)) or (hook_run_ts > 0.0 and (now - hook_run_ts) < HOOK_RUNNING_GRACE_SEC and hook_run_ts > stopped_ts)
            thread["is_running"] = eff_running
            candidates.append({"id": cid, "title": str(thread.get("title") or thread.get("name") or "").strip(), "project": str(thread.get("project") or "").strip(), "is_running": eff_running, "updated_at": updated_at})
            if eff_running:
                running_pairs.append((updated_at, cid))

        running_ids = [cid for _, cid in sorted(running_pairs, key=lambda item: item[0], reverse=True)]
        known_ids = {c["id"] for c in candidates}
        ax_cid, ax_status = match_ax_title_to_conversation(ax_workbench_rem, candidates, last_hook_conv_id=last_hook_cid)
        if ax_status == "unmatched" and callable(refresh_titles_on_miss) and (now < _LAST_TITLE_REFRESH_TS or (now - _LAST_TITLE_REFRESH_TS) >= 2.0):
            _LAST_TITLE_REFRESH_TS = now
            with contextlib.suppress(Exception):
                if extra := (refresh_titles_on_miss() or []):
                    merged = {c["id"]: c for c in candidates}
                    for ec in extra:
                        if ecid := str(ec.get("id") or ec.get("conv_id") or "").strip():
                            merged[ecid] = {**merged.get(ecid, {}), **ec, "id": ecid}
                    candidates = list(merged.values())
                    known_ids = {c["id"] for c in candidates}
                    ax_cid, ax_status = match_ax_title_to_conversation(ax_workbench_rem, candidates, last_hook_conv_id=last_hook_cid)

        if ax_cid and (prev_ax_cid != ax_cid or str(last_ax_focus.get("title") or "") != str(ax_workbench_rem or "")):
            state["last_ax_focus"] = {"conv_id": ax_cid, "title": ax_workbench_rem, "ts": now}
            state_dirty = True

        mo_cid = str(manual_open.get("conv_id") or "").strip() or None
        mo_until, mo_opened_at = float(manual_open.get("until_ts") or 0.0), float(manual_open.get("opened_at") or 0.0)
        mo_active = False
        if mo_cid and mo_until > now:
            if ax_cid == mo_cid or (last_hook_cid == mo_cid and last_hook_ts >= mo_opened_at):
                manual_open["until_ts"] = 0.0
                state_dirty = True
            else:
                mo_active = True
        if state_dirty:
            with _sync_file_lock(run_dir):
                fresh_state = _load_state(run_dir, now)
                if ax_cid:
                    fresh_state["last_ax_focus"] = state["last_ax_focus"]
                if mo_cid and float(manual_open.get("until_ts") or 0.0) == 0.0:
                    fresh_mo = fresh_state.get("manual_open")
                    if isinstance(fresh_mo, dict) and str(fresh_mo.get("conv_id") or "") == mo_cid:
                        fresh_mo["until_ts"] = 0.0
                _save_state(fresh_state, run_dir, now)
                state = fresh_state

        focused_id, source = None, None
        if mo_active and mo_cid:
            focused_id, source = mo_cid, "manual_open"
        elif ax_status == "matched" and ax_cid:
            focused_id, source = ax_cid, "ax_title"
        elif last_hook_event == "pre_invocation" and last_hook_cid and (now - last_hook_ts) < FRESH_HOOK_EDGE_SEC:
            focused_id, source = last_hook_cid, "hook"
        elif ax_status == "self_or_workspace_only" and prev_ax_cid and prev_ax_cid in known_ids:
            focused_id, source = prev_ax_cid, "ax_title"
        elif running_ids:
            focused_id, source = (last_hook_cid if (last_hook_cid and last_hook_cid in running_ids) else running_ids[0]), "running"
        elif candidates:
            focused_id, source = max(candidates, key=lambda c: float(c.get("updated_at") or 0.0))["id"], "recent"

        return {
            "seq": int(state.get("seq") or 0), "ts": round(now, 3),
            "focused_thread_id": focused_id, "focused_harness_id": "antigravity" if focused_id else None, "focus_source": source,
            "active_thread_id": focused_id, "active_harness_id": "antigravity" if focused_id else None, "active_reason": source,
            "running_thread_ids": running_ids, "running_count": len(running_ids),
            "suppress_until_ts": round(mo_until, 3) if mo_active else 0.0,
        }


def _collect_fast_candidates(force_refresh: bool = False) -> list[dict[str, Any]]:
    global _META_CACHE, _META_CACHE_TS, _BRAIN_MTIMES_CACHE, _BRAIN_MTIMES_CACHE_TS, _BRAIN_MTIMES_CACHE_DIR
    is_testing = wbc_is_testing()
    now_mono = time.monotonic()
    with _META_CACHE_LOCK:
        cache_valid = not is_testing and not force_refresh and bool(_META_CACHE) and (now_mono - _META_CACHE_TS) < _META_CACHE_TTL_SEC
        meta = dict(_META_CACHE) if cache_valid else {}
    if not cache_valid:
        fresh: dict[str, dict[str, Any]] = {}
        with contextlib.suppress(Exception):
            from whole_body_compute.organs import active_conversations as ac_mod

            if not is_testing or getattr(ac_mod._fetch_conversation_meta, "__module__", "") != ac_mod.__name__:
                fresh = ac_mod._fetch_conversation_meta() or {}
        if not is_testing:
            with _META_CACHE_LOCK:
                _META_CACHE, _META_CACHE_TS = dict(fresh), time.monotonic()
        meta = fresh
    env_brain = os.environ.get("AGY_BRAIN_DIR")
    brain_dir = Path(env_brain) if env_brain else (None if is_testing else (Path.home() / ".gemini" / "antigravity" / "brain"))
    mtimes: dict[str, float] = {}
    if brain_dir is not None and brain_dir.is_dir():
        brain_key = str(brain_dir)
        with _META_CACHE_LOCK:
            mtimes_valid = (
                not is_testing
                and not force_refresh
                and _BRAIN_MTIMES_CACHE_DIR == brain_key
                and _BRAIN_MTIMES_CACHE_TS > 0.0
                and (time.monotonic() - _BRAIN_MTIMES_CACHE_TS) < _BRAIN_MTIMES_CACHE_TTL_SEC
            )
            if mtimes_valid:
                mtimes = dict(_BRAIN_MTIMES_CACHE)
        if not mtimes_valid:
            fresh_mtimes: dict[str, float] = {}
            with contextlib.suppress(OSError):
                for entry in brain_dir.iterdir():
                    if entry.is_dir():
                        with contextlib.suppress(OSError):
                            fresh_mtimes[entry.name] = float(os.stat(entry / ".system_generated" / "logs" / "transcript.jsonl").st_mtime)
            mtimes = fresh_mtimes
            if not is_testing:
                with _META_CACHE_LOCK:
                    _BRAIN_MTIMES_CACHE = dict(fresh_mtimes)
                    _BRAIN_MTIMES_CACHE_TS = time.monotonic()
                    _BRAIN_MTIMES_CACHE_DIR = brain_key
    from whole_body_compute.organs.immune.telemetry_db import _is_subagent_conversation

    results: list[dict[str, Any]] = []
    for cid in (set(meta.keys()) | set(mtimes.keys())):
        info = meta.get(cid) or {}
        if not info:
            is_sub = None if is_testing else _SUBAGENT_CACHE.get(cid)
            if is_sub is None:
                is_sub = _is_subagent_conversation(cid)
                if not is_testing:
                    _SUBAGENT_CACHE[cid] = is_sub
            if is_sub:
                continue
        rs = str(info.get("run_state") or "").strip()
        results.append(
            {
                "id": cid, "title": str(info.get("title") or "").strip(),
                "run_state": rs,
                "is_running": bool(info.get("is_running")) or rs == "RUN_STATE_RUNNING", "updated_at": float(mtimes.get(cid) or 0.0),
            }
        )
    return results


def focus_antigravity_conversation(conv_id: str, *, title_hint: str = "") -> dict[str, Any]:
    """Focus an existing Antigravity conversation via zero-cursor AXPress (with URI fallback)."""
    uri = f"antigravity://conversation/{conv_id}"
    if wbc_is_testing():
        return {"ok": True, "method": "testing_noop", "uri": uri}

    title = str(title_hint or "").strip()
    if not title:
        for force in (False, True):
            for cand in _collect_fast_candidates(force_refresh=force):
                if cand.get("id") == conv_id and str(cand.get("title") or "").strip():
                    title = str(cand["title"]).strip()
                    break
            if title:
                break

    if title:
        with contextlib.suppress(Exception):
            from whole_body_compute.integrations.foveal_vision import (
                send_foveal_socket_request,
            )

            for role, label in (("AXLink", title), ("AXButton", f"Conversation: {title}")):
                resp = send_foveal_socket_request(
                    {
                        "app_name": "Antigravity",
                        "filter_query": label,
                        "click_label": label,
                        "role": role,
                        "no_cursor": True,
                    },
                    timeout_sec=1.2,
                )
                if not isinstance(resp, dict) or resp.get("status") == "error":
                    continue
                if resp.get("paused") or resp.get("kill_switch") or resp.get("security_blocked"):
                    break
                act = str(resp.get("actuation") or "")
                if act and "not found" not in act.lower():
                    return {"ok": True, "method": f"ax_{role.lower()}", "title": title, "uri": uri}

    import subprocess

    subprocess.Popen(["open", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"ok": True, "method": "uri_fallback", "uri": uri}


def build_fast_thread_sync_snapshot(*, poll_ax: bool = True, now_ts: float | None = None, run_dir: Path | None = None) -> dict[str, Any]:
    """Build lightweight (<20ms) thread focus + running-set snapshot without scanning transcripts."""
    return resolve_focus_and_running(_collect_fast_candidates(force_refresh=False), poll_ax=poll_ax, refresh_titles_on_miss=lambda: _collect_fast_candidates(force_refresh=True), now_ts=now_ts, run_dir=run_dir)
