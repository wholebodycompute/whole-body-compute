"""Multi-harness 24h session collectors and hardware probes for Daily Active Coach."""

from __future__ import annotations

import contextlib
import datetime
import json
import logging
import os
import subprocess
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psutil

from whole_body_compute.core.env import wbc_is_testing
from whole_body_compute.daily_coach.turn_cost_events import (
    IncrementalLogCursor,
    NormalizedStepUsage,
    TurnCostTracker,
    extract_anthropic_usage,
)
from whole_body_compute.local.reflex_gate.policy_guards import (
    provider_cache_ttl_sec,
)
from whole_body_compute.onboarding.pro_loader import ProUpgradeRequiredError
from whole_body_compute.organs.active_conversations import (
    get_active_conversations_telemetry,
)
from whole_body_compute.organs.immune.pre_tool.plan_validator import (
    is_plan_artifact_path,
)
from whole_body_compute.organs.immune.stop_truth_gate import _turn_state_path
from whole_body_compute.organs.immune.streak_state import (
    _get_bbb_streak_file,
    _load_streak_state_dict,
)
from whole_body_compute.organs.proprioception import (
    _extract_planner_tokens_from_entry,
)
from whole_body_compute.proxy.pricing import (
    compute_proxy_call_cost,
    resolve_model_context_window,
)

logger = logging.getLogger(__name__)
_TAIL_BYTES, _MAX_FILE_SESSIONS, _JSONL_CACHE_MAX, _GIT_STATUS_TTL_SEC = 32 * 1024, 15, 256, 5.0
_CACHE_LOCK = threading.Lock()
_JSONL_TAIL_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_JSONL_CURSOR = IncrementalLogCursor()
_AGY_CURSOR = IncrementalLogCursor()
_GIT_STATUS_CACHE: dict[str, tuple[float, int]] = {}
_SUMMARIES_META_CACHE: tuple[tuple[int, int, int, int], set[str], dict[str, dict[str, str]]] | None = None
_RECENT_FILES_CACHE: tuple[float, float, list[tuple[float, str, Path]]] | None = None
_RECENT_FILES_TTL_SEC = 3.0
_COLLECTOR_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="wbc-today-col")


def _parse_ts(val: Any) -> float | None:
    if isinstance(val, (int, float)):
        return float(val)
    raw = str(val or "").strip()
    if raw:
        with contextlib.suppress(ValueError):
            return float(raw)
        with contextlib.suppress(ValueError):
            return datetime.datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    return None


def _clean_name(raw: str, fallback: str, max_len: int = 44) -> str:
    txt = " ".join(str(raw or "").split()).strip()
    return fallback if not txt else ((txt[: max_len - 1].rstrip() + "…") if len(txt) > max_len else txt)


def _classify_cache_drop(
    *,
    prev_ts: float | None,
    cur_ts: float | None,
    prev_cr: int,
    cur_cr: int,
    step_ctx: int,
    ttl_sec: int,
) -> str:
    """Classify a significant prompt-cache drop as `ttl_expired` or `prefix_invalidated`."""
    if step_ctx < 25_000 or prev_cr <= 0:
        return ""
    if cur_cr > 0 and cur_cr >= int(prev_cr * 0.25):
        return ""
    if prev_ts is not None and cur_ts is not None and (cur_ts - prev_ts) >= float(ttl_sec):
        return "ttl_expired"
    return "prefix_invalidated"


def _top_tool_bloat(tool_bytes: dict[str, int], *, limit: int = 3) -> list[dict[str, Any]]:
    """Return top context-injecting tools sorted by estimated token footprint."""
    ranked = sorted(
        ((name, int(sz)) for name, sz in tool_bytes.items() if name and int(sz) >= 1024),
        key=lambda kv: kv[1],
        reverse=True,
    )[: max(1, int(limit))]
    return [{"tool": name, "bytes": sz, "tokens_est": max(1, sz // 4)} for name, sz in ranked]


def _extract_payload_bytes(val: Any) -> int:
    """Estimate UTF-8 byte size of a tool result payload without throwing."""
    if val is None:
        return 0
    if isinstance(val, str):
        return len(val.encode("utf-8", errors="ignore"))
    if isinstance(val, (dict, list)):
        try:
            return len(json.dumps(val, ensure_ascii=False).encode("utf-8", errors="ignore"))
        except (TypeError, ValueError):
            return 0
    return len(str(val).encode("utf-8", errors="ignore"))


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return " ".join(str(b.get("text") or "").strip() for b in content if isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text", None) and str(b.get("text") or "").strip())
    return ""


def _read_git_dirty_count(ws_root: Path, *, now_ts: float | None = None) -> int:
    now, key = float(now_ts if now_ts is not None else time.time()), str(ws_root)
    with _CACHE_LOCK:
        cached = _GIT_STATUS_CACHE.get(key)
        if cached is not None and (now - cached[0]) < _GIT_STATUS_TTL_SEC:
            return cached[1]
    dirty = 0
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(["git", "status", "--porcelain"], cwd=key, capture_output=True, text=True, timeout=1.0, check=False)
        if proc.returncode == 0 and proc.stdout:
            dirty = sum(1 for ln in proc.stdout.splitlines() if ln.strip())
    with _CACHE_LOCK:
        _GIT_STATUS_CACHE[key] = (now, dirty)
    return dirty


def _attach_tracker_fields(target: dict[str, Any], tracker: TurnCostTracker) -> None:
    cw_tot = tracker.cache_write_5m_tokens + tracker.cache_write_1h_tokens
    if cw_tot > 0:
        target["cache_write_tokens"] = cw_tot
    if tracker.cache_write_1h_tokens > 0:
        target["cache_write_1h_tokens"] = tracker.cache_write_1h_tokens
    if tracker.thinking_tokens_total > 0:
        target["thinking_tokens"] = tracker.thinking_tokens_total
    if tracker.observed_cache_ttl_sec > 0:
        target["observed_cache_ttl_sec"] = tracker.observed_cache_ttl_sec
    if tracker.models_used:
        target["models_used"] = list(tracker.models_used)
    if tracker.compaction_count > 0:
        target["compaction_count"] = max(int(target.get("compaction_count") or 0), tracker.compaction_count)
    if tracker.web_search_requests > 0:
        target["web_search_requests"] = tracker.web_search_requests
    if tracker.service_tier_max_mult > 1.0:
        target["service_tier_max_mult"] = round(tracker.service_tier_max_mult, 4)
    if tracker.turn_cost_sparkline:
        target["turn_cost_sparkline"] = list(tracker.turn_cost_sparkline)
    if tracker.cost_inflections:
        target["cost_inflections"] = [dict(ev) for ev in tracker.cost_inflections]


def _init_jsonl_state(stem: str, since_key: float | None) -> dict[str, Any]:
    return {
        "since_key": since_key, "truncated": False, "session_id": stem, "title": "", "model": "", "cwd": "",
        "explicit_ctx_window": None, "ctx_tokens": 0, "saw_compaction": False, "active_tail_bytes": 0,
        "first_turn_tokens": 0, "last_turn_input_tokens": 0, "last_turn_cache_read_tokens": 0,
        "cold_cache_misses": 0, "cold_cache_tokens": 0, "cache_ttl_misses": 0, "cache_prefix_misses": 0,
        "last_cache_drop_cause": "", "prev_cache_ts": None, "prev_cache_cr": 0,
        "tool_use_names": {}, "tool_bytes_by_name": {},
        "turns": 0, "planner_turns": 0, "last_user_ts": None, "last_ev_ts": None, "latencies": [],
        "seen_msg_ids": set(), "seen_usage_by_msg": {}, "anon_msg_idx": 0,
        "prev_tot_tuple": None, "prev_tot_reason": 0,
        "metered_in": 0, "metered_cr": 0, "metered_out": 0, "metered_usd": 0.0, "has_metered": False,
        "tracker": TurnCostTracker(), "parsed": None,
    }


def _clone_jsonl_state(st: dict[str, Any]) -> dict[str, Any]:
    return {
        **st,
        "tool_use_names": dict(st["tool_use_names"]), "tool_bytes_by_name": dict(st["tool_bytes_by_name"]),
        "latencies": list(st["latencies"]), "seen_msg_ids": set(st["seen_msg_ids"]),
        "seen_usage_by_msg": dict(st["seen_usage_by_msg"]),
        "tracker": st["tracker"].clone(), "parsed": dict(st["parsed"]) if st["parsed"] else None,
    }


def _fold_jsonl_line(st: dict[str, Any], line: bytes, harness_id: str, active_since_ts: float | None) -> None:
    s = line.decode("utf-8", errors="replace").strip()
    if not s.startswith("{"):
        return
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return
    if not isinstance(obj, dict):
        return
    tracker: TurnCostTracker = st["tracker"]
    st["session_id"] = str(obj.get("sessionId") or obj.get("session_id") or st["session_id"])
    st["cwd"] = st["cwd"] or str(obj.get("cwd") or "")
    ev_ts = _parse_ts(obj.get("timestamp") or obj.get("ts"))
    if ev_ts is not None and (st["last_ev_ts"] is None or ev_ts > st["last_ev_ts"]):
        st["last_ev_ts"] = ev_ts
    in_window = active_since_ts is None or ev_ts is None or ev_ts >= active_since_ts
    etype, subtype = str(obj.get("type") or "").lower(), str(obj.get("subtype") or "").lower()
    if etype == "checkpoint" or subtype == "compact_boundary":
        tracker.record_compaction(turn=max(st["turns"], st["planner_turns"]), prev_context_tokens=st["ctx_tokens"])
        st["ctx_tokens"] = 0
        st["saw_compaction"] = True
        st["active_tail_bytes"] = 0
        if active_since_ts is None:
            st["turns"] = st["planner_turns"] = 0
        return
    st["active_tail_bytes"] += len(line) + 1
    if etype == "last-prompt" and obj.get("lastPrompt"):
        st["title"] = str(obj["lastPrompt"])
        return

    def _track_cache(cur_cr: int, step_ctx: int, m_name: str) -> str:
        eff_ttl = tracker.observed_cache_ttl_sec or provider_cache_ttl_sec(m_name)
        cause = _classify_cache_drop(
            prev_ts=st["prev_cache_ts"], cur_ts=ev_ts, prev_cr=st["prev_cache_cr"],
            cur_cr=cur_cr, step_ctx=step_ctx, ttl_sec=eff_ttl,
        )
        if cause == "ttl_expired":
            st["cache_ttl_misses"] += 1
            st["last_cache_drop_cause"] = cause
        elif cause == "prefix_invalidated":
            st["cache_prefix_misses"] += 1
            st["last_cache_drop_cause"] = cause
        if ev_ts is not None:
            st["prev_cache_ts"] = ev_ts
        st["prev_cache_cr"] = cur_cr
        st["ctx_tokens"] = step_ctx
        if not st["truncated"] and st["first_turn_tokens"] == 0:
            st["first_turn_tokens"] = step_ctx
        st["last_turn_input_tokens"] = step_ctx
        st["last_turn_cache_read_tokens"] = cur_cr
        return cause

    if harness_id == "codex":
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
        raw_m = str(payload.get("model") or obj.get("model") or "").strip()
        if raw_m and raw_m != "<synthetic>":
            st["model"] = raw_m
        if etype == "session_meta":
            st["session_id"] = str(payload.get("id") or payload.get("session_id") or st["session_id"])
            st["cwd"] = str(payload.get("cwd") or st["cwd"])
            raw_cw = payload.get("context_window")
            if isinstance(raw_cw, (int, float, str)) and not isinstance(raw_cw, bool):
                try:
                    st["explicit_ctx_window"] = max(1, int(raw_cw))
                except (TypeError, ValueError):
                    pass
        elif etype == "event_msg":
            ptype = str(payload.get("type") or "")
            raw_mcw = payload.get("model_context_window")
            if ptype == "task_started" and isinstance(raw_mcw, (int, float, str)) and not isinstance(raw_mcw, bool):
                try:
                    st["explicit_ctx_window"] = max(1, int(raw_mcw))
                except (TypeError, ValueError):
                    pass
            elif ptype == "token_count":
                info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
                tot_u = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else {}
                last_u = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else info
                ctx_in, ctx_cr = int(last_u.get("input_tokens") or 0), int(last_u.get("cached_input_tokens") or 0)
                step_ctx = max(ctx_in, ctx_cr)
                drop_cause = _track_cache(max(0, ctx_cr), step_ctx, st["model"]) if step_ctx > 0 else ""
                tot_in, tot_cr = int(tot_u.get("input_tokens") or 0), int(tot_u.get("cached_input_tokens") or 0)
                tot_cc = int(tot_u.get("cache_write_input_tokens") or 0)
                tot_reason = max(0, int(tot_u.get("reasoning_output_tokens") or 0))
                tot_out = max(int(tot_u.get("output_tokens") or 0), tot_reason)
                cur_tot = (tot_in, tot_cr, tot_cc, tot_out)
                d_in = d_cr = d_cc = d_out = d_reason = 0
                should_meter = False
                if (tot_in + tot_cr + tot_cc + tot_out) > 0 and cur_tot != st["prev_tot_tuple"]:
                    prev = st["prev_tot_tuple"]
                    if prev is not None and all(c >= p for c, p in zip(cur_tot, prev)):
                        d_in, d_cr, d_cc, d_out = (c - p for c, p in zip(cur_tot, prev))
                        d_reason = max(0, tot_reason - st["prev_tot_reason"])
                    elif last_u and (int(last_u.get("input_tokens") or 0) + int(last_u.get("output_tokens") or 0)) > 0:
                        d_in, d_cr = int(last_u.get("input_tokens") or 0), int(last_u.get("cached_input_tokens") or 0)
                        d_cc = int(last_u.get("cache_write_input_tokens") or 0)
                        d_reason = max(0, int(last_u.get("reasoning_output_tokens") or 0))
                        d_out = max(int(last_u.get("output_tokens") or 0), d_reason)
                    else:
                        d_in, d_cr, d_cc, d_out = cur_tot
                        d_reason = tot_reason
                    st["prev_tot_tuple"], st["prev_tot_reason"] = cur_tot, tot_reason
                    should_meter = True
                elif isinstance(last_u, dict) and (int(last_u.get("input_tokens") or 0) + int(last_u.get("output_tokens") or 0)) > 0 and not (tot_in + tot_cr + tot_cc + tot_out):
                    d_in, d_cr = int(last_u.get("input_tokens") or 0), int(last_u.get("cached_input_tokens") or 0)
                    d_cc = int(last_u.get("cache_write_input_tokens") or 0)
                    d_reason = max(0, int(last_u.get("reasoning_output_tokens") or 0))
                    d_out = max(int(last_u.get("output_tokens") or 0), d_reason)
                    should_meter = True
                if should_meter and not st["truncated"] and in_window and (d_in + d_cr + d_cc + d_out) > 0:
                    fresh_in = max(0, d_in - d_cr) if d_in >= d_cr else d_in
                    sm = st["model"] or "gpt-5"
                    receipt = compute_proxy_call_cost(sm, uncached_input_tokens=fresh_in, cache_write_tokens=d_cc, cache_read_tokens=d_cr, output_tokens=d_out)
                    st["metered_in"] += fresh_in + d_cc + d_cr
                    st["metered_cr"] += d_cr
                    st["metered_out"] += d_out
                    st["metered_usd"] += receipt.actual_billed_usd
                    st["has_metered"] = True
                    usage_norm = NormalizedStepUsage(input_tokens=fresh_in, output_tokens=d_out, cache_read_tokens=d_cr, cache_write_5m_tokens=d_cc, thinking_tokens=d_reason)
                    tracker.record_step(
                        turn=max(st["turns"], st["planner_turns"]), model=sm, usage=usage_norm,
                        actual_billed_usd=receipt.actual_billed_usd, context_tokens=step_ctx,
                        cliff_multiplier=receipt.long_context_multiplier, service_tier_multiplier=receipt.service_tier_multiplier,
                        cold_cache_cause=drop_cause,
                    )
            elif ptype == "task_complete" and in_window:
                if payload.get("duration_ms") and float(payload["duration_ms"]) > 0:
                    st["latencies"].append(float(payload["duration_ms"]) / 1000.0)
                st["planner_turns"] += 1
        elif etype == "response_item":
            pi = str(payload.get("type") or "").lower()
            if pi in ("function_call", "custom_tool_call"):
                cid, tname = str(payload.get("call_id") or payload.get("id") or ""), str(payload.get("name") or pi).strip()
                if cid and tname:
                    st["tool_use_names"][cid] = tname
            elif pi in ("function_call_output", "custom_tool_call_output"):
                cid = str(payload.get("call_id") or payload.get("id") or "")
                tname = st["tool_use_names"].get(cid) or str(payload.get("name") or "tool")
                bsz = _extract_payload_bytes(payload.get("output"))
                if bsz > 0:
                    st["tool_bytes_by_name"][tname] = st["tool_bytes_by_name"].get(tname, 0) + bsz
            r = str(payload.get("role") or "").lower()
            if r == "user":
                st["title"] = st["title"] or _extract_text_content(payload.get("content"))
                if in_window:
                    st["turns"] += 1
            elif r == "assistant" and in_window:
                st["planner_turns"] += 1
        return

    msg = obj.get("message") if isinstance(obj.get("message"), dict) else None
    role = str(obj.get("role") or etype or (msg.get("role") if msg else "")).lower()
    if role == "user":
        raw_content = (msg or obj).get("content") or obj.get("text")
        if isinstance(raw_content, list):
            for blk in raw_content:
                if isinstance(blk, dict) and str(blk.get("type") or "") == "tool_result":
                    tname = st["tool_use_names"].get(str(blk.get("tool_use_id") or "")) or "tool"
                    bsz = _extract_payload_bytes(blk.get("content"))
                    if bsz > 0:
                        st["tool_bytes_by_name"][tname] = st["tool_bytes_by_name"].get(tname, 0) + bsz
        txt = _extract_text_content(raw_content)
        if txt and not st["title"] and not txt.startswith("<"):
            st["title"] = txt
        if in_window:
            st["turns"] += 1
            if ev_ts is not None:
                st["last_user_ts"] = ev_ts
    elif role == "assistant":
        src_m = msg or obj
        if isinstance(src_m.get("content"), list):
            for blk in src_m["content"]:
                if isinstance(blk, dict) and str(blk.get("type") or "") == "tool_use":
                    tid_ref, tname = str(blk.get("id") or ""), str(blk.get("name") or "").strip()
                    if tid_ref and tname:
                        st["tool_use_names"][tid_ref] = tname
        msg_id = str(src_m.get("id") or "")
        is_new_msg = not msg_id or msg_id not in st["seen_msg_ids"]
        if is_new_msg:
            if msg_id:
                st["seen_msg_ids"].add(msg_id)
            if in_window:
                st["planner_turns"] += 1
                if st["last_user_ts"] is not None and ev_ts is not None and ev_ts >= st["last_user_ts"]:
                    st["latencies"].append(round(ev_ts - st["last_user_ts"], 3))
                    st["last_user_ts"] = None
        step_model = str(src_m.get("model") or "").strip()
        if step_model:
            st["model"] = step_model
        usage = src_m.get("usage") if isinstance(src_m.get("usage"), dict) else None
        if usage:
            un = extract_anthropic_usage(usage)
            if un.step_cache_ttl_sec > 0 and in_window:
                tracker.observed_cache_ttl_sec = max(tracker.observed_cache_ttl_sec, un.step_cache_ttl_sec)
            step_ctx = un.total_input_tokens
            drop_cause = _track_cache(un.cache_read_tokens, step_ctx, step_model or st["model"]) if step_ctx > 0 else ""
            if not st["truncated"] and in_window and un.input_tokens >= 50_000 and un.cache_read_tokens == 0:
                st["cold_cache_misses"] += 1
                st["cold_cache_tokens"] += un.input_tokens
            if not st["truncated"] and in_window and (step_ctx + un.output_tokens) > 0:
                sm = step_model or st["model"] or "claude-sonnet-4-5"
                receipt = compute_proxy_call_cost(
                    sm, uncached_input_tokens=un.input_tokens, cache_write_tokens=un.cache_write_5m_tokens,
                    cache_write_1h_tokens=un.cache_write_1h_tokens, cache_read_tokens=un.cache_read_tokens,
                    output_tokens=un.output_tokens, speed=un.speed or None,
                    service_tier=un.service_tier or None, web_search_requests=un.web_search_requests,
                )
                ukey = msg_id or f"anon:{st['anon_msg_idx']}"
                if not msg_id:
                    st["anon_msg_idx"] += 1
                prev_u = st["seen_usage_by_msg"].get(ukey)
                if prev_u is not None:
                    st["metered_in"] -= prev_u[0]
                    st["metered_cr"] -= prev_u[1]
                    st["metered_out"] -= prev_u[2]
                    st["metered_usd"] -= prev_u[3]
                st["metered_in"] += step_ctx
                st["metered_cr"] += un.cache_read_tokens
                st["metered_out"] += un.output_tokens
                st["metered_usd"] += receipt.actual_billed_usd
                st["seen_usage_by_msg"][ukey] = (step_ctx, un.cache_read_tokens, un.output_tokens, receipt.actual_billed_usd)
                st["has_metered"] = True
                if is_new_msg:
                    tracker.record_step(
                        turn=max(st["turns"], st["planner_turns"]), model=sm, usage=un,
                        actual_billed_usd=receipt.actual_billed_usd, context_tokens=step_ctx,
                        cliff_multiplier=receipt.long_context_multiplier, service_tier_multiplier=receipt.service_tier_multiplier,
                        speed=un.speed, service_tier=un.service_tier, cold_cache_cause=drop_cause,
                    )


def _tail_parse_jsonl(
    path: Path,
    harness_id: str,
    *,
    active_since_ts: float | None = None,
) -> dict[str, Any]:
    """Parse session JSONL incrementally via IncrementalLogCursor (exact up to 16MB)."""
    since_key = round(float(active_since_ts), 1) if active_since_ts is not None else None
    st_os = os.stat(path)
    with _CACHE_LOCK:
        lines, inode, new_offset, state, was_reset = _JSONL_CURSOR.read_delta(
            path, copy_state=_clone_jsonl_state, init_state=lambda: _init_jsonl_state(path.stem, since_key),
        )
        if not was_reset and state["since_key"] != since_key:
            tmp = IncrementalLogCursor(max_cold_bytes=_JSONL_CURSOR.max_cold_bytes)
            lines, inode, new_offset, state, was_reset = tmp.read_delta(
                path, copy_state=_clone_jsonl_state, init_state=lambda: _init_jsonl_state(path.stem, since_key),
            )
    if not lines and not was_reset and state.get("parsed") is not None:
        return dict(state["parsed"])
    if was_reset and st_os.st_size > _JSONL_CURSOR.max_cold_bytes:
        state["truncated"] = True
    for line in lines:
        _fold_jsonl_line(state, line, harness_id, active_since_ts)

    tracker: TurnCostTracker = state["tracker"]
    ctx_tokens = int(state["ctx_tokens"])
    compaction_count = max(tracker.compaction_count, 0)
    if ctx_tokens > 0:
        ctx_pct_source = "exact"
    elif compaction_count > 0 and state["saw_compaction"] and state["active_tail_bytes"] > 0:
        ctx_tokens, ctx_pct_source = int(state["active_tail_bytes"] / 4), "estimated"
    elif compaction_count == 0 and st_os.st_size > 0:
        ctx_tokens, ctx_pct_source = int(st_os.st_size / 4), "estimated"
    else:
        ctx_pct_source = "unknown"
    ctx_window = resolve_model_context_window(state["model"], harness_id=harness_id, explicit_window=state["explicit_ctx_window"])
    metered_exact = bool(not state["truncated"] and state["has_metered"] and (state["metered_in"] + state["metered_out"]) > 0)
    parsed: dict[str, Any] = {
        "session_id": state["session_id"], "title": _clean_name(state["title"], fallback=state["session_id"][:10]),
        "model": state["model"], "cwd": state["cwd"], "live_context_tokens": ctx_tokens, "ctx_window": ctx_window,
        "ctx_pct": min(100, round(100 * ctx_tokens / max(1, ctx_window))) if ctx_pct_source != "unknown" else None,
        "ctx_pct_source": ctx_pct_source, "csi": min(1.0, round(ctx_tokens / max(1, ctx_window), 3)),
        "turns": max(state["turns"], state["planner_turns"]), "planner_turns": state["planner_turns"],
        "compaction_count": compaction_count, "turn_latencies_s": list(state["latencies"]),
        "last_activity_ts": float(state["last_ev_ts"] if state["last_ev_ts"] is not None else st_os.st_mtime),
        "metered_exact": metered_exact,
    }
    if metered_exact:
        parsed.update({
            "input_tokens": state["metered_in"], "cache_read_tokens": state["metered_cr"],
            "output_tokens": state["metered_out"], "exact_api_spend_usd": round(state["metered_usd"], 6),
            "spend_usd": round(state["metered_usd"], 6),
        })
    if state["first_turn_tokens"] > 0:
        parsed["first_turn_tokens"] = state["first_turn_tokens"]
    if state["last_turn_input_tokens"] > 0:
        parsed["last_turn_input_tokens"] = state["last_turn_input_tokens"]
        parsed["last_turn_cache_read_tokens"] = state["last_turn_cache_read_tokens"]
    if state["cold_cache_misses"] > 0:
        parsed["cold_cache_misses"] = state["cold_cache_misses"]
        parsed["cold_cache_tokens"] = state["cold_cache_tokens"]
    if state["cache_ttl_misses"] > 0:
        parsed["cache_ttl_misses"] = state["cache_ttl_misses"]
    if state["cache_prefix_misses"] > 0:
        parsed["cache_prefix_misses"] = state["cache_prefix_misses"]
    if state["last_cache_drop_cause"]:
        parsed["last_cache_drop_cause"] = state["last_cache_drop_cause"]
    top_tools = _top_tool_bloat(state["tool_bytes_by_name"])
    if top_tools:
        parsed["top_tool_bloat"] = top_tools
    _attach_tracker_fields(parsed, tracker)
    state["parsed"] = parsed
    with _CACHE_LOCK:
        _JSONL_CURSOR.commit(path, inode=inode, byte_offset=new_offset, state=state)
    return dict(parsed)


def _init_agy_state(since_key: float | None) -> dict[str, Any]:
    return {
        "since_key": since_key, "truncated": False, "model": "", "latencies": [],
        "last_user_ts": None, "last_planner_ts": None, "sum_u_in": 0, "sum_cr": 0, "sum_out": 0,
        "sum_usd": 0.0, "has_metered": False, "first_turn_tokens": 0, "last_turn_input_tokens": 0,
        "last_turn_cache_read_tokens": 0, "cold_cache_misses": 0, "cold_cache_tokens": 0,
        "cache_ttl_misses": 0, "cache_prefix_misses": 0, "last_cache_drop_cause": "",
        "prev_cache_ts": None, "prev_cache_cr": 0, "pending_tool_names": [],
        "tool_bytes_by_name": {}, "window_user_turns": 0, "window_planner_turns": 0,
        "tracker": TurnCostTracker(), "parsed": None,
    }


def _clone_agy_state(st: dict[str, Any]) -> dict[str, Any]:
    return {
        **st, "latencies": list(st["latencies"]), "pending_tool_names": list(st["pending_tool_names"]),
        "tool_bytes_by_name": dict(st["tool_bytes_by_name"]), "tracker": st["tracker"].clone(),
        "parsed": dict(st["parsed"]) if st["parsed"] else None,
    }


def _tail_parse_antigravity_transcript(
    conv_id: str,
    brain_dir: str | Path | None = None,
    *,
    active_since_ts: float | None = None,
) -> dict[str, Any]:
    """Parse Antigravity `transcript.jsonl` incrementally via IncrementalLogCursor (exact up to 16MB)."""
    empty: dict[str, Any] = {"model": "", "turn_latencies_s": []}
    if not conv_id:
        return empty
    base = Path(brain_dir).expanduser() if brain_dir is not None else (Path.home() / ".gemini" / "antigravity" / "brain")
    path = base / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    if path.is_symlink() or not path.is_file():
        return empty
    try:
        st_os = os.stat(path)
    except OSError:
        return empty
    since_key = round(float(active_since_ts), 1) if active_since_ts is not None else None
    with _CACHE_LOCK:
        lines, inode, new_offset, st, was_reset = _AGY_CURSOR.read_delta(
            path, copy_state=_clone_agy_state, init_state=lambda: _init_agy_state(since_key),
        )
        if not was_reset and st["since_key"] != since_key:
            tmp = IncrementalLogCursor(max_cold_bytes=_AGY_CURSOR.max_cold_bytes)
            lines, inode, new_offset, st, was_reset = tmp.read_delta(
                path, copy_state=_clone_agy_state, init_state=lambda: _init_agy_state(since_key),
            )
    if not lines and not was_reset and st.get("parsed") is not None:
        out_cached = dict(st["parsed"])
        out_cached["turn_latencies_s"] = list(out_cached.get("turn_latencies_s") or [])
        return out_cached
    if was_reset and st_os.st_size > _AGY_CURSOR.max_cold_bytes:
        st["truncated"] = True
    tracker: TurnCostTracker = st["tracker"]
    for raw_line in lines:
        s = raw_line.decode("utf-8", errors="replace").strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        etype = str(obj.get("type") or "").upper()
        ev_ts = _parse_ts(obj.get("created_at") or obj.get("timestamp") or obj.get("ts"))
        in_window = active_since_ts is None or ev_ts is None or ev_ts >= active_since_ts
        if etype == "CHECKPOINT":
            tracker.record_compaction(turn=max(st["window_user_turns"], st["window_planner_turns"]), prev_context_tokens=st["last_turn_input_tokens"])
            st["last_user_ts"] = st["last_planner_ts"] = None
            st["last_turn_input_tokens"] = st["last_turn_cache_read_tokens"] = 0
            continue
        if etype == "USER_INPUT":
            if in_window:
                st["window_user_turns"] += 1
            if st["last_user_ts"] is not None and st["last_planner_ts"] is not None and st["last_planner_ts"] >= st["last_user_ts"]:
                st["latencies"].append(round(st["last_planner_ts"] - st["last_user_ts"], 3))
            st["last_user_ts"], st["last_planner_ts"] = ev_ts, None
        elif etype == "PLANNER_RESPONSE":
            raw_model = str(obj.get("model") or "").strip()
            if raw_model:
                st["model"] = raw_model
            if ev_ts is not None:
                st["last_planner_ts"] = ev_ts
            if not obj.get("tool_calls"):
                if st["last_user_ts"] is not None and ev_ts is not None and ev_ts >= st["last_user_ts"]:
                    st["latencies"].append(round(ev_ts - st["last_user_ts"], 3))
                st["last_user_ts"] = st["last_planner_ts"] = None
            else:
                for tc in obj.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        tname = str(tc.get("name") or tc.get("tool_name") or tc.get("tool") or "").strip()
                        if tname:
                            st["pending_tool_names"].append(tname)
            u_in_step, cr_step = max(0, int(obj.get("input_tokens") or 0)), max(0, int(obj.get("cache_read_tokens") or 0))
            extracted_tot = _extract_planner_tokens_from_entry(obj)
            step_tot = extracted_tot if (extracted_tot is not None and extracted_tot > 0) else (u_in_step + cr_step)
            drop_cause = ""
            if step_tot > 0:
                eff_ttl = tracker.observed_cache_ttl_sec or provider_cache_ttl_sec(raw_model or st["model"])
                drop_cause = _classify_cache_drop(
                    prev_ts=st["prev_cache_ts"], cur_ts=ev_ts, prev_cr=st["prev_cache_cr"],
                    cur_cr=cr_step, step_ctx=step_tot, ttl_sec=eff_ttl,
                )
                if drop_cause == "ttl_expired":
                    st["cache_ttl_misses"] += 1
                    st["last_cache_drop_cause"] = drop_cause
                elif drop_cause == "prefix_invalidated":
                    st["cache_prefix_misses"] += 1
                    st["last_cache_drop_cause"] = drop_cause
                if ev_ts is not None:
                    st["prev_cache_ts"] = ev_ts
                st["prev_cache_cr"] = cr_step
                if not st["truncated"] and st["first_turn_tokens"] == 0:
                    st["first_turn_tokens"] = step_tot
                st["last_turn_input_tokens"], st["last_turn_cache_read_tokens"] = step_tot, cr_step
            if in_window:
                st["window_planner_turns"] += 1
                if not st["truncated"]:
                    out = max(0, int(obj.get("output_tokens") or 0))
                    raw_think = str(obj.get("thinking") or "")
                    est_think = (len(raw_think) // 4) if raw_think else 0
                    if out > 0 and est_think > out:
                        est_think = out
                    if (u_in_step + cr_step + out) > 0:
                        step_model = raw_model or st["model"] or "gemini-4-carbon"
                        receipt = compute_proxy_call_cost(step_model, uncached_input_tokens=u_in_step, cache_read_tokens=cr_step, output_tokens=out)
                        st["sum_u_in"] += u_in_step
                        st["sum_cr"] += cr_step
                        st["sum_out"] += out
                        st["sum_usd"] += receipt.actual_billed_usd
                        st["has_metered"] = True
                        if u_in_step >= 50_000 and cr_step == 0:
                            st["cold_cache_misses"] += 1
                            st["cold_cache_tokens"] += u_in_step
                        usage_norm = NormalizedStepUsage(input_tokens=u_in_step, output_tokens=out, cache_read_tokens=cr_step, thinking_tokens=est_think)
                        tracker.record_step(
                            turn=max(st["window_user_turns"], st["window_planner_turns"]), model=step_model,
                            usage=usage_norm, actual_billed_usd=receipt.actual_billed_usd, context_tokens=step_tot,
                            cliff_multiplier=receipt.long_context_multiplier, service_tier_multiplier=receipt.service_tier_multiplier,
                            cold_cache_cause=drop_cause,
                        )
        elif etype in ("TOOL_RESPONSE", "TOOL_RESULT", "GENERIC", "FUNCTION_RESPONSE") or obj.get("tool_name"):
            tname = str(obj.get("tool_name") or obj.get("name") or (st["pending_tool_names"].pop(0) if st["pending_tool_names"] else "")).strip()
            if tname:
                bsz = _extract_payload_bytes(obj.get("output") or obj.get("result") or obj.get("content"))
                if bsz > 0:
                    st["tool_bytes_by_name"][tname] = st["tool_bytes_by_name"].get(tname, 0) + bsz

    metered_exact = bool(not st["truncated"] and st["has_metered"])
    window_turns = ((st["window_user_turns"] if st["window_user_turns"] > 0 else (1 if st["window_planner_turns"] > 0 else 0)) if active_since_ts is not None else 0)
    parsed: dict[str, Any] = {
        "model": st["model"], "transcript_path": str(path), "turn_latencies_s": list(st["latencies"]),
        "metered_exact": metered_exact, "input_tokens": st["sum_u_in"] + st["sum_cr"],
        "uncached_input_tokens": st["sum_u_in"], "cache_read_tokens": st["sum_cr"], "output_tokens": st["sum_out"],
        "spend_usd": round(st["sum_usd"], 6) if metered_exact else 0.0,
        "window_turns": window_turns, "window_planner_turns": st["window_planner_turns"] if active_since_ts is not None else 0,
        "first_turn_tokens": st["first_turn_tokens"], "last_turn_input_tokens": st["last_turn_input_tokens"],
        "last_turn_cache_read_tokens": st["last_turn_cache_read_tokens"], "cold_cache_misses": st["cold_cache_misses"],
        "cold_cache_tokens": st["cold_cache_tokens"], "cache_ttl_misses": st["cache_ttl_misses"],
        "cache_prefix_misses": st["cache_prefix_misses"], "last_cache_drop_cause": st["last_cache_drop_cause"],
        "top_tool_bloat": _top_tool_bloat(st["tool_bytes_by_name"]),
    }
    if metered_exact:
        parsed["exact_api_spend_usd"] = round(st["sum_usd"], 6)
    _attach_tracker_fields(parsed, tracker)
    st["parsed"] = parsed
    with _CACHE_LOCK:
        _AGY_CURSOR.commit(path, inode=inode, byte_offset=new_offset, state=st)
    out_res = dict(parsed)
    out_res["turn_latencies_s"] = list(st["latencies"])
    return out_res


def _discover_recent_session_files(
    cutoff_ts: float, *, claude_dir: Path | None = None, codex_dir: Path | None = None, hermes_dir: Path | None = None
) -> list[tuple[float, str, Path]]:
    global _RECENT_FILES_CACHE
    use_default_cache = (
        not wbc_is_testing()
        and claude_dir is None
        and codex_dir is None
        and hermes_dir is None
    )
    now_mono = time.monotonic()
    if use_default_cache:
        with _CACHE_LOCK:
            if (
                _RECENT_FILES_CACHE is not None
                and (now_mono - _RECENT_FILES_CACHE[0]) < _RECENT_FILES_TTL_SEC
                and abs(_RECENT_FILES_CACHE[1] - cutoff_ts) <= 5.0
            ):
                return list(_RECENT_FILES_CACHE[2])

    home = Path.home()
    c_dir = claude_dir or (home / ".claude" / "projects")
    x_dir = codex_dir or (home / ".codex" / "sessions")
    h_dir = hermes_dir or (home / ".hermes" / "sessions")
    found: list[tuple[float, str, Path]] = []

    if c_dir.is_dir():
        with contextlib.suppress(OSError), os.scandir(c_dir) as proj_it:
            for proj in proj_it:
                if proj.is_symlink() or not proj.is_dir(follow_symlinks=False):
                    continue
                with contextlib.suppress(OSError), os.scandir(proj.path) as file_it:
                    for entry in file_it:
                        if not entry.name.endswith(".jsonl") or entry.is_symlink():
                            continue
                        with contextlib.suppress(OSError):
                            st = entry.stat(follow_symlinks=False)
                            if float(st.st_mtime) >= cutoff_ts and entry.is_file(follow_symlinks=False):
                                found.append((float(st.st_mtime), "claude_code", Path(entry.path)))

    if x_dir.is_dir():
        for root, _, files in os.walk(x_dir, followlinks=False):
            for fn in files:
                if not fn.endswith(".jsonl"):
                    continue
                fp_str = os.path.join(root, fn)
                with contextlib.suppress(OSError):
                    st = os.lstat(fp_str)
                    if not os.path.islink(fp_str) and float(st.st_mtime) >= cutoff_ts:
                        found.append((float(st.st_mtime), "codex", Path(fp_str)))

    if h_dir.is_dir():
        with contextlib.suppress(OSError), os.scandir(h_dir) as file_it:
            for entry in file_it:
                if not entry.name.endswith(".jsonl") or entry.is_symlink():
                    continue
                with contextlib.suppress(OSError):
                    st = entry.stat(follow_symlinks=False)
                    if float(st.st_mtime) >= cutoff_ts and entry.is_file(follow_symlinks=False):
                        found.append((float(st.st_mtime), "hermes", Path(entry.path)))

    found.sort(key=lambda item: item[0], reverse=True)
    result = found[:_MAX_FILE_SESSIONS]
    if use_default_cache:
        with _CACHE_LOCK:
            _RECENT_FILES_CACHE = (time.monotonic(), cutoff_ts, result)
    return list(result)


def _join_immune_signals(
    session: dict[str, Any], *, ws_root: Path, dirty_count: int, streak_state: dict[str, Any], run_dir: Path | None = None
) -> dict[str, Any]:
    import stat as stat_mod

    sid = str(session["id"])
    turn_path = _turn_state_path(sid, run_dir=run_dir)
    turn_state: dict[str, Any] = {}
    try:
        tst = os.lstat(turn_path)
        if stat_mod.S_ISREG(tst.st_mode):
            loaded = json.loads(turn_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                turn_state = loaded
    except (OSError, json.JSONDecodeError):
        pass
    edited_files = [str(f) for f in (turn_state.get("edited_files") or []) if str(f).strip()]
    s_streak = streak_state.get(sid) if isinstance(streak_state.get(sid), dict) else {}
    cwd = str(session.get("cwd") or "")
    ws_str = str(ws_root)
    same_ws = not cwd or cwd == ws_str or (os.path.expanduser(cwd) == ws_str) or (Path(cwd).expanduser().resolve() == ws_root)
    session.update({
        "edited_files": edited_files, "last_edit_ts": float(turn_state.get("last_edit_ts") or 0.0),
        "last_test_pass_ts": float(turn_state.get("last_test_pass_ts") or 0.0),
        "fix_loop_fail_streak": int(s_streak.get("fix_loop_fail_streak") or 0),
        "qa_fail_count": int(s_streak.get("qa_fail_count") or 0),
        "edits": dict(s_streak.get("edits") or {}) if isinstance(s_streak.get("edits"), dict) else {},
        "uncommitted_files": dirty_count if same_ws else 0,
        "has_plan": any(is_plan_artifact_path(fp) for fp in edited_files),
    })
    return session


def _probe_local_metal(local_status: dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(local_status, dict):
        return local_status
    label = "Metal AST (<5ms) + Local MLX"
    try:
        from whole_body_compute.telemetry_pro import bicameral_shield

        label = bicameral_shield._detect_live_l1_engine_short()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Local MLX probe skipped: %s", exc)
    return {"id": "local-mlx", "name": label, "level": "ok", "ok": True, "note": "warm"}


def _probe_ram(ram_info: dict[str, Any] | None = None) -> dict[str, Any]:
    used = total = swap_gb = 0.0
    label_override = ""
    if isinstance(ram_info, dict):
        used = float(ram_info.get("used_gb") or 0.0)
        total = float(ram_info.get("total_gb") or 0.0)
        swap_gb = float(ram_info.get("swap_used_gb") or 0.0)
        label_override = str(ram_info.get("label") or "")
    else:
        try:
            mem = psutil.virtual_memory()
            total = round(mem.total / (1024**3), 1)
            free = round(mem.available / (1024**3), 1)
            used = round(max(0.0, total - free), 1)
            try:
                swap_gb = round(psutil.swap_memory().used / (1024**3), 2)
            except (OSError, RuntimeError):
                swap_gb = 0.0
        except Exception as exc:  # noqa: BLE001
            logger.debug("RAM vitals probe skipped: %s", exc)
    pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
    if pct >= 92.0 or swap_gb >= 4.0:
        level, note = "critical", "critical memory pressure"
    elif pct >= 85.0 or swap_gb >= 2.0:
        level, note = "warn", "high memory pressure"
    else:
        level, note = "ok", ""
    out: dict[str, Any] = {
        "used_gb": round(used, 1),
        "total_gb": round(total, 1),
        "pct": pct,
        "level": level,
        "label": label_override or f"RAM {round(used)} / {round(total)} GB",
    }
    if note:
        out["note"] = note
    return out


def _is_archived_session(obj: dict[str, Any]) -> bool:
    return bool(
        obj.get("archived")
        or obj.get("is_archived")
        or str(obj.get("status") or "").lower() == "archived"
    )


def _is_benchmark_session(title: str, tags: list[str] | None = None, session_id: str = "") -> bool:
    lower_tags = {str(t).strip().lower() for t in (tags or ()) if str(t).strip()}
    if lower_tags & {"benchmark", "bench", "ale-v11", "ale-v10", "swe-bench", "swebench"}:
        return True
    if any(t.startswith(("ale-v", "swebench")) for t in lower_tags):
        return True
    t_low = str(title or "").strip().lower()
    if t_low.startswith(("ale-v", "swe-bench", "swebench")):
        return True
    if "/tmp/wbc_" in t_low or "wbc_bench" in t_low or "wbc_ale" in t_low:
        return True
    sid_low = str(session_id or "").strip().lower()
    return sid_low.startswith(("ale-v", "wbc_bench", "wbc_ale"))


def _load_antigravity_summaries_meta() -> tuple[set[str], dict[str, dict[str, str]]]:
    """Read archived IDs and title/agent/parent metadata from conversation_summaries.db (read-only)."""
    global _SUMMARIES_META_CACHE
    import sqlite3

    db_path = Path.home() / ".gemini" / "antigravity" / "conversation_summaries.db"
    try:
        db_st = db_path.stat()
    except OSError:
        return set(), {}
    wal_path = db_path.with_name(f"{db_path.name}-wal")
    try:
        wal_st = wal_path.stat()
        wal_sig = (wal_st.st_mtime_ns, wal_st.st_size)
    except OSError:
        wal_sig = (0, 0)
    sig = (db_st.st_mtime_ns, db_st.st_size, wal_sig[0], wal_sig[1])
    with _CACHE_LOCK:
        if _SUMMARIES_META_CACHE is not None and _SUMMARIES_META_CACHE[0] == sig:
            return set(_SUMMARIES_META_CACHE[1]), dict(_SUMMARIES_META_CACHE[2])

    archived_ids: set[str] = set()
    meta_by_id: dict[str, dict[str, str]] = {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        try:
            with contextlib.suppress(sqlite3.Error):
                rows = conn.execute(
                    "SELECT DISTINCT conversation_id FROM conversations_fts WHERE archived = 1"
                ).fetchall()
                archived_ids = {str(r[0]) for r in rows if r and r[0]}
            with contextlib.suppress(sqlite3.Error):
                rows = conn.execute(
                    "SELECT conversation_id, title, agent_name, parent_conversation_id FROM conversation_summaries"
                ).fetchall()
                for cid, title, agent_name, parent_id in rows:
                    if not cid:
                        continue
                    meta_by_id[str(cid)] = {
                        "title": str(title or "").strip(),
                        "agent_name": str(agent_name or "").strip(),
                        "parent_id": str(parent_id or "").strip(),
                    }
            with contextlib.suppress(sqlite3.Error):
                rows = conn.execute(
                    "SELECT conversation_id, parent_id FROM conversation_parents"
                ).fetchall()
                for cid, parent_id in rows:
                    cid_s = str(cid or "").strip()
                    pid_s = str(parent_id or "").strip()
                    if not cid_s or not pid_s:
                        continue
                    cur = meta_by_id.get(cid_s)
                    if cur is None:
                        meta_by_id[cid_s] = {
                            "title": "",
                            "agent_name": "",
                            "parent_id": pid_s,
                            "is_side_question": "1",
                        }
                    elif not cur.get("parent_id"):
                        cur["parent_id"] = pid_s
                        if not cur.get("agent_name"):
                            cur["is_side_question"] = "1"
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return set(), {}
    with _CACHE_LOCK:
        _SUMMARIES_META_CACHE = (sig, archived_ids, meta_by_id)
    return set(archived_ids), dict(meta_by_id)


def _load_antigravity_archived_ids() -> set[str]:
    """Read archived Antigravity conversation IDs from conversation_summaries.db (read-only)."""
    archived_ids, _ = _load_antigravity_summaries_meta()
    return archived_ids


def _has_archived_ancestor(cid: str, archived_ids: set[str], meta_by_id: dict[str, dict[str, str]]) -> bool:
    seen: set[str] = set()
    cur = str((meta_by_id.get(cid) or {}).get("parent_id") or "")
    while cur and cur not in seen:
        if cur in archived_ids:
            return True
        seen.add(cur)
        cur = str((meta_by_id.get(cur) or {}).get("parent_id") or "")
    return False


def _format_antigravity_name(
    cid: str,
    conv_title: str,
    short_id: str,
    meta_by_id: dict[str, dict[str, str]],
) -> str:
    meta = meta_by_id.get(cid) or {}
    agent_name = str(meta.get("agent_name") or "").strip()
    parent_id = str(meta.get("parent_id") or "").strip()
    is_side_q = bool(meta.get("is_side_question")) and not agent_name
    if agent_name or parent_id:
        parent_title = str((meta_by_id.get(parent_id) or {}).get("title") or "").strip() if parent_id else ""
        own_title = conv_title.strip() or str(meta.get("title") or "").strip()
        if is_side_q:
            has_own_title = bool(own_title and own_title != short_id and own_title != parent_title)
            role = own_title if has_own_title else "Side question"
            if parent_title:
                return _clean_name(f"{role} · {parent_title}", short_id or role)
            return _clean_name(role, short_id)
        role = agent_name or "subagent"
        if parent_title:
            return _clean_name(f"{role} · {parent_title}", short_id or role)
        if own_title and own_title != short_id:
            return _clean_name(f"{role} · {own_title}", short_id or role)
        return _clean_name(role, short_id)
    best_title = conv_title.strip() or str(meta.get("title") or "").strip()
    return _clean_name(best_title, short_id)


def _collect_grok_build_sessions(
    cutoff_ts: float,
    *,
    active_since_ts: float | None = None,
    hours: float,
    now_ts: float,
    grok_build_dir: str | Path | None = None,
    ws_root: Path,
    dirty_count: int,
    streak_state: dict[str, Any],
    run_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect active Grok Build sessions via the read-only native scanner."""
    _ = active_since_ts
    try:
        from whole_body_compute.finops.grok_build_audit import inspect_grok_build_native

        telemetry = inspect_grok_build_native(grok_build_dir=grok_build_dir, days=0, since_ts=cutoff_ts, now=now_ts)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Grok Build session scan skipped: %s", exc)
        return []

    raw_sessions = list(telemetry.get("sessions") or [])
    raw_sessions.sort(key=lambda s: float(s.get("updated_at_s") or 0.0), reverse=True)
    out: list[dict[str, Any]] = []
    for sess in raw_sessions[:_MAX_FILE_SESSIONS]:
        sid = str(sess.get("session_id") or "").strip()
        if not sid or bool(sess.get("is_archived")):
            continue
        updated_s = float(sess.get("updated_at_s") or 0.0)
        if updated_s < cutoff_ts:
            continue
        turns = max(0, int(sess.get("turns") or 0))
        in_tok = max(0, int(sess.get("input_tokens") or 0))
        out_tok = max(0, int(sess.get("output_tokens") or 0))
        est_spend = max(0.0, float(sess.get("estimated_spend_usd") or 0.0))
        if (in_tok + out_tok) <= 0 and est_spend <= 0.0:
            # Skip credit-gated / aborted 0-token sessions so they don't emit false-positive overkill chips.
            continue
        model = str(sess.get("primary_model") or "grok-4.7")
        raw_live_ctx = int(sess.get("live_context_tokens") or 0)
        live_ctx_tokens = (
            raw_live_ctx
            if raw_live_ctx > 0
            else (round(in_tok / max(1, turns)) if (turns > 0 and in_tok > 0) else in_tok)
        )
        ctx_window = resolve_model_context_window(model, harness_id="grok_build")
        csi = min(1.0, round(live_ctx_tokens / max(1, ctx_window), 3))
        if live_ctx_tokens > 0:
            ctx_pct_source = "estimated"
            ctx_pct: int | None = min(100, round(100 * live_ctx_tokens / max(1, ctx_window)))
        else:
            ctx_pct_source = "unknown"
            ctx_pct = None
        ws_paths = sess.get("workspace_paths") or []
        cwd = str(ws_paths[0]).strip() if isinstance(ws_paths, list) and ws_paths else ""
        raw_title = str(sess.get("title") or "").strip()
        out.append(_join_immune_signals({
            "id": sid,
            "harness_id": "grok_build",
            "harness_name": "Grok Build",
            "name": _clean_name(raw_title, fallback=f"Grok {sid[:8]}"),
            "model": model,
            "cwd": cwd,
            "csi": csi,
            "ctx_window": ctx_window,
            "ctx_pct": ctx_pct,
            "ctx_pct_source": ctx_pct_source,
            "live_context_tokens": live_ctx_tokens,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "estimated_spend_usd": est_spend,
            "spend_usd": est_spend,
            "metered_exact": False,
            "turns": turns,
            "planner_turns": turns,
            "compaction_count": 0,
            "flushed": False,
            "turn_latencies_s": [],
            "last_activity_ts": updated_s,
        }, ws_root=ws_root, dirty_count=dirty_count, streak_state=streak_state, run_dir=run_dir))
    return out


def _parse_grok_bot_utc_ts(raw_ts: Any) -> float:
    """Parse Grok Bot `last_activity_utc` (e.g. `'2026-12-21 14:17 UTC'`) to epoch seconds."""
    text = str(raw_ts or "").strip()
    if not text:
        return 0.0
    if text.endswith(" UTC"):
        try:
            return datetime.datetime.strptime(text, "%Y-%m-%d %H:%M UTC").replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            pass
    return _parse_ts(text) or 0.0


def _collect_grok_bot_sessions(
    cutoff_ts: float,
    *,
    active_since_ts: float | None = None,
    hours: float,
    now_ts: float,
    grok_bot_dir: str | Path | None = None,
    ws_root: Path,
    dirty_count: int,
    streak_state: dict[str, Any],
    run_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect active Grok Bot threads via the read-only local audit scanner."""
    _ = hours
    eff_active = float(active_since_ts) if active_since_ts is not None else cutoff_ts
    try:
        from whole_body_compute.finops.grok_audit import inspect_grok_bot_telemetry

        telemetry = inspect_grok_bot_telemetry(grok_dir=grok_bot_dir, since_ts=cutoff_ts, now=now_ts)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Grok Bot session scan skipped: %s", exc)
        return []

    raw_bots = list(telemetry.get("active_bots") or [])
    parsed: list[tuple[float, dict[str, Any]]] = []
    for bot in raw_bots:
        bid = str(bot.get("bot_id") or "").strip()
        if not bid:
            continue
        updated_s = _parse_grok_bot_utc_ts(bot.get("last_activity_utc"))
        if updated_s < cutoff_ts:
            continue
        parsed.append((updated_s, bot))

    parsed.sort(key=lambda item: item[0], reverse=True)
    today_bots_by_id: dict[str, dict[str, Any]] | None = None
    if eff_active > cutoff_ts and any(updated_s >= eff_active for updated_s, _ in parsed[:_MAX_FILE_SESSIONS]):
        try:
            from whole_body_compute.finops.grok_audit import inspect_grok_bot_telemetry

            today_tel = inspect_grok_bot_telemetry(grok_dir=grok_bot_dir, since_ts=eff_active, now=now_ts)
            today_bots_by_id = {
                str(b.get("bot_id") or "").strip(): b
                for b in (today_tel.get("active_bots") or [])
                if str(b.get("bot_id") or "").strip()
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("Grok Bot today slice skipped: %s", exc)
            today_bots_by_id = {}

    out: list[dict[str, Any]] = []
    for updated_s, bot in parsed[:_MAX_FILE_SESSIONS]:
        bid = str(bot.get("bot_id") or "").strip()
        if today_bots_by_id is not None and updated_s >= eff_active and bid in today_bots_by_id:
            bot = today_bots_by_id[bid]
        turns = max(0, int(bot.get("turns") or 0))
        in_tok = max(0, int(bot.get("input_tokens") or 0))
        out_tok = max(0, int(bot.get("output_tokens") or 0))
        est_spend = max(
            0.0,
            float(bot.get("cached_blended_spend_usd") or bot.get("modeled_spend_usd") or 0.0),
        )
        has_exact_ctx = bool(bot.get("live_context_tokens") and int(bot["live_context_tokens"]) > 0)
        live_ctx_tokens = int(bot["live_context_tokens"]) if has_exact_ctx else (round(in_tok / max(1, turns)) if (turns > 0 and in_tok > 0) else in_tok)
        ctx_window = resolve_model_context_window("grok-4", harness_id="grok_bot")
        csi = min(1.0, round(live_ctx_tokens / max(1, ctx_window), 3))
        if has_exact_ctx:
            ctx_pct_source = "exact"
            ctx_pct: int | None = min(100, round(100 * live_ctx_tokens / max(1, ctx_window)))
        elif live_ctx_tokens > 0:
            ctx_pct_source = "estimated"
            ctx_pct = min(100, round(100 * live_ctx_tokens / max(1, ctx_window)))
        else:
            ctx_pct_source = "unknown"
            ctx_pct = None
        raw_name = str(bot.get("name") or "").strip()
        out.append(_join_immune_signals({
            "id": bid,
            "harness_id": "grok_bot",
            "harness_name": "Grok Bot",
            "name": _clean_name(raw_name, fallback=f"Grok Bot {bid[:8]}"),
            "model": "grok-4",
            "cwd": "",
            "csi": csi,
            "ctx_window": ctx_window,
            "ctx_pct": ctx_pct,
            "ctx_pct_source": ctx_pct_source,
            "live_context_tokens": live_ctx_tokens,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "estimated_spend_usd": est_spend,
            "spend_usd": est_spend,
            "metered_exact": False,
            "turns": turns,
            "planner_turns": turns,
            "compaction_count": 0,
            "flushed": False,
            "turn_latencies_s": [],
            "last_activity_ts": updated_s,
        }, ws_root=ws_root, dirty_count=dirty_count, streak_state=streak_state, run_dir=run_dir))
    return out


def collect_active_harness_threads(
    *, hours: float = 24.0, since_ts: float | None = None, active_since_ts: float | None = None, now_ts: float | None = None, brain_dir: str | Path | None = None,
    dot_store: Any = None, claude_dir: str | Path | None = None, codex_dir: str | Path | None = None,
    hermes_dir: str | Path | None = None, grok_build_dir: str | Path | None = None,
    grok_bot_dir: str | Path | None = None,
    workspace_root: str | Path | None = None, run_dir: str | Path | None = None,
    streak_file: str | Path | None = None, dirty_files_count: int | None = None,
    local_status: dict[str, Any] | None = None,
    include_archived: bool = False,
) -> list[dict[str, Any]]:
    """Collect active sessions across Antigravity, Claude Code, Codex, Hermes, Grok Build, Grok Bot, and Local Metal."""
    now = float(now_ts if now_ts is not None else time.time())
    if since_ts is not None:
        cutoff = float(since_ts)
        eff_hours = max(0.1, (now - cutoff) / 3600.0)
    else:
        eff_hours = max(0.1, float(hours))
        cutoff = now - eff_hours * 3600.0
    eff_active_cutoff = float(active_since_ts) if active_since_ts is not None else cutoff
    ws_root = Path(workspace_root).expanduser().resolve() if workspace_root else Path.cwd().resolve()
    dirty_cnt = int(dirty_files_count) if dirty_files_count is not None else _read_git_dirty_count(ws_root, now_ts=now)
    resolved_run = Path(run_dir) if run_dir is not None else None
    streak_state = _load_streak_state_dict(Path(streak_file) if streak_file is not None else _get_bbb_streak_file())
    sessions: list[dict[str, Any]] = []

    parallel = not wbc_is_testing()
    files_fut = gbuild_fut = gbot_fut = None
    if parallel:
        files_fut = _COLLECTOR_POOL.submit(
            _discover_recent_session_files,
            cutoff,
            claude_dir=Path(claude_dir) if claude_dir else None,
            codex_dir=Path(codex_dir) if codex_dir else None,
            hermes_dir=Path(hermes_dir) if hermes_dir else None,
        )
        gbuild_fut = _COLLECTOR_POOL.submit(
            _collect_grok_build_sessions,
            cutoff,
            active_since_ts=eff_active_cutoff,
            hours=eff_hours,
            now_ts=now,
            grok_build_dir=grok_build_dir,
            ws_root=ws_root,
            dirty_count=dirty_cnt,
            streak_state=streak_state,
            run_dir=resolved_run,
        )
        gbot_fut = _COLLECTOR_POOL.submit(
            _collect_grok_bot_sessions,
            cutoff,
            active_since_ts=eff_active_cutoff,
            hours=eff_hours,
            now_ts=now,
            grok_bot_dir=grok_bot_dir,
            ws_root=ws_root,
            dirty_count=dirty_cnt,
            streak_state=streak_state,
            run_dir=resolved_run,
        )

    archived_agy_ids, agy_meta = _load_antigravity_summaries_meta()
    exclude_ids = set(archived_agy_ids) if not include_archived else None
    try:
        agy = get_active_conversations_telemetry(
            brain_dir=brain_dir,
            dot_store=dot_store,
            fade_window_hours=eff_hours,
            include_flushed=True,
            include_archived=include_archived,
            exclude_conv_ids=exclude_ids,
            sort_by="recent",
            now_ts=now,
            max_conversations=60,
            min_mtime=cutoff,
        )
    except ProUpgradeRequiredError:
        logger.debug("Skipping Antigravity telemetry in Community mode (ProUpgradeRequiredError)")
        agy = {"conversations": []}
    agy_convs = list(agy.get("conversations") or [])
    # Merge live ConversationService metadata (archived state, parent links, titles) over SQLite cache.
    for conv in agy_convs:
        cid = str(conv.get("conv_id") or "")
        if not cid:
            continue
        if conv.get("archived"):
            archived_agy_ids.add(cid)
        live_parent = str(conv.get("parent_conversation_id") or "").strip()
        live_title = str(conv.get("title") or "").strip()
        if live_parent or live_title:
            cur_meta = dict(agy_meta.get(cid) or {})
            if live_parent and not cur_meta.get("parent_id"):
                cur_meta["parent_id"] = live_parent
            if live_title and not cur_meta.get("title"):
                cur_meta["title"] = live_title
            agy_meta[cid] = cur_meta
    for conv in agy_convs:
        cid = str(conv.get("conv_id") or "")
        is_archived = (
            _is_archived_session(conv)
            or cid in archived_agy_ids
            or _has_archived_ancestor(cid, archived_agy_ids, agy_meta)
        )
        if is_archived and not include_archived:
            continue
        last_act = float(conv.get("last_activity_ts") or 0.0)
        if last_act < cutoff:
            continue
        live_tok = int(conv.get("live_context_tokens") or 0)
        csi = float(conv.get("csi") or 0.0)
        if live_tok > 0:
            csi = max(csi, min(1.0, round(live_tok / 200_000.0, 3)))
        display_name = _format_antigravity_name(cid, str(conv.get("title") or ""), str(conv.get("short_id") or ""), agy_meta)
        agy_since = eff_active_cutoff if last_act >= eff_active_cutoff else None
        agy_tail = _tail_parse_antigravity_transcript(cid, brain_dir=brain_dir, active_since_ts=agy_since)
        agy_model = str(agy_tail["model"] or "")
        ctx_window = resolve_model_context_window(agy_model, harness_id="antigravity")
        if live_tok > 0:
            ctx_pct_source = "exact" if bool(conv.get("live_tokens_exact")) else "estimated"
            ctx_pct: int | None = min(100, round(100 * live_tok / max(1, ctx_window)))
        else:
            ctx_pct_source = "unknown"
            ctx_pct = None
        run_state = str(conv.get("run_state") or "").strip()
        is_running = bool(conv.get("is_running")) or run_state == "RUN_STATE_RUNNING"
        conv_tags = [str(t).strip() for t in (conv.get("tags") or []) if str(t).strip()]
        is_benchmark = _is_benchmark_session(display_name, conv_tags, cid) or _is_benchmark_session(str(conv.get("title") or ""), conv_tags, cid)
        sess_dict: dict[str, Any] = {
            "id": cid, "harness_id": "antigravity", "harness_name": "Antigravity", "name": display_name,
            "model": agy_model, "csi": csi, "ctx_window": ctx_window, "ctx_pct": ctx_pct,
            "ctx_pct_source": ctx_pct_source, "live_context_tokens": live_tok,
            "turns": int(conv.get("turns") or 0), "planner_turns": int(conv.get("planner_turns") or 0), "compaction_count": int(conv.get("compaction_count") or 0),
            "flushed": bool(conv.get("flushed")), "turn_latencies_s": agy_tail["turn_latencies_s"], "last_activity_ts": last_act,
            "is_running": is_running,
        }
        if is_archived:
            sess_dict["archived"] = True
        if is_benchmark:
            sess_dict["is_benchmark"] = True
        if conv_tags:
            sess_dict["tags"] = conv_tags
        if run_state:
            sess_dict["run_state"] = run_state
        meta_entry = agy_meta.get(cid) or {}
        parent_cid = str(meta_entry.get("parent_id") or "").strip()
        agent_name = str(meta_entry.get("agent_name") or "").strip()
        is_side_q = bool(meta_entry.get("is_side_question")) and not agent_name
        if is_side_q:
            sess_dict["is_side_question"] = True
            if parent_cid:
                sess_dict["parent_conversation_id"] = parent_cid
        elif parent_cid or agent_name:
            sess_dict["is_subagent"] = True
            if parent_cid:
                sess_dict["parent_conversation_id"] = parent_cid
        if agy_tail.get("transcript_path"):
            sess_dict["transcript_path"] = str(agy_tail["transcript_path"])
        if agy_tail.get("metered_exact"):
            sess_dict["input_tokens"] = int(agy_tail.get("input_tokens") or 0)
            sess_dict["uncached_input_tokens"] = int(agy_tail.get("uncached_input_tokens") or 0)
            sess_dict["cache_read_tokens"] = int(agy_tail.get("cache_read_tokens") or 0)
            sess_dict["output_tokens"] = int(agy_tail.get("output_tokens") or 0)
            sess_dict["exact_api_spend_usd"] = float(agy_tail.get("exact_api_spend_usd") or agy_tail.get("spend_usd") or 0.0)
            sess_dict["spend_usd"] = float(agy_tail.get("spend_usd") or 0.0)
            sess_dict["metered_exact"] = True
        if int(agy_tail.get("first_turn_tokens") or 0) > 0:
            sess_dict["first_turn_tokens"] = int(agy_tail["first_turn_tokens"])
        if int(agy_tail.get("last_turn_input_tokens") or 0) > 0:
            sess_dict["last_turn_input_tokens"] = int(agy_tail["last_turn_input_tokens"])
            sess_dict["last_turn_cache_read_tokens"] = int(agy_tail.get("last_turn_cache_read_tokens") or 0)
        if int(agy_tail.get("cold_cache_misses") or 0) > 0:
            sess_dict["cold_cache_misses"] = int(agy_tail["cold_cache_misses"])
            sess_dict["cold_cache_tokens"] = int(agy_tail["cold_cache_tokens"])
        if int(agy_tail.get("cache_ttl_misses") or 0) > 0:
            sess_dict["cache_ttl_misses"] = int(agy_tail["cache_ttl_misses"])
        if int(agy_tail.get("cache_prefix_misses") or 0) > 0:
            sess_dict["cache_prefix_misses"] = int(agy_tail["cache_prefix_misses"])
        if agy_tail.get("last_cache_drop_cause"):
            sess_dict["last_cache_drop_cause"] = str(agy_tail["last_cache_drop_cause"])
        if agy_tail.get("top_tool_bloat"):
            sess_dict["top_tool_bloat"] = list(agy_tail["top_tool_bloat"])
        for tkey in ("cache_write_tokens", "cache_write_1h_tokens", "thinking_tokens", "observed_cache_ttl_sec", "models_used", "compaction_count", "web_search_requests", "service_tier_max_mult", "turn_cost_sparkline", "cost_inflections"):
            if agy_tail.get(tkey):
                sess_dict[tkey] = max(int(sess_dict.get("compaction_count") or 0), int(agy_tail[tkey])) if tkey == "compaction_count" else agy_tail[tkey]
        if agy_since is not None and int(agy_tail.get("window_turns") or 0) > 0:
            sess_dict["turns"] = int(agy_tail["window_turns"])
            sess_dict["planner_turns"] = int(agy_tail.get("window_planner_turns") or agy_tail["window_turns"])
        sessions.append(_join_immune_signals(sess_dict, ws_root=ws_root, dirty_count=dirty_cnt, streak_state=streak_state, run_dir=resolved_run))

    h_names = {"claude_code": "Claude Code", "codex": "Codex", "hermes": "Hermes"}
    recent_files = (
        files_fut.result()
        if files_fut is not None
        else _discover_recent_session_files(
            cutoff, claude_dir=Path(claude_dir) if claude_dir else None,
            codex_dir=Path(codex_dir) if codex_dir else None, hermes_dir=Path(hermes_dir) if hermes_dir else None,
        )
    )
    for mt, h_id, fp in recent_files:
        with contextlib.suppress(OSError):
            file_since = eff_active_cutoff if mt >= eff_active_cutoff else None
            p = _tail_parse_jsonl(fp, h_id, active_since_ts=file_since)
            if float(p.get("last_activity_ts") or 0.0) < cutoff:
                continue
            p["id"] = p.pop("session_id")
            p["name"] = p.pop("title")
            p.update({"harness_id": h_id, "harness_name": h_names[h_id], "flushed": False, "transcript_path": str(fp)})
            sessions.append(_join_immune_signals(p, ws_root=ws_root, dirty_count=dirty_cnt, streak_state=streak_state, run_dir=resolved_run))

    sessions.extend(
        gbuild_fut.result()
        if gbuild_fut is not None
        else _collect_grok_build_sessions(
            cutoff, active_since_ts=eff_active_cutoff, hours=eff_hours, now_ts=now, grok_build_dir=grok_build_dir,
            ws_root=ws_root, dirty_count=dirty_cnt, streak_state=streak_state, run_dir=resolved_run,
        )
    )
    sessions.extend(
        gbot_fut.result()
        if gbot_fut is not None
        else _collect_grok_bot_sessions(
            cutoff, active_since_ts=eff_active_cutoff, hours=eff_hours, now_ts=now, grok_bot_dir=grok_bot_dir,
            ws_root=ws_root, dirty_count=dirty_cnt, streak_state=streak_state, run_dir=resolved_run,
        )
    )
    sessions.append({**_probe_local_metal(local_status), "harness_id": "local_metal", "harness_name": "Local Metal", "is_hardware": True})
    return sessions
