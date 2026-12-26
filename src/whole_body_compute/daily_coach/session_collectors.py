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
_HEAD_BYTES = 4 * 1024
_TAIL_BYTES, _TAIL_FALLBACK_BYTES, _MAX_FILE_SESSIONS, _JSONL_CACHE_MAX, _GIT_STATUS_TTL_SEC = 32 * 1024, 512 * 1024, 15, 256, 5.0
_MAX_FULL_JSONL_BYTES, _MAX_FULL_AGY_BYTES = 2 * 1024 * 1024, 4 * 1024 * 1024
_CACHE_LOCK = threading.Lock()
_JSONL_TAIL_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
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


def _tail_parse_jsonl(
    path: Path,
    harness_id: str,
    *,
    active_since_ts: float | None = None,
) -> dict[str, Any]:
    """Parse session JSONL (full when <=2MB for exact metered spend, tail-parse otherwise) with LRU cache."""
    st = os.stat(path)
    since_key = round(float(active_since_ts), 1) if active_since_ts is not None else None
    cache_key = (str(path), st.st_ino, st.st_mtime_ns, st.st_size, since_key)
    with _CACHE_LOCK:
        cached = _JSONL_TAIL_CACHE.get(cache_key)
        if cached is not None:
            _JSONL_TAIL_CACHE.move_to_end(cache_key)
            return dict(cached)

    not_truncated = st.st_size <= _MAX_FULL_JSONL_BYTES
    head_lines: list[str] = []
    if not_truncated:
        lines = path.read_bytes().decode("utf-8", errors="replace").splitlines()
    else:
        with path.open("rb") as fh:
            head_lines = fh.read(_HEAD_BYTES).decode("utf-8", errors="replace").splitlines()
            fh.seek(st.st_size - _TAIL_BYTES)
            lines = fh.read(_TAIL_BYTES).decode("utf-8", errors="replace").splitlines()
        if lines:
            lines = lines[1:]

    session_id, title, model, cwd = path.stem, "", "", ""
    explicit_ctx_window: int | None = None
    ctx_tokens = 0
    saw_compaction_in_tail = False
    active_tail_bytes = 0
    if head_lines:
        for hline in head_lines:
            hs = hline.strip()
            if not hs.startswith("{"):
                continue
            try:
                hobj = json.loads(hs)
            except json.JSONDecodeError:
                continue
            if not isinstance(hobj, dict):
                continue
            session_id = str(hobj.get("sessionId") or hobj.get("session_id") or session_id)
            cwd = cwd or str(hobj.get("cwd") or "")
            if harness_id == "codex":
                hpayload = hobj.get("payload") if isinstance(hobj.get("payload"), dict) else {}
                hetype = str(hobj.get("type") or "").lower()
                raw_hm = str(hpayload.get("model") or hobj.get("model") or "").strip()
                if raw_hm and raw_hm != "<synthetic>":
                    model = model or raw_hm
                if hetype == "session_meta":
                    session_id = str(hpayload.get("id") or hpayload.get("session_id") or session_id)
                    cwd = str(hpayload.get("cwd") or cwd)
                    if hpayload.get("context_window"):
                        explicit_ctx_window = max(1, int(hpayload["context_window"]))
                elif hetype == "event_msg" and str(hpayload.get("type") or "") == "task_started" and hpayload.get("model_context_window"):
                    explicit_ctx_window = max(1, int(hpayload["model_context_window"]))
    first_turn_tokens = 0
    last_turn_input_tokens = 0
    last_turn_cache_read_tokens = 0
    cold_cache_misses = 0
    cold_cache_tokens = 0
    cache_ttl_misses = 0
    cache_prefix_misses = 0
    last_cache_drop_cause = ""
    prev_cache_ts: float | None = None
    prev_cache_cr = 0
    tool_use_names: dict[str, str] = {}
    tool_bytes_by_name: dict[str, int] = {}
    turns = planner_turns = compaction_count = 0
    last_user_ts: float | None = None
    last_ev_ts: float | None = None
    latencies: list[float] = []
    seen_msg_ids: set[str] = set()
    seen_usage_by_msg: dict[str, tuple[str, int, int, int, int]] = {}
    anon_msg_idx = 0
    prev_tot_tuple: tuple[int, int, int, int] | None = None
    codex_metered_in = codex_metered_cr = codex_metered_out = 0
    codex_metered_usd = 0.0
    codex_has_metered = False

    def _parse_lines(raw_lines: list[str]) -> None:
        nonlocal session_id, title, model, cwd, ctx_tokens, explicit_ctx_window
        nonlocal saw_compaction_in_tail, active_tail_bytes
        nonlocal first_turn_tokens, last_turn_input_tokens, last_turn_cache_read_tokens
        nonlocal cold_cache_misses, cold_cache_tokens
        nonlocal cache_ttl_misses, cache_prefix_misses, last_cache_drop_cause, prev_cache_ts, prev_cache_cr
        nonlocal turns, planner_turns, compaction_count, last_user_ts, last_ev_ts
        nonlocal anon_msg_idx, prev_tot_tuple
        nonlocal codex_metered_in, codex_metered_cr, codex_metered_out, codex_metered_usd, codex_has_metered
        for line in raw_lines:
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            session_id = str(obj.get("sessionId") or obj.get("session_id") or session_id)
            cwd = cwd or str(obj.get("cwd") or "")
            ev_ts = _parse_ts(obj.get("timestamp") or obj.get("ts"))
            if ev_ts is not None and (last_ev_ts is None or ev_ts > last_ev_ts):
                last_ev_ts = ev_ts
            in_window = active_since_ts is None or ev_ts is None or ev_ts >= active_since_ts
            etype, subtype = str(obj.get("type") or "").lower(), str(obj.get("subtype") or "").lower()
            if etype == "checkpoint" or subtype == "compact_boundary":
                compaction_count += 1
                ctx_tokens = 0
                saw_compaction_in_tail = True
                active_tail_bytes = 0
                if active_since_ts is None:
                    turns = 0
                    planner_turns = 0
                continue
            active_tail_bytes += len(line) + 1
            if etype == "last-prompt" and obj.get("lastPrompt"):
                title = str(obj["lastPrompt"])
                continue
            if harness_id == "codex":
                payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
                raw_codex_model = str(payload.get("model") or obj.get("model") or "").strip()
                if raw_codex_model and raw_codex_model != "<synthetic>":
                    model = raw_codex_model
                if etype == "session_meta":
                    session_id = str(payload.get("id") or payload.get("session_id") or session_id)
                    cwd = str(payload.get("cwd") or cwd)
                    if payload.get("context_window"):
                        explicit_ctx_window = max(1, int(payload["context_window"]))
                elif etype == "event_msg":
                    ptype = str(payload.get("type") or "")
                    if ptype == "task_started" and payload.get("model_context_window"):
                        explicit_ctx_window = max(1, int(payload["model_context_window"]))
                    elif ptype == "token_count":
                        info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
                        tot_u = info.get("total_token_usage") if isinstance(info.get("total_token_usage"), dict) else {}
                        last_u = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else info
                        ctx_in = int(last_u.get("input_tokens") or 0)
                        ctx_cr = int(last_u.get("cached_input_tokens") or 0)
                        step_ctx = max(ctx_in, ctx_cr)
                        if step_ctx > 0:
                            from whole_body_compute.local.reflex_gate.policy_guards import (
                                provider_cache_ttl_sec,
                            )

                            drop_cause = _classify_cache_drop(
                                prev_ts=prev_cache_ts,
                                cur_ts=ev_ts,
                                prev_cr=prev_cache_cr,
                                cur_cr=max(0, ctx_cr),
                                step_ctx=step_ctx,
                                ttl_sec=provider_cache_ttl_sec(model),
                            )
                            if drop_cause == "ttl_expired":
                                cache_ttl_misses += 1
                                last_cache_drop_cause = drop_cause
                            elif drop_cause == "prefix_invalidated":
                                cache_prefix_misses += 1
                                last_cache_drop_cause = drop_cause
                            prev_cache_ts = ev_ts if ev_ts is not None else prev_cache_ts
                            prev_cache_cr = max(0, ctx_cr)
                            ctx_tokens = step_ctx
                            if not_truncated and first_turn_tokens == 0:
                                first_turn_tokens = step_ctx
                            last_turn_input_tokens = step_ctx
                            last_turn_cache_read_tokens = max(0, ctx_cr)
                        tot_in = int(tot_u.get("input_tokens") or 0)
                        tot_cr = int(tot_u.get("cached_input_tokens") or 0)
                        tot_cc = int(tot_u.get("cache_write_input_tokens") or 0)
                        tot_out = max(int(tot_u.get("output_tokens") or 0), int(tot_u.get("reasoning_output_tokens") or 0))
                        cur_tot = (tot_in, tot_cr, tot_cc, tot_out)
                        if (tot_in + tot_cr + tot_cc + tot_out) > 0:
                            if cur_tot != prev_tot_tuple:
                                if prev_tot_tuple is not None and all(c >= p for c, p in zip(cur_tot, prev_tot_tuple)):
                                    d_in = tot_in - prev_tot_tuple[0]
                                    d_cr = tot_cr - prev_tot_tuple[1]
                                    d_cc = tot_cc - prev_tot_tuple[2]
                                    d_out = tot_out - prev_tot_tuple[3]
                                elif last_u and (int(last_u.get("input_tokens") or 0) + int(last_u.get("output_tokens") or 0)) > 0:
                                    d_in = int(last_u.get("input_tokens") or 0)
                                    d_cr = int(last_u.get("cached_input_tokens") or 0)
                                    d_cc = int(last_u.get("cache_write_input_tokens") or 0)
                                    d_out = max(int(last_u.get("output_tokens") or 0), int(last_u.get("reasoning_output_tokens") or 0))
                                else:
                                    d_in, d_cr, d_cc, d_out = cur_tot
                                prev_tot_tuple = cur_tot
                                if not_truncated and in_window and (d_in + d_cr + d_cc + d_out) > 0:
                                    fresh_in = max(0, d_in - d_cr) if d_in >= d_cr else d_in
                                    receipt = compute_proxy_call_cost(
                                        model or "gpt-5",
                                        uncached_input_tokens=fresh_in,
                                        cache_write_tokens=d_cc,
                                        cache_read_tokens=d_cr,
                                        output_tokens=d_out,
                                    )
                                    codex_metered_in += fresh_in + d_cc + d_cr
                                    codex_metered_cr += d_cr
                                    codex_metered_out += d_out
                                    codex_metered_usd += receipt.actual_billed_usd
                                    codex_has_metered = True
                        elif not_truncated and in_window and isinstance(last_u, dict) and (
                            int(last_u.get("input_tokens") or 0) + int(last_u.get("output_tokens") or 0)
                        ) > 0:
                            d_in = int(last_u.get("input_tokens") or 0)
                            d_cr = int(last_u.get("cached_input_tokens") or 0)
                            d_cc = int(last_u.get("cache_write_input_tokens") or 0)
                            d_out = max(int(last_u.get("output_tokens") or 0), int(last_u.get("reasoning_output_tokens") or 0))
                            fresh_in = max(0, d_in - d_cr) if d_in >= d_cr else d_in
                            receipt = compute_proxy_call_cost(
                                model or "gpt-5",
                                uncached_input_tokens=fresh_in,
                                cache_write_tokens=d_cc,
                                cache_read_tokens=d_cr,
                                output_tokens=d_out,
                            )
                            codex_metered_in += fresh_in + d_cc + d_cr
                            codex_metered_cr += d_cr
                            codex_metered_out += d_out
                            codex_metered_usd += receipt.actual_billed_usd
                            codex_has_metered = True
                    elif ptype == "task_complete" and in_window:
                        if payload.get("duration_ms") and float(payload["duration_ms"]) > 0:
                            latencies.append(float(payload["duration_ms"]) / 1000.0)
                        planner_turns += 1
                elif etype == "response_item":
                    ptype_item = str(payload.get("type") or "").lower()
                    if ptype_item in ("function_call", "custom_tool_call"):
                        cid = str(payload.get("call_id") or payload.get("id") or "")
                        tname = str(payload.get("name") or ptype_item).strip()
                        if cid and tname:
                            tool_use_names[cid] = tname
                    elif ptype_item in ("function_call_output", "custom_tool_call_output"):
                        cid = str(payload.get("call_id") or payload.get("id") or "")
                        tname = tool_use_names.get(cid) or str(payload.get("name") or "tool")
                        bsz = _extract_payload_bytes(payload.get("output"))
                        if bsz > 0:
                            tool_bytes_by_name[tname] = tool_bytes_by_name.get(tname, 0) + bsz
                    r = str(payload.get("role") or "").lower()
                    if r == "user":
                        title = title or _extract_text_content(payload.get("content"))
                        if in_window:
                            turns += 1
                    elif r == "assistant" and in_window:
                        planner_turns += 1
                continue
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else None
            role = str(obj.get("role") or etype or (msg.get("role") if msg else "")).lower()
            if role == "user":
                raw_content = (msg or obj).get("content") or obj.get("text")
                if isinstance(raw_content, list):
                    for blk in raw_content:
                        if isinstance(blk, dict) and str(blk.get("type") or "") == "tool_result":
                            tid_ref = str(blk.get("tool_use_id") or "")
                            tname = tool_use_names.get(tid_ref) or "tool"
                            bsz = _extract_payload_bytes(blk.get("content"))
                            if bsz > 0:
                                tool_bytes_by_name[tname] = tool_bytes_by_name.get(tname, 0) + bsz
                txt = _extract_text_content(raw_content)
                if txt and not title and not txt.startswith("<"):
                    title = txt
                if in_window:
                    turns += 1
                    last_user_ts = ev_ts if ev_ts is not None else last_user_ts
            elif role == "assistant":
                src_m = msg or obj
                if isinstance(src_m.get("content"), list):
                    for blk in src_m["content"]:
                        if isinstance(blk, dict) and str(blk.get("type") or "") == "tool_use":
                            tid_ref = str(blk.get("id") or "")
                            tname = str(blk.get("name") or "").strip()
                            if tid_ref and tname:
                                tool_use_names[tid_ref] = tname
                msg_id = str(src_m.get("id") or "")
                is_new_msg = not msg_id or msg_id not in seen_msg_ids
                if is_new_msg:
                    if msg_id:
                        seen_msg_ids.add(msg_id)
                    if in_window:
                        planner_turns += 1
                        if last_user_ts is not None and ev_ts is not None and ev_ts >= last_user_ts:
                            latencies.append(round(ev_ts - last_user_ts, 3))
                            last_user_ts = None
                step_model = str(src_m.get("model") or "").strip()
                if step_model:
                    model = step_model
                usage = src_m.get("usage") if isinstance(src_m.get("usage"), dict) else None
                if usage:
                    u_in = max(0, int(usage.get("input_tokens") or 0))
                    cw = max(0, int(usage.get("cache_creation_input_tokens") or 0))
                    cr = max(0, int(usage.get("cache_read_input_tokens") or 0))
                    out = max(0, int(usage.get("output_tokens") or 0))
                    step_ctx = u_in + cr + cw
                    if step_ctx > 0:
                        from whole_body_compute.local.reflex_gate.policy_guards import (
                            provider_cache_ttl_sec,
                        )

                        drop_cause = _classify_cache_drop(
                            prev_ts=prev_cache_ts,
                            cur_ts=ev_ts,
                            prev_cr=prev_cache_cr,
                            cur_cr=cr,
                            step_ctx=step_ctx,
                            ttl_sec=provider_cache_ttl_sec(step_model or model),
                        )
                        if drop_cause == "ttl_expired":
                            cache_ttl_misses += 1
                            last_cache_drop_cause = drop_cause
                        elif drop_cause == "prefix_invalidated":
                            cache_prefix_misses += 1
                            last_cache_drop_cause = drop_cause
                        prev_cache_ts = ev_ts if ev_ts is not None else prev_cache_ts
                        prev_cache_cr = cr
                        ctx_tokens = step_ctx
                        if not_truncated and first_turn_tokens == 0:
                            first_turn_tokens = step_ctx
                        last_turn_input_tokens = step_ctx
                        last_turn_cache_read_tokens = cr
                    if not_truncated and in_window and u_in >= 50_000 and cr == 0:
                        cold_cache_misses += 1
                        cold_cache_tokens += u_in
                    if not_truncated and in_window and (u_in + cw + cr + out) > 0:
                        ukey = msg_id or f"anon:{anon_msg_idx}"
                        if not msg_id:
                            anon_msg_idx += 1
                        seen_usage_by_msg[ukey] = (step_model or model or "claude-sonnet-4-5", u_in, cw, cr, out)

    _parse_lines(lines)
    if not not_truncated and (not model or max(turns, planner_turns) == 0):
        # Expand window when large attachment/metadata blobs push user/assistant lines past 32KB.
        turns = planner_turns = compaction_count = 0
        saw_compaction_in_tail = False
        active_tail_bytes = 0
        cold_cache_misses = cold_cache_tokens = 0
        cache_ttl_misses = cache_prefix_misses = 0
        last_cache_drop_cause = ""
        prev_cache_ts = None
        prev_cache_cr = 0
        tool_use_names.clear()
        tool_bytes_by_name.clear()
        last_user_ts = None
        latencies, seen_msg_ids = [], set()
        with path.open("rb") as fh:
            if st.st_size > _TAIL_FALLBACK_BYTES:
                fh.seek(st.st_size - _TAIL_FALLBACK_BYTES)
            wide_lines = fh.read(_TAIL_FALLBACK_BYTES).decode("utf-8", errors="replace").splitlines()
        if st.st_size > _TAIL_FALLBACK_BYTES and wide_lines:
            wide_lines = wide_lines[1:]
        _parse_lines(wide_lines)

    metered_in = metered_cr = metered_out = 0
    metered_usd = 0.0
    metered_exact = False
    if not_truncated:
        if harness_id == "codex":
            if codex_has_metered and (codex_metered_in + codex_metered_out) > 0:
                metered_in = codex_metered_in
                metered_cr = codex_metered_cr
                metered_out = codex_metered_out
                metered_usd = codex_metered_usd
                metered_exact = True
        elif seen_usage_by_msg:
            for step_model, u_in, cw, cr, out in seen_usage_by_msg.values():
                receipt = compute_proxy_call_cost(
                    step_model,
                    uncached_input_tokens=u_in,
                    cache_write_tokens=cw,
                    cache_read_tokens=cr,
                    output_tokens=out,
                )
                metered_in += u_in + cw + cr
                metered_cr += cr
                metered_out += out
                metered_usd += receipt.actual_billed_usd
            metered_exact = (metered_in + metered_out) > 0

    if ctx_tokens > 0:
        ctx_pct_source = "exact"
    elif compaction_count > 0 and saw_compaction_in_tail and active_tail_bytes > 0:
        ctx_tokens = int(active_tail_bytes / 4)
        ctx_pct_source = "estimated"
    elif compaction_count == 0 and st.st_size > 0:
        ctx_tokens = int(st.st_size / 4)
        ctx_pct_source = "estimated"
    else:
        ctx_pct_source = "unknown"
    ctx_window = resolve_model_context_window(
        model,
        harness_id=harness_id,
        explicit_window=explicit_ctx_window,
    )
    csi = min(1.0, round(ctx_tokens / max(1, ctx_window), 3))
    ctx_pct: int | None = (
        min(100, round(100 * ctx_tokens / max(1, ctx_window)))
        if ctx_pct_source != "unknown"
        else None
    )
    parsed: dict[str, Any] = {
        "session_id": session_id, "title": _clean_name(title, fallback=session_id[:10]), "model": model, "cwd": cwd,
        "live_context_tokens": ctx_tokens, "ctx_window": ctx_window, "ctx_pct": ctx_pct,
        "ctx_pct_source": ctx_pct_source, "csi": csi,
        "turns": max(turns, planner_turns), "planner_turns": planner_turns, "compaction_count": compaction_count,
        "turn_latencies_s": latencies, "last_activity_ts": float(last_ev_ts if last_ev_ts is not None else st.st_mtime),
        "metered_exact": metered_exact,
    }
    if metered_exact:
        parsed["input_tokens"] = metered_in
        parsed["cache_read_tokens"] = metered_cr
        parsed["output_tokens"] = metered_out
        parsed["exact_api_spend_usd"] = round(metered_usd, 6)
        parsed["spend_usd"] = round(metered_usd, 6)
    if first_turn_tokens > 0:
        parsed["first_turn_tokens"] = first_turn_tokens
    if last_turn_input_tokens > 0:
        parsed["last_turn_input_tokens"] = last_turn_input_tokens
        parsed["last_turn_cache_read_tokens"] = last_turn_cache_read_tokens
    if cold_cache_misses > 0:
        parsed["cold_cache_misses"] = cold_cache_misses
        parsed["cold_cache_tokens"] = cold_cache_tokens
    if cache_ttl_misses > 0:
        parsed["cache_ttl_misses"] = cache_ttl_misses
    if cache_prefix_misses > 0:
        parsed["cache_prefix_misses"] = cache_prefix_misses
    if last_cache_drop_cause:
        parsed["last_cache_drop_cause"] = last_cache_drop_cause
    top_tools = _top_tool_bloat(tool_bytes_by_name)
    if top_tools:
        parsed["top_tool_bloat"] = top_tools
    with _CACHE_LOCK:
        _JSONL_TAIL_CACHE[cache_key] = parsed
        _JSONL_TAIL_CACHE.move_to_end(cache_key)
        while len(_JSONL_TAIL_CACHE) > _JSONL_CACHE_MAX:
            _JSONL_TAIL_CACHE.popitem(last=False)
    return dict(parsed)


def _tail_parse_antigravity_transcript(
    conv_id: str,
    brain_dir: str | Path | None = None,
    *,
    active_since_ts: float | None = None,
) -> dict[str, Any]:
    """Parse Antigravity `transcript.jsonl` (full <=4MB for exact metered spend, tail-parse otherwise)."""
    empty: dict[str, Any] = {"model": "", "turn_latencies_s": []}
    if not conv_id:
        return empty
    base = Path(brain_dir).expanduser() if brain_dir is not None else (Path.home() / ".gemini" / "antigravity" / "brain")
    path = base / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    if path.is_symlink() or not path.is_file():
        return empty
    try:
        st = os.stat(path)
    except OSError:
        return empty
    since_key = round(float(active_since_ts), 1) if active_since_ts is not None else None
    cache_key = (f"agy:{path}", st.st_ino, st.st_mtime_ns, st.st_size, since_key)
    with _CACHE_LOCK:
        cached = _JSONL_TAIL_CACHE.get(cache_key)
        if cached is not None:
            _JSONL_TAIL_CACHE.move_to_end(cache_key)
            out_cached = dict(cached)
            out_cached["turn_latencies_s"] = list(cached.get("turn_latencies_s") or [])
            return out_cached

    not_truncated = st.st_size <= _MAX_FULL_AGY_BYTES
    try:
        if not_truncated:
            lines = path.read_bytes().decode("utf-8", errors="replace").splitlines()
        else:
            with path.open("rb") as fh:
                if st.st_size > _TAIL_FALLBACK_BYTES:
                    fh.seek(st.st_size - _TAIL_FALLBACK_BYTES)
                lines = fh.read(_TAIL_FALLBACK_BYTES).decode("utf-8", errors="replace").splitlines()
            if st.st_size > _TAIL_FALLBACK_BYTES and lines:
                lines = lines[1:]
    except OSError:
        return empty

    model = ""
    latencies: list[float] = []
    last_user_ts: float | None = None
    last_planner_ts: float | None = None
    sum_u_in = sum_cr = sum_out = 0
    sum_usd = 0.0
    has_metered = False
    first_turn_tokens = 0
    last_turn_input_tokens = 0
    last_turn_cache_read_tokens = 0
    cold_cache_misses = 0
    cold_cache_tokens = 0
    cache_ttl_misses = 0
    cache_prefix_misses = 0
    last_cache_drop_cause = ""
    prev_cache_ts: float | None = None
    prev_cache_cr = 0
    pending_tool_names: list[str] = []
    tool_bytes_by_name: dict[str, int] = {}
    window_user_turns = window_planner_turns = 0
    for line in lines:
        s = line.strip()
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
            last_user_ts = None
            last_planner_ts = None
            last_turn_input_tokens = 0
            last_turn_cache_read_tokens = 0
            continue
        if etype == "USER_INPUT":
            if in_window:
                window_user_turns += 1
            if last_user_ts is not None and last_planner_ts is not None and last_planner_ts >= last_user_ts:
                latencies.append(round(last_planner_ts - last_user_ts, 3))
            last_user_ts = ev_ts
            last_planner_ts = None
        elif etype == "PLANNER_RESPONSE":
            raw_model = str(obj.get("model") or "").strip()
            if raw_model:
                model = raw_model
            if ev_ts is not None:
                last_planner_ts = ev_ts
            if not obj.get("tool_calls"):
                if last_user_ts is not None and ev_ts is not None and ev_ts >= last_user_ts:
                    latencies.append(round(ev_ts - last_user_ts, 3))
                last_user_ts = None
                last_planner_ts = None
            else:
                for tc in obj.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        tname = str(tc.get("name") or tc.get("tool_name") or tc.get("tool") or "").strip()
                        if tname:
                            pending_tool_names.append(tname)
            u_in_step = max(0, int(obj.get("input_tokens") or 0))
            cr_step = max(0, int(obj.get("cache_read_tokens") or 0))
            extracted_tot = _extract_planner_tokens_from_entry(obj)
            step_tot = extracted_tot if (extracted_tot is not None and extracted_tot > 0) else (u_in_step + cr_step)
            if step_tot > 0:
                from whole_body_compute.local.reflex_gate.policy_guards import (
                    provider_cache_ttl_sec,
                )

                drop_cause = _classify_cache_drop(
                    prev_ts=prev_cache_ts,
                    cur_ts=ev_ts,
                    prev_cr=prev_cache_cr,
                    cur_cr=cr_step,
                    step_ctx=step_tot,
                    ttl_sec=provider_cache_ttl_sec(raw_model or model),
                )
                if drop_cause == "ttl_expired":
                    cache_ttl_misses += 1
                    last_cache_drop_cause = drop_cause
                elif drop_cause == "prefix_invalidated":
                    cache_prefix_misses += 1
                    last_cache_drop_cause = drop_cause
                prev_cache_ts = ev_ts if ev_ts is not None else prev_cache_ts
                prev_cache_cr = cr_step
                if not_truncated and first_turn_tokens == 0:
                    first_turn_tokens = step_tot
                last_turn_input_tokens = step_tot
                last_turn_cache_read_tokens = cr_step
            if in_window:
                window_planner_turns += 1
                if not_truncated:
                    u_in = u_in_step
                    cr = cr_step
                    out = max(0, int(obj.get("output_tokens") or 0))
                    if (u_in + cr + out) > 0:
                        step_model = raw_model or model or "gemini-4-carbon"
                        receipt = compute_proxy_call_cost(
                            step_model,
                            uncached_input_tokens=u_in,
                            cache_read_tokens=cr,
                            output_tokens=out,
                        )
                        sum_u_in += u_in
                        sum_cr += cr
                        sum_out += out
                        sum_usd += receipt.actual_billed_usd
                        has_metered = True
                        if u_in >= 50_000 and cr == 0:
                            cold_cache_misses += 1
                            cold_cache_tokens += u_in
        elif etype in ("TOOL_RESPONSE", "TOOL_RESULT", "GENERIC", "FUNCTION_RESPONSE") or obj.get("tool_name"):
            tname = str(obj.get("tool_name") or obj.get("name") or (pending_tool_names.pop(0) if pending_tool_names else "")).strip()
            if tname:
                bsz = _extract_payload_bytes(obj.get("output") or obj.get("result") or obj.get("content"))
                if bsz > 0:
                    tool_bytes_by_name[tname] = tool_bytes_by_name.get(tname, 0) + bsz

    metered_exact = bool(not_truncated and has_metered)
    window_turns = (
        (window_user_turns if window_user_turns > 0 else (1 if window_planner_turns > 0 else 0))
        if active_since_ts is not None
        else 0
    )
    parsed: dict[str, Any] = {
        "model": model,
        "transcript_path": str(path),
        "turn_latencies_s": latencies,
        "metered_exact": metered_exact,
        "input_tokens": sum_u_in + sum_cr,
        "uncached_input_tokens": sum_u_in,
        "cache_read_tokens": sum_cr,
        "output_tokens": sum_out,
        "spend_usd": round(sum_usd, 6) if metered_exact else 0.0,
        "window_turns": window_turns,
        "window_planner_turns": window_planner_turns if active_since_ts is not None else 0,
        "first_turn_tokens": first_turn_tokens,
        "last_turn_input_tokens": last_turn_input_tokens,
        "last_turn_cache_read_tokens": last_turn_cache_read_tokens,
        "cold_cache_misses": cold_cache_misses,
        "cold_cache_tokens": cold_cache_tokens,
        "cache_ttl_misses": cache_ttl_misses,
        "cache_prefix_misses": cache_prefix_misses,
        "last_cache_drop_cause": last_cache_drop_cause,
        "top_tool_bloat": _top_tool_bloat(tool_bytes_by_name),
    }
    if metered_exact:
        parsed["exact_api_spend_usd"] = round(sum_usd, 6)
    with _CACHE_LOCK:
        _JSONL_TAIL_CACHE[cache_key] = parsed
        _JSONL_TAIL_CACHE.move_to_end(cache_key)
        while len(_JSONL_TAIL_CACHE) > _JSONL_CACHE_MAX:
            _JSONL_TAIL_CACHE.popitem(last=False)
    out_res = dict(parsed)
    out_res["turn_latencies_s"] = list(latencies)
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
    if agent_name or parent_id:
        role = agent_name or "subagent"
        parent_title = str((meta_by_id.get(parent_id) or {}).get("title") or "").strip() if parent_id else ""
        if parent_title:
            return _clean_name(f"{role} · {parent_title}", short_id or role)
        own_title = conv_title.strip() or str(meta.get("title") or "").strip()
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
