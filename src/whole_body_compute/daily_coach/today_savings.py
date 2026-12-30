"""Fast, cached `today_savings` and `savings/tools` payload builders.

Reads `ShieldTelemetryLedger.get_summary()` directly (skipping expensive
`flush_stats` / `proxy_finops` / `local_hermes_offload` rollups that caused
`window=all` to exceed the 8s handler timeout) with a short 15s TTL cache.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TOOL_LABELS: dict[str, str] = {
    "command_reflex": "Command reflex",
    "ast_slice_gate": "AST slice gate",
    "context_snowball_guard": "Context snowball guard",
    "local_metal_scout": "Local metal scout",
    "symbol_where_served": "Symbol lookup",
    "sbfl_inline_localization": "SBFL localization",
    "crash_triage_fusion": "Crash triage",
    "local_qa_loop": "Local QA loop",
    "pal_workflow_replay": "Workflow replay",
    "scout_digest": "Local scout digest",
    "read_file_digest": "Read digest",
    "secret_redaction": "Secret redaction",
    "vascular_block": "Vascular block",
    "sbfl_inline_skip": "SBFL inline skip",
    "sbfl_nudge": "SBFL nudge",
    "eyes_foveal_dom": "Eyes foveal DOM",
    "hands_ax_act": "Hands AX action",
    "scout_path_cache_served": "Scout path cache",
    "local_edit_offload": "Local edit offload",
    "doc_section_served": "Doc section served",
    "structured_next_served": "Structured state served",
    "proxy_subscription_quota_shift": "Quota shift",
    "proxy_prompt_cache": "Proxy prompt cache",
    "thread_flush_delta": "Flush thread",
    "proxy_local_offload": "Proxy & local offload",
    "deterministic_workflows": "Workflow savings",
    "subagent_offload": "Subagent offload",
}

_PROTECTION_LABELS: dict[str, tuple[str, str]] = {
    "secret_redaction": ("secret blocked", "secrets blocked"),
    "vascular_block": ("vascular block", "vascular blocks"),
    "sbfl_inline_skip": ("SBFL skip", "SBFL skips"),
    "sbfl_nudge": ("SBFL nudge", "SBFL nudges"),
}

_ALLOWED_WINDOWS = frozenset({"today", "24h", "7d", "14d", "30d", "all"})
_CACHE_TTL_SEC = 30.0
_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def _humanize_tool(event_type: str) -> str:
    key = str(event_type or "").strip()
    if key in _TOOL_LABELS:
        return _TOOL_LABELS[key]
    return key.replace("_", " ").capitalize() or "Other"


def _normalize_window(window: str | None) -> str:
    norm = str(window or "today").strip().lower()
    if norm in _ALLOWED_WINDOWS:
        return norm
    return "today"


def compute_reconciled_today_totals(summary: dict[str, Any]) -> tuple[int, float]:
    """Compute reconciled `(total_tokens_saved, total_dollars_saved_est)` without extra DB I/O."""
    direct_tok = max(0, int(summary.get("direct_tokens_saved") or 0))
    api_usd = max(0.0, float(summary.get("api_dollars_saved_est") or 0.0))
    sr = summary.get("savings_range") if isinstance(summary.get("savings_range"), dict) else {}
    comps = sr.get("components") if isinstance(sr.get("components"), dict) else {}
    flush_tok = max(0, int(comps.get("flush_delta_tokens") or 0))
    flush_usd = max(0.0, float(comps.get("flush_delta_usd") or 0.0))
    proxy_loc_usd = max(0.0, float(comps.get("proxy_local_offload_usd") or 0.0))
    row_sum_usd = api_usd + flush_usd + proxy_loc_usd
    direct_realistic_usd = max(row_sum_usd, float(sr.get("direct_realistic_usd") or 0.0))
    return direct_tok + flush_tok, round(direct_realistic_usd, 4)


def _count_thread_flushes(db_path: str | Path | None, since_ts: float | None) -> int:
    """Count distinct flushed child sessions in `shield_flush_lineage` for the active window."""
    if not db_path:
        return 0
    path = Path(db_path)
    if not path.is_file():
        return 0
    try:
        conn = sqlite3.connect(str(path), timeout=2.0)
        try:
            rows = conn.execute(
                "SELECT child_session_id, timestamp, parent_flushed_ctx_tokens "
                "FROM shield_flush_lineage "
                "WHERE child_session_id IS NOT NULL AND TRIM(child_session_id) != '' "
                "AND parent_flushed_ctx_tokens > 0"
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return 0

    seen_children: set[str] = set()
    cutoff = float(since_ts) if since_ts is not None else None
    for c_sid, raw_ts, _p_ctx in rows:
        sid = str(c_sid or "").strip()
        if not sid:
            continue
        if cutoff is not None:
            ts_val: float | None = None
            raw = str(raw_ts or "").strip()
            if raw:
                try:
                    ts_val = float(raw)
                except ValueError:
                    try:
                        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        ts_val = dt.timestamp()
                    except ValueError:
                        ts_val = None
            if ts_val is None or ts_val < cutoff:
                continue
        seen_children.add(sid)
    return len(seen_children)


def build_savings_tools_breakdown(
    *,
    window: str | None = "today",
    data_dir: Path | str | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Return full per-tool WBC savings breakdown for `/api/savings/tools`."""
    from whole_body_compute.finops.shield.ledger import ShieldTelemetryLedger
    from whole_body_compute.finops.shield.savings import get_savings_summary

    eff_window = _normalize_window(window)
    cache_key = (eff_window, str(data_dir or ""))
    now = time.monotonic()
    if use_cache and data_dir is None:
        with _CACHE_LOCK:
            hit = _CACHE.get(cache_key)
            if hit is not None and (now - hit[0]) < _CACHE_TTL_SEC:
                return hit[1]

    try:
        summary = get_savings_summary(
            window=eff_window,
            top_limit=50,
            include_benchmarks=False,
            skip_side_effects=True,
        )
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        ledger = ShieldTelemetryLedger()
        summary = ledger.get_summary(
            window=eff_window,
            top_limit=50,
            include_benchmarks=False,
        )
    by_ev = summary.get("by_event_type") if isinstance(summary.get("by_event_type"), dict) else {}

    tools: list[dict[str, Any]] = []
    for raw_key, ev in by_ev.items():
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("event_type") or raw_key).strip()
        events = max(0, int(ev.get("events") or ev.get("interceptions") or 0))
        tokens_saved = max(0, int(ev.get("tokens_saved") or ev.get("direct_tokens_saved") or 0))
        est_usd = max(0.0, float(ev.get("est_usd_saved") or ev.get("usd_saved") or 0.0))
        tools.append(
            {
                "event_type": ev_type,
                "label": _humanize_tool(ev_type),
                "events": events,
                "turns": max(0, int(ev.get("turns") or 0)),
                "raw_tokens": max(0, int(ev.get("raw_tokens") or 0)),
                "compressed_tokens": max(0, int(ev.get("compressed_tokens") or 0)),
                "tokens_saved": tokens_saved,
                "est_usd_saved": round(est_usd, 4),
                "share_pct": round(max(0.0, float(ev.get("share_pct") or 0.0)), 1),
                "avg_latency_ms": round(max(0.0, float(ev.get("avg_latency_ms") or 0.0)), 1),
                "time_saved_display": str(ev.get("time_saved_display") or ""),
                "secrets_blocked": max(0, int(ev.get("secrets_blocked") or 0)),
                "is_guard": tokens_saved <= 0,
            }
        )

    direct_tokens = max(0, int(summary.get("direct_tokens_saved") or 0))
    api_usd = max(0.0, float(summary.get("api_dollars_saved_est") or 0.0))
    shield_direct_tokens = max(0, int(summary.get("shield_direct_tokens_saved", direct_tokens) or 0))
    shield_api_usd = max(0.0, float(summary.get("shield_api_dollars_saved_est", api_usd) or 0.0))
    extra_wf_tok = max(0, direct_tokens - shield_direct_tokens)
    extra_wf_usd = max(0.0, api_usd - shield_api_usd)

    sr = summary.get("savings_range") if isinstance(summary.get("savings_range"), dict) else {}
    comps = sr.get("components") if isinstance(sr.get("components"), dict) else {}
    flush_tok = max(0, int(comps.get("flush_delta_tokens") or 0))
    flush_usd = max(0.0, float(comps.get("flush_delta_usd") or 0.0))
    flush_count = _count_thread_flushes(summary.get("db_path"), summary.get("since_timestamp")) if (flush_tok > 0 or flush_usd >= 0.005) else 0
    proxy_loc_usd = max(0.0, float(comps.get("proxy_local_offload_usd") or 0.0))
    sub_real_usd = max(0.0, float(comps.get("subagent_snowball_realistic_usd") or 0.0))

    if flush_tok > 0 or flush_usd >= 0.005:
        tools.append(
            {
                "event_type": "thread_flush_delta",
                "label": _humanize_tool("thread_flush_delta"),
                "events": flush_count,
                "turns": 0,
                "raw_tokens": 0,
                "compressed_tokens": 0,
                "tokens_saved": flush_tok,
                "est_usd_saved": round(flush_usd, 4),
                "share_pct": 0.0,
                "avg_latency_ms": 0.0,
                "time_saved_display": "",
                "secrets_blocked": 0,
                "is_guard": False,
                "is_rollup": True,
            }
        )
    if extra_wf_tok > 0 or extra_wf_usd >= 0.005:
        tools.append(
            {
                "event_type": "deterministic_workflows",
                "label": _humanize_tool("deterministic_workflows"),
                "events": 0,
                "turns": 0,
                "raw_tokens": 0,
                "compressed_tokens": 0,
                "tokens_saved": extra_wf_tok,
                "est_usd_saved": round(extra_wf_usd, 4),
                "share_pct": 0.0,
                "avg_latency_ms": 0.0,
                "time_saved_display": "",
                "secrets_blocked": 0,
                "is_guard": False,
                "is_rollup": True,
            }
        )
    if proxy_loc_usd >= 0.005:
        tools.append(
            {
                "event_type": "proxy_local_offload",
                "label": _humanize_tool("proxy_local_offload"),
                "events": 0,
                "turns": 0,
                "raw_tokens": 0,
                "compressed_tokens": 0,
                "tokens_saved": 0,
                "est_usd_saved": round(proxy_loc_usd, 4),
                "share_pct": 0.0,
                "avg_latency_ms": 0.0,
                "time_saved_display": "",
                "secrets_blocked": 0,
                "is_guard": False,
                "is_rollup": True,
            }
        )

    for row in tools:
        row.setdefault("is_rollup", False)

    positive_tools = [t for t in tools if t["tokens_saved"] > 0 or t["est_usd_saved"] >= 0.005]
    for row in tools:
        row["is_guard"] = row not in positive_tools

    tools.sort(key=lambda r: (r["est_usd_saved"], r["tokens_saved"], r["events"]), reverse=True)
    if positive_tools:
        total_pos_usd = sum(r["est_usd_saved"] for r in positive_tools)
        if total_pos_usd > 0.0:
            for row in positive_tools:
                row["share_pct"] = round((row["est_usd_saved"] / total_pos_usd) * 100.0, 1)
        else:
            total_pos_tok = sum(r["tokens_saved"] for r in positive_tools) or 1
            for row in positive_tools:
                row["share_pct"] = round((row["tokens_saved"] / total_pos_tok) * 100.0, 1)

    row_sum_usd = api_usd + flush_usd + proxy_loc_usd
    total_tokens, direct_realistic_usd = compute_reconciled_today_totals(summary)
    reconciliation_rollup_usd = max(0.0, direct_realistic_usd - row_sum_usd)

    result = {
        "status": "ok",
        "window": eff_window,
        "total_events": max(0, int(summary.get("total_events") or 0)),
        "direct_tokens_saved": direct_tokens,
        "api_dollars_saved_est": round(api_usd, 4),
        "shield_direct_tokens_saved": shield_direct_tokens,
        "shield_api_dollars_saved_est": round(shield_api_usd, 4),
        "flush_delta_tokens": flush_tok,
        "flush_delta_usd": round(flush_usd, 4),
        "flush_count": flush_count,
        "proxy_local_offload_usd": round(proxy_loc_usd, 4),
        "subagent_offload_usd": round(sub_real_usd, 4),
        "direct_realistic_usd": round(direct_realistic_usd, 4),
        "reconciliation_rollup_usd": round(reconciliation_rollup_usd, 4),
        "total_tokens_saved": total_tokens,
        "total_dollars_saved_est": round(direct_realistic_usd, 4),
        "time_saved_display": str(summary.get("time_saved_display") or ""),
        "secrets_blocked": max(0, int(summary.get("secrets_blocked") or 0)),
        "tools": tools,
    }
    if use_cache and data_dir is None:
        with _CACHE_LOCK:
            _CACHE[cache_key] = (now, result)
    return result


def build_today_savings_summary(
    *,
    data_dir: Path | str | None = None,
    top_limit: int = 5,
) -> dict[str, Any]:
    """Summarize today's WBC savings by tool for `/api/coach/today` without side effects."""
    full = build_savings_tools_breakdown(window="today", data_dir=data_dir)
    all_tools = full["tools"]
    positive_tools = [t for t in all_tools if not t["is_guard"]]
    protection_counts: list[dict[str, Any]] = []
    for row in all_tools:
        if row["is_guard"] and row["events"] > 0 and row["event_type"] in _PROTECTION_LABELS:
            singular, plural = _PROTECTION_LABELS[row["event_type"]]
            protection_counts.append(
                {
                    "event_type": row["event_type"],
                    "label": singular if row["events"] == 1 else plural,
                    "count": row["events"],
                }
            )

    top_tools = [
        {
            "event_type": r["event_type"],
            "label": r["label"],
            "events": r["events"],
            "tokens_saved": r["tokens_saved"],
            "est_usd_saved": r["est_usd_saved"],
            "share_pct": r["share_pct"],
            "is_rollup": bool(r.get("is_rollup")),
        }
        for r in positive_tools[: max(1, int(top_limit))]
    ]
    return {
        "total_events": full["total_events"],
        "direct_tokens_saved": full["direct_tokens_saved"],
        "api_dollars_saved_est": full["api_dollars_saved_est"],
        "shield_direct_tokens_saved": full["shield_direct_tokens_saved"],
        "shield_api_dollars_saved_est": full["shield_api_dollars_saved_est"],
        "flush_delta_tokens": full["flush_delta_tokens"],
        "flush_delta_usd": full["flush_delta_usd"],
        "flush_count": full["flush_count"],
        "proxy_local_offload_usd": full["proxy_local_offload_usd"],
        "subagent_offload_usd": full["subagent_offload_usd"],
        "direct_realistic_usd": full["direct_realistic_usd"],
        "reconciliation_rollup_usd": full["reconciliation_rollup_usd"],
        "total_tokens_saved": full["total_tokens_saved"],
        "total_dollars_saved_est": full["total_dollars_saved_est"],
        "time_saved_display": full["time_saved_display"],
        "secrets_blocked": full["secrets_blocked"],
        "top_tools": top_tools,
        "more_tools_count": max(0, len(positive_tools) - len(top_tools)),
        "protection_counts": protection_counts,
    }
