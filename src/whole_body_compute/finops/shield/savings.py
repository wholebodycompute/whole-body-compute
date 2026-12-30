"""Unified savings summary combining Shield, Proxy FinOps, and Local/Hermes offloads."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

from .events import _empty_flush_stats, get_flush_stats, record_shield_pulse_sent
from .ledger import ShieldTelemetryLedger
from .roi import build_reflex_gate_roi
from .targets import (
    _build_savings_range_dict,
    _format_duration_compact,
    _parse_run_iso_ts,
    _resolve_window_since_ts,
)


def _empty_proxy_finops_summary(window_label: str = "all") -> dict[str, Any]:
    return {
        "window": window_label,
        "total_calls": 0,
        "cached_calls": 0,
        "local_metal_calls": 0,
        "claude_cli_calls": 0,
        "baseline_usd": 0.0,
        "actual_usd": 0.0,
        "net_usd_saved": 0.0,
        "cache_saved_usd": 0.0,
        "local_metal_saved_usd": 0.0,
        "claude_cli_api_avoided_usd": 0.0,
        "missed_usd_community_cap": 0.0,
        "secrets_blocked": 0,
        "slop_healed": 0,
        "calls_today": 0,
        "cached_calls_today": 0,
        "saved_today_usd": 0.0,
        "missed_today_usd": 0.0,
        "clients": [],
    }


def _collect_proxy_finops_for_savings(
    ledger: ShieldTelemetryLedger,
    *,
    window: str | None = None,
    filtered: bool = False,
) -> dict[str, Any]:
    window_label, _ = _resolve_window_since_ts(window)
    if filtered:
        return _empty_proxy_finops_summary(window_label)
    try:
        raw = ledger.get_proxy_client_summary(window=window)
        if not isinstance(raw, dict):
            return _empty_proxy_finops_summary(window_label)
        return {
            "window": str(raw.get("window") or window_label),
            "total_calls": int(raw.get("total_calls", 0) or 0),
            "cached_calls": int(raw.get("cached_calls", 0) or 0),
            "local_metal_calls": int(raw.get("local_metal_calls", 0) or 0),
            "claude_cli_calls": int(raw.get("claude_cli_calls", 0) or 0),
            "baseline_usd": round(float(raw.get("baseline_usd", 0.0) or 0.0), 4),
            "actual_usd": round(float(raw.get("actual_usd", 0.0) or 0.0), 4),
            "net_usd_saved": round(float(raw.get("net_usd_saved", 0.0) or 0.0), 4),
            "cache_saved_usd": round(float(raw.get("cache_saved_usd", 0.0) or 0.0), 4),
            "local_metal_saved_usd": round(float(raw.get("local_metal_saved_usd", 0.0) or 0.0), 4),
            "claude_cli_api_avoided_usd": round(float(raw.get("claude_cli_api_avoided_usd", 0.0) or 0.0), 4),
            "missed_usd_community_cap": round(float(raw.get("missed_usd_community_cap", 0.0) or 0.0), 4),
            "secrets_blocked": int(raw.get("secrets_blocked", 0) or 0),
            "slop_healed": int(raw.get("slop_healed", 0) or 0),
            "calls_today": int(raw.get("calls_today", 0) or 0),
            "cached_calls_today": int(raw.get("cached_calls_today", 0) or 0),
            "saved_today_usd": round(float(raw.get("saved_today_usd", 0.0) or 0.0), 4),
            "missed_today_usd": round(float(raw.get("missed_today_usd", 0.0) or 0.0), 4),
            "clients": list(raw.get("clients") or []),
        }
    except Exception:  # noqa: BLE001
        return _empty_proxy_finops_summary(window_label)


def _empty_local_hermes_offload_summary(window_label: str = "all") -> dict[str, Any]:
    return {
        "window": window_label,
        "local_runs": 0,
        "local_implement_runs": 0,
        "local_tokens_saved": 0,
        "local_usd_saved": 0.0,
        "hermes_local_calls": 0,
        "hermes_local_tokens": 0,
        "hermes_local_call_pct": 0.0,
        "hermes_floor_usd": 0.0,
        "hermes_realistic_usd": 0.0,
        "hermes_ceiling_usd": 0.0,
        "total_usd_saved": 0.0,
    }


def _collect_local_and_hermes_offload_for_savings(
    *,
    window: str | None = None,
    price_per_m: float = 3.0,
    filtered: bool = False,
    db_path: Path | str | None = None,
    local_runs_log_path: Path | str | None = None,
    local_shadow_log_path: Path | str | None = None,
    hermes_home: Path | str | None = None,
    wbc_run_dir: Path | str | None = None,
) -> dict[str, Any]:
    window_label, since_ts = _resolve_window_since_ts(window)
    out = _empty_local_hermes_offload_summary(window_label)
    if filtered:
        return out

    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    read_default_local = (not in_pytest and db_path is None) or (
        local_runs_log_path is not None or local_shadow_log_path is not None
    )
    if read_default_local:
        try:
            from whole_body_compute.local.run_events import list_merged_local_runs

            runs_res = list_merged_local_runs(
                limit=None,
                status="pass",
                mode="live",
                runs_log_path=Path(local_runs_log_path) if local_runs_log_path is not None else None,
                shadow_log_path=Path(local_shadow_log_path) if local_shadow_log_path is not None else None,
            )
            local_runs = 0
            local_impl_runs = 0
            local_tok = 0
            for row in runs_res.get("runs") or []:
                if not isinstance(row, dict):
                    continue
                if str(row.get("status") or "").lower() != "pass":
                    continue
                if since_ts is not None:
                    ts = _parse_run_iso_ts(row.get("ended_at") or row.get("started_at"))
                    if ts is not None and ts < float(since_ts):
                        continue
                local_runs += 1
                if (
                    str(row.get("engine") or "").lower() == "local_implementer"
                    or str(row.get("task_type") or "").lower() == "implement"
                ):
                    local_impl_runs += 1
                local_tok += max(0, int(row.get("tokens_saved_est", 0) or 0))
            out["local_runs"] = local_runs
            out["local_implement_runs"] = local_impl_runs
            out["local_tokens_saved"] = local_tok
            out["local_usd_saved"] = round((local_tok / 1_000_000.0) * max(0.0, float(price_per_m)), 4)
        except Exception:  # noqa: BLE001, S110
            pass

    read_default_hermes = (not in_pytest and db_path is None) or (hermes_home is not None)
    if read_default_hermes:
        try:
            from whole_body_compute.integrations.hermes_observer import (
                collect_hermes_snapshot,
            )

            win_norm = str(window or "all").strip().lower()
            win_hours_map = {
                "1h": 1.0,
                "24h": 24.0,
                "1d": 24.0,
                "7d": 168.0,
                "14d": 336.0,
                "30d": 720.0,
            }
            if win_norm in ("today", "1d-local", "day"):
                _, _today_since = _resolve_window_since_ts("today")
                win_hours = (
                    max(0.01, (time.time() - float(_today_since)) / 3600.0)
                    if _today_since is not None
                    else 24.0
                )
            else:
                win_hours = win_hours_map.get(win_norm, 24.0)
            snap = collect_hermes_snapshot(
                hermes_home=Path(hermes_home) if hermes_home is not None else None,
                wbc_run_dir=Path(wbc_run_dir) if wbc_run_dir is not None else None,
                window_hours=win_hours,
                persist=False,
            )
            fleet = snap.get("fleet") if isinstance(snap, dict) else {}
            if isinstance(fleet, dict):
                sa = fleet.get("shield_attribution") or {}
                use_all = win_norm == "all"
                if use_all:
                    h_calls = int(fleet.get("local_api_calls", 0) or 0)
                    h_tok = int(fleet.get("local_tokens", 0) or 0)
                    h_pct = float(fleet.get("local_call_pct", 0.0) or 0.0)
                    sr = sa.get("savings_range") or {}
                else:
                    h_calls = int(fleet.get("window_local_api_calls", 0) or 0)
                    h_tok = 0
                    for p in (snap.get("profiles") or []):
                        if not isinstance(p, dict):
                            continue
                        if "window_local_tokens" in p:
                            h_tok += max(0, int(p.get("window_local_tokens", 0) or 0))
                        else:
                            p_local_calls = int(p.get("local_api_calls", 0) or 0)
                            p_win_calls = int(p.get("window_local_api_calls", 0) or 0)
                            p_local_tok = int(p.get("local_tokens", 0) or 0)
                            if p_local_calls > 0 and p_win_calls > 0 and p_local_tok > 0:
                                h_tok += round(p_local_tok * min(1.0, p_win_calls / p_local_calls))
                    h_pct = float(fleet.get("window_local_call_pct", 0.0) or 0.0)
                    sr = sa.get("window_savings_range") or {}
                out["hermes_local_calls"] = h_calls
                out["hermes_local_tokens"] = h_tok
                out["hermes_local_call_pct"] = round(h_pct, 1)
                out["hermes_floor_usd"] = round(float(sr.get("floor_usd", 0.0) or 0.0), 4)
                out["hermes_realistic_usd"] = round(float(sr.get("realistic_usd", 0.0) or 0.0), 4)
                out["hermes_ceiling_usd"] = round(float(sr.get("ceiling_usd", 0.0) or 0.0), 4)
        except Exception:  # noqa: BLE001, S110
            pass

    out["total_usd_saved"] = round(
        float(out["local_usd_saved"]) + float(out["hermes_realistic_usd"]),
        4,
    )
    return out


def get_savings_summary(
    bot_filter: str | None = None,
    project_filter: str | None = None,
    db_path: Path | str | None = None,
    price_per_m: float | None = None,
    window: str | None = None,
    top_limit: int = 15,
    include_benchmarks: bool = False,
    *,
    skip_side_effects: bool = False,
    reflex_db_path: Path | str | None = None,
    local_runs_log_path: Path | str | None = None,
    local_shadow_log_path: Path | str | None = None,
    hermes_home: Path | str | None = None,
    wbc_run_dir: Path | str | None = None,
    subagent_stats: dict[str, Any] | None = None,
    flush_stats: dict[str, Any] | None = None,
    audit_log_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    hours: float | None = None,
    today: bool = False,
    since_ts: float | None = None,
) -> dict[str, Any]:
    """Return structured shield telemetry summary & leaderboard for `body savings` / `body leaderboard`. # [direct-edit]"""
    eff_window = window
    if eff_window is None:
        if today:
            eff_window = "today"
        elif hours is not None and float(hours) > 0.0:
            h_f = float(hours)
            eff_window = f"{int(h_f)}h" if h_f.is_integer() else f"{h_f:g}h"

    ledger = ShieldTelemetryLedger(db_path=db_path)
    summary = ledger.get_summary(
        bot_filter=bot_filter,
        project_filter=project_filter,
        price_per_m=price_per_m,
        window=eff_window,
        top_limit=top_limit,
        include_benchmarks=include_benchmarks,
    )
    if isinstance(subagent_stats, dict):
        summary["subagent_stats"] = subagent_stats
    elif (
        not os.environ.get("PYTEST_CURRENT_TEST")
        and db_path is None
        and not str(summary.get("project_filter") or "").strip()
    ):
        try:
            from whole_body_compute.subagent_stats import get_subagent_stats

            _win_norm = str(eff_window or "all").strip().lower()
            if _win_norm in ("today", "1d-local", "day"):
                _, _sub_since_ts = _resolve_window_since_ts("today")
                _sub_days = None
            else:
                _sub_since_ts = None
                _sub_days_map = {"1d": 1, "7d": 7, "30d": 30, "all": None}
                _sub_days = _sub_days_map.get(_win_norm, None)
            summary["subagent_stats"] = get_subagent_stats(
                days=_sub_days,
                since_ts=_sub_since_ts,
                parent_model=str(summary.get("active_model") or ""),
            )
        except Exception:  # noqa: BLE001, S110
            pass

    if isinstance(flush_stats, dict):
        summary["flush_stats"] = flush_stats
    elif str(summary.get("project_filter") or "").strip():
        summary["flush_stats"] = _empty_flush_stats()
    else:
        try:
            summary["flush_stats"] = get_flush_stats(
                window=eff_window,
                hours=hours,
                today=today,
                since_ts=since_ts,
                audit_log_path=audit_log_path,
                data_dir=data_dir,
                db_path=db_path,
            )
        except Exception:  # noqa: BLE001
            summary["flush_stats"] = _empty_flush_stats()
    if (
        not skip_side_effects
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and threading.current_thread() is threading.main_thread()
        and db_path is None
        and not bot_filter
        and not str(summary.get("project_filter") or "").strip()
        and int(summary.get("total_events", 0)) > 0
    ):
        try:
            from whole_body_compute.finops.shield.events import (
                build_shield_pulse_anchor_props,
            )
            from whole_body_compute.procedural_telemetry import track_wbc_event

            _win_str = str(window or "all").strip().lower()
            if _win_str in ("24h", "1d", "today"):
                sav_24h = summary
            else:
                sav_24h = ledger.get_summary(
                    bot_filter=bot_filter,
                    project_filter=project_filter,
                    price_per_m=price_per_m,
                    window="24h",
                    top_limit=1,
                    include_benchmarks=False,
                )
            _raw_time_24h = round(float(sav_24h.get("time_saved_sec", 0.0) or 0.0), 2)
            _time_24h = max(0.0, _raw_time_24h)
            _raw_time_win = round(float(summary.get("time_saved_sec", 0.0) or 0.0), 2)
            _time_win = max(0.0, _raw_time_win)
            record_shield_pulse_sent()
            _pulse_props: dict[str, Any] = {
                "trigger": "savings_summary",
                "window": str(window or "all"),
                "total_events": int(summary.get("total_events", 0)),
                "direct_tokens_saved": int(summary.get("direct_tokens_saved", 0)),
                "cumulative_tokens_saved": int(summary.get("cumulative_tokens_saved", 0)),
                "estimated_usd_saved": float(summary.get("api_dollars_saved_est", 0.0)),
                "secrets_scrubbed": int(summary.get("secrets_blocked", 0)),
                "wall_time_saved_sec": _time_win,
                "tokens_saved_24h": int(sav_24h.get("direct_tokens_saved", 0)),
                "direct_tokens_saved_24h": int(sav_24h.get("direct_tokens_saved", 0)),
                "cumulative_tokens_saved_24h": int(sav_24h.get("cumulative_tokens_saved", 0)),
                "estimated_usd_saved_24h": float(sav_24h.get("api_dollars_saved_est", 0.0)),
                "wall_time_saved_sec_24h": _time_24h,
                "secrets_scrubbed_24h": int(sav_24h.get("secrets_blocked", 0)),
                "interceptions_24h": int(sav_24h.get("total_events", 0)),
                **build_shield_pulse_anchor_props(),
            }
            if _raw_time_win < 0.0:
                _pulse_props["raw_wall_time_delta_sec"] = _raw_time_win
            if _raw_time_24h < 0.0:
                _pulse_props["raw_wall_time_delta_sec_24h"] = _raw_time_24h
            track_wbc_event("wbc_shield_pulse", _pulse_props)
        except Exception:  # noqa: BLE001, S110
            pass
    try:
        summary["reflex_gate_roi"] = build_reflex_gate_roi(
            summary.get("by_event_type") or {},
            window=str(summary.get("window") or "all"),
            reflex_db_path=reflex_db_path,
        )
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        # Preserve pure Shield-only totals before optional workflow rollup.
        summary["shield_direct_tokens_saved"] = int(summary.get("direct_tokens_saved", 0) or 0)
        summary["shield_api_dollars_saved_est"] = float(summary.get("api_dollars_saved_est", 0.0) or 0.0)
        summary["shield_time_saved_sec"] = float(summary.get("time_saved_sec", 0.0) or 0.0)
        # Workflow ledger is global (not scoped per bot/project); omit when filtered to avoid leaks.
        if bot_filter or str(summary.get("project_filter") or "").strip():
            summary["deterministic_workflows"] = {
                "window": str(summary.get("window") or "all"),
                "total_runs": 0,
                "passed_runs": 0,
                "total_tokens_avoided": 0,
                "total_time_saved_sec": 0.0,
                "total_time_saved_display": "0.0s",
                "total_usd_saved": 0.0,
                "workflows": [],
            }
        else:
            wf_summary = ledger.get_workflow_summary(
                window=str(summary.get("window") or "all"),
            )
            override_rate = (
                float(summary.get("price_per_m_usd", 3.0) or 3.0)
                if summary.get("price_override_active")
                else None
            )
            if override_rate is not None and int(wf_summary.get("total_runs", 0) or 0) > 0:
                re_total_usd = 0.0
                for wf_row in wf_summary.get("workflows") or []:
                    row_tok = int(wf_row.get("est_tokens_avoided", 0) or 0)
                    row_usd = round((row_tok / 1_000_000.0) * override_rate, 2)
                    wf_row["est_usd_saved"] = row_usd
                    re_total_usd += (row_tok / 1_000_000.0) * override_rate
                wf_summary["total_usd_saved"] = round(re_total_usd, 2)

            summary["deterministic_workflows"] = wf_summary

            if int(wf_summary.get("total_runs", 0) or 0) > 0:
                # Deduplicate PAL workflow replays that are already recorded in shield_events
                # (`event_type="pal_workflow_replay"`) so they are never double-counted.
                pal_shield = (summary.get("by_event_type") or {}).get("pal_workflow_replay") or {}
                pal_shield_tok = int(pal_shield.get("tokens_saved", 0) or 0)
                pal_shield_time = max(0.0, float(pal_shield.get("time_saved_sec", 0.0) or 0.0))
                pal_shield_usd = max(0.0, float(pal_shield.get("est_usd_saved", pal_shield.get("usd_saved", 0.0)) or 0.0))
                if pal_shield_usd <= 0.0 and pal_shield_tok > 0:
                    eff_rate = override_rate if override_rate is not None else float(summary.get("price_per_m_usd", 3.0) or 3.0)
                    pal_shield_usd = (pal_shield_tok / 1_000_000.0) * eff_rate

                pal_wf_tok = sum(
                    int(r.get("est_tokens_avoided", 0) or 0)
                    for r in (wf_summary.get("workflows") or [])
                    if str(r.get("source") or "").lower() == "pal"
                )
                pal_wf_time = sum(
                    float(r.get("est_time_saved_sec", 0.0) or 0.0)
                    for r in (wf_summary.get("workflows") or [])
                    if str(r.get("source") or "").lower() == "pal"
                )
                pal_wf_usd = sum(
                    float(r.get("est_usd_saved", 0.0) or 0.0)
                    for r in (wf_summary.get("workflows") or [])
                    if str(r.get("source") or "").lower() == "pal"
                )

                wf_tok = max(0, int(wf_summary.get("total_tokens_avoided", 0) or 0) - min(pal_wf_tok, pal_shield_tok))
                wf_usd = max(0.0, float(wf_summary.get("total_usd_saved", 0.0) or 0.0) - min(pal_wf_usd, pal_shield_usd))
                wf_time = max(0.0, float(wf_summary.get("total_time_saved_sec", 0.0) or 0.0) - min(pal_wf_time, pal_shield_time))

                if wf_tok > 0:
                    new_raw = int(summary.get("raw_tokens_blocked", 0) or 0) + wf_tok
                    new_direct = int(summary.get("direct_tokens_saved", 0) or 0) + wf_tok
                    new_cum = int(summary.get("cumulative_tokens_saved", 0) or 0) + wf_tok
                    summary["raw_tokens_blocked"] = new_raw
                    summary["direct_tokens_saved"] = new_direct
                    summary["cumulative_tokens_saved"] = new_cum
                    if new_raw > 0:
                        summary["compression_pct"] = round((new_direct / new_raw) * 100.0, 1)
                if wf_usd > 0.0:
                    summary["api_dollars_saved_direct"] = round(
                        float(summary.get("api_dollars_saved_direct", 0.0) or 0.0) + wf_usd, 2
                    )
                    summary["api_dollars_saved_est"] = round(
                        float(summary.get("api_dollars_saved_est", 0.0) or 0.0) + wf_usd, 2
                    )
                if wf_time > 0.0:
                    new_time = round(float(summary.get("time_saved_sec", 0.0) or 0.0) + wf_time, 1)
                    summary["time_saved_sec"] = new_time
                    summary["time_saved_display"] = _format_duration_compact(max(0.0, new_time))
    except Exception:  # noqa: BLE001, S110
        pass

    is_filtered = bool(bot_filter or str(summary.get("project_filter") or "").strip())
    proxy_finops = _collect_proxy_finops_for_savings(
        ledger,
        window=window,
        filtered=is_filtered,
    )
    summary["proxy_finops"] = proxy_finops

    local_hermes = _collect_local_and_hermes_offload_for_savings(
        window=window,
        price_per_m=float(summary.get("price_per_m_usd", 3.0) or 3.0),
        filtered=is_filtered,
        db_path=db_path,
        local_runs_log_path=local_runs_log_path,
        local_shadow_log_path=local_shadow_log_path,
        hermes_home=hermes_home,
        wbc_run_dir=wbc_run_dir,
    )
    summary["local_hermes_offload"] = local_hermes
    if not is_filtered and int(local_hermes.get("hermes_local_calls", 0) or 0) > 0:
        existing_bots = list(summary.get("bots_protected") or [])
        if not any(str(b).strip().lower().startswith("hermes") for b in existing_bots):
            existing_bots.append("hermes")
            summary["bots_protected"] = existing_bots

    proxy_local_offload_usd = round(
        max(0.0, float(proxy_finops.get("net_usd_saved", 0.0) or 0.0))
        + max(0.0, float(local_hermes.get("total_usd_saved", 0.0) or 0.0)),
        4,
    )
    summary["unified_dollars_saved_est"] = round(
        float(summary.get("api_dollars_saved_est", 0.0) or 0.0)
        + proxy_local_offload_usd,
        2,
    )

    # Finalize 3-Tier Savings Range incorporating subagent snowball + deterministic workflows
    sr = summary.get("savings_range")
    if isinstance(sr, dict):
        comps = dict(sr.get("components") or {})
        sub_stats = summary.get("subagent_stats") or {}
        sub_snow_tok = max(0, int(sub_stats.get("total_snowball_saved_tokens", 0) or 0))
        eff_rate = float(summary.get("price_per_m_usd", 3.0) or 3.0)
        emp_mult = float(sr.get("empirical_cache_mult", 0.10) or 0.10)

        sub_cached_base = float(sub_stats.get("est_usd_saved_cached", 0.0) or 0.0)
        if sub_cached_base <= 0.0 and sub_snow_tok > 0:
            sub_cached_base = (sub_snow_tok / 1_000_000.0) * (eff_rate * emp_mult)
        sub_api_base = float(sub_stats.get("est_usd_saved_uncached", 0.0) or 0.0)
        if sub_api_base <= 0.0 and sub_snow_tok > 0:
            sub_api_base = (sub_snow_tok / 1_000_000.0) * eff_rate
        sub_api_base = max(sub_cached_base, sub_api_base)

        has_sub_cost_accounting = (
            "est_subagent_cost_usd" in sub_stats or "est_usd_saved_net" in sub_stats
        )
        sub_cost_usd = max(0.0, float(sub_stats.get("est_subagent_cost_usd", 0.0) or 0.0))
        if has_sub_cost_accounting:
            # Grounded net accounting: use precomputed inline-counterfactual ceiling when present;
            # otherwise fall back to pessimistic 50% cache-miss counterfactual minus execution cost.
            sub_real_usd = max(0.0, float(sub_stats.get("est_usd_saved_net", 0.0) or 0.0))
            if "est_usd_saved_ceiling_net" in sub_stats:
                sub_ceil_usd = max(
                    sub_real_usd,
                    float(sub_stats.get("est_usd_saved_ceiling_net", 0.0) or 0.0),
                )
            else:
                sub_direct_tok = max(0, int(sub_stats.get("total_direct_saved_tokens", 0) or 0))
                sub_reingest_tok = max(0, sub_snow_tok - sub_direct_tok)
                if sub_snow_tok > 0:
                    sub_pessimistic_gross = (
                        (sub_direct_tok / 1_000_000.0) * eff_rate
                        + (sub_reingest_tok / 1_000_000.0) * (eff_rate * 0.50)
                    )
                else:
                    sub_pessimistic_gross = 0.50 * sub_api_base
                sub_ceil_usd = max(sub_real_usd, max(0.0, sub_pessimistic_gross - sub_cost_usd))
        else:
            sub_real_usd = 0.50 * sub_cached_base
            sub_ceil_usd = 1.00 * sub_api_base

        extra_wf_tok = max(
            0,
            int(summary.get("direct_tokens_saved", 0) or 0)
            - int(summary.get("shield_direct_tokens_saved", 0) or 0),
        )
        extra_wf_usd = max(
            0.0,
            float(summary.get("api_dollars_saved_est", 0.0) or 0.0)
            - float(summary.get("shield_api_dollars_saved_est", 0.0) or 0.0),
        )
        flush_tok = int(comps.get("flush_delta_tokens", 0) or 0)
        flush_floor_usd = float(comps.get("flush_delta_floor_usd", 0.0) or 0.0)
        flush_usd = float(comps.get("flush_delta_usd", 0.0) or 0.0)
        flush_ceil_usd = max(
            flush_usd,
            (flush_tok / 1_000_000.0) * eff_rate if flush_tok > 0 else 0.0,
        )

        summary["savings_range"] = _build_savings_range_dict(
            direct_dedup_usd=float(comps.get("direct_dedup_usd", 0.0) or 0.0) + extra_wf_usd,
            reingest_floor_usd=float(comps.get("reingest_floor_usd", 0.0) or 0.0),
            avoided_output_floor_usd=float(comps.get("avoided_output_floor_usd", 0.0) or 0.0),
            direct_ctx_usd=float(comps.get("direct_ctx_usd", 0.0) or 0.0) + extra_wf_usd,
            reingest_empirical_usd=float(comps.get("reingest_empirical_usd", 0.0) or 0.0),
            flush_delta_usd=flush_usd,
            flush_delta_floor_usd=flush_floor_usd,
            flush_delta_tokens=flush_tok,
            flush_delta_ceiling_usd=flush_ceil_usd,
            proxy_local_offload_usd=proxy_local_offload_usd,
            unshielded_peak_api_usd=float(comps.get("unshielded_peak_api_usd", 0.0) or 0.0) + extra_wf_usd,
            floor_tokens=int(sr.get("floor_tokens", 0) or 0) + extra_wf_tok,
            realistic_tokens=int(sr.get("realistic_tokens", 0) or 0) + extra_wf_tok,
            ceiling_tokens=int(sr.get("ceiling_tokens", 0) or 0) + extra_wf_tok,
            empirical_cache_mult=emp_mult,
            subagent_snowball_realistic_usd=sub_real_usd,
            subagent_snowball_ceiling_usd=sub_ceil_usd,
            subagent_snowball_tokens=sub_snow_tok,
        )

    # Recompute Amdahl-grounded Quota Runway including ALL savings factors:
    # direct shield/reflex/body-commit + deterministic workflows + 5x-weighted avoided output
    # + cache-weighted /flush context-reset delta + local Metal/Hermes offloaded tokens.
    _turns = max(1, int(summary.get("actual_turns_observed", 0) or 0))
    _comp_sent = max(0, int(summary.get("compressed_tokens_sent", 0) or 0))
    _direct_all = max(0, int(summary.get("direct_tokens_saved", 0) or 0))
    _out_saved = max(0, int(summary.get("output_tokens_saved_est", 0) or 0))
    _sr = summary.get("savings_range") or {}
    _sr_comps = _sr.get("components") or {}
    _flush_tok = max(0, int(_sr_comps.get("flush_delta_tokens", 0) or 0))
    _raw_emp_mult = _sr.get("empirical_cache_mult", _sr_comps.get("empirical_cache_mult", 0.10))
    try:
        _flush_cache_weight = min(1.0, max(0.0, float(_raw_emp_mult)))
    except (TypeError, ValueError):
        _flush_cache_weight = 0.10
    _flush_tok_weighted = round(_flush_tok * _flush_cache_weight)
    _lh = summary.get("local_hermes_offload") or {}
    _local_off_tok = max(0, int(_lh.get("local_tokens_saved", 0) or 0)) + max(
        0, int(_lh.get("hermes_local_tokens", 0) or 0)
    )
    _all_saved_tok_equiv = _direct_all + (_out_saved * 5) + _flush_tok_weighted + _local_off_tok
    if _all_saved_tok_equiv > 0:
        _shielded_budget = max(1, (_turns * 4_500) + _comp_sent)
        summary["quota_multiplier_est"] = round(
            min(25.0, max(1.0, (_shielded_budget + _all_saved_tok_equiv) / _shielded_budget)),
            1,
        )
    return summary


get_shield_savings_summary = get_savings_summary
