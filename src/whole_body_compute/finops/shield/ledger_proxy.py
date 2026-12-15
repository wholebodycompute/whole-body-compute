"""Proxy call FinOps ledger and event-type ROI mixin for `ShieldTelemetryLedger`."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .constants import _LEDGER_LOCK
from .targets import _resolve_window_since_ts


class _ShieldLedgerProxyMixin:
    """Proxy call ledger recording/aggregation and per-event-type ROI queries."""

    db_path: Path

    def record_proxy_call(
        self,
        *,
        client_slug: str = "untagged",
        workflow_slug: str = "",
        provider: str = "anthropic",
        requested_model: str = "",
        routed_model: str = "",
        route_mode: str = "passthrough",
        cache_breakpoints_injected: int = 0,
        uncached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
        output_tokens: int = 0,
        baseline_usd: float = 0.0,
        actual_usd: float = 0.0,
        net_usd_saved: float = 0.0,
        subscription_equiv_usd: float = 0.0,
        missed_usd_community_cap: float = 0.0,
        secrets_blocked: int = 0,
        slop_healed: int = 0,
        ttfb_ms: float = 0.0,
        latency_ms: float = 0.0,
        status_code: int = 200,
        equivalent_input_tokens_saved: int = 0,
        timestamp: float | None = None,
    ) -> bool:
        """
        Insert a FinOps API proxy call receipt into `proxy_finops_ledger` and dual-write
        net savings into `shield_savings_ledger` so `body savings` reflects proxy ROI.
        Never raises exceptions.
        """
        try:
            self.ensure_schema()
            now_ts = float(timestamp) if timestamp is not None else time.time()
            c_slug = (client_slug or "untagged").strip() or "untagged"
            w_slug = (workflow_slug or "").strip()
            prov = (provider or "anthropic").strip().lower() or "anthropic"
            req_m = (requested_model or "").strip()
            rtd_m = (routed_model or req_m).strip()
            r_mode = (route_mode or "passthrough").strip()
            bp_inj = max(0, int(cache_breakpoints_injected or 0))
            u_in = max(0, int(uncached_input_tokens or 0))
            cw_tok = max(0, int(cache_write_tokens or 0))
            cr_tok = max(0, int(cache_read_tokens or 0))
            out_tok = max(0, int(output_tokens or 0))
            base_u = round(max(0.0, float(baseline_usd or 0.0)), 6)
            act_u = round(max(0.0, float(actual_usd or 0.0)), 6)
            net_u = round(float(net_usd_saved or 0.0), 6)
            missed_u = round(max(0.0, float(missed_usd_community_cap or 0.0)), 6)
            sec_blk = max(0, int(secrets_blocked or 0))
            slop_h = max(0, int(slop_healed or 0))
            ttfb = round(max(0.0, float(ttfb_ms or 0.0)), 3)
            lat = round(max(0.0, float(latency_ms or 0.0)), 3)
            code = int(status_code or 200)
            sub_eq_u = 0.0 if code >= 400 else round(max(0.0, float(subscription_equiv_usd or 0.0)), 6)

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO proxy_finops_ledger (
                            timestamp, client_slug, workflow_slug, provider,
                            requested_model, routed_model, route_mode,
                            cache_breakpoints_injected, uncached_input_tokens,
                            cache_write_tokens, cache_read_tokens, output_tokens,
                            baseline_usd, actual_usd, net_usd_saved,
                            missed_usd_community_cap, secrets_blocked, slop_healed,
                            ttfb_ms, latency_ms, status_code, subscription_equiv_usd
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            now_ts, c_slug, w_slug, prov, req_m, rtd_m, r_mode,
                            bp_inj, u_in, cw_tok, cr_tok, out_tok,
                            base_u, act_u, net_u, missed_u, sec_blk, slop_h,
                            ttfb, lat, code, sub_eq_u,
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()

            eq_saved = max(0, int(equivalent_input_tokens_saved or 0))
            if eq_saved == 0 and cr_tok > 0:
                eq_saved = int(round(cr_tok * 0.90))  # noqa: RUF046
            if eq_saved > 0 or sec_blk > 0:
                raw_est = u_in + cw_tok + cr_tok + out_tok
                comp_est = max(0, raw_est - eq_saved)
                low_mode = r_mode.lower()
                is_cli_shift = low_mode in ("claude_cli", "claude-cli")
                is_local_metal = low_mode in ("local", "local_fast_path") or (
                    low_mode == "chore_local" and act_u <= 0.0
                )
                ev_type = (
                    "proxy_subscription_quota_shift"
                    if is_cli_shift
                    else ("proxy_local_metal" if is_local_metal else "proxy_prompt_cache")
                )
                act_label = (
                    "api_meter_avoided_subscription_shift"
                    if is_cli_shift
                    else ("local_metal_zero_usd" if is_local_metal else r_mode)
                )
                self.record_event(
                    event_type=ev_type,
                    target=f"{c_slug}/{w_slug}" if w_slug else c_slug,
                    raw_tokens_est=raw_est,
                    compressed_tokens_est=comp_est,
                    tokens_saved=eq_saved,
                    secrets_blocked=sec_blk,
                    latency_ms=lat,
                    bot_name="body-proxy",
                    session_id=c_slug,
                    model_name=(req_m or rtd_m) if is_cli_shift else (rtd_m or req_m),
                    action_mode=act_label,
                    timestamp=now_ts,
                )
            return True
        except Exception:  # noqa: BLE001
            return False

    def get_proxy_client_summary(
        self,
        window: str | None = None,
        client_filter: str | None = None,
    ) -> dict[str, Any]:
        """
        Aggregate `proxy_finops_ledger` totals, today's cached call count (for Community
        250/day fail-open metering), and per-client attribution breakdown.
        """
        self.ensure_schema()
        window_label, since_ts = _resolve_window_since_ts(window)
        clauses: list[str] = []
        params_list: list[Any] = []
        if since_ts is not None:
            clauses.append("timestamp >= ?")
            params_list.append(float(since_ts))
        if client_filter:
            clauses.append("client_slug = ?")
            params_list.append(client_filter.strip())

        where_clause = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        now_dt = datetime.fromtimestamp(time.time(), tz=timezone.utc)
        utc_day_start = datetime(now_dt.year, now_dt.month, now_dt.day, tzinfo=timezone.utc).timestamp()

        with _LEDGER_LOCK:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT
                        client_slug,
                        COUNT(*) AS calls,
                        SUM(CASE WHEN cache_breakpoints_injected > 0 THEN 1 ELSE 0 END) AS cached_calls,
                        SUM(uncached_input_tokens) AS uncached_in,
                        SUM(cache_write_tokens) AS cache_write,
                        SUM(cache_read_tokens) AS cache_read,
                        SUM(output_tokens) AS output_tok,
                        SUM(baseline_usd) AS baseline_usd,
                        SUM(actual_usd) AS actual_usd,
                        SUM(net_usd_saved) AS net_usd_saved,
                        SUM(missed_usd_community_cap) AS missed_usd_cap,
                        SUM(secrets_blocked) AS secrets_blocked,
                        SUM(slop_healed) AS slop_healed,
                        SUM(
                            CASE
                                WHEN (route_mode IN ('local', 'local_fast_path') OR (route_mode = 'chore_local' AND actual_usd <= 0.0))
                                     AND status_code < 400
                                THEN 1 ELSE 0
                            END
                        ) AS local_metal_calls,
                        SUM(
                            CASE
                                WHEN (route_mode IN ('local', 'local_fast_path') OR (route_mode = 'chore_local' AND actual_usd <= 0.0))
                                     AND net_usd_saved > 0
                                THEN net_usd_saved ELSE 0.0
                            END
                        ) AS local_metal_saved_usd,
                        SUM(
                            CASE
                                WHEN net_usd_saved > 0
                                     AND route_mode NOT IN ('local', 'local_fast_path', 'claude_cli', 'claude-cli')
                                     AND NOT (route_mode = 'chore_local' AND actual_usd <= 0.0)
                                THEN net_usd_saved ELSE 0.0
                            END
                        ) AS cache_saved_usd,
                        SUM(
                            CASE
                                WHEN route_mode IN ('claude_cli', 'claude-cli') AND status_code < 400
                                THEN 1 ELSE 0
                            END
                        ) AS claude_cli_calls,
                        SUM(
                            CASE
                                WHEN route_mode IN ('claude_cli', 'claude-cli')
                                THEN net_usd_saved ELSE 0.0
                            END
                        ) AS claude_cli_api_avoided_usd,
                        SUM(
                            CASE
                                WHEN route_mode IN ('claude_cli', 'claude-cli')
                                THEN subscription_equiv_usd ELSE 0.0
                            END
                        ) AS claude_cli_subscription_equiv_usd
                    FROM proxy_finops_ledger
                    {where_clause}
                    GROUP BY client_slug
                    ORDER BY baseline_usd DESC, calls DESC;
                    """,
                    tuple(params_list),
                ).fetchall()

                today_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS calls_today,
                        SUM(CASE WHEN cache_breakpoints_injected > 0 THEN 1 ELSE 0 END) AS cached_today,
                        SUM(net_usd_saved) AS saved_today,
                        SUM(missed_usd_community_cap) AS missed_today
                    FROM proxy_finops_ledger
                    WHERE timestamp >= ?;
                    """,
                    (utc_day_start,),
                ).fetchone()
            finally:
                conn.close()

        clients: list[dict[str, Any]] = []
        total_calls = total_cached = total_sec = total_slop = 0
        total_local_calls = total_cli_calls = 0
        total_base = total_act = total_saved = total_missed = 0.0
        total_local_saved = total_cache_saved = total_cli_avoided = total_cli_sub_eq = 0.0
        for r in rows:
            c_item = {
                "client_slug": str(r[0] or "untagged"),
                "calls": int(r[1] or 0),
                "cached_calls": int(r[2] or 0),
                "uncached_input_tokens": int(r[3] or 0),
                "cache_write_tokens": int(r[4] or 0),
                "cache_read_tokens": int(r[5] or 0),
                "output_tokens": int(r[6] or 0),
                "baseline_usd": round(float(r[7] or 0.0), 4),
                "actual_usd": round(float(r[8] or 0.0), 4),
                "net_usd_saved": round(float(r[9] or 0.0), 4),
                "missed_usd_community_cap": round(float(r[10] or 0.0), 4),
                "secrets_blocked": int(r[11] or 0),
                "slop_healed": int(r[12] or 0),
                "local_metal_calls": int(r["local_metal_calls"] or 0),
                "local_metal_saved_usd": round(float(r["local_metal_saved_usd"] or 0.0), 4),
                "cache_saved_usd": round(float(r["cache_saved_usd"] or 0.0), 4),
                "claude_cli_calls": int(r["claude_cli_calls"] or 0),
                "claude_cli_api_avoided_usd": round(float(r["claude_cli_api_avoided_usd"] or 0.0), 4),
                "claude_cli_subscription_equiv_usd": round(float(r["claude_cli_subscription_equiv_usd"] or 0.0), 4),
            }
            clients.append(c_item)
            total_calls += c_item["calls"]
            total_cached += c_item["cached_calls"]
            total_base += c_item["baseline_usd"]
            total_act += c_item["actual_usd"]
            total_saved += c_item["net_usd_saved"]
            total_missed += c_item["missed_usd_community_cap"]
            total_sec += c_item["secrets_blocked"]
            total_slop += c_item["slop_healed"]
            total_local_calls += c_item["local_metal_calls"]
            total_local_saved += c_item["local_metal_saved_usd"]
            total_cache_saved += c_item["cache_saved_usd"]
            total_cli_calls += c_item["claude_cli_calls"]
            total_cli_avoided += c_item["claude_cli_api_avoided_usd"]
            total_cli_sub_eq += c_item["claude_cli_subscription_equiv_usd"]

        return {
            "window": window_label,
            "total_calls": total_calls,
            "cached_calls": total_cached,
            "baseline_usd": round(total_base, 4),
            "actual_usd": round(total_act, 4),
            "net_usd_saved": round(total_saved, 4),
            "local_metal_calls": total_local_calls,
            "local_metal_saved_usd": round(total_local_saved, 4),
            "cache_saved_usd": round(total_cache_saved, 4),
            "claude_cli_calls": total_cli_calls,
            "claude_cli_api_avoided_usd": round(total_cli_avoided, 4),
            "claude_cli_subscription_equiv_usd": round(total_cli_sub_eq, 4),
            "missed_usd_community_cap": round(total_missed, 4),
            "secrets_blocked": total_sec,
            "slop_healed": total_slop,
            "calls_today": int((today_row[0] if today_row else 0) or 0),
            "cached_calls_today": int((today_row[1] if today_row else 0) or 0),
            "saved_today_usd": round(float((today_row[2] if today_row else 0.0) or 0.0), 4),
            "missed_today_usd": round(float((today_row[3] if today_row else 0.0) or 0.0), 4),
            "clients": clients,
        }

    def get_event_type_roi(
        self,
        *,
        window: str | None = None,
        hours: float | None = None,
        bot_filter: str | None = None,
        project_filter: str | None = None,
        price_per_m: float | None = None,
        include_benchmarks: bool = False,
    ) -> dict[str, Any]:
        """Aggregate `shield_savings_ledger` ROI grouped by `event_type` and `(event_type, action_mode)`.

        Returns `(interceptions, turns, direct_tokens_saved, cumulative_tokens_saved, est_usd_saved,
        wall_clock_ms_saved)` per `event_type` over the requested `--window` or trailing `hours`.
        """
        since_override = (time.time() - max(0.01, float(hours)) * 3600.0) if hours is not None else None
        summary = self.get_summary(
            bot_filter=bot_filter,
            project_filter=project_filter,
            price_per_m=price_per_m,
            window=window,
            top_limit=1,
            include_benchmarks=include_benchmarks,
            since_ts_override=since_override,
        )
        by_event = summary.get("by_event_type") or {}
        roi_by_event: dict[str, dict[str, Any]] = {}
        for ev_type, st in by_event.items():
            roi_by_event[ev_type] = {
                "event_type": ev_type,
                "interceptions": int(st.get("interceptions", st.get("events", 0)) or 0),
                "turns": int(st.get("turns", st.get("events", 0)) or 0),
                "direct_tokens_saved": int(st.get("direct_tokens_saved", st.get("tokens_saved", 0)) or 0),
                "cumulative_tokens_saved": int(
                    st.get("cumulative_tokens_saved", st.get("tokens_saved", 0)) or 0
                ),
                "est_usd_saved": float(st.get("est_usd_saved", st.get("usd_saved", 0.0)) or 0.0),
                "wall_clock_ms_saved": float(
                    st.get("wall_clock_ms_saved", float(st.get("time_saved_sec", 0.0) or 0.0) * 1000.0) or 0.0
                ),
                "time_saved_sec": float(st.get("time_saved_sec", 0.0) or 0.0),
                "time_saved_display": str(st.get("time_saved_display") or "0.0s"),
            }
        return {
            "window": f"{float(hours):g}h" if hours is not None else str(summary.get("window") or "all"),
            "since_timestamp": summary.get("since_timestamp"),
            "by_event_type": roi_by_event,
            "by_action_mode": summary.get("by_action_mode") or {},
        }
