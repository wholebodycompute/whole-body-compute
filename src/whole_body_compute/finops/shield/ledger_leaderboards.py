"""Ledger row fetch/hygiene filtering and ranked leaderboard builders."""

from __future__ import annotations

from typing import Any

from .constants import _LEDGER_LOCK
from .detection import _is_benchmark_or_ephemeral_row
from .targets import (
    _format_duration_compact,
    _matches_project_filter,
    _normalize_target_label,
)


def _fetch_and_filter_summary_rows(
    ledger: Any,
    *,
    where_clause: str,
    params: tuple[Any, ...],
    since_ts: float | None,
    include_benchmarks: bool,
    clean_project_filter: str | None,
) -> tuple[list[Any], list[Any], Any, list[Any]]:
    with _LEDGER_LOCK:
        conn = ledger._connect()
        try:
            chron_rows = conn.execute(
                f"""
                SELECT
                    id, timestamp, bot_name, session_id, model_name, event_type,
                    action_mode, target, raw_tokens_est, compressed_tokens_est,
                    tokens_saved, secrets_blocked, latency_ms
                FROM shield_savings_ledger
                {where_clause}
                ORDER BY timestamp ASC, id ASC;
                """,
                params,
            ).fetchall()

            recent_rows = conn.execute(
                f"""
                SELECT
                    timestamp, bot_name, session_id, model_name, event_type,
                    action_mode, target, raw_tokens_est, compressed_tokens_est,
                    tokens_saved, secrets_blocked, latency_ms
                FROM shield_savings_ledger
                {where_clause}
                ORDER BY id DESC
                LIMIT 10;
                """,
                params,
            ).fetchall()

            proxy_clause = "WHERE timestamp >= ?" if since_ts is not None else ""
            proxy_params: tuple[Any, ...] = (float(since_ts),) if since_ts is not None else ()
            proxy_cache_row = conn.execute(
                f"""
                SELECT
                    COALESCE(SUM(uncached_input_tokens), 0) AS u_in,
                    COALESCE(SUM(cache_write_tokens), 0) AS c_wr,
                    COALESCE(SUM(cache_read_tokens), 0) AS c_rd
                FROM proxy_finops_ledger
                {proxy_clause};
                """,
                proxy_params,
            ).fetchone()

            lineage_rows = conn.execute(
                """
                SELECT
                    id, timestamp, bot_name, parent_session_id, child_session_id,
                    parent_flushed_ctx_tokens, repo_path
                FROM shield_flush_lineage
                ORDER BY id ASC;
                """
            ).fetchall()
        finally:
            conn.close()

    is_prod_db = ledger._is_default_prod_user_db()
    if not include_benchmarks:
        exclude_tmp = is_prod_db
        chron_rows = [
            cr
            for cr in chron_rows
            if not _is_benchmark_or_ephemeral_row(
                str(cr["target"] or ""),
                str(cr["session_id"] or ""),
                model_name=str(cr["model_name"] or ""),
                exclude_ephemeral_temp=exclude_tmp,
            )
        ]
        recent_rows = list(reversed(chron_rows[-10:]))

    if clean_project_filter:
        chron_rows = [
            cr
            for cr in chron_rows
            if _matches_project_filter(
                str(cr["target"] or ""),
                str(cr["session_id"] or ""),
                clean_project_filter,
            )
        ]
        recent_rows = list(reversed(chron_rows[-10:]))

    if is_prod_db and chron_rows:
        hygienic_rows = []
        prev_prod_row: tuple[float, tuple[str, str, str, str, str, int, int]] | None = None
        for cr in chron_rows:
            p_bot = str(cr["bot_name"])
            p_sid = str(cr["session_id"] or "default-session").strip() or "default-session"
            p_mod = str(cr["model_name"] or "").strip()
            p_mode = str(cr["action_mode"] or "").strip()
            p_ev = str(cr["event_type"] or "")
            p_ts = float(cr["timestamp"] or 0.0)
            p_raw = max(0, int(cr["raw_tokens_est"] or 0))
            p_comp = max(0, int(cr["compressed_tokens_est"] or 0))
            p_saved = max(0, int(cr["tokens_saved"] or 0))
            p_tgt = _normalize_target_label(str(cr["target"] or ""))

            if (
                p_mode == "promoted_offload"
                and p_mod == ""
                and p_ev in ("local_edit_test_promotion", "local_qa_loop", "local_edit_offload")
            ):
                continue
            if p_ev == "local_scout_offload" and p_mode == "silicon_offload":
                continue
            if p_ev == "vascular_block" and p_mode == "gate_allow" and p_saved == 0:
                continue
            if p_ev == "context_snowball_guard" and p_raw > 0 and p_saved == int(p_raw * 0.25):
                continue

            dup_sig = (p_bot, p_sid, p_ev, p_mode, p_tgt, p_raw, p_comp)
            if prev_prod_row is not None and dup_sig == prev_prod_row[1] and abs(p_ts - prev_prod_row[0]) < 0.25:
                continue
            prev_prod_row = (p_ts, dup_sig)
            hygienic_rows.append(cr)
        chron_rows = hygienic_rows
        recent_rows = list(reversed(chron_rows[-10:]))
    return chron_rows, recent_rows, proxy_cache_row, lineage_rows


def _build_summary_leaderboards(
    *,
    bot_agg: dict[str, dict[str, Any]],
    bot_cumulative_map: dict[str, int],
    bot_turns_map: dict[str, int],
    bot_reingest_usd_map: dict[str, float],
    event_agg: dict[str, dict[str, Any]],
    event_cumulative_map: dict[str, int],
    event_turns_map: dict[str, int],
    event_reingest_usd_map: dict[str, float],
    action_mode_agg: dict[tuple[str, str], dict[str, Any]],
    target_agg: dict[str, dict[str, Any]],
    session_meta_map: dict[tuple[str, str], dict[str, Any]],
    session_cum_map: dict[tuple[str, str], tuple[int, int, float]],
    direct_tokens_saved: int,
    secrets_blocked: int,
    detected_model: str,
    safe_top: int,
    eyes_lats: list[float],
    eyes_tokens_saved: int,
    eyes_time_sec: float,
    hands_lats: list[float],
    hands_tokens_saved: int,
    hands_time_sec: float,
    shield_lats: list[float],
    shield_tokens_saved: int,
    shield_time_sec: float,
    recent_rows: list[Any],
) -> dict[str, Any]:
    sorted_bots = sorted(
        bot_agg.items(),
        key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
        reverse=True,
    )
    by_bot: dict[str, dict[str, Any]] = {}
    bots_leaderboard: list[dict[str, Any]] = []
    for idx_bot, (b_name, b_st) in enumerate(sorted_bots, start=1):
        b_saved = int(b_st["tokens_saved"])
        b_cum_saved = int(bot_cumulative_map.get(b_name, b_saved))
        b_turns = int(bot_turns_map.get(b_name, int(b_st["events"])))
        b_time_sec = round(float(b_st["time_sec"]), 1)
        b_usd = round(
            float(b_st["direct_usd"]) + float(b_st["output_usd"]) + float(bot_reingest_usd_map.get(b_name, 0.0)),
            2,
        )
        b_avg_lat = round(sum(b_st["lats"]) / len(b_st["lats"]), 1) if b_st["lats"] else 0.0
        b_entry = {
            "rank": idx_bot,
            "bot_name": b_name,
            "events": int(b_st["events"]),
            "actual_turns_observed": b_turns,
            "raw_tokens": int(b_st["raw_tokens"]),
            "compressed_tokens": int(b_st["compressed_tokens"]),
            "tokens_saved": b_saved,
            "cumulative_tokens_saved": b_cum_saved,
            "quadratic_10turn_tokens_saved": b_cum_saved,
            "usd_saved": b_usd,
            "time_saved_sec": b_time_sec,
            "time_saved_display": _format_duration_compact(b_time_sec),
            "avg_latency_ms": b_avg_lat,
            "secrets_blocked": int(b_st["secrets_blocked"]),
        }
        by_bot[b_name] = b_entry
        bots_leaderboard.append(b_entry)

    sorted_events = sorted(
        event_agg.items(),
        key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
        reverse=True,
    )
    by_event_type: dict[str, dict[str, Any]] = {}
    organs_leaderboard: list[dict[str, Any]] = []
    organ_rank = 1
    for e_type, e_st in sorted_events:
        e_saved = int(e_st["tokens_saved"])
        e_cum = int(event_cumulative_map.get(e_type, e_saved))
        e_turns = int(event_turns_map.get(e_type, int(e_st["events"])))
        e_time_sec = round(float(e_st["time_sec"]), 1)
        e_wall_ms = round(float(e_st["time_sec"]) * 1000.0, 1)
        e_share = round((e_saved / direct_tokens_saved) * 100.0, 1) if direct_tokens_saved > 0 else 0.0
        e_usd = round(float(e_st["direct_usd"]) + float(e_st["output_usd"]), 2)
        e_est_usd = round(
            float(e_st["direct_usd"])
            + float(e_st["output_usd"])
            + float(event_reingest_usd_map.get(e_type, 0.0)),
            2,
        )
        e_avg_lat = round(sum(e_st["lats"]) / len(e_st["lats"]), 1) if e_st["lats"] else 0.0
        is_zero_sec_firewall = e_type in ("secret_redaction", "vascular_block") and e_saved <= 0
        ev_entry = {
            "rank": organ_rank if not is_zero_sec_firewall else len(by_event_type) + 1,
            "event_type": e_type,
            "events": int(e_st["events"]),
            "interceptions": int(e_st["events"]),
            "turns": e_turns,
            "raw_tokens": int(e_st["raw_tokens"]),
            "compressed_tokens": int(e_st["compressed_tokens"]),
            "tokens_saved": e_saved,
            "direct_tokens_saved": e_saved,
            "cumulative_tokens_saved": e_cum,
            "output_tokens_saved": int(e_st["output_tokens_saved"]),
            "share_pct": e_share,
            "usd_saved": e_usd,
            "est_usd_saved": e_est_usd,
            "avg_latency_ms": e_avg_lat,
            "time_saved_sec": e_time_sec,
            "wall_clock_ms_saved": e_wall_ms,
            "time_saved_display": _format_duration_compact(e_time_sec),
            "secrets_blocked": int(e_st["secrets_blocked"]),
        }
        by_event_type[e_type] = ev_entry
        if not is_zero_sec_firewall:
            organs_leaderboard.append(ev_entry)
            organ_rank += 1

    sec_red_st = event_agg.get("secret_redaction") or {}
    vasc_st = event_agg.get("vascular_block") or {}
    airlock_lats = list(sec_red_st.get("lats") or []) + list(vasc_st.get("lats") or [])
    security_airlock = {
        "secrets_blocked": secrets_blocked,
        "secret_redaction_events": int(sec_red_st.get("events", 0) or 0),
        "vascular_block_events": int(vasc_st.get("events", 0) or 0),
        "avg_latency_ms": round(sum(airlock_lats) / len(airlock_lats), 2) if airlock_lats else 0.0,
    }

    by_action_mode: dict[str, dict[str, Any]] = {}
    for (am_ev, am_mode), am_st in sorted(
        action_mode_agg.items(),
        key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
        reverse=True,
    ):
        am_key_str = f"{am_ev}:{am_mode}" if am_mode else am_ev
        am_time_sec = round(float(am_st["time_sec"]), 1)
        by_action_mode[am_key_str] = {
            "event_type": am_ev,
            "action_mode": am_mode,
            "interceptions": int(am_st["events"]),
            "direct_tokens_saved": int(am_st["tokens_saved"]),
            "est_usd_saved": round(float(am_st["direct_usd"]) + float(am_st["output_usd"]), 2),
            "wall_clock_ms_saved": round(float(am_st["time_sec"]) * 1000.0, 1),
            "time_saved_sec": am_time_sec,
            "time_saved_display": _format_duration_compact(am_time_sec),
        }

    sorted_targets = sorted(
        target_agg.items(),
        key=lambda kv: (kv[1]["tokens_saved"], kv[1]["events"]),
        reverse=True,
    )
    targets_leaderboard: list[dict[str, Any]] = []
    for idx_t, (t_name, t_st) in enumerate(sorted_targets[:safe_top], start=1):
        t_raw = int(t_st["raw_tokens"])
        t_comp = int(t_st["compressed_tokens"])
        t_saved = int(t_st["tokens_saved"])
        t_pct = round((t_saved / t_raw) * 100.0, 1) if t_raw > 0 else 0.0
        t_usd = round(float(t_st["direct_usd"]), 2)
        t_time_sec = round(float(t_st["time_sec"]), 1)
        t_avg_lat = round(sum(t_st["lats"]) / len(t_st["lats"]), 1) if t_st["lats"] else 0.0
        gates = t_st["gates"]
        if len(gates) == 1:
            gate_label = gates[0]
        elif len(gates) > 1:
            short_gates = [
                g.replace("local_metal_scout", "scout")
                .replace("scout_path_cache_served", "scout_cache")
                .replace("symbol_where_served", "where")
                .replace("doc_section_served", "docs")
                .replace("structured_next_served", "next_yaml")
                .replace("ast_slice_gate", "ast_slice")
                for g in gates
            ]
            gate_label = "+".join(short_gates)
        else:
            gate_label = "shield"
        targets_leaderboard.append(
            {
                "rank": idx_t,
                "target": t_name,
                "event_type": gate_label,
                "events": int(t_st["events"]),
                "raw_tokens": t_raw,
                "compressed_tokens": t_comp,
                "compression_pct": t_pct,
                "tokens_saved": t_saved,
                "usd_saved": t_usd,
                "avg_latency_ms": t_avg_lat,
                "time_saved_sec": t_time_sec,
                "time_saved_display": _format_duration_compact(t_time_sec),
                "secrets_blocked": int(t_st["secrets_blocked"]),
            }
        )

    sessions_leaderboard_raw: list[dict[str, Any]] = []
    for (b_name, s_id), s_meta in session_meta_map.items():
        s_saved = int(s_meta["tokens_saved"])
        s_cum, s_turns, s_reingest_usd = session_cum_map.get((b_name, s_id), (s_saved, 1, 0.0))
        s_time = round(float(s_meta["time_saved_sec"]), 1)
        s_usd = round(float(s_meta["direct_usd"]) + float(s_reingest_usd), 2)
        sessions_leaderboard_raw.append(
            {
                "session_id": s_id,
                "bot_name": b_name,
                "model_name": s_meta.get("model_name") or detected_model,
                "events": int(s_meta["events"]),
                "turns": int(s_turns),
                "tokens_saved": s_saved,
                "cumulative_tokens_saved": int(s_cum),
                "usd_saved": s_usd,
                "time_saved_sec": s_time,
                "time_saved_display": _format_duration_compact(s_time),
            }
        )
    sessions_leaderboard_raw.sort(key=lambda x: (x["tokens_saved"], x["time_saved_sec"]), reverse=True)
    sessions_leaderboard = [
        {**item, "rank": idx_s}
        for idx_s, item in enumerate(sessions_leaderboard_raw[: min(10, safe_top)], start=1)
    ]

    organs_breakdown = {
        "eyes": {
            "events": len(eyes_lats),
            "tokens_saved": eyes_tokens_saved,
            "avg_latency_ms": round(sum(eyes_lats) / len(eyes_lats), 2) if eyes_lats else 0.0,
            "time_saved_sec": round(eyes_time_sec, 1),
            "time_saved_display": _format_duration_compact(eyes_time_sec),
        },
        "hands": {
            "events": len(hands_lats),
            "tokens_saved": hands_tokens_saved,
            "avg_latency_ms": round(sum(hands_lats) / len(hands_lats), 2) if hands_lats else 0.0,
            "time_saved_sec": round(hands_time_sec, 1),
            "time_saved_display": _format_duration_compact(hands_time_sec),
        },
        "shield": {
            "events": len(shield_lats),
            "tokens_saved": shield_tokens_saved,
            "avg_latency_ms": round(sum(shield_lats) / len(shield_lats), 2) if shield_lats else 0.0,
            "secrets_blocked": secrets_blocked,
            "time_saved_sec": round(shield_time_sec, 1),
            "time_saved_display": _format_duration_compact(shield_time_sec),
        },
    }

    recent_events: list[dict[str, Any]] = [
        {
            "timestamp": float(r["timestamp"]),
            "bot_name": str(r["bot_name"]),
            "session_id": str(r["session_id"] or ""),
            "model_name": str(r["model_name"] or ""),
            "event_type": str(r["event_type"]),
            "action_mode": str(r["action_mode"] or ""),
            "target": str(r["target"]),
            "raw_tokens_est": int(r["raw_tokens_est"]),
            "compressed_tokens_est": int(r["compressed_tokens_est"]),
            "tokens_saved": int(r["tokens_saved"]),
            "secrets_blocked": int(r["secrets_blocked"]),
            "latency_ms": float(r["latency_ms"]),
        }
        for r in recent_rows
    ]
    return {
        "by_bot": by_bot,
        "bots_leaderboard": bots_leaderboard,
        "by_event_type": by_event_type,
        "organs_leaderboard": organs_leaderboard,
        "security_airlock": security_airlock,
        "by_action_mode": by_action_mode,
        "targets_leaderboard": targets_leaderboard,
        "sessions_leaderboard": sessions_leaderboard,
        "organs_breakdown": organs_breakdown,
        "recent_events": recent_events,
    }
