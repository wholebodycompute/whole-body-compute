"""Reflex gate ROI aggregation, workflow run recording, and deterministic workflow tables."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_data_dir, wbc_path_env
from whole_body_compute.core.sqlite_db import connect_sqlite

from .ledger import ShieldTelemetryLedger
from .targets import _format_duration_compact


def _resolve_default_audit_log_path() -> Path:
    env_p = wbc_path_env("WBC_IMMUNE_AUDIT_PATH")
    if env_p is not None:
        return env_p
    return wbc_data_dir() / "immune_audit.jsonl"


def _resolve_default_reflex_db_path() -> Path:
    env_p = wbc_path_env("WBC_REFLEX_DB_PATH")
    if env_p is not None:
        return env_p
    return wbc_data_dir() / "reflex_gates.sqlite"


def build_reflex_gate_roi(
    by_event_type: dict[str, dict[str, Any]],
    *,
    window: str = "all",
    reflex_db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Combine SpinalReflexGate ML health with `shield_savings_ledger` ROI per registered base gate.

    Shared-organ gates (e.g. `monolith_read_recon_gate` & `read_autoslice_window` -> `ast_slice_gate`)
    display their organ's ROI with `shared_organ=True`, while `unique_organ_totals` deduplicates
    attributed `event_type`s so headline totals are never double-counted.
    """
    from whole_body_compute.local.reflex_gate import (
        REGISTERED_REFLEX_GATES,
        STATE_GRADUATED,
        STATE_SHADOW,
        STATE_TRIPPED,
        get_reflex_gate_ledger_attribution,
    )

    resolved_reflex = (
        Path(reflex_db_path).expanduser() if reflex_db_path is not None else _resolve_default_reflex_db_path()
    )
    models_by_base: dict[str, list[dict[str, Any]]] = {}
    if resolved_reflex.is_file():
        try:
            with connect_sqlite(resolved_reflex, readonly=True, busy_timeout_ms=1500) as conn:
                rows = conn.execute(
                    """
                    SELECT gate_id, repo_key, state, sample_count, cv_accuracy, false_local_rate, consecutive_misses
                    FROM reflex_models
                    """
                ).fetchall()
                for g_id, r_key, st_val, s_cnt, cv_acc, fl_rate, misses in rows:
                    base_id = str(g_id or "").strip().split("@", 1)[0]
                    if not base_id:
                        continue
                    models_by_base.setdefault(base_id, []).append(
                        {
                            "gate_id": str(g_id),
                            "repo_key": str(r_key or "__global__"),
                            "state": str(st_val or STATE_SHADOW).upper(),
                            "sample_count": int(s_cnt or 0),
                            "cv_accuracy": float(cv_acc or 0.0),
                            "false_local_rate": float(fl_rate or 0.0),
                            "consecutive_misses": int(misses or 0),
                        }
                    )
        except (sqlite3.Error, OSError):
            models_by_base = {}

    registered_ids = [gid for gid, _ in REGISTERED_REFLEX_GATES]
    all_base_ids = list(registered_ids)
    for extra_gid in sorted(models_by_base.keys()):
        if extra_gid not in all_base_ids:
            all_base_ids.append(extra_gid)

    roi_rows: list[dict[str, Any]] = []
    unique_attributed_events: set[str] = set()
    shared_organ_groups: dict[str, dict[str, Any]] = {}

    for base_id in all_base_ids:
        repo_rows = models_by_base.get(base_id) or []
        grad_rows = [r for r in repo_rows if r["state"] == STATE_GRADUATED]
        tripped_rows = [r for r in repo_rows if r["state"] == STATE_TRIPPED]

        if grad_rows:
            eff_state = STATE_GRADUATED
            rep = max(
                grad_rows,
                key=lambda r: (
                    r["sample_count"],
                    1 if r["repo_key"] == "__global__" else 0,
                    r["cv_accuracy"],
                ),
            )
        elif tripped_rows:
            eff_state = STATE_TRIPPED
            rep = max(tripped_rows, key=lambda r: (r["sample_count"], r["cv_accuracy"]))
        elif repo_rows:
            eff_state = STATE_SHADOW
            global_with_samples = [r for r in repo_rows if r["repo_key"] == "__global__" and r["sample_count"] > 0]
            if global_with_samples:
                rep = max(global_with_samples, key=lambda r: (r["sample_count"], r["cv_accuracy"]))
            else:
                rep = max(repo_rows, key=lambda r: (r["sample_count"], r["cv_accuracy"]))
        else:
            eff_state = STATE_SHADOW
            rep = {
                "repo_key": "__global__",
                "sample_count": 0,
                "cv_accuracy": 0.0,
                "false_local_rate": 0.0,
                "consecutive_misses": 0,
            }

        attr = get_reflex_gate_ledger_attribution(base_id)
        ev_types = list(attr["event_types"])
        organ_lbl = str(attr["organ"])
        is_shared = bool(attr["shared_organ"])
        shared_with = list(attr["shared_with"])

        interceptions = 0
        turns = 0
        direct_tok = 0
        cum_tok = 0
        est_usd = 0.0
        wall_ms = 0.0
        for ev_t in ev_types:
            ev_stat = by_event_type.get(ev_t)
            if not ev_stat:
                continue
            unique_attributed_events.add(ev_t)
            interceptions += int(ev_stat.get("interceptions", ev_stat.get("events", 0)) or 0)
            turns += int(ev_stat.get("turns", ev_stat.get("events", 0)) or 0)
            direct_tok += int(ev_stat.get("direct_tokens_saved", ev_stat.get("tokens_saved", 0)) or 0)
            cum_tok += int(ev_stat.get("cumulative_tokens_saved", ev_stat.get("tokens_saved", 0)) or 0)
            est_usd += float(ev_stat.get("est_usd_saved", ev_stat.get("usd_saved", 0.0)) or 0.0)
            wall_ms += float(
                ev_stat.get(
                    "wall_clock_ms_saved",
                    float(ev_stat.get("time_saved_sec", 0.0) or 0.0) * 1000.0,
                )
                or 0.0
            )

        time_sec = round(wall_ms / 1000.0, 1)
        row_entry = {
            "gate_id": base_id,
            "state": eff_state,
            "graduated_repos": len(grad_rows),
            "sample_count": int(rep["sample_count"]),
            "cv_accuracy": round(float(rep["cv_accuracy"]), 4),
            "false_local_rate": round(float(rep["false_local_rate"]), 4),
            "consecutive_misses": max((int(r["consecutive_misses"]) for r in repo_rows), default=0),
            "organ": organ_lbl,
            "event_types": ev_types,
            "shared_organ": is_shared,
            "shared_with": shared_with,
            "interceptions": interceptions,
            "turns": turns,
            "direct_tokens_saved": direct_tok,
            "cumulative_tokens_saved": cum_tok,
            "est_usd_saved": round(est_usd, 2),
            "wall_clock_ms_saved": round(wall_ms, 1),
            "time_saved_sec": time_sec,
            "time_saved_display": _format_duration_compact(max(0.0, time_sec)),
        }
        roi_rows.append(row_entry)
        if is_shared:
            grp = shared_organ_groups.setdefault(
                organ_lbl,
                {"organ": organ_lbl, "event_types": ev_types, "gates": []},
            )
            if base_id not in grp["gates"]:
                grp["gates"].append(base_id)

    roi_rows.sort(
        key=lambda r: (
            -int(r["direct_tokens_saved"]),
            0 if r["state"] == STATE_GRADUATED else 1,
            -int(r["sample_count"]),
            str(r["gate_id"]),
        )
    )

    # Deduplicated totals across unique attributed event_types (no double-counting shared organs).
    u_hits = 0
    u_turns = 0
    u_direct = 0
    u_cum = 0
    u_usd = 0.0
    u_wall_ms = 0.0
    for ev_t in sorted(unique_attributed_events):
        ev_stat = by_event_type.get(ev_t) or {}
        u_hits += int(ev_stat.get("interceptions", ev_stat.get("events", 0)) or 0)
        u_turns += int(ev_stat.get("turns", ev_stat.get("events", 0)) or 0)
        u_direct += int(ev_stat.get("direct_tokens_saved", ev_stat.get("tokens_saved", 0)) or 0)
        u_cum += int(ev_stat.get("cumulative_tokens_saved", ev_stat.get("tokens_saved", 0)) or 0)
        u_usd += float(ev_stat.get("est_usd_saved", ev_stat.get("usd_saved", 0.0)) or 0.0)
        u_wall_ms += float(
            ev_stat.get(
                "wall_clock_ms_saved",
                float(ev_stat.get("time_saved_sec", 0.0) or 0.0) * 1000.0,
            )
            or 0.0
        )

    u_time_sec = round(u_wall_ms / 1000.0, 1)
    shared_organs = [
        {"organ": grp["organ"], "event_types": grp["event_types"], "gates": sorted(grp["gates"])}
        for grp in shared_organ_groups.values()
        if len(grp["gates"]) >= 2
    ]

    return {
        "window": str(window or "all"),
        "gates": roi_rows,
        "shared_organs": shared_organs,
        "unique_organ_totals": {
            "interceptions": u_hits,
            "turns": u_turns,
            "direct_tokens_saved": u_direct,
            "cumulative_tokens_saved": u_cum,
            "est_usd_saved": round(u_usd, 2),
            "wall_clock_ms_saved": round(u_wall_ms, 1),
            "time_saved_sec": u_time_sec,
            "time_saved_display": _format_duration_compact(max(0.0, u_time_sec)),
        },
    }


def _format_cv_flr_compact(cv_accuracy: float, false_local_rate: float) -> str:
    cv_pct = float(cv_accuracy or 0.0) * 100.0
    flr_pct = float(false_local_rate or 0.0) * 100.0
    cv_s = "100%" if cv_pct >= 99.95 else f"{cv_pct:.1f}%"
    flr_s = "0%" if flr_pct < 0.05 else (f"{flr_pct:.0f}%" if flr_pct >= 10.0 else f"{flr_pct:.1f}%")
    return f"{cv_s}/{flr_s}"


GATE_DISPLAY_NAMES: dict[str, str] = {
    "monolith_read_recon_gate": "AST Monolith Recon",
    "read_autoslice_window": "AST Read Auto-Slice",
    "recon_scout_sufficiency": "Scout Sufficiency",
    "stdout_compaction": "Shell Output Compactor",
    "foveal_hands_chain": "Eyes + Hands Chain",
    "context_snowball_guard": "Context Snowball Guard",
    "local_edit_test_promotion": "Local QA Loop Promoter",
    "single_file_edit_offload": "Local 1-File Edit Offload",
}


def format_reflex_gate_roi_table(
    roi_payload: dict[str, Any],
    *,
    indent: str = "",
    title: str | None = None,
) -> list[str]:
    """Render the compact unified Reflex Gate ROI table for `body savings` and `body savings --gaps`."""
    rows: list[dict[str, Any]] = list(roi_payload.get("gates") or [])
    shared_organs: list[dict[str, Any]] = list(roi_payload.get("shared_organs") or [])
    win_lbl = str(roi_payload.get("window") or "all").upper()
    header_title = title or f"🧠 Reflex Gate ROI (Window: {win_lbl}  |  organ totals authoritative):"

    lines = [
        f"{indent}{header_title}",
        f"{indent}┌───────────────────────────┬───────────┬─────────┬────────────┬────────┬────────────┬────────────┬─────────┐",
        f"{indent}│ Gate                      │ State     │ Samples │ CV / FLR   │   Hits │ Direct Tok │ Time Saved │ $ Saved │",
        f"{indent}├───────────────────────────┼───────────┼─────────┼────────────┼────────┼────────────┼────────────┼─────────┤",
    ]
    seen_shared_organs: set[str] = set()
    if rows:
        for row in rows:
            raw_gid = str(row.get("gate_id") or "unknown")
            base_gid = raw_gid.split("@", 1)[0]
            disp_gid = GATE_DISPLAY_NAMES.get(base_gid, raw_gid)
            is_shared = bool(row.get("shared_organ"))
            organ_key = str(row.get("organ") or "")
            is_dup_shared = is_shared and bool(organ_key) and (organ_key in seen_shared_organs)
            if is_shared and organ_key:
                seen_shared_organs.add(organ_key)
            star = "*" if is_shared else ""
            max_name = 25 - len(star)
            gate_lbl = (disp_gid[: max_name - 1] + "…" if len(disp_gid) > max_name else disp_gid) + star
            state_lbl = str(row.get("state") or "SHADOW")[:9]
            samples = int(row.get("sample_count", 0) or 0)
            cv_flr = _format_cv_flr_compact(
                float(row.get("cv_accuracy", 0.0) or 0.0),
                float(row.get("false_local_rate", 0.0) or 0.0),
            )
            if is_dup_shared:
                lines.append(
                    f"{indent}│ {gate_lbl:<25} │ {state_lbl:<9} │ {samples:>7,} │ {cv_flr:>10} │ "
                    f"{'shared':>6} │ {'↳ above':>10} │ {'↳ above':>10} │ {'↳ above':>7} │"
                )
            else:
                hits = int(row.get("interceptions", 0) or 0)
                hits_lbl = f"{hits:,}x"
                direct_tok = int(row.get("direct_tokens_saved", 0) or 0)
                time_disp = str(row.get("time_saved_display") or "0.0s")
                usd_val = float(row.get("est_usd_saved", 0.0) or 0.0)
                usd_lbl = f"${usd_val:.2f}"
                lines.append(
                    f"{indent}│ {gate_lbl:<25} │ {state_lbl:<9} │ {samples:>7,} │ {cv_flr:>10} │ "
                    f"{hits_lbl:>6} │ {direct_tok:>10,} │ {time_disp:>10} │ {usd_lbl:>7} │"
                )
    else:
        lines.append(
            f"{indent}│ (no reflex gates)         │ SHADOW    │       0 │     0%/0%  │     0x │          0 │       0.0s │   $0.00 │"
        )
    lines.append(
        f"{indent}└───────────────────────────┴───────────┴─────────┴────────────┴────────┴────────────┴────────────┴─────────┘"
    )
    for grp in shared_organs:
        g_names = " & ".join(str(g) for g in grp.get("gates") or [])
        lines.append(
            f"{indent}  * Shared organ ({grp.get('organ')}): {g_names} share ledger hits; headline totals are not double-counted."
        )
    return lines


def record_workflow_run(
    workflow_name: str,
    *,
    source: str = "script",
    steps_executed: int = 0,
    ui_ops: int = 0,
    elapsed_sec: float = 0.0,
    passed: bool = True,
    baseline_tokens: int | None = None,
    baseline_sec: float | None = None,
    price_per_m: float = 3.0,
    notes: str = "",
    db_path: Path | str | None = None,
    timestamp: float | None = None,
) -> bool:
    """Module-level convenience hook to log a deterministic / compiled workflow run to `body savings`."""
    try:
        ledger = ShieldTelemetryLedger(db_path=db_path)
        return ledger.record_workflow_run(
            workflow_name=workflow_name,
            source=source,
            steps_executed=steps_executed,
            ui_ops=ui_ops,
            elapsed_sec=elapsed_sec,
            passed=passed,
            baseline_tokens=baseline_tokens,
            baseline_sec=baseline_sec,
            price_per_m=price_per_m,
            notes=notes,
            timestamp=timestamp,
        )
    except Exception:  # noqa: BLE001
        return False


def format_deterministic_workflows_table(
    wf_payload: dict[str, Any],
    *,
    indent: str = "",
    title: str | None = None,
) -> list[str]:
    """Render the Deterministic Workflows table for `body savings` (included in headline totals)."""
    rows: list[dict[str, Any]] = list(wf_payload.get("workflows") or [])
    if not rows:
        return []
    win_lbl = str(wf_payload.get("window") or "all").upper()
    header_title = title or f"⚡ Deterministic Workflows (Window: {win_lbl}  |  included in headline totals):"

    def _fmt_tok_compact(n: int, prefix: str = "") -> str:
        if n >= 1_000_000:
            return f"{prefix}{n / 1_000_000:.2f}M tok"
        if n >= 1_000:
            return f"{prefix}{n / 1_000:.1f}k tok"
        return f"{prefix}{n} tok"

    lines = [
        f"{indent}{header_title}",
        f"{indent}┌────────────────────────┬────────┬──────┬──────────┬───────────────┬────────────┬─────────┐",
        f"{indent}│ Workflow               │ Source │ Runs │ Avg Time │ Est. Avoided  │ Time Saved │ $ Saved │",
        f"{indent}├────────────────────────┼────────┼──────┼──────────┼───────────────┼────────────┼─────────┤",
    ]
    for row in rows:
        raw_name = str(row.get("workflow_name") or "unknown")
        name_lbl = raw_name[:21] + "…" if len(raw_name) > 22 else raw_name
        src_lbl = str(row.get("source") or "script")[:6]
        runs_lbl = f"{int(row.get('runs', 0) or 0):,}x"
        avg_disp = str(row.get("avg_elapsed_display") or "0.0s")
        tok_val = int(row.get("est_tokens_avoided", 0) or 0)
        prefix = "" if str(row.get("baseline_kind") or "est") == "exact" else "~"
        tok_lbl = _fmt_tok_compact(tok_val, prefix=prefix)
        time_disp = str(row.get("est_time_saved_display") or "0.0s")
        usd_val = float(row.get("est_usd_saved", 0.0) or 0.0)
        usd_lbl = f"${usd_val:.2f}"
        lines.append(
            f"{indent}│ {name_lbl:<22} │ {src_lbl:<6} │ {runs_lbl:>4} │ {avg_disp:>8} │ "
            f"{tok_lbl:>13} │ {time_disp:>10} │ {usd_lbl:>7} │"
        )
    lines.append(
        f"{indent}└────────────────────────┴────────┴──────┴──────────┴───────────────┴────────────┴─────────┘"
    )
    lines.append(
        f"{indent}  * Counterfactual multi-turn avoidance (conservative floor or recorded PAL baseline); included in headline totals."
    )
    return lines
