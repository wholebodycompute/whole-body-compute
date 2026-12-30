"""Open-Core Day-0 Origin Baseline, Compute Conditioning & Check-In Engine.

Maintains in `~/.whole_body_compute/finops_ledger.db` (SQLite WAL, test-isolated):
1. Immutable `origin_baseline_snapshot` (Day-0 pre-WBC or unshielded cohort baseline)
2. `finops_hourly_rollup` (rolling 48h, pruned at >72h) & `finops_daily_rollup` (all-time)
3. `Day-0 Efficiency Lift` comparisons without double-counting into savings ranges
4. `0-100 Compute Conditioning Score` (Context Hygiene, Flush Discipline, Reflex Adoption,
   Shield Precision), Clean-Context Streaks, Personal Bests & Spinal Reflex XP Bars
5. `Missed Pro Savings` rollup on Community tier
6. Weekly & Milestone (`Day 7`, `Day 30`, Reflex Graduation) check-ins & menu-bar pulse
7. Single-call `get_universal_finops_and_conditioning_bundle()` payload for HUD/MCP/CLI.

100% Free Open-Core module - zero dependencies on Pro-only modules.
"""

from __future__ import annotations

import datetime
import json
import logging
import sqlite3
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_str_env
from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.domain.day0_timeseries import build_day0_daily_series
from whole_body_compute.license import LicenseManager
from whole_body_compute.local.reflex_gate import (
    REGISTERED_REFLEX_GATES,
    get_reflex_gate_status_summary,
)
from whole_body_compute.organs.immune_scorecard import get_immune_pre_post_scorecard
from whole_body_compute.shield import get_shield_savings_summary
from whole_body_compute.universal_spend import (
    _is_testing_env,
    _parse_timestamp_any,
    _resolve_shield_db_path,
    _utc_day,
    _utc_iso,
    get_universal_spend_report,
    resolve_finops_db_path,
)

logger = logging.getLogger(__name__)

_LOCAL_REFLEX_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "local_metal_scout",
        "local_scout",
        "local_implement",
        "local_metal_implement",
        "local_edit_offload",
        "local_dev_offload",
        "eyes_foveal_dom",
        "screen_local_digest",
        "hands_ax_act",
        "hands_tactile",
        "hands_apfs_sandbox",
        "ast_slice_gate",
        "command_reflex",
        "stdout_compaction",
    }
)


def _connect_finops_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open `finops_ledger.db` in WAL mode with normal sync & busy timeout."""
    resolved = resolve_finops_db_path(db_path)
    return connect_sqlite(resolved, busy_timeout_ms=10000, row_factory=sqlite3.Row)


def ensure_finops_schema(db_path: Path | str | None = None) -> Path:
    """Create WAL tables in `finops_ledger.db` if not present."""
    resolved = resolve_finops_db_path(db_path)
    conn = _connect_finops_db(resolved)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS origin_baseline_snapshot (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                frozen_at TEXT NOT NULL,
                cutoff_timestamp TEXT NOT NULL,
                baseline_mode TEXT NOT NULL,
                badge_label TEXT NOT NULL,
                thread_count INTEGER NOT NULL DEFAULT 0,
                avg_steps_per_thread REAL NOT NULL DEFAULT 0.0,
                median_steps_per_thread REAL NOT NULL DEFAULT 0.0,
                bloat_pct REAL NOT NULL DEFAULT 0.0,
                marathon_rate_pct REAL NOT NULL DEFAULT 0.0,
                git_turns_per_commit REAL NOT NULL DEFAULT 0.0,
                avg_api_equiv_per_thread REAL NOT NULL DEFAULT 0.0,
                quota_runway_mult REAL NOT NULL DEFAULT 1.0,
                raw_json TEXT NOT NULL DEFAULT '{}'
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS finops_hourly_rollup (
                bucket_hour TEXT PRIMARY KEY,
                bucket_ts REAL NOT NULL,
                api_equiv_usd REAL NOT NULL DEFAULT 0.0,
                actual_billed_usd REAL NOT NULL DEFAULT 0.0,
                floor_saved_usd REAL NOT NULL DEFAULT 0.0,
                realistic_saved_usd REAL NOT NULL DEFAULT 0.0,
                ceiling_saved_usd REAL NOT NULL DEFAULT 0.0,
                bloat_pct REAL NOT NULL DEFAULT 0.0,
                avg_steps REAL NOT NULL DEFAULT 0.0,
                threads INTEGER NOT NULL DEFAULT 0,
                tokens INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_finops_hourly_ts ON finops_hourly_rollup(bucket_ts DESC);"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS finops_daily_rollup (
                bucket_day TEXT PRIMARY KEY,
                bucket_ts REAL NOT NULL,
                api_equiv_usd REAL NOT NULL DEFAULT 0.0,
                actual_billed_usd REAL NOT NULL DEFAULT 0.0,
                floor_saved_usd REAL NOT NULL DEFAULT 0.0,
                realistic_saved_usd REAL NOT NULL DEFAULT 0.0,
                ceiling_saved_usd REAL NOT NULL DEFAULT 0.0,
                bloat_pct REAL NOT NULL DEFAULT 0.0,
                avg_steps REAL NOT NULL DEFAULT 0.0,
                threads INTEGER NOT NULL DEFAULT 0,
                tokens INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_finops_daily_ts ON finops_daily_rollup(bucket_ts DESC);"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conditioning_checkins (
                checkin_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                created_at TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                score INTEGER NOT NULL DEFAULT 0,
                lift_pct REAL NOT NULL DEFAULT 0.0,
                payload_json TEXT NOT NULL DEFAULT '{}',
                acked_at TEXT
            );
            """
        )
        conn.commit()
        return resolved
    finally:
        conn.close()


def update_finops_rollups(
    timeseries: dict[str, list[dict[str, Any]]],
    db_path: Path | str | None = None,
    *,
    now_ts: float | None = None,
) -> dict[str, int]:
    """Persist daily (all-time) & hourly (rolling 48h, pruned >72h) rollups to SQLite."""
    ensure_finops_schema(db_path)
    now_val = time.time() if now_ts is None else float(now_ts)
    now_iso = _utc_iso(now_val)
    prune_cutoff = now_val - 72.0 * 3600.0

    daily_rows = list(timeseries.get("daily") or [])
    hourly_rows = list(timeseries.get("hourly_48h") or [])
    daily_count = 0
    hourly_count = 0

    conn = _connect_finops_db(db_path)
    try:
        for row in daily_rows:
            b_day = str(row.get("bucket") or "").strip()
            if not b_day:
                continue
            b_ts = _parse_timestamp_any(b_day) or now_val
            conn.execute(
                """
                INSERT INTO finops_daily_rollup (
                    bucket_day, bucket_ts, api_equiv_usd, actual_billed_usd,
                    floor_saved_usd, realistic_saved_usd, ceiling_saved_usd,
                    bloat_pct, avg_steps, threads, tokens, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bucket_day) DO UPDATE SET
                    bucket_ts = excluded.bucket_ts,
                    api_equiv_usd = excluded.api_equiv_usd,
                    actual_billed_usd = excluded.actual_billed_usd,
                    floor_saved_usd = excluded.floor_saved_usd,
                    realistic_saved_usd = excluded.realistic_saved_usd,
                    ceiling_saved_usd = excluded.ceiling_saved_usd,
                    bloat_pct = excluded.bloat_pct,
                    avg_steps = excluded.avg_steps,
                    threads = excluded.threads,
                    tokens = excluded.tokens,
                    updated_at = excluded.updated_at;
                """,
                (
                    b_day,
                    b_ts,
                    float(row.get("api_equiv_usd", 0.0) or 0.0),
                    float(row.get("actual_billed_usd", 0.0) or 0.0),
                    float(row.get("floor_saved_usd", 0.0) or 0.0),
                    float(row.get("realistic_saved_usd", 0.0) or 0.0),
                    float(row.get("ceiling_saved_usd", 0.0) or 0.0),
                    float(row.get("bloat_pct", 0.0) or 0.0),
                    float(row.get("avg_steps", 0.0) or 0.0),
                    int(row.get("threads", 0) or 0),
                    int(row.get("tokens", 0) or 0),
                    now_iso,
                ),
            )
            daily_count += 1

        for row in hourly_rows:
            b_hr = str(row.get("bucket") or "").strip()
            if not b_hr:
                continue
            b_ts = _parse_timestamp_any(f"{b_hr}:00:00Z" if len(b_hr) == 13 else b_hr) or now_val
            if b_ts < prune_cutoff:
                continue
            conn.execute(
                """
                INSERT INTO finops_hourly_rollup (
                    bucket_hour, bucket_ts, api_equiv_usd, actual_billed_usd,
                    floor_saved_usd, realistic_saved_usd, ceiling_saved_usd,
                    bloat_pct, avg_steps, threads, tokens, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bucket_hour) DO UPDATE SET
                    bucket_ts = excluded.bucket_ts,
                    api_equiv_usd = excluded.api_equiv_usd,
                    actual_billed_usd = excluded.actual_billed_usd,
                    floor_saved_usd = excluded.floor_saved_usd,
                    realistic_saved_usd = excluded.realistic_saved_usd,
                    ceiling_saved_usd = excluded.ceiling_saved_usd,
                    bloat_pct = excluded.bloat_pct,
                    avg_steps = excluded.avg_steps,
                    threads = excluded.threads,
                    tokens = excluded.tokens,
                    updated_at = excluded.updated_at;
                """,
                (
                    b_hr,
                    b_ts,
                    float(row.get("api_equiv_usd", 0.0) or 0.0),
                    float(row.get("actual_billed_usd", 0.0) or 0.0),
                    float(row.get("floor_saved_usd", 0.0) or 0.0),
                    float(row.get("realistic_saved_usd", 0.0) or 0.0),
                    float(row.get("ceiling_saved_usd", 0.0) or 0.0),
                    float(row.get("bloat_pct", 0.0) or 0.0),
                    float(row.get("avg_steps", 0.0) or 0.0),
                    int(row.get("threads", 0) or 0),
                    int(row.get("tokens", 0) or 0),
                    now_iso,
                ),
            )
            hourly_count += 1

        pruned = conn.execute(
            "DELETE FROM finops_hourly_rollup WHERE bucket_ts < ?;",
            (prune_cutoff,),
        ).rowcount
        conn.commit()
        return {
            "daily_upserted": daily_count,
            "hourly_upserted": hourly_count,
            "hourly_pruned": int(pruned or 0),
        }
    finally:
        conn.close()


def _is_test_shield_row(target: str, session_id: str) -> bool:
    """Return True if a shield ledger row came from a temp/pytest scratch path."""
    for s in (target, session_id):
        low = str(s or "").strip().lower().replace("\\", "/")
        if any(mk in low for mk in ("/tmp/", "/var/folders/", "pytest-of-", "pytest")):
            return True
    return False


def _inspect_shield_cutoff_and_sessions(
    shield_db_path: Path | str | None = None,
) -> tuple[float | None, set[str], set[str]]:
    """Return `(earliest_shield_ts, shielded_session_ids, flushed_parent_ids)`."""
    db_p = _resolve_shield_db_path(shield_db_path)
    if not db_p.is_file():
        return None, set(), set()

    earliest_ts: float | None = None
    shielded_sids: set[str] = set()
    flushed_parents: set[str] = set()
    conn: sqlite3.Connection | None = None
    try:
        conn = connect_sqlite(db_p, readonly=True, busy_timeout_ms=5000, row_factory=sqlite3.Row)
        has_ledger = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shield_savings_ledger'"
        ).fetchone()
        if has_ledger:
            rows = conn.execute(
                "SELECT timestamp, session_id, target FROM shield_savings_ledger ORDER BY timestamp ASC"
            ).fetchall()
            for r in rows:
                sid = str(r["session_id"] or "").strip()
                tgt = str(r["target"] or "").strip()
                if _is_test_shield_row(tgt, sid):
                    continue
                ts = float(r["timestamp"] or 0.0)
                if ts > 0.0 and (earliest_ts is None or ts < earliest_ts):
                    earliest_ts = ts
                if sid:
                    shielded_sids.add(sid)

        has_lineage = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shield_flush_lineage'"
        ).fetchone()
        if has_lineage:
            l_rows = conn.execute(
                "SELECT parent_session_id, child_session_id FROM shield_flush_lineage"
            ).fetchall()
            for lr in l_rows:
                p_id = str(lr["parent_session_id"] or "").strip()
                c_id = str(lr["child_session_id"] or "").strip()
                if p_id:
                    flushed_parents.add(p_id)
                    shielded_sids.add(p_id)
                if c_id:
                    shielded_sids.add(c_id)
    except sqlite3.Error as exc:
        logger.debug("Shield cutoff inspection skipped: %s", exc)
    finally:
        if conn is not None:
            conn.close()

    return earliest_ts, shielded_sids, flushed_parents


def _is_red_tight_thread(thread: dict[str, Any]) -> bool:
    """Return True if thread reached `RED_TIGHT` (>160K tok, >150 steps, or >50 turns)."""
    tier = str(thread.get("health_tier") or "").strip().upper()
    if tier == "RED":
        return True
    steps = int(thread.get("steps", 0) or 0)
    turns = int(thread.get("planner_turns", 0) or 0)
    max_ctx = int(thread.get("max_ctx_tokens", thread.get("peak_ctx_tokens", 0)) or 0)
    kb = float(thread.get("transcript_kb", 0.0) or 0.0)
    return steps > 150 or turns > 50 or max_ctx >= 160_000 or kb >= 640.0


def _thread_timestamp(thread: dict[str, Any]) -> float:
    """Extract thread epoch timestamp with sensible fallback."""
    for k in ("timestamp", "mtime", "last_modified_str", "created_at"):
        val = _parse_timestamp_any(thread.get(k))
        if val is not None:
            return val
    return 0.0


def _thread_api_equiv_usd(thread: dict[str, Any]) -> float:
    """Extract per-thread API-equivalent USD."""
    for k in ("exact_api_spend_usd", "api_equiv_usd", "estimated_spend_usd", "conservative_spend_usd"):
        if thread.get(k) is not None:
            try:
                return max(0.0, float(thread[k]))
            except (TypeError, ValueError):
                continue
    return 0.0


_ORIGIN_SCHEMA_VERSION = 3
_SUBSTANTIVE_MIN_STEPS = 10
_SUBSTANTIVE_MIN_COUNT = 5


def _needs_origin_baseline_freeze(db_path: Path | str | None = None) -> bool:
    """Return True if the Day-0 origin baseline has not yet been frozen or needs v3 upgrade."""
    ensure_finops_schema(db_path)
    conn = _connect_finops_db(db_path)
    try:
        row = conn.execute(
            "SELECT baseline_mode, raw_json FROM origin_baseline_snapshot WHERE id = 1;"
        ).fetchone()
        if row is None:
            return True
        if str(row["baseline_mode"] or "") != "unshielded_cohort":
            return False
        try:
            parsed = json.loads(str(row["raw_json"] or "{}"))
            ver = int(parsed.get("schema_version", 1) or 1) if isinstance(parsed, dict) else 1
        except ValueError:
            ver = 1
        return ver < _ORIGIN_SCHEMA_VERSION
    finally:
        conn.close()


def _filter_substantive_threads(
    threads: list[dict[str, Any]],
    *,
    min_steps: int = _SUBSTANTIVE_MIN_STEPS,
    min_count: int = _SUBSTANTIVE_MIN_COUNT,
) -> list[dict[str, Any]]:
    """Filter to substantive coding threads (`steps >= 10`) when >=5 exist; else keep all."""
    substantive = [th for th in threads if int(th.get("steps", 0) or 0) >= min_steps]
    return substantive if len(substantive) >= min_count else list(threads)


def _row_to_origin_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert `origin_baseline_snapshot` SQLite row into canonical dict."""
    raw_extra: dict[str, Any] = {}
    try:
        parsed = json.loads(str(row["raw_json"] or "{}"))
        if isinstance(parsed, dict):
            raw_extra = parsed
    except ValueError:
        raw_extra = {}
    return {
        "frozen_at": str(row["frozen_at"]),
        "cutoff_timestamp": str(row["cutoff_timestamp"]),
        "cutoff_epoch": float(raw_extra.get("cutoff_epoch", _parse_timestamp_any(row["cutoff_timestamp"]) or 0.0)),
        "baseline_mode": str(row["baseline_mode"]),
        "badge_label": str(row["badge_label"]),
        "thread_count": int(row["thread_count"]),
        "avg_steps_per_thread": float(row["avg_steps_per_thread"]),
        "median_steps_per_thread": float(row["median_steps_per_thread"]),
        "bloat_pct": float(row["bloat_pct"]),
        "marathon_rate_pct": float(row["marathon_rate_pct"]),
        "git_turns_per_commit": float(row["git_turns_per_commit"]),
        "avg_api_equiv_per_thread": float(row["avg_api_equiv_per_thread"]),
        "avg_cost_per_step_usd": float(raw_extra.get("avg_cost_per_step_usd", 0.0) or 0.0),
        "avg_input_tokens_per_step": float(raw_extra.get("avg_input_tokens_per_step", 0.0) or 0.0),
        "quota_runway_mult": float(row["quota_runway_mult"]),
        "is_empirical_fallback": bool(raw_extra.get("is_empirical_fallback", False)),
        "schema_version": int(raw_extra.get("schema_version", 1) or 1),
        "harness_counts": dict(raw_extra.get("harness_counts") or {}),
        "unmetered_pct": (
            float(raw_extra["unmetered_pct"])
            if raw_extra.get("unmetered_pct") is not None
            else None
        ),
    }


def get_or_freeze_origin_baseline(
    db_path: Path | str | None = None,
    shield_db_path: Path | str | None = None,
    threads: list[dict[str, Any]] | None = None,
    *,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Return the immutable Day-0 Origin Baseline, freezing it once on first run."""
    ensure_finops_schema(db_path)
    conn = _connect_finops_db(db_path)
    try:
        candidate_threads = list(threads) if threads is not None else []
        existing = conn.execute(
            "SELECT * FROM origin_baseline_snapshot WHERE id = 1;"
        ).fetchone()
        upgrading_snapshot = False
        if existing is not None:
            existing_dict = _row_to_origin_dict(existing)
            # `pre_wbc_historical` rows are 100% immutable; v3+ unshielded rows are immutable too.
            if (
                existing_dict["baseline_mode"] != "unshielded_cohort"
                or existing_dict["schema_version"] >= _ORIGIN_SCHEMA_VERSION
                or not candidate_threads
            ):
                return existing_dict
            upgrading_snapshot = True

        now_val = time.time() if now_ts is None else float(now_ts)
        earliest_shield_ts, shielded_sids, flushed_parents = _inspect_shield_cutoff_and_sessions(
            shield_db_path=shield_db_path
        )
        cutoff_ts = earliest_shield_ts if earliest_shield_ts is not None else now_val
        cutoff_iso = _utc_iso(cutoff_ts)

        pre_t0 = [
            th
            for th in candidate_threads
            if 0.0 < _thread_timestamp(th) < cutoff_ts
        ]

        if len(pre_t0) >= 5:
            baseline_mode = "pre_wbc_historical"
            badge_label = "Day-0 Origin Baseline"
            cohort = _filter_substantive_threads(pre_t0)
        else:
            unshielded = [
                th
                for th in candidate_threads
                if str(th.get("conv_id") or th.get("session_id") or "") not in shielded_sids
                and str(th.get("conv_id") or th.get("session_id") or "") not in flushed_parents
                and not bool(th.get("_wbc_hook_fired", False))
                and not bool(th.get("shielded", False))
            ]
            baseline_mode = "unshielded_cohort"
            badge_label = "Unshielded Baseline"
            cohort = _filter_substantive_threads(unshielded)

        is_empirical_fallback = False
        harness_counts: dict[str, int] = {}
        unmetered_pct: float | None = None
        if cohort:
            steps_list = [max(0, int(r.get("steps", 0) or 0)) for r in cohort]
            tot_steps = sum(steps_list)
            avg_steps = round(tot_steps / len(steps_list), 1)
            med_steps = round(float(statistics.median(steps_list)), 1)
            tot_in = sum(max(0, int(r.get("actual_cumulative_input_tokens", 0) or 0)) for r in cohort)
            tot_wasted = sum(max(0, int(r.get("wasted_bloat_tokens", 0) or 0)) for r in cohort)
            bloat_pct = round(min(100.0, (tot_wasted / max(1, tot_in)) * 100.0), 1) if tot_in > 0 else 0.0
            marathons = sum(1 for r in cohort if _is_red_tight_thread(r))
            marathon_rate = round((marathons / len(cohort)) * 100.0, 1)
            git_vals = [
                float(r["git_turns_per_commit"])
                for r in cohort
                if r.get("git_turns_per_commit") is not None
            ]
            git_turns = round(sum(git_vals) / len(git_vals), 2) if git_vals else 4.2
            tot_usd = sum(_thread_api_equiv_usd(r) for r in cohort)
            avg_usd = round(tot_usd / len(cohort), 2)
            avg_cost_per_step = round(tot_usd / max(1, tot_steps), 4) if tot_steps > 0 else 0.0
            avg_in_tok_per_step = round(tot_in / max(1, tot_steps), 0) if tot_steps > 0 else 0.0
            t_count = len(cohort)
            unmetered_cnt = 0
            for r in cohort:
                h_key = str(r.get("harness") or r.get("agent") or r.get("source") or "unknown").strip().lower() or "unknown"
                harness_counts[h_key] = harness_counts.get(h_key, 0) + 1
                if bool(r.get("is_estimated", False)) or str(r.get("metering") or "").lower() == "unmetered" or h_key in {"cline", "roo", "cline_roo"}:
                    unmetered_cnt += 1
            unmetered_pct = round((unmetered_cnt / t_count) * 100.0, 1)
        else:
            is_empirical_fallback = True
            t_count = 0
            avg_steps = 67.2
            med_steps = 54.0
            bloat_pct = 79.3
            marathon_rate = 34.0
            git_turns = 4.2
            avg_usd = 3.59
            avg_cost_per_step = 0.0534
            avg_in_tok_per_step = 35000.0

        frozen_iso = _utc_iso(now_val)
        raw_meta = {
            "cutoff_epoch": cutoff_ts,
            "is_empirical_fallback": is_empirical_fallback,
            "schema_version": _ORIGIN_SCHEMA_VERSION,
            "avg_cost_per_step_usd": avg_cost_per_step,
            "avg_input_tokens_per_step": avg_in_tok_per_step,
            "harness_counts": harness_counts,
            "unmetered_pct": unmetered_pct,
        }
        insert_verb = "INSERT OR REPLACE" if upgrading_snapshot else "INSERT OR IGNORE"
        conn.execute(
            f"""
            {insert_verb} INTO origin_baseline_snapshot (
                id, frozen_at, cutoff_timestamp, baseline_mode, badge_label,
                thread_count, avg_steps_per_thread, median_steps_per_thread,
                bloat_pct, marathon_rate_pct, git_turns_per_commit,
                avg_api_equiv_per_thread, quota_runway_mult, raw_json
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                frozen_iso,
                cutoff_iso,
                baseline_mode,
                badge_label,
                t_count,
                avg_steps,
                med_steps,
                bloat_pct,
                marathon_rate,
                git_turns,
                avg_usd,
                1.0,
                json.dumps(raw_meta),
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM origin_baseline_snapshot WHERE id = 1;"
        ).fetchone()
        assert row is not None
        return _row_to_origin_dict(row)
    finally:
        conn.close()


_TRACE_REPLAY_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_TRACE_REPLAY_CACHE_TTL_SEC = 60.0


def _normalize_replay_window(window: str | None) -> str:
    raw = str(window or "7d").strip().lower()
    if raw in {"today", "1d", "24h"}:
        return "24h"
    if raw in {"7d", "14d", "30d", "all"}:
        return raw
    return "7d"


def summarize_trace_replay(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a slim, UI-ready summary of a `run_offline_trace_replay` report."""
    if not isinstance(report, dict):
        return None
    actual = float(report.get("actual_usd", 0.0) or 0.0)
    shielded = float(report.get("shielded_usd", 0.0) or 0.0)
    rec_proj = float(report.get("recoverable_projected_usd", 0.0) or 0.0)
    rec_cons = float(report.get("recoverable_conservative_usd", 0.0) or 0.0)
    rec_pct = float(report.get("recoverable_pct", 0.0) or 0.0)
    shielded_pct = round(max(0.0, min(100.0, (shielded / actual) * 100.0)), 1) if actual > 0.0 else 100.0
    by_lever = dict(report.get("by_lever") or {})
    dom_lever = "none"
    dom_usd = 0.0
    for key, info in by_lever.items():
        val = float((info or {}).get("projected_usd", 0.0) or 0.0)
        if val > dom_usd:
            dom_usd = val
            dom_lever = str(key)
    dom_share_pct = round(min(100.0, (dom_usd / rec_proj) * 100.0), 0) if (rec_proj > 0.0 and dom_usd > 0.0) else 0.0
    cliff_events = int((by_lever.get("long_context_cliff") or {}).get("events", 0) or 0)
    return {
        "window": str(report.get("window") or "7d"),
        "episodes_scanned": int(report.get("episodes_scanned", 0) or 0),
        "turns_scanned": int(report.get("turns_scanned", 0) or 0),
        "actual_usd": round(actual, 2),
        "shielded_usd": round(shielded, 2),
        "shielded_pct": shielded_pct,
        "recoverable_conservative_usd": round(rec_cons, 2),
        "recoverable_projected_usd": round(rec_proj, 2),
        "recoverable_pct": round(rec_pct, 1),
        "dominant_lever": dom_lever,
        "dominant_lever_share_pct": dom_share_pct,
        "cliff_events": cliff_events,
        "by_lever": by_lever,
        "by_harness": dict(report.get("by_harness") or {}),
        "runtime_ms": round(float(report.get("runtime_ms", 0.0) or 0.0), 1),
    }


def _safe_trace_replay_summary(
    window: str,
    *,
    claude_dir: Path | str | None = None,
    codex_dir: Path | str | None = None,
    brain_dir: Path | str | None = None,
    now_ts: float | None = None,
    use_cache: bool = True,
) -> dict[str, Any] | None:
    """Compute (with 60s TTL cache) a slim 4-lever offline trace replay summary."""
    has_explicit_dirs = any(d is not None for d in (claude_dir, codex_dir, brain_dir))
    if _is_testing_env() and not has_explicit_dirs:
        return None
    replay_win = _normalize_replay_window(window)
    cache_key = (replay_win, f"{claude_dir}|{codex_dir}|{brain_dir}")
    now_val = time.time()
    if use_cache and not has_explicit_dirs:
        cached = _TRACE_REPLAY_CACHE.get(cache_key)
        if cached is not None and (now_val - cached[0]) < _TRACE_REPLAY_CACHE_TTL_SEC:
            return cached[1]
    try:
        from whole_body_compute.finops.trace_replay import run_offline_trace_replay

        raw = run_offline_trace_replay(
            window=replay_win,
            max_sessions=200,
            now_ts=now_ts,
            claude_dir=claude_dir,
            codex_dir=codex_dir,
            brain_dir=brain_dir,
        )
        summary = summarize_trace_replay(raw)
        if summary is not None and not has_explicit_dirs:
            _TRACE_REPLAY_CACHE[cache_key] = (now_val, summary)
        return summary
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("trace_replay summary unavailable: %s", exc)
        return None


def compute_day0_efficiency_lift(
    origin_baseline: dict[str, Any],
    active_threads: list[dict[str, Any]],
    *,
    shield_summary: dict[str, Any] | None = None,
    immune_scorecard: dict[str, Any] | None = None,
    trace_replay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare active rolling WBC-era cohort against frozen Day-0 Origin Baseline."""
    cutoff_epoch = float(
        origin_baseline.get("cutoff_epoch")
        or _parse_timestamp_any(origin_baseline.get("cutoff_timestamp"))
        or 0.0
    )
    b_mode = str(origin_baseline.get("baseline_mode") or "unshielded_cohort")
    post_threads = [
        th for th in active_threads if _thread_timestamp(th) >= cutoff_epoch
    ]
    cohort = post_threads if (b_mode == "pre_wbc_historical" and post_threads) else list(active_threads)
    cohort = _filter_substantive_threads(cohort)

    b_steps = float(origin_baseline.get("avg_steps_per_thread", 0.0) or 0.0)
    b_bloat = float(origin_baseline.get("bloat_pct", 0.0) or 0.0)
    b_mar = float(origin_baseline.get("marathon_rate_pct", 0.0) or 0.0)
    b_git = float(origin_baseline.get("git_turns_per_commit", 4.2) or 4.2)
    b_usd = float(origin_baseline.get("avg_api_equiv_per_thread", 0.0) or 0.0)
    b_cost_step = float(origin_baseline.get("avg_cost_per_step_usd", 0.0) or 0.0)
    if b_cost_step <= 0.0 and b_steps > 0.0 and b_usd > 0.0:
        b_cost_step = round(b_usd / b_steps, 4)
    b_tok_step = float(origin_baseline.get("avg_input_tokens_per_step", 0.0) or 0.0)

    b_count = int(origin_baseline.get("thread_count", 0) or 0)
    b_cutoff_raw = str(origin_baseline.get("cutoff_timestamp") or "")
    b_cutoff_date = b_cutoff_raw[:10] if len(b_cutoff_raw) >= 10 else ""
    b_med_steps = float(origin_baseline.get("median_steps_per_thread", 0.0) or 0.0)
    b_avg_steps = float(origin_baseline.get("avg_steps_per_thread", 0.0) or 0.0)
    b_harness_counts = dict(origin_baseline.get("harness_counts") or {})
    b_unmetered_pct = origin_baseline.get("unmetered_pct")
    replay_summary = summarize_trace_replay(trace_replay) if trace_replay is not None else None

    if not cohort:
        return {
            "has_active_data": False,
            "active_thread_count": 0,
            "baseline_mode": b_mode,
            "badge_label": str(origin_baseline.get("badge_label") or "Day-0 Origin Baseline"),
            "baseline_thread_count": b_count,
            "baseline_cutoff_date": b_cutoff_date,
            "baseline_avg_steps": b_avg_steps,
            "baseline_median_steps": b_med_steps,
            "baseline_harness_counts": b_harness_counts,
            "baseline_unmetered_pct": b_unmetered_pct,
            "is_empirical_fallback": bool(origin_baseline.get("is_empirical_fallback", False)),
            "avg_steps": {"before": b_steps, "after": b_steps, "delta_pct": 0.0},
            "bloat_pct": {"before": b_bloat, "after": b_bloat, "delta_pts": 0.0},
            "marathon_rate_pct": {"before": b_mar, "after": b_mar, "delta_pts": 0.0},
            "git_turns_per_commit": {"before": b_git, "after": b_git, "delta_pct": 0.0},
            "avg_api_equiv_per_thread": {"before": b_usd, "after": b_usd, "delta_pct": 0.0},
            "avg_cost_per_step": {"before": b_cost_step, "after": b_cost_step, "delta_pct": 0.0},
            "input_tokens_per_step": {"before": b_tok_step, "after": b_tok_step, "delta_pct": 0.0},
            "headline_lift_pct": 0.0,
            "highlights": [],
            "daily_series": [],
            "trace_replay": replay_summary,
        }

    tot_steps = sum(max(0, int(r.get("steps", 0) or 0)) for r in cohort)
    a_steps = round(tot_steps / len(cohort), 1)
    a_steps_list = [max(0, int(r.get("steps", 0) or 0)) for r in cohort]
    a_med_steps = round(float(statistics.median(a_steps_list)), 1) if a_steps_list else 0.0
    tot_in = sum(max(0, int(r.get("actual_cumulative_input_tokens", 0) or 0)) for r in cohort)
    tot_w = sum(max(0, int(r.get("wasted_bloat_tokens", 0) or 0)) for r in cohort)
    a_bloat = round(min(100.0, (tot_w / max(1, tot_in)) * 100.0), 1) if tot_in > 0 else 0.0
    mar_cnt = sum(1 for r in cohort if _is_red_tight_thread(r))
    a_mar = round((mar_cnt / len(cohort)) * 100.0, 1)
    thread_usds = [_thread_api_equiv_usd(r) for r in cohort]
    tot_usd = sum(thread_usds)
    a_usd = round(tot_usd / len(cohort), 2)
    a_med_usd = round(float(statistics.median(thread_usds)), 2) if thread_usds else 0.0
    step_costs = [
        _thread_api_equiv_usd(r) / max(1, int(r.get("steps", 0) or 0))
        for r in cohort
        if int(r.get("steps", 0) or 0) > 0
    ]
    a_med_cost_step = round(float(statistics.median(step_costs)), 4) if step_costs else 0.0
    a_cost_step = round(tot_usd / max(1, tot_steps), 4) if tot_steps > 0 else 0.0
    a_tok_step = round(tot_in / max(1, tot_steps), 0) if tot_steps > 0 else 0.0

    ss = shield_summary or {}
    isc = immune_scorecard or {}
    reflex_commits = int(isc.get("body_commit_count", 0) or 0) + int(
        ((ss.get("by_event_type") or {}).get("command_reflex") or {}).get("events", 0) or 0
    )
    git_vals = [
        float(r["git_turns_per_commit"])
        for r in cohort
        if r.get("git_turns_per_commit") is not None
    ]
    if git_vals:
        a_git = round(sum(git_vals) / len(git_vals), 2)
    elif reflex_commits > 0:
        a_git = 1.0
    else:
        a_git = b_git

    steps_delta_pct = round(((a_steps - b_steps) / b_steps) * 100.0, 1) if b_steps > 0 else 0.0
    bloat_delta_pts = round(a_bloat - b_bloat, 1)
    mar_delta_pts = round(a_mar - b_mar, 1)
    git_delta_pct = round(((a_git - b_git) / b_git) * 100.0, 1) if b_git > 0 else 0.0
    usd_delta_pct = round(((a_usd - b_usd) / b_usd) * 100.0, 1) if b_usd > 0 else 0.0
    cost_step_delta_pct = round(((a_cost_step - b_cost_step) / b_cost_step) * 100.0, 1) if b_cost_step > 0 else 0.0
    tok_step_delta_pct = round(((a_tok_step - b_tok_step) / b_tok_step) * 100.0, 1) if b_tok_step > 0 else 0.0

    lift_signals: list[float] = []
    if b_cost_step > 0:
        lift_signals.append(-cost_step_delta_pct)
    elif b_steps > 0:
        lift_signals.append(-steps_delta_pct)
    if b_tok_step > 0:
        lift_signals.append(-tok_step_delta_pct)
    elif b_bloat > 0:
        lift_signals.append(((b_bloat - a_bloat) / b_bloat) * 100.0)
    if b_mar > 0:
        lift_signals.append(((b_mar - a_mar) / b_mar) * 100.0)
    if b_usd > 0:
        lift_signals.append(-usd_delta_pct)

    headline_lift_pct = (
        round(max(-100.0, min(99.0, sum(lift_signals) / len(lift_signals))), 1)
        if lift_signals
        else 0.0
    )

    highlights = [
        f"Cost / Step: ${b_cost_step:.4f} -> ${a_cost_step:.4f} ({cost_step_delta_pct:+.1f}%)",
        f"Input Tok / Step: {b_tok_step:,.0f} -> {a_tok_step:,.0f} ({tok_step_delta_pct:+.1f}%)",
        f"Marathon Rate: {b_mar:.1f}% -> {a_mar:.1f}% ({mar_delta_pts:+.1f} pts)",
        f"Avg Thread API-Equiv: ${b_usd:.2f} -> ${a_usd:.2f} ({usd_delta_pct:+.1f}%)",
    ]

    return {
        "has_active_data": True,
        "active_thread_count": len(cohort),
        "baseline_mode": b_mode,
        "badge_label": str(origin_baseline.get("badge_label") or "Day-0 Origin Baseline"),
        "baseline_thread_count": b_count,
        "baseline_cutoff_date": b_cutoff_date,
        "baseline_avg_steps": b_avg_steps,
        "baseline_median_steps": b_med_steps,
        "baseline_harness_counts": b_harness_counts,
        "baseline_unmetered_pct": b_unmetered_pct,
        "is_empirical_fallback": bool(origin_baseline.get("is_empirical_fallback", False)),
        "avg_steps": {"before": b_steps, "after": a_steps, "median_before": b_med_steps, "median_after": a_med_steps, "delta_pct": steps_delta_pct},
        "bloat_pct": {"before": b_bloat, "after": a_bloat, "delta_pts": bloat_delta_pts},
        "marathon_rate_pct": {"before": b_mar, "after": a_mar, "delta_pts": mar_delta_pts},
        "git_turns_per_commit": {"before": b_git, "after": a_git, "delta_pct": git_delta_pct},
        "avg_api_equiv_per_thread": {"before": b_usd, "after": a_usd, "median_after": a_med_usd, "delta_pct": usd_delta_pct},
        "avg_cost_per_step": {"before": b_cost_step, "after": a_cost_step, "median_after": a_med_cost_step, "delta_pct": cost_step_delta_pct},
        "input_tokens_per_step": {"before": b_tok_step, "after": a_tok_step, "delta_pct": tok_step_delta_pct},
        "headline_lift_pct": headline_lift_pct,
        "highlights": highlights,
        "daily_series": build_day0_daily_series(
            cohort,
            b_cost_step=b_cost_step,
            b_tok_step=b_tok_step,
            b_mar=b_mar,
            b_usd=b_usd,
            thread_ts_fn=_thread_timestamp,
            is_red_tight_fn=_is_red_tight_thread,
            thread_usd_fn=_thread_api_equiv_usd,
            utc_day_fn=_utc_day,
        ),
        "trace_replay": replay_summary,
    }


def _safe_reflex_summary(reflex_db_path: Path | str | None = None) -> dict[str, Any]:
    """Read Spinal Reflex Gate status safely while isolating test runs."""
    if (
        _is_testing_env()
        and reflex_db_path is None
        and not wbc_str_env("WBC_DATA_DIR")
    ):
        return {"initialized": False, "gates": [], "min_samples": 50}
    try:
        return dict(get_reflex_gate_status_summary(db_path=reflex_db_path))
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        logger.debug("Reflex gate status read skipped: %s", exc)
        return {"initialized": False, "gates": [], "min_samples": 50}


def compute_conditioning_score(
    *,
    threads: list[dict[str, Any]],
    shield_summary: dict[str, Any] | None = None,
    immune_scorecard: dict[str, Any] | None = None,
    shield_db_path: Path | str | None = None,
    reflex_db_path: Path | str | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Compute 0-100 Whoop/Oura Compute Conditioning Score, Streaks & Reflex XP Bars."""
    now_val = time.time() if now_ts is None else float(now_ts)
    _, _, flushed_parents = _inspect_shield_cutoff_and_sessions(shield_db_path=shield_db_path)

    ss = shield_summary or {}
    isc = immune_scorecard or {}
    by_event = ss.get("by_event_type") or {}

    # 1. Context Hygiene (0..35 pts)
    tot_in = sum(max(0, int(r.get("actual_cumulative_input_tokens", 0) or 0)) for r in threads)
    tot_w = sum(max(0, int(r.get("wasted_bloat_tokens", 0) or 0)) for r in threads)
    if threads and tot_in > 0:
        bloat_pct = min(100.0, (tot_w / tot_in) * 100.0)
        hygiene_pts = min(35.0, max(0.0, ((100.0 - bloat_pct) / 75.0) * 35.0))
    elif threads:
        bloat_pct = 0.0
        hygiene_pts = 35.0
    else:
        bloat_pct = 0.0
        hygiene_pts = 0.0

    # 2. Flush & Thread Discipline (0..25 pts)
    def _is_unflushed_red(th: dict[str, Any]) -> bool:
        cid = str(th.get("conv_id") or th.get("session_id") or "")
        if cid and cid in flushed_parents:
            return False
        if bool(th.get("flushed", False)):
            return False
        return _is_red_tight_thread(th)

    if threads:
        clean_threads = sum(1 for th in threads if not _is_unflushed_red(th))
        flush_pts = (clean_threads / len(threads)) * 25.0
    else:
        flush_pts = 0.0

    # 3. Zero-Token Reflex Adoption (0..25 pts)
    body_commits = int(isc.get("body_commit_count", 0) or 0)
    cmd_reflex_ev = int((by_event.get("command_reflex") or {}).get("events", 0) or 0)
    effective_commits = max(body_commits, cmd_reflex_ev)
    raw_git_commits = int(isc.get("raw_git_commit_count", 0) or 0)
    local_ev_count = sum(
        int((by_event.get(ev_k) or {}).get("events", 0) or 0)
        for ev_k in _LOCAL_REFLEX_EVENT_TYPES
    )
    total_shield_ev = int(ss.get("total_events", 0) or 0)
    total_pre = int(isc.get("total_pre_checks", 0) or 0)
    denom = max(1, total_shield_ev, total_pre)

    if effective_commits + local_ev_count > 0:
        commit_ratio = (
            effective_commits / max(1, effective_commits + raw_git_commits)
            if (effective_commits + raw_git_commits) > 0
            else 0.0
        )
        local_ratio = min(1.0, local_ev_count / denom)
        reflex_pts = min(25.0, commit_ratio * 10.0 + local_ratio * 15.0)
    else:
        reflex_pts = 0.0

    # 4. Shield Precision (0..15 pts)
    ast_precision = float(ss.get("ast_precision_pct", 100.0) or 100.0)
    secret_leaks = int(isc.get("secret_output_alerts", 0) or 0)
    total_post = int(isc.get("total_post_verifications", 0) or 0)
    precision_denom = max(1, total_post, total_pre, total_shield_ev)
    secret_alert_rate = min(1.0, secret_leaks / precision_denom) if secret_leaks > 0 else 0.0
    if total_shield_ev > 0 or total_pre > 0:
        # Rate-scaled secret penalty: 0% -> 0 pts, 10%+ of checked outputs -> full -5.0 cap.
        secret_penalty = min(5.0, secret_alert_rate * 50.0)
        precision_pts = max(0.0, min(15.0, 15.0 * (ast_precision / 100.0) - secret_penalty))
    else:
        precision_pts = 0.0

    total_score = max(0, min(100, round(hygiene_pts + flush_pts + reflex_pts + precision_pts)))
    if total_score >= 85:
        zone = "PEAK"
    elif total_score >= 65:
        zone = "CONDITIONED"
    elif total_score >= 40:
        zone = "BUILDING"
    else:
        zone = "STRAINED"

    # Clean-Context Streaks (consecutive recent threads & days free of un-flushed RED_TIGHT)
    ordered_threads = sorted(threads, key=_thread_timestamp, reverse=True)
    streak_threads = 0
    for th in ordered_threads:
        if _is_unflushed_red(th):
            break
        streak_threads += 1

    day_has_red: dict[str, bool] = {}
    for th in ordered_threads:
        ts = _thread_timestamp(th) or now_val
        d_k = _utc_day(ts)
        if d_k not in day_has_red:
            day_has_red[d_k] = False
        if _is_unflushed_red(th):
            day_has_red[d_k] = True

    streak_days = 0
    for d_k in sorted(day_has_red.keys(), reverse=True):
        if day_has_red[d_k]:
            break
        streak_days += 1

    # Reflex Gate XP Bars
    rg_summary = _safe_reflex_summary(reflex_db_path=reflex_db_path)
    min_samples = int(rg_summary.get("min_samples", 50) or 50)
    raw_gates = list(rg_summary.get("gates") or [])
    reflex_xp_bars: list[dict[str, Any]] = []
    if raw_gates:
        for g in raw_gates:
            cnt = int(g.get("sample_count", 0) or 0)
            reflex_xp_bars.append(
                {
                    "gate_id": str(g.get("gate_id") or ""),
                    "repo_key": str(g.get("repo_key") or "global"),
                    "state": str(g.get("state") or "SHADOW"),
                    "sample_count": cnt,
                    "target_samples": min_samples,
                    "xp_pct": min(100.0, round((cnt / max(1, min_samples)) * 100.0, 1)),
                    "cv_accuracy": float(g.get("cv_accuracy", 0.0) or 0.0),
                }
            )
    else:
        for g_id, _desc in REGISTERED_REFLEX_GATES:
            reflex_xp_bars.append(
                {
                    "gate_id": g_id,
                    "repo_key": "global",
                    "state": "SHADOW",
                    "sample_count": 0,
                    "target_samples": min_samples,
                    "xp_pct": 0.0,
                    "cv_accuracy": 0.0,
                }
            )

    best_thread_steps = (
        min((max(1, int(th.get("steps", 0) or 0)) for th in threads), default=0)
        if threads
        else 0
    )

    return {
        "score": total_score,
        "zone": zone,
        "pillars": {
            "context_hygiene": {"score": round(hygiene_pts, 1), "max": 35, "bloat_pct": round(bloat_pct, 1)},
            "flush_thread_discipline": {"score": round(flush_pts, 1), "max": 25},
            "zero_token_reflex_adoption": {"score": round(reflex_pts, 1), "max": 25},
            "shield_precision": {
                "score": round(precision_pts, 1),
                "max": 15,
                "ast_precision_pct": round(ast_precision, 2),
                "secret_output_alerts": secret_leaks,
                "secret_alert_rate_pct": round(secret_alert_rate * 100.0, 2),
            },
        },
        "clean_context_streak_days": streak_days,
        "clean_context_streak_threads": streak_threads,
        "personal_bests": {
            "best_streak_threads": streak_threads,
            "best_streak_days": streak_days,
            "lowest_bloat_pct": round(bloat_pct, 1),
            "shortest_thread_steps": best_thread_steps,
            "highest_score": total_score,
        },
        "reflex_xp_bars": reflex_xp_bars,
    }


def compute_missed_pro_savings(
    *,
    threads: list[dict[str, Any]],
    shield_db_path: Path | str | None = None,
    license_path: Path | str | None = None,
    since_ts: float | None = None,
) -> dict[str, Any]:
    """Compute measured missed savings on Community tier (overflow above `$60/mo` + unflushed marathons)."""
    from whole_body_compute.onboarding.community_value_cap import (
        COMMUNITY_MONTHLY_VALUE_CAP_USD,
        estimate_metered_event_usd,
        next_month_reset_label,
    )

    active_tier = LicenseManager(license_path=Path(license_path) if license_path else None).get_active_tier()
    is_community = active_tier == "community"

    db_p = _resolve_shield_db_path(shield_db_path)
    _, _, flushed_parents = _inspect_shield_cutoff_and_sessions(shield_db_path=db_p)

    monthly_usd_saved = 0.0
    bbb_cap_missed_usd = 0.0
    proxy_cap_missed_usd = 0.0
    overflow_days_count = 0

    if db_p.is_file():
        conn: sqlite3.Connection | None = None
        try:
            conn = connect_sqlite(db_p, readonly=True, busy_timeout_ms=5000, row_factory=sqlite3.Row)
            has_shield = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shield_savings_ledger'"
            ).fetchone()
            if has_shield:
                sql = "SELECT timestamp, event_type, tokens_saved, target, session_id FROM shield_savings_ledger"
                params: tuple[Any, ...] = ()
                if since_ts is not None:
                    sql += " WHERE timestamp >= ?"
                    params = (float(since_ts),)
                by_day_usd: dict[str, float] = {}
                for r in conn.execute(sql, params).fetchall():
                    if _is_test_shield_row(str(r["target"] or ""), str(r["session_id"] or "")):
                        continue
                    ev_usd = estimate_metered_event_usd(
                        max(0, int(r["tokens_saved"] or 0)),
                        str(r["event_type"] or ""),
                    )
                    if ev_usd <= 0.0:
                        continue
                    monthly_usd_saved += ev_usd
                    d_k = _utc_day(float(r["timestamp"] or 0.0))
                    by_day_usd[d_k] = by_day_usd.get(d_k, 0.0) + ev_usd
                if monthly_usd_saved > COMMUNITY_MONTHLY_VALUE_CAP_USD:
                    bbb_cap_missed_usd = monthly_usd_saved - COMMUNITY_MONTHLY_VALUE_CAP_USD
                    overflow_days_count = len(by_day_usd)

            has_proxy = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='proxy_finops_ledger'"
            ).fetchone()
            if has_proxy:
                psql = "SELECT COALESCE(SUM(missed_usd_community_cap), 0.0) FROM proxy_finops_ledger"
                pparams: tuple[Any, ...] = ()
                if since_ts is not None:
                    psql += " WHERE timestamp >= ?"
                    pparams = (float(since_ts),)
                row_p = conn.execute(psql, pparams).fetchone()
                proxy_cap_missed_usd = float((row_p[0] if row_p else 0.0) or 0.0)
        except sqlite3.Error as exc:
            logger.debug("Missed savings ledger query skipped: %s", exc)
        finally:
            if conn is not None:
                conn.close()

    unflushed_marathon_count = 0
    unflushed_marathon_missed_usd = 0.0
    for th in threads:
        cid = str(th.get("conv_id") or th.get("session_id") or "")
        if cid and cid in flushed_parents:
            continue
        if bool(th.get("flushed", False)):
            continue
        if _is_red_tight_thread(th):
            unflushed_marathon_count += 1
            sav = float(th.get("usd_savable", 0.0) or 0.0)
            if sav <= 0.0:
                w_tok = max(0, int(th.get("wasted_bloat_tokens", 0) or 0))
                sav = (w_tok / 1_000_000.0) * 3.0 * 0.32
            unflushed_marathon_missed_usd += max(0.0, sav)

    bbb_total_missed = round(bbb_cap_missed_usd + proxy_cap_missed_usd, 2)
    unflushed_total_missed = round(unflushed_marathon_missed_usd, 2)
    raw_total = round(bbb_total_missed + unflushed_total_missed, 2)
    monthly_rounded = round(monthly_usd_saved, 2)
    remaining_free = round(max(0.0, COMMUNITY_MONTHLY_VALUE_CAP_USD - monthly_usd_saved), 2)

    return {
        "is_community_tier": is_community,
        "active_tier": active_tier,
        "monthly_usd_saved": monthly_rounded,
        "monthly_value_cap_usd": COMMUNITY_MONTHLY_VALUE_CAP_USD,
        "remaining_free_usd": remaining_free,
        "resets_on": next_month_reset_label(),
        "missed_usd_total": raw_total if is_community else 0.0,
        "raw_missed_usd_total": raw_total,
        "bbb_cap_missed_usd": bbb_total_missed if is_community else 0.0,
        "proxy_cap_missed_usd": round(proxy_cap_missed_usd, 2) if is_community else 0.0,
        "unflushed_marathon_missed_usd": unflushed_total_missed if is_community else 0.0,
        "unflushed_marathon_count": unflushed_marathon_count,
        "overflow_days_count": overflow_days_count,
    }


def _checkin_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert `conditioning_checkins` SQLite row into dict."""
    try:
        payload = json.loads(str(row["payload_json"] or "{}"))
    except ValueError:
        payload = {}
    return {
        "checkin_id": str(row["checkin_id"]),
        "kind": str(row["kind"]),
        "created_at": str(row["created_at"]),
        "title": str(row["title"]),
        "summary": str(row["summary"]),
        "score": int(row["score"]),
        "lift_pct": float(row["lift_pct"]),
        "payload": payload,
        "acked_at": row["acked_at"],
    }


def evaluate_and_get_checkins(
    *,
    db_path: Path | str | None = None,
    origin_baseline: dict[str, Any],
    day0_lift: dict[str, Any],
    conditioning: dict[str, Any],
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Generate and return non-intrusive Weekly & Milestone check-ins + menu-bar pulse."""
    ensure_finops_schema(db_path)
    now_val = time.time() if now_ts is None else float(now_ts)
    now_iso = _utc_iso(now_val)
    dt_now = datetime.datetime.fromtimestamp(now_val, tz=datetime.timezone.utc)
    iso_year, iso_week, _ = dt_now.isocalendar()

    score = int(conditioning.get("score", 0) or 0)
    lift_pct = float(day0_lift.get("headline_lift_pct", 0.0) or 0.0)
    streak_days = int(conditioning.get("clean_context_streak_days", 0) or 0)
    cutoff_epoch = float(
        origin_baseline.get("cutoff_epoch")
        or _parse_timestamp_any(origin_baseline.get("cutoff_timestamp"))
        or now_val
    )
    elapsed_days = max(0.0, (now_val - cutoff_epoch) / 86400.0)

    candidates: list[dict[str, Any]] = []
    if day0_lift.get("has_active_data") or score > 0:
        candidates.append(
            {
                "checkin_id": f"weekly:{iso_year}-W{iso_week:02d}",
                "kind": "weekly",
                "title": "Weekly Check-In Ready",
                "summary": (
                    f"Conditioning Score {score}/100 ({conditioning.get('zone', 'BUILDING')}) · "
                    f"{lift_pct:+.1f}% vs Day 0 · {streak_days}d clean-context streak"
                ),
                "payload": {"iso_year": iso_year, "iso_week": iso_week, "streak_days": streak_days},
            }
        )

    if elapsed_days >= 7.0:
        candidates.append(
            {
                "checkin_id": "milestone:day_7",
                "kind": "day_7",
                "title": "Day 7 Conditioning Milestone",
                "summary": f"7 days since Day-0 baseline · Score {score}/100 ({lift_pct:+.1f}% efficiency lift)",
                "payload": {"elapsed_days": round(elapsed_days, 1)},
            }
        )

    if elapsed_days >= 30.0:
        candidates.append(
            {
                "checkin_id": "milestone:day_30",
                "kind": "day_30",
                "title": "Day 30 Conditioning Milestone",
                "summary": f"30 days since Day-0 baseline · Score {score}/100 ({lift_pct:+.1f}% efficiency lift)",
                "payload": {"elapsed_days": round(elapsed_days, 1)},
            }
        )

    conn = _connect_finops_db(db_path)
    try:
        conn.execute("DELETE FROM conditioning_checkins WHERE kind = 'reflex_graduation';")
        for c in candidates:
            conn.execute(
                """
                INSERT INTO conditioning_checkins (
                    checkin_id, kind, created_at, title, summary, score, lift_pct, payload_json, acked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
                ON CONFLICT(checkin_id) DO UPDATE SET
                    title = excluded.title,
                    summary = excluded.summary,
                    score = excluded.score,
                    lift_pct = excluded.lift_pct,
                    payload_json = excluded.payload_json;
                """,
                (
                    c["checkin_id"],
                    c["kind"],
                    now_iso,
                    c["title"],
                    c["summary"],
                    score,
                    lift_pct,
                    json.dumps(c["payload"]),
                ),
            )
        conn.commit()
        rows = conn.execute(
            "SELECT * FROM conditioning_checkins WHERE kind != 'reflex_graduation' ORDER BY created_at DESC, checkin_id DESC LIMIT 25;"
        ).fetchall()
    finally:
        conn.close()

    all_checkins = [_checkin_row_to_dict(r) for r in rows]
    unacked = [c for c in all_checkins if not c.get("acked_at")]
    latest = unacked[0] if unacked else (all_checkins[0] if all_checkins else None)

    lift_sign = "+" if lift_pct >= 0 else ""
    if unacked:
        top = unacked[0]
        menu_title = (
            f"{top['title']} · Score {score} ({lift_sign}{lift_pct:.0f}% vs Day 0)"
        )
        pulse = {
            "has_unread": True,
            "checkin_id": top["checkin_id"],
            "menu_title": menu_title,
            "score": score,
            "lift_vs_day0_pct": lift_pct,
        }
    else:
        pulse = {
            "has_unread": False,
            "checkin_id": None,
            "menu_title": f"Compute Conditioning · Score {score} ({lift_sign}{lift_pct:.0f}% vs Day 0)",
            "score": score,
            "lift_vs_day0_pct": lift_pct,
        }

    return {
        "unacked_checkins": unacked,
        "all_checkins": all_checkins,
        "latest_checkin": latest,
        "menu_bar_pulse": pulse,
    }


def get_checkins_snapshot(
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Read current check-ins and menu-bar pulse directly from SQLite (<2ms, no full telemetry scan)."""
    ensure_finops_schema(db_path)
    conn = _connect_finops_db(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM conditioning_checkins WHERE kind != 'reflex_graduation' ORDER BY created_at DESC, checkin_id DESC LIMIT 25;"
        ).fetchall()
    finally:
        conn.close()

    all_checkins = [_checkin_row_to_dict(r) for r in rows]
    unacked = [c for c in all_checkins if not c.get("acked_at")]
    latest = unacked[0] if unacked else (all_checkins[0] if all_checkins else None)

    score = int((latest or {}).get("score") or 0)
    lift_pct = float((latest or {}).get("lift_pct") or 0.0)
    lift_sign = "+" if lift_pct >= 0 else ""
    if unacked:
        top = unacked[0]
        pulse = {
            "has_unread": True,
            "checkin_id": top["checkin_id"],
            "menu_title": f"{top['title']} · Score {score} ({lift_sign}{lift_pct:.0f}% vs Day 0)",
            "score": score,
            "lift_vs_day0_pct": lift_pct,
        }
    else:
        pulse = {
            "has_unread": False,
            "checkin_id": None,
            "menu_title": f"Compute Conditioning · Score {score} ({lift_sign}{lift_pct:.0f}% vs Day 0)",
            "score": score,
            "lift_vs_day0_pct": lift_pct,
        }

    return {
        "unacked_checkins": unacked,
        "all_checkins": all_checkins,
        "latest_checkin": latest,
        "menu_bar_pulse": pulse,
    }


def acknowledge_checkin(
    checkin_id: str,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Mark a conditioning check-in as acknowledged (`acked_at`) in SQLite."""
    ensure_finops_schema(db_path)
    now_iso = _utc_iso()
    conn = _connect_finops_db(db_path)
    try:
        cur = conn.execute(
            "UPDATE conditioning_checkins SET acked_at = ? WHERE checkin_id = ?;",
            (now_iso, checkin_id),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM conditioning_checkins WHERE checkin_id = ?;",
            (checkin_id,),
        ).fetchone()
        return {
            "checkin_id": checkin_id,
            "acknowledged": bool(cur.rowcount and cur.rowcount > 0),
            "acked_at": row["acked_at"] if row is not None else now_iso,
        }
    finally:
        conn.close()


def _safe_shield_summary(
    shield_db_path: Path | str | None,
    window: str,
) -> dict[str, Any]:
    resolved = _resolve_shield_db_path(shield_db_path)
    if _is_testing_env() and not resolved.is_file():
        return {}
    try:
        return dict(
            get_shield_savings_summary(
                db_path=resolved,
                window=window,
                skip_side_effects=True,
            )
        )
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        logger.debug("Shield summary read skipped: %s", exc)
        return {}


def _safe_immune_scorecard(window: str) -> dict[str, Any]:
    if (
        _is_testing_env()
        and not wbc_str_env("WBC_DATA_DIR")
        and not wbc_str_env("WBC_IMMUNE_AUDIT_LOG")
    ):
        return {}
    try:
        return dict(get_immune_pre_post_scorecard(limit=200, window=window))
    except (OSError, ValueError, RuntimeError) as exc:
        logger.debug("Immune scorecard read skipped: %s", exc)
        return {}


def get_universal_finops_and_conditioning_bundle(
    window: str = "30d",
    db_path: Path | str | None = None,
    shield_db_path: Path | str | None = None,
    subscriptions_path: Path | str | None = None,
    reflex_db_path: Path | str | None = None,
    sync_providers: bool = False,
    *,
    brain_dir: Path | str | None = None,
    claude_dir: Path | str | None = None,
    cursor_dir: Path | str | None = None,
    codex_dir: Path | str | None = None,
    claude_desktop_dir: Path | str | None = None,
    config_dir: Path | str | None = None,
    license_path: Path | str | None = None,
    transport: Callable[..., Any] | None = None,
    use_cache: bool = True,
    threads_override: list[dict[str, Any]] | None = None,
    trace_replay_override: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Single-call JSON bundle combining Universal Spend, Day-0 Baseline, Conditioning & Check-Ins."""
    spend = get_universal_spend_report(
        window=window,
        db_path=db_path,
        shield_db_path=shield_db_path,
        subscriptions_path=subscriptions_path,
        sync_providers=sync_providers,
        brain_dir=brain_dir,
        claude_dir=claude_dir,
        cursor_dir=cursor_dir,
        codex_dir=codex_dir,
        claude_desktop_dir=claude_desktop_dir,
        config_dir=config_dir,
        transport=transport,
        use_cache=use_cache,
    )
    threads = list(threads_override) if threads_override is not None else list(spend.get("threads") or [])
    update_finops_rollups(spend.get("timeseries") or {}, db_path=db_path, now_ts=now_ts)

    baseline_threads = threads
    if (
        threads_override is None
        and str(spend.get("window") or window).strip().lower() != "all"
        and _needs_origin_baseline_freeze(db_path)
    ):
        all_spend = get_universal_spend_report(
            window="all",
            db_path=db_path,
            shield_db_path=shield_db_path,
            subscriptions_path=subscriptions_path,
            sync_providers=False,
            brain_dir=brain_dir,
            claude_dir=claude_dir,
            cursor_dir=cursor_dir,
            codex_dir=codex_dir,
            claude_desktop_dir=claude_desktop_dir,
            config_dir=config_dir,
            transport=transport,
            use_cache=use_cache,
        )
        all_threads = list(all_spend.get("threads") or [])
        if all_threads:
            baseline_threads = all_threads

    origin_baseline = get_or_freeze_origin_baseline(
        db_path=db_path,
        shield_db_path=shield_db_path,
        threads=baseline_threads,
        now_ts=now_ts,
    )

    shield_summary = _safe_shield_summary(shield_db_path, spend["window"])
    immune_sc = _safe_immune_scorecard(spend["window"])
    replay_summary = (
        summarize_trace_replay(trace_replay_override)
        if trace_replay_override is not None
        else _safe_trace_replay_summary(
            spend["window"],
            claude_dir=claude_dir,
            codex_dir=codex_dir,
            brain_dir=brain_dir,
            now_ts=now_ts,
            use_cache=use_cache,
        )
    )

    day0_lift = compute_day0_efficiency_lift(
        origin_baseline,
        threads,
        shield_summary=shield_summary,
        immune_scorecard=immune_sc,
        trace_replay=replay_summary,
    )
    conditioning = compute_conditioning_score(
        threads=threads,
        shield_summary=shield_summary,
        immune_scorecard=immune_sc,
        shield_db_path=shield_db_path,
        reflex_db_path=reflex_db_path,
        now_ts=now_ts,
    )
    missed_pro_savings = compute_missed_pro_savings(
        threads=threads,
        shield_db_path=shield_db_path,
        license_path=license_path,
    )
    checkins = evaluate_and_get_checkins(
        db_path=db_path,
        origin_baseline=origin_baseline,
        day0_lift=day0_lift,
        conditioning=conditioning,
        now_ts=now_ts,
    )

    sr = spend.get("savings_range") or {}
    dm = spend.get("dual_metric") or {}
    shareable_card = {
        "headline_saved_usd": float(sr.get("direct_realistic_usd") or sr.get("floor_usd", 0.0) or 0.0),
        "floor_usd": float(sr.get("floor_usd", 0.0) or 0.0),
        "direct_realistic_usd": float(sr.get("direct_realistic_usd") or sr.get("floor_usd", 0.0) or 0.0),
        "realistic_usd": float(sr.get("realistic_usd", 0.0) or 0.0),
        "direct_ceiling_usd": float(sr.get("direct_ceiling_usd") or sr.get("ceiling_usd", 0.0) or 0.0),
        "ceiling_usd": float(sr.get("ceiling_usd", 0.0) or 0.0),
        "api_equiv_usd": float(dm.get("api_equiv_usd", 0.0) or 0.0),
        "actual_billed_usd": float(dm.get("actual_billed_usd", 0.0) or 0.0),
        "quota_runway_mult": float(dm.get("quota_runway_mult", 1.0) or 1.0),
        "conditioning_score": int(conditioning["score"]),
        "conditioning_zone": str(conditioning["zone"]),
        "streak_days": int(conditioning["clean_context_streak_days"]),
        "streak_threads": int(conditioning["clean_context_streak_threads"]),
        "day0_lift_pct": float(day0_lift["headline_lift_pct"]),
        "window": str(spend["window"]),
        "generated_at": str(spend["generated_at"]),
    }

    return {
        "window": spend["window"],
        "generated_at": spend["generated_at"],
        "spend": spend,
        "origin_baseline": origin_baseline,
        "day0_lift": day0_lift,
        "trace_replay": replay_summary,
        "conditioning": conditioning,
        "missed_pro_savings": missed_pro_savings,
        "checkins": checkins,
        "shareable_card": shareable_card,
    }


__all__ = [
    "acknowledge_checkin",
    "compute_conditioning_score",
    "compute_day0_efficiency_lift",
    "compute_missed_pro_savings",
    "ensure_finops_schema",
    "evaluate_and_get_checkins",
    "get_or_freeze_origin_baseline",
    "get_universal_finops_and_conditioning_bundle",
    "summarize_trace_replay",
    "update_finops_rollups",
]
