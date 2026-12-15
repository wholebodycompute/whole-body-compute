"""Schema setup and write operations mixin for `ShieldTelemetryLedger`."""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_str_env
from whole_body_compute.core.sqlite_db import connect_sqlite

from .constants import (
    _DEFAULT_DB_NEGATIVE_UNTIL,
    _LEDGER_LOCK,
    _RECENT_SLICE_MAX_TS_CACHE,
    _SCHEMA_READY_DBS,
    _SHIELD_SCHEMA_MASK,
    _SHIELD_SCHEMA_SHIFT,
    BOT_ALIASES,
    SHIELD_LEDGER_SCHEMA_VERSION,
)
from .detection import (
    _is_ephemeral_temp_target,
    _sanitize_model_name,
    detect_active_model_and_rate,
    detect_bot_name,
)
from .targets import _inspect_session_transcript, _normalize_target_label


class _ShieldLedgerWriteMixin:
    """Schema initialization and write/mutation operations for `ShieldTelemetryLedger`."""

    db_path: Path
    _explicit_db_path: bool
    _initialized: bool

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._explicit_db_path = db_path is not None or bool(wbc_str_env("WBC_SHIELD_DB_PATH"))
        import whole_body_compute.finops.shield as _shield_pkg

        self.db_path = (
            Path(os.path.expanduser(str(db_path)))
            if db_path
            else _shield_pkg.get_default_shield_db_path()
        )
        self._initialized = False

    def _is_default_prod_user_db(self) -> bool:
        """True only when reading the default personal `~/.whole_body_compute/dot_memory.db` (never test `tmp_path`)."""
        if self._explicit_db_path:
            return False
        if wbc_str_env("WBC_DATA_DIR"):
            return False
        db_s = str(self.db_path).replace("\\", "/")
        if db_s == ":memory:" or _is_ephemeral_temp_target(db_s) or "pytest" in db_s.lower():  # noqa: SIM103
            return False
        return True

    def _connect(self) -> sqlite3.Connection:
        target: Path | str = ":memory:" if str(self.db_path) == ":memory:" else self.db_path
        return connect_sqlite(target, busy_timeout_ms=10000, row_factory=sqlite3.Row)

    def ensure_schema(self) -> None:
        db_str = str(self.db_path)
        if db_str != ":memory:":
            try:
                st = os.stat(db_str)
                if _SCHEMA_READY_DBS.get(db_str) == st.st_ino and st.st_size > 0:
                    self._initialized = True
                    return
            except OSError:
                pass
        elif self._initialized:
            return
        with _LEDGER_LOCK:
            conn = self._connect()
            try:
                cur_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0] or 0)
                shield_ver = (cur_ver >> _SHIELD_SCHEMA_SHIFT) & _SHIELD_SCHEMA_MASK
                if shield_ver < SHIELD_LEDGER_SCHEMA_VERSION:
                    conn.isolation_level = None
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        # Re-check after acquiring write lock so concurrent processes never race DDL
                        cur_ver = int(conn.execute("PRAGMA user_version;").fetchone()[0] or 0)
                        shield_ver = (cur_ver >> _SHIELD_SCHEMA_SHIFT) & _SHIELD_SCHEMA_MASK
                        if shield_ver < SHIELD_LEDGER_SCHEMA_VERSION:
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS shield_savings_ledger (
                                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    timestamp REAL NOT NULL,
                                    bot_name TEXT NOT NULL,
                                    session_id TEXT NOT NULL DEFAULT '',
                                    model_name TEXT NOT NULL DEFAULT '',
                                    event_type TEXT NOT NULL,
                                    action_mode TEXT NOT NULL DEFAULT '',
                                    target TEXT NOT NULL,
                                    raw_tokens_est INTEGER NOT NULL DEFAULT 0,
                                    compressed_tokens_est INTEGER NOT NULL DEFAULT 0,
                                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                                    secrets_blocked INTEGER NOT NULL DEFAULT 0,
                                    latency_ms REAL NOT NULL DEFAULT 0.0
                                );
                                """
                            )
                            shield_cols = {
                                row[1]
                                for row in conn.execute("PRAGMA table_info(shield_savings_ledger);").fetchall()
                            }
                            for col_name, col_def in (
                                ("session_id", "session_id TEXT NOT NULL DEFAULT ''"),
                                ("model_name", "model_name TEXT NOT NULL DEFAULT ''"),
                                ("action_mode", "action_mode TEXT NOT NULL DEFAULT ''"),
                            ):
                                if col_name not in shield_cols:
                                    conn.execute(f"ALTER TABLE shield_savings_ledger ADD COLUMN {col_def};")
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_shield_ledger_ts ON shield_savings_ledger(timestamp DESC);"
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_shield_ledger_bot ON shield_savings_ledger(bot_name);"
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS scout_digest_cache (
                                    cache_key TEXT PRIMARY KEY,
                                    findings TEXT NOT NULL,
                                    model_name TEXT NOT NULL,
                                    input_tokens_est INTEGER NOT NULL,
                                    output_tokens INTEGER NOT NULL,
                                    tokens_saved INTEGER NOT NULL,
                                    savings_pct REAL NOT NULL,
                                    is_local INTEGER NOT NULL,
                                    updated_at REAL NOT NULL,
                                    target_path TEXT,
                                    file_mtime_ns INTEGER,
                                    file_size INTEGER,
                                    query_scope TEXT
                                );
                                """
                            )
                            scout_cols = {
                                row[1]
                                for row in conn.execute("PRAGMA table_info(scout_digest_cache);").fetchall()
                            }
                            for col_name, col_def in (
                                ("target_path", "target_path TEXT"),
                                ("file_mtime_ns", "file_mtime_ns INTEGER"),
                                ("file_size", "file_size INTEGER"),
                                ("query_scope", "query_scope TEXT"),
                            ):
                                if col_name not in scout_cols:
                                    conn.execute(f"ALTER TABLE scout_digest_cache ADD COLUMN {col_def};")
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_scout_path_mtime_size "
                                "ON scout_digest_cache(target_path, file_mtime_ns, file_size, query_scope);"
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS proxy_finops_ledger (
                                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    timestamp REAL NOT NULL,
                                    client_slug TEXT NOT NULL DEFAULT 'untagged',
                                    workflow_slug TEXT NOT NULL DEFAULT '',
                                    provider TEXT NOT NULL DEFAULT 'anthropic',
                                    requested_model TEXT NOT NULL DEFAULT '',
                                    routed_model TEXT NOT NULL DEFAULT '',
                                    route_mode TEXT NOT NULL DEFAULT 'passthrough',
                                    cache_breakpoints_injected INTEGER NOT NULL DEFAULT 0,
                                    uncached_input_tokens INTEGER NOT NULL DEFAULT 0,
                                    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                                    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                                    output_tokens INTEGER NOT NULL DEFAULT 0,
                                    baseline_usd REAL NOT NULL DEFAULT 0.0,
                                    actual_usd REAL NOT NULL DEFAULT 0.0,
                                    net_usd_saved REAL NOT NULL DEFAULT 0.0,
                                    missed_usd_community_cap REAL NOT NULL DEFAULT 0.0,
                                    secrets_blocked INTEGER NOT NULL DEFAULT 0,
                                    slop_healed INTEGER NOT NULL DEFAULT 0,
                                    ttfb_ms REAL NOT NULL DEFAULT 0.0,
                                    latency_ms REAL NOT NULL DEFAULT 0.0,
                                    status_code INTEGER NOT NULL DEFAULT 200,
                                    subscription_equiv_usd REAL NOT NULL DEFAULT 0.0
                                );
                                """
                            )
                            proxy_cols = {
                                row[1]
                                for row in conn.execute("PRAGMA table_info(proxy_finops_ledger);").fetchall()
                            }
                            if "subscription_equiv_usd" not in proxy_cols:
                                conn.execute(
                                    "ALTER TABLE proxy_finops_ledger ADD COLUMN subscription_equiv_usd REAL NOT NULL DEFAULT 0.0;"
                                )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_proxy_ledger_ts ON proxy_finops_ledger(timestamp DESC);"
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_proxy_ledger_client ON proxy_finops_ledger(client_slug);"
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS shield_reconcile_cursor (
                                    audit_path TEXT PRIMARY KEY,
                                    st_ino INTEGER NOT NULL,
                                    last_offset INTEGER NOT NULL,
                                    allow_bounded INTEGER NOT NULL DEFAULT 0
                                );
                                """
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS compiled_workflow_runs (
                                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    timestamp REAL NOT NULL,
                                    workflow_name TEXT NOT NULL,
                                    source TEXT NOT NULL DEFAULT 'script',
                                    steps_executed INTEGER NOT NULL DEFAULT 0,
                                    ui_ops INTEGER NOT NULL DEFAULT 0,
                                    elapsed_sec REAL NOT NULL DEFAULT 0.0,
                                    passed INTEGER NOT NULL DEFAULT 1,
                                    baseline_kind TEXT NOT NULL DEFAULT 'est',
                                    est_tokens_avoided INTEGER NOT NULL DEFAULT 0,
                                    est_time_saved_sec REAL NOT NULL DEFAULT 0.0,
                                    est_usd_saved REAL NOT NULL DEFAULT 0.0,
                                    notes TEXT NOT NULL DEFAULT ''
                                );
                                """
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_compiled_wf_ts ON compiled_workflow_runs(timestamp DESC);"
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_compiled_wf_name ON compiled_workflow_runs(workflow_name);"
                            )
                            conn.execute(
                                """
                                CREATE TABLE IF NOT EXISTS shield_flush_lineage (
                                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    timestamp TEXT NOT NULL,
                                    bot_name TEXT NOT NULL DEFAULT 'antigravity',
                                    parent_session_id TEXT NOT NULL,
                                    child_session_id TEXT NOT NULL,
                                    parent_flushed_ctx_tokens INTEGER NOT NULL DEFAULT 0,
                                    repo_path TEXT NOT NULL DEFAULT ''
                                );
                                """
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_flush_lineage_child ON shield_flush_lineage(child_session_id);"
                            )
                            conn.execute(
                                "CREATE INDEX IF NOT EXISTS idx_flush_lineage_parent ON shield_flush_lineage(parent_session_id);"
                            )
                            new_ver = (cur_ver & 0xFFFF) | (
                                SHIELD_LEDGER_SCHEMA_VERSION << _SHIELD_SCHEMA_SHIFT
                            )
                            conn.execute(f"PRAGMA user_version = {new_ver};")
                        conn.execute("COMMIT;")
                    except Exception:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK;")
                        raise
                    finally:
                        conn.isolation_level = ""
                self._initialized = True
                if db_str != ":memory:":
                    try:
                        _SCHEMA_READY_DBS[db_str] = os.stat(db_str).st_ino
                    except OSError:
                        pass
            finally:
                conn.close()

    def record_event(
        self,
        event_type: str,
        target: str,
        raw_tokens_est: int = 0,
        compressed_tokens_est: int = 0,
        tokens_saved: int | None = None,
        secrets_blocked: int = 0,
        latency_ms: float = 0.0,
        bot_name: str | None = None,
        session_id: str | None = None,
        model_name: str | None = None,
        action_mode: str = "",
        payload: dict[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> bool:
        """
        Insert a single shield savings event into SQLite WAL. Never raises exceptions.
        Diverts OS scratch/temp benchmark paths away from production home DB unless explicitly targeted.
        # [direct-edit]
        """
        try:
            if not self._explicit_db_path and _is_ephemeral_temp_target(str(target or "")):
                ephemeral_ledger = type(self)(db_path="/tmp/wbc_ephemeral_shield_ledger.db")
                return ephemeral_ledger.record_event(
                    event_type=event_type,
                    target=target,
                    raw_tokens_est=raw_tokens_est,
                    compressed_tokens_est=compressed_tokens_est,
                    tokens_saved=tokens_saved,
                    secrets_blocked=secrets_blocked,
                    latency_ms=latency_ms,
                    bot_name=bot_name,
                    session_id=session_id,
                    model_name=model_name,
                    action_mode=action_mode,
                    payload=payload,
                    timestamp=timestamp,
                )

            self.ensure_schema()
            raw_tok = max(0, int(raw_tokens_est or 0))
            comp_tok = max(0, int(compressed_tokens_est or 0))
            if tokens_saved is None:
                saved_tok = max(0, raw_tok - comp_tok)
            else:
                saved_tok = max(0, int(tokens_saved))
            sec_cnt = max(0, int(secrets_blocked or 0))
            lat_val = round(max(0.0, float(latency_ms or 0.0)), 3)
            resolved_bot = (
                BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
                if bot_name
                else detect_bot_name(payload)
            )
            import whole_body_compute.finops.shield as _shield_pkg

            resolved_session = (
                session_id or _shield_pkg.detect_active_session_id(payload, bot_name=resolved_bot) or "default-session"
            ).strip()
            cleaned_explicit_model = _sanitize_model_name(model_name or "")
            if cleaned_explicit_model:
                resolved_model = cleaned_explicit_model
            else:
                resolved_model, _ = detect_active_model_and_rate(payload=payload, session_id=resolved_session)
                resolved_model = _sanitize_model_name(resolved_model)
            clean_target = _normalize_target_label(str(target or "unknown"))
            clean_mode = str(action_mode or "").strip()[:40]
            ts = float(timestamp if timestamp is not None else time.time())

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO shield_savings_ledger (
                            timestamp, bot_name, session_id, model_name, event_type, action_mode,
                            target, raw_tokens_est, compressed_tokens_est, tokens_saved,
                            secrets_blocked, latency_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            ts,
                            resolved_bot,
                            resolved_session,
                            resolved_model,
                            str(event_type or "ast_slice_gate"),
                            clean_mode,
                            clean_target,
                            raw_tok,
                            comp_tok,
                            saved_tok,
                            sec_cnt,
                            lat_val,
                        ),
                    )
                    conn.commit()
                    db_key = str(self.db_path)
                    _RECENT_SLICE_MAX_TS_CACHE.pop(db_key, None)
                    _DEFAULT_DB_NEGATIVE_UNTIL.pop(db_key, None)
                finally:
                    conn.close()
            return True
        except Exception:  # noqa: BLE001
            return False

    def record_flush_lineage(
        self,
        parent_session_id: str,
        child_session_id: str,
        parent_flushed_ctx_tokens: int = 0,
        bot_name: str | None = None,
        repo_path: str = "",
        timestamp: float | str | None = None,
    ) -> bool:
        """Persist parent -> child continuation lineage for post-`body flush` delta attribution."""
        try:
            p_sid = str(parent_session_id or "").strip()
            c_sid = str(child_session_id or "").strip()
            if (
                not p_sid
                or not c_sid
                or p_sid == c_sid
                or p_sid in ("default", "local", "global", "default-session", "cli-standalone")
                or c_sid in ("default", "local", "global", "default-session", "cli-standalone")
            ):
                return False

            self.ensure_schema()
            resolved_bot = (
                BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
                if bot_name
                else detect_bot_name(None)
            )
            ctx_tok = max(0, int(parent_flushed_ctx_tokens or 0))
            if ctx_tok <= 0:
                insp = _inspect_session_transcript(p_sid, bot_name=resolved_bot)
                if insp and int(insp.get("latest_ctx_tokens", 0) or 0) > 0:
                    ctx_tok = int(insp["latest_ctx_tokens"])
            if timestamp is None:
                ts_str = datetime.now(timezone.utc).isoformat()
            elif isinstance(timestamp, (int, float)):
                ts_str = datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat()
            else:
                ts_str = str(timestamp).strip() or datetime.now(timezone.utc).isoformat()
            clean_repo = str(repo_path or "").strip()[:300]

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    existing = conn.execute(
                        """
                        SELECT id, parent_flushed_ctx_tokens
                        FROM shield_flush_lineage
                        WHERE parent_session_id = ? AND child_session_id = ?
                        ORDER BY id DESC LIMIT 1;
                        """,
                        (p_sid, c_sid),
                    ).fetchone()
                    if existing is not None:
                        best_tok = max(int(existing["parent_flushed_ctx_tokens"] or 0), ctx_tok)
                        conn.execute(
                            """
                            UPDATE shield_flush_lineage
                            SET timestamp = ?, bot_name = ?, parent_flushed_ctx_tokens = ?, repo_path = ?
                            WHERE id = ?;
                            """,
                            (ts_str, resolved_bot, best_tok, clean_repo, int(existing["id"])),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO shield_flush_lineage (
                                timestamp, bot_name, parent_session_id, child_session_id,
                                parent_flushed_ctx_tokens, repo_path
                            ) VALUES (?, ?, ?, ?, ?, ?);
                            """,
                            (ts_str, resolved_bot, p_sid, c_sid, ctx_tok, clean_repo),
                        )
                    conn.commit()
                finally:
                    conn.close()
            return True
        except Exception:  # noqa: BLE001
            return False

    def record_workflow_run(
        self,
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
        timestamp: float | None = None,
    ) -> bool:
        """Record a deterministic / compiled workflow run in `compiled_workflow_runs` (separate from Shield totals)."""
        try:
            self.ensure_schema()
            clean_name = str(workflow_name or "").strip()
            if not clean_name:
                return False
            clean_source = str(source or "script").strip().lower()[:16] or "script"
            steps = max(0, int(steps_executed or 0))
            ui_cnt = max(0, int(ui_ops or 0))
            elapsed = max(0.0, float(elapsed_sec or 0.0))
            ts = float(timestamp if timestamp is not None else time.time())

            # Conservative counterfactual multi-turn avoidance:
            # - Exact when recorded from a PAL / real agent trajectory baseline
            # - Conservative floor otherwise (15k tok/turn + 1.6k tok/UI snap, 18s/turn)
            # - Failed runs record pass-rate telemetry only (0 claimed savings).
            counterfactual_turns = max(1, steps + (ui_cnt + 1) // 2)
            if not passed:
                baseline_kind = "exact" if (baseline_tokens is not None and int(baseline_tokens) > 0) else "est"
                est_tokens = 0
                est_time_saved = 0.0
                est_usd = 0.0
            else:
                if baseline_tokens is not None and int(baseline_tokens) > 0:
                    baseline_kind = "exact"
                    est_tokens = int(baseline_tokens)
                else:
                    baseline_kind = "est"
                    est_tokens = counterfactual_turns * 15_000 + ui_cnt * 1_600

                if baseline_sec is not None and float(baseline_sec) > 0.0:
                    est_time_saved = max(0.0, float(baseline_sec) - elapsed)
                else:
                    est_time_saved = max(0.0, counterfactual_turns * 18.0 - elapsed)

                rate = max(0.0, float(price_per_m or 3.0))
                est_usd = round((est_tokens / 1_000_000.0) * rate, 4)

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO compiled_workflow_runs (
                            timestamp, workflow_name, source, steps_executed, ui_ops,
                            elapsed_sec, passed, baseline_kind, est_tokens_avoided,
                            est_time_saved_sec, est_usd_saved, notes
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            ts,
                            clean_name[:80],
                            clean_source,
                            steps,
                            ui_cnt,
                            elapsed,
                            1 if passed else 0,
                            baseline_kind,
                            est_tokens,
                            est_time_saved,
                            est_usd,
                            str(notes or "")[:240],
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()
            return True
        except Exception:  # noqa: BLE001
            return False

    def reset(self) -> int:
        """Delete all rows in `shield_savings_ledger` and return the deleted count."""
        try:
            if str(self.db_path) != ":memory:" and not Path(self.db_path).is_file():
                return False
            self.ensure_schema()
            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    cur = conn.execute("DELETE FROM shield_savings_ledger;")
                    try:
                        conn.execute("DELETE FROM shield_reconcile_cursor;")
                    except sqlite3.OperationalError:
                        pass
                    deleted = cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0
                    conn.commit()
                    return deleted
                finally:
                    conn.close()
        except Exception:  # noqa: BLE001
            return 0
