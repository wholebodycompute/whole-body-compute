"""SQLite WAL persistence, migrations, metrics queries, and sleep compaction for SpinalReflexGate."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_path_env

from .models import (
    _MAX_LOCK_RETRIES,
    _TEST_REPO_KEY_RE,
    SQLITE_BUSY_TIMEOUT_MS,
    STATE_GRADUATED,
    STATE_SHADOW,
    STATE_TRIPPED,
    GateMetrics,
    _assert_non_security_gate,
    _facade_attr,
    logger,
    np,
)


class SpinalReflexGateStorageMixin:
    """SQLite WAL schema, transactions, weight caching, and maintenance for `SpinalReflexGate`."""

    def _run_write_tx(self: Any, fn: Any) -> Any:
        """Execute a write transaction under `BEGIN IMMEDIATE` with jittered retry on transient lock contention."""
        with self._lock:
            for attempt in range(_MAX_LOCK_RETRIES):
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                    try:
                        result = fn()
                        self._conn.execute("COMMIT")
                        return result
                    except BaseException:
                        try:
                            self._conn.execute("ROLLBACK")
                        except sqlite3.Error:
                            pass
                        raise
                except sqlite3.OperationalError as exc:
                    if "locked" in str(exc).lower() and attempt + 1 < _MAX_LOCK_RETRIES:
                        time.sleep(0.004 * (2**attempt) + ((os.getpid() % 17) * 0.0003))
                        continue
                    raise

    def _init_db(self: Any) -> None:
        with self._lock:
            for attempt in range(_MAX_LOCK_RETRIES):
                try:
                    cur = self._conn.cursor()
                    cur.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
                    mode_row = cur.execute("PRAGMA journal_mode;").fetchone()
                    current_mode = str(mode_row[0]).lower() if mode_row else ""
                    if current_mode != "wal" and self.db_path != ":memory:":
                        cur.execute("PRAGMA journal_mode = WAL;")
                    cur.execute("PRAGMA synchronous = NORMAL;")
                    tables = {
                        str(r[0])
                        for r in cur.execute(
                            "SELECT name FROM sqlite_master WHERE type = 'table'"
                        ).fetchall()
                    }
                    required_tables = {
                        "reflex_samples",
                        "pending_scouts",
                        "pending_stdout_compactions",
                        "reflex_models",
                    }
                    if required_tables.issubset(tables):
                        stdout_cols = {
                            str(r[1])
                            for r in cur.execute("PRAGMA table_info(pending_stdout_compactions)").fetchall()
                        }
                        scout_cols = {
                            str(r[1])
                            for r in cur.execute("PRAGMA table_info(pending_scouts)").fetchall()
                        }
                        if (
                            "airlock_blob_id" in stdout_cols
                            and "session_id" in stdout_cols
                            and "gate_id" in scout_cols
                            and "session_id" in scout_cols
                            and "bounded_reads" in scout_cols
                        ):
                            return
                        cur.execute("BEGIN IMMEDIATE")
                        try:
                            stdout_cols_now = {
                                str(r[1])
                                for r in cur.execute("PRAGMA table_info(pending_stdout_compactions)").fetchall()
                            }
                            if "airlock_blob_id" not in stdout_cols_now:
                                cur.execute(
                                    "ALTER TABLE pending_stdout_compactions "
                                    "ADD COLUMN airlock_blob_id TEXT NOT NULL DEFAULT ''"
                                )
                            if "session_id" not in stdout_cols_now:
                                cur.execute(
                                    "ALTER TABLE pending_stdout_compactions "
                                    "ADD COLUMN session_id TEXT NOT NULL DEFAULT ''"
                                )
                                cur.execute(
                                    "CREATE INDEX IF NOT EXISTS idx_pending_stdout_session "
                                    "ON pending_stdout_compactions(session_id, command_sig, created_at);"
                                )
                            scout_cols_now = {
                                str(r[1])
                                for r in cur.execute("PRAGMA table_info(pending_scouts)").fetchall()
                            }
                            if "gate_id" not in scout_cols_now:
                                cur.execute(
                                    "ALTER TABLE pending_scouts "
                                    "ADD COLUMN gate_id TEXT NOT NULL DEFAULT 'recon_scout_sufficiency'"
                                )
                                cur.execute(
                                    "CREATE INDEX IF NOT EXISTS idx_pending_scouts_gate_path "
                                    "ON pending_scouts(gate_id, target_path, created_at);"
                                )
                            if "session_id" not in scout_cols_now:
                                cur.execute(
                                    "ALTER TABLE pending_scouts "
                                    "ADD COLUMN session_id TEXT NOT NULL DEFAULT ''"
                                )
                                cur.execute(
                                    "CREATE INDEX IF NOT EXISTS idx_pending_scouts_session "
                                    "ON pending_scouts(session_id, gate_id, target_path, created_at);"
                                )
                            if "bounded_reads" not in scout_cols_now:
                                cur.execute(
                                    "ALTER TABLE pending_scouts "
                                    "ADD COLUMN bounded_reads INTEGER NOT NULL DEFAULT 0"
                                )
                            cur.execute("COMMIT")
                            return
                        except BaseException:
                            try:
                                cur.execute("ROLLBACK")
                            except sqlite3.Error:
                                pass
                            raise

                    cur.execute("BEGIN IMMEDIATE")
                    try:
                        cur.execute("""
                            CREATE TABLE IF NOT EXISTS reflex_samples (
                                sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
                                gate_id TEXT NOT NULL,
                                repo_key TEXT NOT NULL,
                                feature_blob BLOB NOT NULL,
                                label INTEGER NOT NULL,
                                is_audit INTEGER NOT NULL DEFAULT 0,
                                predicted_local INTEGER,
                                created_at REAL NOT NULL
                            );
                        """)
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_reflex_samples_gate_repo "
                            "ON reflex_samples(gate_id, repo_key, sample_id);"
                        )
                        cur.execute("""
                            CREATE TABLE IF NOT EXISTS pending_scouts (
                                pending_id INTEGER PRIMARY KEY AUTOINCREMENT,
                                gate_id TEXT NOT NULL DEFAULT 'recon_scout_sufficiency',
                                session_id TEXT NOT NULL DEFAULT '',
                                target_path TEXT NOT NULL,
                                repo_key TEXT NOT NULL,
                                feature_blob BLOB NOT NULL,
                                predicted_local INTEGER NOT NULL DEFAULT 0,
                                turns_elapsed INTEGER NOT NULL DEFAULT 0,
                                bounded_reads INTEGER NOT NULL DEFAULT 0,
                                created_at REAL NOT NULL
                            );
                        """)
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_pending_scouts_path "
                            "ON pending_scouts(target_path, created_at);"
                        )
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_pending_scouts_gate_path "
                            "ON pending_scouts(gate_id, target_path, created_at);"
                        )
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_pending_scouts_session "
                            "ON pending_scouts(session_id, gate_id, target_path, created_at);"
                        )
                        cur.execute("""
                            CREATE TABLE IF NOT EXISTS pending_stdout_compactions (
                                pending_id INTEGER PRIMARY KEY AUTOINCREMENT,
                                session_id TEXT NOT NULL DEFAULT '',
                                command_sig TEXT NOT NULL,
                                had_verbose INTEGER NOT NULL DEFAULT 0,
                                airlock_blob_id TEXT NOT NULL DEFAULT '',
                                repo_key TEXT NOT NULL,
                                feature_blob BLOB NOT NULL,
                                predicted_local INTEGER NOT NULL DEFAULT 0,
                                turns_elapsed INTEGER NOT NULL DEFAULT 0,
                                bounded_reads INTEGER NOT NULL DEFAULT 0,
                                created_at REAL NOT NULL
                            );
                        """)
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_pending_stdout_cmd "
                            "ON pending_stdout_compactions(command_sig, created_at);"
                        )
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_pending_stdout_session "
                            "ON pending_stdout_compactions(session_id, command_sig, created_at);"
                        )
                        cur.execute("""
                            CREATE TABLE IF NOT EXISTS reflex_models (
                                gate_id TEXT NOT NULL,
                                repo_key TEXT NOT NULL,
                                state TEXT NOT NULL,
                                weights_blob BLOB NOT NULL,
                                bias REAL NOT NULL,
                                sample_count INTEGER NOT NULL DEFAULT 0,
                                cv_accuracy REAL NOT NULL DEFAULT 0.0,
                                false_local_rate REAL NOT NULL DEFAULT 1.0,
                                consecutive_misses INTEGER NOT NULL DEFAULT 0,
                                updated_at REAL NOT NULL,
                                PRIMARY KEY (gate_id, repo_key)
                            );
                        """)
                        cur.execute("COMMIT")
                        return
                    except BaseException:
                        try:
                            cur.execute("ROLLBACK")
                        except sqlite3.Error:
                            pass
                        raise
                except sqlite3.OperationalError as exc:
                    if "locked" in str(exc).lower() and attempt + 1 < _MAX_LOCK_RETRIES:
                        time.sleep(0.005 * (2**attempt) + ((os.getpid() % 17) * 0.0004))
                        continue
                    raise

    def _load_model_state(self: Any, gate_id: str, repo_key: str) -> tuple[np.ndarray, float, str] | None:
        cached = self._weights_cache.get((gate_id, repo_key))
        if cached is not None:
            w_c, b_c, state_c, cached_upd, cached_cnt = cached
            if self.db_path == ":memory:":
                return (w_c, b_c, state_c)
            cur = self._conn.cursor()
            cur.execute(
                "SELECT state, updated_at, sample_count FROM reflex_models WHERE gate_id = ? AND repo_key = ?",
                (gate_id, repo_key),
            )
            meta = cur.fetchone()
            if meta is None:
                self._weights_cache.pop((gate_id, repo_key), None)
                return None
            if (
                float(meta["updated_at"]) == cached_upd
                and str(meta["state"]) == state_c
                and int(meta["sample_count"]) == cached_cnt
            ):
                return (w_c, b_c, state_c)

        cur = self._conn.cursor()
        cur.execute(
            "SELECT state, weights_blob, bias, updated_at, sample_count FROM reflex_models WHERE gate_id = ? AND repo_key = ?",
            (gate_id, repo_key),
        )
        row = cur.fetchone()
        if row is None:
            return None
        w = np.frombuffer(row["weights_blob"], dtype=np.float32).copy()
        b_val = float(row["bias"])
        st_val = str(row["state"])
        upd_val = float(row["updated_at"])
        cnt_val = int(row["sample_count"])
        self._weights_cache[(gate_id, repo_key)] = (w, b_val, st_val, upd_val, cnt_val)
        return (w, b_val, st_val)

    def _insert_sample_and_update_guard_in_tx(
        self: Any,
        cur: sqlite3.Cursor,
        g_id: str,
        r_key: str,
        feat_bytes: bytes,
        label_int: int,
        pred_int: int | None,
        predicted_local: bool | None,
        actual_local_ok: bool,
        is_audit: bool,
        now: float,
    ) -> bool:
        cur.execute(
            """
            INSERT INTO reflex_samples (
                gate_id, repo_key, feature_blob, label, is_audit, predicted_local, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (g_id, r_key, feat_bytes, label_int, 1 if is_audit else 0, pred_int, now),
        )

        tripped_now = False
        if predicted_local is True:
            cur.execute(
                "SELECT state, consecutive_misses FROM reflex_models WHERE gate_id = ? AND repo_key = ?",
                (g_id, r_key),
            )
            row = cur.fetchone()
            if row is not None and str(row["state"]) == STATE_GRADUATED:
                misses = int(row["consecutive_misses"])
                if not actual_local_ok:
                    misses += 1
                else:
                    misses = 0
                new_state = STATE_TRIPPED if misses >= self.strike_limit else str(row["state"])
                tripped_now = new_state == STATE_TRIPPED and str(row["state"]) != STATE_TRIPPED
                cur.execute(
                    "UPDATE reflex_models SET consecutive_misses = ?, state = ?, updated_at = ? "
                    "WHERE gate_id = ? AND repo_key = ?",
                    (misses, new_state, now, g_id, r_key),
                )
                if tripped_now:
                    self._weights_cache.pop((g_id, r_key), None)
                    logger.warning(
                        "SpinalReflexGate tripped on %s (%s) after %d misses", g_id, r_key, misses
                    )

        if not tripped_now and pred_int is not None:
            rolling_now = self._rolling_audit_accuracy_locked(g_id, r_key)
            if rolling_now < self.rolling_audit_min_acc:
                cur.execute(
                    "UPDATE reflex_models SET state = ?, updated_at = ? "
                    "WHERE gate_id = ? AND repo_key = ? AND state = ?",
                    (STATE_SHADOW, now, g_id, r_key, STATE_GRADUATED),
                )
                if cur.rowcount > 0:
                    self._weights_cache.pop((g_id, r_key), None)
        return tripped_now

    def _fetch_retrain_snapshot_locked(
        self: Any,
        cur: sqlite3.Cursor,
        gate_id: str,
        repo_key: str,
    ) -> tuple[list[sqlite3.Row], list[sqlite3.Row], sqlite3.Row | None, float]:
        cur.execute(
            "SELECT feature_blob, label FROM reflex_samples WHERE gate_id = ? ORDER BY sample_id DESC LIMIT 1000",
            (gate_id,),
        )
        all_rows = cur.fetchall()
        if repo_key == "__global__":
            repo_rows = all_rows
        else:
            cur.execute(
                "SELECT feature_blob, label FROM reflex_samples "
                "WHERE gate_id = ? AND repo_key = ? ORDER BY sample_id DESC LIMIT 1000",
                (gate_id, repo_key),
            )
            repo_rows = cur.fetchall()
        cur.execute(
            "SELECT state, consecutive_misses FROM reflex_models WHERE gate_id = ? AND repo_key = ?",
            (gate_id, repo_key),
        )
        existing = cur.fetchone()
        rolling_acc = self._rolling_audit_accuracy_locked(gate_id, repo_key)
        return all_rows, repo_rows, existing, rolling_acc

    def _persist_computed_model_locked(
        self: Any,
        gate_id: str,
        repo_key: str,
        w: np.ndarray,
        b_val: float,
        n_samples: int,
        cv_acc: float,
        false_local_rate: float,
        new_state: str,
        consecutive_misses: int,
    ) -> None:
        w_bytes = w.tobytes()

        def _persist() -> tuple[str, float]:
            now = time.time()
            cur = self._conn.cursor()
            cur.execute(
                "SELECT state, consecutive_misses FROM reflex_models WHERE gate_id = ? AND repo_key = ?",
                (gate_id, repo_key),
            )
            latest = cur.fetchone()
            if latest is not None and str(latest["state"]) == STATE_TRIPPED:
                return STATE_TRIPPED, float(now)
            latest_misses = int(latest["consecutive_misses"]) if latest is not None else consecutive_misses
            final_state = STATE_TRIPPED if latest_misses >= self.strike_limit else new_state
            if final_state == STATE_GRADUATED:
                # Re-verify live rolling audit accuracy inside BEGIN IMMEDIATE so a stale
                # background retrain can never resurrect GRADUATED over a concurrent demotion.
                live_rolling = self._rolling_audit_accuracy_locked(gate_id, repo_key)
                high_sample_floor = max(self.high_sample_min_samples, self.min_samples * 4)
                min_live_rolling = (
                    max(0.90, self.rolling_audit_min_acc - 0.05)
                    if n_samples >= high_sample_floor
                    else self.rolling_audit_min_acc
                )
                if live_rolling < min_live_rolling:
                    final_state = STATE_SHADOW
            cur.execute(
                """
                INSERT INTO reflex_models (
                    gate_id, repo_key, state, weights_blob, bias,
                    sample_count, cv_accuracy, false_local_rate, consecutive_misses, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(gate_id, repo_key) DO UPDATE SET
                    state = CASE WHEN reflex_models.state = 'TRIPPED' THEN 'TRIPPED' ELSE excluded.state END,
                    weights_blob = excluded.weights_blob,
                    bias = excluded.bias,
                    sample_count = excluded.sample_count,
                    cv_accuracy = excluded.cv_accuracy,
                    false_local_rate = excluded.false_local_rate,
                    updated_at = excluded.updated_at
                """,
                (
                    gate_id,
                    repo_key,
                    final_state,
                    w_bytes,
                    b_val,
                    n_samples,
                    float(cv_acc),
                    float(false_local_rate),
                    latest_misses,
                    now,
                ),
            )
            return final_state, now

        persisted_state, persisted_ts = self._run_write_tx(_persist)
        if persisted_state == STATE_TRIPPED:
            self._weights_cache.pop((gate_id, repo_key), None)
        else:
            self._weights_cache[(gate_id, repo_key)] = (w, b_val, persisted_state, persisted_ts, n_samples)

    def _rolling_audit_accuracy_locked(self: Any, gate_id: str, repo_key: str, window: int = 50) -> float:
        cur = self._conn.cursor()
        # Take the most recent `window` total samples (including SHADOW rows where
        # `predicted_local IS NULL`) so stale pre-demotion predictions naturally age out
        # once a demoted gate collects fresh training examples.
        if repo_key == "__global__":
            cur.execute(
                """
                SELECT label, predicted_local FROM reflex_samples
                WHERE gate_id = ?
                ORDER BY sample_id DESC LIMIT ?
                """,
                (gate_id, window),
            )
        else:
            cur.execute(
                """
                SELECT label, predicted_local FROM reflex_samples
                WHERE gate_id = ? AND repo_key = ?
                ORDER BY sample_id DESC LIMIT ?
                """,
                (gate_id, repo_key, window),
            )
        rows = [r for r in cur.fetchall() if r["predicted_local"] is not None]
        if len(rows) < 10:
            return 1.0
        matches = sum(1 for r in rows if int(r["label"]) == int(r["predicted_local"]))
        return matches / float(len(rows))

    def _sync_pending_scout_sentinel(self: Any, pending_basenames: list[str] | None) -> None:
        """Sync `$WBC_RUN_DIR/pending_reflex_scout` with active pending filenames for POSIX sh fast-path."""
        if self.read_only or self.db_path == ":memory:":
            return
        try:
            path_cls = _facade_attr("Path", Path)
            db_parent = path_cls(self.db_path).parent
            run_dir = wbc_path_env("WBC_RUN_DIR", expanduser=False) or (db_parent / "run")
            sentinel = run_dir / "pending_reflex_scout"
            if pending_basenames:
                run_dir.mkdir(parents=True, exist_ok=True)
                sentinel.write_text("|" + "|".join(dict.fromkeys(pending_basenames)) + "|\n", encoding="utf-8")
            else:
                sentinel.unlink(missing_ok=True)
        except OSError:
            pass

    def get_metrics(self: Any, gate_id: str, repo_key: str = "__global__") -> GateMetrics:
        g_id = _assert_non_security_gate(gate_id)
        r_key = (repo_key or "__global__").strip() or "__global__"
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM reflex_models WHERE gate_id = ? AND repo_key = ?",
                (g_id, r_key),
            )
            row = cur.fetchone()
            rolling_acc = self._rolling_audit_accuracy_locked(g_id, r_key)
            if row is None:
                cur.execute(
                    "SELECT COUNT(*) AS cnt FROM reflex_samples WHERE gate_id = ? AND repo_key = ?",
                    (g_id, r_key),
                )
                cnt = int(cur.fetchone()["cnt"])
                return GateMetrics(
                    gate_id=g_id,
                    repo_key=r_key,
                    state=STATE_SHADOW,
                    sample_count=cnt,
                    cv_accuracy=0.0,
                    false_local_rate=1.0,
                    consecutive_misses=0,
                    rolling_audit_accuracy=rolling_acc,
                )
            return GateMetrics(
                gate_id=g_id,
                repo_key=r_key,
                state=str(row["state"]),
                sample_count=int(row["sample_count"]),
                cv_accuracy=float(row["cv_accuracy"]),
                false_local_rate=float(row["false_local_rate"]),
                consecutive_misses=int(row["consecutive_misses"]),
                rolling_audit_accuracy=rolling_acc,
            )

    def list_all_metrics(self: Any) -> list[GateMetrics]:
        """Return metrics for all tracked (gate_id, repo_key) pairs."""
        with self._lock:
            try:
                cur = self._conn.cursor()
                cur.execute(
                    """
                    SELECT DISTINCT gate_id, repo_key FROM reflex_models
                    UNION
                    SELECT DISTINCT gate_id, repo_key FROM reflex_samples
                    ORDER BY gate_id, repo_key
                    """
                )
                pairs = [(str(r["gate_id"]), str(r["repo_key"])) for r in cur.fetchall()]
            except sqlite3.OperationalError:
                return []
        return [self.get_metrics(g, r) for g, r in pairs]

    def count_pending_scouts(self: Any) -> int:
        with self._lock:
            try:
                cur = self._conn.cursor()
                cur.execute("SELECT COUNT(*) AS cnt FROM pending_scouts")
                return int(cur.fetchone()["cnt"])
            except sqlite3.OperationalError:
                return 0

    def count_pending_stdout_compactions(self: Any) -> int:
        with self._lock:
            try:
                cur = self._conn.cursor()
                cur.execute("SELECT COUNT(*) AS cnt FROM pending_stdout_compactions")
                return int(cur.fetchone()["cnt"])
            except sqlite3.OperationalError:
                return 0

    def prune_test_repo_keys(self: Any) -> int:
        """Remove pytest/temp `repo_key` entries from reflex tables and return deleted row count."""
        if self.read_only:
            return 0

        def _prune_tx() -> int:
            cur = self._conn.cursor()
            tables = (
                "reflex_models",
                "reflex_samples",
                "pending_scouts",
                "pending_stdout_compactions",
            )
            deleted = 0
            for tbl in tables:
                try:
                    rows = cur.execute(f"SELECT DISTINCT repo_key FROM {tbl}").fetchall()
                except sqlite3.OperationalError:
                    continue
                bad_keys = [
                    str(r["repo_key"])
                    for r in rows
                    if _TEST_REPO_KEY_RE.match(str(r["repo_key"]))
                ]
                if not bad_keys:
                    continue
                cur.execute(
                    f"DELETE FROM {tbl} WHERE repo_key IN ({','.join('?' * len(bad_keys))})",
                    bad_keys,
                )
                deleted += max(0, cur.rowcount)
            return deleted

        removed = self._run_write_tx(_prune_tx)
        if removed > 0:
            with self._lock:
                self._weights_cache.clear()
        return removed

    def consolidate_on_sleep(
        self: Any,
        max_samples_per_gate: int = 2000,
        max_pending_age_seconds: float = 120.0,
    ) -> dict[str, int]:
        """
        Nocturnal REM Sleep maintenance for SpinalReflexGate:
        1. Prunes stale pytest/temp repo_key rows.
        2. Expires orphaned `pending_scouts` and `pending_stdout_compactions` older than `max_pending_age_seconds`.
        3. Compacts `reflex_samples` per `(gate_id, repo_key)` to `max_samples_per_gate`.
        4. Refreshes `__global__` baseline models across all active gates.
        """
        if self.read_only:
            return {"pruned_test_rows": 0, "expired_pending": 0, "compacted_samples": 0, "refreshed_gates": 0}

        pruned_test_rows = self.prune_test_repo_keys()
        now = time.time()
        cap = max(self.min_samples, int(max_samples_per_gate))

        def _sleep_tx() -> tuple[int, int, list[str]]:
            cur = self._conn.cursor()
            expired_pending = 0
            for ptbl in ("pending_scouts", "pending_stdout_compactions"):
                try:
                    cur.execute(
                        f"DELETE FROM {ptbl} WHERE (? - created_at) > ?",
                        (now, max_pending_age_seconds),
                    )
                    expired_pending += max(0, cur.rowcount)
                except sqlite3.OperationalError:
                    pass

            compacted = 0
            pairs = cur.execute(
                "SELECT DISTINCT gate_id, repo_key FROM reflex_samples"
            ).fetchall()
            gate_ids: set[str] = set()
            for r in pairs:
                gid = str(r["gate_id"])
                rkey = str(r["repo_key"])
                gate_ids.add(gid)
                cur.execute(
                    """
                    DELETE FROM reflex_samples
                    WHERE gate_id = ? AND repo_key = ? AND sample_id NOT IN (
                        SELECT sample_id FROM reflex_samples
                        WHERE gate_id = ? AND repo_key = ?
                        ORDER BY sample_id DESC LIMIT ?
                    )
                    """,
                    (gid, rkey, gid, rkey, cap),
                )
                compacted += max(0, cur.rowcount)
            return expired_pending, compacted, sorted(gate_ids)

        expired_pending, compacted_samples, gate_ids = self._run_write_tx(_sleep_tx)
        refreshed_gates = 0
        with self._lock:
            for gid in gate_ids:
                self._retrain_locked(gid, "__global__")
                refreshed_gates += 1

        return {
            "pruned_test_rows": pruned_test_rows,
            "expired_pending": expired_pending,
            "compacted_samples": compacted_samples,
            "refreshed_gates": refreshed_gates,
        }
