"""Workflow summary, AST re-read detection, and fast-path slice reconciliation mixin."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env, wbc_path_env

from .constants import (
    _DEFAULT_DB_NEGATIVE_UNTIL,
    _LEDGER_LOCK,
    _RECENT_SLICE_MAX_TS_CACHE,
    BOT_ALIASES,
)
from .detection import (
    _is_ephemeral_temp_target,
    detect_active_model_and_rate,
    detect_bot_name,
    get_harness_file_token_ceiling,
)
from .targets import (
    _format_duration_compact,
    _normalize_target_label,
    _resolve_window_since_ts,
)

# Maps db_str -> (db_mtime_ns, wal_mtime_ns, cutoff_ts, frozenset[session_id]) for fast negative skip.
_RECENT_SLICE_SESSIONS_CACHE: dict[str, tuple[int, int, float, frozenset[str]]] = {}


class _ShieldLedgerReconcileMixin:
    """Workflow summaries, AST re-read detection, and fast-path audit slice reconciliation."""

    db_path: Path

    def get_workflow_summary(self, *, window: str | None = None) -> dict[str, Any]:
        """Aggregate deterministic workflow runs from `compiled_workflow_runs` (separate from Shield totals)."""
        win_label, since_ts = _resolve_window_since_ts(window)
        empty = {
            "window": win_label,
            "total_runs": 0,
            "passed_runs": 0,
            "total_tokens_avoided": 0,
            "total_time_saved_sec": 0.0,
            "total_time_saved_display": "0.0s",
            "total_usd_saved": 0.0,
            "workflows": [],
        }
        try:
            self.ensure_schema()
            conn = self._connect()
            try:
                if since_ts is not None:
                    rows = conn.execute(
                        """
                        SELECT
                            workflow_name,
                            source,
                            COUNT(*) AS runs,
                            SUM(CASE WHEN passed = 1 THEN 1 ELSE 0 END) AS passed_runs,
                            AVG(elapsed_sec) AS avg_elapsed_sec,
                            MIN(baseline_kind) AS baseline_kind,
                            SUM(CASE WHEN passed = 1 THEN est_tokens_avoided ELSE 0 END) AS total_tok,
                            SUM(CASE WHEN passed = 1 THEN est_time_saved_sec ELSE 0.0 END) AS total_time_sec,
                            SUM(CASE WHEN passed = 1 THEN est_usd_saved ELSE 0.0 END) AS total_usd
                        FROM compiled_workflow_runs
                        WHERE timestamp >= ?
                        GROUP BY workflow_name, source
                        ORDER BY total_tok DESC, runs DESC;
                        """,
                        (since_ts,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT
                            workflow_name,
                            source,
                            COUNT(*) AS runs,
                            SUM(CASE WHEN passed = 1 THEN 1 ELSE 0 END) AS passed_runs,
                            AVG(elapsed_sec) AS avg_elapsed_sec,
                            MIN(baseline_kind) AS baseline_kind,
                            SUM(CASE WHEN passed = 1 THEN est_tokens_avoided ELSE 0 END) AS total_tok,
                            SUM(CASE WHEN passed = 1 THEN est_time_saved_sec ELSE 0.0 END) AS total_time_sec,
                            SUM(CASE WHEN passed = 1 THEN est_usd_saved ELSE 0.0 END) AS total_usd
                        FROM compiled_workflow_runs
                        GROUP BY workflow_name, source
                        ORDER BY total_tok DESC, runs DESC;
                        """
                    ).fetchall()
            finally:
                conn.close()
        except Exception:  # noqa: BLE001
            return empty

        if not rows:
            return empty

        workflows: list[dict[str, Any]] = []
        total_runs = 0
        passed_runs = 0
        total_tok = 0
        total_time = 0.0
        total_usd = 0.0
        for row in rows:
            runs = int(row["runs"] or 0)
            p_runs = int(row["passed_runs"] or 0)
            avg_el = float(row["avg_elapsed_sec"] or 0.0)
            tok = int(row["total_tok"] or 0)
            t_sec = float(row["total_time_sec"] or 0.0)
            usd = float(row["total_usd"] or 0.0)
            total_runs += runs
            passed_runs += p_runs
            total_tok += tok
            total_time += t_sec
            total_usd += usd
            workflows.append(
                {
                    "workflow_name": str(row["workflow_name"] or "unknown"),
                    "source": str(row["source"] or "script"),
                    "runs": runs,
                    "passed_runs": p_runs,
                    "avg_elapsed_sec": round(avg_el, 2),
                    "avg_elapsed_display": _format_duration_compact(avg_el),
                    "baseline_kind": str(row["baseline_kind"] or "est"),
                    "est_tokens_avoided": tok,
                    "est_time_saved_sec": round(t_sec, 2),
                    "est_time_saved_display": _format_duration_compact(t_sec),
                    "est_usd_saved": round(usd, 2),
                }
            )
        return {
            "window": win_label,
            "total_runs": total_runs,
            "passed_runs": passed_runs,
            "total_tokens_avoided": total_tok,
            "total_time_saved_sec": round(total_time, 2),
            "total_time_saved_display": _format_duration_compact(total_time),
            "total_usd_saved": round(total_usd, 2),
            "workflows": workflows,
        }

    def record_ast_reread_if_recent(
        self,
        target: str,
        *,
        bot_name: str | None = None,
        session_id: str | None = None,
        payload: dict[str, Any] | None = None,
        raw_tokens_est: int = 0,
        window_sec: float = 60.0,
        timestamp: float | None = None,
    ) -> bool:
        """
        Log an `ast_slice_miss` event if the same `(session_id, target)` was recently
        sliced by `ast_slice_gate` within `window_sec` and has not already logged a miss
        for that slice.
        """
        try:
            db_str = str(self.db_path)
            ts = float(timestamp if timestamp is not None else time.time())
            cutoff = ts - max(1.0, float(window_sec))
            now_mono = time.monotonic()
            if db_str != ":memory:" and timestamp is None:
                neg_entry = _DEFAULT_DB_NEGATIVE_UNTIL.get(db_str)
                if neg_entry is not None and now_mono < neg_entry[0] and neg_entry[1] < cutoff:
                    return False
            db_mtime_ns = 0
            wal_mtime_ns = 0
            if db_str != ":memory:":
                try:
                    db_mtime_ns = os.stat(db_str).st_mtime_ns
                except OSError:
                    if timestamp is None:
                        _DEFAULT_DB_NEGATIVE_UNTIL[db_str] = (now_mono + 0.5, -1.0)
                    return False
                try:
                    wal_mtime_ns = os.stat(f"{db_str}-wal").st_mtime_ns
                except OSError:
                    wal_mtime_ns = 0
                cached_max = _RECENT_SLICE_MAX_TS_CACHE.get(db_str)
                if (
                    cached_max is not None
                    and cached_max[0] == db_mtime_ns
                    and cached_max[1] == wal_mtime_ns
                    and cached_max[2] < cutoff
                ):
                    if timestamp is None:
                        _DEFAULT_DB_NEGATIVE_UNTIL[db_str] = (now_mono + 0.5, cached_max[2])
                    return False
                _fast_sess = (
                    session_id
                    or (
                        payload.get("conversationId")
                        or payload.get("conversation_id")
                        or payload.get("session_id")
                        if isinstance(payload, dict)
                        else None
                    )
                )
                if _fast_sess:
                    cached_sess = _RECENT_SLICE_SESSIONS_CACHE.get(db_str)
                    if (
                        cached_sess is not None
                        and cached_sess[0] == db_mtime_ns
                        and cached_sess[1] == wal_mtime_ns
                        and cached_sess[2] <= cutoff
                        and str(_fast_sess).strip() not in cached_sess[3]
                    ):
                        return False

            self.ensure_schema()
            resolved_bot = (
                BOT_ALIASES.get(bot_name.strip().lower(), bot_name.strip().lower())
                if bot_name
                else detect_bot_name(payload)
            )
            import whole_body_compute.finops.shield as _shield_pkg

            resolved_session = (
                session_id or _shield_pkg.detect_active_session_id(payload, bot_name=resolved_bot) or "default-session"
            ).strip()
            clean_target = _normalize_target_label(str(target or ""))
            if not clean_target or clean_target == "unknown":
                return False

            with _LEDGER_LOCK:
                conn = self._connect()
                try:
                    if db_str != ":memory:":
                        g_row = conn.execute(
                            "SELECT MAX(timestamp) FROM shield_savings_ledger WHERE event_type = 'ast_slice_gate';"
                        ).fetchone()
                        g_max = float(g_row[0]) if g_row and g_row[0] is not None else -1.0
                        _RECENT_SLICE_MAX_TS_CACHE[db_str] = (db_mtime_ns, wal_mtime_ns, g_max)
                        if g_max < cutoff:
                            _RECENT_SLICE_SESSIONS_CACHE[db_str] = (db_mtime_ns, wal_mtime_ns, cutoff, frozenset())
                            return False
                        sess_rows = conn.execute(
                            "SELECT DISTINCT session_id FROM shield_savings_ledger "
                            "WHERE event_type = 'ast_slice_gate' AND timestamp >= ?;",
                            (cutoff,),
                        ).fetchall()
                        recent_sessions = frozenset(str(r[0]) for r in sess_rows if r and r[0])
                        _RECENT_SLICE_SESSIONS_CACHE[db_str] = (db_mtime_ns, wal_mtime_ns, cutoff, recent_sessions)
                        if resolved_session not in recent_sessions:
                            return False
                    base_only = Path(clean_target).name if "/" in clean_target else clean_target
                    base_like = base_only.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    last_slice = conn.execute(
                        """
                        SELECT MAX(timestamp) FROM shield_savings_ledger
                        WHERE event_type = 'ast_slice_gate'
                          AND action_mode NOT IN ('fast_bounded_slice', 'shell_heal', 'gate_allow', 'hard_deny', 'scroll_ast_digest')
                          AND session_id = ?
                          AND (target = ? OR target = ? OR target LIKE ? ESCAPE '\\')
                          AND timestamp >= ?
                          AND timestamp <= ?;
                        """,
                        (resolved_session, clean_target, base_only, f"%/{base_like}", cutoff, ts),
                    ).fetchone()
                    last_slice_ts = float(last_slice[0]) if last_slice and last_slice[0] is not None else None
                    if last_slice_ts is None or (ts - last_slice_ts) < 1.0:
                        return False

                    already_missed = conn.execute(
                        """
                        SELECT 1 FROM shield_savings_ledger
                        WHERE event_type = 'ast_slice_miss'
                          AND session_id = ?
                          AND (target = ? OR target = ? OR target LIKE ? ESCAPE '\\')
                          AND timestamp >= ?
                        LIMIT 1;
                        """,
                        (resolved_session, clean_target, base_only, f"%/{base_like}", last_slice_ts),
                    ).fetchone()
                    if already_missed is not None:
                        return False

                    resolved_model, _ = detect_active_model_and_rate(payload=payload, session_id=resolved_session)
                    conn.execute(
                        """
                        INSERT INTO shield_savings_ledger (
                            timestamp, bot_name, session_id, model_name, event_type, action_mode,
                            target, raw_tokens_est, compressed_tokens_est, tokens_saved,
                            secrets_blocked, latency_ms
                        ) VALUES (?, ?, ?, ?, 'ast_slice_miss', 'reread_after_slice', ?, ?, 0, 0, 0, 0.0);
                        """,
                        (
                            ts,
                            resolved_bot,
                            resolved_session,
                            resolved_model,
                            clean_target,
                            max(0, int(raw_tokens_est or 0)),
                        ),
                    )
                    conn.commit()
                    return True
                finally:
                    conn.close()
        except Exception:  # noqa: BLE001
            return False

    def _resolve_fast_path_audit_log(self) -> Path | None:
        """Resolve `immune_audit.jsonl` path for reconciling POSIX `sh` fast-path and bounded slice events."""
        env_p = wbc_path_env("WBC_IMMUNE_AUDIT_PATH")
        if env_p is not None:
            return env_p
        if (
            os.environ.get("PYTEST_CURRENT_TEST")
            or wbc_bool_env("WBC_STRICT_TEST_HOOK")
            or wbc_bool_env("WBC_BENCHMARK_MODE")
            or wbc_bool_env("WBC_ARENA_MODE")
        ):
            return None
        if self._explicit_db_path:
            # Only auto-reconcile sibling audit logs when explicitly placed in the same dir or via env var
            sibling = self.db_path.parent / "immune_audit.jsonl"
            return sibling if sibling.is_file() else None
        env_data = wbc_path_env("WBC_DATA_DIR")
        if env_data is not None:
            return env_data / "immune_audit.jsonl"
        home = Path.home()
        for cand_dir in (self.db_path.parent, home / ".whole_body_compute", home / ".voicefi"):
            cand = cand_dir / "immune_audit.jsonl"
            if cand.is_file():
                return cand
        return None

    def _parse_fast_path_auto_slice_lines(
        self,
        raw_lines: list[str],
        allow_bounded_slice: bool,
    ) -> list[tuple[float, str, str, str, str, str, int, int, int, float]]:
        candidates: list[tuple[float, str, str, str, str, str, int, int, int, float]] = []
        for line in raw_lines:
            if '"fast_path":true' not in line and '"fast_path": true' not in line:
                continue
            has_auto_slice = '"read_auto_sliced":true' in line or '"read_auto_sliced": true' in line
            has_bounded_slice = allow_bounded_slice and (
                '"bounded_slice_read":true' in line or '"bounded_slice_read": true' in line
            )
            if not (has_auto_slice or has_bounded_slice):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                ev = None
            if not isinstance(ev, dict):
                continue
            if not ev.get("fast_path"):
                continue
            is_auto = bool(ev.get("read_auto_sliced"))
            is_bounded = allow_bounded_slice and bool(ev.get("bounded_slice_read"))
            if not (is_auto or is_bounded):
                continue
            saved_tok = max(0, int(ev.get("direct_tokens_saved") or 0))
            if saved_tok <= 0:
                continue
            ts_val = float(ev.get("timestamp") or 0.0)
            tool_nm = str(ev.get("tool") or "read_file")
            bot_nm = "claude-code" if tool_nm == "Read" else "antigravity"
            model_nm = "Claude Sonnet" if bot_nm == "claude-code" else "Gemini 4 Carbon"
            raw_tgt = str(ev.get("target") or "unknown")
            if (not self._explicit_db_path or not os.environ.get("PYTEST_CURRENT_TEST")) and _is_ephemeral_temp_target(raw_tgt):
                continue
            norm_tgt = _normalize_target_label(raw_tgt)
            comp_tok = 1_600  # 160-line sliced window + AST symbol outline
            ceil_tok = get_harness_file_token_ceiling(bot_name=bot_nm)
            raw_tok = min(ceil_tok, saved_tok + comp_tok)
            saved_tok = max(0, raw_tok - comp_tok)
            if saved_tok <= 0:
                continue
            lat_ms = round(max(0.0, float(ev.get("latency_ms") or 4.2)), 3)
            sess_id = str(ev.get("conversation_id") or "").strip()
            if not sess_id or sess_id == "global":
                sess_id = "default-session"
            act_mode = "sh_auto_slice" if is_auto else "fast_bounded_slice"
            candidates.append((ts_val, bot_nm, sess_id, model_nm, act_mode, norm_tgt, raw_tok, comp_tok, saved_tok, lat_ms))
        return candidates

    def _reconcile_fast_path_auto_slices(self) -> int:
        """
        Sync POSIX `sh` fast-path `read_auto_sliced` and `bounded_slice_read` records from
        `immune_audit.jsonl` into `shield_savings_ledger` (idempotent, O(1) incremental cursor).
        """
        audit_file = self._resolve_fast_path_audit_log()
        if audit_file is None:
            return 0
        try:
            audit_resolved = audit_file.resolve()
            st = audit_resolved.stat()
        except OSError:
            return 0
        if not os.path.isfile(audit_resolved):
            return 0

        allow_bounded_slice = wbc_bool_env("WBC_RECONCILE_BOUNDED_SLICES")
        allow_bounded_int = 1 if allow_bounded_slice else 0
        audit_key = str(audit_resolved)

        self.ensure_schema()
        start_offset = 0
        archive_drain_lines: list[str] = []
        with _LEDGER_LOCK:
            conn = self._connect()
            try:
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
                cur_row = conn.execute(
                    "SELECT st_ino, last_offset, allow_bounded FROM shield_reconcile_cursor WHERE audit_path = ?;",
                    (audit_key,),
                ).fetchone()
            finally:
                conn.close()

        if cur_row is not None:
            row_ino = int(cur_row[0])
            last_offset = int(cur_row[1])
            row_allow_bounded = int(cur_row[2])
            if row_ino == st.st_ino and st.st_size == last_offset and row_allow_bounded == allow_bounded_int:
                return 0
            if row_ino == st.st_ino and st.st_size > last_offset and row_allow_bounded == allow_bounded_int:
                start_offset = last_offset
            else:
                if row_ino != st.st_ino and row_allow_bounded == allow_bounded_int:
                    archive_1 = audit_resolved.with_name(audit_resolved.name + ".1")
                    try:
                        if archive_1.is_file() and not os.path.islink(archive_1):
                            st1 = archive_1.stat()
                            if st1.st_ino == row_ino and st1.st_size > last_offset:
                                with archive_1.open("rb") as fh1:
                                    if last_offset > 0:
                                        fh1.seek(last_offset)
                                    arch_chunk = fh1.read()
                                if arch_chunk:
                                    arch_last_nl = arch_chunk.rfind(b"\n")
                                    if arch_last_nl != -1:
                                        archive_drain_lines = (
                                            arch_chunk[: arch_last_nl + 1]
                                            .decode("utf-8", errors="replace")
                                            .splitlines()
                                        )
                    except OSError:
                        archive_drain_lines = []
                start_offset = 0

        try:
            with audit_resolved.open("rb") as fh:
                if start_offset > 0:
                    fh.seek(start_offset)
                chunk = fh.read()
        except OSError:
            return 0

        if not chunk:
            end_offset = start_offset
            raw_lines: list[str] = []
        else:
            last_nl = chunk.rfind(b"\n")
            if last_nl != -1:
                complete_bytes = chunk[: last_nl + 1]
                end_offset = start_offset + last_nl + 1
                raw_lines = complete_bytes.decode("utf-8", errors="replace").splitlines()
            elif start_offset == 0:
                # Legacy test/single-line files written without a trailing newline at offset 0:
                # only consume if valid JSON, else wait for complete line if partial.
                txt_cand = chunk.decode("utf-8", errors="replace")
                try:
                    json.loads(txt_cand)
                    end_offset = len(chunk)
                    raw_lines = [txt_cand]
                except ValueError:
                    if not archive_drain_lines:
                        return 0
                    end_offset = 0
                    raw_lines = []
            else:
                # Appended partial trailing line without '\n' yet -> keep cursor at start_offset
                return 0

        combined_lines = archive_drain_lines + raw_lines if archive_drain_lines else raw_lines
        candidates = self._parse_fast_path_auto_slice_lines(combined_lines, allow_bounded_slice)

        inserted = 0
        with _LEDGER_LOCK:
            conn = self._connect()
            try:
                if candidates:
                    existing_rows = conn.execute(
                        "SELECT timestamp, bot_name, target FROM shield_savings_ledger WHERE event_type = 'ast_slice_gate';"
                    ).fetchall()
                    existing_exact = {
                        (round(float(r[0]), 1), str(r[1]), _normalize_target_label(str(r[2])))
                        for r in existing_rows
                    }
                    existing_sec_base = {
                        (int(float(r[0])), str(r[1]), Path(str(r[2])).name)
                        for r in existing_rows
                    }
                    for ts_val, bot_nm, sess_id, model_nm, act_mode, norm_tgt, raw_tok, comp_tok, saved_tok, lat_ms in candidates:
                        key = (round(ts_val, 1), bot_nm, norm_tgt)
                        sec_key = (int(ts_val), bot_nm, Path(norm_tgt).name)
                        if key in existing_exact or sec_key in existing_sec_base:
                            continue
                        conn.execute(
                            """
                            INSERT INTO shield_savings_ledger (
                                timestamp, bot_name, session_id, model_name, event_type, action_mode,
                                target, raw_tokens_est, compressed_tokens_est, tokens_saved,
                                secrets_blocked, latency_ms
                            ) VALUES (?, ?, ?, ?, 'ast_slice_gate', ?, ?, ?, ?, ?, 0, ?);
                            """,
                            (ts_val, bot_nm, sess_id, model_nm, act_mode, norm_tgt, raw_tok, comp_tok, saved_tok, lat_ms),
                        )
                        existing_exact.add(key)
                        existing_sec_base.add(sec_key)
                        inserted += 1
                conn.execute(
                    """
                    INSERT INTO shield_reconcile_cursor (audit_path, st_ino, last_offset, allow_bounded)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(audit_path) DO UPDATE SET
                        st_ino = excluded.st_ino,
                        last_offset = excluded.last_offset,
                        allow_bounded = excluded.allow_bounded;
                    """,
                    (audit_key, int(st.st_ino), int(end_offset), allow_bounded_int),
                )
                conn.commit()
            finally:
                conn.close()
        return inserted
