"""2-turn behavioral observation mixin (pending scouts + stdout compaction) for SpinalReflexGate."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_bool_env

from .models import (
    STATE_GRADUATED,
    STDOUT_SHADOW_AUDIT_INTERVAL,
    SURGICAL_POST_SCOUT_MAX_LINES,
    ReflexDecision,
    _assert_non_security_gate,
    _facade_attr,
    _scalar_sigmoid,
    extract_airlock_blob_id,
    has_verbose_shell_flags,
    normalize_shell_command_signature,
    np,
)


class SpinalReflexGateObserveMixin:
    """Pending-action queuing and next-turn teacher observation methods for `SpinalReflexGate`."""

    def record_pending_scout(
        self: Any,
        target_path: str,
        features: np.ndarray,
        repo_key: str = "__global__",
        gate_id: str = "recon_scout_sufficiency",
        session_id: str = "",
    ) -> ReflexDecision:
        """
        Shadow-evaluate a ReconScout or auto-slice read call and queue it for next-turn behavioral labeling.
        If the cloud agent does not re-read `target_path` within 2 turns, it resolves as
        `actual_local_ok=True`; if it re-reads `target_path`, `observe_tool_turn` labels it `False`.
        Scoped by `session_id` so concurrent multi-worker sessions never cross-increment each other's
        `turns_elapsed`. Skips queuing when `decision.reason == "graduated_escalate"` to prevent
        counterfactual self-poisoning.
        """
        g_id = _assert_non_security_gate(gate_id)
        r_key = (repo_key or "__global__").strip() or "__global__"
        sess_key = (session_id or "").strip()
        real_path = os.path.realpath(target_path) if target_path else ""
        decision = self.predict(g_id, features, repo_key=r_key, sample_key=real_path)

        if not self.read_only and decision.reason != "graduated_escalate":
            blob = np.asarray(features, dtype=np.float32).tobytes()
            pred_int = (
                (1 if decision.use_local else 0)
                if (decision.state == STATE_GRADUATED and decision.reason != "uncertain_margin")
                else -1
            )
            now = time.time()

            def _insert_pending_scout() -> None:
                cur = self._conn.cursor()
                cur.execute(
                    "INSERT INTO pending_scouts "
                    "(gate_id, session_id, target_path, repo_key, feature_blob, predicted_local, turns_elapsed, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
                    (g_id, sess_key, real_path, r_key, blob, pred_int, now),
                )

            self._run_write_tx(_insert_pending_scout)
            with self._lock:
                rem_rows = self._conn.execute("SELECT DISTINCT target_path FROM pending_scouts").fetchall()
            path_cls = _facade_attr("Path", Path)
            self._sync_pending_scout_sentinel([path_cls(str(r[0])).name for r in rem_rows if r[0]])
        return decision

    @staticmethod
    def _is_surgical_bounded_read(
        *,
        start_line: int | None = None,
        end_line: int | None = None,
        line_span: int | None = None,
        is_bounded: bool | None = None,
        limit: int | None = None,
        tool_args: dict[str, Any] | None = None,
    ) -> bool:
        """Return True iff the follow-up read has explicit bounds spanning <=160 lines."""
        s_val = start_line
        e_val = end_line
        lim_val = limit
        if isinstance(tool_args, dict):
            if s_val is None:
                for k in ("StartLine", "start_line", "start_line_one_indexed"):
                    if tool_args.get(k) is not None:
                        s_val = tool_args.get(k)
                        break
            if e_val is None:
                for k in ("EndLine", "end_line", "end_line_one_indexed_inclusive"):
                    if tool_args.get(k) is not None:
                        e_val = tool_args.get(k)
                        break
            if (s_val is None or e_val is None) and isinstance(tool_args.get("view_range"), (list, tuple)):
                vr = tool_args.get("view_range")
                if len(vr) == 2:
                    s_val, e_val = vr[0], vr[1]
            if lim_val is None and tool_args.get("limit") is not None:
                lim_val = tool_args.get("limit")

        span: int | None = None
        if line_span is not None:
            try:
                span = int(line_span)
            except (TypeError, ValueError):
                span = None
        elif s_val is not None and e_val is not None:
            try:
                s_int = int(s_val)
                e_int = int(e_val)
                span = (e_int - s_int + 1) if e_int >= s_int >= 1 else None
            except (TypeError, ValueError):
                span = None
        elif lim_val is not None:
            try:
                lim_int = int(lim_val)
                span = lim_int if lim_int > 0 else None
            except (TypeError, ValueError):
                span = None

        bounded = bool(is_bounded) if is_bounded is not None else (span is not None and span > 0)
        if not bounded:
            return False
        if span is not None:
            return 1 <= span <= SURGICAL_POST_SCOUT_MAX_LINES
        return True

    def observe_tool_turn(
        self: Any,
        is_raw_read: bool,
        target_path: str = "",
        gate_id: str | None = None,
        max_turns: int = 2,
        max_age_seconds: float = 120.0,
        async_retrain: bool = False,
        session_id: str = "",
        start_line: int | None = None,
        end_line: int | None = None,
        line_span: int | None = None,
        is_bounded: bool | None = None,
        limit: int | None = None,
        is_edit: bool = False,
        tool_args: dict[str, Any] | None = None,
    ) -> int:
        """
        Called on PreToolUse to turn the agent's next tool action into a free teacher label.
        When `session_id` is supplied, only advances and resolves rows belonging to that session
        (or legacy unscoped rows `session_id = ''`), preventing concurrent workers from falsely
        expiring each other's pending observations.
        For `recon_scout_sufficiency`, a single surgical bounded follow-up read (`<=160` lines)
        does not immediately count as a `false_local` miss; only unbounded/oversized (`>160`L)
        reads or `>=2` follow-up reads without an edit count as `false_local`.
        Returns the number of pending scout/autoslice observations resolved on this turn.
        """
        if self.read_only:
            return 0
        g_filter = _assert_non_security_gate(gate_id) if gate_id is not None else None
        sess_key = (session_id or "").strip()

        with self._lock:
            # Fast sub-10us short-circuit when no pending scouts exist (common case on 99% of turns)
            has_row = self._conn.execute("SELECT 1 FROM pending_scouts LIMIT 1").fetchone()
            if has_row is None:
                return 0

            real_path = os.path.realpath(target_path) if target_path else ""
            is_surgical_read = (
                self._is_surgical_bounded_read(
                    start_line=start_line,
                    end_line=end_line,
                    line_span=line_span,
                    is_bounded=is_bounded,
                    limit=limit,
                    tool_args=tool_args,
                )
                if (is_raw_read and real_path)
                else False
            )
            now = time.time()

            def _resolve_scout_tx() -> tuple[list[tuple[np.ndarray, bool, str, str, bool | None]], set[tuple[str, str]]]:
                events: list[tuple[np.ndarray, bool, str, str, bool | None]] = []
                gates_repos_to_bg_retrain: set[tuple[str, str]] = set()
                cur = self._conn.cursor()

                # Scope clauses: when session_id is known, only touch rows in this session or legacy ''
                sess_where = " AND (session_id = ? OR session_id = '')" if sess_key else ""
                sess_params: tuple[object, ...] = (sess_key,) if sess_key else ()

                if is_edit and not is_raw_read and real_path:
                    if g_filter is not None:
                        cur.execute(
                            "SELECT pending_id, gate_id, repo_key, feature_blob, predicted_local "
                            f"FROM pending_scouts WHERE gate_id = ? AND target_path = ?{sess_where}",
                            (g_filter, real_path, *sess_params),
                        )
                    else:
                        cur.execute(
                            "SELECT pending_id, gate_id, repo_key, feature_blob, predicted_local "
                            f"FROM pending_scouts WHERE target_path = ?{sess_where}",
                            (real_path, *sess_params),
                        )
                    edit_matched = [
                        r
                        for r in cur.fetchall()
                        if str(r["gate_id"] or "recon_scout_sufficiency").split("@", 1)[0] == "recon_scout_sufficiency"
                    ]
                    if edit_matched:
                        ids = [int(r["pending_id"]) for r in edit_matched]
                        cur.execute(
                            f"DELETE FROM pending_scouts WHERE pending_id IN ({','.join('?' * len(ids))})",
                            ids,
                        )
                        for r in edit_matched:
                            feat = np.frombuffer(r["feature_blob"], dtype=np.float32).copy()
                            row_gid = str(r["gate_id"] or "recon_scout_sufficiency")
                            p_raw = r["predicted_local"]
                            p_loc = None if (p_raw is None or int(p_raw) < 0) else bool(p_raw)
                            events.append((feat, True, row_gid, str(r["repo_key"]), p_loc))

                if is_raw_read and real_path:
                    if g_filter is not None:
                        cur.execute(
                            "SELECT pending_id, gate_id, repo_key, feature_blob, predicted_local, bounded_reads "
                            f"FROM pending_scouts WHERE gate_id = ? AND target_path = ?{sess_where}",
                            (g_filter, real_path, *sess_params),
                        )
                    else:
                        cur.execute(
                            "SELECT pending_id, gate_id, repo_key, feature_blob, predicted_local, bounded_reads "
                            f"FROM pending_scouts WHERE target_path = ?{sess_where}",
                            (real_path, *sess_params),
                        )
                    matched = cur.fetchall()
                    if matched:
                        surgical_first_ids: list[int] = []
                        fail_rows: list[sqlite3.Row] = []
                        for r in matched:
                            row_gid = str(r["gate_id"] or "recon_scout_sufficiency")
                            base_gid = row_gid.split("@", 1)[0]
                            prior_bounded = int(r["bounded_reads"] or 0)
                            if (
                                base_gid == "recon_scout_sufficiency"
                                and is_surgical_read
                                and prior_bounded == 0
                            ):
                                surgical_first_ids.append(int(r["pending_id"]))
                            else:
                                fail_rows.append(r)
                        if surgical_first_ids:
                            cur.execute(
                                f"UPDATE pending_scouts SET bounded_reads = bounded_reads + 1 "
                                f"WHERE pending_id IN ({','.join('?' * len(surgical_first_ids))})",
                                surgical_first_ids,
                            )
                        if fail_rows:
                            ids = [int(r["pending_id"]) for r in fail_rows]
                            cur.execute(
                                f"DELETE FROM pending_scouts WHERE pending_id IN ({','.join('?' * len(ids))})",
                                ids,
                            )
                            for r in fail_rows:
                                feat = np.frombuffer(r["feature_blob"], dtype=np.float32).copy()
                                row_gid = str(r["gate_id"] or "recon_scout_sufficiency")
                                p_raw = r["predicted_local"]
                                p_loc = None if (p_raw is None or int(p_raw) < 0) else bool(p_raw)
                                events.append((feat, False, row_gid, str(r["repo_key"]), p_loc))

                if g_filter is not None:
                    cur.execute(
                        f"UPDATE pending_scouts SET turns_elapsed = turns_elapsed + 1 WHERE gate_id = ?{sess_where}",
                        (g_filter, *sess_params),
                    )
                    cur.execute(
                        "SELECT pending_id, gate_id, repo_key, feature_blob, predicted_local FROM pending_scouts "
                        f"WHERE gate_id = ? AND (((turns_elapsed >= ?){sess_where}) OR (? - created_at) > ?)",
                        (g_filter, max_turns, *sess_params, now, max_age_seconds),
                    )
                else:
                    if sess_key:
                        cur.execute(
                            "UPDATE pending_scouts SET turns_elapsed = turns_elapsed + 1 "
                            "WHERE session_id = ? OR session_id = ''",
                            (sess_key,),
                        )
                        cur.execute(
                            "SELECT pending_id, gate_id, repo_key, feature_blob, predicted_local FROM pending_scouts "
                            "WHERE (turns_elapsed >= ? AND (session_id = ? OR session_id = '')) OR (? - created_at) > ?",
                            (max_turns, sess_key, now, max_age_seconds),
                        )
                    else:
                        cur.execute("UPDATE pending_scouts SET turns_elapsed = turns_elapsed + 1")
                        cur.execute(
                            "SELECT pending_id, gate_id, repo_key, feature_blob, predicted_local FROM pending_scouts "
                            "WHERE turns_elapsed >= ? OR (? - created_at) > ?",
                            (max_turns, now, max_age_seconds),
                        )
                expired = cur.fetchall()
                if expired:
                    ids = [int(r["pending_id"]) for r in expired]
                    cur.execute(
                        f"DELETE FROM pending_scouts WHERE pending_id IN ({','.join('?' * len(ids))})",
                        ids,
                    )
                    for r in expired:
                        feat = np.frombuffer(r["feature_blob"], dtype=np.float32).copy()
                        row_gid = str(r["gate_id"] or "recon_scout_sufficiency")
                        p_raw = r["predicted_local"]
                        p_loc = None if (p_raw is None or int(p_raw) < 0) else bool(p_raw)
                        events.append((feat, True, row_gid, str(r["repo_key"]), p_loc))

                if async_retrain and self.db_path != ":memory:":
                    for feat, actual_ok, row_gid, r_key, pred_local in events:
                        tripped = self._insert_sample_and_update_guard_in_tx(
                            cur=cur,
                            g_id=row_gid,
                            r_key=r_key,
                            feat_bytes=feat.tobytes(),
                            label_int=1 if actual_ok else 0,
                            pred_int=(1 if pred_local else 0) if pred_local is not None else None,
                            predicted_local=pred_local,
                            actual_local_ok=actual_ok,
                            is_audit=False,
                            now=now,
                        )
                        if not tripped:
                            gates_repos_to_bg_retrain.add((row_gid, r_key))
                return events, gates_repos_to_bg_retrain

            resolved_events, bg_pairs = self._run_write_tx(_resolve_scout_tx)
            rem_rows = self._conn.execute("SELECT DISTINCT target_path FROM pending_scouts").fetchall()
            path_cls = _facade_attr("Path", Path)
            self._sync_pending_scout_sentinel([path_cls(str(r[0])).name for r in rem_rows if r[0]])

        if resolved_events and wbc_bool_env("WBC_ROUTER_SHADOW"):
            self._dispatch_bounce_shadow_mirror(
                [
                    (row_gid, actual_ok, feat, r_key)
                    for feat, actual_ok, row_gid, r_key, _pred_local in resolved_events
                ],
                async_dispatch=bool(async_retrain and self.db_path != ":memory:"),
            )

        if async_retrain and self.db_path != ":memory:":
            for row_gid, r_key in bg_pairs:
                self._schedule_background_retrain(row_gid, r_key)
            return len(resolved_events)

        for feat, actual_ok, row_gid, r_key, pred_local in resolved_events:
            self._record_outcome_internal(
                g_id=row_gid,
                r_key=r_key,
                feat_bytes=feat.tobytes(),
                label_int=1 if actual_ok else 0,
                pred_int=(1 if pred_local else 0) if pred_local is not None else None,
                predicted_local=pred_local,
                actual_local_ok=actual_ok,
                is_audit=False,
                retrain=True,
                async_retrain=False,
                return_metrics=False,
            )
        return len(resolved_events)

    def record_pending_stdout_compaction(
        self: Any,
        command: str,
        features: np.ndarray,
        repo_key: str = "__global__",
        gate_id: str = "stdout_compaction",
        airlock_blob_id: str = "",
        session_id: str = "",
    ) -> ReflexDecision:
        """
        Evaluate a `stdout_compaction` decision for an exit-0 shell command with large/ambiguous
        warning output and queue it for next-turn zero-cost behavioral labeling.
        Scoped by `session_id` so parallel workers cannot prematurely expire each other's pending rows.
        """
        g_id = _assert_non_security_gate(gate_id)
        r_key = (repo_key or "__global__").strip() or "__global__"
        sess_key = (session_id or "").strip()
        cmd_sig = normalize_shell_command_signature(command)
        had_verbose = 1 if has_verbose_shell_flags(command) else 0
        blob_ref = (airlock_blob_id or "").strip()
        decision = self.predict(g_id, features, repo_key=r_key, sample_key=cmd_sig or command)

        if cmd_sig and not self.read_only and decision.reason != "graduated_escalate":
            blob = np.asarray(features, dtype=np.float32).tobytes()
            if decision.state == STATE_GRADUATED:
                pred_int = 1 if decision.use_local else 0
            else:
                with self._lock:
                    shadow_model = self._load_model_state(g_id, r_key)
                    if shadow_model is None and r_key != "__global__":
                        shadow_model = self._load_model_state(g_id, "__global__")
                if shadow_model is not None:
                    w_sh, b_sh, _st_sh = shadow_model
                    feat_arr = np.asarray(features, dtype=np.float32).ravel()
                    shadow_prob = _scalar_sigmoid(float(np.dot(w_sh, feat_arr)) + b_sh)
                    shadow_local = shadow_prob >= 0.5
                else:
                    shadow_local = True
                pred_int = -1 if shadow_local else -2
            now = time.time()

            def _insert_pending_stdout() -> None:
                cur = self._conn.cursor()
                cur.execute(
                    "INSERT INTO pending_stdout_compactions "
                    "(session_id, command_sig, had_verbose, airlock_blob_id, repo_key, feature_blob, predicted_local, turns_elapsed, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
                    (sess_key, cmd_sig, had_verbose, blob_ref, r_key, blob, pred_int, now),
                )

            self._run_write_tx(_insert_pending_stdout)
        return decision

    def attach_pending_stdout_blob(
        self: Any,
        command: str,
        airlock_blob_id: str,
        session_id: str = "",
    ) -> None:
        """Attach an Airlock blob ID to the most recent pending `stdout_compaction` row for `command`."""
        if self.read_only:
            return
        cmd_sig = normalize_shell_command_signature(command)
        blob_ref = (airlock_blob_id or "").strip()
        sess_key = (session_id or "").strip()
        if not cmd_sig or not blob_ref:
            return

        def _update_blob() -> None:
            cur = self._conn.cursor()
            if sess_key:
                cur.execute(
                    "UPDATE pending_stdout_compactions SET airlock_blob_id = ? "
                    "WHERE pending_id = ("
                    "  SELECT pending_id FROM pending_stdout_compactions "
                    "  WHERE command_sig = ? AND (session_id = ? OR session_id = '') "
                    "  ORDER BY pending_id DESC LIMIT 1"
                    ")",
                    (blob_ref, cmd_sig, sess_key),
                )
            else:
                cur.execute(
                    "UPDATE pending_stdout_compactions SET airlock_blob_id = ? "
                    "WHERE pending_id = ("
                    "  SELECT pending_id FROM pending_stdout_compactions "
                    "  WHERE command_sig = ? ORDER BY pending_id DESC LIMIT 1"
                    ")",
                    (blob_ref, cmd_sig),
                )

        self._run_write_tx(_update_blob)

    def observe_shell_turn(
        self: Any,
        is_shell_tool: bool,
        command: str = "",
        gate_id: str = "stdout_compaction",
        max_turns: int = 2,
        max_age_seconds: float = 120.0,
        async_retrain: bool = False,
        session_id: str = "",
    ) -> int:
        """
        Called on PreToolUse to turn the agent's next tool action into a free teacher label
        for pending `stdout_compaction` observations, scoped by `session_id`.
        """
        if self.read_only:
            return 0
        g_id = _assert_non_security_gate(gate_id)
        sess_key = (session_id or "").strip()

        with self._lock:
            has_row = self._conn.execute("SELECT 1 FROM pending_stdout_compactions LIMIT 1").fetchone()
            if has_row is None:
                return 0

            cmd_sig = normalize_shell_command_signature(command) if is_shell_tool else ""
            is_verbose_retry = bool(is_shell_tool and cmd_sig and has_verbose_shell_flags(command))
            requested_blob_id = extract_airlock_blob_id(command) if is_shell_tool else ""
            now = time.time()

            def _resolve_tx() -> tuple[list[tuple[np.ndarray, bool, str, bool | None, bool]], set[str]]:
                raw_events: list[tuple[np.ndarray, bool, str, int]] = []
                cur = self._conn.cursor()
                matched: list[sqlite3.Row] = []
                sess_where = " AND (session_id = ? OR session_id = '')" if sess_key else ""
                sess_params: tuple[object, ...] = (sess_key,) if sess_key else ()

                if is_verbose_retry:
                    cur.execute(
                        "SELECT pending_id, repo_key, feature_blob, predicted_local "
                        f"FROM pending_stdout_compactions WHERE command_sig = ? AND had_verbose = 0{sess_where}",
                        (cmd_sig, *sess_params),
                    )
                    matched.extend(cur.fetchall())
                if requested_blob_id:
                    cur.execute(
                        "SELECT pending_id, repo_key, feature_blob, predicted_local "
                        f"FROM pending_stdout_compactions WHERE airlock_blob_id = ?{sess_where}",
                        (requested_blob_id, *sess_params),
                    )
                    matched.extend(cur.fetchall())
                if matched:
                    seen_ids: set[int] = set()
                    deduped: list[sqlite3.Row] = []
                    for r in matched:
                        pid = int(r["pending_id"])
                        if pid not in seen_ids:
                            seen_ids.add(pid)
                            deduped.append(r)
                    ids = list(seen_ids)
                    cur.execute(
                        f"DELETE FROM pending_stdout_compactions WHERE pending_id IN ({','.join('?' * len(ids))})",
                        ids,
                    )
                    for r in deduped:
                        feat = np.frombuffer(r["feature_blob"], dtype=np.float32).copy()
                        raw_events.append((feat, False, str(r["repo_key"]), int(r["predicted_local"])))

                if sess_key:
                    cur.execute(
                        "UPDATE pending_stdout_compactions SET turns_elapsed = turns_elapsed + 1 "
                        "WHERE session_id = ? OR session_id = ''",
                        (sess_key,),
                    )
                    cur.execute(
                        "SELECT pending_id, repo_key, feature_blob, predicted_local FROM pending_stdout_compactions "
                        "WHERE (turns_elapsed >= ? AND (session_id = ? OR session_id = '')) OR (? - created_at) > ?",
                        (max_turns, sess_key, now, max_age_seconds),
                    )
                else:
                    cur.execute("UPDATE pending_stdout_compactions SET turns_elapsed = turns_elapsed + 1")
                    cur.execute(
                        "SELECT pending_id, repo_key, feature_blob, predicted_local FROM pending_stdout_compactions "
                        "WHERE turns_elapsed >= ? OR (? - created_at) > ?",
                        (max_turns, now, max_age_seconds),
                    )
                expired = cur.fetchall()
                if expired:
                    ids = [int(r["pending_id"]) for r in expired]
                    cur.execute(
                        f"DELETE FROM pending_stdout_compactions WHERE pending_id IN ({','.join('?' * len(ids))})",
                        ids,
                    )
                    for r in expired:
                        feat = np.frombuffer(r["feature_blob"], dtype=np.float32).copy()
                        raw_events.append((feat, True, str(r["repo_key"]), int(r["predicted_local"])))

                events: list[tuple[np.ndarray, bool, str, bool | None, bool]] = []
                if raw_events:
                    seq_by_repo: dict[str, int] = {}
                    for feat, actual_ok, r_key, raw_pred in raw_events:
                        if raw_pred >= 0:
                            events.append((feat, actual_ok, r_key, bool(raw_pred), False))
                            continue
                        shadow_pred = raw_pred == -1
                        if r_key not in seq_by_repo:
                            cur.execute(
                                "SELECT COUNT(*) FROM reflex_samples WHERE gate_id = ? AND repo_key = ?",
                                (g_id, r_key),
                            )
                            seq_by_repo[r_key] = int(cur.fetchone()[0])
                        seq_by_repo[r_key] += 1
                        seq_num = seq_by_repo[r_key]
                        is_spot_check = (seq_num % STDOUT_SHADOW_AUDIT_INTERVAL) == 0
                        is_local_miss = bool(shadow_pred and not actual_ok)
                        if is_spot_check or is_local_miss:
                            events.append((feat, actual_ok, r_key, shadow_pred, True))
                        else:
                            events.append((feat, actual_ok, r_key, None, False))

                repos_to_bg: set[str] = set()
                if async_retrain and self.db_path != ":memory:":
                    for feat, actual_ok, r_key, pred_local, is_audit_ev in events:
                        tripped = self._insert_sample_and_update_guard_in_tx(
                            cur=cur,
                            g_id=g_id,
                            r_key=r_key,
                            feat_bytes=feat.tobytes(),
                            label_int=1 if actual_ok else 0,
                            pred_int=None if pred_local is None else (1 if pred_local else 0),
                            predicted_local=pred_local,
                            actual_local_ok=actual_ok,
                            is_audit=is_audit_ev,
                            now=now,
                        )
                        if not tripped:
                            repos_to_bg.add(r_key)
                return events, repos_to_bg

            resolved_events, bg_repos = self._run_write_tx(_resolve_tx)

        if resolved_events and wbc_bool_env("WBC_ROUTER_SHADOW"):
            self._dispatch_bounce_shadow_mirror(
                [
                    (g_id, actual_ok, feat, r_key)
                    for feat, actual_ok, r_key, _pred_local, _is_audit in resolved_events
                ],
                async_dispatch=bool(async_retrain and self.db_path != ":memory:"),
            )

        if async_retrain and self.db_path != ":memory:":
            for r_key in bg_repos:
                self._schedule_background_retrain(g_id, r_key)
            return len(resolved_events)

        for feat, actual_ok, r_key, pred_local, is_audit_ev in resolved_events:
            self._record_outcome_internal(
                g_id=g_id,
                r_key=r_key,
                feat_bytes=feat.tobytes(),
                label_int=1 if actual_ok else 0,
                pred_int=None if pred_local is None else (1 if pred_local else 0),
                predicted_local=pred_local,
                actual_local_ok=actual_ok,
                is_audit=is_audit_ev,
                retrain=True,
                async_retrain=False,
                return_metrics=False,
            )
        return len(resolved_events)
