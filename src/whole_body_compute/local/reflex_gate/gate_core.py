# ruff: noqa: BLE001, S110
"""SpinalReflexGate core inference, async shadow evaluation, background retrain, and singleton."""

from __future__ import annotations

import hashlib
import queue
import sqlite3
import sys
import threading
import time
from pathlib import Path

from whole_body_compute.core.env import wbc_bool_env
from whole_body_compute.core.sqlite_db import connect_sqlite

from .features import (
    _mirror_bounce_outcomes_to_shadow_ledger,
    embed_for_reflex_gate_with_backend,
    scope_gate_id_for_backend,
)
from .gate_observe import SpinalReflexGateObserveMixin
from .gate_storage import SpinalReflexGateStorageMixin
from .ml_fitting import SpinalReflexGateRetrainMixin
from .models import (
    DEFAULT_EMBED_DIM,
    NUM_STRUCTURAL_FEATURES,
    SQLITE_BUSY_TIMEOUT_MS,
    STATE_GRADUATED,
    STATE_SHADOW,
    GateMetrics,
    ReflexDecision,
    StructuralSignals,
    _assert_non_security_gate,
    _facade_attr,
    _facade_wbc_data_dir,
    _scalar_sigmoid,
    np,
)


class SpinalReflexGate(
    SpinalReflexGateStorageMixin,
    SpinalReflexGateObserveMixin,
    SpinalReflexGateRetrainMixin,
):
    """
    On-device online teacher-distillation router backed by SQLite WAL + NumPy.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        embed_dim: int = DEFAULT_EMBED_DIM,
        min_samples: int = 50,
        min_per_class: int = 8,
        cv_threshold: float = 0.95,
        max_false_local_rate: float = 0.05,
        low_margin: float = 0.25,
        high_margin: float = 0.75,
        canary_rate: float = 0.05,
        strike_limit: int = 3,
        rolling_audit_min_acc: float = 0.90,
        l2_reg: float = 1.0,
        high_sample_min_samples: int = 200,
        high_sample_cv_threshold: float = 0.90,
        high_sample_max_false_local_rate: float = 0.03,
        read_only: bool = False,
    ):
        if db_path is None:
            resolved = _facade_wbc_data_dir() / "reflex_gates.sqlite"
            if not read_only:
                resolved.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(resolved)
        else:
            self.db_path = str(db_path)

        self.embed_dim = embed_dim
        self.feature_dim = embed_dim + NUM_STRUCTURAL_FEATURES
        self.min_samples = min_samples
        self.min_per_class = min_per_class
        self.cv_threshold = cv_threshold
        self.max_false_local_rate = max_false_local_rate
        self.low_margin = low_margin
        self.high_margin = high_margin
        self.canary_rate = canary_rate
        self.strike_limit = strike_limit
        self.rolling_audit_min_acc = rolling_audit_min_acc
        self.l2_reg = l2_reg
        self.high_sample_min_samples = high_sample_min_samples
        self.high_sample_cv_threshold = high_sample_cv_threshold
        self.high_sample_max_false_local_rate = high_sample_max_false_local_rate
        self.read_only = read_only

        self._lock = threading.RLock()
        self._conn = connect_sqlite(
            self.db_path,
            readonly=bool(read_only and self.db_path != ":memory:"),
            busy_timeout_ms=SQLITE_BUSY_TIMEOUT_MS,
            row_factory=sqlite3.Row,
            check_same_thread=False,
            isolation_level=None,
            persistent=True,
        )
        self._weights_cache: dict[tuple[str, str], tuple[np.ndarray, float, str, float, int]] = {}
        self._retrain_bg_lock = threading.Lock()
        self._retrain_in_flight_keys: set[tuple[str, str]] = set()
        self._retrain_dirty_keys: set[tuple[str, str]] = set()
        self._shadow_queue: queue.Queue[dict[str, object]] = queue.Queue(maxsize=256)
        self._shadow_cond = threading.Condition()
        self._shadow_pending: int = 0
        self._shadow_worker_thread: threading.Thread | None = None
        self._mirror_threads_lock = threading.Lock()
        self._mirror_threads: list[threading.Thread] = []
        self._closed = False
        if not read_only:
            self._init_db()

    def close(self) -> None:
        self.flush_shadow_evaluations(timeout=2.0)
        self.flush_background_retrains(timeout=2.0)
        with self._lock:
            with self._shadow_cond:
                self._closed = True
                self._shadow_cond.notify_all()
            self._conn.close()

    def record_shadow_evaluation_async(
        self,
        gate_id: str,
        text: str,
        actual_ok: bool,
        *,
        signals: StructuralSignals | None = None,
        repo_key: str = "__global__",
        model_name: str = "body-coder-mlx",
        latency_ms: float = 0.0,
        metadata: dict[str, object] | None = None,
        sample_key: str = "",
        dot_db_path: Path | str | None = None,
    ) -> bool:
        """
        Queue a non-blocking async shadow evaluation for `SpinalReflexGate` + `dot_memory.db`.
        Returns immediately (<0.05ms) without touching SQLite or embeddings on the caller thread.
        """
        g_id = _assert_non_security_gate(gate_id)
        if self.read_only:
            return False
        item: dict[str, object] = {
            "gate_id": g_id,
            "text": str(text or g_id),
            "actual_ok": bool(actual_ok),
            "signals": signals,
            "repo_key": (repo_key or "__global__").strip() or "__global__",
            "model_name": str(model_name or "body-coder-mlx").strip() or "body-coder-mlx",
            "latency_ms": float(latency_ms or 0.0),
            "metadata": dict(metadata) if metadata else {},
            "sample_key": str(sample_key or ""),
            "dot_db_path": dot_db_path,
        }
        with self._shadow_cond:
            if self._closed:
                return False
            try:
                self._shadow_queue.put_nowait(item)
            except queue.Full:
                return False
            self._shadow_pending += 1
            if self._shadow_worker_thread is None or not self._shadow_worker_thread.is_alive():
                t = threading.Thread(
                    target=self._shadow_eval_worker,
                    name="wbc-reflex-shadow-eval",
                    daemon=True,
                )
                self._shadow_worker_thread = t
                t.start()
        return True

    def _shadow_eval_worker(self) -> None:
        while True:
            try:
                item = self._shadow_queue.get(timeout=0.05)
            except queue.Empty:
                with self._shadow_cond:
                    if self._shadow_pending == 0 and self._shadow_queue.empty():
                        self._shadow_worker_thread = None
                        break
                    if self._closed:
                        self._shadow_worker_thread = None
                        break
                continue

            try:
                g_id = str(item["gate_id"])
                r_key = str(item["repo_key"])
                actual_ok = bool(item["actual_ok"])
                sig = item.get("signals")
                signals_obj = sig if isinstance(sig, StructuralSignals) else None
                embed_fn = _facade_attr("embed_for_reflex_gate_with_backend", embed_for_reflex_gate_with_backend)
                scope_fn = _facade_attr("scope_gate_id_for_backend", scope_gate_id_for_backend)
                feat, backend = embed_fn(
                    str(item["text"]),
                    signals=signals_obj,
                )
                scoped_gid = scope_fn(g_id, backend)
                dec = self.predict(
                    scoped_gid,
                    feat,
                    repo_key=r_key,
                    sample_key=str(item.get("sample_key") or ""),
                )
                pred_local = dec.use_local if dec.state == STATE_GRADUATED else None
                if not self._closed:
                    self._record_outcome_internal(
                        g_id=scoped_gid,
                        r_key=r_key,
                        feat_bytes=feat.tobytes(),
                        label_int=1 if actual_ok else 0,
                        pred_int=(1 if pred_local else 0) if pred_local is not None else None,
                        predicted_local=pred_local,
                        actual_local_ok=actual_ok,
                        is_audit=False,
                        retrain=True,
                        async_retrain=bool(self.db_path != ":memory:"),
                        return_metrics=False,
                    )
                try:
                    from whole_body_compute.local.dot_memory import (
                        MemoryStore,
                        get_dot_store,
                    )

                    path_cls = _facade_attr("Path", Path)
                    dot_path = item.get("dot_db_path")
                    store = MemoryStore(db_path=path_cls(str(dot_path))) if dot_path is not None else get_dot_store()
                    meta = dict(item.get("metadata") or {})
                    meta["backend"] = backend
                    meta["gate_state"] = dec.state
                    store.record_shadow_evaluation(
                        gate_id=g_id,
                        actual_ok=actual_ok,
                        repo_key=r_key,
                        model_name=str(item["model_name"]),
                        shadow_predicted_ok=(dec.probability >= 0.5),
                        shadow_prob=dec.probability,
                        latency_ms=float(item["latency_ms"]),
                        metadata=meta,
                    )
                except Exception:
                    pass
            except Exception:
                pass
            finally:
                self._shadow_queue.task_done()
                with self._shadow_cond:
                    self._shadow_pending = max(0, self._shadow_pending - 1)
                    if self._shadow_pending == 0:
                        self._shadow_cond.notify_all()

    def flush_shadow_evaluations(self, timeout: float = 2.0) -> bool:
        """Wait for any queued async shadow evaluations and bounce mirrors to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._shadow_cond:
            ok = self._shadow_cond.wait_for(
                lambda: self._shadow_pending == 0,
                timeout=max(0.0, float(timeout)),
            )
        with self._mirror_threads_lock:
            threads = [t for t in self._mirror_threads if t.is_alive()]
        for t in threads:
            rem = max(0.0, deadline - time.monotonic())
            t.join(timeout=rem)
            if t.is_alive():
                ok = False
        return ok

    def _dispatch_bounce_shadow_mirror(
        self,
        events: list[tuple[str, bool, np.ndarray, str]],
        *,
        async_dispatch: bool = False,
    ) -> None:
        """Mirror resolved 2-turn bounce outcomes into `shadow_ledger` (~0ms caller overhead)."""
        if not events or not wbc_bool_env("WBC_ROUTER_SHADOW"):
            return

        def _run() -> None:
            try:
                mirror_fn = _facade_attr(
                    "_mirror_bounce_outcomes_to_shadow_ledger",
                    _mirror_bounce_outcomes_to_shadow_ledger,
                )
                mirror_fn(events)
            except Exception:
                pass

        if not async_dispatch:
            _run()
            return

        t = threading.Thread(
            target=_run,
            name="wbc-reflex-bounce-shadow",
            daemon=True,
        )
        with self._mirror_threads_lock:
            self._mirror_threads = [th for th in self._mirror_threads if th.is_alive()]
            self._mirror_threads.append(t)
        t.start()

    def _is_canary(self, gate_id: str, sample_key: str) -> bool:
        if self.canary_rate <= 0.0:
            return False
        digest = hashlib.blake2b(f"{gate_id}:{sample_key}".encode(), digest_size=4).digest()
        val = int.from_bytes(digest, "big") / float(0xFFFFFFFF)
        return val < self.canary_rate

    def predict(
        self,
        gate_id: str,
        features: np.ndarray,
        repo_key: str = "__global__",
        sample_key: str = "",
    ) -> ReflexDecision:
        """
        Evaluate whether to use the local path or run the teacher/cloud path.
        Never executes a learned shortcut unless state == GRADUATED and outside uncertainty band.
        """
        t0 = time.perf_counter()
        g_id = _assert_non_security_gate(gate_id)
        r_key = (repo_key or "__global__").strip() or "__global__"
        feat = np.asarray(features, dtype=np.float32).ravel()
        if feat.shape[0] != self.feature_dim:
            raise ValueError(f"Expected feature dim {self.feature_dim}, got {feat.shape[0]}")

        with self._lock:
            model = self._load_model_state(g_id, r_key)
            if model is None and r_key != "__global__":
                model = self._load_model_state(g_id, "__global__")

        if model is None:
            return ReflexDecision(
                gate_id=g_id,
                repo_key=r_key,
                state=STATE_SHADOW,
                use_local=False,
                should_run_teacher=True,
                probability=0.5,
                is_canary=False,
                reason="cold_start_shadow",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        w, b, state = model
        if state != STATE_GRADUATED:
            return ReflexDecision(
                gate_id=g_id,
                repo_key=r_key,
                state=state,
                use_local=False,
                should_run_teacher=True,
                probability=0.5,
                is_canary=False,
                reason=f"state_{state.lower()}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        prob = _scalar_sigmoid(float(np.dot(w, feat)) + b)
        is_canary = self._is_canary(g_id, sample_key or str(time.time_ns()))

        if self.low_margin < prob < self.high_margin:
            return ReflexDecision(
                gate_id=g_id,
                repo_key=r_key,
                state=state,
                use_local=False,
                should_run_teacher=True,
                probability=prob,
                is_canary=is_canary,
                reason="uncertain_margin",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        use_local = prob >= self.high_margin
        return ReflexDecision(
            gate_id=g_id,
            repo_key=r_key,
            state=state,
            use_local=use_local,
            should_run_teacher=is_canary or (not use_local),
            probability=prob,
            is_canary=is_canary,
            reason="graduated_canary" if is_canary else ("graduated_local" if use_local else "graduated_escalate"),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def record_outcome(
        self,
        gate_id: str,
        features: np.ndarray,
        actual_local_ok: bool,
        repo_key: str = "__global__",
        predicted_local: bool | None = None,
        is_audit: bool = False,
        retrain: bool = True,
    ) -> GateMetrics:
        """
        Record a behavioral teacher label (1 = local sufficient, 0 = escalate raw)
        and update circuit breaker / graduation state.
        """
        g_id = _assert_non_security_gate(gate_id)
        r_key = (repo_key or "__global__").strip() or "__global__"
        feat = np.asarray(features, dtype=np.float32).ravel()
        if feat.shape[0] != self.feature_dim:
            raise ValueError(f"Expected feature dim {self.feature_dim}, got {feat.shape[0]}")

        label_int = 1 if actual_local_ok else 0
        pred_int = None if predicted_local is None else (1 if predicted_local else 0)
        feat_bytes = feat.tobytes()

        res = self._record_outcome_internal(
            g_id=g_id,
            r_key=r_key,
            feat_bytes=feat_bytes,
            label_int=label_int,
            pred_int=pred_int,
            predicted_local=predicted_local,
            actual_local_ok=actual_local_ok,
            is_audit=is_audit,
            retrain=retrain,
            async_retrain=False,
        )
        assert res is not None
        return res

    def _record_outcome_internal(
        self,
        *,
        g_id: str,
        r_key: str,
        feat_bytes: bytes,
        label_int: int,
        pred_int: int | None,
        predicted_local: bool | None,
        actual_local_ok: bool,
        is_audit: bool,
        retrain: bool,
        async_retrain: bool,
        return_metrics: bool = True,
    ) -> GateMetrics | None:
        with self._lock:
            need_sync_snapshot = retrain and not async_retrain

            def _insert_and_check_strikes() -> tuple[
                bool, list[sqlite3.Row], list[sqlite3.Row], sqlite3.Row | None, float
            ]:
                now = time.time()
                cur = self._conn.cursor()
                tripped_now = self._insert_sample_and_update_guard_in_tx(
                    cur=cur,
                    g_id=g_id,
                    r_key=r_key,
                    feat_bytes=feat_bytes,
                    label_int=label_int,
                    pred_int=pred_int,
                    predicted_local=predicted_local,
                    actual_local_ok=actual_local_ok,
                    is_audit=is_audit,
                    now=now,
                )

                if not need_sync_snapshot or tripped_now:
                    return tripped_now, [], [], None, 1.0

                all_rows, repo_rows, existing, rolling_acc = self._fetch_retrain_snapshot_locked(cur, g_id, r_key)
                return tripped_now, all_rows, repo_rows, existing, rolling_acc

            tripped_now, all_rows, repo_rows, existing, rolling_acc = self._run_write_tx(_insert_and_check_strikes)

            if retrain and not tripped_now:
                if async_retrain and self.db_path != ":memory:":
                    self._schedule_background_retrain(g_id, r_key)
                else:
                    self._fit_and_persist_model_locked(g_id, r_key, all_rows, repo_rows, existing, rolling_acc)

            return self.get_metrics(g_id, r_key) if return_metrics else None

    def _schedule_background_retrain(self, gate_id: str, repo_key: str) -> None:
        key = (gate_id, repo_key)
        with self._retrain_bg_lock:
            if self._closed:
                return
            if key in self._retrain_in_flight_keys:
                self._retrain_dirty_keys.add(key)
                return
            self._retrain_in_flight_keys.add(key)

        def _bg_worker() -> None:
            while True:
                try:
                    with self._lock:
                        if getattr(self, "_closed", False):
                            break
                        cur = self._conn.cursor()
                        all_rows, repo_rows, existing, rolling_acc = self._fetch_retrain_snapshot_locked(
                            cur, gate_id, repo_key
                        )
                        g_existing = None
                        g_rolling = 1.0
                        if repo_key != "__global__" and len(all_rows) >= self.min_samples:
                            cur.execute(
                                "SELECT state, consecutive_misses FROM reflex_models "
                                "WHERE gate_id = ? AND repo_key = '__global__'",
                                (gate_id,),
                            )
                            g_existing = cur.fetchone()
                            g_rolling = self._rolling_audit_accuracy_locked(gate_id, "__global__")
                    # Fit NumPy logistic + 5-fold CV OUTSIDE `self._lock` so main-thread PreToolUse never blocks!
                    computed = self._compute_model_fit(
                        repo_key, all_rows, repo_rows, existing, rolling_acc, gate_id=gate_id
                    )
                    g_computed = (
                        self._compute_model_fit(
                            "__global__", all_rows, all_rows, g_existing, g_rolling, gate_id=gate_id
                        )
                        if (repo_key != "__global__" and len(all_rows) >= self.min_samples)
                        else None
                    )
                    if computed is not None or g_computed is not None:
                        with self._lock:
                            if not getattr(self, "_closed", False):
                                if computed is not None:
                                    w, b_val, n_samples, cv_acc, false_local_rate, new_state, consecutive_misses = computed
                                    self._persist_computed_model_locked(
                                        gate_id,
                                        repo_key,
                                        w,
                                        b_val,
                                        n_samples,
                                        cv_acc,
                                        false_local_rate,
                                        new_state,
                                        consecutive_misses,
                                    )
                                if g_computed is not None:
                                    gw, gb, gn, gcv, gflr, gstate, gmiss = g_computed
                                    self._persist_computed_model_locked(
                                        gate_id, "__global__", gw, gb, gn, gcv, gflr, gstate, gmiss
                                    )
                except Exception:
                    pass
                with self._retrain_bg_lock:
                    if key in self._retrain_dirty_keys and not getattr(self, "_closed", False):
                        self._retrain_dirty_keys.discard(key)
                        continue
                    self._retrain_in_flight_keys.discard(key)
                    break

        t = threading.Thread(target=_bg_worker, name=f"wbc-reflex-retrain-{gate_id}", daemon=True)
        t.start()

    def flush_background_retrains(self, timeout: float = 2.0) -> None:
        """Wait for any scheduled background retrains to finish (useful before close or in tests)."""
        bg_lock = getattr(self, "_retrain_bg_lock", None)
        if bg_lock is None:
            return
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with bg_lock:
                if not self._retrain_in_flight_keys:
                    return
            time.sleep(0.002)

    def reset_circuit_breaker(self, gate_id: str, repo_key: str = "__global__") -> None:
        """Reset a TRIPPED gate back to SHADOW and re-evaluate."""
        g_id = _assert_non_security_gate(gate_id)
        r_key = (repo_key or "__global__").strip() or "__global__"
        with self._lock:
            def _reset_tx() -> None:
                cur = self._conn.cursor()
                cur.execute(
                    "UPDATE reflex_models SET state = ?, consecutive_misses = 0, updated_at = ? "
                    "WHERE gate_id = ? AND repo_key = ?",
                    (STATE_SHADOW, time.time(), g_id, r_key),
                )

            self._run_write_tx(_reset_tx)
            self._weights_cache.pop((g_id, r_key), None)
            self._retrain_locked(g_id, r_key)


_DEFAULT_GATE_LOCK = threading.Lock()
_DEFAULT_REFLEX_GATE: SpinalReflexGate | None = None


def get_default_reflex_gate() -> SpinalReflexGate:
    """Return the process-wide SQLite-backed SpinalReflexGate singleton."""
    global _DEFAULT_REFLEX_GATE
    facade = sys.modules.get("whole_body_compute.local.reflex_gate")
    gate_cls = _facade_attr("SpinalReflexGate", SpinalReflexGate)
    with _DEFAULT_GATE_LOCK:
        if facade is not None:
            if "_DEFAULT_REFLEX_GATE" in facade.__dict__:
                cur = facade.__dict__["_DEFAULT_REFLEX_GATE"]
                if cur is not None:
                    _DEFAULT_REFLEX_GATE = cur
                    return cur
                cur = gate_cls()
                facade.__dict__["_DEFAULT_REFLEX_GATE"] = cur
                _DEFAULT_REFLEX_GATE = cur
                return cur
            if _DEFAULT_REFLEX_GATE is None:
                _DEFAULT_REFLEX_GATE = gate_cls()
            facade.__dict__["_DEFAULT_REFLEX_GATE"] = _DEFAULT_REFLEX_GATE
            return _DEFAULT_REFLEX_GATE
        if _DEFAULT_REFLEX_GATE is None:
            _DEFAULT_REFLEX_GATE = gate_cls()
        return _DEFAULT_REFLEX_GATE


def record_shadow_evaluation_async(
    gate_id: str,
    text: str,
    actual_ok: bool,
    *,
    signals: StructuralSignals | None = None,
    repo_key: str = "__global__",
    model_name: str = "body-coder-mlx",
    latency_ms: float = 0.0,
    metadata: dict[str, object] | None = None,
    sample_key: str = "",
    dot_db_path: Path | str | None = None,
) -> bool:
    """Convenience wrapper dispatching non-blocking async shadow evaluation to the default gate."""
    try:
        get_gate_fn = _facade_attr("get_default_reflex_gate", get_default_reflex_gate)
        return get_gate_fn().record_shadow_evaluation_async(
            gate_id=gate_id,
            text=text,
            actual_ok=actual_ok,
            signals=signals,
            repo_key=repo_key,
            model_name=model_name,
            latency_ms=latency_ms,
            metadata=metadata,
            sample_key=sample_key,
            dot_db_path=dot_db_path,
        )
    except ValueError:
        raise
    except Exception:
        return False
