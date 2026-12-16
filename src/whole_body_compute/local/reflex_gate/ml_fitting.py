# ruff: noqa: RUF046
"""Prior-anchored logistic fitting, stratified k-fold CV, and retrain mixin for SpinalReflexGate."""

from __future__ import annotations

import math
import sqlite3
from typing import Any

from .models import (
    _TEST_REPO_KEY_RE,
    SOFT_GATE_CV_THRESHOLDS,
    STATE_GRADUATED,
    STATE_SHADOW,
    STATE_TRIPPED,
    _facade_attr,
    _sigmoid,
    np,
)


def _unpack_sample_rows(rows: list[sqlite3.Row], feature_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack SQLite (feature_blob, label) rows in a single contiguous buffer pass."""
    n = len(rows)
    buf = b"".join(r[0] for r in rows)
    X = np.frombuffer(buf, dtype=np.float32).reshape(n, feature_dim).copy()
    y = np.fromiter((int(r[1]) for r in rows), dtype=np.int32, count=n)
    return X, y


def _fit_prior_anchored_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1.0,
    w_prior: np.ndarray | None = None,
    b_prior: float = 0.0,
    max_iters: int = 80,
    balanced: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Fit L2-regularized logistic regression with optional prior anchoring:
      min_{w,b} weighted_mean(BCE(y, sigmoid(Xw + b))) + (l2_reg / (2N)) * ||w - w_prior||^2
    Uses float32 BLAS Nesterov Accelerated Gradient for deterministic <3ms convergence.
    """
    n_samples, n_features = X.shape
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    y32 = y.astype(np.float32, copy=False)
    w_p = (
        np.zeros(n_features, dtype=np.float32)
        if w_prior is None
        else np.ascontiguousarray(w_prior, dtype=np.float32)
    )
    w = w_p.copy()
    b = float(b_prior)

    n_pos = int(np.sum(y32 >= 0.5))
    n_neg = n_samples - n_pos
    if balanced and n_pos > 0 and n_neg > 0:
        sw = np.where(y32 >= 0.5, 0.5 / float(n_pos), 0.5 / float(n_neg)).astype(np.float32)
    else:
        sw = np.full(n_samples, 1.0 / max(1, n_samples), dtype=np.float32)

    # Smoothness upper bound L <= 0.25 * sum(sw * ||x_i||^2) + l2_reg / N
    sq_norm_mean = float(np.dot(sw, np.einsum("ij,ij->i", X32, X32))) + 1.0
    reg_scale = float(l2_reg) / max(1, n_samples)
    lipschitz = 0.25 * sq_norm_mean + reg_scale
    lr = float(1.0 / max(lipschitz, 1e-6))
    reg_f32 = np.float32(reg_scale)
    lr_f32 = np.float32(lr)

    v_w = w.copy()
    v_b = b
    t = 1.0

    for _ in range(max_iters):
        logits = X32 @ v_w + np.float32(v_b)
        np.clip(logits, -30.0, 30.0, out=logits)
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = (probs - y32) * sw

        grad_w = (X32.T @ err) + reg_f32 * (v_w - w_p)
        grad_b = float(np.sum(err)) + reg_scale * 0.1 * (v_b - b_prior)

        w_next = v_w - lr_f32 * grad_w
        b_next = v_b - lr * grad_b

        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_next
        beta_f32 = np.float32(beta)

        v_w = w_next + beta_f32 * (w_next - w)
        v_b = b_next + beta * (b_next - b)
        w = w_next
        b = b_next
        t = t_next

        if float(np.dot(grad_w, grad_w)) < 1e-10 and abs(grad_b) < 1e-5:
            break

    return w.astype(np.float32, copy=False), float(b)


def _stratified_kfold_cv(
    X: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    l2_reg: float = 1.0,
    w_prior: np.ndarray | None = None,
    b_prior: float = 0.0,
    max_iters: int = 80,
    low_margin: float | None = None,
    high_margin: float | None = None,
    min_decisive_coverage: float = 0.15,
    balanced: bool = True,
) -> tuple[float, float]:
    """
    Run deterministic stratified k-fold cross-validation using batched BLAS sgemm
    across all k folds simultaneously.
    When `low_margin` and `high_margin` are provided, evaluates precision and FLR on
    decisive predictions (`prob <= low_margin` or `prob >= high_margin`), gating out
    abstain-heavy models below `min_decisive_coverage`.
    Returns (cv_accuracy, false_local_rate) where false_local_rate is FP / max(1, N_neg).
    """
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < k or len(neg_idx) < k:
        return 0.0, 1.0

    n, d = X.shape
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    y32 = y.astype(np.float32, copy=False)

    fold_of_sample = np.empty(n, dtype=np.int32)
    fold_of_sample[pos_idx] = np.arange(len(pos_idx), dtype=np.int32) % k
    fold_of_sample[neg_idx] = np.arange(len(neg_idx), dtype=np.int32) % k

    train_mask = (fold_of_sample[:, None] != np.arange(k, dtype=np.int32)[None, :]).astype(np.float32)
    n_train = np.maximum(1.0, np.sum(train_mask, axis=0))

    w_p = (
        np.zeros((d, 1), dtype=np.float32)
        if w_prior is None
        else np.ascontiguousarray(w_prior, dtype=np.float32).reshape(d, 1)
    )
    W = np.repeat(w_p, k, axis=1)
    b = np.full(k, float(b_prior), dtype=np.float32)

    row_sq = np.einsum("ij,ij->i", X32, X32)
    if balanced:
        pos_mask = train_mask * (y32[:, None] >= 0.5)
        neg_mask = train_mask * (y32[:, None] < 0.5)
        n_pos_fold = np.maximum(1.0, np.sum(pos_mask, axis=0))
        n_neg_fold = np.maximum(1.0, np.sum(neg_mask, axis=0))
        sw = (np.where(y32[:, None] >= 0.5, 0.5 / n_pos_fold, 0.5 / n_neg_fold) * train_mask).astype(np.float32)
        sq_norm_mean = (row_sq @ sw) + 1.0
    else:
        sw = (train_mask * (1.0 / n_train)).astype(np.float32)
        sq_norm_mean = (row_sq @ train_mask) / n_train + 1.0

    reg_scale = np.float32(l2_reg) / n_train
    lipschitz = 0.25 * sq_norm_mean + reg_scale
    lr = (1.0 / np.maximum(lipschitz, 1e-6)).astype(np.float32)
    b_prior_f32 = np.float32(b_prior)

    V_W = W.copy()
    v_b = b.copy()
    t = 1.0

    for _ in range(max_iters):
        logits = X32 @ V_W + v_b
        np.clip(logits, -30.0, 30.0, out=logits)
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = (probs - y32[:, None]) * sw

        grad_W = (X32.T @ err) + (V_W - w_p) * reg_scale
        grad_b = np.sum(err, axis=0) + np.float32(0.1) * reg_scale * (v_b - b_prior_f32)

        W_next = V_W - grad_W * lr
        b_next = v_b - grad_b * lr

        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        beta = np.float32((t - 1.0) / t_next)

        V_W = W_next + beta * (W_next - W)
        v_b = b_next + beta * (b_next - b)
        W = W_next
        b = b_next
        t = t_next

        if float(np.max(np.sum(grad_W * grad_W, axis=0))) < 1e-10 and float(np.max(np.abs(grad_b))) < 1e-5:
            break

    val_logits = np.einsum("ij,ij->i", X32, W[:, fold_of_sample].T) + b[fold_of_sample]
    if low_margin is not None and high_margin is not None:
        val_probs = _sigmoid(val_logits)
        hi = val_probs >= float(high_margin)
        lo = val_probs <= float(low_margin)
        decisive = hi | lo
        min_decisive = max(k, int(math.ceil(float(min_decisive_coverage) * n)))
        if int(np.sum(decisive)) < min_decisive:
            return 0.0, 1.0
        cv_acc = float(np.mean((val_probs[decisive] >= 0.5) == y[decisive]))
        false_positives = int(np.sum(hi & (y == 0)))
        false_local_rate = false_positives / float(max(1, len(neg_idx)))
        return cv_acc, false_local_rate

    preds = (val_logits >= 0.0).astype(np.int32)
    correct = int(np.sum(preds == y))
    false_positives = int(np.sum((preds == 1) & (y == 0)))
    total_neg = len(neg_idx)

    cv_acc = correct / float(n)
    false_local_rate = false_positives / float(max(1, total_neg))
    return cv_acc, false_local_rate


def effective_cv_threshold(gate_id: str, base_cv_threshold: float) -> float:
    soft = SOFT_GATE_CV_THRESHOLDS.get(gate_id)
    if soft is not None:
        return min(base_cv_threshold, soft)
    return base_cv_threshold


def compute_model_fit(
    *,
    repo_key: str,
    all_rows: list[sqlite3.Row],
    rows: list[sqlite3.Row],
    existing: sqlite3.Row | None,
    rolling_acc: float,
    gate_id: str,
    feature_dim: int,
    min_samples: int,
    min_per_class: int,
    cv_threshold: float,
    max_false_local_rate: float,
    low_margin: float,
    high_margin: float,
    rolling_audit_min_acc: float,
    l2_reg: float,
    high_sample_min_samples: int,
    high_sample_cv_threshold: float,
    high_sample_max_false_local_rate: float,
) -> tuple[np.ndarray, float, int, float, float, str, int] | None:
    """Fit prior-anchored logistic regression + 5-fold CV and determine graduation state."""
    n_samples = len(rows)
    if n_samples == 0:
        return None

    existing_state = str(existing["state"]) if existing else STATE_SHADOW
    consecutive_misses = int(existing["consecutive_misses"]) if existing else 0
    if existing_state == STATE_TRIPPED:
        return None

    eff_l2 = float(l2_reg) * max(1.0, min(3.0, float(n_samples) / 100.0))

    unpack_fn = _facade_attr("_unpack_sample_rows", _unpack_sample_rows)
    fit_fn = _facade_attr("_fit_prior_anchored_logistic", _fit_prior_anchored_logistic)
    cv_fn = _facade_attr("_stratified_kfold_cv", _stratified_kfold_cv)

    X, y = unpack_fn(rows, feature_dim)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    # Use the multi-repo `__global__` prior for cold-start repos, but release
    # cross-repo anchoring once a repo has abundant balanced samples of its own
    # (>= high_sample_min_samples) so L2 shrinkage doesn't bias it toward other repos.
    use_global_prior = (
        repo_key != "__global__"
        and len(all_rows) >= min_per_class * 2
        and not (
            n_samples >= high_sample_min_samples
            and n_pos >= min_per_class
            and n_neg >= min_per_class
        )
    )
    w_global: np.ndarray | None = None
    b_global = 0.0
    if use_global_prior:
        X_all, y_all = unpack_fn(all_rows, feature_dim)
        if int(np.sum(y_all == 1)) >= 2 and int(np.sum(y_all == 0)) >= 2:
            eff_l2_global = float(l2_reg) * max(1.0, min(3.0, float(len(all_rows)) / 100.0))
            w_global, b_global = fit_fn(X_all, y_all, l2_reg=eff_l2_global)

    prior_w, prior_b = (w_global, b_global) if use_global_prior else (None, 0.0)

    w, b = fit_fn(
        X, y, l2_reg=eff_l2, w_prior=prior_w, b_prior=prior_b
    )

    cv_acc = 0.0
    false_local_rate = 1.0
    new_state = STATE_SHADOW

    if n_samples >= min_samples and n_pos >= min_per_class and n_neg >= min_per_class:
        # Multi-repo `__global__` anchors span heterogeneous repo feature distributions,
        # so evaluate decisive predictions at >=8% coverage (>=15% on single-repo gates).
        eff_min_cov = 0.08 if repo_key == "__global__" else 0.15
        cv_acc, false_local_rate = cv_fn(
            X,
            y,
            k=5,
            l2_reg=eff_l2,
            w_prior=prior_w,
            b_prior=prior_b,
            low_margin=low_margin,
            high_margin=high_margin,
            min_decisive_coverage=eff_min_cov,
            balanced=True,
        )
        eff_cv_threshold = effective_cv_threshold(gate_id, cv_threshold)
        high_sample_floor = max(high_sample_min_samples, min_samples * 4)
        high_sample_rolling_floor = max(0.90, rolling_audit_min_acc - 0.05)
        std_tier_ok = (
            cv_acc >= eff_cv_threshold
            and false_local_rate <= max_false_local_rate
            and rolling_acc >= rolling_audit_min_acc
        )
        high_sample_tier_ok = (
            n_samples >= high_sample_floor
            and cv_threshold <= 0.95
            and cv_acc >= high_sample_cv_threshold
            and false_local_rate <= min(high_sample_max_false_local_rate, max_false_local_rate)
            and consecutive_misses == 0
            and rolling_acc >= high_sample_rolling_floor
        )
        if std_tier_ok or high_sample_tier_ok:
            new_state = STATE_GRADUATED
    elif n_samples >= min_samples and n_pos == n_samples and n_neg == 0:
        # Unanimous positive history (e.g. stdout_compaction with 0 escalations):
        # graduate with 100% empirical accuracy; any future misses still trip/demote.
        cv_acc = 1.0
        false_local_rate = 0.0
        if rolling_acc >= rolling_audit_min_acc:
            new_state = STATE_GRADUATED
    elif n_samples >= min_samples and 0 < n_neg < min_per_class and n_pos > n_neg:
        # Near-unanimous positive history where stratified k-fold CV cannot populate
        # `min_per_class` negatives (e.g. `__global__` with 462 positive vs 1 negative).
        # Score empirically so CV/FLR reflect reality instead of stalling at 0.0 / 1.0,
        # and graduate only when empirical accuracy meets threshold and minority error
        # rate stays within `max_false_local_rate`.
        emp_acc = n_pos / float(n_samples)
        emp_flr = n_neg / float(n_samples)
        cv_acc = emp_acc
        false_local_rate = emp_flr
        eff_cv_threshold = effective_cv_threshold(gate_id, cv_threshold)
        if (
            emp_acc >= eff_cv_threshold
            and emp_flr <= max_false_local_rate
            and consecutive_misses == 0
            and rolling_acc >= rolling_audit_min_acc
        ):
            new_state = STATE_GRADUATED

    if new_state == STATE_SHADOW and cv_acc == 0.0 and false_local_rate == 1.0:
        # Populate honest SHADOW progress metrics before `min_samples` (or when L2 shrinkage
        # keeps a small repo's probabilities inside the abstain margin) without relaxing graduation.
        if min(n_pos, n_neg) >= 2:
            k_shadow = min(5, n_pos, n_neg)
            eff_min_cov = 0.08 if repo_key == "__global__" else 0.15
            sh_acc, sh_flr = cv_fn(
                X,
                y,
                k=k_shadow,
                l2_reg=eff_l2,
                w_prior=prior_w,
                b_prior=prior_b,
                low_margin=low_margin,
                high_margin=high_margin,
                min_decisive_coverage=eff_min_cov,
                balanced=True,
            )
            if sh_acc == 0.0 and sh_flr == 1.0:
                sh_acc, sh_flr = cv_fn(
                    X,
                    y,
                    k=k_shadow,
                    l2_reg=eff_l2,
                    w_prior=prior_w,
                    b_prior=prior_b,
                    balanced=True,
                )
            cv_acc = sh_acc
            false_local_rate = sh_flr
        elif n_samples >= 5 and (n_pos == n_samples or n_neg == n_samples):
            cv_acc = 1.0
            false_local_rate = 0.0
        elif n_samples >= 5 and min(n_pos, n_neg) == 1:
            eval_w, eval_b = (prior_w, float(prior_b)) if prior_w is not None else (w, float(b))
            eval_preds = ((X @ eval_w + eval_b) >= 0.0).astype(np.int32)
            cv_acc = float(np.mean(eval_preds == y))
            false_local_rate = int(np.sum((eval_preds == 1) & (y == 0))) / float(max(1, n_neg))

    return w, float(b), n_samples, float(cv_acc), float(false_local_rate), new_state, consecutive_misses


class SpinalReflexGateRetrainMixin:
    """Model fitting and batch/incremental retrain methods mixed into `SpinalReflexGate`."""

    def _effective_cv_threshold(self: Any, gate_id: str) -> float:
        return effective_cv_threshold(gate_id, self.cv_threshold)

    def _compute_model_fit(
        self: Any,
        repo_key: str,
        all_rows: list[sqlite3.Row],
        rows: list[sqlite3.Row],
        existing: sqlite3.Row | None,
        rolling_acc: float,
        gate_id: str = "",
    ) -> tuple[np.ndarray, float, int, float, float, str, int] | None:
        return compute_model_fit(
            repo_key=repo_key,
            all_rows=all_rows,
            rows=rows,
            existing=existing,
            rolling_acc=rolling_acc,
            gate_id=gate_id,
            feature_dim=self.feature_dim,
            min_samples=self.min_samples,
            min_per_class=self.min_per_class,
            cv_threshold=self.cv_threshold,
            max_false_local_rate=self.max_false_local_rate,
            low_margin=self.low_margin,
            high_margin=self.high_margin,
            rolling_audit_min_acc=self.rolling_audit_min_acc,
            l2_reg=self.l2_reg,
            high_sample_min_samples=self.high_sample_min_samples,
            high_sample_cv_threshold=self.high_sample_cv_threshold,
            high_sample_max_false_local_rate=self.high_sample_max_false_local_rate,
        )

    def _fit_and_persist_model_locked(
        self: Any,
        gate_id: str,
        repo_key: str,
        all_rows: list[sqlite3.Row],
        rows: list[sqlite3.Row],
        existing: sqlite3.Row | None,
        rolling_acc: float,
    ) -> None:
        computed = self._compute_model_fit(
            repo_key, all_rows, rows, existing, rolling_acc, gate_id=gate_id
        )
        if computed is not None:
            w, b_val, n_samples, cv_acc, false_local_rate, new_state, consecutive_misses = computed
            self._persist_computed_model_locked(
                gate_id, repo_key, w, b_val, n_samples, cv_acc, false_local_rate, new_state, consecutive_misses
            )

        # Auto-persist `__global__` baseline across all repos so unseen repos warm-start immediately
        if repo_key != "__global__" and len(all_rows) >= self.min_samples:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT state, consecutive_misses FROM reflex_models WHERE gate_id = ? AND repo_key = '__global__'",
                (gate_id,),
            )
            g_existing = cur.fetchone()
            g_rolling = self._rolling_audit_accuracy_locked(gate_id, "__global__")
            g_computed = self._compute_model_fit(
                "__global__", all_rows, all_rows, g_existing, g_rolling, gate_id=gate_id
            )
            if g_computed is not None:
                gw, gb, gn, gcv, gflr, gstate, gmiss = g_computed
                self._persist_computed_model_locked(
                    gate_id, "__global__", gw, gb, gn, gcv, gflr, gstate, gmiss
                )

    def retrain_eligible_shadow_gates(self: Any) -> list[tuple[str, str]]:
        """Retrain existing SHADOW models and untrained reflex_samples pairs eligible for graduation."""
        if self.read_only:
            return []
        promoted: list[tuple[str, str]] = []
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT gate_id, repo_key FROM reflex_models WHERE state = ? AND sample_count >= ?",
                (STATE_SHADOW, self.min_samples),
            )
            seen: set[tuple[str, str]] = set()
            candidates: list[tuple[str, str]] = []
            for r in cur.fetchall():
                pair = (str(r["gate_id"]), str(r["repo_key"]))
                if pair not in seen:
                    seen.add(pair)
                    candidates.append(pair)
            # Also discover untrained (gate_id, repo_key) pairs recorded with retrain=False
            cur.execute(
                """
                SELECT s.gate_id, s.repo_key
                FROM reflex_samples s
                LEFT JOIN reflex_models m
                  ON m.gate_id = s.gate_id AND m.repo_key = s.repo_key
                WHERE m.gate_id IS NULL
                GROUP BY s.gate_id, s.repo_key
                HAVING COUNT(*) >= ?
                """,
                (self.min_samples,),
            )
            for r in cur.fetchall():
                rk = str(r["repo_key"])
                if rk.startswith("subagent-") or _TEST_REPO_KEY_RE.match(rk):
                    continue
                pair = (str(r["gate_id"]), rk)
                if pair not in seen:
                    seen.add(pair)
                    candidates.append(pair)
            # Also discover gates with >= min_samples across all repos lacking a `__global__` model
            cur.execute(
                """
                SELECT s.gate_id
                FROM reflex_samples s
                LEFT JOIN reflex_models m
                  ON m.gate_id = s.gate_id AND m.repo_key = '__global__'
                WHERE m.gate_id IS NULL
                GROUP BY s.gate_id
                HAVING COUNT(*) >= ?
                """,
                (self.min_samples,),
            )
            for r in cur.fetchall():
                pair = (str(r["gate_id"]), "__global__")
                if pair not in seen:
                    seen.add(pair)
                    candidates.append(pair)
            for gate_id, repo_key in candidates:
                self._retrain_locked(gate_id, repo_key)
                cur.execute(
                    "SELECT state FROM reflex_models WHERE gate_id = ? AND repo_key = ?",
                    (gate_id, repo_key),
                )
                row = cur.fetchone()
                if row is not None and str(row["state"]) == STATE_GRADUATED:
                    promoted.append((gate_id, repo_key))
        return promoted

    def _retrain_locked(self: Any, gate_id: str, repo_key: str) -> None:
        """Retrain global prior (if needed) and repo-scoped gate with 5-fold CV check."""
        cur = self._conn.cursor()
        all_rows, repo_rows, existing, rolling_acc = self._fetch_retrain_snapshot_locked(cur, gate_id, repo_key)
        self._fit_and_persist_model_locked(gate_id, repo_key, all_rows, repo_rows, existing, rolling_acc)
