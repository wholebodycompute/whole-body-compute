"""Empirical subscription quota calibration & per-thread quota estimation engine.

Fits non-negative token-bucket weights `(alpha_uncached_in, alpha_cw, alpha_cr, alpha_out)`
and effective window capacities from automated bookend quota probes, persists them to
`~/.whole_body_compute/finops/subscription_calibration.json`, and projects per-thread
`5h %`, `weekly %`, `real_sub_usd`, `% saved w/ WBC`, and `threads/window` runway.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from whole_body_compute.finops.subscription_roi_math import (
    DEFAULT_SUBSCRIPTION_PLANS,
    SubscriptionPlanQuotaSpec,
)
from whole_body_compute.finops.universal_spend import resolve_wbc_finops_dir
from whole_body_compute.proxy.pricing import lookup_proxy_model_pricing

CALIBRATION_SCHEMA_VERSION = 1
WEEKS_PER_MONTH = 4.333

DEFAULT_BUCKET_WEIGHTS: dict[str, float] = {
    "uncached_input": 1.0,
    "cache_write": 1.25,
    "cache_read": 0.10,
    "output": 5.0,
}

PLAN_ID_ALIASES: dict[str, str] = {
    "claude_pro": "claude_pro_20",
    "claude_pro_20": "claude_pro_20",
    "claude_max_5x": "claude_max_5x_100",
    "claude_max_5x_100": "claude_max_5x_100",
    "claude_max_20x": "claude_max_20x_200",
    "claude_max_20x_200": "claude_max_20x_200",
    "xai_supergrok": "xai_supergrok_30",
    "xai_supergrok_30": "xai_supergrok_30",
    "supergrok": "xai_supergrok_30",
    "grok_30": "xai_supergrok_30",
    "google_ai_ultra_5x": "google_ai_ultra_5x_100",
    "google_ai_ultra_5x_100": "google_ai_ultra_5x_100",
    "google_ai_ultra_20x": "google_ai_ultra_20x_200",
    "google_ai_ultra_20x_200": "google_ai_ultra_20x_200",
    "google_ai_ai_ultra_20x": "google_ai_ultra_20x_200",
    "chatgpt_business_codex_30": "chatgpt_business_codex_30",
    "chatgpt_pro_codex_200": "chatgpt_pro_codex_200",
}

HARNESS_DEFAULT_PLAN_ID: dict[str, str] = {
    "claude_code": "claude_pro_20",
    "claude": "claude_pro_20",
    "grok_build": "xai_supergrok_30",
    "grok": "xai_supergrok_30",
    "grok_bot": "xai_supergrok_30",
    "antigravity": "google_ai_ultra_20x_200",
    "agy": "google_ai_ultra_20x_200",
    "codex": "chatgpt_pro_codex_200",
}


@dataclass(frozen=True)
class QuotaCalibrationProfile:
    """Empirical token-bucket-to-quota-% calibration parameters for one plan."""

    plan_id: str
    plan_label: str
    harness: str
    monthly_usd: float
    weekly_only: bool
    alpha_uncached_in: float
    alpha_cw: float
    alpha_cr: float
    alpha_out: float
    cap_5h_units: float | None
    cap_weekly_units: float
    api_equiv_usd_per_1pct_5h: float | None
    api_equiv_usd_per_1pct_weekly: float
    observations_count: int = 0
    calibrated: bool = False
    updated_at: str | None = None
    source: str = "default_prior"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_plan_spec(plan_id: str | None = None, *, harness: str | None = None) -> SubscriptionPlanQuotaSpec:
    """Resolve a canonical `SubscriptionPlanQuotaSpec` from a plan ID/alias or harness."""
    if plan_id:
        norm = plan_id.strip().lower().replace("-", "_")
        canonical = PLAN_ID_ALIASES.get(norm, norm)
        if canonical in DEFAULT_SUBSCRIPTION_PLANS:
            return DEFAULT_SUBSCRIPTION_PLANS[canonical]
    if harness:
        mapped = HARNESS_DEFAULT_PLAN_ID.get(harness.strip().lower().replace("-", "_"))
        if mapped and mapped in DEFAULT_SUBSCRIPTION_PLANS:
            return DEFAULT_SUBSCRIPTION_PLANS[mapped]
    return DEFAULT_SUBSCRIPTION_PLANS["claude_pro_20"]


def resolve_calibration_path(path: Path | str | None = None) -> Path:
    return Path(path) if path is not None else resolve_wbc_finops_dir() / "subscription_calibration.json"


def default_profile_for_plan(plan: SubscriptionPlanQuotaSpec | str) -> QuotaCalibrationProfile:
    """Build an uncalibrated prior profile from static `SubscriptionPlanQuotaSpec` estimates."""
    spec = resolve_plan_spec(plan) if isinstance(plan, str) else plan
    weekly_only = spec.cap_5h_api_equiv_usd <= 0.0
    usd_per_m = 3.0  # ~$3 / 1M weighted units nominal conversion
    cap_5h_usd = None if weekly_only else float(spec.cap_5h_api_equiv_usd)
    cap_wk_usd = max(1.0, float(spec.cap_weekly_api_equiv_usd))
    return QuotaCalibrationProfile(
        plan_id=spec.plan_id,
        plan_label=spec.plan_label,
        harness=spec.harness,
        monthly_usd=float(spec.monthly_usd),
        weekly_only=weekly_only,
        alpha_uncached_in=DEFAULT_BUCKET_WEIGHTS["uncached_input"],
        alpha_cw=DEFAULT_BUCKET_WEIGHTS["cache_write"],
        alpha_cr=DEFAULT_BUCKET_WEIGHTS["cache_read"],
        alpha_out=DEFAULT_BUCKET_WEIGHTS["output"],
        cap_5h_units=None if cap_5h_usd is None else round((cap_5h_usd / usd_per_m) * 1e6, 2),
        cap_weekly_units=round((cap_wk_usd / usd_per_m) * 1e6, 2),
        api_equiv_usd_per_1pct_5h=None if cap_5h_usd is None else round(cap_5h_usd / 100.0, 6),
        api_equiv_usd_per_1pct_weekly=round(cap_wk_usd / 100.0, 6),
    )


def weighted_token_units(
    *,
    uncached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    output_tokens: int = 0,
    alpha_uncached_in: float = 1.0,
    alpha_cw: float = 1.25,
    alpha_cr: float = 0.10,
    alpha_out: float = 5.0,
) -> float:
    """Compute weighted quota-consumption units from raw token buckets."""
    return (
        max(0.0, float(uncached_input_tokens)) * max(0.0, float(alpha_uncached_in))
        + max(0.0, float(cache_write_tokens)) * max(0.0, float(alpha_cw))
        + max(0.0, float(cache_read_tokens)) * max(0.0, float(alpha_cr))
        + max(0.0, float(output_tokens)) * max(0.0, float(alpha_out))
    )


def fit_nnls_weights(
    matrix_x: Sequence[Sequence[float]],
    target_y: Sequence[float],
    *,
    ridge_lambda: float = 1e-6,
    prior_weights: Sequence[float] | None = None,
    max_iter: int = 400,
    tol: float = 1e-9,
) -> list[float]:
    """Solve `min_{w >= 0} ||Xw - y||^2 + lambda ||w - w0||^2` via coordinate descent."""
    n_rows = len(matrix_x)
    if n_rows == 0 or len(target_y) != n_rows:
        return [0.0] * (len(matrix_x[0]) if n_rows > 0 else 0)
    n_cols = len(matrix_x[0])
    w0 = list(prior_weights) if prior_weights is not None else [0.0] * n_cols
    w = [max(0.0, float(v)) for v in w0]
    res = [float(target_y[i]) - sum(matrix_x[i][j] * w[j] for j in range(n_cols)) for i in range(n_rows)]
    norms = [sum(matrix_x[i][j] * matrix_x[i][j] for i in range(n_rows)) + ridge_lambda for j in range(n_cols)]

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(n_cols):
            if norms[j] <= 0.0:
                continue
            dot = sum(matrix_x[i][j] * res[i] for i in range(n_rows))
            new_wj = max(0.0, (dot + norms[j] * w[j] - ridge_lambda * (w[j] - w0[j])) / norms[j])
            delta = new_wj - w[j]
            if delta:
                for i in range(n_rows):
                    res[i] -= matrix_x[i][j] * delta
                w[j] = new_wj
                max_delta = max(max_delta, abs(delta))
        if max_delta < tol:
            break
    return w


def _obs_buckets(obs: Mapping[str, Any]) -> tuple[float, float, float, float]:
    return (
        max(0.0, float(obs.get("uncached_input_tokens") or obs.get("uncached_in") or 0.0)),
        max(0.0, float(obs.get("cache_write_tokens") or obs.get("cache_write") or 0.0)),
        max(0.0, float(obs.get("cache_read_tokens") or obs.get("cache_read") or 0.0)),
        max(0.0, float(obs.get("output_tokens") or obs.get("output_tok") or 0.0)),
    )


def _fit_window_cap(
    observations: Sequence[Mapping[str, Any]],
    delta_key: str,
    prior_units: float,
    prior_usd_1pct: float,
    alphas: tuple[float, float, float, float],
) -> tuple[float, float, int]:
    total_units = total_pct = total_usd = 0.0
    count = 0
    for obs in observations:
        delta = obs.get(delta_key)
        if delta is None or float(delta) <= 0.0:
            continue
        u_in, cw, cr, out = _obs_buckets(obs)
        units = weighted_token_units(
            uncached_input_tokens=int(u_in), cache_write_tokens=int(cw),
            cache_read_tokens=int(cr), output_tokens=int(out),
            alpha_uncached_in=alphas[0], alpha_cw=alphas[1], alpha_cr=alphas[2], alpha_out=alphas[3],
        )
        if units > 0.0:
            total_units += units
            total_pct += float(delta)
            total_usd += max(0.0, float(obs.get("api_equiv_usd") or 0.0))
            count += 1
    if not count or total_pct <= 0.0:
        return prior_units, prior_usd_1pct, 0
    return round((total_units / total_pct) * 100.0, 2), round((total_usd / total_pct) if total_usd > 0 else prior_usd_1pct, 6), count


def fit_calibration_profile(
    plan_id: str,
    observations: Sequence[Mapping[str, Any]],
    *,
    now_iso: str | None = None,
) -> QuotaCalibrationProfile:
    """Fit a `QuotaCalibrationProfile` from empirical bookend observations using NNLS."""
    base = default_profile_for_plan(resolve_plan_spec(plan_id))
    if not observations:
        return base

    rows_5h_x: list[list[float]] = []
    rows_5h_y: list[float] = []
    rows_7d_x: list[list[float]] = []
    rows_7d_y: list[float] = []
    for obs in observations:
        u_in, cw, cr, out = _obs_buckets(obs)
        if (u_in + cw + cr + out) <= 0.0:
            continue
        feat = [u_in / 1e6, cw / 1e6, cr / 1e6, out / 1e6]
        d5 = obs.get("delta_5h_pct")
        if (not base.weekly_only) and d5 is not None and float(d5) > 0.0:
            rows_5h_x.append(feat)
            rows_5h_y.append(float(d5))
        d7 = obs.get("delta_7d_pct")
        if d7 is not None and float(d7) > 0.0:
            rows_7d_x.append(feat)
            rows_7d_y.append(float(d7))

    # Never mix 5h % and 7d % targets in the same regression vector (1% 7d is ~3.5-5x larger).
    if (not base.weekly_only) and len(rows_5h_x) >= 4:
        rows_x, rows_y = rows_5h_x, rows_5h_y
    elif len(rows_7d_x) >= 4:
        rows_x, rows_y = rows_7d_x, rows_7d_y
    else:
        rows_x, rows_y = [], []

    alphas = (base.alpha_uncached_in, base.alpha_cw, base.alpha_cr, base.alpha_out)
    if len(rows_x) >= 4:
        prior_vec = list(alphas)
        # Re-parameterize by prior weights so all 4 columns have balanced scale and
        # unobserved buckets (e.g. cw=0) remain anchored to their prior ratio.
        scaled_x = [[r[j] * prior_vec[j] for j in range(4)] for r in rows_x]
        mean_y = sum(rows_y) / len(rows_y)
        mean_p = sum(sum(r) for r in scaled_x) / len(scaled_x)
        scale0 = (mean_y / mean_p) if mean_p > 0.0 else 1.0
        col_norms = [sum(r[j] * r[j] for r in scaled_x) for j in range(4)]
        active_norms = [c for c in col_norms if c > 0.0]
        mean_norm = (sum(active_norms) / len(active_norms)) if active_norms else 1.0
        adaptive_ridge = max(1e-3, (0.25 * mean_norm) / max(1.0, len(rows_x) / 4.0))
        fitted_mult = fit_nnls_weights(
            scaled_x,
            rows_y,
            ridge_lambda=adaptive_ridge,
            prior_weights=[scale0] * 4,
        )
        fitted = [fitted_mult[j] * prior_vec[j] for j in range(4)]
        norm = fitted[0] if fitted[0] > 1e-9 else (sum(fitted) / sum(prior_vec) if sum(fitted) > 1e-9 else 0.0)
        if norm > 0.0:
            raw_alphas = [max(0.0, v / norm) for v in fitted]
            if raw_alphas[0] > 0.0:
                raw_alphas[2] = max(raw_alphas[2], 0.02 * raw_alphas[0])
            alphas = tuple(round(v, 4) for v in raw_alphas)  # type: ignore[assignment]

    cap_5h_units, usd_1pct_5h, c5 = (None, None, 0)
    if not base.weekly_only and base.cap_5h_units is not None and base.api_equiv_usd_per_1pct_5h is not None:
        cap_5h_units, usd_1pct_5h, c5 = _fit_window_cap(
            observations, "delta_5h_pct", base.cap_5h_units, base.api_equiv_usd_per_1pct_5h, alphas
        )
    cap_wk_units, usd_1pct_wk, c7 = _fit_window_cap(
        observations, "delta_7d_pct", base.cap_weekly_units, base.api_equiv_usd_per_1pct_weekly, alphas
    )
    obs_used = max(c5, c7)
    source = "empirical_nnls" if len(rows_x) >= 4 else ("empirical_ratio" if obs_used > 0 else "default_prior")
    ts = now_iso or dt.datetime.now(tz=dt.timezone.utc).isoformat()
    return QuotaCalibrationProfile(
        plan_id=base.plan_id, plan_label=base.plan_label, harness=base.harness,
        monthly_usd=base.monthly_usd, weekly_only=base.weekly_only,
        alpha_uncached_in=alphas[0], alpha_cw=alphas[1], alpha_cr=alphas[2], alpha_out=alphas[3],
        cap_5h_units=cap_5h_units, cap_weekly_units=cap_wk_units,
        api_equiv_usd_per_1pct_5h=usd_1pct_5h, api_equiv_usd_per_1pct_weekly=usd_1pct_wk,
        observations_count=len(observations), calibrated=obs_used > 0,
        updated_at=ts if obs_used > 0 else None, source=source,
    )


def _empty_store() -> dict[str, Any]:
    return {"schema_version": CALIBRATION_SCHEMA_VERSION, "profiles": {}, "observations": {}, "last_probes": {}}


def load_calibration_store(path: Path | str | None = None) -> dict[str, Any]:
    """Load `subscription_calibration.json` safely, returning an empty store if missing."""
    resolved = resolve_calibration_path(path)
    if not resolved.is_file():
        return _empty_store()
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _empty_store()
        data.setdefault("schema_version", CALIBRATION_SCHEMA_VERSION)
        data.setdefault("profiles", {})
        data.setdefault("observations", {})
        data.setdefault("last_probes", {})
        return data
    except (OSError, ValueError):
        return _empty_store()


def save_calibration_store(store: Mapping[str, Any], path: Path | str | None = None) -> Path:
    """Atomically persist `subscription_calibration.json`."""
    resolved = resolve_calibration_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sub_cal_", suffix=".json", dir=str(resolved.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(dict(store), fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, resolved)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return resolved


def get_calibration_profile(
    plan_id: str | None = None, *, harness: str | None = None, path: Path | str | None = None
) -> QuotaCalibrationProfile:
    """Return the persisted calibrated profile for a plan, or its default prior."""
    spec = resolve_plan_spec(plan_id, harness=harness)
    raw = (load_calibration_store(path).get("profiles") or {}).get(spec.plan_id)
    if isinstance(raw, dict):
        try:
            return QuotaCalibrationProfile(**raw)
        except TypeError:
            pass
    return default_profile_for_plan(spec)


def _parse_iso_dt(value: Any) -> dt.datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def _same_reset_window(val_a: Any, val_b: Any, *, tolerance_s: float) -> bool:
    """Return True if two reset timestamps match within `tolerance_s` (handles countdown drift)."""
    if not (val_a and val_b):
        return False
    sa, sb = str(val_a).strip(), str(val_b).strip()
    if "".join(sa.lower().split()) == "".join(sb.lower().split()):
        return True
    da, db = _parse_iso_dt(sa), _parse_iso_dt(sb)
    if da is None or db is None:
        return False
    return abs((db - da).total_seconds()) <= tolerance_s


def _same_weekly_window(prev: Mapping[str, Any], cur: Mapping[str, Any]) -> bool:
    """Return True if two probes fall in the same 7-day quota window.

    Handles day-granularity countdown truncation (e.g. 'in 4 days' -> 'in 3 days',
    which shifts `resets_7d_at` by up to ~24h within the same window) while rejecting
    actual weekly resets (+7d jump, crossing prev reset timestamp, or % decrease).
    """
    r7_prev, r7_cur = prev.get("resets_7d_at"), cur.get("resets_7d_at")
    if _same_reset_window(r7_cur, r7_prev, tolerance_s=3900.0):
        return True
    dt_prev, dt_cur = _parse_iso_dt(r7_prev), _parse_iso_dt(r7_cur)
    if dt_prev is None or dt_cur is None:
        return False
    if abs((dt_cur - dt_prev).total_seconds()) > 26.0 * 3600.0:
        return False
    u7_prev, u7_cur = prev.get("used_7d_pct"), cur.get("used_7d_pct")
    if u7_prev is None or u7_cur is None or float(u7_cur) < float(u7_prev):
        return False
    probed_cur = _parse_iso_dt(cur.get("probed_at"))
    return not (probed_cur is not None and probed_cur >= dt_prev)


def record_live_probe_snapshot(
    harness: str,
    probe: Mapping[str, Any],
    *,
    plan_id: str | None = None,
    metered_buckets: Mapping[str, Any] | None = None,
    path: Path | str | None = None,
    now_iso: str | None = None,
) -> dict[str, Any]:
    """Persist the latest 0-token quota probe and passively auto-calibrate when window deltas accrue.

    If a prior probe exists in the same reset window (`resets_5h_at` / `resets_7d_at`),
    `used_pct` increased, and `metered_buckets` provides positive token/USD usage since
    the prior probe, an empirical observation is appended and the plan profile is refitted.
    """
    spec = resolve_plan_spec(plan_id, harness=harness)
    store = load_calibration_store(path)
    last_probes = store.setdefault("last_probes", {})
    prev = last_probes.get(spec.plan_id) if isinstance(last_probes.get(spec.plan_id), dict) else None

    ts = now_iso or dt.datetime.now(tz=dt.timezone.utc).isoformat()
    resets_5h = (
        probe.get("resets_5h_at")
        if "resets_5h_at" in probe
        else (None if spec.cap_5h_api_equiv_usd <= 0.0 else probe.get("resets_at"))
    )
    snapshot: dict[str, Any] = {
        "plan_id": spec.plan_id,
        "harness": harness,
        "ok": bool(probe.get("ok", True)),
        "used_5h_pct": probe.get("used_5h_pct"),
        "used_7d_pct": probe.get("used_7d_pct"),
        "resets_5h_at": resets_5h,
        "resets_7d_at": probe.get("resets_7d_at"),
        "precision_step": probe.get("precision_step"),
        "source": probe.get("source"),
        "probed_at": ts,
    }
    if isinstance(probe.get("pools"), Mapping) and probe.get("pools"):
        snapshot["pools"] = dict(probe["pools"])

    auto_calibrated = False
    if prev and snapshot["ok"] and prev.get("ok") and metered_buckets:
        same_5h = _same_reset_window(snapshot["resets_5h_at"], prev.get("resets_5h_at"), tolerance_s=300.0)
        same_7d = _same_weekly_window(prev, snapshot)
        d5 = (
            round(float(snapshot["used_5h_pct"]) - float(prev["used_5h_pct"]), 4)
            if same_5h and snapshot["used_5h_pct"] is not None and prev.get("used_5h_pct") is not None
            else 0.0
        )
        d7 = (
            round(float(snapshot["used_7d_pct"]) - float(prev["used_7d_pct"]), 4)
            if same_7d and snapshot["used_7d_pct"] is not None and prev.get("used_7d_pct") is not None
            else 0.0
        )
        u_in, cw, cr, out = _obs_buckets(metered_buckets)
        api_usd = max(0.0, float(metered_buckets.get("api_equiv_usd") or 0.0))
        if (d5 > 0.0 or d7 > 0.0) and ((u_in + cw + cr + out) > 0.0 or api_usd > 0.0):
            obs_entry: dict[str, Any] = {
                "delta_5h_pct": d5 if d5 > 0.0 else None,
                "delta_7d_pct": d7 if d7 > 0.0 else None,
                "uncached_input_tokens": int(u_in),
                "cache_write_tokens": int(cw),
                "cache_read_tokens": int(cr),
                "output_tokens": int(out),
                "api_equiv_usd": api_usd,
                "source": "passive_probe_delta",
                "recorded_at": ts,
            }
            if isinstance(metered_buckets.get("pool"), str):
                obs_entry["pool"] = metered_buckets["pool"]
            if isinstance(metered_buckets.get("by_model"), Mapping) and metered_buckets["by_model"]:
                obs_entry["by_model"] = dict(metered_buckets["by_model"])
            obs_map = store.setdefault("observations", {})
            plan_obs = [*list(obs_map.get(spec.plan_id) or []), obs_entry]
            obs_map[spec.plan_id] = plan_obs
            fitted = fit_calibration_profile(spec.plan_id, plan_obs, now_iso=ts)
            store.setdefault("profiles", {})[spec.plan_id] = fitted.to_dict()
            auto_calibrated = True

    if snapshot["ok"]:
        last_probes[spec.plan_id] = snapshot
        save_calibration_store(store, path)
    return {
        "plan_id": spec.plan_id,
        "snapshot": snapshot,
        "auto_calibrated": auto_calibrated,
        "profile": (store.get("profiles") or {}).get(spec.plan_id),
    }


def record_calibration_observation(
    plan_id: str, observation: Mapping[str, Any], *, path: Path | str | None = None
) -> QuotaCalibrationProfile:
    """Append an empirical probe observation, refit the plan profile, and persist."""
    spec = resolve_plan_spec(plan_id)
    store = load_calibration_store(path)
    obs_map = store.setdefault("observations", {})
    entry = dict(observation)
    entry.setdefault("recorded_at", dt.datetime.now(tz=dt.timezone.utc).isoformat())
    plan_obs = [*list(obs_map.get(spec.plan_id) or []), entry]
    obs_map[spec.plan_id] = plan_obs
    profile = fit_calibration_profile(spec.plan_id, plan_obs)
    store.setdefault("profiles", {})[spec.plan_id] = profile.to_dict()
    save_calibration_store(store, path)
    return profile


def _pct_from_units_or_usd(
    prof: QuotaCalibrationProfile, u_in: int, cw: int, cr: int, out: int, api_usd: float | None
) -> tuple[float | None, float]:
    # Prefer api_equiv_usd whenever available: it already accounts for per-model pricing
    # tiers (e.g., flash-lite vs helium vs neon vs carbon, or haiku vs sonnet vs opus)
    # and >200K prompt cliffs, whereas raw unweighted token units treat all models equally.
    if api_usd is not None and api_usd > 0.0:
        q_wk = float(api_usd) / prof.api_equiv_usd_per_1pct_weekly if prof.api_equiv_usd_per_1pct_weekly > 0.0 else 0.0
        q_5h = (
            None
            if (prof.weekly_only or not prof.api_equiv_usd_per_1pct_5h)
            else float(api_usd) / prof.api_equiv_usd_per_1pct_5h
        )
        return q_5h, q_wk
    if (u_in + cw + cr + out) > 0:
        units = weighted_token_units(
            uncached_input_tokens=u_in, cache_write_tokens=cw, cache_read_tokens=cr, output_tokens=out,
            alpha_uncached_in=prof.alpha_uncached_in, alpha_cw=prof.alpha_cw,
            alpha_cr=prof.alpha_cr, alpha_out=prof.alpha_out,
        )
        q_wk = (units / prof.cap_weekly_units) * 100.0 if prof.cap_weekly_units > 0.0 else 0.0
        q_5h = None if (prof.weekly_only or not prof.cap_5h_units) else (units / prof.cap_5h_units) * 100.0
        return q_5h, q_wk
    return (None if prof.weekly_only else 0.0), 0.0


def estimate_thread_subscription_quota(
    *,
    plan_id: str | None = None,
    harness: str | None = None,
    model: str | None = None,
    profile: QuotaCalibrationProfile | None = None,
    calibration_path: Path | str | None = None,
    uncached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    output_tokens: int = 0,
    api_equiv_usd: float | None = None,
    saved_api_equiv_usd: float = 0.0,
    saved_uncached_input_tokens: int = 0,
    saved_cache_write_tokens: int = 0,
    saved_cache_read_tokens: int = 0,
    saved_output_tokens: int = 0,
    next_msg_prompt_tokens: int = 0,
    next_msg_output_tokens: int = 1200,
) -> dict[str, Any]:
    """Estimate per-thread quota %, WBC savings %, real subscription $, and window runway."""
    prof = profile or get_calibration_profile(plan_id, harness=harness, path=calibration_path)
    q_5h, q_wk = _pct_from_units_or_usd(
        prof, uncached_input_tokens, cache_write_tokens, cache_read_tokens, output_tokens, api_equiv_usd
    )
    s_5h, s_wk = _pct_from_units_or_usd(
        prof, saved_uncached_input_tokens, saved_cache_write_tokens,
        saved_cache_read_tokens, saved_output_tokens, saved_api_equiv_usd,
    )
    next_out = next_msg_output_tokens if next_msg_prompt_tokens > 0 else 0
    next_api_usd: float | None = None
    if next_msg_prompt_tokens > 0 and model:
        _, _, cr_p, out_p = lookup_proxy_model_pricing(model, prompt_tokens=next_msg_prompt_tokens)
        next_api_usd = (next_msg_prompt_tokens * cr_p + next_out * out_p) / 1_000_000.0
    next_5h, next_wk = _pct_from_units_or_usd(
        prof, 0, 0, next_msg_prompt_tokens, next_out, next_api_usd
    )
    real_sub_usd = (q_wk / 100.0) * (prof.monthly_usd / WEEKS_PER_MONTH)
    denom_window = q_wk if prof.weekly_only else (q_5h or 0.0)
    return {
        "quota_5h_pct": None if q_5h is None else round(q_5h, 3),
        "quota_weekly_pct": round(q_wk, 3),
        "saved_quota_5h_pct": None if s_5h is None else round(s_5h, 3),
        "saved_quota_weekly_pct": round(s_wk, 3),
        "real_sub_usd": round(real_sub_usd, 4),
        "next_msg_quota_5h_pct": None if next_5h is None else round(next_5h, 3),
        "next_msg_quota_weekly_pct": round(next_wk, 3),
        "threads_per_window_est": round(100.0 / denom_window, 1) if denom_window > 0.0 else None,
        "quota_calibrated": bool(prof.calibrated),
        "plan_id": prof.plan_id,
        "plan_label": prof.plan_label,
        "monthly_usd": prof.monthly_usd,
        "cap_source": prof.source,
    }


__all__ = [
    "CALIBRATION_SCHEMA_VERSION",
    "DEFAULT_BUCKET_WEIGHTS",
    "HARNESS_DEFAULT_PLAN_ID",
    "PLAN_ID_ALIASES",
    "WEEKS_PER_MONTH",
    "QuotaCalibrationProfile",
    "default_profile_for_plan",
    "estimate_thread_subscription_quota",
    "fit_calibration_profile",
    "fit_nnls_weights",
    "get_calibration_profile",
    "load_calibration_store",
    "record_calibration_observation",
    "record_live_probe_snapshot",
    "resolve_calibration_path",
    "resolve_plan_spec",
    "save_calibration_store",
    "weighted_token_units",
]
