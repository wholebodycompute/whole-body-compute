"""Daily and 7-day rolling timeseries for the 4 Day-0 Efficiency Lift factors.

100% Free Open-Core module - zero dependencies on Pro-only modules.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable
from typing import Any

_ROLLING_WINDOW_PAST_SEC = 6 * 86400


def _day_epoch_utc(bucket_day: str) -> int:
    """Convert `YYYY-MM-DD` UTC day bucket to midnight UTC epoch seconds."""
    dt = datetime.datetime.strptime(bucket_day, "%Y-%m-%d").replace(
        tzinfo=datetime.timezone.utc
    )
    return int(dt.timestamp())


def _compute_factor_point(
    *,
    threads_n: int,
    steps_sum: int,
    in_tok_sum: int,
    mar_cnt: int,
    usd_sum: float,
    b_cost_step: float,
    b_tok_step: float,
    b_mar: float,
    b_usd: float,
) -> dict[str, float | int]:
    """Compute values and `% vs Day-0` deltas for all 4 Day-0 Efficiency Lift factors."""
    cost_per_step = round(usd_sum / max(1, steps_sum), 4) if steps_sum > 0 else 0.0
    tok_per_step = round(in_tok_sum / max(1, steps_sum), 0) if steps_sum > 0 else 0.0
    marathon_rate_pct = round((mar_cnt / max(1, threads_n)) * 100.0, 1)
    thread_usd = round(usd_sum / max(1, threads_n), 2)

    cost_delta = (
        round(((cost_per_step - b_cost_step) / b_cost_step) * 100.0, 1)
        if b_cost_step > 0
        else 0.0
    )
    tok_delta = (
        round(((tok_per_step - b_tok_step) / b_tok_step) * 100.0, 1)
        if b_tok_step > 0
        else 0.0
    )
    mar_pts = round(marathon_rate_pct - b_mar, 1)
    mar_delta = (
        round(((marathon_rate_pct - b_mar) / b_mar) * 100.0, 1)
        if b_mar > 0
        else mar_pts
    )
    usd_delta = (
        round(((thread_usd - b_usd) / b_usd) * 100.0, 1)
        if b_usd > 0
        else 0.0
    )
    return {
        "threads": threads_n,
        "steps": steps_sum,
        "cost_per_step": cost_per_step,
        "tok_per_step": tok_per_step,
        "marathon_rate_pct": marathon_rate_pct,
        "thread_usd": thread_usd,
        "cost_per_step_delta_pct": cost_delta,
        "tok_per_step_delta_pct": tok_delta,
        "marathon_rate_delta_pct": mar_delta,
        "marathon_rate_delta_pts": mar_pts,
        "thread_usd_delta_pct": usd_delta,
    }


def build_day0_daily_series(
    cohort: list[dict[str, Any]],
    *,
    b_cost_step: float,
    b_tok_step: float,
    b_mar: float,
    b_usd: float,
    thread_ts_fn: Callable[[dict[str, Any]], float],
    is_red_tight_fn: Callable[[dict[str, Any]], bool],
    thread_usd_fn: Callable[[dict[str, Any]], float],
    utc_day_fn: Callable[[float], str],
) -> list[dict[str, Any]]:
    """Aggregate substantive active threads into ordered daily + 7d-rolling factor points."""
    if not cohort:
        return []

    buckets: dict[str, dict[str, float | int]] = {}
    for row in cohort:
        ts = float(thread_ts_fn(row) or 0.0)
        if ts <= 0.0:
            continue
        day_key = utc_day_fn(ts)
        if not day_key or len(day_key) < 10:
            continue
        day_key = day_key[:10]
        agg = buckets.setdefault(
            day_key,
            {"threads": 0, "steps": 0, "in_tok": 0, "mar": 0, "usd": 0.0},
        )
        agg["threads"] = int(agg["threads"]) + 1
        agg["steps"] = int(agg["steps"]) + max(0, int(row.get("steps", 0) or 0))
        agg["in_tok"] = int(agg["in_tok"]) + max(
            0, int(row.get("actual_cumulative_input_tokens", 0) or 0)
        )
        if is_red_tight_fn(row):
            agg["mar"] = int(agg["mar"]) + 1
        agg["usd"] = float(agg["usd"]) + float(thread_usd_fn(row) or 0.0)

    if not buckets:
        return []

    ordered_days = sorted(buckets.keys())
    day_epochs = {d: _day_epoch_utc(d) for d in ordered_days}
    series: list[dict[str, Any]] = []

    for idx, day_key in enumerate(ordered_days):
        cur = buckets[day_key]
        daily_pt = _compute_factor_point(
            threads_n=int(cur["threads"]),
            steps_sum=int(cur["steps"]),
            in_tok_sum=int(cur["in_tok"]),
            mar_cnt=int(cur["mar"]),
            usd_sum=float(cur["usd"]),
            b_cost_step=b_cost_step,
            b_tok_step=b_tok_step,
            b_mar=b_mar,
            b_usd=b_usd,
        )

        cur_ep = day_epochs[day_key]
        win_start = cur_ep - _ROLLING_WINDOW_PAST_SEC
        r_th = r_steps = r_tok = r_mar = 0
        r_usd = 0.0
        for j in range(idx, -1, -1):
            prev_day = ordered_days[j]
            if day_epochs[prev_day] < win_start:
                break
            prev = buckets[prev_day]
            r_th += int(prev["threads"])
            r_steps += int(prev["steps"])
            r_tok += int(prev["in_tok"])
            r_mar += int(prev["mar"])
            r_usd += float(prev["usd"])

        rolling_pt = _compute_factor_point(
            threads_n=r_th,
            steps_sum=r_steps,
            in_tok_sum=r_tok,
            mar_cnt=r_mar,
            usd_sum=r_usd,
            b_cost_step=b_cost_step,
            b_tok_step=b_tok_step,
            b_mar=b_mar,
            b_usd=b_usd,
        )
        series.append(
            {
                "bucket": day_key,
                **daily_pt,
                "rolling_7d": rolling_pt,
            }
        )

    return series


__all__ = ["build_day0_daily_series"]
