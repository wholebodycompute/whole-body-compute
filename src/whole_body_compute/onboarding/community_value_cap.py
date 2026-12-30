# ruff: noqa: BLE001
"""Unified Community `$60/mo` Value-Metered Free Tier (`community_value_cap`).

Replaces fragmented daily/monthly count caps with a single value-based allowance.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

COMMUNITY_MONTHLY_VALUE_CAP_USD = 60.0
COMMUNITY_MONTHLY_NUDGE_USD = 48.0
DIRECT_SAVINGS_USD_PER_1M_TOKENS = 3.0
DEFAULT_COMPILER_BUNDLE_VALUE_USD = 5.0

FREE_FOREVER_EVENT_TYPES: frozenset[str] = frozenset({
    "silicon_offload", "local_metal_scout", "scout_path_cache_served", "symbol_where_served",
    "local_smoke_offload", "local_qa_loop", "eyes_foveal_dom", "hands_ax_act", "ears",
    "anti_cheat_guard", "secret_redaction", "em_dash_auto_heal", "doctor", "begin",
    "audit_spend", "audit-spend",
})

FREE_FOREVER_FEATURES: frozenset[str] = frozenset({
    "silicon_offload", "unlimited_silicon_offload",
    "anti_cheat_guard", "unlimited_anti_cheat_guard", "em_dash_auto_heal",
})

METERED_VALUE_CAP_FEATURES: tuple[str, ...] = (
    "bbb_interception", "unlimited_bbb", "context_flush", "glymphatic_flush",
    "snowball_guard", "proxy_cache", "pal_skill_export", "unlimited_pal_skill_export",
    "code_lowering", "unlimited_code_lowering",
)

_COMPILER_FEATURES: frozenset[str] = frozenset({
    "pal_skill_export", "unlimited_pal_skill_export", "code_lowering", "unlimited_code_lowering",
})
_UNLIMITED_PRO_ALIASES: frozenset[str] = frozenset({
    "unlimited_bbb", "unlimited_pal_skill_export", "unlimited_code_lowering",
})

_DEFAULT_PRO_CHECKOUT_URL = "https://wholebodycompute.com/checkout/pro"


def _coerce_local_datetime(now: datetime.datetime | datetime.date | float | None = None) -> datetime.datetime:
    if now is None:
        return datetime.datetime.now().astimezone()
    if isinstance(now, datetime.datetime):
        return now.astimezone() if now.tzinfo is not None else now
    if isinstance(now, datetime.date):
        return datetime.datetime.combine(now, datetime.time.min)
    return datetime.datetime.fromtimestamp(float(now)).astimezone()


def current_month_key(now: datetime.datetime | datetime.date | float | None = None) -> str:
    """Return local calendar month key formatted as `YYYY-MM`."""
    dt = _coerce_local_datetime(now)
    return f"{dt.year:04d}-{dt.month:02d}"


def next_month_reset_label(now: datetime.datetime | datetime.date | float | None = None) -> str:
    """Return a concise local reset label for the first day of the next month (e.g., `Jan 1`)."""
    dt = _coerce_local_datetime(now)
    nxt = datetime.date(dt.year + 1, 1, 1) if dt.month == 12 else datetime.date(dt.year, dt.month + 1, 1)
    return f"{nxt.strftime('%b')} {nxt.day}"


def _month_bounds_epoch(month_key: str | None = None) -> tuple[float, float]:
    """Return `[start_ts, end_ts)` local-time unix timestamps for `month_key` (`YYYY-MM`)."""
    key = month_key or current_month_key()
    year_s, month_s = key.split("-", 1)
    year, month = int(year_s), int(month_s)
    start_dt = datetime.datetime(year, month, 1, 0, 0, 0)
    if month == 12:
        end_dt = datetime.datetime(year + 1, 1, 1, 0, 0, 0)
    else:
        end_dt = datetime.datetime(year, month + 1, 1, 0, 0, 0)
    return start_dt.timestamp(), end_dt.timestamp()


def estimate_metered_event_usd(tokens_saved: int, event_type: str = "") -> float:
    """Estimate metered direct-savings USD for a ledger event (`$0` for Free Forever events)."""
    ev = str(event_type or "").strip().lower()
    if ev in FREE_FOREVER_EVENT_TYPES:
        return 0.0
    toks = int(tokens_saved or 0)
    if toks <= 0:
        return 0.0
    return round(toks * (DIRECT_SAVINGS_USD_PER_1M_TOKENS / 1_000_000.0), 6)


def estimate_compiler_bundle_usd(measured_monthly_usd: float | None = None) -> float:
    """Estimate value of a compiled Hey Pal / `body lower` workflow bundle."""
    if measured_monthly_usd is None or float(measured_monthly_usd) <= 0.0:
        return DEFAULT_COMPILER_BUNDLE_VALUE_USD
    return round(min(15.0, max(2.50, float(measured_monthly_usd) / 10.0)), 2)


def reconcile_month_usd_from_sqlite(
    db_path: Path | None = None,
    month_key: str | None = None,
) -> float:
    """Sum metered monthly USD saved across shield, proxy, and compiler SQLite ledgers."""
    try:
        from whole_body_compute.core.sqlite_db import connect_sqlite

        if db_path is None:
            from whole_body_compute.shield import get_default_shield_db_path

            db_p = get_default_shield_db_path()
        else:
            db_p = Path(db_path)

        if not db_p.is_file():
            return 0.0

        start_ts, end_ts = _month_bounds_epoch(month_key)
        total = 0.0
        with connect_sqlite(db_p, readonly=True, busy_timeout_ms=500) as conn:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                if r and r[0]
            }
            if "shield_savings_ledger" in tables:
                rows = conn.execute(
                    "SELECT event_type, SUM(tokens_saved) FROM shield_savings_ledger "
                    "WHERE timestamp >= ? AND timestamp < ? GROUP BY event_type",
                    (start_ts, end_ts),
                ).fetchall()
                for ev_type, toks in rows:
                    total += estimate_metered_event_usd(int(toks or 0), str(ev_type or ""))
            if "proxy_finops_ledger" in tables:
                row = conn.execute(
                    "SELECT COALESCE(SUM(net_usd_saved), 0.0) FROM proxy_finops_ledger "
                    "WHERE timestamp >= ? AND timestamp < ?",
                    (start_ts, end_ts),
                ).fetchone()
                if row and row[0]:
                    total += max(0.0, float(row[0]))
            if "compiled_workflow_runs" in tables:
                row = conn.execute(
                    "SELECT COALESCE(SUM(est_usd_saved), 0.0) FROM compiled_workflow_runs "
                    "WHERE timestamp >= ? AND timestamp < ?",
                    (start_ts, end_ts),
                ).fetchone()
                if row and row[0]:
                    total += max(0.0, float(row[0]))
        return round(max(0.0, total), 4)
    except Exception:
        return 0.0


def evaluate_community_value_gate(
    feature_name: str,
    monthly_usd_saved: float,
    *,
    nudge_80_already_shown: bool = False,
    active_tier: str = "community",
    extra_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate unified `$60/mo` Community value cap for `feature_name`."""
    saved = round(max(0.0, float(monthly_usd_saved or 0.0)), 4)
    remaining = round(max(0.0, COMMUNITY_MONTHLY_VALUE_CAP_USD - saved), 4)
    resets_on = next_month_reset_label()
    checkout_url = _DEFAULT_PRO_CHECKOUT_URL
    if extra_context and extra_context.get("checkout_url"):
        checkout_url = str(extra_context["checkout_url"])

    result: dict[str, Any] = {
        "allowed": True,
        "pass_through_on_limit": False,
        "soft_nudge": "",
        "upgrade_nudge": "",
        "monthly_usd_saved": saved,
        "monthly_value_cap_usd": COMMUNITY_MONTHLY_VALUE_CAP_USD,
        "monthly_nudge_usd": COMMUNITY_MONTHLY_NUDGE_USD,
        "remaining_free_usd": remaining,
        "resets_on": resets_on,
        "should_mark_nudge_80_shown": False,
    }

    tier = str(active_tier or "community").strip().lower()
    if feature_name in FREE_FOREVER_FEATURES or tier != "community":
        return result

    if feature_name not in METERED_VALUE_CAP_FEATURES:
        return result

    if feature_name in _UNLIMITED_PRO_ALIASES or saved >= COMMUNITY_MONTHLY_VALUE_CAP_USD:
        result["allowed"] = False
        result["pass_through_on_limit"] = True
        if feature_name in _COMPILER_FEATURES:
            result["upgrade_nudge"] = (
                f"[WBC Community $60/mo Free Value Cap Reached: ${saved:.2f}/$60.00] "
                "Dry-Run Preview active: unlock Unlimited Hey Pal Skill Exports & `body lower` Compilation "
                f"with Whole Body Compute Pro ($29/mo): {checkout_url} "
                f"(`body upgrade --open` -> `body license --activate <POLAR_KEY>`). Resets {resets_on}."
            )
        else:
            extra_detail = ""
            if extra_context and extra_context.get("unbounded_lines"):
                lines = int(extra_context["unbounded_lines"])
                est_toks = int(extra_context.get("est_tokens_per_read") or 0)
                est_waste = float(extra_context.get("est_waste_usd") or 0.0)
                extra_detail = (
                    f" this {lines}-line read adds ~{est_toks:,} re-ingested tokens (${est_waste:.2f}) to your cloud bill."
                )
            result["upgrade_nudge"] = (
                f"[WARN] [WBC Community $60/mo Free Value Cap Reached: ${saved:.2f}/$60.00] "
                f"Pass-through active:{extra_detail} Unlock unlimited BBB + Glymphatic Flush + Proxy Cache "
                f"for $29/mo: {checkout_url} (`body upgrade --open` -> `body license --activate <POLAR_KEY>`). "
                f"Resets {resets_on}."
            )
        return result

    if saved >= COMMUNITY_MONTHLY_NUDGE_USD and not nudge_80_already_shown:
        pct = min(99, round((saved / COMMUNITY_MONTHLY_VALUE_CAP_USD) * 100))
        result["soft_nudge"] = (
            f"[WBC Community Value Meter: ${saved:.2f}/$60.00 ({pct}%)] "
            f"${remaining:.2f} free savings left this month (resets {resets_on}). "
            f"Go unlimited with Pro ($29/mo): {checkout_url}"
        )
        result["should_mark_nudge_80_shown"] = True

    return result
