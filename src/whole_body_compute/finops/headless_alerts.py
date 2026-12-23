"""Proactive Headless Fleet FinOps, Over-Model & Retry-Storm Alert Engine (Phase 2).

Single source of truth for detecting:
1. Quota / 429 retry storms (`>10` out-of-credits / rate-limit retry failures)
2. Flagship & `xhigh` over-modeling (`grok-4.7`, `gpt-6.2-sol`, `gpt-6.2-astra`, `opus`, `xhigh`)
3. Zero-yield headless runs (headless/ephemeral runs burning tokens with zero output)

Consumed by `universal_spend` (`body spend`), `body doctor`, `body coach`, and `wbc_receipt`.
"""

from __future__ import annotations

from typing import Any

# Canonical flagship model markers that trigger over-model alerts when burned
# heavily on headless fleets or trivial/routine workloads.
FLAGSHIP_MODEL_MARKERS: tuple[str, ...] = (
    "grok-4.7",
    "grok-4",
    "grok-3",
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6-sol",
    "opus",
    "codex-auto-review",
    "gpt-5-pro",
    "o1-pro",
    "o3-pro",
    "carbon",
    "argon",
)

# Cheap / fast / local tiers that indicate healthy model tiering.
CHEAP_MODEL_MARKERS: tuple[str, ...] = (
    "haiku",
    "luna",
    "mini",
    "nano",
    "flash",
    "fast",
    "hydrogen",
    "helium",
    "local-metal",
    "local_metal",
    "qwen",
    "ollama",
    "mlx",
)

RETRY_STORM_WARN_THRESHOLD = 10
RETRY_STORM_CRITICAL_THRESHOLD = 50
ZERO_YIELD_WARN_MIN_RUNS = 3
ZERO_YIELD_WARN_RATE_PCT = 25.0
ZERO_YIELD_CRITICAL_RUNS = 25
ZERO_YIELD_CRITICAL_RATE_PCT = 50.0


def is_flagship_model(model_name: str | None) -> bool:
    """Return True when `model_name` matches a flagship / premium frontier tier."""
    m_low = str(model_name or "").strip().lower()
    if not m_low:
        return False
    if any(k in m_low for k in CHEAP_MODEL_MARKERS):
        return False
    return any(k in m_low for k in FLAGSHIP_MODEL_MARKERS)


def is_xhigh_reasoning(model_name: str | None = None, reasoning_effort: str | None = None) -> bool:
    """Return True when a session or model tag uses `xhigh` reasoning effort."""
    eff_low = str(reasoning_effort or "").strip().lower()
    if eff_low == "xhigh":
        return True
    m_low = str(model_name or "").strip().lower()
    return "(xhigh)" in m_low or "effort=xhigh" in m_low or "reasoning=xhigh" in m_low


def _extract_model_label(raw_model: str) -> str:
    """Normalize a raw model string for concise alert display."""
    cleaned = str(raw_model or "").strip()
    if not cleaned:
        return "unknown"
    return cleaned[:48]


def evaluate_headless_fleet_alerts(
    spend_report: dict[str, Any] | None = None,
    *,
    headless_fleet: dict[str, Any] | None = None,
    model_mix_summary: dict[str, Any] | None = None,
    by_model: list[dict[str, Any]] | None = None,
    threads: list[dict[str, Any]] | None = None,
    failed_retry_sessions: int | None = None,
) -> dict[str, Any]:
    """Evaluate proactive Over-Model, Zero-Yield, and Retry-Storm alerts.

    Accepts either a full `get_universal_spend_report()` dict via `spend_report`
    or individual pre-aggregated components (used inside `universal_spend.py`).
    """
    rep = spend_report if isinstance(spend_report, dict) else {}
    hf = headless_fleet if isinstance(headless_fleet, dict) else (rep.get("headless_fleet") or {})
    mix = model_mix_summary if isinstance(model_mix_summary, dict) else (rep.get("model_mix_summary") or {})
    models_list = by_model if isinstance(by_model, list) else (rep.get("by_model") or [])
    thread_list = threads if isinstance(threads, list) else (rep.get("threads") or [])

    headless_runs = max(0, int(hf.get("runs", 0) or 0))
    headless_usd = round(max(0.0, float(hf.get("api_equiv_usd", 0.0) or 0.0)), 2)
    zero_yield_runs = max(0, int(hf.get("zero_yield_runs", 0) or 0))

    if failed_retry_sessions is not None:
        retry_failures = max(0, int(failed_retry_sessions or 0))
    else:
        retry_failures = max(
            0,
            int(
                hf.get("failed_retry_sessions")
                or rep.get("failed_retry_sessions")
                or mix.get("failed_retry_sessions")
                or 0
            ),
        )

    flagship_share_pct = round(max(0.0, float(mix.get("flagship_model_share_pct", 0.0) or 0.0)), 1)
    cheap_share_pct = round(max(0.0, float(mix.get("cheap_model_share_pct", 0.0) or 0.0)), 1)
    xhigh_sessions = max(0, int(mix.get("xhigh_reasoning_sessions", 0) or 0))

    # Inspect individual threads for granular headless flagship / xhigh / zero-yield counts
    flagship_models_seen: dict[str, float] = {}
    flagship_headless_runs = 0
    flagship_headless_usd = 0.0
    xhigh_headless_runs = 0
    thread_xhigh_count = 0
    thread_zero_yield_count = 0
    thread_headless_count = 0

    for th in thread_list:
        if not isinstance(th, dict):
            continue
        pm = str(th.get("primary_model") or th.get("model") or "").strip()
        eff = str(th.get("reasoning_effort") or "").strip()
        is_headless = bool(th.get("headless_cli") or th.get("ephemeral_exec"))
        is_xhigh = is_xhigh_reasoning(pm, eff)
        is_flag = is_flagship_model(pm)
        th_usd = max(
            0.0,
            float(th.get("exact_api_spend_usd") or th.get("estimated_spend_usd") or 0.0),
        )

        if is_xhigh:
            thread_xhigh_count += 1
        if is_flag:
            lbl = _extract_model_label(pm)
            flagship_models_seen[lbl] = flagship_models_seen.get(lbl, 0.0) + th_usd

        if is_headless:
            thread_headless_count += 1
            if is_flag:
                flagship_headless_runs += 1
                flagship_headless_usd += th_usd
            if is_xhigh:
                xhigh_headless_runs += 1
            out_tok = int(th.get("output_tokens") or 0)
            in_tok = int(th.get("actual_cumulative_input_tokens") or th.get("fresh_input_tokens") or 0)
            if th.get("zero_yield_run") or (out_tok == 0 and in_tok > 0):
                thread_zero_yield_count += 1

    # Also harvest flagship model names from `by_model` when `threads` is omitted/empty
    total_model_usd = 0.0
    for m in models_list:
        if not isinstance(m, dict):
            continue
        m_name = str(m.get("model") or "").strip()
        m_usd = max(0.0, float(m.get("api_equiv_usd", 0.0) or 0.0))
        total_model_usd += m_usd
        if is_flagship_model(m_name):
            lbl = _extract_model_label(m_name)
            flagship_models_seen[lbl] = max(flagship_models_seen.get(lbl, 0.0), m_usd)

    headless_runs = max(headless_runs, thread_headless_count)
    zero_yield_runs = max(zero_yield_runs, thread_zero_yield_count)
    xhigh_sessions = max(xhigh_sessions, thread_xhigh_count)
    flagship_headless_usd = round(flagship_headless_usd, 2)
    zero_yield_rate_pct = (
        round((zero_yield_runs / headless_runs) * 100.0, 1) if headless_runs > 0 else 0.0
    )

    flagship_models_detected = [
        k for k, _ in sorted(flagship_models_seen.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
    ]

    alerts: list[dict[str, Any]] = []

    # 1. Quota / 429 Retry Storm (>10 failed quota retries)
    if retry_failures > RETRY_STORM_WARN_THRESHOLD:
        sev = "critical" if retry_failures >= RETRY_STORM_CRITICAL_THRESHOLD else "warn"
        alerts.append(
            {
                "id": "retry_storm",
                "severity": sev,
                "title": f"Quota Retry Storm ({retry_failures:,} failed 429/out-of-credits retries)",
                "summary": (
                    f"{retry_failures:,} headless/CLI invocations failed with out-of-credits or HTTP 429 "
                    f"rate-limit errors (threshold: >{RETRY_STORM_WARN_THRESHOLD})."
                ),
                "recommended_action": (
                    "Run `body connect headless` to enable 3-strike 429/out-of-credits circuit-breaker "
                    "backoff and automatic local Ollama/MLX fallback before retrying."
                ),
                "command": "body connect headless",
                "metrics": {
                    "failed_retry_sessions": retry_failures,
                    "threshold": RETRY_STORM_WARN_THRESHOLD,
                },
            }
        )

    # 2. Flagship & xhigh Over-Modeling
    over_model_triggers: list[str] = []
    if flagship_headless_runs > 0:
        over_model_triggers.append(
            f"{flagship_headless_runs} headless run(s) on flagship models"
            + (f" (${flagship_headless_usd:,.2f} API-equiv)" if flagship_headless_usd > 0 else "")
        )
    if xhigh_headless_runs > 0:
        over_model_triggers.append(f"{xhigh_headless_runs} headless run(s) using `xhigh` reasoning")
    elif xhigh_sessions >= 3:
        over_model_triggers.append(f"{xhigh_sessions} sessions using `xhigh` reasoning")
    if (
        flagship_share_pct >= 70.0
        and cheap_share_pct <= 15.0
        and (total_model_usd >= 10.0 or headless_usd >= 10.0 or flagship_headless_runs > 0)
    ):
        over_model_triggers.append(
            f"{flagship_share_pct:.1f}% flagship spend share vs {cheap_share_pct:.1f}% fast/local tier"
        )

    if over_model_triggers:
        is_crit = (
            flagship_headless_usd >= 50.0
            or (flagship_headless_runs >= 10 and xhigh_sessions >= 5)
            or (flagship_share_pct >= 85.0 and headless_usd >= 50.0)
        )
        models_str = ", ".join(flagship_models_detected[:4]) if flagship_models_detected else "flagship"
        alerts.append(
            {
                "id": "flagship_over_modeling",
                "severity": "critical" if is_crit else "warn",
                "title": f"Flagship / xhigh Over-Modeling ({models_str})",
                "summary": "; ".join(over_model_triggers) + ".",
                "recommended_action": (
                    "Run `body connect headless` to auto-tier routine PR checks, docs, writeups, and test "
                    "loops to `gpt-6-luna`, `haiku`, or local `qwen2.5-coder:14b` and strip `xhigh`."
                ),
                "command": "body connect headless",
                "metrics": {
                    "flagship_models_detected": flagship_models_detected,
                    "flagship_headless_runs": flagship_headless_runs,
                    "flagship_headless_usd": flagship_headless_usd,
                    "xhigh_reasoning_sessions": xhigh_sessions,
                    "xhigh_headless_runs": xhigh_headless_runs,
                    "flagship_model_share_pct": flagship_share_pct,
                    "cheap_model_share_pct": cheap_share_pct,
                },
            }
        )

    # 3. Zero-Yield Headless Runs
    if zero_yield_runs >= ZERO_YIELD_WARN_MIN_RUNS or (
        zero_yield_runs >= 1 and zero_yield_rate_pct >= ZERO_YIELD_WARN_RATE_PCT
    ):
        is_crit = (
            zero_yield_runs >= ZERO_YIELD_CRITICAL_RUNS
            or (zero_yield_runs >= 5 and zero_yield_rate_pct >= ZERO_YIELD_CRITICAL_RATE_PCT)
        )
        alerts.append(
            {
                "id": "zero_yield_headless_runs",
                "severity": "critical" if is_crit else "warn",
                "title": f"Zero-Yield Headless Runs ({zero_yield_runs:,} of {headless_runs:,} runs, {zero_yield_rate_pct:.1f}%)",
                "summary": (
                    f"{zero_yield_runs:,} headless runs burned input tokens without producing output "
                    f"({zero_yield_rate_pct:.1f}% of {headless_runs:,} headless runs)."
                ),
                "recommended_action": (
                    "Add a pre-flight diff/eligibility check before launching headless workers and "
                    "abort/quarantine jobs that emit 0 output tokens."
                ),
                "command": "body spend --window 7d",
                "metrics": {
                    "zero_yield_runs": zero_yield_runs,
                    "headless_runs": headless_runs,
                    "zero_yield_rate_pct": zero_yield_rate_pct,
                },
            }
        )

    critical_count = sum(1 for a in alerts if a["severity"] == "critical")
    warning_count = sum(1 for a in alerts if a["severity"] == "warn")
    overall_status = "fail" if critical_count > 0 else ("warn" if warning_count > 0 else "pass")

    return {
        "status": overall_status,
        "alert_count": len(alerts),
        "critical_count": critical_count,
        "warning_count": warning_count,
        "alerts": alerts,
        "metrics": {
            "headless_runs": headless_runs,
            "headless_api_equiv_usd": headless_usd,
            "flagship_headless_runs": flagship_headless_runs,
            "flagship_headless_usd": flagship_headless_usd,
            "flagship_models_detected": flagship_models_detected,
            "flagship_model_share_pct": flagship_share_pct,
            "cheap_model_share_pct": cheap_share_pct,
            "xhigh_reasoning_sessions": xhigh_sessions,
            "xhigh_headless_runs": xhigh_headless_runs,
            "zero_yield_runs": zero_yield_runs,
            "zero_yield_rate_pct": zero_yield_rate_pct,
            "failed_retry_sessions": retry_failures,
        },
    }


def format_headless_alerts_lines(alert_report: dict[str, Any]) -> list[str]:
    """Render concise terminal lines for active headless fleet / over-model alerts."""
    alerts = alert_report.get("alerts") or []
    if not alerts:
        return []
    lines: list[str] = []
    for alert in alerts:
        sev = str(alert.get("severity") or "warn").upper()
        badge = "🔴" if sev == "CRITICAL" else "🟡"
        lines.append(f"  {badge} [{sev}] {alert.get('title', '')}")
        if alert.get("summary"):
            lines.append(f"      {alert['summary']}")
        if alert.get("recommended_action"):
            lines.append(f"      ↳ {alert['recommended_action']}")
    return lines


__all__ = [
    "CHEAP_MODEL_MARKERS",
    "FLAGSHIP_MODEL_MARKERS",
    "RETRY_STORM_CRITICAL_THRESHOLD",
    "RETRY_STORM_WARN_THRESHOLD",
    "ZERO_YIELD_CRITICAL_RATE_PCT",
    "ZERO_YIELD_CRITICAL_RUNS",
    "ZERO_YIELD_WARN_MIN_RUNS",
    "ZERO_YIELD_WARN_RATE_PCT",
    "evaluate_headless_fleet_alerts",
    "format_headless_alerts_lines",
    "is_flagship_model",
    "is_xhigh_reasoning",
]
