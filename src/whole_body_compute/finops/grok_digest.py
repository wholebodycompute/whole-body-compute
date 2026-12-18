"""Zero-PII Grok Bot & Grok Build HarnessDigest builders + marathon-thread detector."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from whole_body_compute.finops.harness_digest import HarnessDigest

DEFAULT_MARATHON_TURN_THRESHOLD = 25
DEFAULT_MARATHON_TOKEN_THRESHOLD = 40_000


def _count_recent_flushes(bot_filter: str, days: int = 1) -> int:
    """Count recent `body_flush` events for a Grok harness from local immune audit."""
    try:
        from whole_body_compute.finops.shield.events import _summarize_body_flush_events

        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=max(1, int(days)))
        res = _summarize_body_flush_events(cutoff=cutoff, days=days)
        by_bot = res.get("by_bot") or {}
        if isinstance(by_bot, dict):
            return sum(
                int(v or 0)
                for k, v in by_bot.items()
                if bot_filter in str(k).lower()
            )
    except (OSError, ValueError, ImportError, RuntimeError):
        return 0
    return 0


def build_grok_bot_digest(
    days: int = 1,
    *,
    grok_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
) -> HarnessDigest:
    """Build a Tier 1 zero-PII `HarnessDigest` for `Grok Bot.app` (`sand`)."""
    from whole_body_compute.finops.grok_audit import inspect_grok_bot_telemetry

    rep = inspect_grok_bot_telemetry(grok_dir=grok_dir, home_dir=home_dir, days=days)
    if not rep.get("installed"):
        return HarnessDigest(harness="grok_bot", profile_count=0)

    sessions = rep.get("active_bots") or []
    totals = rep.get("totals") or {}
    max_turns = 0
    in_tok = int(totals.get("input_tokens") or 0)
    out_tok = int(totals.get("output_tokens") or 0)
    tools: list[str] = []

    for sess in sessions:
        turns = int(sess.get("turns") or 0)
        max_turns = max(max_turns, turns)
        for t in sess.get("tool_calls") or []:
            ts = str(t).strip()
            if ts and ts not in tools:
                tools.append(ts)
        for task in sess.get("tasks") or []:
            for t in task.get("tool_names") or []:
                ts = str(t).strip()
                if ts and ts not in tools:
                    tools.append(ts)

    return HarnessDigest(
        harness="grok_bot",
        profile_count=1,
        sessions_24h=len(sessions),
        fresh_input_tokens_24h=in_tok,
        output_tokens_24h=out_tok,
        api_equiv_usd_24h=float(totals.get("modeled_spend_usd") or 0.0),
        max_thread_turns_24h=max_turns,
        flushes_24h=_count_recent_flushes("grok", days=days),
        top_tools=tools[:10],
    )


def build_grok_build_digest(
    days: int = 1,
    *,
    grok_build_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
) -> HarnessDigest:
    """Build a Tier 1 zero-PII `HarnessDigest` for `Grok Build.app`."""
    from whole_body_compute.finops.grok_build_audit import scan_grok_build_spend

    records = scan_grok_build_spend(
        grok_build_dir=grok_build_dir,
        window_seconds=float(max(1, int(days))) * 86400.0,
    )
    if not records:
        return HarnessDigest(harness="grok_build", profile_count=0)

    in_tok = sum(int(r.get("input_tokens") or 0) for r in records)
    cr_tok = sum(int(r.get("cache_read_tokens") or 0) for r in records)
    out_tok = sum(int(r.get("output_tokens") or 0) for r in records)
    usd = sum(float(r.get("cost_usd") or 0.0) for r in records)
    turns = sum(max(1, int(r.get("turns") or 1)) for r in records)
    max_turns = max((int(r.get("turns") or 0) for r in records), default=0)
    total_in = in_tok + cr_tok
    cr_ratio = (cr_tok / total_in) if total_in > 0 else 0.0
    cr_per_turn = (cr_tok / turns) if turns > 0 else 0.0

    return HarnessDigest(
        harness="grok_build",
        profile_count=1,
        sessions_24h=len(records),
        cache_read_tokens_24h=cr_tok,
        fresh_input_tokens_24h=in_tok,
        output_tokens_24h=out_tok,
        cache_read_ratio=cr_ratio,
        cache_read_per_turn=cr_per_turn,
        api_equiv_usd_24h=usd,
        max_thread_turns_24h=max_turns,
        flushes_24h=_count_recent_flushes("grok-build", days=days),
    )


def check_grok_marathon_threads(
    *,
    turn_threshold: int = DEFAULT_MARATHON_TURN_THRESHOLD,
    token_threshold: int = DEFAULT_MARATHON_TOKEN_THRESHOLD,
    grok_dir: Path | str | None = None,
    home_dir: Path | str | None = None,
) -> dict[str, Any]:
    """
    Detect any `Grok Bot.app` thread crossing turn or carry-token saturation thresholds
    before it hits `SAND-E0404` (`contextWindowOverflow`).
    """
    from whole_body_compute.finops.grok_audit import inspect_grok_bot_telemetry

    rep = inspect_grok_bot_telemetry(grok_dir=grok_dir, home_dir=home_dir, days=30)
    alerts: list[dict[str, Any]] = []
    for sess in rep.get("active_bots") or []:
        turns = int(sess.get("turns") or 0)
        est_ctx_tok = int(sess.get("input_tokens") or 0)
        reasons: list[str] = []
        if turns >= turn_threshold:
            reasons.append(f"{turns} turns >= {turn_threshold}")
        if est_ctx_tok >= token_threshold:
            reasons.append(f"~{est_ctx_tok:,} tok >= {token_threshold:,}")
        if reasons:
            alerts.append(
                {
                    "bot_id": str(sess.get("bot_id") or ""),
                    "name": str(sess.get("name") or "Grok Bot"),
                    "turns": turns,
                    "estimated_context_tokens": est_ctx_tok,
                    "reasons": reasons,
                    "recommended_command": 'body flush --auto --app "Grok Bot"',
                }
            )
    return {
        "found": bool(rep.get("installed")),
        "marathon_detected": bool(alerts),
        "alerts": alerts,
        "turn_threshold": turn_threshold,
        "token_threshold": token_threshold,
    }
