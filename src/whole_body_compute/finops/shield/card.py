"""Compact shareable ANSI/ASCII savings card formatter (`format_savings_card`)."""

from __future__ import annotations

import os
import re
import sys
from typing import Any

from .constants import _CARD_ANSI_RE, _NON_COMPRESSION_CARD_EVENTS


def _normalize_bots_for_card(raw_bots: list[str]) -> str:
    """Normalize and deduplicate raw ledger bot slugs into clean display labels."""
    primary: list[str] = []
    auxiliary: list[str] = []
    seen: set[str] = set()
    for raw in raw_bots:
        slug = str(raw or "").strip().lower()
        if not slug:
            continue
        is_aux = False
        if slug.startswith(("antigravity", "agy")):
            label = "Antigravity"
        elif slug.startswith(("claude-code", "claude_code", "claude")):
            label = "Claude Code"
        elif slug.startswith("cursor"):
            label = "Cursor"
        elif slug.startswith("codex"):
            label = "Codex"
        elif slug.startswith("windsurf"):
            label = "Windsurf"
        elif slug.startswith("cline"):
            label = "Cline"
        elif slug.startswith(("gemini-cli", "gemini_cli", "gemini")):
            label = "Gemini CLI"
        elif slug.startswith("hermes"):
            label = "Hermes"
        elif slug.startswith("goose"):
            label = "Goose"
        elif slug.startswith("opencode"):
            label = "OpenCode"
        elif slug == "pi" or slug.startswith("pi-"):
            label = "Pi"
        elif slug == "omp" or slug.startswith(("omp-", "oh-my-pi")):
            label = "OMP"
        elif slug.startswith("openclaw"):
            label = "OpenClaw"
        elif slug == "amp" or slug.startswith("amp-"):
            label = "Amp"
        elif slug == "fx" or slug.startswith("fx-"):
            label = "FX"
        elif slug.startswith("aider"):
            label = "Aider"
        elif slug.startswith("zed"):
            label = "Zed"
        elif slug.startswith("continue"):
            label = "Continue"
        elif slug.startswith(("grok-build", "grok_build")):
            label = "Grok Build"
        elif slug.startswith("grok"):
            label = "Grok"
        elif slug in ("body-proxy", "proxy"):
            label = "Proxy"
            is_aux = True
        elif slug in ("cli", "terminal", "local"):
            label = "Local CLI"
            is_aux = True
        else:
            base = re.split(r"[_-]\d", slug, maxsplit=1)[0].replace("_", " ").replace("-", " ").strip()
            label = base.title() if base else slug
        if label not in seen:
            seen.add(label)
            if is_aux:
                auxiliary.append(label)
            else:
                primary.append(label)
    chosen = primary if primary else auxiliary
    if not chosen:
        return "Antigravity · Claude Code"
    joined = " · ".join(chosen)
    if len(joined) <= 56:
        return joined
    shown: list[str] = []
    for item in chosen:
        candidate = " · ".join([*shown, item])
        if shown and len(candidate) > 50:
            break
        shown.append(item)
    rem = len(chosen) - len(shown)
    return f"{' · '.join(shown)} +{rem}" if rem > 0 else " · ".join(shown)


def _format_card_tokens(n: int, *, with_unit: bool = True) -> str:
    val = max(0, int(n))
    if val >= 1_000_000_000:
        core = f"{val / 1_000_000_000:.2f}B"
    elif val >= 1_000_000:
        core = f"{val / 1_000_000:.1f}M"
    elif val >= 100_000 or (not with_unit and val >= 1_000):
        core = f"{val / 1_000:.1f}K"
    else:
        core = f"{val:,}"
    return f"{core} tok" if with_unit else core


def _format_card_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        val = round(sec, 1) if sec < 10.0 else round(sec)
        return "1 sec" if val == 1 else f"{val:g} secs"
    if sec < 3600.0:
        mins = sec / 60.0
        val = round(mins, 1) if mins < 10.0 else round(mins)
        return "1 min" if val == 1 else f"{val:g} mins"
    hrs = sec / 3600.0
    if hrs < 24.0:
        rounded = round(hrs, 1)
        if rounded == 1.0:
            return "1 hour"
        return f"{rounded:g} hours"
    whole_hrs = round(hrs)
    return f"{whole_hrs:,} hours"


def _format_card_usd(amount: float) -> str:
    val = max(0.0, float(amount))
    if val >= 10_000.0:
        return f"${val:,.0f}"
    return f"${val:,.2f}"


def format_savings_card(summary: dict[str, Any], *, color: bool | None = None) -> str:
    """
    Render the clean, shareable screenshot card for `body savings`.
    Use `format_savings_receipt(summary)` (`body savings full`) for full internal telemetry.
    """
    if color is None:
        color = bool(
            hasattr(sys.stdout, "isatty")
            and sys.stdout.isatty()
            and not os.environ.get("NO_COLOR")
            and os.environ.get("TERM") != "dumb"
        )

    BOLD = "\033[1m" if color else ""
    DIM = "\033[2m" if color else ""
    GREEN = "\033[32m" if color else ""
    CYAN = "\033[36m" if color else ""
    RESET = "\033[0m" if color else ""

    inner_w = 60  # outer box width = 66 ("│  " + 60 + "  │")

    def _vis_len(text: str) -> int:
        return len(_CARD_ANSI_RE.sub("", text))

    def _trunc(text: str, max_w: int) -> str:
        if len(text) <= max_w:
            return text
        return text[: max(0, max_w - 3)] + "..." if max_w > 3 else text[:max_w]

    def _pad(text: str, target_w: int) -> str:
        vlen = _vis_len(text)
        return text + (" " * (target_w - vlen)) if vlen < target_w else text

    def _row(content: str = "") -> str:
        vlen = _vis_len(content)
        if vlen > inner_w:
            plain = _trunc(_CARD_ANSI_RE.sub("", content), inner_w)
            padded = f"{plain:<{inner_w}}"
        else:
            padded = content + (" " * (inner_w - vlen))
        return f"{DIM}│{RESET}  {padded}  {DIM}│{RESET}"

    def _split_row(left: str, right: str) -> str:
        lv = _vis_len(left)
        rv = _vis_len(right)
        if lv + 1 + rv > inner_w:
            avail_l = max(4, inner_w - rv - 2)
            left = _trunc(_CARD_ANSI_RE.sub("", left), avail_l)
            lv = len(left)
        gap = max(1, inner_w - lv - rv)
        return _row(f"{left}{' ' * gap}{right}")

    raw_win = str(summary.get("window") or "all").strip().lower()
    win_map = {
        "all": "ALL-TIME",
        "today": "TODAY",
        "24h": "LAST 24H",
        "1h": "LAST 1H",
        "7d": "LAST 7D",
        "14d": "LAST 14D",
        "30d": "LAST 30D",
    }
    win_badge = win_map.get(raw_win, f"LAST {raw_win.upper()}" if raw_win else "ALL-TIME")

    total_events = int(summary.get("total_events", 0) or 0)
    actual_turns = int(summary.get("actual_turns_observed", total_events) or 0)
    wf_stats = summary.get("deterministic_workflows") or {}
    wf_runs = int(wf_stats.get("total_runs", 0) or 0)
    proxy_stats = summary.get("proxy_finops") or {}
    proxy_calls = int(proxy_stats.get("total_calls", 0) or 0)
    lh_stats = summary.get("local_hermes_offload") or {}
    lh_local_runs = int(lh_stats.get("local_runs", 0) or 0)
    lh_hermes_calls = int(lh_stats.get("hermes_local_calls", 0) or 0)
    proj_filter = str(summary.get("project_filter") or "").strip()

    top_border = f"{DIM}╭{'─' * (inner_w + 4)}╮{RESET}"
    mid_border = f"{DIM}├{'─' * (inner_w + 4)}┤{RESET}"
    bot_border = f"{DIM}╰{'─' * (inner_w + 4)}╯{RESET}"
    brand_left = f"{BOLD}WHOLE BODY COMPUTE SAVINGS{RESET}"

    if (
        total_events == 0
        and wf_runs == 0
        and proxy_calls == 0
        and lh_local_runs == 0
        and lh_hermes_calls == 0
    ):
        empty_lines = [
            top_border,
            _split_row(brand_left, f"{CYAN}READY{RESET}"),
            mid_border,
            *([_row(f"Project Filter:         {_trunc(proj_filter, 36)}")] if proj_filter else []),
            _row("Status:                 Armed · 0 events (0 turns)"),
            _row(""),
            _row(f"{DIM}Run a few prompts in Claude Code, Cursor, or Antigravity,{RESET}"),
            _row(f"{DIM}then run `body savings` again to view your savings card.{RESET}"),
            bot_border,
        ]
        return "\n".join(empty_lines)

    bots_label = _normalize_bots_for_card(list(summary.get("bots_protected") or []))
    sub_row = (
        _split_row(f"{DIM}{bots_label}{RESET}", f"{DIM}Project: {_trunc(proj_filter, 22)}{RESET}")
        if proj_filter
        else _row(f"{DIM}{bots_label}{RESET}")
    )

    usd_est = float(summary.get("api_dollars_saved_est", 0.0) or 0.0)
    unified_usd = float(summary.get("unified_dollars_saved_est", usd_est) or usd_est)
    price_rate = float(summary.get("price_per_m_usd", 3.0) or 3.0)
    sr = summary.get("savings_range") or {}
    sr_comps = sr.get("components") or {}
    flush_tok = max(0, int(sr_comps.get("flush_delta_tokens", 0) or 0))
    if "flush_delta_floor_usd" in sr_comps:
        flush_floor_usd = max(0.0, float(sr_comps.get("flush_delta_floor_usd", 0.0) or 0.0))
    elif flush_tok > 0:
        flush_floor_usd = (flush_tok / 1_000_000.0) * (price_rate * 0.10)
    else:
        flush_floor_usd = 0.0
    sr_floor_usd = max(0.0, float(sr.get("floor_usd", 0.0) or 0.0))
    sr_direct_realistic_usd = max(
        0.0, float(sr.get("direct_realistic_usd", 0.0) or 0.0)
    )
    sr_direct_ceiling_usd = max(
        sr_direct_realistic_usd,
        float(sr.get("direct_ceiling_usd", sr.get("ceiling_usd", 0.0)) or 0.0),
    )
    sr_subagent_usd = max(0.0, float(sr_comps.get("subagent_snowball_realistic_usd", 0.0) or 0.0))
    fallback_usd = round(max(usd_est, unified_usd) + flush_floor_usd, 2)
    if "direct_realistic_usd" in sr and sr_direct_realistic_usd > 0.0:
        saved_usd = round(max(sr_direct_realistic_usd, fallback_usd), 2)
    else:
        saved_usd = round(max(sr_floor_usd, fallback_usd), 2)
    usd_val_str = _format_card_usd(saved_usd)
    if summary.get("price_override_active"):
        usd_note = f"at ${price_rate:g}/1M rate"
    else:
        usd_note = "at API token rates"

    mult = float(summary.get("quota_multiplier_est", 1.0) or 1.0)
    raw_tok = int(summary.get("raw_tokens_blocked", 0) or 0)
    saved_tok = int(summary.get("direct_tokens_saved", 0) or 0)
    cum_tok = int(summary.get("cumulative_tokens_saved", saved_tok) or saved_tok)
    comp_pct = float(summary.get("compression_pct", 0.0) or 0.0)
    raw_time_sec = max(0.0, float(summary.get("time_saved_sec", 0.0) or 0.0))
    sec_blocked = int(summary.get("secrets_blocked", 0) or 0)
    hook_lat = float(summary.get("hook_reflex_latency_ms", 0.0) or 0.0)

    local_off_tok = int(lh_stats.get("local_tokens_saved", 0) or 0) + int(
        lh_stats.get("hermes_local_tokens", 0) or 0
    )
    total_card_tok = cum_tok + flush_tok
    display_tok = total_card_tok if total_card_tok > 0 else local_off_tok
    if actual_turns > 0:
        turn_word = "turn" if actual_turns == 1 else "turns"
        tok_note = f"across {actual_turns:,} {turn_word}"
    elif wf_runs > 0:
        run_word = "workflow" if wf_runs == 1 else "workflows"
        tok_note = f"across {wf_runs:,} {run_word}"
    else:
        tok_note = "offloaded on-device"

    def _metric(label: str, val: str, note: str, *, val_style: str = BOLD) -> str:
        c1 = f"{label:<20}"
        c2 = _pad(f"{val_style}{val}{RESET}", 15)
        c3 = f"{DIM}{_trunc(note, 25)}{RESET}"
        return _row(f"{c1}{c2}{c3}")

    metric_rows: list[str] = [
        _metric("Est. Value Saved", usd_val_str, usd_note, val_style=f"{BOLD}{GREEN}"),
    ]
    if sr_direct_ceiling_usd > saved_usd and sr_floor_usd > 0.0:
        range_txt = (
            f"Savings range: {_format_card_usd(sr_floor_usd)}"
            f" - {_format_card_usd(sr_direct_ceiling_usd)}"
        )
        metric_rows.append(_row(f"{DIM}{range_txt}{RESET}"))
    if sr_subagent_usd > 0.0:
        subagent_txt = f"+{_format_card_usd(sr_subagent_usd)} subagent offload tracked"
        metric_rows.append(_row(f"{DIM}{subagent_txt}{RESET}"))
        sub_stats = summary.get("subagent_stats") or {}
        sub_gross = float(sub_stats.get("est_parent_gross_usd", 0.0) or 0.0)
        sub_cost = float(sub_stats.get("est_subagent_cost_usd", 0.0) or 0.0)
        if sub_gross > 0.0:
            wbc_q = sub_stats.get("wbc_quartet") or {}
            span_d = float(wbc_q.get("span_days") or sub_stats.get("span_days") or 0.0)
            mo_rr = float(
                wbc_q.get("monthly_net_run_rate_usd")
                or sub_stats.get("monthly_net_run_rate_usd")
                or 0.0
            )
            detail_parts = [f"{_format_card_usd(sub_gross)} inline -> {_format_card_usd(sub_cost)} sub"]
            if span_d >= 1.0:
                span_int = round(span_d)
                if mo_rr >= 1.0:
                    detail_parts.append(f"{span_int}d (~${mo_rr:,.0f}/mo)")
                else:
                    detail_parts.append(f"{span_int}d")
            metric_rows.append(_row(f"{DIM}{_trunc(' · '.join(detail_parts), inner_w)}{RESET}"))
    if mult >= 1.15:
        metric_rows.append(
            _metric("Quota Runway", f"{mult:.1f}x longer", "before rate-limit caps", val_style=f"{BOLD}{CYAN}")
        )
    if display_tok > 0:
        metric_rows.append(
            _metric("Tokens Saved", _format_card_tokens(display_tok, with_unit=True), tok_note)
        )
        if saved_tok > 0 and cum_tok > saved_tok:
            sub_tok = (
                f"{_format_card_tokens(saved_tok, with_unit=True)} direct cut"
                " · compounded across prompt re-sends"
            )
            metric_rows.append(_row(f"{DIM}{sub_tok}{RESET}"))
    if raw_time_sec >= 1.0:
        metric_rows.append(
            _metric("Time Saved", _format_card_duration(raw_time_sec), "of agent wait avoided")
        )
    if sec_blocked > 0:
        key_word = "key" if sec_blocked == 1 else "keys"
        metric_rows.append(
            _metric("Secrets Blocked", f"{sec_blocked:,} {key_word}", "scrubbed before cloud")
        )
    if len(metric_rows) < 4 and hook_lat > 0.0:
        metric_rows.append(
            _metric("Shield Latency", f"{hook_lat:.1f} ms", "zero-cloud local reflex")
        )

    bar_rows: list[str] = []
    by_ev = summary.get("by_event_type")
    if isinstance(by_ev, dict) and any(
        isinstance(v, dict) and "raw_tokens" in v for v in by_ev.values()
    ):
        p_raw = 0
        p_saved = 0
        for ev_name, ev_st in by_ev.items():
            if str(ev_name) in _NON_COMPRESSION_CARD_EVENTS or not isinstance(ev_st, dict):
                continue
            p_raw += max(0, int(ev_st.get("raw_tokens", 0) or 0))
            p_saved += max(0, int(ev_st.get("tokens_saved", 0) or 0))
        if "shield_direct_tokens_saved" in summary:
            extra_wf = max(0, saved_tok - int(summary.get("shield_direct_tokens_saved", 0) or 0))
            p_raw += extra_wf
            p_saved += extra_wf
        bar_pct = round((min(p_raw, p_saved) / p_raw) * 100.0, 1) if p_raw > 0 else 0.0
        show_bar = p_raw > 0 and bar_pct > 0.0
    else:
        bar_pct = comp_pct
        show_bar = raw_tok > 0 and bar_pct > 0.0

    if show_bar:
        bar_w = 13
        ratio = max(0.0, min(1.0, bar_pct / 100.0))
        if ratio >= 0.995:
            filled = bar_w
        else:
            filled = min(bar_w - 1, max(1, round(ratio * bar_w)))
        empty = bar_w - filled
        bar_col = f"{GREEN}{'█' * filled}{DIM}{'░' * empty}{RESET}  "
        bar_note = f"{BOLD}{GREEN}{bar_pct:.1f}% smaller{RESET}{DIM} payloads{RESET}"
        bar_rows = [
            _row(""),
            _row(f"{'Context Cut':<20}{bar_col}{bar_note}"),
        ]

    lines = [
        top_border,
        _split_row(brand_left, f"{CYAN}{win_badge}{RESET}"),
        sub_row,
        mid_border,
        _row(""),
        *metric_rows,
        *bar_rows,
        _row(""),
        bot_border,
        f"  {DIM}Full breakdown: body savings full  ·  Rankings: body leaderboard{RESET}",
    ]
    return "\n".join(lines)
