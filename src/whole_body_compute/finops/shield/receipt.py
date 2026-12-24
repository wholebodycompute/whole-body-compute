"""ASCII savings receipt, leaderboard, and coverage gap formatters (`body savings`)."""

from __future__ import annotations

import unicodedata
from typing import Any

from .roi import (
    build_reflex_gate_roi,
    format_deterministic_workflows_table,
    format_reflex_gate_roi_table,
)
from .targets import _format_duration_compact

ORGAN_DISPLAY_NAMES: dict[str, str] = {
    "ast_slice_gate": "AST Code Slicer",
    "local_metal_scout": "Local Metal Scout",
    "command_reflex": "Shell Output Compactor",
    "context_snowball_guard": "Context Snowball Guard",
    "eyes_foveal_dom": "Eyes (UI / DOM Vision)",
    "hands_ax_act": "Hands (AX UI Actions)",
    "hands_tactile": "Hands (Tactile Input)",
    "hands_apfs_sandbox": "Hands (APFS Sandbox)",
    "crash_triage_fusion": "Crash & Log Triage",
    "scout_path_cache_served": "Scout Path Cache",
    "symbol_where_served": "Symbol Index Lookup",
    "doc_section_served": "Doc Section Cache",
    "structured_next_served": "Structured Next Cache",
    "local_qa_loop": "Local QA Fix Loop",
    "local_edit_offload": "Local 1-File Edit Offload",
    "local_metal_implement": "Local Metal Implement",
    "local_dev_offload": "Local Dev Offload",
    "pal_workflow_replay": "PAL Workflow Replay",
    "proxy_subscription_quota_shift": "Proxy Quota Router",
    "proxy_prompt_cache": "Proxy Prompt Cache",
    "secret_redaction": "Secret Redaction",
    "vascular_block": "Vascular Guard (Block)",
    "screen_local_digest": "Screen Local Digest",
}

COMMAND_REFLEX_MODE_GROUPS: dict[str, str] = {
    "stdout_compaction": "Shell Output Compactor",
    "native_body_flush": "Context Flush (Native)",
    "spinal_short_circuit": "Spinal Short-Circuit",
    "native_body_commit": "Git Commit (Native)",
    "reflex_graduated_local": "Local Reflex Shortcut",
    "pretool_git_rewrite": "Pre-Tool Cmd Rewrites",
    "pretool_json_rewrite": "Pre-Tool Cmd Rewrites",
    "pretool_inspection_fastpath": "Pre-Tool Cmd Rewrites",
    "wait_ms_before_async_heal": "Pre-Tool Cmd Rewrites",
}


def _expand_command_reflex_rows(
    by_action_mode: dict[str, Any],
) -> list[tuple[str, dict[str, Any], float]]:
    """Split `command_reflex` into clear sub-rows using `summary['by_action_mode']`."""
    grouped: dict[str, dict[str, Any]] = {}
    for key, val in by_action_mode.items():
        if not str(key).startswith("command_reflex:") or not isinstance(val, dict):
            continue
        mode = str(val.get("action_mode") or str(key).split(":", 1)[1]).strip()
        label = COMMAND_REFLEX_MODE_GROUPS.get(mode, "Command Reflex (Other)")
        bucket = grouped.setdefault(
            label,
            {
                "events": 0,
                "tokens_saved": 0,
                "est_usd_saved": 0.0,
                "time_saved_sec": 0.0,
                "secrets_blocked": 0,
            },
        )
        bucket["events"] += int(val.get("interceptions", val.get("events", 0)) or 0)
        bucket["tokens_saved"] += int(
            val.get("direct_tokens_saved", val.get("tokens_saved", 0)) or 0
        )
        bucket["est_usd_saved"] += float(
            val.get("est_usd_saved", val.get("usd_saved", 0.0)) or 0.0
        )
        bucket["time_saved_sec"] += float(val.get("time_saved_sec", 0.0) or 0.0)
        bucket["secrets_blocked"] += int(val.get("secrets_blocked", 0) or 0)

    out: list[tuple[str, dict[str, Any], float]] = []
    for label, stats in grouped.items():
        stats["est_usd_saved"] = round(float(stats["est_usd_saved"]), 4)
        out.append((label, stats, float(stats["est_usd_saved"])))
    return out


def _vis_len(text: str) -> int:
    """Compute approximate terminal display width accounting for wide emojis and variation selectors."""
    total = 0
    for ch in text:
        if ch == "\ufe0f":
            continue
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            total += 2
        else:
            total += 1
    return total


def format_savings_receipt(summary: dict[str, Any]) -> str:
    """
    Render the ASCII receipt box for `body savings`.
    # [direct-edit]
    """
    raw_tok = int(summary.get("raw_tokens_blocked", 0))
    comp_tok = int(summary.get("compressed_tokens_sent", 0))
    saved_tok = int(summary.get("direct_tokens_saved", 0))
    comp_pct = float(summary.get("compression_pct", 0.0))
    cum_tok = int(summary.get("cumulative_tokens_saved", summary.get("direct_tokens_saved", 0)))
    usd_est = float(summary.get("api_dollars_saved_est", 0.0))
    usd_direct = float(summary.get("api_dollars_saved_direct", 0.0))
    raw_time_sec = float(summary.get("time_saved_sec", 0.0) or 0.0)
    raw_time_disp = str(summary.get("time_saved_display") or "").strip()
    if raw_time_sec < 0.0 or raw_time_disp.startswith("-"):
        time_disp = _format_duration_compact(max(0.0, raw_time_sec))
    else:
        time_disp = raw_time_disp or _format_duration_compact(max(0.0, raw_time_sec))
    win_label = str(summary.get("window") or "all").upper()
    price_rate = float(summary.get("price_per_m_usd", 3.00))
    mult = float(summary.get("quota_multiplier_est", 1.0))
    sec_blocked = int(summary.get("secrets_blocked", 0))
    total_events = int(summary.get("total_events", 0))
    actual_turns = int(summary.get("actual_turns_observed", total_events))
    hook_lat = float(summary.get("hook_reflex_latency_ms", 0.0))
    scout_lat = float(summary.get("local_scout_latency_ms", 0.0))
    scout_life_lat = float(summary.get("local_scout_lifetime_avg_ms", scout_lat))
    scout_cnt = int(summary.get("local_scout_events", 0))
    is_warm = bool(summary.get("is_scout_warm", False))
    if scout_cnt == 0:
        scout_line_val = "0.0 ms (no LLM digests yet)"
    elif scout_cnt > 3 and abs(scout_life_lat - scout_lat) >= 100.0:
        scout_line_val = f"{scout_lat:.1f} ms recent ({scout_life_lat:.0f} ms avg / {scout_cnt} runs)"
    elif scout_lat <= 25.0:
        scout_line_val = f"{scout_lat:.1f} ms (warm cache / AST slice)"
    elif scout_lat <= 2500.0 or is_warm:
        scout_line_val = f"{scout_lat:.1f} ms (warm RAM / :9379 metal)"
    else:
        scout_line_val = f"{scout_lat:.1f} ms (cold load - prewarm recommended)"

    bots = summary.get("bots_protected") or []
    bots_str = ", ".join(bots) if bots else "antigravity, claude-code (ready)"

    width = 80

    def _box_line(text: str = "") -> str:
        inner_w = width - 4
        if _vis_len(text) > inner_w:
            while text and _vis_len(text) > inner_w - 3:
                text = text[:-1]
            text = text + "..."
        pad = max(0, inner_w - _vis_len(text))
        return f"│  {text}{' ' * pad}│"

    wf_stats = summary.get("deterministic_workflows") or {}
    wf_runs = int(wf_stats.get("total_runs", 0) or 0)
    wf_tok = int(wf_stats.get("total_tokens_avoided", 0) or 0)
    wf_time_disp = str(wf_stats.get("total_time_saved_display") or "0.0s")
    wf_usd = float(wf_stats.get("total_usd_saved", 0.0) or 0.0)

    proxy_stats = summary.get("proxy_finops") or {}
    proxy_calls = int(proxy_stats.get("total_calls", 0) or 0)
    proxy_cached = int(proxy_stats.get("cached_calls", 0) or 0)
    proxy_usd = float(proxy_stats.get("net_usd_saved", 0.0) or 0.0)

    lh_stats = summary.get("local_hermes_offload") or {}
    lh_local_runs = int(lh_stats.get("local_runs", 0) or 0)
    lh_local_tok = int(lh_stats.get("local_tokens_saved", 0) or 0)
    lh_hermes_calls = int(lh_stats.get("hermes_local_calls", 0) or 0)
    lh_hermes_tok = int(lh_stats.get("hermes_local_tokens", 0) or 0)
    lh_total_usd = float(lh_stats.get("total_usd_saved", 0.0) or 0.0)
    unified_usd = float(summary.get("unified_dollars_saved_est", usd_est) or usd_est)

    flush_stats = summary.get("flush_stats") or {}
    flush_runs = int(flush_stats.get("total_flushes", 0) or 0)
    flush_auto = int(flush_stats.get("auto_spawned", 0) or 0)
    flush_mb = float(flush_stats.get("total_cleared_mb", 0.0) or 0.0)
    flush_reclaimed = float(flush_stats.get("avg_reclaimed_sec_per_step", 0.0) or 0.0)

    proj_filter = str(summary.get("project_filter") or "").strip()
    hdr_suffix = f" [{win_label}]" if win_label != "ALL" else ""
    if (
        total_events == 0
        and wf_runs == 0
        and proxy_calls == 0
        and lh_local_runs == 0
        and lh_hermes_calls == 0
        and flush_runs == 0
    ):
        return "\n".join(
            [
                f"╭{'─' * (width - 2)}╮",
                _box_line(f"🛡️  WHOLE BODY COMPUTE - LOCAL METAL SHIELD RECEIPT{hdr_suffix}"),
                f"├{'─' * (width - 2)}┤",
                *([_box_line(f"Project Filter:         {proj_filter}")] if proj_filter else []),
                _box_line("Status:                 ARMED & WAITING FOR FIRST SHIELDED SESSION"),
                _box_line("Shield Interceptions:   0 events (0 turns)"),
                _box_line(""),
                _box_line("How to activate your first session:"),
                _box_line("  1. Close & reopen Claude Code / Cursor / Antigravity"),
                _box_line("     (or `/exit` and re-run `claude` in terminal) so hooks load."),
                _box_line("  2. Use a LOCAL session (terminal `claude` or a local folder in"),
                _box_line("     Claude Desktop - remote web/cloud VMs cannot run local hooks)."),
                _box_line("  3. Work normally for a few prompts, then re-run `body savings`."),
                _box_line("     (Zero-RAM Shielding: <5ms pure Python/AST, 0 GB local LLM RAM.)"),
                f"╰{'─' * (width - 2)}╯",
            ]
        )
    sub_stats = summary.get("subagent_stats") or {}
    sub_calls = int(sub_stats.get("mapped_calls", 0) or 0)
    sub_direct = int(sub_stats.get("total_direct_saved_tokens", 0) or 0)
    sub_snow = int(sub_stats.get("total_snowball_saved_tokens", 0) or 0)

    flush_line = ""
    if flush_runs > 0:
        flush_line = (
            f"🧼 Flushes (Separate):   {flush_runs:>3} runs  | "
            f"{flush_auto} auto-spawn | {flush_mb:.2f} MB cleared | {flush_reclaimed:.1f}s/step"
        )
        if _vis_len(flush_line) > width - 4:
            flush_line = (
                f"🧼 Flushes (Separate): {flush_runs} runs | "
                f"{flush_auto} auto-spawn | {flush_mb:.2f} MB cleared | {flush_reclaimed:.1f}s/step"
            )
        if _vis_len(flush_line) > width - 4:
            flush_line = (
                f"🧼 Flushes (Separate): {flush_runs} runs|"
                f"{flush_auto} auto-spawn|{flush_mb:.2f} MB cleared|{flush_reclaimed:.1f}s/step"
            )

    def _fmt_tok_short(n: int) -> str:
        if n >= 1_000_000:
            return f"{n / 1_000_000:.2f}M"
        if n >= 1_000:
            return f"{n / 1_000:.1f}k"
        return str(n)

    cum_label = "Cumulative Saved:      "
    usd_out = float(summary.get("api_dollars_saved_output", 0.0) or 0.0)
    usd_reingest = max(0.0, usd_est - usd_direct - usd_out)
    if usd_out > 0.005 and not summary.get("price_override_active"):
        usd_line = (
            f"Est. API Dollars Saved: ${usd_est:,.2f} "
            f"(${usd_direct:.2f} in + ${usd_reingest:.2f} cache + ${usd_out:.2f} out)"
        )
    elif not summary.get("price_override_active") and int(summary.get("distinct_model_rates", 1) or 1) > 1:
        usd_line = f"Est. API Dollars Saved: ${usd_est:,.2f} (per-model direct + 90%-cached)"
    else:
        usd_line = f"Est. API Dollars Saved: ${usd_est:,.2f} (direct + 90%-cached @ ${price_rate:.2f}/1M)"
    sr = summary.get("savings_range")
    sr_dict = sr if isinstance(sr, dict) else {}
    sr_comps = sr_dict.get("components") or {}
    flush_tok = max(0, int(sr_comps.get("flush_delta_tokens", 0) or 0))
    if "flush_delta_floor_usd" in sr_comps:
        flush_floor_usd = max(0.0, float(sr_comps.get("flush_delta_floor_usd", 0.0) or 0.0))
    elif flush_tok > 0:
        flush_floor_usd = (flush_tok / 1_000_000.0) * (price_rate * 0.10)
    else:
        flush_floor_usd = 0.0
    sr_floor_usd = max(0.0, float(sr_dict.get("floor_usd", 0.0) or 0.0))
    sr_direct_realistic_usd = max(
        0.0, float(sr_dict.get("direct_realistic_usd", 0.0) or 0.0)
    )
    fallback_usd = round(max(usd_est, unified_usd) + flush_floor_usd, 2)
    if "direct_realistic_usd" in sr_dict and sr_direct_realistic_usd > 0.0:
        headline_usd = round(max(sr_direct_realistic_usd, fallback_usd), 2)
    else:
        headline_usd = round(max(sr_floor_usd, fallback_usd), 2)
    used_range_headline = headline_usd > unified_usd + 0.005
    unified_label = (
        "(Direct + Proxy + Local/Hermes + Flush)"
        if used_range_headline
        else "(Shield + Proxy + Local/Hermes)"
    )

    range_lines: list[str] = []
    if sr_dict and ("realistic_usd" in sr_dict or "floor_usd" in sr_dict):
        r_usd = float(sr_dict.get("realistic_usd", 0.0) or 0.0)
        f_usd = float(sr_dict.get("floor_usd", 0.0) or 0.0)
        c_usd = float(sr_dict.get("ceiling_usd", 0.0) or 0.0)
        r_pill = f"(${f_usd:,.2f} verified - ${c_usd:,.2f} peak API)"
        full_range_str = f"Savings Range:          Realistic (${r_usd:,.2f}) {r_pill}"
        if len(full_range_str) > width - 4:
            full_range_str = f"Savings Range: Realistic (${r_usd:,.2f}) {r_pill}"
        if len(full_range_str) > width - 4:
            full_range_str = f"Realistic (${r_usd:,.2f}) {r_pill}"
        range_lines.append(_box_line(full_range_str))

    lines = [
        f"╭{'─' * (width - 2)}╮",
        _box_line(f"🛡️  WHOLE BODY COMPUTE - LOCAL METAL SHIELD RECEIPT{hdr_suffix}"),
        f"├{'─' * (width - 2)}┤",
        *([_box_line(f"Project Filter:         {proj_filter}")] if proj_filter else []),
        _box_line(f"Bots Protected:         {bots_str}"),
        *([_box_line(f"Price Override:         ${price_rate:.2f}/1M")] if summary.get("price_override_active") else []),
        *(
            [
                _box_line(
                    f"Unified Dollars Saved:  ${headline_usd:,.2f} {unified_label}"
                )
            ]
            if headline_usd > usd_est + 0.005
            else []
        ),
        _box_line(usd_line),
        *range_lines,
        _box_line(f"Wall-Clock Time Saved:  {time_disp} net agent wait avoided"),
        _box_line(f"Subscription Runway:    {mult:.1f}x longer before 5-hour cap"),
        f"├{'─' * (width - 2)}┤",
        _box_line(f"Shield Interceptions:   {total_events:,} events ({actual_turns:,} turns)"),
        _box_line(f"Raw Tokens Shielded:    {raw_tok:,} tok"),
        _box_line(f"Compressed AST Sent:    {comp_tok:,} tok ({comp_pct:.1f}% reduction)"),
        _box_line(f"Direct Tokens Saved:    {saved_tok:,} tok (${usd_direct:,.2f} direct)"),
        _box_line(
            f"{cum_label} {cum_tok:,} tok (+${usd_reingest:,.2f} cache)"
            if usd_reingest > 0.005
            else f"{cum_label} {cum_tok:,} tok"
        ),
        *(
            [
                _box_line(
                    f"🤖 Subagents (Separate): {sub_calls:>3} runs  | "
                    f"{_fmt_tok_short(sub_direct)} direct | {_fmt_tok_short(sub_snow)} snow"
                )
            ]
            if sub_calls > 0
            else []
        ),
        *([_box_line(flush_line)] if flush_runs > 0 else []),
        *(
            [
                _box_line(
                    f"⚡ Workflows (Codified): {wf_runs:>3} runs  | "
                    f"{_fmt_tok_short(wf_tok)} saved | {wf_time_disp} saved (~${wf_usd:.2f})"
                )
            ]
            if wf_runs > 0
            else []
        ),
        *(
            [
                _box_line(
                    f"🔀 Proxy (Cache/Route): {proxy_calls:>3} reqs  | "
                    f"{proxy_cached} cached | ${proxy_usd:.2f} saved"
                )
            ]
            if proxy_calls > 0
            else []
        ),
        *(
            [
                _box_line(
                    f"🧠 Local/Hermes ($0):   {lh_local_runs} runs ({_fmt_tok_short(lh_local_tok)}) | "
                    f"Hermes {lh_hermes_calls} ({_fmt_tok_short(lh_hermes_tok)}, ~${lh_total_usd:.2f})"
                )
            ]
            if (lh_local_runs > 0 or lh_hermes_calls > 0)
            else []
        ),
        f"├{'─' * (width - 2)}┤",
        _box_line(f"Secrets Scrubbed:       {sec_blocked:,} leaked keys blocked"),
        _box_line(f"Hook Reflex Latency:    {hook_lat:.1f} ms ($0.00 local compute)"),
        *(
            [
                _box_line(
                    f"AST Slice Precision:    {float(summary.get('ast_precision_pct', 100.0)):.1f}% "
                    f"({int(summary.get('ast_slice_misses', 0)):,} re-reads / "
                    f"{int(summary.get('ast_slice_events', 0)):,} slices)"
                )
            ]
            if int(summary.get("ast_slice_events", 0) or 0) > 0
            else []
        ),
        _box_line(f"Local Metal Scout:      {scout_line_val}"),
        f"╰{'─' * (width - 2)}╯",
    ]

    by_event = summary.get("by_event_type") or {}
    by_action_mode = summary.get("by_action_mode") or {}
    cr_sub_rows = _expand_command_reflex_rows(by_action_mode) if isinstance(by_action_mode, dict) else []
    if by_event:
        lines.append("")
        lines.append("📊 Savings by Organ & Tool:")
        active_rows: list[tuple[str, dict[str, Any], float]] = []
        sec_only_rows: list[tuple[str, dict[str, Any]]] = []
        for etype, stats in by_event.items():
            if str(etype) == "command_reflex" and cr_sub_rows:
                for sub_name, sub_stats, sub_usd in cr_sub_rows:
                    if int(sub_stats.get("tokens_saved", 0) or 0) <= 0 and sub_usd <= 0.0:
                        sec_only_rows.append((sub_name, sub_stats))
                    else:
                        active_rows.append((sub_name, sub_stats, sub_usd))
                continue
            disp_name = ORGAN_DISPLAY_NAMES.get(str(etype), str(etype))
            ev_usd = float(stats.get("est_usd_saved", stats.get("usd_saved", 0.0)) or 0.0)
            if int(stats.get("tokens_saved", 0) or 0) <= 0 and ev_usd <= 0.0:
                sec_only_rows.append((disp_name, stats))
            else:
                active_rows.append((disp_name, stats, ev_usd))
        active_rows.sort(key=lambda item: (-item[2], -int(item[1].get("tokens_saved", 0) or 0)))

        lines.extend(
            [
                "┌───────────────────────────┬────────┬──────────────┬─────────┬────────────┬─────────┐",
                "│ Organ / Tool              │   Hits │ Tokens Saved │ $ Saved │ Time Saved │ Secrets │",
                "├───────────────────────────┼────────┼──────────────┼─────────┼────────────┼─────────┤",
            ]
        )
        for disp_name, stats, ev_usd in active_rows:
            ev_time_sec = max(0.0, float(stats.get("time_saved_sec", 0.0) or 0.0))
            ev_time_disp = str(stats.get("time_saved_display") or "").strip()
            if ev_time_disp.startswith("-"):
                ev_time_disp = ""
            t_str = ev_time_disp if (ev_time_disp and ev_time_sec > 0.0) else _format_duration_compact(ev_time_sec)
            lbl = disp_name[:24] + "…" if len(disp_name) > 25 else disp_name
            hits_s = f"{int(stats.get('events', 0) or 0):,}x"
            tok_s = f"{int(stats.get('tokens_saved', 0) or 0):,}"
            usd_s = f"${ev_usd:.2f}"
            sec_s = str(int(stats.get("secrets_blocked", 0) or 0))
            lines.append(
                f"│ {lbl:<25} │ {hits_s:>6} │ {tok_s:>12} │ {usd_s:>7} │ {t_str:>10} │ {sec_s:>7} │"
            )
        lines.append(
            "└───────────────────────────┴────────┴──────────────┴─────────┴────────────┴─────────┘"
        )
        if sec_only_rows:
            sec_parts = []
            for nm, st in sec_only_rows:
                ev_cnt = int(st.get("events", 0) or 0)
                sec_cnt = int(st.get("secrets_blocked", 0) or 0)
                if sec_cnt > 0:
                    sec_parts.append(f"{ev_cnt:,}x {nm} ({sec_cnt} secrets)")
                else:
                    sec_parts.append(f"{ev_cnt:,}x {nm}")
            lines.append(f"  🔒 Security Gates (0 tok): {' | '.join(sec_parts)}")
        lines.append("  💡 Tip: Run `body leaderboard` (or `body leaderboard --today`) for full file/app rankings.")

    roi_payload = summary.get("reflex_gate_roi")
    if isinstance(roi_payload, dict) and roi_payload.get("gates"):
        lines.append("")
        lines.extend(format_reflex_gate_roi_table(roi_payload))
    else:
        try:
            roi_fallback = build_reflex_gate_roi(
                by_event,
                window=str(summary.get("window") or "all"),
            )
            lines.append("")
            lines.extend(format_reflex_gate_roi_table(roi_fallback))
        except Exception:  # noqa: BLE001
            try:
                from whole_body_compute.local.reflex_gate import (
                    format_reflex_gate_status_lines,
                )

                lines.append("")
                lines.extend(format_reflex_gate_status_lines())
            except Exception:  # noqa: BLE001, S110
                pass

    wf_table_lines = format_deterministic_workflows_table(wf_stats) if isinstance(wf_stats, dict) else []
    if wf_table_lines:
        lines.append("")
        lines.extend(wf_table_lines)

    sub_table_lines = format_subagent_offload_table(sub_stats) if isinstance(sub_stats, dict) else []
    if sub_table_lines:
        lines.append("")
        lines.extend(sub_table_lines)

    return "\n".join(lines)


def format_subagent_offload_table(sub_stats: dict[str, Any], *, max_rows: int = 8) -> list[str]:
    """Render the Subagent Offload ROI breakdown table (Inline Parent -> Subagent -> Net Saved)."""
    by_type = sub_stats.get("by_type") or []
    if not by_type:
        return []

    parent_gross = float(sub_stats.get("est_parent_gross_usd", 0.0) or 0.0)
    sub_cost = float(sub_stats.get("est_subagent_cost_usd", 0.0) or 0.0)
    net_saved = float(sub_stats.get("est_usd_saved_net", 0.0) or 0.0)
    if parent_gross <= 0.0 and net_saved <= 0.0:
        return []

    wbc_q = sub_stats.get("wbc_quartet") or {}
    span_d = float(sub_stats.get("span_days", 0.0) or 0.0)
    mo_rr = float(sub_stats.get("monthly_net_run_rate_usd", 0.0) or 0.0)
    header_meta = f"Inline ${parent_gross:,.2f} -> Sub ${sub_cost:,.2f} = +${net_saved:,.2f} Net"
    if span_d >= 1.0:
        header_meta += f"  |  {round(span_d)}d"
        if mo_rr >= 1.0:
            header_meta += f" (~${mo_rr:,.0f}/mo)"

    ranked = sorted(
        by_type,
        key=lambda item: (
            -float(item.get("net_usd_saved", 0.0) or 0.0),
            -int(item.get("snowball_saved_tokens", 0) or 0),
            -int(item.get("calls", 0) or 0),
        ),
    )

    out = [
        f"🤖 Subagent Offload ROI ({header_meta}):",
        "┌──────────────────────┬───────┬──────┬──────────────┬───────────┬──────────┬───────────┐",
        "│ Subagent             │  Runs │ Days │ Snowball Cut │  Inline $ │    Sub $ │ Net Saved │",
        "├──────────────────────┼───────┼──────┼──────────────┼───────────┼──────────┼───────────┤",
    ]
    for item in ranked[:max_rows]:
        nm = str(item.get("agent_type") or "unknown")
        if len(nm) > 20:
            nm = nm[:19] + "…"
        calls = int(item.get("calls", 0) or 0)
        a_days = int(item.get("active_days", 0) or 0)
        snow_tok = int(item.get("snowball_saved_tokens", 0) or 0)
        if snow_tok >= 1_000_000:
            snow_s = f"{snow_tok / 1_000_000:.2f}M tok"
        elif snow_tok >= 1_000:
            snow_s = f"{snow_tok / 1_000:.1f}k tok"
        else:
            snow_s = f"{snow_tok:,} tok"
        inl_s = f"${float(item.get('parent_gross_usd', 0.0) or 0.0):,.2f}"
        sub_s = f"${float(item.get('subagent_cost_usd', 0.0) or 0.0):,.2f}"
        net_v = float(item.get("net_usd_saved", 0.0) or 0.0)
        net_s = f"${net_v:,.2f}"
        days_s = f"{a_days}d" if a_days > 0 else "—"
        out.append(
            f"│ {nm:<20} │ {calls:>5,} │ {days_s:>4} │ {snow_s:>12} │ {inl_s:>9} │ {sub_s:>8} │ {net_s:>9} │"
        )
    out.append(
        "└──────────────────────┴───────┴──────┴──────────────┴───────────┴──────────┴───────────┘"
    )
    wbc_calls = int(wbc_q.get("calls", 0) or 0)
    wbc_span = float(wbc_q.get("span_days", 0.0) or 0.0)
    if wbc_calls > 0 and wbc_span >= 1.0:
        wbc_net = float(wbc_q.get("net_usd_saved", 0.0) or 0.0)
        wbc_gross = float(wbc_q.get("parent_gross_usd", 0.0) or 0.0)
        wbc_sub = float(wbc_q.get("subagent_cost_usd", 0.0) or 0.0)
        wbc_mo = float(wbc_q.get("monthly_net_run_rate_usd", 0.0) or 0.0)
        out.append(
            f"  * WBC Quartet (`wbc-*`): {wbc_calls:,} runs over {round(wbc_span)}d "
            f"({wbc_q.get('first_date', '')} -> {wbc_q.get('last_date', '')}) | "
            f"${wbc_gross:,.2f} inline -> ${wbc_sub:,.2f} sub = +${wbc_net:,.2f} net (~${wbc_mo:,.0f}/mo)"
        )
    return out


def format_savings_leaderboard(summary: dict[str, Any], top_n: int = 15) -> str:
    """
    Render the ranked 4-board Savings Leaderboard (Tokens, USD, and Wall-Clock Time Saved).
    # [direct-edit]
    """
    win_label = str(summary.get("window") or "all").upper()
    proj_filter = str(summary.get("project_filter") or "").strip()
    price_rate = float(summary.get("price_per_m_usd", 3.00))
    total_events = int(summary.get("total_events", 0))
    actual_turns = int(summary.get("actual_turns_observed", total_events))
    saved_tok = int(summary.get("direct_tokens_saved", 0))
    cum_tok = int(summary.get("cumulative_tokens_saved", saved_tok))
    usd_est = float(summary.get("api_dollars_saved_est", 0.0))
    raw_time_sec = float(summary.get("time_saved_sec", 0.0) or 0.0)
    raw_time_disp = str(summary.get("time_saved_display") or "").strip()
    if raw_time_sec < 0.0 or raw_time_disp.startswith("-"):
        time_disp = _format_duration_compact(max(0.0, raw_time_sec))
    else:
        time_disp = raw_time_disp or _format_duration_compact(max(0.0, raw_time_sec))

    lb = summary.get("leaderboard") or {}
    organs_lb: list[dict[str, Any]] = lb.get("organs") or []
    targets_lb: list[dict[str, Any]] = (lb.get("targets") or [])[: max(1, int(top_n or 15))]
    bots_lb: list[dict[str, Any]] = lb.get("bots") or []
    sessions_lb: list[dict[str, Any]] = (lb.get("sessions") or [])[: min(10, max(1, int(top_n or 15)))]

    proj_line = [f"  • Project: {proj_filter}"] if proj_filter else []
    rate_note = (
        f"Price Override: ${price_rate:.2f}/1M"
        if summary.get("price_override_active")
        else (
            "Pricing: per-model ledger rates"
            if int(summary.get("distinct_model_rates", 1) or 1) > 1
            else f"Rate: ${price_rate:.2f}/1M"
        )
    )

    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗",
        f"║  🏆 WHOLE BODY COMPUTE - SAVINGS LEADERBOARD [{win_label:<5}] (TOKENS · USD · WALL-CLOCK TIME SAVED)        ║",
        "╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝",
        f"  • Window: {win_label}  |  Events: {total_events:,} ({actual_turns:,} turns)  |  {rate_note}",
        *proj_line,
        f"  • Total Saved: {saved_tok:,} direct tok ({cum_tok:,} cum.)  |  Est. USD: ${usd_est:,.2f}  |  Net Time Saved: {time_disp}",
        "",
        "  🥇 1. LEADERBOARD BY ORGAN GATE (WHAT MECHANISM SAVED THE MOST)",
        "  ┌──────┬──────────────────────────┬────────┬───────────────┬─────────┬──────────┬───────────┬────────────┐",
        "  │ Rank │ Organ Gate               │ Events │ Tokens Saved  │ Share % │ Direct $ │ Avg Lat   │ Time Saved │",
        "  ├──────┼──────────────────────────┼────────┼───────────────┼─────────┼──────────┼───────────┼────────────┤",
    ]
    if organs_lb:
        for row in organs_lb:
            lines.append(
                f"  │ #{int(row['rank']):<3} │ {row['event_type']!s:<24} │ {int(row['events']):>5}x │ "
                f"{int(row['tokens_saved']):>13,} │ {float(row['share_pct']):>6.1f}% │ "
                f"${float(row['usd_saved']):>7.2f} │ {float(row['avg_latency_ms']):>6.1f} ms │ "
                f"{row['time_saved_display']!s:>10} │"
            )
    else:
        lines.append("  │  --  │ No shield events recorded in this time window yet.                                             │")
    lines.append("  └──────┴──────────────────────────┴────────┴───────────────┴─────────┴──────────┴───────────┴────────────┘")

    sec_air = summary.get("security_airlock") or {}
    sec_scrubbed = int(sec_air.get("secrets_blocked", summary.get("secrets_blocked", 0)) or 0)
    sec_red_cnt = int(sec_air.get("secret_redaction_events", 0) or 0)
    vasc_cnt = int(sec_air.get("vascular_block_events", 0) or 0)
    sec_lat = float(sec_air.get("avg_latency_ms", 0.0) or 0.0)
    if sec_scrubbed > 0 or sec_red_cnt > 0 or vasc_cnt > 0:
        lines.extend([
            "",
            f"  🛡️ SECURITY & AIRLOCK FIREWALL  |  Secrets Scrubbed: {sec_scrubbed:,}  |  "  # noqa: ISC004
            f"Secret Redaction Gates: {sec_red_cnt:,}  |  Vascular / Command Blocks: {vasc_cnt:,}  |  "
            f"Avg Airlock Latency: {sec_lat:.1f} ms",
        ])

    lines.extend([
        "",
        f"  📂 2. TOP {len(targets_lb) if targets_lb else top_n} SHIELDED FILES, LOGS & DESKTOP APPS",
        "  ┌──────┬────────────────────────────────────┬──────────────────────┬───────┬────────┬──────────────┬────────────┐",
        "  │ Rank │ Target (File / Log / App)          │ Organ Gate           │ Hits  │ Comp % │ Tokens Saved │ Time Saved │",
        "  ├──────┼────────────────────────────────────┼──────────────────────┼───────┼────────┼──────────────┼────────────┤",
    ])
    if targets_lb:
        for row in targets_lb:
            tgt = " ".join(str(row["target"]).split())
            if len(tgt) > 34:
                tgt = tgt[:31] + "..."
            ev_lbl = str(row["event_type"])
            if len(ev_lbl) > 20:
                ev_lbl = ev_lbl[:20]
            lines.append(
                f"  │ #{int(row['rank']):<3} │ {tgt:<34} │ {ev_lbl:<20} │ {int(row['events']):>4}x │ "
                f"{float(row['compression_pct']):>5.1f}% │ {int(row['tokens_saved']):>12,} │ "
                f"{row['time_saved_display']!s:>10} │"
            )
    else:
        lines.append("  │  --  │ No target files or apps recorded in this time window yet.                                     │")
    lines.append("  └──────┴────────────────────────────────────┴──────────────────────┴───────┴────────┴──────────────┴────────────┘")

    lines.extend([
        "",
        "  🤖 3. LEADERBOARD BY AGENT HARNESS",
        "  ┌──────┬────────────────────┬────────┬────────┬────────────────┬──────────────────┬──────────┬────────────┐",
        "  │ Rank │ Bot Harness        │ Turns  │ Events │ Direct Tokens  │ Cumulative Tok   │ Est. USD │ Time Saved │",
        "  ├──────┼────────────────────┼────────┼────────┼────────────────┼──────────────────┼──────────┼────────────┤",
    ])
    if bots_lb:
        for row in bots_lb:
            lines.append(
                f"  │ #{int(row['rank']):<3} │ {row['bot_name']!s:<18} │ {int(row['actual_turns_observed']):>6,} │ "
                f"{int(row['events']):>5}x │ {int(row['tokens_saved']):>14,} │ "
                f"{int(row['cumulative_tokens_saved']):>16,} │ ${float(row['usd_saved']):>7.2f} │ "
                f"{row['time_saved_display']!s:>10} │"
            )
    else:
        lines.append("  │  --  │ No bot harnesses recorded in this time window yet.                                            │")
    lines.append("  └──────┴────────────────────┴────────┴────────┴────────────────┴──────────────────┴──────────┴────────────┘")

    if sessions_lb:
        lines.extend([
            "",
            f"  🧵 4. TOP {len(sessions_lb)} SESSIONS BY SHIELD LIFT",
            "  ┌──────┬──────────────────────────────────────┬──────────────┬────────┬───────────────┬──────────┬────────────┐",
            "  │ Rank │ Session / Conversation ID            │ Bot Harness  │ Events │ Tokens Saved  │ Est. USD │ Time Saved │",
            "  ├──────┼──────────────────────────────────────┼──────────────┼────────┼───────────────┼──────────┼────────────┤",
        ])
        for row in sessions_lb:
            sid = str(row["session_id"])
            if len(sid) > 36:
                sid = sid[:33] + "..."
            lines.append(
                f"  │ #{int(row['rank']):<3} │ {sid:<36} │ {row['bot_name']!s:<12} │ {int(row['events']):>5}x │ "
                f"{int(row['tokens_saved']):>13,} │ ${float(row['usd_saved']):>7.2f} │ "
                f"{row['time_saved_display']!s:>10} │"
            )
        lines.append("  └──────┴──────────────────────────────────────┴──────────────┴────────┴───────────────┴──────────┴────────────┘")

    lines.append("  💡 Filter windows: `body leaderboard --today` | `--window 24h` | `--window 7d` | `--top 25` | `--json`")
    lines.append("")
    return "\n".join(lines)


def format_coverage_gaps(report: dict[str, Any]) -> str:
    """Render plain-English coverage gap report for `body savings --gaps`."""
    hours = float(report.get("hours") or 5.0)
    ev_cnt = int(report.get("events_scanned") or 0)
    tools: list[dict[str, Any]] = report.get("tool_capture") or []
    read_leak: dict[str, Any] = report.get("unbounded_read_leakage") or {}
    shell_pfxs: list[dict[str, Any]] = report.get("top_uncompacted_shell_prefixes") or []
    grad_gates: list[dict[str, Any]] = report.get("graduated_reflex_gates") or []
    shadow_gates: list[dict[str, Any]] = report.get("shadow_reflex_gates") or []
    recs: list[str] = report.get("recommendations") or []

    lines = [
        f"🔍 WHOLE BODY COMPUTE - SHIELD COVERAGE GAPS (LAST {hours:g}H) - Missed Savings X-Ray",
        "─" * 96,
        f"  • Tool Calls Checked: {ev_cnt:,}  |  Log: {report.get('audit_path', '')}",
        "",
        "  1. SAVINGS BY TOOL (How often WBC stepped in to trim context vs. time spent)",
        "  ┌──────────────────────┬────────┬─────────┬──────────┬────────────┬────────────┬──────────┬──────────┐",
        "  │ Tool                 │  Calls │ Trimmed │ Trim %   │ Direct Tok │  Total Tok │ WBC Time │  Median  │",
        "  ├──────────────────────┼────────┼─────────┼──────────┼────────────┼────────────┼──────────┼──────────┤",
    ]
    if tools:
        for row in tools:
            t_lbl = f"{row['tool']}"[:20]
            lines.append(
                f"  │ {t_lbl:<20} │ {int(row['events']):>6,} │ {int(row['saving_events']):>7,} │ "
                f"{float(row['capture_rate_pct']):>7.1f}% │ {int(row['direct_tokens_saved']):>10,} │ "
                f"{int(row['total_tokens_saved']):>10,} │ {float(row['hook_overhead_s']):>6.2f} s │ "
                f"{float(row['p50_latency_ms']):>5.1f} ms │"
            )
    else:
        lines.append(
            "  │ (no calls in window) │      0 │       0 │     0.0% │          0 │          0 │   0.00 s │   0.0 ms │"
        )
    lines.append("  └──────────────────────┴────────┴─────────┴──────────┴────────────┴────────────┴──────────┴──────────┘")

    tot_unb = int(read_leak.get("blind_unbounded_reads", 0))
    auto_cnt = int(read_leak.get("auto_sliced_count", 0))
    leak_cnt = int(read_leak.get("unbounded_leak_count", 0))
    cap_pct = float(read_leak.get("capture_rate_pct", 0.0))
    unbounded_summary = (
        f"     • Whole-File Reads Attempted: {tot_unb:,}  |  Auto-Trimmed: {auto_cnt:,} ({cap_pct:.1f}%)  |  "
        f"Slipped Through Untrimmed: {leak_cnt:,}"
    )
    lines.extend(
        [
            "",
            "  2. WHOLE-FILE READS (Agents reading an entire file instead of specific lines)",
            unbounded_summary,
            "",
            "  3. NOISIEST TERMINAL COMMANDS (Ran repeatedly with zero output trimming)",
        ]
    )
    if shell_pfxs:
        for idx, item in enumerate(shell_pfxs, start=1):
            pfx_lbl = f"{item['prefix']}"
            lines.append(f"     {idx:>2}. {pfx_lbl:<34} {int(item['count']):>5,} untrimmed runs")
    else:
        lines.append("     (no untrimmed terminal commands in window)")

    lines.extend(
        [
            "",
            "  4. LEARNED SHORTCUT MODELS (Active now vs. still training in background)",
        ]
    )
    if grad_gates:
        active_list = ", ".join(
            f"{g['gate_id']} [{g['repo_key']}] ({float(g['cv_accuracy']) * 100:.1f}%)" for g in grad_gates
        )
        lines.append(f"     🟢 ACTIVE NOW ({len(grad_gates)}): {active_list}")
    if shadow_gates:
        for g in shadow_gates:
            lbl = f"{g['gate_id']} [{g['repo_key']}]"
            acc = float(g["cv_accuracy"]) * 100.0
            bar = float(g["graduation_threshold"]) * 100.0
            gap = float(g["accuracy_gap"]) * 100.0
            err = float(g["false_local_rate"]) * 100.0
            roll = float(g.get("rolling_audit_acc", 1.0)) * 100.0
            n_smp = int(g["sample_count"])
            if gap <= 0.0 and n_smp >= 50 and err <= 5.0 and roll >= 90.0:
                status_str = "✅ READY TO TURN ON (`body shield --bootstrap-reflex`)"
            else:
                needs = []
                if n_smp < 50:
                    needs.append(f"+{50 - n_smp} examples")
                if gap > 0.0:
                    gap_str = f"{max(0.01, gap):.2f}" if gap < 0.1 else f"{gap:.1f}"
                    needs.append(f"+{gap_str}% accuracy")
                if err > 5.0:
                    needs.append(f"error rate {err:.1f}% -> <=5%")
                if roll < 90.0:
                    needs.append(f"spot-check streak {roll:.0f}% -> >=90%")
                status_str = f"needs {', '.join(needs)}" if needs else "checking audit history"
            acc_str = f"{acc:>6.2f}%" if (0.0 < gap < 0.1) else f"{acc:>5.1f}%"
            lines.append(
                f"     ⏳ {lbl:<40} {n_smp:>4} examples | accuracy {acc_str} (goal {bar:.0f}%) -> {status_str}"
            )
    elif not grad_gates:
        lines.append("     (no shortcut models currently waiting in training)")

    roi_payload = report.get("reflex_gate_roi")
    if isinstance(roi_payload, dict) and roi_payload.get("gates"):
        lines.append("")
        lines.extend(
            format_reflex_gate_roi_table(
                roi_payload,
                indent="  ",
                title=f"REFLEX GATE ROI (LAST {hours:g}H  |  organ totals authoritative):",
            )
        )

    lines.extend(["", "  5. WHAT TO DO NEXT (Top 3 Wins)"])
    for idx, rec in enumerate(recs, start=1):
        lines.append(f"     {idx}. {rec}")
    lines.append("─" * 96)
    return "\n".join(lines)
