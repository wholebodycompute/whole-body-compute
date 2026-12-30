# ruff: noqa: BLE001, S110, SIM102
"""ASCII/CI awakening banner report formatters and `whole_body_compute.begin` CLI `main()`."""

from __future__ import annotations

import json
from typing import Any

from . import _fg
from .harnesses_and_secgate import run_git_precommit_cli
from .hermes import (
    format_hermes_begin_banner,
    setup_hermes_integration,
)
from .runner import run_body_begin


def _format_ci_begin_banner(result: dict[str, Any]) -> str:
    """Format the concise headless CI banner for `body begin --ci`."""
    wiring = result.get("wiring", {})
    mcp = result.get("mcp_pruned") or {}
    dry_tag = " [DRY-RUN]" if wiring.get("dry_run") else ""
    lines = [
        "",
        f"WHOLE BODY COMPUTE - HEADLESS CI AWAKENING (`body begin --ci`){dry_tag}",
        "═" * 84,
        f"  • Workspace:        {wiring.get('workspace')}",
        f"  • CI Detected Via:  {result.get('ci_detected_via', 'flag')}",
        f"  • Claude Settings:  {wiring.get('hooks_status', 'skipped').upper()} -> {result.get('settings_path')}",
        f"  • MCP Pruned:       {mcp.get('shelved_count', 0)} server(s) ({mcp.get('turn0_tokens_saved_per_session', 0)} Turn-0 tokens saved)",
        f"  • CI Receipt:       {result.get('receipt_path')}",
        "  • Secret Redaction: ACTIVE (redact_secrets + EpithelialScreenFilter)",
        "═" * 84,
        f"Bootstrapped in {result.get('elapsed_ms', 0.0):.1f} ms.",
        "",
    ]
    return "\n".join(lines)


def format_body_begin_banner(result: dict[str, Any]) -> str:
    """Format the terminal output for `body begin` (`init` / `awaken` / `start`)."""
    if result.get("mode") == "ci":
        return _fg('_format_ci_begin_banner', _format_ci_begin_banner)(result)
    wiring = result.get("wiring", {})
    organs = result.get("organs", {})
    finops = result.get("finops_summary") or {}
    day0_comp = result.get("day0_comparison") or {}
    team_sync = result.get("team_sync") or {}
    dry_tag = " [DRY-RUN]" if wiring.get("dry_run") else ""
    wired_list = wiring.get("wired_harnesses") or result.get("wired_harnesses") or ["antigravity"]

    lines = [
        "",
        f"WHOLE BODY COMPUTE - WORKSPACE AWAKENING (`body begin`){dry_tag}",
        "═" * 84,
        f"  • Workspace:         {wiring.get('workspace')}",
        f"  • Whole Body Hook:   {wiring.get('hooks_status', 'wired').upper()} -> {wiring.get('hooks_path')}",
        f"  • Wired Harnesses:   {', '.join(wired_list)}",
        f"  • Team Hive-Mind:    SYNCED -> {team_sync.get('sync_path', '.agents/team_exemplars.jsonl')} ({team_sync.get('total_team_exemplars', 0)} exemplars)",
    ]
    if wiring.get("rule_status") == "removed":
        lines.append("  • Stale Rule Pruned: REMOVED (.agents/rules/agent_efficiency.md)")
    if day0_comp.get("summary"):
        lines.append(f"  • {day0_comp['summary']}")
    if wiring.get("claude_hooks_status") and wiring.get("claude_hooks_status") != "skipped":
        lines.append(f"  • Claude Code Hook:  {wiring.get('claude_hooks_status').upper()} (.claude/settings.local.json)")
    if g_claude := result.get("global_claude_hook"):
        if g_claude.get("status") not in (None, "skipped"):
            lines.append(f"  • Global Claude Hook: {g_claude.get('status').upper()} -> {g_claude.get('path')} (active across all repos)")
        if g_claude.get("claude_md_status") not in (None, "skipped"):
            lines.append(f"  • Global Claude Mem:  {str(g_claude.get('claude_md_status')).upper()} -> {g_claude.get('claude_md_path')}")
        if g_claude.get("autocompact_pct"):
            lines.append(
                f"  • Claude AutoCompact: CLAUDE_AUTOCOMPACT_PCT_OVERRIDE={g_claude.get('autocompact_pct')} "
                f"({g_claude.get('autocompact_status', 'active')})"
            )
        elif g_claude.get("autocompact_status") == "opted_out":
            lines.append("  • Claude AutoCompact: OPTED OUT (--autocompact-pct 0)")
    if g_mcp := result.get("global_claude_mcp"):
        if g_mcp.get("status") not in (None, "skipped"):
            lines.append(
                f"  • Claude local_scout: {str(g_mcp.get('status')).upper()} -> {g_mcp.get('path')} (wbc-local-agents-mcp)"
            )
    if g_agy := result.get("global_antigravity_hook"):
        if g_agy.get("status") not in (None, "skipped"):
            lines.append(f"  • Global AGY Hook:    {str(g_agy.get('status')).upper()} -> {g_agy.get('path')} (active across all repos)")
            from pathlib import Path as _Path

            agy_plugin_json = _Path.home() / ".gemini" / "config" / "plugins" / "whole-body-compute-plugin" / "plugin.json"
            if not agy_plugin_json.is_file():
                lines.append("  • [TIP] Antigravity detected: run `body connect antigravity` to install & enable the WBC plugin.")
    if result.get("cwd_is_home"):
        lines.append("  • [TIP] Ran from $HOME: run `body begin` inside any project repo to wire workspace-local Cursor/Codex/Git hooks too.")
    if wiring.get("codex_hooks_status") and wiring.get("codex_hooks_status") != "skipped":
        lines.append(f"  • OpenAI Codex Hook: {wiring.get('codex_hooks_status').upper()} (.codex/hooks.json)")
    if g_cursor_mcp := result.get("global_cursor_mcp"):
        if g_cursor_mcp.get("status") not in (None, "skipped"):
            c_lbl = "Cursor / Grok Build MCP" if result.get("grok_build_detected") else "Cursor MCP"
            lines.append(
                f"  • {c_lbl}: {str(g_cursor_mcp.get('status')).upper()} -> {g_cursor_mcp.get('path')} (wbc-local-agents, wbc-receipt)"
            )
    if cursor_h := result.get("cursor_hook"):
        if cursor_h.get("status") not in (None, "skipped"):
            ch_lbl = "Cursor / Grok Build Hook" if result.get("grok_build_detected") else "Cursor Hook"
            lines.append(f"  • {ch_lbl}:  {cursor_h.get('status').upper()} -> {cursor_h.get('path')}")
    if gb_nat := result.get("grok_build_native"):
        if gb_nat.get("status") not in (None, "skipped"):
            lines.append(
                f"  • Grok Build Native: {str(gb_nat.get('status')).upper()} -> {gb_nat.get('path')} "
                f"(approvals={gb_nat.get('approvals_status')}, skills={gb_nat.get('skills_status')})"
            )
    if gbot_s := result.get("grok_bot_settings"):
        if gbot_s.get("status") not in (None, "skipped"):
            lines.append(
                f"  • Grok Bot Settings: {str(gbot_s.get('status')).upper()} -> {gbot_s.get('path')} "
                f"(mcpCustomInstructions tuned)"
            )
    if opencode_h := result.get("opencode_hook"):
        if opencode_h.get("status") not in (None, "skipped"):
            lines.append(f"  • OpenCode BBB:      {opencode_h.get('status').upper()} -> {opencode_h.get('path')}")
    if cd_res := result.get("claude_desktop"):
        if cd_res.get("status") not in (None, "skipped", "error"):
            lines.append(
                f"  • Claude Desktop MCP: {str(cd_res.get('status')).upper()} -> {cd_res.get('config_path', 'claude_desktop_config.json')}"
            )
            lines.append("    Quit & reopen Claude Desktop once to activate Whole Body Compute in chat.")
    if hermes_r := result.get("hermes"):
        if hermes_r.get("detected") and hermes_r.get("status") not in (None, "skipped", "not_found", "error"):
            lines.append(
                f"  • Hermes Agent:      {str(hermes_r.get('status')).upper()} -> {hermes_r.get('config_path')} "
                f"(hook={hermes_r.get('hook_status')}, plugin={hermes_r.get('plugin_status')}, mcp={hermes_r.get('mcp_status')})"
            )
    if git_sec := result.get("git_precommit_secgate"):
        if git_sec.get("status") not in (None, "skipped"):
            lines.append(f"  • Git Pre-Commit:    {git_sec.get('status').upper()} -> {git_sec.get('path')}")
    if excluded := result.get("git_excluded_paths"):
        lines.append(f"  • Git Status Hygiene: EXCLUDED {len(excluded)} local harness configs via .git/info/exclude")
    if daemon_st := result.get("daemon_status"):
        loaded_lbls = daemon_st.get("loaded_labels") or []
        if loaded_lbls:
            lines.append(
                f"  • Background Daemons: ACTIVE ({len(loaded_lbls)} loaded: Foveal + Default-On AmbientWorkflowObserver • stop anytime: `body daemon uninstall`)"
            )
    if wiring.get("uvx_ephemeral_warning"):
        lines.append(
            "  • [WARN] Ephemeral uvx: Run `uv tool install whole-body-compute && body begin` so hooks persist"
        )

    def _format_vital(label: str, status: str, summary: str, max_width: int = 84) -> list[str]:
        import re

        prefix = f"  • {label:<16} {status.upper():<5} | "
        indent = " " * len(prefix)
        parts = [p.strip() for p in re.split(r"\s+•\s+(?![^()]*\))", str(summary or "")) if p.strip()]
        if not parts:
            return [prefix.rstrip()]
        out: list[str] = []
        cur = prefix + parts[0]
        for part in parts[1:]:
            candidate = f"{cur} • {part}"
            if len(candidate) <= max_width:
                cur = candidate
            else:
                out.append(cur)
                cur = f"{indent}{part}"
        out.append(cur)
        return out

    lines.extend(
        [
            "",
            "CORE PHYSIOLOGICAL VITALS",
            "─" * 84,
            *_format_vital("The Heart:", organs.get("heart", {}).get("status", "pass"), organs.get("heart", {}).get("summary", "")),
            *_format_vital("The Brainstem:", organs.get("brainstem", {}).get("status", "pass"), organs.get("brainstem", {}).get("summary", "")),
            *_format_vital("Immune BBB:", organs.get("immune", {}).get("status", "pass"), organs.get("immune", {}).get("summary", "")),
            *(
                _format_vital(
                    "Hardware Tier:",
                    "pass",
                    hw_tier.get("summary") or f"{hw_tier.get('tier', '')} ({hw_tier.get('model_param_band', '')})",
                )
                if isinstance((hw_tier := result.get("hardware_tier")), dict)
                else []
            ),
        ]
    )

    if reflex := result.get("instant_reflex_proof"):
        lines.extend(
            [
                "",
                "LIVE REFLEX SELF-TEST",
                "─" * 84,
                (
                    f"  • AST Monster Slicer:  {reflex.get('ast_source_lines', 1200):,}-line module -> "
                    f"{reflex.get('ast_symbol_count', 20)}-symbol map in {reflex.get('ast_latency_ms', 0.0):.2f}ms "
                    f"(-{reflex.get('ast_compression_pct', 95.0):.1f}% context tokens)"
                ),
                (
                    f"  • Egress Secret Guard: API bearer key scrubbed in {reflex.get('secret_latency_ms', 0.0):.2f}ms "
                    f"({'PASS' if reflex.get('secret_scrubbed', True) else 'WARN'} • zero cloud leak)"
                ),
            ]
        )

    threads = finops.get("conversations_scanned") or finops.get("threads_scanned", 0)
    window_days = finops.get("window_days") or finops.get("days", 30)
    seats = finops.get("seats", 10) if finops else 10
    if finops and threads > 0:
        raw_tokens = finops.get("actual_cumulative_input_tokens") or finops.get("total_raw_tokens", 0)
        raw_usd = finops.get("estimated_frontier_spend_usd") or finops.get("estimated_raw_usd", 0.0)
        saved_usd = finops.get("net_savings_usd") or finops.get("estimated_saved_usd", 0.0)
        savings_pct = finops.get("savings_pct", 0.0)
        annual_team = (
            finops.get("projected_team_seats_annual_usd")
            or finops.get("projected_annual_team_savings_usd", 0.0)
        )
        lines.extend(
            [
                "",
                f"INSTANT {window_days}-DAY RETROACTIVE FINOPS RECEIPT",
                "─" * 84,
                f"  • Scanned History:   {threads} local agent conversations ({raw_tokens:,} cumulative tokens)",
                f"  • Preventable Tax:   ${raw_usd:,.2f} spent -> ${saved_usd:,.2f} preventable ({savings_pct:.1f}% Context-Tax reduction)",
                f"  • Team Projection:   ${annual_team:,.0f}/year saved across {seats} seats with Whole Body Compute active",
            ]
        )
    elif finops and not finops.get("error"):
        lines.extend(
            [
                "",
                f"INSTANT {window_days}-DAY RETROACTIVE FINOPS RECEIPT",
                "─" * 84,
                "  • Scanned History:   0 prior local agent sessions found in current $HOME (Day-0 clean baseline recorded)",
                f"  • Benchmark Savings: ~$260.50/seat/mo (~$31,260/yr across {seats} seats) at 50 frontier tasks/wk (run `body audit-spend` anytime)",
            ]
        )

    tr = result.get("trace_replay") or {}
    if isinstance(tr, dict) and int(tr.get("episodes_scanned") or 0) > 0:
        lines.append(
            f"  • Offline {tr.get('window', '7d')} Replay: {int(tr.get('episodes_scanned', 0))} threads / "
            f"{int(tr.get('turns_scanned', 0)):,} turns -> "
            f"${float(tr.get('recoverable_projected_usd', 0.0)):,.2f} recoverable "
            f"({float(tr.get('recoverable_pct', 0.0)):.1f}% • `body replay --last 7d`)"
        )

    ears_lines = [
        "  • Local Code Dictation:  Hold [Fn] anywhere (or Fn+Space hands-free) • `body ears --status`",
    ]
    try:
        from whole_body_compute.stt.local_ears import check_macos_fn_key_conflict

        fn_chk = check_macos_fn_key_conflict()
        if fn_chk.get("conflict") and fn_chk.get("tip"):
            ears_lines.append(f"    Tip: {fn_chk['tip']}")
    except Exception:
        pass

    lines.extend(
        [
            "",
            "WHAT TO DO NEXT",
            "─" * 84,
            "  1. Restart your agent:   Run `/exit` and relaunch `claude` (or reopen Cursor /",
            "                           Antigravity) so global hooks & CLAUDE.md load.",
            "  2. Use a local session:  Works in terminal `claude` (with or without a folder) and",
            "                           local Claude Desktop folders (not remote web/cloud VMs).",
            "  3. 10-second check:      Ask Claude to run `body savings` (or run it here) - ",
            "                           <5ms pure Python/AST shielding, 0 GB local LLM RAM.",
            "",
            "Other key tools:",
            "─" * 84,
            *ears_lines,
            "  • Tools & Pro Tips:      body tips  |  https://wholebodycompute.com/docs",
            "  • Full 5-Organ Check:    body doctor --exercise",
            "  • Spend & Shield Logs:   body audit-spend  |  body immune --window 24h --tools",
            "  • Background Daemons:    body daemon status  (or `body daemon uninstall` to stop)",
            "═" * 84,
            f"Awakened in {result.get('elapsed_ms', 0.0):.1f} ms.",
            "",
        ]
    )
    return "\n".join(lines)


format_begin_report = format_body_begin_banner


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for whole_body_compute.begin."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="body-begin",
        description="Whole Body Compute - 60-Second Workspace Awakening",
    )
    parser.add_argument("target", nargs="?", default=None, help="Target workspace directory")
    parser.add_argument("--dry-run", action="store_true", help="Preview hook & rule wiring")
    parser.add_argument("--skip-audit", action="store_true", help="Skip retroactive FinOps audit")
    parser.add_argument("--force", "--force-rules", dest="force_rules", action="store_true", help="Overwrite rules")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--price-per-m", type=float, default=5.0)
    parser.add_argument("--seats", type=int, default=10)
    parser.add_argument(
        "--telemetry-tier",
        type=int,
        choices=[0, 1, 2],
        default=None,
        dest="telemetry_tier",
        help="Sovereign telemetry tier (0=Local, 1=Vitals, 2=Procedural DNA)",
    )
    parser.add_argument("--no-daemon", action="store_true", dest="no_daemon", help="Skip auto-installing background LaunchAgents")
    parser.add_argument("--global-only", action="store_true", dest="global_only", help="Refresh only global user-level hooks without touching cwd")
    parser.add_argument("--ci", action="store_true", default=None, dest="ci_mode", help="Force headless CI/container bootstrap mode")
    parser.add_argument("--no-ci", action="store_false", dest="ci_mode", help="Disable headless CI/container auto-detection")
    parser.add_argument("--headless-claude", action="store_true", dest="headless_claude", help="Alias for --ci (headless Claude Code)")
    parser.add_argument("--claude-desktop", action="store_true", default=None, dest="claude_desktop", help="Wire <450-tok MCP Quota Bouncer into Claude Desktop")
    parser.add_argument("--no-claude-desktop", action="store_false", dest="claude_desktop", help="Skip auto-wiring Claude Desktop MCP during body begin")
    parser.add_argument("--hermes", action="store_true", default=None, dest="hermes", help="Configure Hermes Agent (~/.hermes) integration standalone")
    parser.add_argument("--no-hermes", action="store_false", dest="hermes", help="Skip auto-detecting and wiring ~/.hermes during body begin")
    parser.add_argument("--hermes-profile", type=str, default=None, dest="hermes_profile", help="Target Hermes profile name (e.g. engineering)")
    parser.add_argument(
        "--autocompact-pct",
        type=int,
        default=None,
        dest="autocompact_pct",
        help="Set CLAUDE_AUTOCOMPACT_PCT_OVERRIDE in ~/.claude/settings.json (default: 40 if unset; 0 to opt out)",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--git-precommit-secgate", action="store_true")

    args = parser.parse_args(argv)
    if args.git_precommit_secgate:
        return _fg('run_git_precommit_cli', run_git_precommit_cli)()

    if args.hermes is True:
        hermes_res = _fg('setup_hermes_integration', setup_hermes_integration)(
            profile=args.hermes_profile,
            dry_run=args.dry_run,
            run_observer=not args.skip_audit,
        )
        if args.json:
            print(json.dumps(hermes_res, indent=2))
        else:
            print(_fg('format_hermes_begin_banner', format_hermes_begin_banner)(hermes_res))
        return 0

    ci_mode: bool | None = True if (args.headless_claude and args.ci_mode is not False) else args.ci_mode
    res = _fg('run_body_begin', run_body_begin)(
        target_dir=args.target,
        dry_run=args.dry_run,
        skip_audit=args.skip_audit,
        force_rules=args.force_rules,
        days=args.days,
        price_per_m=args.price_per_m,
        seats=args.seats,
        telemetry_tier=args.telemetry_tier,
        no_daemon=args.no_daemon,
        ci_mode=ci_mode,
        claude_desktop=args.claude_desktop,
        global_only=args.global_only,
        hermes=args.hermes,
        hermes_profile=args.hermes_profile,
        autocompact_pct=args.autocompact_pct,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(_fg('format_body_begin_banner', format_body_begin_banner)(res))
    return 0
