# ruff: noqa: B023, BLE001, ISC004, S110
"""AGENTS.md search, Pro upgrade cards, and Blood-Brain Barrier (`cmd_immune`) handlers."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def _raw_search_agents_docs(
    query: str,
    docs_dir: Any = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Zero-dependency raw-file fallback over `.agents/*.md` for Community/open-core builds."""
    import re
    from pathlib import Path

    query_clean = (query or "").strip()
    if not query_clean:
        return []

    target_dir = Path(docs_dir) if docs_dir is not None else (Path.cwd() / ".agents")
    if not target_dir.is_dir():
        return []

    heading_re = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})")
    tok_re = re.compile(r"[a-z0-9][a-z0-9_\-]*")
    query_lower = query_clean.lower()

    tokens: list[str] = []
    seen_tok: set[str] = set()
    for tok in tok_re.findall(query_lower):
        if tok not in seen_tok:
            seen_tok.add(tok)
            tokens.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]+", tok):
                if len(part) >= 2 and part not in seen_tok:
                    seen_tok.add(part)
                    tokens.append(part)

    results: list[dict[str, Any]] = []
    for md_path in sorted(p for p in target_dir.glob("*.md") if p.is_file()):
        try:
            text = md_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        try:
            rel_path = md_path.resolve().relative_to(target_dir.resolve().parent).as_posix()
        except Exception:
            rel_path = f"{target_dir.name}/{md_path.name}"

        lines = text.splitlines()
        cur_heading = ""
        cur_start = 1
        cur_lines: list[str] = []
        in_fence = False
        fence_char = ""
        fence_len = 0
        sections: list[tuple[str, int, int, str]] = []

        def _flush(end_ln: int) -> None:
            if not cur_lines:
                return
            body_txt = "\n".join(cur_lines).strip()
            if body_txt or cur_heading:
                sections.append((cur_heading or md_path.stem, cur_start, end_ln, body_txt))

        for idx, line in enumerate(lines, start=1):
            fm = fence_re.match(line)
            if fm:
                marker = fm.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len:
                    in_fence = False
                cur_lines.append(line)
                continue
            if not in_fence:
                hm = heading_re.match(line)
                if hm:
                    if cur_lines:
                        _flush(idx - 1)
                    cur_heading = hm.group(2).strip()
                    cur_start = idx
                    cur_lines = [line]
                    continue
            cur_lines.append(line)
        _flush(len(lines))

        fname_lower = md_path.stem.lower()
        for heading, ls, le, body_txt in sections:
            h_low = heading.lower()
            b_low = body_txt.lower()
            sc = 0.0
            if query_lower in h_low:
                sc += 12.0
            if query_lower in b_low:
                sc += 6.0
            if query_lower in fname_lower:
                sc += 4.0
            for tok in tokens:
                if tok in h_low:
                    sc += 4.0
                if tok in fname_lower:
                    sc += 2.0
                hits = b_low.count(tok)
                if hits:
                    sc += min(hits, 5) * 1.2
            if sc <= 0.0:
                continue
            compact = re.sub(r"\s+", " ", body_txt).strip()
            snippet = compact if len(compact) <= 220 else compact[:219].rstrip() + "…"
            results.append(
                {
                    "file_path": rel_path,
                    "heading": heading,
                    "line_start": ls,
                    "line_end": le,
                    "anchor": f"{rel_path}:L{ls}-L{le}",
                    "snippet": snippet,
                    "score": round(sc, 3),
                }
            )

    results.sort(key=lambda r: (-float(r["score"]), r["file_path"], int(r["line_start"])))
    return results[: max(1, int(limit))]


def _resolve_pro_gate_key_and_pitch(cmd: str) -> tuple[str, str]:
    """Map CLI command to canonical PostHog feature gate key and tailored unlock pitch."""
    if cmd in ("team-sync", "hive-sync", "share-exemplars"):
        return (
            "team_sync",
            "Unlock Shared Team Exemplar Sync (`body team-sync`), CFO Multi-Seat Rollups & Policy:",
        )
    if cmd in ("memory", "hippocampus"):
        return (
            "hippocampus_memory",
            "Unlock Hippocampus Memory Graph (`--remember`, `--recall`, `--deja-vu`) & State Capsules:",
        )
    if cmd in ("sleep", "rem-sleep"):
        return (
            "rem_sleep_lora",
            "Unlock 3:30 AM Nocturnal REM LoRA Distillation, Habit Promotion & Unlimited BBB:",
        )
    if cmd in ("hud", "dashboard", "logs", "history", "telemetry_dashboard"):
        return (
            "telemetry_dashboard",
            "Unlock Full HUD & `body logs` (free CLI: `body coach`, `body audit-spend`):",
        )
    return (
        "glymphatic_flush",
        "Unlock Zero-Click Glymphatic Flush (`body flush --auto`), Hippocampus & Unlimited BBB:",
    )


def _build_local_roi_proof_lines() -> list[str]:
    """Build personalized local token/savings proof lines when local ledger data exists."""
    try:
        from whole_body_compute.shield import get_savings_summary

        s_all = get_savings_summary(window="all")
        total_gates = int(s_all.get("total_events", 0) or 0)
        cum_saved = int(s_all.get("cumulative_tokens_saved", 0) or 0)
        usd_saved = float(s_all.get("estimated_usd_saved") or s_all.get("api_dollars_saved_est", 0.0) or 0.0)
        if total_gates > 0 and cum_saved > 0:
            tok_label = (
                f"{cum_saved / 1_000_000:.2f}M"
                if cum_saved >= 1_000_000
                else f"{cum_saved / 1_000:.1f}K"
            )
            line1 = f"Your Local Shield Ledger: {total_gates:,} BBB gates • {tok_label} tokens shielded"
            line2 = f"  • Est. Cloud Spend Already Saved: ${usd_saved:.2f} (Pro is $29/mo -> instant ROI)"
            return [f"║  {line1:<74} ║", f"║  {line2:<74} ║"]
    except Exception:
        pass
    return [
        "║  SWE-bench_Verified (k=3, 60 Trials, N=10 Repos, 100% Pass^3 30/30):         ║",
        "║    • 1.48x Context (-32.4%, 203.08M->137.23M) • 1.52x Net Context (-34.3%)   ║",
        "║    • 1.34x Billed Input Runway (-25.6%, -16.7% med) • -18.8% Agent Turns    ║",
    ]


def render_pro_upgrade_card(
    cmd: str,
    exc: BaseException,
    is_json: bool = False,
) -> int:
    """
    Render a clean, friendly PLG Upgrade Card (or structured JSON payload) when an
    Open-Core Community user invokes a Pro ($29/mo) or Team ($79/seat/mo) command.
    Returns exit code 2 (zero raw Python stack trace).
    """
    is_team_cmd = cmd in ("team-sync", "hive-sync", "share-exemplars")
    required_tier = "team" if is_team_cmd else "pro"
    tier_label = "Team Hive-Mind ($79/seat/mo)" if is_team_cmd else "Pro ($29/mo)"
    monthly_usd = 79.0 if is_team_cmd else 29.0
    gate_key, feature_pitch = _resolve_pro_gate_key_and_pitch(cmd)
    upgrade_url = "https://wholebodycompute.com/pricing"
    checkout_url = f"https://wholebodycompute.com/checkout/{required_tier}"
    open_checkout_cmd = (
        "body upgrade --open team" if is_team_cmd else "body upgrade --open"
    )
    activate_cmd = "body license --activate <POLAR_KEY>"
    raw_msg = str(exc).strip() or f"Requires Whole Body Compute {tier_label} -> {upgrade_url}"
    companion_missing = False
    cohort_id = ""

    try:
        from whole_body_compute.procedural_telemetry import TelemetryConsentManager

        cohort_id = TelemetryConsentManager().get_cohort_id()
    except Exception:
        cohort_id = ""

    try:
        from whole_body_compute.license import LicenseManager, build_checkout_url
        from whole_body_compute.pro_loader import discover_pro_plugin_status

        checkout_url = build_checkout_url(
            required_tier,
            surface=f"cli_paywall_{cmd}",
            cohort_id=cohort_id or None,
        )
        if cohort_id:
            upgrade_url = f"https://wholebodycompute.com/pricing?cohort_id={cohort_id}"

        gate_res = LicenseManager().check_feature_gate(gate_key)
        if gate_res.get("allowed") and not discover_pro_plugin_status().get("distribution_installed"):
            companion_missing = True
            activate_cmd = "body license --reinstall-wheel"
            raw_msg = (
                "Active license verified, but `whole-body-compute-pro` is not installed in this Python environment. "
                "Run: body license --reinstall-wheel"
            )
    except Exception:
        companion_missing = False

    if is_json:
        payload_out = {
            "status": "upgrade_required",
            "command": cmd,
            "feature": gate_key,
            "required_tier": required_tier,
            "tier_label": tier_label,
            "monthly_usd": monthly_usd,
            "message": raw_msg,
            "open_checkout_command": open_checkout_cmd,
            "activate_command": activate_cmd,
            "upgrade_url": upgrade_url,
            "checkout_url": checkout_url,
            "swebench_k3_benchmark": {
                "context_efficiency_multiple": 1.48,
                "context_reduction_pct": 32.4,
                "net_task_context_efficiency_multiple": 1.52,
                "net_task_context_reduction_pct": 34.3,
                "billed_input_runway_multiple": 1.34,
                "billed_input_reduction_pct": 25.6,
                "turn_reduction_pct": 18.8,
                "pass_pow_3_pct": 100.0,
            },
        }
        if companion_missing:
            payload_out["reason"] = "companion_wheel_missing"
        print(json.dumps(payload_out, indent=2))
        return 2

    cmd_display = f"`body {cmd}`"
    short_checkout = (
        f"https://wholebodycompute.com/checkout/{required_tier}?cohort_id={cohort_id}"
        if cohort_id
        else f"https://wholebodycompute.com/checkout/{required_tier}"
    )
    from whole_body_compute.license import TIER_CATALOG

    comm_tier = TIER_CATALOG.get("community", {})
    comm_bbb_lim = comm_tier.get("daily_interception_limit", 100)
    comm_off_lim = comm_tier.get("daily_silicon_offload_limit")
    comm_bbb_str = "Unlimited BBB Shields" if comm_bbb_lim is None else f"{comm_bbb_lim}/day BBB Shields"
    comm_off_str = "Unlimited Silicon Offloads" if comm_off_lim is None else f"{comm_off_lim}/day Silicon Offloads"
    comm_quota_line = f"Quotas: {comm_bbb_str} • {comm_off_str}"

    proof_lines = _build_local_roi_proof_lines()
    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════════════════════╗",
        "║         WHOLE BODY COMPUTE - PRO / TEAM SOVEREIGN UPGRADE REQUIRED           ║",
        "╠══════════════════════════════════════════════════════════════════════════════╣",
        f"║  Command:        {cmd_display:<59} ║",
        f"║  Required Tier:  {tier_label:<59} ║",
        "╠══════════════════════════════════════════════════════════════════════════════╣",
        "║  Open-Core Community includes unlimited `body audit-spend`, `body context`,  ║",
        "║  `body begin`, `body eyes`, `body hands` (100% Free Forever).                ║",
        f"║  {comm_quota_line:<74}  ║",
        "║                                                                              ║",
        *proof_lines,
        "║                                                                              ║",
        f"║  {feature_pitch:<74} ║",
        "║                                                                              ║",
        f"║    1. Open Checkout:   {open_checkout_cmd:<53} ║",
        f"║    2. Direct URL:      {short_checkout:<53} ║",
        f"║    3. Activate Key:    {activate_cmd:<53} ║",
        "╚══════════════════════════════════════════════════════════════════════════════╝",
        "",
    ]
    print("\n".join(lines))
    return 2


def cmd_immune(args: argparse.Namespace) -> int:
    """Execute The Blood-Brain Barrier (`body bbb` / `body immune`) check or `<5ms` Airlock Blob Vault lookup."""
    blob_id = getattr(args, "blob", None)
    is_json = getattr(args, "json", False)
    if blob_id:
        from whole_body_compute.organs.immune_vault import read_airlock_blob_slice

        lines_spec = getattr(args, "lines", None)
        res = read_airlock_blob_slice(blob_id=str(blob_id), lines_spec=lines_spec)
        if is_json:
            print(json.dumps(res, indent=2))
        elif res.get("found"):
            print(res["formatted"])
        else:
            print(f"[FAIL] {res.get('error', 'Airlock blob not found')}", file=sys.stderr)
        return 0 if res.get("found") else 1

    if getattr(args, "rotate_logs", False):
        from whole_body_compute.organs.immune_slicers import rotate_immune_audit_log

        rot_res = rotate_immune_audit_log(force=False)
        if is_json:
            print(json.dumps(rot_res, indent=2))
        elif rot_res.get("rotated"):
            prev_mb = float(rot_res.get("previous_size_bytes", 0)) / (1024 * 1024)
            new_mb = float(rot_res.get("size_bytes", 0)) / (1024 * 1024)
            print(
                f"[OK] Rotated {rot_res.get('path')} ({prev_mb:.2f} MiB -> {new_mb:.2f} MiB; "
                f"archives: {', '.join(rot_res.get('archives') or [])})"
            )
        else:
            sz_mb = float(rot_res.get("size_bytes", 0)) / (1024 * 1024)
            max_mb = float(rot_res.get("max_bytes", 0)) / (1024 * 1024)
            print(
                f"[INFO]  Audit log rotation skipped ({rot_res.get('reason', 'below_threshold')}: "
                f"{sz_mb:.2f} MiB <= {max_mb:.2f} MiB)"
            )
        return 0

    if getattr(args, "watch", False):
        from whole_body_compute.organs.immune_stream import run_bbb_live_stream

        return run_bbb_live_stream(
            bot=getattr(args, "bot", "all") or "all",
            show_hooks=bool(getattr(args, "hooks", False)),
            show_prompt=bool(getattr(args, "show_prompt", False)),
        )

    import whole_body_compute.cli.handlers as _self
    from whole_body_compute.organs.immune import (
        format_immune_scorecard_table,
        get_immune_pre_post_scorecard,
    )
    organ_res = _self.check_organ_immune_system()
    window = getattr(args, "window", "all") or "all"
    bot = getattr(args, "bot", "all") or "all"
    show_tools = getattr(args, "tools", False)
    show_blocked = getattr(args, "blocked", False)
    show_hooks = getattr(args, "hooks", False)

    sc = get_immune_pre_post_scorecard(
        limit=50,
        window=window,
        show_tools=show_tools,
        show_blocked=show_blocked,
        bot=bot,
    )

    if is_json:
        organ_res["pre_post_scorecard"] = sc
        if show_tools:
            organ_res["tools_breakdown"] = sc.get("tools_breakdown", {})
        if show_blocked:
            organ_res["top_blocked"] = sc.get("top_blocked", [])
        print(json.dumps(organ_res, indent=2))
    else:
        fake_report = {
            "timestamp": 0,
            "elapsed_ms": organ_res.get("latency_ms", 0.0),
            "overall_status": organ_res.get("status", "pass"),
            "total_organs": 1,
            "organs": [organ_res],
        }
        print(_self.format_organ_doctor_table(fake_report))
        print(
            format_immune_scorecard_table(
                limit=10,
                window=window,
                show_tools=show_tools,
                show_blocked=show_blocked,
                bot=bot,
                show_hooks=show_hooks,
            )
        )
        print()

    return 0 if organ_res.get("status") != "fail" else 1


cmd_bbb = cmd_immune


def _count_daily_flushes_today() -> int:
    """Count today's flush/snowball events from local `dot_memory.db` (best-effort, returns 0 if unavailable)."""
    import sqlite3
    from pathlib import Path

    db = Path.home() / ".whole_body_compute" / "dot_memory.db"
    if not db.is_file():
        return 0
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=0.5)
        try:
            row = con.execute(
                """
                SELECT COUNT(*) FROM shield_savings_ledger
                WHERE date(timestamp, 'unixepoch', 'localtime') = date('now', 'localtime')
                  AND (event_type LIKE '%flush%' OR event_type LIKE '%snowball%' OR action_mode LIKE '%flush%')
                """
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()
    except Exception:
        return 0


def _require_pro_cli_feature(feature_key: str = "glymphatic_flush", *, tokens_saved: int = 0) -> None:
    """
    Enforce unified Community `$60/mo` value-cap gating on CLI commands
    (`context`, `flush`, `perfusion`, `sleep`, `rem-sleep`).
    """
    import os

    from whole_body_compute.license import (
        LicenseManager,
        _is_isolated_home_env,
        _is_open_core_enforced,
    )
    from whole_body_compute.onboarding.community_value_cap import (
        estimate_metered_event_usd,
    )
    from whole_body_compute.organs.immune.streak_state import (
        get_cached_monthly_value_state,
        record_monthly_value_delta,
    )
    from whole_body_compute.pro_loader import UPGRADE_MESSAGE, ProUpgradeRequiredError

    # During unit tests in the dev monorepo (where tests exercise cognitive_sentry/supervisor directly),
    # only enforce when Open-Core stubs are active or WBC_FORCE_COMMUNITY=1 is explicitly set.
    if "PYTEST_CURRENT_TEST" in os.environ and not _is_open_core_enforced() and os.environ.get("WBC_FORCE_COMMUNITY") != "1":
        return

    mgr = LicenseManager()
    if not (_is_open_core_enforced() or _is_isolated_home_env() or mgr.license_path.is_file()):
        return

    is_metered_flush = feature_key in ("context_flush", "glymphatic_flush", "snowball_guard")
    monthly_st = get_cached_monthly_value_state() if is_metered_flush else {}
    gate = mgr.check_feature_gate(
        feature_key,
        monthly_usd_saved=float(monthly_st.get("usd_saved", 0.0)) if is_metered_flush else None,
        nudge_80_already_shown=bool(monthly_st.get("nudge_80_shown", False)) if is_metered_flush else False,
    )
    if not gate.get("allowed"):
        raise ProUpgradeRequiredError(gate.get("upgrade_nudge") or UPGRADE_MESSAGE)
    if is_metered_flush:
        mark_nudge = bool(gate.get("should_mark_nudge_80_shown")) and bool(gate.get("soft_nudge"))
        if mark_nudge:
            print(gate["soft_nudge"])
        delta_usd = estimate_metered_event_usd(tokens_saved, feature_key) if tokens_saved > 0 else 0.0
        if delta_usd > 0.0 or mark_nudge:
            record_monthly_value_delta(usd_delta=delta_usd, mark_nudge_80_shown=mark_nudge)


def _is_community_pro_gated(feature_key: str = "glymphatic_flush") -> bool:
    """Return True when running in Community / Open-Core mode without an active Pro+ license."""
    import os

    from whole_body_compute.license import (
        LicenseManager,
        _is_isolated_home_env,
        _is_open_core_enforced,
    )
    from whole_body_compute.organs.immune.streak_state import (
        get_cached_monthly_value_state,
    )

    if "PYTEST_CURRENT_TEST" in os.environ and not _is_open_core_enforced() and os.environ.get("WBC_FORCE_COMMUNITY") != "1":
        return False
    mgr = LicenseManager()
    if not (_is_open_core_enforced() or _is_isolated_home_env() or mgr.license_path.is_file()):
        return False
    is_metered_flush = feature_key in ("context_flush", "glymphatic_flush", "snowball_guard")
    monthly_st = get_cached_monthly_value_state() if is_metered_flush else {}
    return not bool(
        mgr.is_feature_allowed(
            feature_key,
            monthly_usd_saved=float(monthly_st.get("usd_saved", 0.0)) if is_metered_flush else None,
            nudge_80_already_shown=bool(monthly_st.get("nudge_80_shown", False)) if is_metered_flush else False,
            emit_telemetry=False,
        )
    )


def _render_community_context_banner(metrics_dict: dict[str, Any]) -> str:
    """Render read-only Community CSI banner with a contextual Pro handoff teaser."""
    tier = str(metrics_dict.get("health_tier", "GREEN"))
    badge = {"GREEN": "GREEN", "YELLOW": "YELLOW", "RED": "RED"}.get(tier, tier)
    csi = float(metrics_dict.get("csi", 0.0))
    steps = int(metrics_dict.get("steps", 0))
    kb = float(metrics_dict.get("full_size_kb", 0.0))
    infl = float(metrics_dict.get("latency_inflation_ratio", 1.0))
    compaction_count = int(metrics_dict.get("compaction_count", 0) or 0)
    peak_csi = float(metrics_dict.get("peak_csi", csi) or csi)
    compact_tag = (
        f" [post-compact #{compaction_count} • peak CSI {peak_csi:.3f}]"
        if compaction_count > 0
        else ""
    )
    short_id = str(metrics_dict.get("short_id") or metrics_dict.get("conv_id", "")[:8])
    harness_raw = str(metrics_dict.get("harness") or "antigravity")
    harness_label = "Claude Code" if harness_raw == "claude_code" else "Antigravity"
    lines = [
        f"\n[Cognitive Thermal Sentry - {harness_label} `{short_id}`] Status: {badge} (CSI {csi:.3f}{compact_tag})",
        "─" * 80,
        f"  • Steps / Transcript: {steps} steps • {kb:.1f} KB • Turn Latency Inflation: {infl:.2f}x",
        f"  • Bloat Attribution:  {metrics_dict.get('primary_bloat_cause', 'NOMINAL')} "
        f"({float(metrics_dict.get('avoidable_bloat_kb', 0.0)):.1f} KB avoidable)",
    ]
    if compaction_count > 0:
        cum_steps = int(metrics_dict.get("cumulative_steps", steps) or steps)
        cum_kb = float(metrics_dict.get("cumulative_size_kb", kb) or kb)
        lines.append(
            f"  • Cumulative History: {cum_steps:,} steps / {cum_kb:,.1f} KB across {compaction_count} compaction(s)"
        )
    if tier in ("YELLOW", "RED"):
        lines.append(
            "  • Pro ($29/mo):    Thread is saturated! Unlock 1-click `body flush --auto` "
            "handoff -> `body upgrade --open`"
        )
    else:
        lines.append(
            "  • Pro ($29/mo):    Unlock zero-click `body flush --auto` StateCapsule handoffs "
            "when CSI >= 0.70 -> `body upgrade --open`"
        )
    lines.append("─" * 80 + "\n")
    return "\n".join(lines)
