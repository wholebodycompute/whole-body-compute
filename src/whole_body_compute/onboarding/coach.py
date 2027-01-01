# ruff: noqa: BLE001, RUF046, S110
"""Adaptive Progress & Coach Engine (`body coach` / `/api/coach`).

Synthesizes live hardware headroom, license/version readiness, 30d FinOps audit
waste vs. live Blood-Brain Barrier shield savings, per-harness hook coverage,
skills/Turn-0 overhead, and nocturnal REM / reflex gaps into an adaptive coaching
scorecard for both:
  - `starter_trial`: 14-day Trial / <=16GB Apple Silicon users (Zero-RAM safe)
  - `power_builder`: Experienced / 100+ shield event builders (deep gap telemetry)
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import psutil

from whole_body_compute import __version__
from whole_body_compute.core.env import wbc_is_testing, wbc_path_env
from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.finops.leak_radar import (
    detect_active_leaks,
    format_leaks_summary_line,
)

_STARTER_GRADUATION_SHIELD_EVENTS = 100


def _detect_hardware_profile() -> dict[str, Any]:
    """Read local Apple Silicon chip and Unified RAM capacity cleanly."""
    chip = "Apple Silicon"
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                timeout=0.8,
            ).decode("utf-8", errors="ignore").strip()
            if out:
                chip = out
        except Exception:
            pass
    else:
        chip = platform.processor() or platform.machine() or "Unknown CPU"

    mem = psutil.virtual_memory()
    total_gb = round(mem.total / (1024**3), 1)
    free_gb = round(mem.available / (1024**3), 1)
    used_pct = round(float(mem.percent), 1)
    is_low_ram = total_gb <= 16.5
    p_cores = psutil.cpu_count(logical=False) or 8
    return {
        "chip": chip,
        "physical_cores": int(p_cores),
        "ram_total_gb": total_gb,
        "ram_free_gb": free_gb,
        "ram_used_pct": used_pct,
        "is_low_ram_mac": is_low_ram,
        "ram_tier_label": "16GB Zero-RAM Safe" if is_low_ram else f"{int(round(total_gb))}GB Metal",
        "zero_ram_only": is_low_ram,
    }


def _safe_license_status() -> dict[str, Any]:
    try:
        from whole_body_compute.license import LicenseManager

        st = LicenseManager().get_status()
        if isinstance(st, dict):
            return st
    except Exception:
        pass
    return {
        "tier": "community",
        "tier_name": "Community",
        "mode": "fallback",
        "license_key_masked": None,
        "expires_at": None,
        "pro_plugin": {"installed": False, "mode": "unknown"},
    }


def _safe_update_status() -> dict[str, Any]:
    try:
        from whole_body_compute.updater import check_for_update

        res = check_for_update(force=False, timeout=0.6)
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {
        "status": "unknown",
        "current_version": __version__,
        "latest_version": __version__,
        "update_available": False,
        "upgrade_command": "uv tool upgrade whole-body-compute",
    }


def _safe_audit_report(days: int, include_benchmarks: bool) -> dict[str, Any]:
    try:
        from whole_body_compute.finops_audit import audit_historical_spend

        res = audit_historical_spend(
            days=days,
            top=10_000,
            include_benchmarks=include_benchmarks,
        )
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {}


def _safe_shield_summary(window: str | None, include_benchmarks: bool) -> dict[str, Any]:
    try:
        from whole_body_compute.shield import get_savings_summary

        res = get_savings_summary(window=window, include_benchmarks=include_benchmarks)
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {}


def _safe_coverage_gaps(hours: float, include_benchmarks: bool) -> dict[str, Any]:
    try:
        from whole_body_compute.shield import get_coverage_gaps

        res = get_coverage_gaps(hours=hours, include_benchmarks=include_benchmarks)
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {}


def _safe_skills_summary() -> dict[str, Any]:
    try:
        from whole_body_compute.skills_telemetry import (
            summarize_installed_skills_telemetry,
        )

        res = summarize_installed_skills_telemetry()
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {}


def _safe_usage_stats() -> dict[str, Any]:
    try:
        from whole_body_compute.procedural_telemetry import (
            get_comprehensive_usage_stats_report,
        )

        res = get_comprehensive_usage_stats_report(include_cloud=False)
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {}


def _safe_finops_and_conditioning_bundle(window_days: int) -> dict[str, Any]:
    try:
        from whole_body_compute.conditioning import (
            get_universal_finops_and_conditioning_bundle,
        )

        win = f"{max(1, int(window_days))}d"
        res = get_universal_finops_and_conditioning_bundle(
            window=win,
            sync_providers=False,
            use_cache=True,
        )
        if isinstance(res, dict):
            return res
    except (ImportError, OSError, ValueError, RuntimeError):
        return {}
    return {}


def _safe_nudge_compliance(since_days: float = 7.0) -> dict[str, Any]:
    if wbc_is_testing(include_pytest=True):
        return {}
    try:
        from whole_body_compute.organs.immune_scorecard import compute_nudge_compliance

        res = compute_nudge_compliance(since_days=since_days)
        if isinstance(res, dict):
            return res
    except (ImportError, OSError, RuntimeError, ValueError):
        return {}
    return {}


def _count_rem_sleep_runs(
    usage_stats: dict[str, Any],
    *,
    dot_db_path: Path | None = None,
    analytics_db_path: Path | None = None,
) -> int:
    """
    Count completed REM sleep passes across `usage_stats.json`, `dot_memory.db`
    (`cognitive_telemetry_events`), and `analytics.db` (`events`), taking the max
    across sinks so `body coach` stays aligned without double-counting.
    """
    ledger = usage_stats.get("usage_ledger") or {}
    evts = ledger.get("events") or {}
    cmds = ledger.get("commands") or {}
    usage_ev_count = int((evts.get("wbc_rem_sleep_completed") or {}).get("count", 0) or 0)
    usage_cmd_count = int((cmds.get("sleep") or {}).get("count", 0) or 0)

    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    env_data_dir = wbc_path_env("WBC_DATA_DIR")

    dot_cog_count = 0
    resolved_dot: Path | None = dot_db_path
    if resolved_dot is None:
        env_dot = wbc_path_env("WBC_DOT_MEMORY_PATH", legacy_name="") or wbc_path_env("WBC_DOT_MEMORY_DB")
        if env_dot is not None:
            resolved_dot = env_dot
        elif env_data_dir is not None:
            resolved_dot = env_data_dir / "dot_memory.db"
        elif not in_pytest:
            resolved_dot = (Path.home() / ".whole_body_compute" / "dot_memory.db").expanduser()
    if resolved_dot is not None and resolved_dot.is_file():
        try:
            with connect_sqlite(resolved_dot, readonly=True, busy_timeout_ms=500) as conn:
                row = conn.execute(
                    """
                    SELECT COUNT(*) FROM cognitive_telemetry_events
                    WHERE event_type IN ('REM_SLEEP_COMPLETED', 'wbc_rem_sleep_completed')
                      AND COALESCE(is_test, 0) = 0
                    """
                ).fetchone()
                dot_cog_count = int(row[0] or 0) if row else 0
        except Exception:
            dot_cog_count = 0

    analytics_ev_count = 0
    resolved_analytics: Path | None = analytics_db_path
    if resolved_analytics is None:
        env_adb = wbc_path_env("WBC_ANALYTICS_DB")
        if env_adb is not None:
            resolved_analytics = env_adb
        elif env_data_dir is not None:
            resolved_analytics = env_data_dir / "analytics.db"
        elif not in_pytest:
            resolved_analytics = (Path.home() / ".whole_body_compute" / "analytics.db").expanduser()
    if resolved_analytics is not None and resolved_analytics.is_file():
        try:
            with connect_sqlite(resolved_analytics, readonly=True, busy_timeout_ms=500) as conn:
                row = conn.execute(
                    """
                    SELECT COUNT(*) FROM events
                    WHERE event_name IN ('wbc_rem_sleep_completed', 'rem_sleep_completed')
                    """
                ).fetchone()
                analytics_ev_count = int(row[0] or 0) if row else 0
        except Exception:
            analytics_ev_count = 0

    return max(usage_ev_count, usage_cmd_count, dot_cog_count, analytics_ev_count)


def _load_flushed_conv_timestamps(dot_db_path: Path | None = None) -> dict[str, int]:
    """
    Return `{conv_id_or_short_id: max_created_at_epoch}` for non-test state capsules
    persisted in `dot_memory.db` (`state_capsules`), so Coach does not keep
    recommending `body flush` on threads that were already flushed.
    """
    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    env_data_dir = wbc_path_env("WBC_DATA_DIR")

    resolved_dot: Path | None = dot_db_path
    if resolved_dot is None:
        env_dot = wbc_path_env("WBC_DOT_MEMORY_PATH", legacy_name="") or wbc_path_env("WBC_DOT_MEMORY_DB")
        if env_dot is not None:
            resolved_dot = env_dot
        elif env_data_dir is not None:
            resolved_dot = env_data_dir / "dot_memory.db"
        elif not in_pytest:
            resolved_dot = (Path.home() / ".whole_body_compute" / "dot_memory.db").expanduser()

    flushed: dict[str, int] = {}
    if resolved_dot is None or not resolved_dot.is_file():
        return flushed

    try:
        with connect_sqlite(resolved_dot, readonly=True, busy_timeout_ms=500) as conn:
            rows = conn.execute(
                """
                SELECT conv_id, MAX(created_at)
                FROM state_capsules
                WHERE COALESCE(is_test, 0) = 0
                GROUP BY conv_id
                """
            ).fetchall()
            for cid_raw, ts_raw in rows:
                if not cid_raw:
                    continue
                cid = str(cid_raw)
                ts = int(ts_raw or 0)
                if ts > flushed.get(cid, -1):
                    flushed[cid] = ts
                short = cid[:8]
                if short and ts > flushed.get(short, -1):
                    flushed[short] = ts
    except Exception:
        return {}
    return flushed


def _is_flushed_thread(t: dict[str, Any], flushed_ts_map: dict[str, int]) -> bool:
    """Return True if a conversation already has a flush capsule at or after its last activity."""
    if t.get("flushed") is True:
        return True
    if not flushed_ts_map:
        return False
    cid = str(t.get("conv_id") or "")
    sid = str(t.get("short_id") or "")
    flushed_ts = flushed_ts_map.get(cid)
    if flushed_ts is None and sid:
        flushed_ts = flushed_ts_map.get(sid)
    if flushed_ts is None:
        return False
    last_mod = float(t.get("last_modified_ts") or 0.0)
    if last_mod <= 0.0:
        return True
    return float(flushed_ts) >= (last_mod - 5.0)


def _safe_candidates() -> dict[str, Any]:
    try:
        from whole_body_compute.integrations.ambient_discovery import (
            list_staged_candidates,
        )

        res = list_staged_candidates()
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {"staged_candidates_count": 0, "active_recipes_count": 0, "candidates": []}


def _safe_hooks_status() -> dict[str, Any]:
    try:
        from whole_body_compute.doctor import _check_workspace_hooks_wired

        res = _check_workspace_hooks_wired()
        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {"hooks_wired": False, "agents_hooks_wired": False, "claude_hooks_wired": False}


def _normalize_harness_bot_key(harness_key: str) -> str:
    mapping = {
        "claude_code": "claude-code",
        "antigravity": "antigravity",
        "cursor": "cursor",
        "codex": "codex",
        "windsurf": "windsurf",
        "gemini_cli": "gemini-cli",
        "cline_roo": "cline",
        "goose": "goose",
    }
    return mapping.get(harness_key, harness_key)


def _build_harness_coverage(
    audit_rep: dict[str, Any],
    shield_all: dict[str, Any],
    hooks_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Reconcile audited harnesses with live Shield ledger events and local hook wiring."""
    hb = audit_rep.get("harness_breakdown") or {}
    by_bot = shield_all.get("by_bot") or {}
    agents_wired = bool(hooks_info.get("agents_hooks_wired"))
    claude_wired = bool(hooks_info.get("claude_hooks_wired"))
    any_wired = bool(hooks_info.get("hooks_wired"))

    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for h_key, h_data in hb.items():
        if not isinstance(h_data, dict):
            continue
        threads = int(h_data.get("threads", 0) or 0)
        bot_key = _normalize_harness_bot_key(h_key)
        bot_stat = by_bot.get(bot_key) or by_bot.get(h_key) or {}
        shield_events = int(bot_stat.get("events", 0) or 0)
        shield_usd = round(float(bot_stat.get("usd_saved", 0.0) or 0.0), 2)
        if threads == 0 and shield_events == 0 and h_key not in ("antigravity", "claude_code", "codex", "cursor"):
            continue
        seen_keys.add(h_key)

        is_cloud = h_key in ("claude_chat", "claude_web")
        if is_cloud:
            hook_status = "cloud_unhookable"
            hook_label = "Cloud/Web (no local hooks)"
        elif shield_events > 0:
            hook_status = "shielded"
            hook_label = "Active & Shielding"
        elif (h_key == "claude_code" and claude_wired) or (
            h_key in ("antigravity", "codex", "gemini_cli") and agents_wired
        ) or any_wired:
            hook_status = "wired_idle"
            hook_label = "Hooks Wired (awaiting local turns)"
        else:
            hook_status = "unwired"
            hook_label = "Needs `body begin`"

        rows.append(
            {
                "harness": h_key,
                "label": str(h_data.get("label") or h_key),
                "threads": threads,
                "steps": int(h_data.get("steps", 0) or 0),
                "wasted_usd": round(float(h_data.get("blended_savable_usd", 0.0) or 0.0), 2),
                "shield_events": shield_events,
                "shield_usd_saved": shield_usd,
                "hook_status": hook_status,
                "hook_label": hook_label,
                "local_hookable": not is_cloud,
            }
        )

    for b_key, b_stat in by_bot.items():
        if not isinstance(b_stat, dict):
            continue
        norm_h = b_key.replace("-", "_")
        if norm_h in seen_keys or b_key in seen_keys:
            continue
        rows.append(
            {
                "harness": norm_h,
                "label": b_key,
                "threads": 0,
                "steps": 0,
                "wasted_usd": 0.0,
                "shield_events": int(b_stat.get("events", 0) or 0),
                "shield_usd_saved": round(float(b_stat.get("usd_saved", 0.0) or 0.0), 2),
                "hook_status": "shielded",
                "hook_label": "Active & Shielding",
                "local_hookable": True,
            }
        )

    rows.sort(key=lambda r: (r["shield_events"] + r["threads"] * 10), reverse=True)
    return rows


def _build_audit_vs_shield_explainer(
    audit_summary: dict[str, Any],
    shield_all: dict[str, Any],
    harness_coverage: list[dict[str, Any]],
) -> dict[str, Any]:
    """Explain the difference between historical 30d Audit waste and live Shield savings."""
    wasted_usd = float(audit_summary.get("wasted_spend_usd", 0.0) or 0.0)
    shield_usd = float(shield_all.get("api_dollars_saved_est", 0.0) or 0.0)
    shield_events = int(shield_all.get("total_events", 0) or 0)
    avg_steps = float(audit_summary.get("avg_steps_per_thread", 0.0) or 0.0)
    has_cloud = any(not r.get("local_hookable", True) for r in harness_coverage)
    wired_idle = sum(1 for r in harness_coverage if r.get("hook_status") == "wired_idle")

    if wasted_usd >= 25.0 and shield_events < 30:
        headline = (
            f"Why Audit shows ${wasted_usd:,.2f} waste while Shield shows ${shield_usd:,.2f} saved"
        )
        reason = (
            "Your Audit scans historical 30-day transcripts BEFORE hooks were active"
            + (" (plus Claude Web/Cloud sessions that cannot run local hooks)" if has_cloud else "")
            + f", where threads averaged {avg_steps:.0f} steps. Shield only counts live local tool interceptions since hooks loaded"
            + (f" ({wired_idle} harness(es) wired & waiting for fresh local turns)." if wired_idle else ".")
        )
    elif shield_events >= 100:
        headline = (
            f"Live Shield has already blocked ${shield_usd:,.2f} across {shield_events:,} local gates"
        )
        reason = (
            f"Audit tracks remaining historical/unflushed bloat (${wasted_usd:,.2f} across "
            f"{audit_summary.get('conversations_scanned', 0):,} threads); Shield measures live hook savings."
        )
    else:
        headline = (
            f"Audit (${wasted_usd:,.2f} opportunity) vs. Live Shield (${shield_usd:,.2f} saved)"
        )
        reason = (
            "Audit measures past thread bloat across local transcripts; Shield tracks live `<5ms` AST/hook savings going forward."
        )

    return {
        "headline": headline,
        "explanation": reason,
        "audit_wasted_usd": round(wasted_usd, 2),
        "shield_saved_usd": round(shield_usd, 2),
        "shield_events": shield_events,
        "cloud_note": (
            "Claude.ai / Web sessions do not run local OS hooks - use local Claude Code / Antigravity / Codex or import exports via `body audit --import`."
        ),
    }


def _build_starter_trial_actions(
    *,
    hardware: dict[str, Any],
    license_info: dict[str, Any],
    update_info: dict[str, Any],
    audit_summary: dict[str, Any],
    shield_all: dict[str, Any],
    usage_stats: dict[str, Any],
    harness_coverage: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build Zero-RAM safe, high-ROI next actions for Trial / <=16GB users."""
    actions: list[dict[str, Any]] = []
    is_low_ram = bool(hardware.get("is_low_ram_mac"))
    tier = str(license_info.get("tier") or "community").lower()
    cmds = (usage_stats.get("usage_ledger") or {}).get("commands") or {}
    mem = usage_stats.get("memory_learning") or {}

    if bool(update_info.get("update_available")):
        actions.append(
            {
                "id": "update_version",
                "priority": 100,
                "title": f"Update Whole Body Compute ({update_info.get('current_version')} -> {update_info.get('latest_version')})",
                "why": "Pulls the latest Progress & Coach dashboard, leak fixes, and hook accuracy improvements.",
                "command": "body update",
                "impact_tag": "0 GB RAM • <15s",
                "zero_ram_safe": True,
                "category": "setup",
            }
        )

    if tier == "community":
        actions.append(
            {
                "id": "activate_pro_trial",
                "priority": 98,
                "title": "Activate your 14-Day Pro Trial key",
                "why": "Unlocks `body hud`, Hippocampus cross-session `body memory`, `body flush` state handoffs, and nocturnal `body sleep`.",
                "command": "body license --activate <YOUR_PRO_KEY>",
                "impact_tag": "Unlocks Pro HUD & Memory",
                "zero_ram_safe": True,
                "category": "activation",
            }
        )

    avg_steps = float(audit_summary.get("avg_steps_per_thread", 0.0) or 0.0)
    bloat_pct = float(audit_summary.get("bloat_pct", 0.0) or 0.0)
    wasted_usd = float(audit_summary.get("wasted_spend_usd", 0.0) or 0.0)
    if avg_steps >= 45.0 or bloat_pct >= 35.0 or wasted_usd >= 20.0:
        actions.append(
            {
                "id": "reset_marathon_threads",
                "priority": 95,
                "title": "Reset marathon threads before Turn 50",
                "why": (
                    f"Threads average {avg_steps:.0f} steps ({bloat_pct:.1f}% bloat / ${wasted_usd:,.2f} wasted re-reading old context). "
                    "Hand off state cleanly into a fresh thread instead of paying quadratic cache re-reads."
                ),
                "command": "body context --insights && body flush --auto",
                "impact_tag": f"-{min(85, max(30, int(round(bloat_pct))))}% Bloat • 0 GB RAM",
                "zero_ram_safe": True,
                "category": "bloat",
            }
        )

    total_mem = int(mem.get("total_memories", 0) or 0)
    rem_runs = _count_rem_sleep_runs(usage_stats)
    if total_mem == 0 or rem_runs == 0:
        actions.append(
            {
                "id": "activate_hippocampus",
                "priority": 85,
                "title": "Start Hippocampus Memory & Overnight Dreaming",
                "why": "Stop re-explaining your repo conventions when opening fresh short threads.",
                "command": "body memory --status && body sleep --dry-run",
                "impact_tag": "Cross-Thread Continuity",
                "zero_ram_safe": True,
                "category": "memory",
            }
        )

    commit_runs = int((cmds.get("commit") or {}).get("count", 0) or 0)
    scout_runs = int((cmds.get("scout") or {}).get("count", 0) or 0)
    if commit_runs == 0 or scout_runs == 0:
        actions.append(
            {
                "id": "zero_ram_git_scout",
                "priority": 75,
                "title": "Stop paying diff-token tax on Git commits & big logs",
                "why": "`body commit` writes AST-checked commits locally (`$0`) and `body scout` digests big files/logs without flooding chat.",
                "command": "body commit --wip" if commit_runs == 0 else "body scout <file> -q \"summary\"",
                "impact_tag": "0 GB RAM • Pure Python/AST",
                "zero_ram_safe": True,
                "category": "workflow",
            }
        )

    unwired = [r for r in harness_coverage if r.get("hook_status") == "unwired" and r.get("local_hookable")]
    ears_runs = int((cmds.get("ears") or {}).get("count", 0) or 0)
    if unwired:
        names = ", ".join(r["label"] for r in unwired[:2])
        actions.append(
            {
                "id": "wire_harnesses",
                "priority": 70,
                "title": f"Wire local Blood-Brain Barrier hooks in {names}",
                "why": "Hooks run in `<5ms` (0 GB RAM) to slice oversized file reads before they enter your prompt.",
                "command": "body begin",
                "impact_tag": "0 GB RAM • <5ms AST Shield",
                "zero_ram_safe": True,
                "category": "hooks",
            }
        )
    elif ears_runs <= 2:
        actions.append(
            {
                "id": "voice_zero_cursor",
                "priority": 60,
                "title": "Turn on Hold-Fn local dictation (`body ears --install`)",
                "why": "Speaks code symbols accurately from your AST index with zero cloud audio upload.",
                "command": "body ears --install",
                "impact_tag": "Local ANE/MLX • Privacy First",
                "zero_ram_safe": not is_low_ram,
                "category": "voice",
            }
        )

    actions.sort(key=lambda item: int(item.get("priority", 0)), reverse=True)
    return actions[:5]


def _build_power_builder_actions(
    *,
    audit_rep: dict[str, Any],
    gaps_rep: dict[str, Any],
    skills_rep: dict[str, Any],
    candidates_rep: dict[str, Any],
    usage_stats: dict[str, Any],
    flushed_conv_timestamps: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Build deep telemetry optimization actions for Power Builders (100+ shield events)."""
    actions: list[dict[str, Any]] = []

    # 1. Live Shield Coverage Gaps & Reflex Gate Promotions
    gap_recs = gaps_rep.get("recommendations") or []
    shell_pfxs = gaps_rep.get("top_uncompacted_shell_prefixes") or []
    shadow_gates = gaps_rep.get("shadow_reflex_gates") or []
    graduated_gates = gaps_rep.get("graduated_reflex_gates") or []
    ready_gates = [g for g in shadow_gates if bool(g.get("ready_to_graduate"))]
    if ready_gates:
        g0 = ready_gates[0]
        actions.append(
            {
                "id": "promote_reflex_gate",
                "priority": 100,
                "title": f"Graduate ready reflex shortcut `{g0.get('gate_id')} [{g0.get('repo_key')}]`",
                "why": f"{g0.get('sample_count', 0)} samples at {float(g0.get('cv_accuracy', 0.0)) * 100:.1f}% CV accuracy - ready for instant local short-circuit.",
                "command": "body shield --bootstrap-reflex",
                "impact_tag": "Reflex Promotion Ready",
                "zero_ram_safe": True,
                "category": "reflex",
            }
        )
    elif shell_pfxs or gap_recs:
        top_pfx = shell_pfxs[0] if shell_pfxs else {}
        why_txt = str(gap_recs[0]) if gap_recs else (
            f"Top uncompacted shell prefix `{top_pfx.get('prefix')}` ({top_pfx.get('count', 0)}x untrimmed)."
        )
        actions.append(
            {
                "id": "close_shield_gaps",
                "priority": 94,
                "title": "Close live Shield & `run_command` output leaks",
                "why": why_txt,
                "command": "body savings --gaps",
                "impact_tag": f"{len(graduated_gates)} graduated / {len(shadow_gates)} shadow",
                "zero_ram_safe": True,
                "category": "gaps",
            }
        )

    # 2. Turn-0 & Unread Skills Bloat
    unread_cnt = int(skills_rep.get("unread_skills_count", 0) or 0)
    unread_tok = int(skills_rep.get("unread_turn0_tokens_per_turn", 0) or 0)
    installed_cnt = int(skills_rep.get("installed_skills_count", 0) or 0)
    if unread_cnt >= 5 and unread_tok > 0:
        actions.append(
            {
                "id": "prune_unread_skills",
                "priority": 90,
                "title": f"Archive {unread_cnt} unread skills burning {unread_tok:,} Turn-0 tok/turn",
                "why": f"{unread_cnt} of {installed_cnt} installed skills have 0 reads across audited transcripts.",
                "command": "body skills audit",
                "impact_tag": f"-{unread_tok:,} tok/turn Turn-0 Tax",
                "zero_ram_safe": True,
                "category": "turn0",
            }
        )

    # 3. Live Marathon Outliers (Root Threads Only - never recommend `body flush` on completed child subagents)
    top_threads = audit_rep.get("top_bloated_conversations") or []
    subagent_ids_db: set[str] = set()
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            _agy_db = Path.home() / ".gemini" / "antigravity" / "conversation_summaries.db"
            if _agy_db.is_file():
                with connect_sqlite(_agy_db, readonly=True, busy_timeout_ms=300) as _con:
                    for (_cid,) in _con.execute(
                        "SELECT conversation_id FROM conversation_summaries "
                        "WHERE parent_conversation_id IS NOT NULL AND parent_conversation_id != ''"
                    ).fetchall():
                        if _cid:
                            subagent_ids_db.add(str(_cid))
                            subagent_ids_db.add(str(_cid)[:8])
        except Exception:
            subagent_ids_db = set()

    def _is_subagent_thread(t: dict[str, Any]) -> bool:
        if t.get("is_subagent") is True:
            return True
        cid = str(t.get("conv_id") or "")
        sid = str(t.get("short_id") or "")
        if subagent_ids_db and (cid in subagent_ids_db or sid in subagent_ids_db):
            return True
        if not subagent_ids_db:
            return bool(t.get("parent_conv_id") or t.get("parent_conversation_id"))
        return False

    def _thread_spend_usd(t: dict[str, Any]) -> float:
        raw = t.get("exact_api_spend_usd")
        if raw is not None:
            return float(raw or 0.0)
        return float(t.get("estimated_spend_usd", 0.0) or 0.0)

    def _thread_savable_usd(t: dict[str, Any]) -> float:
        spend = _thread_spend_usd(t)
        raw = t.get("conservative_savable_usd")
        val = float(raw or 0.0) if raw is not None else float(t.get("usd_savable", 0.0) or 0.0)
        if t.get("exact_api_spend_usd") is not None and spend >= 0.0:
            return min(val, spend)
        return val

    def _thread_top_tool(t: dict[str, Any]) -> str:
        return str(t.get("top_offender_tool") or t.get("top_tool") or "read_file")

    flushed_ts_map = (
        flushed_conv_timestamps
        if flushed_conv_timestamps is not None
        else _load_flushed_conv_timestamps()
    )

    root_outliers = [
        t
        for t in top_threads
        if int(t.get("steps", 0) or 0) >= 60
        and not _is_subagent_thread(t)
        and not _is_flushed_thread(t, flushed_ts_map)
    ]
    if root_outliers:
        root_outliers.sort(
            key=lambda t: (_thread_savable_usd(t), _thread_spend_usd(t), int(t.get("steps", 0) or 0)),
            reverse=True,
        )
        t0 = root_outliers[0]
        spend_usd = _thread_spend_usd(t0)
        savable_usd = _thread_savable_usd(t0)
        actions.append(
            {
                "id": "flush_marathon_outlier",
                "priority": 86,
                "title": f"Flush top marathon outlier `{t0.get('short_id', 'thread')}` ({int(t0.get('steps', 0))} steps)",
                "why": f"Metered ${spend_usd:,.2f} spend (${savable_usd:,.2f} savable) via `{_thread_top_tool(t0)}` bloat — snapshot a handoff capsule before continuing.",
                "command": f"body flush --conv-id {t0.get('short_id', '')}",
                "impact_tag": f"-${savable_usd:,.2f} Savable",
                "zero_ram_safe": True,
                "category": "bloat",
            }
        )

    subagent_marathons = [
        t
        for t in top_threads
        if _is_subagent_thread(t)
        and (int(t.get("planner_turns", 0) or 0) >= 35 or int(t.get("steps", 0) or 0) >= 100)
    ]
    if subagent_marathons:
        subagent_marathons.sort(
            key=lambda t: (_thread_spend_usd(t), int(t.get("planner_turns", 0) or 0)),
            reverse=True,
        )
        top_sub = subagent_marathons[0]
        sub_total_usd = sum(_thread_spend_usd(t) for t in subagent_marathons)
        sub_turns = int(top_sub.get("planner_turns", 0) or 0)
        sub_steps = int(top_sub.get("steps", 0) or 0)
        actions.append(
            {
                "id": "split_overscoped_subagents",
                "priority": 84,
                "title": f"Tighten {len(subagent_marathons)} overscoped subagent slice(s) (top `{top_sub.get('short_id', 'sub')}`: {sub_turns or sub_steps}{'t' if sub_turns else 's'})",
                "why": f"Child subagents cannot be manually flushed (${sub_total_usd:,.2f} metered across {len(subagent_marathons)} runs) -> cap `wbc-builder` slices to <=3 files / <=30 turns & <=800L full reads.",
                "command": "body context --by-model --include-subagents",
                "impact_tag": f"${sub_total_usd:,.2f} Subagent Burn",
                "zero_ram_safe": True,
                "category": "bloat",
            }
        )

    # 4. Staged Ambient Candidates & REM Sleep
    staged_cnt = int(candidates_rep.get("staged_candidates_count", 0) or 0)
    cands = candidates_rep.get("candidates") or []
    rem_runs = _count_rem_sleep_runs(usage_stats)
    if staged_cnt > 0 and cands:
        cid = str(cands[0].get("id") or "candidate")
        actions.append(
            {
                "id": "promote_ambient_candidate",
                "priority": 82,
                "title": f"Promote {staged_cnt} staged ambient recipe(s) (`{cid}`)",
                "why": f"Detected repeatable desktop/workflow trajectory ({rem_runs} REM pass(es) recorded).",
                "command": f"body candidates --promote {cid}",
                "impact_tag": "Zero-Token Automation",
                "zero_ram_safe": True,
                "category": "ambient",
            }
        )

    # 5. Model Tier Spend Mix Opportunity
    model_opps = (audit_rep.get("model_opportunities") or {}).get("opportunities") or []
    if model_opps:
        opp = model_opps[0]
        actions.append(
            {
                "id": "optimize_model_mix",
                "priority": 78,
                "title": str(opp.get("title") or "Optimize Frontier Model Tier Mix"),
                "why": str(opp.get("summary") or "Downshift routine tool loops to lighter/local tiers."),
                "command": "body context --by-model",
                "impact_tag": f"~${float(opp.get('savable_usd', 0.0)):,.2f} Savable",
                "zero_ram_safe": True,
                "category": "models",
            }
        )

    actions.sort(key=lambda item: int(item.get("priority", 0)), reverse=True)
    return actions[:5]


def _build_headless_alert_actions(headless_alerts: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert active Phase 2 headless fleet / over-model alerts into ranked coach actions."""
    alerts = headless_alerts.get("alerts") if isinstance(headless_alerts, dict) else None
    if not isinstance(alerts, list) or not alerts:
        return []
    priority_map = {
        "retry_storm": 105,
        "flagship_over_modeling": 98,
        "zero_yield_headless_runs": 95,
    }
    tag_map = {
        "retry_storm": "Quota Retry Storm",
        "flagship_over_modeling": "Over-Model Guardrail",
        "zero_yield_headless_runs": "Zero-Yield Fleet Waste",
    }
    actions: list[dict[str, Any]] = []
    for al in alerts:
        if not isinstance(al, dict):
            continue
        aid = str(al.get("id") or "").strip()
        if not aid:
            continue
        sev = str(al.get("severity") or "warn").upper()
        actions.append(
            {
                "id": f"headless_{aid}",
                "priority": priority_map.get(aid, 92) + (3 if sev == "CRITICAL" else 0),
                "title": str(al.get("title") or "Resolve headless fleet FinOps alert"),
                "why": str(al.get("summary") or al.get("recommended_action") or ""),
                "command": str(al.get("command") or "body spend --window 7d"),
                "impact_tag": f"{sev} · {tag_map.get(aid, 'Headless FinOps')}",
                "zero_ram_safe": True,
                "category": "headless_finops",
            }
        )
    return actions


def build_coach_report(
    *,
    mode: str = "auto",
    window_days: int = 30,
    shield_window: str = "all",
    gaps_hours: float = 5.0,
    include_benchmarks: bool = False,
    hardware_override: dict[str, Any] | None = None,
    license_override: dict[str, Any] | None = None,
    update_override: dict[str, Any] | None = None,
    audit_override: dict[str, Any] | None = None,
    shield_all_override: dict[str, Any] | None = None,
    shield_24h_override: dict[str, Any] | None = None,
    shield_7d_override: dict[str, Any] | None = None,
    gaps_override: dict[str, Any] | None = None,
    skills_override: dict[str, Any] | None = None,
    usage_override: dict[str, Any] | None = None,
    candidates_override: dict[str, Any] | None = None,
    hooks_override: dict[str, Any] | None = None,
    nudge_compliance_override: dict[str, Any] | None = None,
    finops_bundle_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the stage-adaptive, RAM-aware Progress & Coach report."""
    hardware = dict(hardware_override) if hardware_override is not None else _detect_hardware_profile()
    license_info = dict(license_override) if license_override is not None else _safe_license_status()
    update_info = dict(update_override) if update_override is not None else _safe_update_status()
    audit_rep = dict(audit_override) if audit_override is not None else _safe_audit_report(window_days, include_benchmarks)
    shield_all = dict(shield_all_override) if shield_all_override is not None else _safe_shield_summary(shield_window, include_benchmarks)
    shield_24h = dict(shield_24h_override) if shield_24h_override is not None else _safe_shield_summary("24h", include_benchmarks)
    shield_7d = dict(shield_7d_override) if shield_7d_override is not None else _safe_shield_summary("7d", include_benchmarks)
    gaps_rep = dict(gaps_override) if gaps_override is not None else _safe_coverage_gaps(gaps_hours, include_benchmarks)
    skills_rep = dict(skills_override) if skills_override is not None else _safe_skills_summary()
    usage_stats = dict(usage_override) if usage_override is not None else _safe_usage_stats()
    candidates_rep = dict(candidates_override) if candidates_override is not None else _safe_candidates()
    hooks_info = dict(hooks_override) if hooks_override is not None else _safe_hooks_status()
    nudge_rep = (
        dict(nudge_compliance_override)
        if nudge_compliance_override is not None
        else _safe_nudge_compliance(since_days=7.0)
    )
    if finops_bundle_override is not None:
        finops_bundle = dict(finops_bundle_override)
    elif audit_override is None and shield_all_override is None:
        finops_bundle = _safe_finops_and_conditioning_bundle(window_days)
    else:
        finops_bundle = {}

    shield_events = int(shield_all.get("total_events", 0) or 0)
    tier = str(license_info.get("tier") or "community").lower()

    req_mode = (mode or "auto").strip().lower()
    if req_mode in ("trial", "starter", "starter_trial"):
        effective_mode = "starter_trial"
    elif req_mode in ("power", "builder", "power_builder"):
        effective_mode = "power_builder"
    else:
        effective_mode = (
            "power_builder"
            if (shield_events >= _STARTER_GRADUATION_SHIELD_EVENTS and tier != "community")
            else "starter_trial"
        )

    convs_scanned = int(audit_rep.get("conversations_scanned", 0) or 0)
    total_steps = int(audit_rep.get("total_steps", 0) or 0)
    avg_steps = round(total_steps / max(1, convs_scanned), 1) if convs_scanned > 0 else 0.0
    bloat_pct = round(float(audit_rep.get("savings_pct", 0.0) or 0.0), 1)

    actual_in_tok = max(0, int(audit_rep.get("actual_cumulative_input_tokens", 0) or 0))
    quad_bloat_tok = max(0, int(audit_rep.get("quadratic_post_saturation_tokens", 0) or 0))
    tool_bloat_tok = max(0, int(audit_rep.get("unfiltered_tool_bloat_tokens", 0) or 0))
    if quad_bloat_tok + tool_bloat_tok > actual_in_tok > 0:
        scale = float(actual_in_tok) / float(quad_bloat_tok + tool_bloat_tok)
        quad_bloat_tok = int(round(quad_bloat_tok * scale))
        tool_bloat_tok = max(0, actual_in_tok - quad_bloat_tok)
    typed_core_tok = max(0, actual_in_tok - quad_bloat_tok - tool_bloat_tok)
    denom_tok = max(1, actual_in_tok)

    cost_mix = {
        "total_input_tokens": actual_in_tok,
        "typed_prompt_tokens": typed_core_tok,
        "typed_prompt_pct": round((typed_core_tok / denom_tok) * 100.0, 1) if actual_in_tok else 0.0,
        "tool_bloat_tokens": tool_bloat_tok,
        "tool_bloat_pct": round((tool_bloat_tok / denom_tok) * 100.0, 1) if actual_in_tok else 0.0,
        "cache_reread_tokens": quad_bloat_tok,
        "cache_reread_pct": round((quad_bloat_tok / denom_tok) * 100.0, 1) if actual_in_tok else 0.0,
    }

    audit_summary = {
        "window_days": int(audit_rep.get("window_days", window_days) or window_days),
        "conversations_scanned": convs_scanned,
        "excluded_benchmark_conversations": int(audit_rep.get("excluded_benchmark_conversations", 0) or 0),
        "total_steps": total_steps,
        "avg_steps_per_thread": avg_steps,
        "bloat_pct": bloat_pct,
        "estimated_frontier_spend_usd": round(float(audit_rep.get("estimated_frontier_spend_usd", 0.0) or 0.0), 2),
        "wasted_spend_usd": round(float(audit_rep.get("wasted_spend_usd", 0.0) or 0.0), 2),
        "bbb_optimized_spend_usd": round(float(audit_rep.get("bbb_optimized_spend_usd", 0.0) or 0.0), 2),
        "net_savings_usd": round(float(audit_rep.get("net_savings_usd", 0.0) or 0.0), 2),
    }

    shield_windows = {
        "today": {
            "events": int(shield_24h.get("total_events", 0) or 0),
            "tokens_saved": int(shield_24h.get("cumulative_tokens_saved", 0) or 0),
            "direct_tokens_saved": int(shield_24h.get("direct_tokens_saved", 0) or 0),
            "usd_saved": round(float(shield_24h.get("api_dollars_saved_est", 0.0) or 0.0), 2),
            "time_saved_display": str(shield_24h.get("time_saved_display") or "0.0s"),
        },
        "7d": {
            "events": int(shield_7d.get("total_events", 0) or 0),
            "tokens_saved": int(shield_7d.get("cumulative_tokens_saved", 0) or 0),
            "direct_tokens_saved": int(shield_7d.get("direct_tokens_saved", 0) or 0),
            "usd_saved": round(float(shield_7d.get("api_dollars_saved_est", 0.0) or 0.0), 2),
            "time_saved_display": str(shield_7d.get("time_saved_display") or "0.0s"),
        },
        "all": {
            "events": shield_events,
            "tokens_saved": int(shield_all.get("cumulative_tokens_saved", 0) or 0),
            "direct_tokens_saved": int(shield_all.get("direct_tokens_saved", 0) or 0),
            "usd_saved": round(float(shield_all.get("api_dollars_saved_est", 0.0) or 0.0), 2),
            "time_saved_sec": round(float(shield_all.get("time_saved_sec", 0.0) or 0.0), 1),
            "time_saved_display": str(shield_all.get("time_saved_display") or "0.0s"),
            "bots_protected": list(shield_all.get("bots_protected") or []),
        },
    }

    harness_coverage = _build_harness_coverage(audit_rep, shield_all, hooks_info)
    explainer = _build_audit_vs_shield_explainer(audit_summary, shield_all, harness_coverage)

    flushed_ts_map = _load_flushed_conv_timestamps()

    spend_blk = finops_bundle.get("spend") if isinstance(finops_bundle.get("spend"), dict) else {}
    from whole_body_compute.finops.headless_alerts import evaluate_headless_fleet_alerts

    if isinstance(spend_blk.get("headless_alerts"), dict):
        headless_alerts_block = dict(spend_blk["headless_alerts"])
    elif any(
        k in spend_blk
        for k in ("headless_fleet", "model_mix_summary", "by_model", "threads", "failed_retry_sessions")
    ):
        headless_alerts_block = evaluate_headless_fleet_alerts(spend_blk)
    else:
        headless_alerts_block = evaluate_headless_fleet_alerts(audit_rep)

    if effective_mode == "starter_trial":
        coach_actions = _build_starter_trial_actions(
            hardware=hardware,
            license_info=license_info,
            update_info=update_info,
            audit_summary=audit_summary,
            shield_all=shield_all,
            usage_stats=usage_stats,
            harness_coverage=harness_coverage,
        )
    else:
        coach_actions = _build_power_builder_actions(
            audit_rep=audit_rep,
            gaps_rep=gaps_rep,
            skills_rep=skills_rep,
            candidates_rep=candidates_rep,
            usage_stats=usage_stats,
            flushed_conv_timestamps=flushed_ts_map,
        )

    headless_alert_actions = _build_headless_alert_actions(headless_alerts_block)
    if headless_alert_actions:
        coach_actions = sorted(
            [*headless_alert_actions, *coach_actions],
            key=lambda item: int(item.get("priority", 0)),
            reverse=True,
        )[:5]

    # Power-builder deep diagnostics (also safe to inspect via JSON)
    top_outliers = [
        {
            "short_id": str(t.get("short_id") or ""),
            "harness": str(t.get("harness") or "antigravity"),
            "steps": int(t.get("steps", 0) or 0),
            "planner_turns": int(t.get("planner_turns", 0) or 0),
            "csi": float(t.get("csi", 0.0) or 0.0),
            "health_tier": str(t.get("health_tier") or "GREEN"),
            "is_subagent": bool(t.get("parent_conv_id") or t.get("parent_conversation_id") or t.get("is_subagent")),
            "parent_conv_id": t.get("parent_conv_id") or t.get("parent_conversation_id"),
            "flushed": _is_flushed_thread(t, flushed_ts_map),
            "exact_api_spend_usd": round(float(t.get("exact_api_spend_usd", 0.0) or 0.0), 2),
            "conservative_savable_usd": round(float(t.get("conservative_savable_usd", 0.0) or 0.0), 2),
            "estimated_spend_usd": round(float(t.get("estimated_spend_usd", 0.0) or 0.0), 2),
            "usd_savable": round(float(t.get("usd_savable", 0.0) or 0.0), 2),
            "top_tool": str(t.get("top_offender_tool") or t.get("top_tool") or "none"),
        }
        for t in (audit_rep.get("top_bloated_conversations") or [])[:5]
    ]

    turn0_audit = audit_rep.get("turn0_static_overhead") or {}
    skills_block = {
        "installed_skills_count": int(skills_rep.get("installed_skills_count", turn0_audit.get("installed_skills_count", 0)) or 0),
        "unread_skills_count": int(skills_rep.get("unread_skills_count", 0) or 0),
        "unread_skill_names": list(skills_rep.get("unread_skill_names") or [])[:15],
        "turn0_skills_tokens_per_turn": int(skills_rep.get("turn0_skills_tokens_per_turn", turn0_audit.get("skills_turn0_tokens", 0)) or 0),
        "unread_turn0_tokens_per_turn": int(skills_rep.get("unread_turn0_tokens_per_turn", 0) or 0),
        "total_turn0_tokens_per_session": int(turn0_audit.get("total_turn0_tokens_per_session", 0) or 0),
        "turn0_tier": str(turn0_audit.get("status_tier") or "LEAN"),
    }

    mem = usage_stats.get("memory_learning") or {}
    ambient_and_rem = {
        "staged_candidates_count": int(candidates_rep.get("staged_candidates_count", 0) or 0),
        "active_recipes_count": int(candidates_rep.get("active_recipes_count", 0) or 0),
        "staged_candidates": list(candidates_rep.get("candidates") or [])[:5],
        "rem_sleep_runs": _count_rem_sleep_runs(usage_stats),
        "total_memories": int(mem.get("total_memories", 0) or 0),
        "state_capsules_saved": int(mem.get("state_capsules_saved", 0) or 0),
        "autonomy_ratchet": audit_rep.get("autonomy_ratchet") or {},
    }

    coverage_gaps_block = {
        "hours": float(gaps_rep.get("hours", gaps_hours) or gaps_hours),
        "events_scanned": int(gaps_rep.get("events_scanned", 0) or 0),
        "tool_capture": list(gaps_rep.get("tool_capture") or [])[:6],
        "unbounded_read_leakage": gaps_rep.get("unbounded_read_leakage") or {},
        "top_uncompacted_shell_prefixes": list(gaps_rep.get("top_uncompacted_shell_prefixes") or [])[:5],
        "graduated_reflex_gates": list(gaps_rep.get("graduated_reflex_gates") or []),
        "shadow_reflex_gates": list(gaps_rep.get("shadow_reflex_gates") or [])[:5],
        "recommendations": list(gaps_rep.get("recommendations") or [])[:3],
    }

    model_opps_raw = audit_rep.get("model_opportunities") or {}
    model_mix = {
        "tagged_sessions": int(model_opps_raw.get("tagged_sessions", 0) or 0),
        "tagged_spend_usd": round(float(model_opps_raw.get("tagged_spend_usd", 0.0) or 0.0), 2),
        "tier_breakdown": model_opps_raw.get("tier_breakdown") or {},
        "top_models": list(model_opps_raw.get("models") or [])[:5],
        "opportunities": list(model_opps_raw.get("opportunities") or [])[:3],
    }

    raw_sr = (
        spend_blk.get("savings_range")
        if isinstance(spend_blk.get("savings_range"), dict) and spend_blk.get("savings_range")
        else (shield_all.get("savings_range") if isinstance(shield_all.get("savings_range"), dict) else {})
    )
    fallback_usd = round(float(shield_all.get("api_dollars_saved_est", 0.0) or 0.0), 2)
    fallback_tok = int(shield_all.get("cumulative_tokens_saved", 0) or 0)
    savings_range_block = {
        "floor_usd": round(float(raw_sr.get("floor_usd", fallback_usd) or 0.0), 2),
        "realistic_usd": round(float(raw_sr.get("realistic_usd", fallback_usd) or 0.0), 2),
        "ceiling_usd": round(float(raw_sr.get("ceiling_usd", fallback_usd) or 0.0), 2),
        "floor_tokens": int(raw_sr.get("floor_tokens", fallback_tok) or 0),
        "realistic_tokens": int(raw_sr.get("realistic_tokens", fallback_tok) or 0),
        "ceiling_tokens": int(raw_sr.get("ceiling_tokens", fallback_tok) or 0),
    }
    raw_dm = spend_blk.get("dual_metric") if isinstance(spend_blk.get("dual_metric"), dict) else {}
    dual_metric_block = {
        "api_equiv_usd": round(
            float(raw_dm.get("api_equiv_usd", audit_summary["estimated_frontier_spend_usd"]) or 0.0),
            2,
        ),
        "actual_billed_usd": round(float(raw_dm.get("actual_billed_usd", 0.0) or 0.0), 2),
        "quota_runway_mult": round(float(raw_dm.get("quota_runway_mult", 1.0) or 1.0), 2),
        "local_metal_value_usd": round(float(raw_dm.get("local_metal_value_usd", 0.0) or 0.0), 2),
    }
    raw_cond = finops_bundle.get("conditioning") if isinstance(finops_bundle.get("conditioning"), dict) else {}
    conditioning_block = {
        "score": int(raw_cond.get("score", 0) or 0),
        "zone": str(raw_cond.get("zone") or "STRAINED"),
        "clean_context_streak_days": int(raw_cond.get("clean_context_streak_days", 0) or 0),
        "clean_context_streak_threads": int(raw_cond.get("clean_context_streak_threads", 0) or 0),
        "pillars": dict(raw_cond.get("pillars") or {}),
        "personal_bests": dict(raw_cond.get("personal_bests") or {}),
    }
    raw_lift = finops_bundle.get("day0_lift") if isinstance(finops_bundle.get("day0_lift"), dict) else {}
    day0_lift_block = {
        "has_active_data": bool(raw_lift.get("has_active_data", False)),
        "baseline_mode": str(raw_lift.get("baseline_mode") or "unshielded_fallback"),
        "badge_label": str(raw_lift.get("badge_label") or "Day-0 Origin Baseline"),
        "headline_lift_pct": round(float(raw_lift.get("headline_lift_pct", 0.0) or 0.0), 1),
        "avg_steps": dict(raw_lift.get("avg_steps") or {}),
        "bloat_pct": dict(raw_lift.get("bloat_pct") or {}),
        "marathon_rate_pct": dict(raw_lift.get("marathon_rate_pct") or {}),
        "avg_api_equiv_per_thread": dict(raw_lift.get("avg_api_equiv_per_thread") or {}),
        "highlights": list(raw_lift.get("highlights") or []),
    }
    raw_ci = finops_bundle.get("checkins") if isinstance(finops_bundle.get("checkins"), dict) else {}
    ci_pulse = raw_ci.get("menu_bar_pulse") if isinstance(raw_ci.get("menu_bar_pulse"), dict) else {}
    finops_checkins_block = {
        "has_unread": bool(ci_pulse.get("has_unread", False)),
        "menu_title": str(ci_pulse.get("menu_title") or ""),
        "latest_checkin": raw_ci.get("latest_checkin"),
    }
    try:
        active_leaks = detect_active_leaks()
    except Exception:
        active_leaks = []

    return {
        "status": "ok",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": __version__,
        "mode": effective_mode,
        "mode_label": "14-Day Trial Coach" if effective_mode == "starter_trial" else "Power Builder Coach",
        "graduation_threshold_events": _STARTER_GRADUATION_SHIELD_EVENTS,
        "include_benchmarks": bool(include_benchmarks),
        "hardware": hardware,
        "license": {
            "tier": tier,
            "tier_name": license_info.get("tier_name", "Community"),
            "mode": license_info.get("mode", "community_default"),
            "license_key_masked": license_info.get("license_key_masked"),
            "expires_at": license_info.get("expires_at"),
            "pro_plugin_installed": bool((license_info.get("pro_plugin") or {}).get("installed", False)),
        },
        "update": update_info,
        "audit_summary": audit_summary,
        "cost_mix": cost_mix,
        "shield_windows": shield_windows,
        "audit_vs_shield_explainer": explainer,
        "harness_coverage": harness_coverage,
        "coach_actions": coach_actions,
        "nudge_compliance": nudge_rep,
        "savings_range": savings_range_block,
        "dual_metric": dual_metric_block,
        "conditioning": conditioning_block,
        "day0_lift": day0_lift_block,
        "finops_checkins": finops_checkins_block,
        "headless_alerts": headless_alerts_block,
        "active_leaks": active_leaks,
        "power_diagnostics": {
            "coverage_gaps": coverage_gaps_block,
            "skills_and_turn0": skills_block,
            "marathon_outliers": top_outliers,
            "ambient_and_rem": ambient_and_rem,
            "model_mix": model_mix,
        },
    }


def format_coach_report(report: dict[str, Any]) -> str:
    """Render an adaptive terminal Progress & Coach scorecard for `body coach`."""
    hw = report.get("hardware") or {}
    lic = report.get("license") or {}
    upd = report.get("update") or {}
    aud = report.get("audit_summary") or {}
    mix = report.get("cost_mix") or {}
    sw = report.get("shield_windows") or {}
    sw_24 = sw.get("today") or {}
    sw_all = sw.get("all") or {}
    exp = report.get("audit_vs_shield_explainer") or {}
    cov = report.get("harness_coverage") or []
    actions = report.get("coach_actions") or []
    pdiag = report.get("power_diagnostics") or {}
    sr = report.get("savings_range") or {}
    cond = report.get("conditioning") or {}
    lift = report.get("day0_lift") or {}

    mode_lbl = report.get("mode_label", "Coach")
    upd_note = (
        f"update -> v{upd.get('latest_version')}"
        if upd.get("update_available")
        else f"v{report.get('version', __version__)}"
    )

    lines = [
        "=" * 88,
        f"  WHOLE BODY COMPUTE - {mode_lbl.upper()} (`body coach`)",
        f"  Hardware: {hw.get('chip', 'Apple Silicon')} ({hw.get('ram_total_gb', 0)} GB RAM · {hw.get('ram_free_gb', 0)} GB Free · {hw.get('ram_tier_label', '')})",
        f"  License:  {lic.get('tier_name', 'Community')} ({lic.get('tier', 'community')}) | Version: {upd_note}",
        "=" * 88,
        "",
        "  [1] Universal Progress & Bloat Scorecard (Tests/Benchmarks Excluded):",
        f"      • 30d Thread Audit:   {aud.get('conversations_scanned', 0):,} threads | avg {aud.get('avg_steps_per_thread', 0.0):.1f} steps/thread | {aud.get('bloat_pct', 0.0):.1f}% bloat (${aud.get('wasted_spend_usd', 0.0):,.2f} wasted)",
        f"      • True Cost Mix:      {mix.get('typed_prompt_pct', 0.0):.1f}% core prompt | {mix.get('tool_bloat_pct', 0.0):.1f}% tool output bloat | {mix.get('cache_reread_pct', 0.0):.1f}% quadratic re-reads",
        f"      • Live Shield Value:  Today ${sw_24.get('usd_saved', 0.0):,.2f} ({sw_24.get('events', 0):,} gates) | All-Time ${sw_all.get('usd_saved', 0.0):,.2f} ({sw_all.get('events', 0):,} gates, {sw_all.get('time_saved_display', '0.0s')})",
        f"      • 3-Tier Savings Range: ${float(sr.get('realistic_usd', 0.0)):,.2f} Realistic (${float(sr.get('floor_usd', 0.0)):,.2f} floor - ${float(sr.get('ceiling_usd', 0.0)):,.2f} ceiling)",
        f"      • Compute Conditioning: Score {int(cond.get('score', 0))}/100 ({cond.get('zone', 'STRAINED')}) | Streak: {int(cond.get('clean_context_streak_days', 0))}d ({int(cond.get('clean_context_streak_threads', 0))} threads)",
        f"      • Day-0 Origin Lift:    {float(lift.get('headline_lift_pct', 0.0)):+.1f}% ({lift.get('badge_label', 'Day-0 Origin Baseline')})",
    ]
    if lift.get("highlights"):
        lines.append(
            f"      • Origin Deltas:        {' | '.join(str(h) for h in lift['highlights'][:2])}"
        )
    lines.extend([
        "",
        f"  [2] {exp.get('headline', 'Audit vs. Shield Reconciliation')}:",
        f"      {exp.get('explanation', '')}",
        "",
        "  [3] Harness & Hook Coverage:",
    ])

    if cov:
        for row in cov[:6]:
            lines.append(
                f"      • {row.get('label', row.get('harness')):<24} "
                f"{int(row.get('threads', 0)):>4} threads | "
                f"{int(row.get('shield_events', 0)):>5} shielded (${float(row.get('shield_usd_saved', 0.0)):,.2f}) | "
                f"{row.get('hook_label', '')}"
            )
    else:
        lines.append("      • No local sessions scanned yet - run `body begin` in a repo to wire hooks.")

    ha = report.get("headless_alerts") or {}
    ha_alerts = ha.get("alerts") if isinstance(ha, dict) else None
    if isinstance(ha_alerts, list) and ha_alerts:
        lines.append("")
        lines.append(f"  [!] Headless Fleet & Over-Model Alerts ({len(ha_alerts)} active):")
        for al in ha_alerts[:4]:
            sev = str(al.get("severity") or "warn").upper()
            badge = "" if sev == "CRITICAL" else ""
            lines.append(f"      {badge} [{sev}] {al.get('title', '')}")
            if al.get("recommended_action"):
                lines.append(f"          ↳ {al['recommended_action']}")

    leaks = report.get("active_leaks") or []
    if leaks:
        leak_line = format_leaks_summary_line(leaks)
        if leak_line:
            lines.append("")
            lines.append(f"  [!] {leak_line}")

    lines.append("")
    lines.append(f"  [4] Ranked Next Actions ({mode_lbl}):")
    for idx, act in enumerate(actions, start=1):
        lines.append(f"      #{idx} {act.get('title', '')}  [{act.get('impact_tag', '')}]")
        lines.append(f"          Why: {act.get('why', '')}")
        lines.append(f"          Run: `{act.get('command', '')}`")

    if report.get("mode") == "power_builder":
        sk = pdiag.get("skills_and_turn0") or {}
        amb = pdiag.get("ambient_and_rem") or {}
        gaps = pdiag.get("coverage_gaps") or {}
        lines.extend(
            [
                "",
                "  [5] Power Builder Deep Telemetry:",
                f"      • Turn-0 & Skills:    {sk.get('installed_skills_count', 0)} installed | {sk.get('unread_skills_count', 0)} unread (0 reads, {sk.get('unread_turn0_tokens_per_turn', 0):,} tok/turn) | Tier {sk.get('turn0_tier', 'LEAN')}",
                f"      • Ambient & Memory:   {amb.get('staged_candidates_count', 0)} staged candidates | {amb.get('rem_sleep_runs', 0)} REM sleep pass(es) | {amb.get('total_memories', 0)} memories",
                f"      • Shield Gaps ({gaps.get('hours', 5.0):g}h):  {gaps.get('events_scanned', 0):,} audit events | {len(gaps.get('graduated_reflex_gates', []))} graduated / {len(gaps.get('shadow_reflex_gates', []))} shadow reflex gates",
            ]
        )

    nudge_rep = report.get("nudge_compliance") or {}
    nudge_rows = nudge_rep.get("nudges") or {}
    if isinstance(nudge_rows, dict) and nudge_rows:
        lines.extend(
            [
                "",
                "  [6] 7d Nudge Efficacy & Self-Tax (Transcript Replay):",
                f"      {'Nudge':<28} | {'Fired':>5} | {'Actionable':>10} | {'Followed':>8} | {'Bounced':>7} | {'Net Efficacy':>12} | {'Net Tok':>10} | {'Verdict':<16}",
                "      " + "-" * 114,
            ]
        )
        for nid in (
            "body_eyes",
            "body_scout_context_tax",
            "bbb_scout_grep",
            "body_loop",
            "context_snowball_guard",
        ):
            row = nudge_rows.get(nid)
            if not isinstance(row, dict):
                continue
            label = str(row.get("label") or nid)[:28]
            fired = int(row.get("fired", 0) or 0)
            actionable = int(row.get("actionable_firings", 0) or 0)
            followed = int(row.get("followed", 0) or 0)
            bounced = int(row.get("bounced_to_cloud", 0) or 0)
            eff = float(row.get("net_efficacy_pct", 0.0) or 0.0)
            net_tok = int(row.get("net_session_tokens_saved", 0) or 0)
            verdict = str(row.get("verdict") or "TUNE")
            lines.append(
                f"      {label:<28} | {fired:>5} | {actionable:>10} | {followed:>8} | {bounced:>7} | {eff:>11.1f}% | {net_tok:>+10,} | {verdict:<16}"
            )

    lines.append("=" * 88)
    return "\n".join(lines)
