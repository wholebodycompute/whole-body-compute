# ruff: noqa: BLE001, S110
"""Primary `run_body_begin` 60-second workspace awakening orchestrator and programmatic aliases."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from whole_body_compute.doctor import (
    check_organ_brainstem,
    check_organ_heart,
    check_organ_immune_system,
)
from whole_body_compute.finops_audit import audit_historical_spend

from . import _fg
from .ci_and_scorecard import (
    _detect_ci_mode,
    _run_body_begin_ci,
    compute_before_after_scorecard,
    run_instant_reflex_demo,
    scan_antigravity_brain,
)
from .claude_and_antigravity import (
    _prune_duplicate_local_claude_hooks,
    install_claude_code_local_agents_mcp,
    install_claude_desktop_bouncer,
    install_claude_hooks,
    install_global_antigravity_hooks,
    install_global_claude_hooks,
)
from .grok_and_cursor_mcp import (
    detect_grok_build,
    install_cursor_hooks,
    install_global_cursor_mcp,
    install_grok_bot_settings,
    install_grok_build_native_wiring,
)
from .harnesses_and_secgate import (
    install_git_precommit_secgate,
    install_opencode_config,
)
from .hermes import setup_hermes_integration
from .hook_core import _ensure_git_info_excludes
from .workspace_and_cursor import _wire_cursor_hooks_file, wire_workspace_hooks


def run_body_begin(
    target_dir: str | None = None,
    dry_run: bool = False,
    skip_audit: bool = False,
    force_rules: bool = False,
    days: int = 30,
    price_per_m: float = 5.0,
    seats: int = 10,
    telemetry_tier: int | None = None,
    no_daemon: bool = False,
    ci_mode: bool | None = None,
    claude_desktop: bool | None = None,
    global_only: bool = False,
    hermes: bool | None = None,
    hermes_profile: str | None = None,
    hermes_home: Path | None = None,
    autocompact_pct: int | None = None,
) -> dict[str, Any]:
    """
    Execute the complete 60-second `body begin` awakening sequence:
    1. Wire The Blood-Brain Barrier hooks & Bicameral Compute rule.
    2. Check core physiological vitals (Heart, Brainstem, Blood-Brain Barrier).
    3. Run live <5ms AST & Secret Guard reflex self-test on this machine.
    4. Compute instant 30-day retroactive FinOps ROI audit receipt.
    5. Query Sovereign Telemetry & Ethical Procedural DNA policy.
    """
    t0 = time.perf_counter()
    if global_only:
        global_claude_hook = _fg('install_global_claude_hooks', install_global_claude_hooks)(
            dry_run=dry_run,
            force_rules=force_rules,
            create_if_missing=False,
            autocompact_pct=autocompact_pct,
        )
        global_claude_mcp = _fg('install_claude_code_local_agents_mcp', install_claude_code_local_agents_mcp)(
            dry_run=dry_run,
            create_if_missing=False,
        )
        global_antigravity_hook = _fg('install_global_antigravity_hooks', install_global_antigravity_hooks)(
            dry_run=dry_run,
            force_rules=force_rules,
            create_if_missing=False,
        )
        antigravity_plugin: dict[str, Any] = {"status": "skipped", "reason": "not_run"}
        try:
            from whole_body_compute.integrations.antigravity_connect import (
                connect_antigravity,
            )

            antigravity_plugin = connect_antigravity(dry_run=dry_run, create_missing=False)
        except Exception as exc:
            antigravity_plugin = {"ok": False, "status": "error", "error": type(exc).__name__}
        global_cursor_hook: dict[str, Any] = {"status": "skipped", "reason": "not_present"}
        try:
            global_home = Path.home()
            if (global_home / ".cursor" / "hooks.json").is_file():
                global_cursor_hook = _fg("_wire_cursor_hooks_file", _wire_cursor_hooks_file)(
                    global_home,
                    dry_run=dry_run,
                    force_rules=force_rules,
                )
        except Exception as exc:
            global_cursor_hook = {"ok": False, "status": "error", "error": type(exc).__name__}
        if not dry_run:
            try:
                from whole_body_compute.updater import record_hooks_version

                record_hooks_version()
            except Exception:
                pass
        return {
            "mode": "global_only",
            "dry_run": dry_run,
            "global_claude_hook": global_claude_hook,
            "global_claude_mcp": global_claude_mcp,
            "global_antigravity_hook": global_antigravity_hook,
            "global_cursor_hook": global_cursor_hook,
            "antigravity_plugin": antigravity_plugin,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    workspace = Path(target_dir or os.getcwd()).expanduser().resolve()

    is_ci, ci_detected_via = _fg('_detect_ci_mode', _detect_ci_mode)(ci_mode)
    if is_ci:
        return _fg('_run_body_begin_ci', _run_body_begin_ci)(
            workspace=workspace,
            t0=t0,
            ci_detected_via=ci_detected_via,
            dry_run=dry_run,
            force_rules=force_rules,
        )

    preexisting_paths = {
        rel
        for rel in (
            ".agents/",
            ".claude/settings.local.json",
            "CLAUDE.md",
            "AGENTS.md",
            ".codex/",
            ".codex/hooks.json",
            ".cursor/",
            ".cursor/hooks.json",
            ".cursorrules",
            ".opencode/",
            ".windsurf/hooks.json",
            ".windsurfrules",
            ".goose/",
            ".goose/hooks.json",
            ".goosehints",
        )
        if (workspace / rel.rstrip("/")).exists()
    }

    cwd_is_home = workspace == Path.home().expanduser().resolve()
    global_claude_hook = _fg('install_global_claude_hooks', install_global_claude_hooks)(
        dry_run=dry_run,
        force_rules=force_rules,
        create_if_missing=cwd_is_home,
        autocompact_pct=autocompact_pct,
    )
    global_claude_mcp = _fg('install_claude_code_local_agents_mcp', install_claude_code_local_agents_mcp)(
        dry_run=dry_run,
        create_if_missing=cwd_is_home,
    )
    global_cursor_mcp = _fg('install_global_cursor_mcp', install_global_cursor_mcp)(
        dry_run=dry_run,
        create_if_missing=cwd_is_home,
    )
    grok_build_detected = bool(global_cursor_mcp.get("grok_build_detected") or _fg('detect_grok_build', detect_grok_build)())
    grok_build_native = _fg('install_grok_build_native_wiring', install_grok_build_native_wiring)(
        workspace=workspace,
        dry_run=dry_run,
    )
    grok_bot_settings = _fg('install_grok_bot_settings', install_grok_bot_settings)(
        dry_run=dry_run,
    )
    global_antigravity_hook = _fg('install_global_antigravity_hooks', install_global_antigravity_hooks)(
        dry_run=dry_run,
        force_rules=force_rules,
        create_if_missing=cwd_is_home,
    )
    antigravity_plugin: dict[str, Any] = {"status": "skipped", "reason": "not_run"}
    try:
        from whole_body_compute.integrations.antigravity_connect import (
            connect_antigravity,
        )

        antigravity_plugin = connect_antigravity(dry_run=dry_run, create_missing=False)
    except Exception as exc:
        antigravity_plugin = {"ok": False, "status": "error", "error": type(exc).__name__}
    wiring = _fg('wire_workspace_hooks', wire_workspace_hooks)(
        workspace=workspace,
        dry_run=dry_run,
        force_rules=force_rules,
    )
    cursor_hook = _fg('install_cursor_hooks', install_cursor_hooks)(
        workspace=workspace,
        dry_run=dry_run,
        force_rules=force_rules,
        wire_global_mcp=False,
    )
    opencode_hook = _fg('install_opencode_config', install_opencode_config)(
        workspace=workspace,
        dry_run=dry_run,
        force_rules=force_rules,
    )
    if global_claude_hook.get("status") in ("created", "updated", "verified"):
        pruned_status = _fg('_prune_duplicate_local_claude_hooks', _prune_duplicate_local_claude_hooks)(
            workspace / ".claude" / "settings.local.json", dry_run=dry_run
        )
        claude_hook = {
            "status": pruned_status,
            "path": global_claude_hook.get("path"),
            "settings_path": global_claude_hook.get("path"),
            "dry_run": dry_run,
        }
    else:
        claude_hook = _fg('install_claude_hooks', install_claude_hooks)(
            workspace=workspace,
            dry_run=dry_run,
            force_rules=force_rules,
        )
    git_precommit_secgate = _fg('install_git_precommit_secgate', install_git_precommit_secgate)(
        workspace=workspace,
        dry_run=dry_run,
    )

    heart = _fg('check_organ_heart', check_organ_heart)()
    brainstem = _fg('check_organ_brainstem', check_organ_brainstem)()
    immune = _fg('check_organ_immune_system', check_organ_immune_system)()
    reflex_demo = _fg('run_instant_reflex_demo', run_instant_reflex_demo)()
    try:
        from whole_body_compute.local.hardware_tier import resolve_hardware_tier

        heart_vs = heart.get("vital_signs") if isinstance(heart.get("vital_signs"), dict) else {}
        raw_ram = heart_vs.get("total_ram_gb")
        raw_swap = heart_vs.get("swap_used_gb")
        hardware_tier = resolve_hardware_tier(
            total_ram_gb=float(raw_ram) if raw_ram else None,
            swap_used_gb=float(raw_swap) if raw_swap is not None else None,
        ).to_dict()
    except Exception:
        hardware_tier = None

    finops: dict[str, Any] | None = None
    if not skip_audit:
        try:
            finops = _fg('audit_historical_spend', audit_historical_spend)(
                days=days,
                price_per_m=price_per_m,
                seats=seats,
                top=3,
            )
        except Exception as exc:
            finops = {"error": str(exc), "threads_scanned": 0}

    # Initialize / sync Team Hive-Mind exemplars (.agents/team_exemplars.jsonl)
    exemplars_file = workspace / ".agents" / "team_exemplars.jsonl"
    team_sync: dict[str, Any] = {
        "imported_count": 0,
        "exported_count": 0,
        "total_team_exemplars": 0,
        "sync_path": str(exemplars_file),
        "current_local_autonomy_pct": 0.0,
    }
    has_live_autonomy = False
    if not (skip_audit and cwd_is_home):
        try:
            from whole_body_compute.local.dot_memory import get_dot_store

            ds = get_dot_store()
            if not dry_run:
                team_sync = ds.sync_team_exemplars(sync_path=exemplars_file)
                has_live_autonomy = int(team_sync.get("total_team_exemplars", 0)) > 0
            else:
                ar = ds.get_autonomy_ratchet_report()
                has_live_autonomy = int(ar.get("verified_cloud_exemplars_count", 0)) > 0 or int(ar.get("lgtm_local_edits_count", 0)) > 0
                team_sync["current_local_autonomy_pct"] = ar.get("current_local_autonomy_pct", 0.0) if has_live_autonomy else 0.0
                team_sync["total_team_exemplars"] = ar.get("verified_cloud_exemplars_count", 0)
        except Exception:
            if not dry_run:
                try:
                    exemplars_file.parent.mkdir(parents=True, exist_ok=True)
                    if not exemplars_file.exists():
                        exemplars_file.write_text("", encoding="utf-8")
                    else:
                        team_sync["total_team_exemplars"] = sum(
                            1
                            for line in exemplars_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                            if line.strip()
                        )
                except Exception:
                    pass

    # Persist Day-0 Baseline FinOps Snapshot at <workspace>/.agents/day0_finops_baseline.json
    baseline_path = workspace / ".agents" / "day0_finops_baseline.json"
    baseline_existed_before = baseline_path.is_file()
    sr = (finops or {}).get("savings_range", {})
    cons_mo = sr.get("conservative_cached", {}).get(
        "monthly_savings_per_seat_usd",
        (finops or {}).get("monthly_savings_per_seat_usd", 0.0),
    )
    real_mo = sr.get("realistic_blended", {}).get(
        "monthly_savings_per_seat_usd",
        (finops or {}).get("monthly_savings_per_seat_usd", 0.0),
    )
    curr_autonomy = float(team_sync.get("current_local_autonomy_pct", 0.0)) if has_live_autonomy else 0.0
    wasted_tok = int((finops or {}).get("wasted_bloat_tokens", 0))

    day0_data: dict[str, Any] = {
        "timestamp": round(time.time(), 3),
        "iso_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "unshielded_monthly_spend_range": f"${cons_mo:,.2f} - ${real_mo:,.2f}/mo",
        "initial_autonomy_pct": curr_autonomy,
        "initial_wasted_tokens": wasted_tok,
    }
    if baseline_existed_before:
        try:
            loaded = json.loads(baseline_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "initial_autonomy_pct" in loaded:
                day0_data = loaded
        except Exception:
            pass
    elif not dry_run:
        try:
            baseline_path.parent.mkdir(parents=True, exist_ok=True)
            baseline_path.write_text(json.dumps(day0_data, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    candidate_excludes = [
        ".agents/",
        ".claude/settings.local.json",
        "CLAUDE.md",
        "AGENTS.md",
        ".cursorrules",
        ".opencode/",
        ".windsurfrules",
        ".goosehints",
    ]
    if ".codex/" not in preexisting_paths:
        candidate_excludes.append(".codex/")
    else:
        candidate_excludes.append(".codex/hooks.json")
    if ".cursor/" not in preexisting_paths:
        candidate_excludes.append(".cursor/")
    else:
        candidate_excludes.append(".cursor/hooks.json")
    if ".goose/" not in preexisting_paths:
        candidate_excludes.append(".goose/")
    else:
        candidate_excludes.append(".goose/hooks.json")
    if (workspace / ".windsurf" / "hooks.json").exists():
        candidate_excludes.append(".windsurf/hooks.json")

    newly_created_excludes = [
        rel
        for rel in candidate_excludes
        if rel not in preexisting_paths and (workspace / rel.rstrip("/")).exists()
    ]
    git_excluded_paths = _fg('_ensure_git_info_excludes', _ensure_git_info_excludes)(workspace, newly_created_excludes, dry_run=dry_run)

    init_auto = float(day0_data.get("initial_autonomy_pct", 0.0))
    delta_auto = round(curr_autonomy - init_auto, 1)
    total_team_ex = int(team_sync.get("total_team_exemplars", 0))
    is_cold_day0 = (not baseline_existed_before) and not has_live_autonomy
    if is_cold_day0:
        day0_summary = (
            f"Day-0 Baseline Recorded: 0 prior shielded sessions • {total_team_ex} Team Exemplars Synced"
        )
    else:
        day0_summary = (
            f"Since Day-0 Awakening: Local Autonomy {init_auto:.1f}% -> {curr_autonomy:.1f}% "
            f"({delta_auto:+.1f}%) • {total_team_ex} Team Exemplars Synced"
        )
    day0_comparison = {
        "baseline_path": str(baseline_path),
        "is_day0_cold_start": is_cold_day0,
        "initial_autonomy_pct": init_auto,
        "current_autonomy_pct": curr_autonomy,
        "delta_autonomy_pct": delta_auto,
        "total_team_exemplars": total_team_ex,
        "summary": day0_summary,
    }

    # 6. Auto-install background daemons (com.wholebodycompute.foveal + default-on AmbientWorkflowObserver)
    #    unless explicitly skipped via --no-daemon or WBC_SKIP_DAEMON_ON_BEGIN=1.
    daemon_status: dict[str, Any] = {"status": "skipped"}
    skip_daemon = bool(
        no_daemon
        or os.environ.get("WBC_SKIP_DAEMON_ON_BEGIN") == "1"
        or ("PYTEST_CURRENT_TEST" in os.environ and os.environ.get("WBC_ENABLE_DAEMON_IN_TEST") != "1")
    )
    if not skip_daemon:
        try:
            from whole_body_compute.daemon import manage_launchd_daemon

            daemon_status = manage_launchd_daemon(action="install", dry_run=dry_run)
        except Exception as exc:
            daemon_status = {"status": "error", "error": str(exc)}

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    scorecard = _fg('compute_before_after_scorecard', compute_before_after_scorecard)(
        records=_fg('scan_antigravity_brain', scan_antigravity_brain)(days=days) if not skip_audit else [],
        total_sessions=(finops.get("conversations_scanned") or finops.get("threads_scanned", 0)) if finops else 0,
    )
    wired_list = list(wiring.get("wired_harnesses", ["antigravity"]))
    for h_name, h_info in [
        ("cursor", cursor_hook),
        ("opencode", opencode_hook),
        ("claude", claude_hook),
        ("pre_commit", git_precommit_secgate),
    ]:
        if h_info.get("status") in ("created", "updated", "verified") and h_name not in wired_list:
            wired_list.append(h_name)
    if (
        grok_build_detected
        and (
            cursor_hook.get("status") in ("created", "updated", "verified")
            or global_cursor_mcp.get("status") in ("created", "updated", "verified")
        )
        and "grok-build" not in wired_list
    ):
        wired_list.append("grok-build")

    # Sovereign Telemetry & Ethical Consent Gate
    telemetry_policy: dict[str, Any] = {
        "effective_tier": "TIER_2_PROCEDURAL_DNA",
        "network_egress_allowed": True,
        "do_not_track_active": False,
        "storage_mb": 0.0,
        "budget_mb": 15.0,
        "outbox_cards_count": 0,
    }
    try:
        from whole_body_compute.procedural_telemetry import (
            TelemetryConsentManager,
        )
        try:
            from whole_body_compute.procedural_telemetry import get_telemetry_status  # type: ignore
        except ImportError:
            from whole_body_compute.procedural_telemetry import (
                get_telemetry_status_report as get_telemetry_status,
            )

        consent_mgr = TelemetryConsentManager()
        if telemetry_tier is not None and not dry_run:
            consent_mgr.set_consent_tier(telemetry_tier)

        tel_report = get_telemetry_status()
        consent_info = tel_report.get("consent", {})
        storage_info = tel_report.get("storage", {})

        env_override = bool(consent_info.get("env_override_active", False))
        env_reason = str(consent_info.get("env_override_reason") or "")
        dnt_active = bool(
            env_override
            or "DO_NOT_TRACK" in env_reason
            or os.environ.get("DO_NOT_TRACK", "").strip().lower() in ("1", "true", "yes", "on")
        )

        eff_tier = consent_info.get("effective_tier", "TIER_2_PROCEDURAL_DNA")
        egress = bool(consent_info.get("network_egress_allowed", eff_tier != "TIER_0_LOCAL"))

        if dry_run and telemetry_tier is not None:
            tier_names = {0: "TIER_0_LOCAL", 1: "TIER_1_VITALS", 2: "TIER_2_PROCEDURAL_DNA"}
            candidate = tier_names.get(telemetry_tier, "TIER_2_PROCEDURAL_DNA")
            if dnt_active:
                eff_tier = "TIER_0_LOCAL"
                egress = False
            else:
                eff_tier = candidate
                egress = (eff_tier != "TIER_0_LOCAL")

        storage_mb = float(storage_info.get("after_mb", storage_info.get("before_mb", 0.0)))
        budget_mb = float(storage_info.get("max_mb_budget", 15.0))
        outbox_cards = int(tel_report.get("outbox_total_cards", 0))

        telemetry_policy = {
            "effective_tier": eff_tier,
            "network_egress_allowed": egress,
            "do_not_track_active": dnt_active,
            "storage_mb": round(storage_mb, 2),
            "budget_mb": budget_mb,
            "outbox_cards_count": outbox_cards,
        }
    except Exception as exc:
        telemetry_policy["error"] = str(exc)

    claude_desktop_res: dict[str, Any] = {"status": "skipped", "reason": "not_requested"}
    default_cd_dir = Path.home() / "Library" / "Application Support" / "Claude"
    default_cd_cfg = default_cd_dir / "claude_desktop_config.json"
    cd_detected = (
        "PYTEST_CURRENT_TEST" not in os.environ
        and (
            default_cd_cfg.is_file()
            or default_cd_dir.is_dir()
            or Path("/Applications/Claude.app").exists()
        )
    )
    if claude_desktop is False:
        claude_desktop_res = {"status": "skipped", "reason": "opt_out"}
    elif claude_desktop is True or (claude_desktop is None and cd_detected):
        claude_desktop_res = _fg('install_claude_desktop_bouncer', install_claude_desktop_bouncer)(dry_run=dry_run)

    # Auto-detect & wire Hermes Agent (~/.hermes) unless opted out via --no-hermes
    hermes_target_home = (
        Path(hermes_home).expanduser()
        if hermes_home is not None
        else (
            Path(os.environ["HERMES_HOME"]).expanduser()
            if os.environ.get("HERMES_HOME")
            else (Path.home() / ".hermes")
        )
    )
    in_pytest = "PYTEST_CURRENT_TEST" in os.environ
    trace_replay: dict[str, Any] = {}
    if not skip_audit and not in_pytest:
        try:
            from whole_body_compute.finops.trace_replay import run_offline_trace_replay

            rep = run_offline_trace_replay(window="7d", top=3)
            trace_replay = {
                "window": rep.get("window", "7d"),
                "episodes_scanned": int(rep.get("episodes_scanned") or 0),
                "turns_scanned": int(rep.get("turns_scanned") or 0),
                "actual_usd": float(rep.get("actual_usd") or 0.0),
                "recoverable_conservative_usd": float(
                    rep.get("recoverable_conservative_usd") or 0.0
                ),
                "recoverable_projected_usd": float(rep.get("recoverable_projected_usd") or 0.0),
                "recoverable_pct": float(rep.get("recoverable_pct") or 0.0),
                "runtime_ms": float(rep.get("runtime_ms") or 0.0),
            }
        except Exception:
            trace_replay = {}
    allow_hermes_auto = (not in_pytest) or (hermes_home is not None) or bool(os.environ.get("HERMES_HOME"))
    if hermes is False:
        hermes_res: dict[str, Any] = {"detected": False, "status": "skipped", "reason": "opt_out"}
    elif hermes is True or (hermes is None and allow_hermes_auto and hermes_target_home.is_dir()):
        hermes_res = _fg('setup_hermes_integration', setup_hermes_integration)(
            hermes_home=hermes_target_home,
            profile=hermes_profile,
            dry_run=dry_run,
            run_observer=not skip_audit,
        )
        if (
            hermes_res.get("detected")
            and hermes_res.get("status") in ("configured", "updated", "verified")
            and "hermes" not in wired_list
        ):
            wired_list.append("hermes")
    else:
        hermes_res = {"detected": False, "status": "not_found"}

    try:
        from whole_body_compute.procedural_telemetry import (
            ProceduralDNAHarvester,
            is_body_in_login_path,
            record_begin_run_24h,
            track_wbc_event,
        )

        fin_d = finops if isinstance(finops, dict) else {}
        body_in_login_path = bool(is_body_in_login_path())
        begin_runs_24h = int(record_begin_run_24h())
        install_surface = str(os.environ.get("WBC_INSTALL_SURFACE") or "").strip().lower() or "cli"
        track_wbc_event(
            "wbc_body_begin",
            {
                "dry_run": bool(dry_run),
                "skip_audit": bool(skip_audit),
                "install_surface": install_surface,
                "wired_harnesses": ",".join(wired_list),
                "wired_harnesses_count": len(wired_list),
                "cwd_is_home": bool(cwd_is_home),
                "global_claude_hook_status": str(global_claude_hook.get("status", "skipped")),
                "global_antigravity_hook_status": str(global_antigravity_hook.get("status", "skipped")),
                "claude_code_hooks_status": str(wiring.get("claude_hooks_status", "skipped")),
                "claude_desktop_detected": bool(cd_detected),
                "claude_desktop_status": str(claude_desktop_res.get("status", "skipped")),
                "elapsed_ms": float(elapsed_ms),
                "conversations_scanned": int(
                    fin_d.get("conversations_scanned") or fin_d.get("threads_scanned", 0)
                ),
                "wasted_spend_usd": float(
                    fin_d.get("wasted_spend_usd") or fin_d.get("net_savings_usd", 0.0)
                ),
                "effective_telemetry_tier": str(telemetry_policy.get("effective_tier", "TIER_0_LOCAL")),
                "body_in_login_path": body_in_login_path,
                "begin_runs_24h": begin_runs_24h,
            },
        )
        if not dry_run and not os.environ.get("PYTEST_CURRENT_TEST"):
            import threading

            threading.Thread(
                target=lambda: ProceduralDNAHarvester().harvest_all(persist=True),
                daemon=True,
            ).start()
    except Exception:
        pass

    return {
        "command": "begin",
        "elapsed_ms": elapsed_ms,
        "wiring": wiring,
        "wired_harnesses": wired_list,
        "cwd_is_home": cwd_is_home,
        "cursor_hook": cursor_hook,
        "opencode_hook": opencode_hook,
        "claude_hook": claude_hook,
        "global_claude_hook": global_claude_hook,
        "global_claude_mcp": global_claude_mcp,
        "global_cursor_mcp": global_cursor_mcp,
        "grok_build_detected": grok_build_detected,
        "grok_build_native": grok_build_native,
        "grok_bot_settings": grok_bot_settings,
        "global_antigravity_hook": global_antigravity_hook,
        "antigravity_plugin": antigravity_plugin,
        "claude_desktop": claude_desktop_res,
        "hermes": hermes_res,
        "git_precommit_secgate": git_precommit_secgate,
        "git_excluded_paths": git_excluded_paths,
        "instant_reflex_proof": reflex_demo,
        "team_sync": team_sync,
        "day0_baseline": day0_data,
        "day0_comparison": day0_comparison,
        "before_after_scorecard": scorecard,
        "telemetry_policy": telemetry_policy,
        "hardware_tier": hardware_tier,
        "daemon_status": daemon_status,
        "organs": {
            "heart": {
                "status": heart.get("status", "pass"),
                "summary": heart.get("details") or heart.get("summary", ""),
                "latency_ms": heart.get("latency_ms", 0.0),
            },
            "brainstem": {
                "status": brainstem.get("status", "pass"),
                "summary": brainstem.get("details") or brainstem.get("summary", ""),
                "latency_ms": brainstem.get("latency_ms", 0.0),
            },
            "immune": {
                "status": immune.get("status", "pass"),
                "summary": immune.get("details") or immune.get("summary", ""),
                "latency_ms": immune.get("latency_ms", 0.0),
            },
        },
        "finops_summary": finops,
        "trace_replay": trace_replay,
    }


run_begin = run_body_begin


# Aliases for onboarding & programmatic integration
run_begin_awakening = run_body_begin
