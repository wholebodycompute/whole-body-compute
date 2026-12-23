"""BBB shield, savings, auto-updater, 10-organ doctor, reflex, and chaos commands."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys


def dispatch_shield_and_doctor(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd == "shield":
        from whole_body_compute.shield import (
            SUPPORTED_BOTS,
            ShieldInstaller,
            format_shield_status,
        )

        reset_gate_id = getattr(args, "reset_gate", None)
        prune_reflex = bool(getattr(args, "prune_reflex", False))
        bootstrap_reflex = bool(getattr(args, "bootstrap_reflex", False))
        if reset_gate_id or prune_reflex or bootstrap_reflex:
            from whole_body_compute.local.reflex_gate import (
                bootstrap_reflex_gates_from_logs,
                get_default_reflex_gate,
            )

            rg = get_default_reflex_gate()
            action_res: dict[str, object] = {}
            if prune_reflex:
                deleted_rows = rg.prune_test_repo_keys()
                action_res["pruned_rows"] = deleted_rows
                if not getattr(args, "json", False):
                    print(f"🧹 Pruned {deleted_rows} stale test/temp reflex gate row(s).")
            if bootstrap_reflex:
                boot_res = bootstrap_reflex_gates_from_logs(
                    gate=rg,
                    reset_existing=bool(getattr(args, "fresh_reflex", False)),
                )
                action_res["bootstrap"] = boot_res
                if not getattr(args, "json", False):
                    print(
                        f"⚡ Bootstrapped SpinalReflexGates: "
                        f"+{boot_res['recon_scout_samples']} recon_scout_sufficiency, "
                        f"+{boot_res.get('read_autoslice_samples', 0)} read_autoslice_window, "
                        f"+{boot_res['stdout_compaction_samples']} stdout_compaction sample(s)."
                    )
            if reset_gate_id:
                r_key = str(getattr(args, "repo_key", "__global__") or "__global__")
                rg.reset_circuit_breaker(reset_gate_id, repo_key=r_key)
                action_res["reset_gate"] = {"gate_id": reset_gate_id, "repo_key": r_key, "state": "SHADOW"}
                if not getattr(args, "json", False):
                    print(f"🔄 Reset SpinalReflexGate `{reset_gate_id}` [{r_key}] back to SHADOW.")
            if getattr(args, "json", False):
                print(json.dumps(action_res, indent=2))
            return 0

        installer = ShieldInstaller(workspace_dir=getattr(args, "workspace", None))
        scope = getattr(args, "scope", "workspace") or "workspace"
        bots_arg = getattr(args, "bots", None)
        all_bots = getattr(args, "all_bots", False)
        do_install = getattr(args, "install", False)
        dry_run = getattr(args, "dry_run", False)

        if all_bots:
            target_bots = list(SUPPORTED_BOTS.keys())
        elif bots_arg:
            target_bots = bots_arg
        else:
            target_bots = list(SUPPORTED_BOTS.keys()) if not do_install else ["antigravity", "claude-code"]

        if do_install:
            report = installer.install(bots=target_bots, scope=scope, dry_run=dry_run)
        else:
            report = installer.status(bots=target_bots, scope=scope)

        if getattr(args, "json", False):
            print(json.dumps(report, indent=2))
        else:
            print(format_shield_status(report))
        return 0  # [direct-edit]

    if cmd in ("savings", "leaderboard", "rank"):
        from whole_body_compute.shield import (
            ShieldTelemetryLedger,
            format_coverage_gaps,
            format_savings_card,
            format_savings_leaderboard,
            format_savings_receipt,
            get_coverage_gaps,
            get_savings_summary,
            record_workflow_run,
        )

        if getattr(args, "record_workflow", None):
            wf_name = str(getattr(args, "record_workflow", "") or "").strip()
            ok = record_workflow_run(
                wf_name,
                source=str(getattr(args, "wf_source", "script") or "script"),
                steps_executed=int(getattr(args, "steps", 1) or 1),
                ui_ops=int(getattr(args, "ui_ops", 0) or 0),
                elapsed_sec=float(getattr(args, "elapsed", 0.0) or 0.0),
                passed=not bool(getattr(args, "wf_failed", False)),
                baseline_tokens=getattr(args, "baseline_tokens", None),
                baseline_sec=getattr(args, "baseline_sec", None),
                price_per_m=float(getattr(args, "price_per_m", None) or 3.0),
                notes=str(getattr(args, "wf_notes", "") or ""),
            )
            if getattr(args, "json", False):
                print(json.dumps({"recorded": bool(ok), "workflow_name": wf_name}, indent=2))
            elif ok:
                print(f"⚡ Recorded deterministic workflow run: {wf_name}")
            else:
                print(f"Failed to record workflow run: {wf_name}", file=sys.stderr)
            return 0 if ok else 1

        if getattr(args, "gaps", False):
            gaps_report = get_coverage_gaps(hours=float(getattr(args, "hours", 5.0) or 5.0))
            if getattr(args, "json", False):
                print(json.dumps(gaps_report, indent=2))
            else:
                print(format_coverage_gaps(gaps_report))
            return 0

        if getattr(args, "reset", False):
            ledger = ShieldTelemetryLedger()
            deleted = ledger.reset()
            if getattr(args, "json", False):
                print(json.dumps({"reset": True, "deleted_rows": deleted}, indent=2))
            else:
                print(f"🧹 Reset Shield Telemetry Ledger ({deleted} records cleared).")
            return 0

        eff_win = getattr(args, "window", None)
        if not eff_win:
            if getattr(args, "today", False):
                eff_win = "today"
            elif getattr(args, "last_24h", False):
                eff_win = "24h"
            elif getattr(args, "last_7d", False):
                eff_win = "7d"
            elif getattr(args, "hours", None) is not None and float(args.hours) > 0:
                _h = float(args.hours)
                eff_win = f"{int(_h)}h" if _h.is_integer() else f"{_h:g}h"

        top_n = int(getattr(args, "top", 15) or 15)
        summary = get_savings_summary(
            bot_filter=getattr(args, "bot", None),
            project_filter=getattr(args, "project", None),
            price_per_m=getattr(args, "price_per_m", None),
            window=eff_win,
            top_limit=top_n,
        )  # [direct-edit]
        is_full_view = (
            str(getattr(args, "view_mode", "") or "").strip().lower() == "full"
            or bool(getattr(args, "full_view", False))
        )
        if getattr(args, "json", False):
            print(json.dumps(summary, indent=2))
        elif cmd in ("leaderboard", "rank") or getattr(args, "leaderboard", False):
            print(format_savings_leaderboard(summary, top_n=top_n))
        elif is_full_view:
            print(format_savings_receipt(summary))
            with contextlib.suppress(Exception):
                from whole_body_compute.tips import get_contextual_tip_for_savings

                print(f"\n{get_contextual_tip_for_savings(summary)}")
            with contextlib.suppress(Exception):
                from whole_body_compute.updater import format_update_notice

                notice = format_update_notice()
                if notice:
                    print(f"\n{notice}")
        else:
            print(format_savings_card(summary))
            with contextlib.suppress(Exception):
                from whole_body_compute.updater import format_update_notice

                notice = format_update_notice()
                if notice:
                    print(f"\n{notice}")
        return 0

    if cmd == "update":
        from whole_body_compute.updater import run_self_update

        res = run_self_update(
            dry_run=bool(getattr(args, "dry_run", False)),
            check_only=bool(getattr(args, "check", False)),
        )
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
            return 0 if res.get("status") != "error" else 1
        if not res.get("update_available"):
            print(f"whole-body-compute {res.get('current_version')} is up to date.")
            return 0
        if getattr(args, "check", False) or getattr(args, "dry_run", False):
            print(
                f"Update available: {res.get('current_version')} -> {res.get('latest_version')} "
                f"({res.get('install_method')}: `{res.get('upgrade_command')}`)"
            )
            return 0
        if res.get("status") == "updated":
            if res.get("hooks_refreshed"):
                print(
                    f"Updated whole-body-compute to {res.get('latest_version')} "
                    "and refreshed global IDE hooks."
                )
            else:
                print(
                    f"Updated whole-body-compute to {res.get('latest_version')}. "
                    "Run `body begin --global-only` to refresh hooks."
                )
            return 0
        if res.get("status") == "editable_checkout":
            print(res.get("message"))
            return 0
        print(f"Update failed ({res.get('returncode')}): {res.get('stderr') or res.get('stdout')}", file=sys.stderr)
        return 1

    if cmd in ("doctor", "status", "organs"):
        if (
            getattr(args, "export", None) is not None
            or bool(getattr(args, "send", False))
            or bool(getattr(args, "fetch", None))
            or bool(getattr(args, "fix_hooks", False))
        ):
            from whole_body_compute.doctor import cmd_doctor

            return cmd_doctor(args)
        _self = sys.modules["whole_body_compute.cli"]
        report = _self.check_10_organs()
        is_json = bool(getattr(args, "json", False))
        if not is_json:
            print(_self.format_organ_doctor_table(report))
            with contextlib.suppress(Exception):
                from whole_body_compute.updater import format_update_notice

                notice = format_update_notice()
                if notice:
                    print(f"\n{notice}")

        if getattr(args, "exercise", False):
            reflex = _self.exercise_10_organ_reflex_loop()
            if is_json:
                report["exercise"] = reflex
            else:
                print()
                print(_self.format_reflex_exercise_table(reflex))

        if getattr(args, "chaos", False):
            from whole_body_compute.chaos import ChaosOrganFuzzer

            fuzzer = ChaosOrganFuzzer(verbose=not is_json)
            chaos_res = fuzzer.run_all(quiet=is_json)
            if is_json:
                report["chaos"] = chaos_res

        if is_json:
            print(json.dumps(report, indent=2))
        return 0 if report.get("overall_status") != "fail" else 1

    if cmd in ("exercise", "reflex"):
        if getattr(args, "action", None) == "stats":
            from whole_body_compute.local.reflex_gate import (
                build_reflex_stats_report,
                format_reflex_stats_table,
            )

            stats_report = build_reflex_stats_report()
            if getattr(args, "json", False):
                print(json.dumps(stats_report, indent=2))
            else:
                print(format_reflex_stats_table(stats_report))
            return 0
        _self = sys.modules["whole_body_compute.cli"]
        reflex = _self.exercise_10_organ_reflex_loop()
        if getattr(args, "json", False):
            print(json.dumps(reflex, indent=2))
        else:
            print(_self.format_reflex_exercise_table(reflex))
        return 0 if reflex.get("all_passed") else 1

    if cmd in ("chaos", "gauntlet"):
        from whole_body_compute.chaos import ChaosOrganFuzzer

        is_json = bool(getattr(args, "json", False))
        fuzzer = ChaosOrganFuzzer(verbose=not is_json)
        chaos_res = fuzzer.run_all(quiet=is_json)
        if is_json:
            print(json.dumps(chaos_res, indent=2))
        return 0 if chaos_res.get("all_passed") else 1
    return None
