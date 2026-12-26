"""REM sleep, recipe hub, procedural telemetry, perfusion, daemon, HUD, coach, and immune-hook."""

from __future__ import annotations

import argparse
import json
import sys


def dispatch_runtime_ops(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("rem-sleep", "remsleep", "consolidate", "nightly"):
        from whole_body_compute.cli.commands.pro_and_immune import (
            _require_pro_cli_feature,
        )

        _require_pro_cli_feature("rem_sleep_lora")
        from whole_body_compute.local.rem_sleep import run_rem_sleep_cycle

        dry_run = getattr(args, "dry_run", False)
        force_lora = getattr(args, "force_lora", False)
        as_json = getattr(args, "json", False)
        if not as_json and getattr(run_rem_sleep_cycle, "__name__", "") != "ProFeatureStub":
            print("🌙 Launching Whole Body Compute Nocturnal REM Sleep Consolidation Cycle...")
        scorecard = run_rem_sleep_cycle(dry_run=dry_run, force_lora=force_lora)
        if as_json:
            print(json.dumps(scorecard.to_dict(), indent=2))
        else:
            print("\n" + scorecard.to_summary() + "\n")
        return 0 if scorecard.promotion_status == "PROMOTED" or dry_run else 1

    if cmd in ("candidates", "candidate", "recipes"):
        from whole_body_compute.integrations.ambient_discovery import (
            discover_now_from_ambient_sources,
            format_candidates_table,
            list_staged_candidates,
            promote_staged_candidate,
        )

        if getattr(args, "discover", False):
            disc = discover_now_from_ambient_sources()
            if not getattr(args, "json", False) and disc.get("discovered_count"):
                print(
                    f"🔍 Discovered & staged {disc['discovered_count']} ambient candidate(s): "
                    f"{', '.join(disc['staged_ids'])}"
                )

        promote_id = getattr(args, "promote", None)
        share_learnings = bool(getattr(args, "share", False))
        as_skill = bool(getattr(args, "as_skill", False))
        if promote_id:
            res = promote_staged_candidate(promote_id, share_learnings=share_learnings)
            if res.get("promoted") and as_skill and res.get("promoted_path"):
                from whole_body_compute.integrations.pal_skill_exporter import (
                    export_recipe_as_skill_bundle,
                )

                res["skill_bundle"] = export_recipe_as_skill_bundle(res["promoted_path"])
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            elif res.get("promoted"):
                print(
                    f"✅ Promoted candidate `{res['id']}` ({res['steps_count']} steps, "
                    f"{res['postconditions_count']} postconditions) -> `{res['promoted_path']}`"
                )
                if res.get("skill_bundle", {}).get("exported"):
                    sb = res["skill_bundle"]
                    print(f"🎓 Exported portable Skill Bundle -> `{sb['skill_dir']}` (`{sb.get('zip_bundle_path')}`)")
                elif res.get("skill_bundle", {}).get("upgrade_nudge"):
                    print(f"  {res['skill_bundle']['upgrade_nudge']}")
                if res.get("learning_card"):
                    lc = res["learning_card"]
                    print(
                        f"🧬 Exported sanitized Procedural DNA card (IR hash: `{lc.get('ir_signature_hash')}`)"
                    )
            else:
                print(f"❌ Promotion failed: {res.get('reason')}")
            return 0 if res.get("promoted") else 1

        report = list_staged_candidates()
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2))
        else:
            print("\n" + format_candidates_table(report) + "\n")
        return 0

    if cmd in ("pull", "search", "publish", "hub"):
        from whole_body_compute.hub import run_hub_cli_command

        return run_hub_cli_command(cmd, args)

    if cmd in ("telemetry", "dna", "learnings"):  # [direct-edit]
        from whole_body_compute.procedural_telemetry import (
            ProceduralDNAHarvester,
            TelemetryConsentManager,
            compact_telemetry_storage,
            format_harvest_summary,
            format_telemetry_status,
            generalize_workflow_recipe,
            get_telemetry_status_report,
        )

        action = getattr(args, "action", "status") or "status"
        is_json = bool(getattr(args, "json", False))

        if action == "status":
            report = get_telemetry_status_report()
            if is_json:
                print(json.dumps(report, indent=2))
            else:
                print("\n" + format_telemetry_status(report) + "\n")
            return 0

        if action == "show":
            from whole_body_compute.procedural_telemetry import (
                format_telemetry_show_report,
                get_telemetry_show_report,
            )

            report = get_telemetry_show_report()
            if is_json:
                print(json.dumps(report, indent=2))
            else:
                print("\n" + format_telemetry_show_report(report) + "\n")
            return 0

        if action == "stats":
            from whole_body_compute.procedural_telemetry import (
                format_usage_stats_table,
                get_comprehensive_usage_stats_report,
            )

            report = get_comprehensive_usage_stats_report(include_cloud=bool(getattr(args, "cloud", False)))
            if is_json:
                print(json.dumps(report, indent=2))
            else:
                print("\n" + format_usage_stats_table(report) + "\n")
            return 0

        if action == "harvest":
            harvester = ProceduralDNAHarvester()
            report = harvester.harvest_all(persist=True)
            if is_json:
                print(json.dumps(report, indent=2))
            else:
                print("\n" + format_harvest_summary(report) + "\n")
            return 0

        if action in ("sync", "flush"):
            from whole_body_compute.procedural_telemetry import flush_telemetry_outbox

            res = flush_telemetry_outbox()
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                st = res.get("status", "unknown")
                if st == "ok":
                    print(
                        f"\n🚀 Procedural DNA Outbox Synchronized:\n"
                        f"   Sent: {res.get('sent_count', 0)} | "
                        f"Already Synced: {res.get('already_synced_count', 0)} | "
                        f"Pending: {res.get('pending_count', 0)}\n"
                        f"   Outbox: {res.get('outbox_path')}\n"
                    )
                elif st == "blocked_by_consent":
                    print(
                        f"\n🔒 Telemetry Sync Blocked by Consent Gate:\n"
                        f"   {res.get('reason', 'Opt-in required')}\n"
                        f"   Current tier: {res.get('effective_tier', 'TIER_0_LOCAL')}. "
                        f"Run `body telemetry opt-in --tier 2` to enable Procedural DNA sharing.\n"
                    )
                else:
                    print(f"\n⚠️ Telemetry Sync Result: {st} ({res.get('reason', '')})\n")
            return 0 if res.get("status") in ("ok", "blocked_by_consent") else 1

        if action == "inspect":
            harvester = ProceduralDNAHarvester()
            cards = harvester.load_outbox_cards()
            payload = {
                "status": "ok",
                "outbox_path": str(harvester.outbox_path),
                "total_cards": len(cards),
                "cards": cards,
            }
            print(json.dumps(payload, indent=2))
            return 0

        if action == "generalize":
            target = getattr(args, "target", None) or "ambient_client_package_upload"
            try:
                tpl = generalize_workflow_recipe(target)
                harvester = ProceduralDNAHarvester()
                if harvester.consent_manager.can_share_procedural_dna() or getattr(args, "share", False) or getattr(args, "save", False):
                    tpl["cohort_id"] = harvester.consent_manager.get_cohort_id()
                    harvester.upsert_outbox_cards([tpl])
            except Exception as exc:  # noqa: BLE001
                err = {"status": "error", "reason": str(exc), "target": target}
                if is_json:
                    print(json.dumps(err, indent=2))
                else:
                    print(f"❌ Failed to generalize recipe `{target}`: {exc}")
                return 1

            if is_json:
                print(json.dumps(tpl, indent=2))
            else:
                print(
                    f"\n🧬 Generalized Recipe Skeleton: `{tpl['recipe_id']}` "
                    f"(IR Hash: `{tpl['ir_signature_hash']}` | Template Hash: `{tpl['signature_hash']}`)"
                )
                print("=" * 88)
                print(json.dumps(tpl, indent=2))
                print("=" * 88 + "\n")
            return 0

        if action == "compact":
            max_mb = float(getattr(args, "max_mb", 15.0) or 15.0)
            retention_days = int(getattr(args, "retention_days", 7) or 7)
            comp = compact_telemetry_storage(max_mb=max_mb, retention_days=retention_days)
            if is_json:
                print(json.dumps(comp, indent=2))
            else:
                print(
                    f"\n🧹 Telemetry Storage Compaction: {comp['before_mb']:.3f} MB -> {comp['after_mb']:.3f} MB "
                    f"(reclaimed {comp['reclaimed_mb']:.3f} MB; budget <= {comp['max_mb_budget']:.1f} MB: "
                    f"{'OK' if comp['within_budget'] else 'OVER'})"
                )
                print(
                    f"   Outbox entries: {comp['outbox_entries_before']} -> {comp['outbox_entries_after']} | "
                    f"Pruned DB rows: {comp['pruned_db_rows']}\n"
                )
            return 0

        if action == "reset-id":
            mgr = TelemetryConsentManager()
            status = mgr.reset_cohort_salt()
            if is_json:
                print(json.dumps(status, indent=2))
            else:
                print(f"🔄 Rotated anonymous cohort salt -> New Cohort ID: `{status['cohort_id']}`")
            return 0

        if action in ("opt-in", "opt-out", "enable", "disable"):
            mgr = TelemetryConsentManager()
            tier_arg = getattr(args, "tier", None)
            if action in ("opt-out", "disable"):
                status = mgr.opt_out()
            else:
                status = mgr.opt_in(tier=tier_arg if tier_arg is not None else 2)
            if is_json:
                print(json.dumps(status, indent=2))
            else:
                print(
                    f"✅ Telemetry consent updated -> Effective: `{status['effective_tier']}` "
                    f"(Stored: `{status['stored_tier']}`, Cohort: `{status['cohort_id']}`)"
                )
            return 0

    if cmd in ("radix-cache", "radix", "prewarm", "kv-cache"):
        from whole_body_compute.local.radix_cache import get_radix_cache_manager

        mgr = get_radix_cache_manager()
        if getattr(args, "status", False):
            stats = mgr.get_cache_stats()
            if stats:
                print("\n" + stats.to_summary() + "\n")
            else:
                print("⚪ No active Radix KV-Cache metadata found. Run `body radix-cache` to pre-warm.")
            return 0
        target_url = getattr(args, "url", None) or "http://127.0.0.1:9379/v1/chat/completions"
        print(f"🩸 Pre-warming circulatory Radix KV-Cache on `{target_url}`...")
        stats = mgr.prewarm_cache(target_url=target_url)
        print("\n" + stats.to_summary() + "\n")
        return 0 if stats.status == "pinned" else 1

    if cmd in ("perfusion", "glymphatic", "ram-hygiene"):
        from whole_body_compute.cli.commands.pro_and_immune import (
            _require_pro_cli_feature,
        )

        _require_pro_cli_feature("cephalic_prewarm")
        from whole_body_compute.local.supervisor import default_supervisor

        prewarm_model = getattr(args, "prewarm", None)
        if prewarm_model:
            ttl = getattr(args, "ttl", "auto") or "auto"
            res = default_supervisor.trigger_cephalic_prewarm(
                model_name=prewarm_model, keep_alive=ttl, background=False
            )
            if getattr(args, "json", False):
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"🧠 [Cephalic Phase Pre-Warm] {res.get('status').upper()} • Model: {res.get('model')} "
                    f"• TTL: {res.get('keep_alive_ttl')} ({res.get('duration_ms', 0)}ms)"
                )
            return 0 if res.get("status") != "blocked" else 1

        show_cold_starts = getattr(args, "cold_starts", False)
        do_evict = getattr(args, "evict", False)
        recycle_tachy = getattr(args, "recycle_tachycardic", False)

        if show_cold_starts and not do_evict and not recycle_tachy:
            cs_report = default_supervisor.get_cold_start_report()
            if getattr(args, "json", False):
                print(json.dumps(cs_report, indent=2))
            else:
                print("\n📊 [Whole Body Compute: Model Cold-Start Telemetry & Full Adaptive Keep-Warm Policy]")
                print("=" * 84)
                print(
                    f"  • Tracked Models: {cs_report.get('total_models', 0)} | "
                    f"Cold Starts: {cs_report.get('total_cold_starts', 0)} | "
                    f"TTL Misses: {cs_report.get('total_ttl_misses', 0)}"
                )
                print(f"  • Total Cold-Start Latency Penalty: {cs_report.get('total_cold_penalty_ms', 0.0):.1f} ms")
                pinned = cs_report.get("pinned_models", [])
                print(f"  • Pinned Models (Warm Lock): {', '.join(pinned) if pinned else 'none'}")
                print("-" * 84)
                policies = cs_report.get("policies", [])
                if not policies:
                    print("  • No model invocations recorded in the current window.")
                for pol in policies:
                    active_tag = "ACTIVE NOW" if pol.get("in_warm_window") else "inactive"
                    pin_tag = "PINNED" if pol.get("should_pin_warm") else "standard"
                    print(
                        f"  • Model: {pol['model_name']} ({pol.get('runtime', 'ollama')}) [{pin_tag}]"
                    )
                    print(
                        f"    - Cold-Start Rate: {pol.get('cold_start_rate', 0.0)*100:.1f}% "
                        f"({pol.get('cold_starts', 0)}/{pol.get('total_invocations', 0)}) | "
                        f"TTL Misses: {pol.get('ttl_misses', 0)}"
                    )
                    print(
                        f"    - Load Latency: Avg Cold {pol.get('avg_cold_load_ms', 0.0):.1f} ms | "
                        f"Max Cold {pol.get('max_cold_load_ms', 0.0):.1f} ms | "
                        f"Avg Warm {pol.get('avg_warm_load_ms', 0.0):.1f} ms"
                    )
                    print(f"    - Total Cold Penalty: {pol.get('total_cold_penalty_ms', 0.0):.1f} ms")
                    warm_hrs = pol.get("active_warm_hours", [])
                    print(
                        f"    - Circadian Warm Hours: {warm_hrs if warm_hrs else 'none'} ({active_tag})"
                    )
                    print(
                        f"    - Recommended TTL: {pol.get('recommended_keep_alive', '5m')} "
                        f"({pol.get('recommended_ttl_sec', 300.0):.0f}s)"
                    )
                    print(f"    - Eviction Protection Score: {pol.get('eviction_protection_score', 0.0):.2f}")
                print("=" * 84 + "\n")
            return 0

        dry_run = getattr(args, "dry_run", False) or (not do_evict and not recycle_tachy)
        res = default_supervisor.run_vascular_perfusion_sweep(
            dry_run=dry_run, recycle_tachycardic=recycle_tachy
        )
        if show_cold_starts:
            res["cold_start_telemetry"] = default_supervisor.get_cold_start_report()

        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            mode_tag = "DRY-RUN AUDIT" if dry_run else "VASOCONSTRICTION EVICTION SWEEP"
            print(f"\n🫀 [Whole Body Compute: Selective Vascular Perfusion & Glymphatic RAM Hygiene ({mode_tag})]")
            print("=" * 84)
            print(
                f"  • Unified RAM Headroom: {res['before_free_ram_gb']:.2f} GB free -> "
                f"{res['after_free_ram_gb']:.2f} GB free (+{res['reclaimed_ram_gb']:.2f} GB reclaimed)"
            )
            print(f"  • Evictable Specialist RAM: {res['estimated_reclaimable_gb']:.2f} GB")
            print(
                f"  • Protected Tier-0 Autonomic Processes: {len(res['protected_autonomic_processes'])} "
                f"({', '.join(p['name'] for p in res['protected_autonomic_processes']) or 'none'})"
            )
            for tachy in res.get("tachycardic_autonomic", []):
                t_tag = "⚠️ Autonomic Tachycardia Flagged" if dry_run else "Recycled Tachycardic Autonomic Process"
                print(f"  • ⚠️  {t_tag}: [{tachy['pid']}] {tachy['name']} - {tachy['cpu_pct']:.1f}% CPU (up {tachy['elapsed']})")
            if res["evicted_processes"]:
                action_word = "Evictable" if dry_run else "Evicted to Darwin Inactive File Cache"
                for p in res["evicted_processes"]:
                    print(f"  • {action_word}: [{p['pid']}] {p['name']} ({p['tier']}) - {p['rss_gb']:.2f} GB RSS (up {p['elapsed']})")
            else:
                print("  • Status: Clean - 0 idle Tier-1/Tier-2 specialist models bloating Unified RAM.")
            for t in res.get("reaped_tests", []):
                tag = "Would Reap Hung Test" if dry_run else "Reaped Hung Test"
                print(f"  • 🛑 {tag}: [{t['pid']}] {t['name']} - {t['cpu_pct']:.1f}% CPU (up {t['elapsed']})")
            for c in res.get("clamped_helpers", []):
                tag = "Would Clamp to E-Cores" if dry_run else "Clamped to Apple Silicon E-Cores (taskpolicy -b)"
                print(f"  • ❄️  {tag}: [{c['pid']}] {c['name']} - {c['cpu_pct']:.1f}% CPU (up {c['elapsed']})")
            print(f"  • Note: {res['darwin_file_cache_note']}")
            if show_cold_starts and "cold_start_telemetry" in res:
                cs = res["cold_start_telemetry"]
                print("-" * 84)
                print(
                    f"  • Cold-Start Telemetry: {cs.get('total_models', 0)} tracked models, "
                    f"{cs.get('total_cold_starts', 0)} cold starts ({cs.get('total_cold_penalty_ms', 0):.1f}ms penalty)"
                )
            print("=" * 84 + "\n")
        return 0

    if cmd == "daemon":
        from whole_body_compute.daemon import manage_launchd_daemon

        action = getattr(args, "action", "status") or "status"
        res = manage_launchd_daemon(
            action=action,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            print("\n" + res.get("message", "") + "\n")
        return 0 if res.get("status") == "ok" else 1

    if cmd in ("logs", "history"):
        from whole_body_compute.cli.commands.pro_and_immune import (
            _require_pro_cli_feature,
        )

        _require_pro_cli_feature("telemetry_dashboard")
        from whole_body_compute.telemetry_server import (
            format_telemetry_history_table,
            get_live_apple_silicon_vitals,
            history_logger,
        )

        limit = getattr(args, "limit", 25)
        transitions_only = getattr(args, "transitions", False)
        if getattr(args, "json", False):
            get_live_apple_silicon_vitals()
            print(json.dumps(history_logger.get_history_report(limit=limit), indent=2))
        else:
            print(format_telemetry_history_table(limit=limit, transitions_only=transitions_only))
        return 0

    if cmd in ("hud", "dashboard"):
        import subprocess
        import threading

        from whole_body_compute.cli.commands.pro_and_immune import (
            _is_community_pro_gated,
            _require_pro_cli_feature,
        )

        if getattr(args, "logs", False):
            _require_pro_cli_feature("telemetry_dashboard")
            from whole_body_compute.telemetry_server import (
                format_telemetry_history_table,
            )

            print(format_telemetry_history_table(limit=getattr(args, "limit", 20)))
            return 0

        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 9383)
        should_open = bool(getattr(args, "open", False))

        from whole_body_compute import telemetry_server as _ts_mod
        from whole_body_compute.pro_loader import (
            ProUpgradeRequiredError,
            is_open_core_stubbed,
        )

        serve_fn = getattr(_ts_mod, "serve_telemetry", None)
        is_stub_fn = (
            serve_fn is None
            or getattr(serve_fn, "__name__", "").startswith("ProFeatureStub")
            or not bool(serve_fn)
        )
        use_community = _is_community_pro_gated("telemetry_dashboard") or (
            is_open_core_stubbed() and is_stub_fn
        )

        if not use_community and not is_stub_fn:
            opened_evt = threading.Event()
            open_timer: threading.Timer | None = None
            if should_open:
                def _open_pro() -> None:
                    if not opened_evt.is_set():
                        opened_evt.set()
                        subprocess.Popen(["open", f"http://{host}:{port}"])

                open_timer = threading.Timer(0.25, _open_pro)
                open_timer.daemon = True
                open_timer.start()
            try:
                assert serve_fn is not None
                serve_fn(host=host, port=port)
                if should_open and open_timer is not None:
                    open_timer.cancel()
                    if not opened_evt.is_set():
                        opened_evt.set()
                        subprocess.Popen(["open", f"http://{host}:{port}"])
                return 0
            except ProUpgradeRequiredError:
                opened_evt.set()
                if open_timer is not None:
                    open_timer.cancel()

        from whole_body_compute.telemetry_community import serve_community_telemetry

        print(
            f"Community Preview (read-only Today) — http://{host}:{port} "
            "(upgrade to Pro for full 10-Organ telemetry)"
        )
        if should_open:
            subprocess.Popen(["open", f"http://{host}:{port}"])
        serve_community_telemetry(host=host, port=port)
        return 0

    if cmd in ("coach", "progress"):
        from whole_body_compute.coach import build_coach_report, format_coach_report

        rep = build_coach_report(
            mode=str(getattr(args, "mode", "auto") or "auto"),
            window_days=int(getattr(args, "days", 30) or 30),
            shield_window=str(getattr(args, "window", "all") or "all"),
            gaps_hours=float(getattr(args, "hours", 5.0) or 5.0),
            include_benchmarks=bool(getattr(args, "include_benchmarks", False)),
        )
        if getattr(args, "json", False):
            print(json.dumps(rep, indent=2))
        else:
            print("\n" + format_coach_report(rep) + "\n")
        return 0

    if cmd == "immune-hook":
        from whole_body_compute.organs.immune import (
            run_ide_post_tool_hook,
            run_ide_pre_tool_hook,
        )

        phase = getattr(args, "phase", "pre")
        try:
            raw_in = sys.stdin.read().strip()
            payload = json.loads(raw_in) if raw_in else {}
        except (ValueError, OSError):
            payload = {}

        if phase == "post":
            out = run_ide_post_tool_hook(payload)
        else:
            out = run_ide_pre_tool_hook(payload)
        print(json.dumps(out))
        return 0
    return None
