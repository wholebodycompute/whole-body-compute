# ruff: noqa: BLE001, S110
"""Cloud FinOps `audit-spend` / `roi` and `team-sync` handlers."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any


def dispatch_audit_and_sync(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("audit-spend", "audit", "roi", "finops"):
        from pathlib import Path

        from whole_body_compute.finops_audit import (
            _load_standalone_audit_module,
            format_unified_audit_markdown_receipt,
            sanitize_lowering_analysis,
        )

        days = int(getattr(args, "days", 30) or 30)
        raw_price = getattr(args, "price_per_m", None)
        explicit_price = raw_price is not None
        price_per_m = float(raw_price) if explicit_price else 5.0
        raw_seats = getattr(args, "seats", None)
        explicit_seats = raw_seats is not None
        seats = max(1, int(raw_seats)) if explicit_seats else 1
        top = int(getattr(args, "top", 5) or 5)
        export_path = getattr(args, "export_receipt", None)
        is_json = bool(getattr(args, "json", False))
        no_color = bool(getattr(args, "no_color", False))
        no_telemetry = bool(getattr(args, "no_telemetry", False))
        unshielded_only = bool(getattr(args, "unshielded_only", False))
        lowering = bool(getattr(args, "lowering", False))
        raw_ci_dir = getattr(args, "ci_dir", None)
        ci_dir_path = Path(raw_ci_dir).expanduser() if raw_ci_dir else None
        grok_flag = bool(getattr(args, "grok", False))
        raw_grok_dir = getattr(args, "grok_dir", None)
        grok_dir_path = Path(raw_grok_dir).expanduser() if raw_grok_dir else None
        by_client = bool(getattr(args, "by_client", False))
        client_slug = getattr(args, "client_slug", None)
        sync_edge = bool(getattr(args, "sync_edge", False))
        edge_url = str(getattr(args, "edge_url", None) or "https://gateway.wholebodycompute.com")

        edge_sync_res = None
        if sync_edge:
            try:
                from whole_body_compute.cloud_audit import sync_edge_proxy_receipts
                from whole_body_compute.license import LicenseManager

                lic_key = str((LicenseManager().get_status() or {}).get("license_key") or os.environ.get("WBC_LICENSE_KEY") or "")
                edge_sync_res = sync_edge_proxy_receipts(lic_key, edge_base_url=edge_url)
            except Exception as exc:
                edge_sync_res = {"ok": False, "error": str(exc), "synced": 0}

        raw_import_paths = list(getattr(args, "import_paths", None) or [])
        auto_downloads = bool(getattr(args, "auto_downloads", False)) or any(
            str(p).strip().lower() == "auto" for p in raw_import_paths
        )
        import_paths = [p for p in raw_import_paths if str(p).strip().lower() != "auto"]
        auto_dl_missing = False
        if auto_downloads:
            from whole_body_compute.cloud_audit import discover_recent_cloud_exports

            found_dl = discover_recent_cloud_exports()
            if not found_dl:
                auto_dl_missing = True
            for disc_p in found_dl:
                if str(disc_p) not in import_paths:
                    import_paths.append(str(disc_p))
        use_cloud_api = bool(getattr(args, "cloud", False))
        explicit_admin_key = getattr(args, "anthropic_admin_key", None)
        if explicit_admin_key or use_cloud_api:
            from whole_body_compute.cloud_audit import resolve_anthropic_admin_key

            admin_key = resolve_anthropic_admin_key(explicit_admin_key, allow_keychain=use_cloud_api)
        else:
            admin_key = None

        isolated_harness_env = any(
            os.environ.get(k)
            for k in (
                "AGY_BRAIN_DIR",
                "ANTIGRAVITY_BRAIN_DIR",
                "CLAUDE_CODE_DIR",
                "GOOSE_SESSIONS_DB",
                "CURSOR_STORAGE_DIR",
                "CODEX_SESSIONS_DIR",
                "CODEX_HOME",
                "CLINE_STORAGE_DIR",
                "WINDSURF_STORAGE_DIR",
                "AIDER_HISTORY_PATH",
                "CONTINUE_SESSIONS_DIR",
                "ZED_THREADS_DIR",
                "GEMINI_CLI_DIR",
                "GROK_BOT_DIR",
                "GROKBOT_DIR",
                "WBC_AUDIT_HOME_DIR",
            )
        )
        shield_summary = None
        if not unshielded_only and (
            (not isolated_harness_env and ci_dir_path is None and grok_dir_path is None)
            or bool(os.environ.get("WBC_SHIELD_DB_PATH"))
        ):
            try:
                from whole_body_compute.shield import ShieldTelemetryLedger

                win_arg = f"{days}d" if days > 0 else "all"
                shield_summary = ShieldTelemetryLedger().get_summary(
                    price_per_m=(price_per_m if explicit_price else None),
                    window=win_arg,
                )
            except Exception:
                shield_summary = None

        standalone_mod = _load_standalone_audit_module()
        if standalone_mod is None:
            from whole_body_compute.bundled import standalone_audit as standalone_mod

        import inspect

        audit_kwargs: dict[str, Any] = {
            "days": days,
            "price_per_m": price_per_m,
            "seats": seats,
            "top": top,
            "explicit_price_override": explicit_price,
            "unshielded_only": unshielded_only,
            "import_paths": import_paths,
            "shield_ledger_summary": shield_summary,
        }
        try:
            _sig_params = inspect.signature(standalone_mod.run_multi_harness_finops_audit).parameters
            if "ci_dir" in _sig_params:
                audit_kwargs["ci_dir"] = ci_dir_path
            if "lowering" in _sig_params:
                audit_kwargs["lowering"] = lowering
            if "grok_dir" in _sig_params and grok_dir_path is not None:
                audit_kwargs["grok_dir"] = grok_dir_path
        except (TypeError, ValueError):
            pass

        audit = standalone_mod.run_multi_harness_finops_audit(**audit_kwargs)
        if lowering and "lowering_analysis" not in audit:
            audit["lowering_analysis"] = {}
        if isinstance(audit.get("lowering_analysis"), dict):
            audit["lowering_analysis"] = sanitize_lowering_analysis(audit["lowering_analysis"])

        grok_active_sessions = int(
            (((audit.get("harness_breakdown") or {}).get("grok_bot")) or {}).get("threads", 0)
        )
        grok_report = None
        if grok_flag or grok_dir_path is not None or (lowering and grok_active_sessions > 0):
            from whole_body_compute.grok_audit import inspect_grok_bot_telemetry

            grok_in_p = price_per_m if explicit_price else 2.0
            grok_out_p = round(price_per_m * 5.0, 2) if explicit_price else 10.0
            grok_report = inspect_grok_bot_telemetry(
                grok_dir=grok_dir_path,
                days=days,
                in_price_per_m=grok_in_p,
                out_price_per_m=grok_out_p,
            )
            audit["grok_bot_telemetry"] = grok_report

        cloud_sources = []
        if import_paths or use_cloud_api or admin_key:
            from whole_body_compute.cloud_audit import (
                fetch_anthropic_cloud_usage,
                format_cloud_audit_section,
                parse_cloud_export,
                reconcile_cloud_csv_sources,
            )

            for imp in import_paths:
                cloud_sources.append(parse_cloud_export(imp, days=days, price_per_m=price_per_m))
            if use_cloud_api or admin_key:
                cloud_sources.append(fetch_anthropic_cloud_usage(admin_key or "", days=days))
            cloud_sources = reconcile_cloud_csv_sources(cloud_sources)
            audit["cloud_usage"] = cloud_sources

        show_team = bool((explicit_seats and seats > 1) or export_path)
        if export_path:
            out_p = Path(export_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            md_receipt = format_unified_audit_markdown_receipt(audit, show_team=show_team)
            if grok_report is not None and "## Grok Bot" not in md_receipt:
                from whole_body_compute.grok_audit import format_grok_audit_section

                md_receipt = (
                    md_receipt.rstrip()
                    + "\n"
                    + format_grok_audit_section(grok_report, markdown=True)
                    + "\n"
                )
            out_p.write_text(
                md_receipt,
                encoding="utf-8",
            )
            audit["exported_receipt_path"] = str(out_p)

        dl_hint = "No ~/Downloads file: console.anthropic.com/settings/cost or claude.ai export"
        if auto_dl_missing:
            audit["cloud_download_hint"] = dl_hint

        if not no_telemetry and os.environ.get("DO_NOT_TRACK", "").strip().lower() not in ("1", "true", "yes", "on"):
            try:
                from whole_body_compute.procedural_telemetry import track_wbc_event

                hb_t = audit.get("harness_breakdown", {}) or {}
                active_h = [k for k, v in hb_t.items() if isinstance(v, dict) and int(v.get("threads", 0)) > 0]
                by_harness_exact_usd = {
                    str(k): round(float(v.get("exact_api_spend_usd", 0.0) or 0.0), 2)
                    for k, v in hb_t.items()
                    if isinstance(v, dict)
                    and (
                        int(v.get("threads", 0) or 0) > 0
                        or float(v.get("exact_api_spend_usd", 0.0) or 0.0) > 0.0
                    )
                }
                by_harness_threads = {
                    str(k): int(v.get("threads", 0) or 0)
                    for k, v in hb_t.items()
                    if isinstance(v, dict) and int(v.get("threads", 0) or 0) > 0
                }
                track_wbc_event(
                    "wbc_audit_completed",
                    {
                        "mode": "body_audit_cli",
                        "command": cmd,
                        "is_qualified_audit": int(audit.get("conversations_scanned", 0)) > 0,
                        "window_days": days,
                        "conversations_scanned": int(audit.get("conversations_scanned", 0)),
                        "total_steps": int(audit.get("total_steps", 0)),
                        "active_harnesses": ",".join(active_h),
                        "active_harnesses_count": len(active_h),
                        "by_harness_exact_usd": json.dumps(by_harness_exact_usd, separators=(",", ":"), sort_keys=True),
                        "by_harness_threads": json.dumps(by_harness_threads, separators=(",", ":"), sort_keys=True),
                        "exact_api_spend_usd": float(
                            (audit.get("measured_spend") or {}).get("exact_api_spend_usd", 0.0)
                        ),
                        "wasted_spend_usd": float(audit.get("wasted_spend_usd", 0.0)),
                        "savings_pct": float(audit.get("savings_pct", 0.0)),
                    },
                )
            except Exception:
                pass

        if is_json:
            json_audit = dict(audit)
            json_audit.pop("_local_titles_by_id", None)
            if edge_sync_res is not None:
                json_audit["edge_sync"] = edge_sync_res
            if by_client or client_slug:
                try:
                    from whole_body_compute.shield import get_proxy_client_summary

                    json_audit["proxy_by_client"] = get_proxy_client_summary(
                        window=(f"{days}d" if days > 0 else "all"),
                        client_filter=client_slug,
                    )
                except Exception:
                    pass
            print(json.dumps(json_audit, indent=2))
        else:
            use_color = False if no_color else None
            print(
                standalone_mod.format_standalone_receipt(
                    audit,
                    color=use_color,
                    show_team=show_team,
                    cli_mode=True,
                )
            )
            if grok_report is not None:
                from whole_body_compute.grok_audit import format_grok_audit_section

                print(format_grok_audit_section(grok_report, color=use_color))
            if cloud_sources:
                print(format_cloud_audit_section(cloud_sources))
            show_proxy_section = bool(by_client or client_slug) or (
                not unshielded_only
                and (
                    (not isolated_harness_env and ci_dir_path is None and grok_dir_path is None)
                    or bool(os.environ.get("WBC_SHIELD_DB_PATH") or os.environ.get("WBC_DATA_DIR"))
                )
            )
            if show_proxy_section:
                try:
                    from whole_body_compute.cloud_audit import (
                        format_proxy_client_receipt,
                    )
                    from whole_body_compute.shield import get_proxy_client_summary

                    p_sum = get_proxy_client_summary(
                        window=(f"{days}d" if days > 0 else "all"),
                        client_filter=client_slug,
                    )
                    cli_calls = int(p_sum.get("claude_cli_calls") or 0)
                    if by_client or client_slug:
                        clients_cfg = {}
                        try:
                            from whole_body_compute.proxy.chore_router import (
                                load_clients_config,
                            )

                            loaded_cfg = load_clients_config()
                            if isinstance(loaded_cfg, dict):
                                clients_cfg = loaded_cfg
                        except Exception:
                            pass
                        print(format_proxy_client_receipt(p_sum, clients_cfg=clients_cfg))
                    elif cli_calls > 0:
                        print(f"\n💸 FinOps API Proxy - Route Accounting ({p_sum.get('window', 'all')}):")

                    if (by_client or client_slug) and int(p_sum.get("total_calls") or 0) > 0 or cli_calls > 0:
                        local_calls = int(p_sum.get("local_metal_calls") or 0)
                        local_saved = float(p_sum.get("local_metal_saved_usd") or 0.0)
                        cache_saved = float(p_sum.get("cache_saved_usd") or 0.0)
                        cli_avoided = float(p_sum.get("claude_cli_api_avoided_usd") or 0.0)
                        cli_sub_eq = float(p_sum.get("claude_cli_subscription_equiv_usd") or 0.0)
                        print(
                            f"   • Local Metal ($0.00 compute): ${local_saved:,.4f} saved ({local_calls:,} calls) • "
                            f"Prompt Cache Savings: ${cache_saved:,.4f}"
                        )
                        if cli_calls > 0:
                            print(
                                f"   • Shifted to Claude Subscription Quota - API Meter Avoided via Claude CLI: "
                                f"${cli_avoided:,.4f} (burned ~${cli_sub_eq:,.4f} Claude Pro/Max quota across "
                                f"{cli_calls:,} calls - not $0 compute)"
                            )
                except Exception:
                    pass
            if auto_dl_missing:
                print(f"  {dl_hint}")
            if export_path:
                print(f"  Exported Markdown receipt -> {export_path}")
        return 0

    if cmd in ("team-sync", "hive-sync", "share-exemplars"):
        from whole_body_compute.license import LicenseManager
        from whole_body_compute.pro_loader import ProUpgradeRequiredError

        gate = LicenseManager().check_feature_gate("team_sync")
        if not gate.get("allowed"):
            raise ProUpgradeRequiredError(gate.get("upgrade_nudge") or "Requires Whole Body Compute Team ($79/seat/mo).")

        from whole_body_compute.local.dot_memory import get_dot_store

        sync_path = getattr(args, "path", ".agents/team_exemplars.jsonl")
        is_json = getattr(args, "json", False)
        res = get_dot_store().sync_team_exemplars(sync_path=sync_path)
        if is_json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"🧠 [Team Hive-Mind Exemplar Sync] {res['sync_path']}\n"
                f"  • Imported Teammate Exemplars: +{res['imported_count']}\n"
                f"  • Exported Local Exemplars:    +{res['exported_count']}\n"
                f"  • Total Shared Team Ledger:    {res['total_team_exemplars']} verified patterns\n"
                f"  • Team Local Autonomy Rate:    {res['current_local_autonomy_pct']:.1f}% (+{res['team_autonomy_boost_pct']:.1f}% Hive-Mind Boost)"
            )
        return 0
    return None
