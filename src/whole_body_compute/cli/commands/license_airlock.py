# ruff: noqa: BLE001, S110
"""License management and Sovereign Airlock sandbox handlers."""

from __future__ import annotations

import argparse
import json
import os
import sys


def dispatch_license_and_airlock(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("license", "tier", "pricing", "upgrade", "plan", "activate"):
        from whole_body_compute.license import (
            POLAR_CHECKOUT_URLS,
            LicenseManager,
            build_checkout_url,
            format_license_and_pricing_card,
            format_license_status_summary,
            normalize_license_key,
        )

        mgr = LicenseManager()
        set_t = getattr(args, "set_tier", None)
        raw_act_flag = getattr(args, "activate_key", None)
        raw_pos = getattr(args, "license_key_pos", None)
        raw_extra = getattr(args, "license_key_extra", None)
        polar_org = getattr(args, "polar_org_id", None)
        deact = getattr(args, "deactivate", False)
        offline = getattr(args, "offline", False)
        wheel_path = getattr(args, "wheel_path", None)
        wheel_url = getattr(args, "wheel_url", None)
        no_install_wheel = getattr(args, "no_install_wheel", False)
        reinstall_wheel = getattr(args, "reinstall_wheel", False)
        chk_f = getattr(args, "check_feature", None)
        open_checkout = getattr(args, "open_checkout", None)
        no_browser = bool(getattr(args, "no_browser", False))
        daily_int = getattr(args, "daily_interceptions", 0)
        daily_off = getattr(args, "daily_silicon_offloads", 0)
        daily_ac = getattr(args, "daily_anti_cheat_blocks", 0)
        verbose = bool(getattr(args, "verbose", False))
        is_json = getattr(args, "json", False)

        explicit_activate_subcmd = bool(
            isinstance(raw_pos, str) and raw_pos.strip().lower() == "activate"
        )
        if raw_act_flag is not None:
            act_key = normalize_license_key(raw_act_flag)
        elif explicit_activate_subcmd:
            act_key = normalize_license_key(raw_extra)
        elif raw_pos is not None:
            act_key = normalize_license_key(raw_pos)
        else:
            act_key = ""

        missing_activate_key = bool(
            not act_key
            and (
                explicit_activate_subcmd
                or (
                    cmd == "activate"
                    and not any((reinstall_wheel, wheel_path, deact, set_t, chk_f, open_checkout))
                )
            )
        )

        try:
            if missing_activate_key:
                raise ValueError(
                    "Missing license key. Usage: `body activate <KEY>` or `body license activate <KEY>`."
                )
            if act_key:
                status = mgr.activate_polar_key(
                    act_key,
                    organization_id=polar_org,
                    offline=offline,
                    wheel_path=wheel_path,
                    wheel_url=wheel_url,
                    install_wheel=False if no_install_wheel else None,
                )
            elif reinstall_wheel:
                status = mgr.reinstall_pro_wheel(wheel_path=wheel_path, wheel_url=wheel_url)
            elif wheel_path:
                from whole_body_compute.pro_loader import install_pro_wheel

                install_res = install_pro_wheel(wheel_path)
                status = mgr.get_status()
                status["pro_plugin_install"] = install_res
            elif deact:
                status = mgr.deactivate_license()
            elif set_t:
                status = mgr.set_tier(set_t)
            else:
                status = mgr.get_status()
        except (ValueError, RuntimeError, OSError) as err:
            if is_json:
                print(json.dumps({"error": str(err)}, indent=2))
            else:
                print(f"Error: {err}")
            return 1

        if open_checkout:
            cohort_id = None
            try:
                from whole_body_compute.procedural_telemetry import (
                    TelemetryConsentManager,
                    track_wbc_event,
                )

                cohort_id = TelemetryConsentManager().get_cohort_id()
            except Exception:
                track_wbc_event = None  # type: ignore[assignment]

            checkout_url = build_checkout_url(open_checkout, surface=f"cli_{cmd}", cohort_id=cohort_id)
            polar_direct_url = build_checkout_url(
                open_checkout, surface=f"cli_{cmd}", cohort_id=cohort_id, direct_polar=True
            )
            opened_browser = False
            if (
                not no_browser
                and "PYTEST_CURRENT_TEST" not in os.environ
                and os.environ.get("CI", "").lower() not in ("1", "true", "yes")
            ):
                try:
                    import webbrowser

                    opened_browser = bool(webbrowser.open(checkout_url))
                except Exception:
                    opened_browser = False

            if track_wbc_event is not None:
                try:
                    track_wbc_event(
                        "wbc_checkout_clicked",
                        {
                            "tier": open_checkout,
                            "surface": f"cli_{cmd}",
                            "current_tier": str(status.get("tier") or "community"),
                            "opened_browser": opened_browser,
                        },
                    )
                except Exception:
                    pass

            status["checkout_opened"] = {
                "tier": open_checkout,
                "checkout_url": checkout_url,
                "polar_url": polar_direct_url,
                "opened_browser": opened_browser,
            }
        elif not any((act_key, reinstall_wheel, wheel_path, deact, set_t, chk_f)):
            try:
                from whole_body_compute.procedural_telemetry import track_wbc_event

                track_wbc_event(
                    "wbc_pricing_viewed",
                    {
                        "surface": f"cli_{cmd}",
                        "current_tier": str(status.get("tier") or "community"),
                    },
                )
            except Exception:
                pass

        if chk_f:
            gate = mgr.check_feature_gate(
                chk_f,
                daily_interceptions=daily_int,
                daily_silicon_offloads=daily_off,
                daily_anti_cheat_blocks=daily_ac,
            )
            status["feature_gate"] = gate

        if is_json:
            print(json.dumps(status, indent=2))
        else:
            if verbose or cmd in ("pricing", "upgrade", "plan"):
                print(format_license_and_pricing_card(status))
            else:
                print(format_license_status_summary(status))
            if cmd == "upgrade" and not any((act_key, reinstall_wheel, wheel_path, deact, set_t, open_checkout)):
                cur_tier = str(status.get("tier") or "community").strip().lower()
                if cur_tier not in ("", "community", "free"):
                    print(
                        f"  💡 Looking to update the CLI to the latest version? Run `body update` "
                        f"(your {cur_tier.title()} license is already active).\n"
                    )
                else:
                    print(
                        "  💡 Tip: `body upgrade` manages your plan tier; "
                        "to update the CLI to the latest release, run `body update`.\n"
                    )
            if open_checkout and status.get("checkout_opened"):
                co = status["checkout_opened"]
                state_tag = "Opened in browser" if co["opened_browser"] else "Checkout link ready"
                print(
                    f"  🛒 [{state_tag}] Whole Body Compute {open_checkout.title()} Checkout:\n"
                    f"     -> {co['checkout_url']}\n"
                    f"     -> Direct Polar: {POLAR_CHECKOUT_URLS.get(open_checkout, co['polar_url'])}\n"
                    f"     -> After purchase, run: `body license --activate <POLAR_KEY>`\n"
                )
            if chk_f and status.get("feature_gate", {}).get("upgrade_nudge"):
                print(f"  {status['feature_gate']['upgrade_nudge']}\n")
        return 0

    if cmd == "airlock":
        from pathlib import Path

        from whole_body_compute.local.benchmark import (
            _extract_selective_bundle_text,
            format_airlock_3arm_benchmark_table,
            run_airlock_3arm_benchmark,
        )
        from whole_body_compute.local.symbols import LocalSymbolIndex
        from whole_body_compute.organs.immune import (
            _render_pyi_skeleton_fallback,
            classify_airlock_permeability,
        )

        action = getattr(args, "action", "benchmark") or "benchmark"
        target = getattr(args, "target", None)
        query = getattr(args, "query", "") or ""
        symbol = getattr(args, "symbol", "") or ""
        is_json = getattr(args, "json", False)

        if action == "skeleton":
            if not target:
                print("Error: target file path is required for `body airlock skeleton <target>`.", file=sys.stderr)
                return 1
            idx = LocalSymbolIndex()
            if hasattr(idx, "render_skeleton"):
                res = idx.render_skeleton(target)
            else:
                res = _render_pyi_skeleton_fallback(Path(target))
            if is_json:
                print(json.dumps({"action": "skeleton", "target": target, "skeleton": res}, indent=2))
            else:
                print(res if isinstance(res, str) else json.dumps(res, indent=2))
            return 0

        if action == "zoom":
            if not target or not symbol:
                print("Error: target and --symbol are required for `body airlock zoom <target> --symbol <sym>`.", file=sys.stderr)
                return 1
            idx = LocalSymbolIndex()
            if hasattr(idx, "zoom_symbol"):
                res = idx.zoom_symbol(target, symbol)
            else:
                import ast

                fpath = Path(target)
                raw = fpath.read_text(encoding="utf-8", errors="replace")
                lines = raw.splitlines()
                tree = ast.parse(raw, filename=str(fpath))
                matched_slice = f"Symbol '{symbol}' not found in {target}."
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
                        s_ln = max(1, node.lineno)
                        e_ln = min(len(lines), getattr(node, "end_lineno", s_ln + 50))
                        numbered = [f"{s_ln + i:4d}: {ln}" for i, ln in enumerate(lines[s_ln - 1 : e_ln])]
                        matched_slice = f"# Zoom Symbol `{symbol}` in {fpath.name} (L{s_ln}-L{e_ln})\n" + "\n".join(numbered)
                        break
                res = matched_slice
            if is_json:
                print(json.dumps({"action": "zoom", "target": target, "symbol": symbol, "result": res}, indent=2))
            else:
                print(res if isinstance(res, str) else json.dumps(res, indent=2))
            return 0

        if action == "bundle":
            if not target:
                print("Error: target is required for `body airlock bundle <target> -q '<query>'`.", file=sys.stderr)
                return 1
            idx = LocalSymbolIndex()
            if hasattr(idx, "build_selective_bundle"):
                res = idx.build_selective_bundle(target, query)
            else:
                res = _extract_selective_bundle_text(Path(target), query, [])
            if is_json or isinstance(res, dict):
                print(json.dumps(res if isinstance(res, dict) else {"action": "bundle", "target": target, "query": query, "bundle": res}, indent=2))
            else:
                print(res)
            return 0

        if action == "classify":
            q_str = query or (target or "")
            res = classify_airlock_permeability(
                task_query=q_str,
                file_count_est=getattr(args, "files", 1),
                retry_strikes=getattr(args, "strikes", 0),
            )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"🛡️  BBB Airlock Permeability Mode: {res['mode']}")
                print(f"  • Reason:              {res['reason']}")
                print(f"  • Allow Raw Read:      {res['allow_raw_read']}")
                print(f"  • Recommended Command: {res['recommended_command']}")
            return 0

        if action == "benchmark":
            report = run_airlock_3arm_benchmark()
            if is_json:
                print(json.dumps(report, indent=2))
            else:
                print(format_airlock_3arm_benchmark_table(report))
            return 0

        if action == "learn":
            if not target or not query:
                print(
                    'Error: target and -q "<lesson>" are required for `body airlock learn <target> [--symbol <sym>] -q "<lesson>"`.',
                    file=sys.stderr,
                )
                return 1
            from whole_body_compute.local.dot_memory import get_dot_store

            mastery = get_dot_store().record_airlock_outcome(
                target_file=target,
                outcome="escalated_to_cloud",
                symbol_name=symbol,
                lesson=query,
            )
            payload = {
                "action": "learn",
                "target": target,
                "symbol": symbol,
                "lesson": query,
                "mastery": mastery,
            }
            if is_json:
                print(json.dumps(payload, indent=2))
            else:
                sym_tag = f"::{symbol}" if symbol else ""
                print(f"🧠 Recorded Airlock Lesson for `{target}{sym_tag}`: {query}")
                print(
                    f"  • Mastery Score:     {mastery['mastery_score'] * 100:.1f}% "
                    f"({mastery['local_passes']}/{mastery['total_runs']} local passes, {mastery['escalations']} escalations)"
                )
                print(f"  • Recommended Valve: {mastery['recommended_valve']}")
            return 0

        if action == "mastery":
            from whole_body_compute.local.dot_memory import get_dot_store

            store = get_dot_store()
            if target:
                m_res = store.get_file_mastery(target)
                if is_json:
                    print(json.dumps(m_res, indent=2))
                else:
                    print(f"📊 Airlock File Mastery: {m_res['target_file']}")
                    print(f"  • Total Runs:        {m_res['total_runs']}")
                    print(f"  • Local Passes:      {m_res['local_passes']}")
                    print(f"  • Escalations:       {m_res['escalations']}")
                    print(f"  • Mastery Score:     {m_res['mastery_score'] * 100:.1f}%")
                    print(f"  • Recommended Valve: {m_res['recommended_valve']}")
            else:
                all_m = store.get_all_file_mastery()
                if is_json:
                    print(json.dumps({"files": all_m}, indent=2))
                else:
                    print(f"📊 Airlock File Mastery Ledger ({len(all_m)} tracked files)")
                    for m_res in all_m:
                        print(
                            f"  • {m_res['target_file']:<28} | "
                            f"score={m_res['mastery_score'] * 100:5.1f}% "
                            f"({m_res['local_passes']}/{m_res['total_runs']} local, {m_res['escalations']} esc) "
                            f"-> {m_res['recommended_valve']}"
                        )
            return 0
    return None
