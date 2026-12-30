# ruff: noqa: BLE001, S110
"""Foveal Eyes, Hands, single-organ inspection, FinOps Proxy, and Claude Desktop MCP handlers."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from whole_body_compute.cli.commands.memory_stats import _print_hippocampus_scorecard
from whole_body_compute.cli.commands.pro_and_immune import _require_pro_cli_feature


def _resolve_cg_window_id(pid: int, window_title: str = "") -> int | None:
    """Resolve the best matching macOS CGWindowID for a target process PID."""
    if pid <= 0:
        return None
    try:
        import Quartz

        options = (
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements
        )
        windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []
    except Exception:
        return None

    title_q = window_title.strip().lower()
    candidates: list[tuple[int, float, int]] = []
    for win in windows:
        try:
            if int(win.get("kCGWindowOwnerPID") or 0) != pid:
                continue
            if int(win.get("kCGWindowLayer") or 0) != 0:
                continue
            wid = int(win.get("kCGWindowNumber") or 0)
            if wid <= 0:
                continue
            bounds = win.get("kCGWindowBounds") or {}
            w = float(bounds.get("Width") or 0.0)
            h = float(bounds.get("Height") or 0.0)
            if w < 10.0 or h < 10.0:
                continue
            name = str(win.get("kCGWindowName") or "").strip().lower()
            title_match = 1 if (title_q and name and (title_q in name or name in title_q)) else 0
            candidates.append((title_match, w * h, wid))
        except (TypeError, ValueError):
            continue

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def _capture_window_screenshot(
    out_spec: str,
    *,
    pid: int = 0,
    app_name: str = "",
    window_title: str = "",
    window_bbox: tuple[float, float, float, float] | list[float] | None = None,
    security_blocked: bool = False,
) -> dict[str, Any]:
    """Capture a PNG screenshot of the targeted macOS window via `screencapture`."""
    if security_blocked:
        return {"status": "blocked", "error": "Screenshot refused: target window is protected by WBC Blindfold."}

    if not out_spec or out_spec == "auto":
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (app_name or "window").strip().lower()).strip("_") or "window"
        out_path = Path.home() / ".whole_body_compute" / "screenshots" / f"eyes_{slug}_{int(time.time() * 1000)}.png"
    else:
        out_path = Path(out_spec).expanduser()

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"status": "error", "error": f"Failed to create screenshot directory: {exc}"}

    wid = _resolve_cg_window_id(pid, window_title=window_title)
    cmd = ["screencapture", "-x", "-o"]
    method = ""
    if wid is not None:
        cmd.extend(["-l", str(wid), str(out_path)])
        method = "window_id"
    elif isinstance(window_bbox, (tuple, list)) and len(window_bbox) == 4:
        x, y, w, h = (float(window_bbox[0]), float(window_bbox[1]), float(window_bbox[2]), float(window_bbox[3]))
        if w >= 10.0 and h >= 10.0:
            cmd.extend(["-R", f"{round(x)},{round(y)},{round(w)},{round(h)}", str(out_path)])
            method = "region"

    if not method:
        return {
            "status": "error",
            "error": "Could not resolve target window ID or bounding box for screenshot.",
        }

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0, check=False)
    except Exception as exc:
        return {"status": "error", "method": method, "error": f"screencapture failed: {exc}"}

    if proc.returncode != 0 or not out_path.is_file():
        stderr = (proc.stderr or "").strip() or f"screencapture exited with {proc.returncode}"
        return {"status": "error", "method": method, "window_id": wid, "error": stderr}

    return {
        "status": "ok",
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "window_id": wid,
        "method": method,
    }


def dispatch_eyes_organs_proxy(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("eyes", "hands"):
        if getattr(args, "install_app", False):
            from whole_body_compute.daemon import (
                install_wbc_eyes_app,
                manage_launchd_daemon,
            )

            as_json = bool(getattr(args, "json", False))
            install_res = install_wbc_eyes_app(
                url=getattr(args, "app_url", None),
                expected_sha256=getattr(args, "app_sha256", None),
                system=bool(getattr(args, "system", False)),
                from_source=bool(getattr(args, "from_source", False)),
            )
            if install_res.get("status") == "ok" and os.environ.get("WBC_SKIP_DAEMON_WIRE") != "1":
                daemon_res = manage_launchd_daemon(action="install")
                install_res["daemon_install"] = daemon_res
            if as_json:
                print(json.dumps(install_res, indent=2))
            else:
                print(install_res.get("message", ""))
            return 0 if install_res.get("status") == "ok" else 1

        if getattr(args, "daemon", False):
            from whole_body_compute.integrations.foveal_vision import run_foveal_daemon

            enable_ambient = None if not getattr(args, "no_ambient", False) else False
            run_foveal_daemon(enable_ambient_discovery=enable_ambient)
            return 0

        raw_click = getattr(args, "click", None)
        raw_click_xy = getattr(args, "click_xy", None)
        # Auto-heal `body hands --click "1151,884"` -> click_xy="1151,884"
        if raw_click and not raw_click_xy and "," in raw_click:
            parts = [p.strip() for p in raw_click.split(",")]
            if len(parts) == 2:
                try:
                    float(parts[0])
                    float(parts[1])
                    raw_click_xy = f"{parts[0]},{parts[1]}"
                    raw_click = None
                except ValueError:
                    pass

        if getattr(args, "paste_stdin", False) and getattr(args, "paste_text", None) is None:
            args.paste_text = sys.stdin.read()

        raw_scroll_modal = getattr(args, "scroll_modal", None)
        eff_scroll_modal = bool(raw_scroll_modal)
        eff_scroll = getattr(args, "scroll", None) or (str(raw_scroll_modal) if raw_scroll_modal else None)

        has_target = bool(
            getattr(args, "app", None)
            or getattr(args, "pid", None)
            or getattr(args, "title", None)
            or getattr(args, "filter", None)
            or getattr(args, "max_elements", None)
            or raw_click
            or getattr(args, "click_label", None)
            or raw_click_xy
            or getattr(args, "hover", None)
            or getattr(args, "right_click", None)
            or getattr(args, "double_click", None)
            or getattr(args, "attach", None)
            or getattr(args, "chain", None)
            or getattr(args, "floating", False)
            or getattr(args, "status_bar", False)
            or getattr(args, "type_text", None)
            or getattr(args, "type_into", None)
            or getattr(args, "paste_text", None)
            or eff_scroll
            or eff_scroll_modal
            or getattr(args, "hotkey", None)
            or getattr(args, "menu", None)
            or getattr(args, "submit", False)
            or getattr(args, "read_last", False)
            or getattr(args, "wait_reply", None) is not None
            or bool(getattr(args, "highlight", None))
            or bool(getattr(args, "screenshot", None))
        )
        if has_target:
            from whole_body_compute.integrations.foveal_vision import (
                FovealVisionEngine,
                FovealWindowSnapshot,
                send_foveal_socket_request,
            )

            organ_num = "04" if cmd == "hands" else "03"
            organ_name = "The Hands" if cmd == "hands" else "The Eyes"
            organ_sub = "Goose, Tactile & Foveal Actuation" if cmd == "hands" else "Foveal DOM, Tactile & Vagus"

            raw_type_into = getattr(args, "type_into", None)
            type_into_tuple = (
                (str(raw_type_into[0]), str(raw_type_into[1]))
                if isinstance(raw_type_into, (list, tuple)) and len(raw_type_into) == 2
                else None
            )

            req_payload = {
                "pid": getattr(args, "pid", None),
                "app_name": getattr(args, "app", None),
                "window_title_query": getattr(args, "title", None),
                "max_elements": getattr(args, "max_elements", None),
                "filter_query": getattr(args, "filter", None),
                "click": raw_click,
                "click_label": getattr(args, "click_label", None),
                "role": getattr(args, "role", None),
                "click_xy": raw_click_xy,
                "hover": getattr(args, "hover", None),
                "right_click": getattr(args, "right_click", None),
                "double_click": getattr(args, "double_click", None),
                "attach": getattr(args, "attach", None),
                "chain": getattr(args, "chain", None),
                "include_floating": getattr(args, "floating", False),
                "include_status_bar": getattr(args, "status_bar", False),
                "type_text": getattr(args, "type_text", None),
                "type_into": list(type_into_tuple) if type_into_tuple else None,
                "paste_text": getattr(args, "paste_text", None),
                "scroll": eff_scroll,
                "scroll_amount": getattr(args, "scroll_amount", None),
                "scroll_target": getattr(args, "scroll_target", None),
                "scroll_modal": eff_scroll_modal,
                "hotkey": getattr(args, "hotkey", None),
                "menu": getattr(args, "menu", None),
                "submit": getattr(args, "submit", False),
                "wait_reply": getattr(args, "wait_reply", None),
                "read_last": getattr(args, "read_last", False),
            }
            if getattr(args, "allow_focus_steal", False):
                req_payload["allow_focus_steal"] = True
            if getattr(args, "no_cursor", False):
                req_payload["no_cursor"] = True

            # Route Python-only capabilities (Chrome CDP --attach, NSOpenPanel sheet guard, --scroll-modal)
            # through Python FovealVisionEngine rather than an older Swift foveal.sock binary, while
            # still honoring WBC Eyes.app's Kill Switch via a <1ms authenticated status check.
            needs_python_engine = bool(eff_scroll_modal or getattr(args, "attach", None))
            if needs_python_engine:
                status_resp = send_foveal_socket_request({"op": "status"}, timeout_sec=0.5)
                if isinstance(status_resp, dict) and (
                    status_resp.get("kill_switch") or status_resp.get("paused")
                ):
                    socket_resp: dict[str, object] | None = {
                        "status": "error",
                        "paused": bool(status_resp.get("paused")),
                        "kill_switch": bool(status_resp.get("kill_switch")),
                        "error": str(status_resp.get("error") or "WBC Eyes Kill Switch is active (Paused)."),
                    }
                else:
                    socket_resp = None
            else:
                socket_resp = send_foveal_socket_request(req_payload)
            if socket_resp is not None:
                # Never silently bypass Kill Switch, Blindfold, or Auth refusals from WBC Eyes.app
                is_authoritative_block = bool(
                    socket_resp.get("kill_switch")
                    or socket_resp.get("paused")
                    or socket_resp.get("security_blocked")
                    or socket_resp.get("auth_failed")
                    or (
                        isinstance(socket_resp.get("actuation"), dict)
                        and socket_resp["actuation"].get("security_blocked")
                    )
                )
                if socket_resp.get("status") == "error" and is_authoritative_block:
                    if getattr(args, "json", False):
                        socket_resp["organ_num"] = organ_num
                        socket_resp["name"] = organ_name
                        socket_resp["subsystem"] = organ_sub
                        print(json.dumps(socket_resp, indent=2))
                    else:
                        print(f"[WBC Eyes Blocked] {socket_resp.get('error', 'Request refused')}")
                    return 1
                if socket_resp.get("status") != "error":
                    highlight_spec = getattr(args, "highlight", None)
                    hl_res = None
                    if highlight_spec:
                        from whole_body_compute.organs.hud_overlay import (
                            highlight_elements,
                        )

                        hl_res = highlight_elements(
                            socket_resp,
                            spec=str(highlight_spec),
                            duration_ms=int(getattr(args, "highlight_ms", 1600) or 1600),
                        )
                    screenshot_spec = getattr(args, "screenshot", None)
                    shot_res = None
                    if screenshot_spec:
                        shot_res = _capture_window_screenshot(
                            str(screenshot_spec),
                            pid=int(socket_resp.get("pid") or 0),
                            app_name=str(socket_resp.get("app_name") or ""),
                            window_title=str(socket_resp.get("window_title") or ""),
                            window_bbox=socket_resp.get("window_bbox"),
                            security_blocked=bool(socket_resp.get("security_blocked")),
                        )
                    if getattr(args, "json", False):
                        socket_resp["organ_num"] = organ_num
                        socket_resp["name"] = organ_name
                        socket_resp["subsystem"] = organ_sub
                        socket_resp["status"] = "pass"
                        if hl_res is not None:
                            socket_resp["highlight"] = hl_res
                        if shot_res is not None:
                            socket_resp["screenshot"] = shot_res
                        print(json.dumps(socket_resp, indent=2))
                    else:
                        max_show = getattr(args, "max_elements", None) or 40
                        snap_sock = FovealWindowSnapshot.from_dict(socket_resp)
                        print(snap_sock.to_context_block(max_elements=max_show))
                        if shot_res is not None:
                            if shot_res.get("status") == "ok":
                                print(
                                    f"Screenshot saved: {shot_res['path']} "
                                    f"({shot_res['bytes']} bytes, {shot_res['method']})"
                                )
                            else:
                                print(f"Screenshot failed: {shot_res.get('error', 'unknown error')}")
                    return 0 if (shot_res is None or shot_res.get("status") == "ok") else 1

            capture_kwargs = {"_skip_socket": True}
            if getattr(args, "allow_focus_steal", False):
                capture_kwargs["allow_focus_steal"] = True
            if getattr(args, "no_cursor", False):
                capture_kwargs["no_cursor"] = True

            snap = FovealVisionEngine.capture_snapshot(
                pid=getattr(args, "pid", None),
                app_name=getattr(args, "app", None),
                window_title_query=getattr(args, "title", None),
                max_elements=getattr(args, "max_elements", None),
                filter_query=getattr(args, "filter", None),
                click=raw_click,
                click_label=getattr(args, "click_label", None),
                role=getattr(args, "role", None),
                click_xy=raw_click_xy,
                hover=getattr(args, "hover", None),
                right_click=getattr(args, "right_click", None),
                double_click=getattr(args, "double_click", None),
                attach=getattr(args, "attach", None),
                chain=getattr(args, "chain", None),
                include_floating=getattr(args, "floating", False),
                include_status_bar=getattr(args, "status_bar", False),
                type_text=getattr(args, "type_text", None),
                type_into=type_into_tuple,
                paste_text=getattr(args, "paste_text", None),
                scroll=eff_scroll,
                scroll_amount=getattr(args, "scroll_amount", None),
                scroll_target=getattr(args, "scroll_target", None),
                scroll_modal=eff_scroll_modal,
                hotkey=getattr(args, "hotkey", None),
                menu=getattr(args, "menu", None),
                submit=getattr(args, "submit", False),
                wait_reply=getattr(args, "wait_reply", None),
                read_last=getattr(args, "read_last", False),
                **capture_kwargs,
            )
            highlight_spec = getattr(args, "highlight", None)
            hl_res = None
            if highlight_spec:
                from whole_body_compute.organs.hud_overlay import highlight_elements

                hl_res = highlight_elements(
                    snap,
                    spec=str(highlight_spec),
                    duration_ms=int(getattr(args, "highlight_ms", 1600) or 1600),
                )
            screenshot_spec = getattr(args, "screenshot", None)
            shot_res = None
            if screenshot_spec:
                shot_res = _capture_window_screenshot(
                    str(screenshot_spec),
                    pid=int(snap.pid or 0),
                    app_name=str(snap.app_name or ""),
                    window_title=str(snap.window_title or ""),
                    window_bbox=snap.window_bbox,
                    security_blocked=bool(
                        isinstance(snap.actuation, dict) and snap.actuation.get("security_blocked")
                    ),
                )
            if getattr(args, "json", False):
                res = snap.to_dict()
                res["organ_num"] = organ_num
                res["name"] = organ_name
                res["subsystem"] = organ_sub
                res["status"] = "pass"
                if hl_res is not None:
                    res["highlight"] = hl_res
                if shot_res is not None:
                    res["screenshot"] = shot_res
                print(json.dumps(res, indent=2))
                return 0 if (shot_res is None or shot_res.get("status") == "ok") else 1
            max_show = getattr(args, "max_elements", None) or 40
            print(snap.to_context_block(max_elements=max_show))
            if shot_res is not None:
                if shot_res.get("status") == "ok":
                    print(
                        f"Screenshot saved: {shot_res['path']} "
                        f"({shot_res['bytes']} bytes, {shot_res['method']})"
                    )
                else:
                    print(f"Screenshot failed: {shot_res.get('error', 'unknown error')}")
            return 0 if (shot_res is None or shot_res.get("status") == "ok") else 1

    import whole_body_compute.cli.handlers as _handlers_mod
    _organ_dispatch = _handlers_mod.SINGLE_ORGAN_DISPATCH
    if cmd in _organ_dispatch:
        if cmd == "sleep":
            _require_pro_cli_feature("rem_sleep_lora")
            from whole_body_compute.pro_loader import (
                UPGRADE_MESSAGE,
                ProUpgradeRequiredError,
                is_open_core_stubbed,
                load_pro_module,
            )

            if is_open_core_stubbed() and load_pro_module("rem_sleep") is None:
                raise ProUpgradeRequiredError(UPGRADE_MESSAGE)
        organ_res = _organ_dispatch[cmd]()
        if getattr(args, "json", False):
            if cmd in ("bbb", "immune"):
                from whole_body_compute.organs.immune import (
                    get_immune_pre_post_scorecard,
                )

                organ_res["pre_post_scorecard"] = get_immune_pre_post_scorecard()
            elif cmd in ("memory", "hippocampus"):
                try:
                    from whole_body_compute.local.dot_memory import get_dot_store

                    organ_res["impact_summary"] = get_dot_store().get_memory_impact_summary()
                except Exception:
                    pass
            print(json.dumps(organ_res, indent=2))
        else:
            fake_report = {
                "timestamp": 0,
                "elapsed_ms": organ_res.get("latency_ms", 0.0),
                "overall_status": organ_res.get("status", "pass"),
                "total_organs": 1,
                "organs": [organ_res],
            }
            print(_handlers_mod.format_organ_doctor_table(fake_report))
            if cmd in ("bbb", "immune"):
                from whole_body_compute.organs.immune import (
                    format_immune_scorecard_table,
                )

                print(format_immune_scorecard_table())
                print()
            elif cmd in ("memory", "hippocampus") and organ_res.get("vital_signs", {}).get("wal_enabled"):
                try:
                    from whole_body_compute.local.dot_memory import get_dot_store

                    imp = get_dot_store().get_memory_impact_summary()
                    _print_hippocampus_scorecard(imp)
                except Exception:
                    pass
            elif cmd == "heart":
                vitals = organ_res.get("vital_signs", {})
                large_procs = vitals.get("large_processes", [])
                tachy_procs = vitals.get("tachycardic_processes", [])
                print()
                print("[High-RAM / High-CPU Process Radar (>= 500 MB or >= 20% CPU)]")
                print("─" * 84)
                if large_procs or tachy_procs:
                    for p in tachy_procs:
                        print(f"  • [WARN]  [RUNAWAY TACHYCARDIA] [{p['pid']}] {p['name']} - {p.get('rss_mb', 0):.1f} MB RSS ({p.get('rss_gb', 0):.2f} GB), {p.get('cpu_pct', 0):.1f}% CPU (up {p.get('elapsed', '0s')})")
                    for p in large_procs:
                        if any(tp.get("pid") == p.get("pid") for tp in tachy_procs):
                            continue
                        tag = "[WARN] HIGH-LOAD" if p.get("cpu_pct", 0) >= 20.0 or p.get("rss_mb", 0) >= 1500.0 else "[INFO] HEAVY"
                        print(f"  • {tag} [{p['pid']}] {p['name']} - {p.get('rss_mb', 0):.1f} MB RSS ({p.get('rss_gb', 0):.2f} GB), {p.get('cpu_pct', 0):.1f}% CPU (up {p.get('elapsed', '0s')})")
                else:
                    print("  • Status: Clean - 0 runaway or oversized (>= 500 MB / >= 20% CPU) processes detected.")
                print("─" * 84)
                print()
            elif cmd == "eyes":
                print("  Tip: Pass `--app <App>` or `--max-elements 20` to capture a live Foveal AXUIElement DOM snapshot.")
                print()
        return 0 if organ_res.get("status") != "fail" else 1

    if cmd == "proxy":
        action = str(getattr(args, "proxy_action", "start") or "start").lower()
        if getattr(args, "status", False):
            action = "status"
        is_json = bool(getattr(args, "json", False))
        if action in ("status", "report"):
            from whole_body_compute.cloud_audit import format_proxy_client_receipt
            from whole_body_compute.shield import get_proxy_client_summary

            p_sum = get_proxy_client_summary(
                window=getattr(args, "window", "30d"),
                client_filter=getattr(args, "client_slug", None),
            )
            if is_json:
                print(json.dumps(p_sum, indent=2))
            else:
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
                local_calls = int(p_sum.get("local_metal_calls") or 0)
                local_saved = float(p_sum.get("local_metal_saved_usd") or 0.0)
                cache_saved = float(p_sum.get("cache_saved_usd") or 0.0)
                cli_calls = int(p_sum.get("claude_cli_calls") or 0)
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
            return 0

        if getattr(args, "daemon", False):
            from whole_body_compute.daemon import manage_launchd_daemon

            d_res = manage_launchd_daemon("install", dry_run=False)
            if is_json:
                print(json.dumps(d_res, indent=2))
            else:
                print("Installed & started LaunchAgents (including com.wholebodycompute.proxy).")
            return 0

        from whole_body_compute.proxy import ProxyConfig, run_proxy_server

        cfg = ProxyConfig(
            host=str(getattr(args, "host", "127.0.0.1") or "127.0.0.1"),
            port=int(getattr(args, "port", 9381) or 9381),
            anti_slop=bool(getattr(args, "anti_slop", False)),
            chore_router=bool(getattr(args, "chore_router", False)),
        )
        tunnel_proc = None
        if getattr(args, "tunnel", False):
            import shutil
            import subprocess

            cf_bin = shutil.which("cloudflared")
            if cf_bin:
                tunnel_proc = subprocess.Popen(
                    [cf_bin, "tunnel", "--url", f"http://{cfg.host}:{cfg.port}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        try:
            run_proxy_server(cfg)
        finally:
            if tunnel_proc is not None:
                tunnel_proc.terminate()
        return 0

    if cmd == "claude-desktop-mcp":
        from whole_body_compute.integrations.claude_desktop_mcp import (
            main as bouncer_main,
        )

        bouncer_argv = []
        if getattr(args, "db_path", None):
            bouncer_argv.extend(["--db-path", str(args.db_path)])
        if getattr(args, "memory_db", None):
            bouncer_argv.extend(["--memory-db", str(args.memory_db)])
        return int(bouncer_main(bouncer_argv) or 0)
    return None
