"""Feature ledger, UAT runner, and People CRM commands."""

from __future__ import annotations

import argparse
import json
import sys


def dispatch_features_uat_people(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("feature", "features"):
        try:
            from whole_body_compute.features import (
                delete_feature,
                discover_features_from_git,
                format_features_table,
                get_active_feature,
                get_feature,
                list_features,
                log_feature_event,
                set_feature_status,
                summarize_features,
                tag_unattributed_events,
                track_feature,
                untrack_feature,
            )
        except ImportError:
            msg = "Feature attribution ledger is not available in this build."
            if getattr(args, "json", False):
                print(json.dumps({"status": "unavailable", "error": msg}, indent=2))
            else:
                print(msg, file=sys.stderr)
            return 1

        action = getattr(args, "action", "list") or "list"
        target = getattr(args, "target", None)
        extra = getattr(args, "extra", None)
        is_json = bool(getattr(args, "json", False))
        tags = [t.strip() for t in (getattr(args, "tags", "") or "").split(",") if t.strip()]

        if action == "track":
            if not target:
                print("Usage: body feature track <feature-name> [--tags a,b]", file=sys.stderr)
                return 2
            feat = track_feature(target, repo=getattr(args, "repo", None), tags=tags)
            if is_json:
                print(json.dumps({"status": "ok", "active": feat}, indent=2))
            else:
                print(f"Tracking feature: {feat['feature_name']} (`{feat['feature_key']}`)")
            return 0

        if action == "untrack":
            res = untrack_feature()
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                prev = (res.get("untracked") or {}).get("feature_key")
                print(f"Untracked feature: {prev}" if prev else "No active feature was tracked.")
            return 0

        if action == "active":
            act = get_active_feature()
            if is_json:
                print(json.dumps({"active": act}, indent=2))
            else:
                print(f"Active feature: {act['feature_name']} (`{act['feature_key']}`)" if act else "No active feature.")
            return 0

        if action == "show":
            key = target or (get_active_feature() or {}).get("feature_key")
            if not key:
                print("Usage: body feature show <feature-key>", file=sys.stderr)
                return 2
            feat = get_feature(key)
            if not feat:
                print(f"Feature not found: {key}", file=sys.stderr)
                return 1
            if is_json:
                print(json.dumps(feat, indent=2))
            else:
                print(format_features_table([feat], active=get_active_feature()))
            return 0

        if action == "status":
            if not target or not extra:
                print("Usage: body feature status <feature-key> <active|paused|shipped|archived>", file=sys.stderr)
                return 2
            try:
                feat = set_feature_status(target, extra)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            if not feat:
                print(f"Feature not found: {target}", file=sys.stderr)
                return 1
            if is_json:
                print(json.dumps(feat, indent=2))
            else:
                print(f"Updated `{feat['feature_key']}` -> {feat['status']}")
            return 0

        if action == "log":
            key = target or (get_active_feature() or {}).get("feature_key")
            if not key:
                print("Usage: body feature log <feature-key> --summary '...'", file=sys.stderr)
                return 2
            res = log_feature_event(
                key,
                source_kind=getattr(args, "source_kind", "manual") or "manual",
                source_id=getattr(args, "source_id", None) or f"manual-{int(__import__('time').time())}",
                summary=getattr(args, "summary", "") or "",
                tokens=getattr(args, "tokens", 0) or 0,
                tokens_saved=getattr(args, "tokens_saved", 0) or 0,
                cost_usd=getattr(args, "cost", 0.0) or 0.0,
                csi=getattr(args, "csi", None),
                duration_seconds=getattr(args, "duration", 0.0) or 0.0,
            )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Logged event `{res['event_hash']}` to `{res['feature_key']}`")
            return 0

        if action == "tag":
            res = tag_unattributed_events(
                since_hours=getattr(args, "since_hours", 24) or 24,
                use_local_llm=not bool(getattr(args, "no_llm", False)),
            )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"Tagged {res['tagged']} / {res['scanned']} recent events.")
            return 0

        if action == "discover":
            since_h = getattr(args, "since_hours", 168)
            since_days = max(1, (since_h // 24) if since_h and since_h > 24 else 7)
            res = discover_features_from_git(since_days=since_days)
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                feats = list_features()
                print(
                    f"Discovered {len(res['discovered_features'])} feature(s) from "
                    f"{res['commits_attributed']} commits, tagged {res['threads_tagged']} thread(s)."
                )
                print("\n" + format_features_table(feats, active=get_active_feature()) + "\n")
            return 0

        if action == "delete":
            if not target:
                print("Usage: body feature delete <feature-key>", file=sys.stderr)
                return 2
            ok = delete_feature(target)
            if is_json:
                print(json.dumps({"status": "ok" if ok else "not_found", "feature_key": target}, indent=2))
            else:
                print(f"Deleted feature `{target}`." if ok else f"Feature not found: {target}")
            return 0 if ok else 1

        feats = list_features(
            status=getattr(args, "filter_status", None),
            repo=getattr(args, "repo", None),
        )
        active = get_active_feature()
        if is_json:
            print(json.dumps({"active": active, "summary": summarize_features(feats), "features": feats}, indent=2))
        else:
            print(
                "\n"
                + format_features_table(
                    feats,
                    active=active,
                    sort_by=getattr(args, "sort", "status"),
                    compact=bool(getattr(args, "compact", False)),
                )
                + "\n"
            )
        return 0

    if cmd == "uat":
        is_json = bool(getattr(args, "json", False))
        try:
            from whole_body_compute.uat import (
                check_uat_host,
                format_uat_receipt,
                list_uat_suites,
                load_uat_hosts,
                run_uat_profile,
                save_uat_host,
            )
        except ImportError:
            msg = "UAT runner is not available in this build."
            if is_json:
                print(json.dumps({"status": "unavailable", "error": msg}, indent=2))
            else:
                print(msg, file=sys.stderr)
            return 1

        action = getattr(args, "action", "run") or "run"
        subaction = getattr(args, "subaction", None)
        target_name = getattr(args, "target_name", None)

        def _emit_uat_err(message: str, code: int = 1) -> int:
            if is_json:
                print(json.dumps({"status": "error", "error": message}, indent=2))
            else:
                print(message, file=sys.stderr)
            return code

        if action == "list":
            suites = list_uat_suites()
            if is_json:
                print(json.dumps({"status": "ok", "suites": suites}, indent=2))
            elif not suites:
                print("No UAT suites found.")
            else:
                for suite in suites:
                    print(f"  {suite['name']:24s} {suite['script']}")
            return 0

        if action == "check-host":
            host_name = getattr(args, "host", None) or subaction
            res = check_uat_host(host_name, local=bool(getattr(args, "local", False)))
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                badge = "OK" if res["ok"] else "FAIL"
                target_lbl = "local" if res.get("local") else f"{res.get('host')} ({res.get('ssh_host')})"
                os_lbl = f"macOS {res.get('macos_version') or '?'} {res.get('arch') or ''}".strip()
                lic_lbl = "present" if res.get("license_key_present") else "missing"
                print(f"UAT Host [{badge}] {target_lbl} | {os_lbl} | license_key={lic_lbl}")
                for err in res.get("errors") or []:
                    print(f"  ERR: {err}", file=sys.stderr)
            return 0 if res["ok"] else 1

        if action == "host":
            host_action = (subaction or "list").strip().lower()
            if host_action == "list":
                cfg = load_uat_hosts()
                if is_json:
                    print(json.dumps(cfg, indent=2))
                else:
                    hosts = cfg.get("hosts") or {}
                    default_host = cfg.get("default_host")
                    if not hosts:
                        print("No UAT hosts configured.")
                    else:
                        for name, entry in sorted(hosts.items()):
                            star = "*" if name == default_host else " "
                            kind = "personal" if entry.get("personal", True) else "lab"
                            print(f"{star} {name:16s} ssh={entry['ssh_host']} ({kind})")
                return 0

            if host_action == "add":
                name = target_name
                ssh_host = getattr(args, "ssh", None)
                if not name or not ssh_host:
                    return _emit_uat_err(
                        "Usage: body uat host add <name> --ssh <ssh-host> [--personal|--no-personal] [--default]",
                        code=2,
                    )
                try:
                    entry = save_uat_host(
                        name,
                        ssh_host=ssh_host,
                        personal=bool(getattr(args, "personal", True)),
                        allow_reset_tcc=bool(getattr(args, "allow_reset_tcc", False)),
                        license_key_file=getattr(args, "license_key_file", None),
                        notes=getattr(args, "notes", "") or "",
                        make_default=bool(getattr(args, "default", False)),
                    )
                except ValueError as exc:
                    return _emit_uat_err(str(exc), code=2)
                if is_json:
                    print(
                        json.dumps(
                            {
                                "status": "ok",
                                "host": entry,
                                "default": bool(getattr(args, "default", False)),
                            },
                            indent=2,
                        )
                    )
                else:
                    print(
                        f"Saved UAT host `{entry['name']}` "
                        f"(ssh={entry['ssh_host']}, personal={entry['personal']})"
                    )
                return 0

            return _emit_uat_err(f"Unknown `body uat host` sub-action: {host_action!r} (expected `add` or `list`)", code=2)

        try:
            receipt = run_uat_profile(
                profile=getattr(args, "profile", "release") or "release",
                host_name=getattr(args, "host", None),
                hosts=getattr(args, "hosts", None),
                local=bool(getattr(args, "local", False)),
                dmg_path=getattr(args, "dmg", None),
                allow_unnotarized=bool(getattr(args, "allow_unnotarized", False)),
                skip_license_gate=bool(getattr(args, "skip_license_gate", False)),
                no_restore=bool(getattr(args, "no_restore", False)),
                reset_tcc=bool(getattr(args, "reset_tcc", False)),
                watch=bool(getattr(args, "watch", False)),
                dry_run=bool(getattr(args, "dry_run", False)),
                skip_ui=bool(getattr(args, "skip_ui", False)),
                skip_github=bool(getattr(args, "skip_github", False)),
                auto_close_issues=bool(getattr(args, "auto_close_issues", False)),
            )
        except ValueError as exc:
            return _emit_uat_err(str(exc), code=2)
        if is_json:
            print(json.dumps(receipt, indent=2))
        else:
            print(format_uat_receipt(receipt))
        return 0 if receipt["ok"] else 1

    if cmd in ("people", "contacts", "relationships"):
        from pathlib import Path

        from whole_body_compute.people import (
            capture_live_browser_engagement,
            copy_person_dm_to_clipboard,
            format_people_table,
            query_people,
            record_manual_engagement_or_sent,
            save_people_config,
            sync_relationship_archive,
        )

        is_json = bool(getattr(args, "json", False))
        imp_path = getattr(args, "import_path", None)
        if getattr(args, "cta", None) is not None and imp_path:
            save_people_config({"default_cta": str(args.cta)})
        if imp_path:
            resolved_imp = str(Path(imp_path).expanduser().resolve())
            save_people_config({"archive_path": resolved_imp})
            res_sync = sync_relationship_archive(archive_path=Path(resolved_imp))
            if is_json and not getattr(args, "query", None):
                print(json.dumps(res_sync, indent=2))
                return 0
        elif getattr(args, "sync", False):
            res_sync = sync_relationship_archive()
            if is_json and not getattr(args, "query", None):
                print(json.dumps(res_sync, indent=2))
                return 0
        if getattr(args, "capture", False):
            res_cap = capture_live_browser_engagement()
            if is_json:
                print(json.dumps(res_cap, indent=2))
            else:
                print(f"\n👁️ Organ 03 Live Engagement Capture: {json.dumps(res_cap)}\n")
            return 2 if res_cap.get("status") == "upgrade_required" else 0
        if getattr(args, "sent", None):
            res_sent = record_manual_engagement_or_sent(
                str(args.sent), mark_sent=True, note=str(getattr(args, "note", "") or "")
            )
            if is_json:
                print(json.dumps(res_sent, indent=2))
            else:
                print(f"\n✅ Marked '{res_sent['person_name']}' as contacted on {res_sent['last_outbound_dm_at']}.\n")
            return 0
        if getattr(args, "allow", None):
            res_allow = record_manual_engagement_or_sent(
                str(args.allow),
                circle=getattr(args, "circle", "tech_builder"),
                status_override="allowed_override",
                note=str(getattr(args, "note", "") or ""),
            )
            if is_json:
                print(json.dumps(res_allow, indent=2))
            else:
                print(f"\n✅ Allowed '{res_allow['person_name']}' in circle `{res_allow['circle']}`.\n")
            return 0
        if getattr(args, "quarantine", None):
            res_q = record_manual_engagement_or_sent(
                str(args.quarantine),
                circle="quarantined",
                status_override="quarantined_override",
                note=str(getattr(args, "note", "") or ""),
            )
            if is_json:
                print(json.dumps(res_q, indent=2))
            else:
                print(f"\n🚫 Quarantined '{res_q['person_name']}'.\n")
            return 0

        q_str = " ".join(getattr(args, "query", []) or []).strip()
        rep = query_people(
            query=q_str,
            circle=str(getattr(args, "circle", "tech_builder")),
            include_contacted=bool(getattr(args, "include_contacted", False)),
            limit=int(getattr(args, "limit", 10) or 10),
            cta_override=getattr(args, "cta", None),
        )
        copy_rk = getattr(args, "copy", None)
        copied_ok = None
        if copy_rk is not None:
            for item in rep.get("people", []):
                if int(item.get("rank", 0)) == int(copy_rk):
                    if copy_person_dm_to_clipboard(item):
                        copied_ok = int(copy_rk)
                    break
        if is_json:
            print(json.dumps(rep, indent=2))
        else:
            print("\n" + format_people_table(rep, copied_rank=copied_ok) + "\n")
        return 0
    return None
