"""Tips, stats, begin, lower, scout, arena, meeting, ears, and screenpipe commands."""

from __future__ import annotations

import argparse
import json
import sys


def dispatch_setup_audio_dev(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("tips", "pro-tips", "guide", "playbook"):
        from whole_body_compute.tips import (
            AGENT_RULES_SNIPPET,
            DOCS_URL,
            filter_tips,
            format_tips_playbook,
            open_docs_in_browser,
        )

        as_json = bool(getattr(args, "json", False))
        topic = getattr(args, "topic", None)
        open_res = None
        if getattr(args, "open", False):
            open_res = open_docs_in_browser()

        if getattr(args, "rules", False):
            if as_json:
                print(json.dumps({"docs_url": DOCS_URL, "agent_rules_markdown": AGENT_RULES_SNIPPET}, indent=2))
            else:
                print(AGENT_RULES_SNIPPET)
            return 0

        tips_list = filter_tips(topic)
        if as_json:
            payload: dict[str, object] = {
                "docs_url": DOCS_URL,
                "topic": topic or "all",
                "count": len(tips_list),
                "tips": tips_list,
                "agent_rules_markdown": AGENT_RULES_SNIPPET,
            }
            if open_res is not None:
                payload["browser"] = open_res
            print(json.dumps(payload, indent=2))
            return 0 if tips_list else 1

        print("\n" + format_tips_playbook(topic=topic, random_one=bool(getattr(args, "random", False))) + "\n")
        if open_res and open_res.get("opened"):
            print(f"Opened {DOCS_URL} in your browser.\n")
        return 0 if tips_list else 1

    if cmd in ("stats", "usage", "analytics"):
        from whole_body_compute.procedural_telemetry import (
            format_usage_stats_table,
            get_comprehensive_usage_stats_report,
        )

        report = get_comprehensive_usage_stats_report(include_cloud=bool(getattr(args, "cloud", False)))
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2))
        else:
            print("\n" + format_usage_stats_table(report) + "\n")
        return 0

    if cmd in ("begin", "init", "awaken", "start"):
        from whole_body_compute.begin import (
            format_body_begin_banner,
            format_hermes_begin_banner,
            run_body_begin,
            setup_hermes_integration,
        )

        hermes_flag = getattr(args, "hermes", None)
        hermes_profile = getattr(args, "hermes_profile", None)
        if hermes_flag is True:
            hermes_res = setup_hermes_integration(
                profile=hermes_profile,
                dry_run=getattr(args, "dry_run", False),
                run_observer=not getattr(args, "skip_audit", False),
            )
            if getattr(args, "json", False):
                print(json.dumps(hermes_res, indent=2))
            else:
                print(format_hermes_begin_banner(hermes_res))
            return 1 if hermes_res.get("status") == "error" else 0

        target_dir = getattr(args, "workspace_opt", None) or getattr(args, "target", None)
        raw_ci_mode = getattr(args, "ci_mode", None)
        ci_mode: bool | None = (
            True
            if (getattr(args, "headless_claude", False) and raw_ci_mode is not False)
            else raw_ci_mode
        )
        res = run_body_begin(
            target_dir=target_dir,
            dry_run=getattr(args, "dry_run", False),
            skip_audit=getattr(args, "skip_audit", False),
            force_rules=getattr(args, "force_rules", False),
            days=getattr(args, "days", 30),
            price_per_m=getattr(args, "price_per_m", 5.0),
            seats=getattr(args, "seats", 10),
            telemetry_tier=getattr(args, "telemetry_tier", None),
            no_daemon=getattr(args, "no_daemon", False),
            ci_mode=ci_mode,
            claude_desktop=getattr(args, "claude_desktop", None),
            global_only=getattr(args, "global_only", False),
            hermes=hermes_flag,
            hermes_profile=hermes_profile,
            autocompact_pct=getattr(args, "autocompact_pct", None),
        )
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            print(format_body_begin_banner(res))
        return 0

    if cmd == "lower":
        from whole_body_compute.lower import lower_workflow, sanitize_lowering_payload

        is_json = bool(getattr(args, "json", False))
        try:
            res = lower_workflow(
                session_path=getattr(args, "session", None),
                from_audit=bool(getattr(args, "from_audit", False)),
                ci_dir=getattr(args, "ci_dir", None),
                out_path=getattr(args, "out", None),
                name=getattr(args, "name", None),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
        except Exception as exc:  # noqa: BLE001
            err_payload = sanitize_lowering_payload({"ok": False, "written": False, "error": str(exc)})
            if is_json:
                print(json.dumps(err_payload, indent=2))
            else:
                print(f"[FAIL] `body lower` failed: {err_payload['error']}")
            return 1

        if is_json:
            print(json.dumps(res, indent=2))
        elif res.get("written"):
            print(
                f"Lowered `{res['category']}` ({res['step_count']} deterministic steps) -> `{res['out_path']}`"
            )
        else:
            print(
                f"[Dry-Run Lowering Preview: `{res['category']}` ({res['step_count']} steps) -> `{res['target_path']}`]"
            )
            if res.get("upgrade_nudge"):
                print(f"  {res['upgrade_nudge']}")
        return 0

    if cmd == "scout":
        from whole_body_compute.local.scout import main as scout_main

        if getattr(args, "localize_cmd", None):
            scout_argv = [
                "--localize",
                str(args.localize_cmd),
                "--top",
                str(getattr(args, "top_k", 6)),
            ]
            for pass_cmd in getattr(args, "pass_cmds", []) or []:
                scout_argv.extend(["--pass-cmd", str(pass_cmd)])
        elif getattr(args, "slices", None):
            scout_argv = ["--slice"] + args.slices
        elif args.target:
            scout_argv = [args.target, "-q", args.query, "-m", args.model]
        else:
            scout_argv = ["--help"]

        if scout_argv != ["--help"]:
            budget = getattr(args, "budget", None)
            if budget:
                scout_argv.extend(["--budget", str(budget)])
            max_tokens = getattr(args, "max_tokens", None)
            if max_tokens is not None:
                scout_argv.extend(["--max-tokens", str(max_tokens)])
            if getattr(args, "json", False):
                scout_argv.append("--json")
        return scout_main(scout_argv)


    if cmd == "arena":
        from whole_body_compute.local.arena import main as arena_main

        arena_argv = ["--arena-dir", str(getattr(args, "arena_dir", "/tmp/wbc_arena"))]
        if getattr(args, "setup_only", False):
            arena_argv.append("--setup-only")
        if getattr(args, "no_claude_parity", False):
            arena_argv.append("--no-claude-parity")
        if getattr(args, "json", False):
            arena_argv.append("--json")
        return arena_main(arena_argv)

    if cmd in ("meeting", "meetings", "calls"):
        from whole_body_compute.audio.meeting_memory import run_meeting_cli

        return run_meeting_cli(args)

    if cmd in ("ears", "transcribe", "dictate"):
        from pathlib import Path

        from whole_body_compute.organs.ears import OrganEars

        ears = OrganEars(
            workspace=Path(args.workspace) if getattr(args, "workspace", None) else None,
            backend=getattr(args, "backend", "auto"),
            hotkey=getattr(args, "hotkey", "fn"),
            highlight=not bool(getattr(args, "no_highlight", False)),
            highlight_target=getattr(args, "highlight_target", "auto") or "auto",
        )
        as_json = bool(getattr(args, "json", False))

        if getattr(args, "add_word", None) is not None:
            from whole_body_compute.stt.vocab_fusion import add_personal_vocab_word

            term = str(args.add_word).strip()
            if not term:
                if as_json:
                    print(json.dumps({"ok": False, "error": "Empty term"}, indent=2))
                else:
                    print("[FAIL] Cannot add an empty word to vocab.txt", file=sys.stderr)
                return 1
            vocab_path, added, terms = add_personal_vocab_word(term)
            payload = {
                "ok": True,
                "term": term,
                "added": added,
                "vocab_path": str(vocab_path),
                "total_terms": len(terms),
            }
            if as_json:
                print(json.dumps(payload, indent=2))
            elif added:
                print(f"[OK] Added '{term}' to {vocab_path} ({len(terms)} custom terms)")
            else:
                print(f"[INFO]  '{term}' is already in {vocab_path} ({len(terms)} custom terms)")
            return 0

        if getattr(args, "install", False) or getattr(args, "uninstall", False):
            from whole_body_compute.daemon import manage_launchd_daemon

            action = "install" if getattr(args, "install", False) else "uninstall"
            res = manage_launchd_daemon(action=action)
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(res.get("message", ""))
            return 0 if res.get("status") == "ok" else 1

        if getattr(args, "upgrade_model", False):
            res = ears.upgrade_model()
            if as_json:
                print(json.dumps(res, indent=2))
            elif res.get("ok"):
                print(f"Installed {res['package']} ({res['model']}). Local Metal/Whisper turbo ready.")
            else:
                print(f"Failed to install {res['package']}: {res.get('stderr', '').strip()}")
            return 0 if res.get("ok") else 1

        if getattr(args, "status", False):
            st = ears.status()
            if as_json:
                print(json.dumps(st, indent=2))
            else:
                fn = st.get("fn_key_check") or {}
                print(
                    f" Organ 03 Ears  •  backend={st['backend']}  •  "
                    f"hotkey={st['hotkey']} (hands-free: {st['hands_free_chord']})\n"
                    f"   AST Vocab: {st['symbols_indexed']} symbols hydrated in {st['hydration_ms']}ms ({st['workspace']})"
                )
                if fn.get("conflict") and fn.get("tip"):
                    print(f"   [WARN]  Fn Key Note: macOS set to '{fn.get('label')}'. {fn['tip']}")
            return 0

        audio_path = getattr(args, "audio_path", None)
        if cmd in ("transcribe", "dictate") or audio_path or getattr(args, "paste", False):
            res = ears.transcribe(
                audio_path=audio_path,
                paste=bool(getattr(args, "paste", False)),
                silence_sec=float(getattr(args, "silence", 1.4)),
                max_sec=float(getattr(args, "max_seconds", 30.0)),
                active_file=getattr(args, "active_file", None),
            )
            if as_json:
                print(json.dumps(res.to_dict(), indent=2))
            elif res.error and not res.text:
                print(f"[body ears] {res.error}", file=sys.stderr)
                return 1
            else:
                print(res.text)
            return 0

        return ears.run_push_to_talk_loop(daemon=bool(getattr(args, "daemon", False)))

    if cmd in ("import-screenpipe", "import_screenpipe"):
        from pathlib import Path

        from whole_body_compute.integrations.foveal_memory import (
            import_legacy_screenpipe_db,
        )

        res = import_legacy_screenpipe_db(
            source_db_path=Path(args.source) if args.source else None,
            target_db_path=Path(args.target) if args.target else None,
            redact_pii=not getattr(args, "no_redact", False),
        )
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            if res.get("status") == "not_found":
                print(f"[FovealMemory] Error: {res.get('message', 'Source DB not found')}")
                return 1
            print(
                f"[FovealMemory] Migrated {res.get('total_imported', 0)} records "
                f"({res.get('ocr_imported', 0)} OCR, {res.get('audio_imported', 0)} Audio) "
                f"from {res.get('source_db')} -> {res.get('target_db')}"
            )
            if res.get("redacted_count", 0) > 0:
                print(f"[FovealMemory] Sanitized {res['redacted_count']} sensitive/PII entries during import.")
        return 0 if res.get("status") in ("migrated", "skipped") else 1
    return None
