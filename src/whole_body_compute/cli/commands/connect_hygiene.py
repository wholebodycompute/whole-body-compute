"""Connect, split-context, support-bundle, and hygiene commands."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def _cmd_connect(args: argparse.Namespace) -> int:
    """Dispatch `body connect <all|antigravity|hermes|opencode|pi|omp|openclaw|amp|fx|headless>`."""
    as_json = bool(getattr(args, "json", False))
    target = getattr(args, "connect_target", None)
    valid_targets = ("all", "antigravity", "hermes", "opencode", "pi", "omp", "openclaw", "amp", "fx", "headless")
    if target not in valid_targets:
        msg = (
            "Usage: body connect <all|antigravity|hermes|opencode|pi|omp|openclaw|amp|fx|headless> "
            "[--local-metal] [--local-model MODEL] [--local-base-url URL] "
            "[--dry-run] [--status] [--rollback] [--create-missing] [--home-dir PATH] [--json]"
        )
        if as_json:
            print(json.dumps({"ok": False, "error": msg}, indent=2))
        else:
            print(msg, file=sys.stderr)
        return 2

    if target == "antigravity":
        from whole_body_compute.integrations.antigravity_connect import (
            connect_antigravity,
            format_antigravity_connect_report,
            format_antigravity_rollback_report,
            format_antigravity_status_report,
            get_antigravity_connect_status,
            rollback_antigravity_connect,
        )

        home_dir = getattr(args, "home_dir", None)
        if bool(getattr(args, "status", False)):
            st = get_antigravity_connect_status(home_dir=home_dir)
            if as_json:
                print(json.dumps(st, indent=2))
            else:
                print(format_antigravity_status_report(st))
            return 0 if st.get("detected") else 1

        if bool(getattr(args, "rollback", False)):
            rb = rollback_antigravity_connect(
                home_dir=home_dir,
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            if as_json:
                print(json.dumps(rb, indent=2))
            else:
                print(format_antigravity_rollback_report(rb))
            return 0 if rb.get("detected") else 1

        res = connect_antigravity(
            home_dir=home_dir,
            dry_run=bool(getattr(args, "dry_run", False)),
            create_missing=bool(getattr(args, "create_missing", False)),
        )
        if as_json:
            print(json.dumps(res, indent=2))
        else:
            print(format_antigravity_connect_report(res))
        return 0 if res.get("ok") else 1

    if target == "headless":
        from whole_body_compute.integrations.headless_connect import (
            HeadlessCircuitBreaker,
            breaker_state_path_for,
            connect_headless_fleet,
            format_headless_connect_report,
            format_headless_rollback_report,
            format_headless_status_report,
            get_headless_connect_status,
            rollback_headless_connect,
        )

        home_dir = getattr(args, "home_dir", None)
        reset_provider = getattr(args, "reset_breaker", None)
        if reset_provider is not None:
            breaker = HeadlessCircuitBreaker(breaker_state_path_for(home_dir))
            snap = breaker.reset(None if reset_provider == "all" else str(reset_provider))
            payload = {"ok": True, "reset": reset_provider, "circuit_breaker": snap}
            if as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"\n[Whole Body Compute: Headless Circuit Breaker Reset ({reset_provider})]\n")
            return 0

        if bool(getattr(args, "status", False)):
            st = get_headless_connect_status(home_dir=home_dir)
            if as_json:
                print(json.dumps(st, indent=2))
            else:
                print(format_headless_status_report(st))
            return 0 if st.get("detected") else 1

        if bool(getattr(args, "rollback", False)):
            rb = rollback_headless_connect(
                home_dir=home_dir,
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            if as_json:
                print(json.dumps(rb, indent=2))
            else:
                print(format_headless_rollback_report(rb))
            return 0 if rb.get("detected") else 1

        res = connect_headless_fleet(
            home_dir=home_dir,
            local_model=getattr(args, "local_model", None),
            local_base_url=getattr(args, "local_base_url", None),
            prefer_local=not bool(getattr(args, "prefer_cloud_fast", False)),
            fast_codex_model=getattr(args, "fast_codex_model", None),
            fast_claude_model=getattr(args, "fast_claude_model", None),
            fast_grok_model=getattr(args, "fast_grok_model", None),
            failure_threshold=int(getattr(args, "failure_threshold", 3) or 3),
            base_cooldown_s=float(getattr(args, "base_cooldown", 60.0) or 60.0),
            max_cooldown_s=float(getattr(args, "max_cooldown", 3600.0) or 3600.0),
            dry_run=bool(getattr(args, "dry_run", False)),
        )
        if as_json:
            print(json.dumps(res, indent=2))
        else:
            print(format_headless_connect_report(res))
        return 0 if res.get("ok") else 1

    use_legacy_hermes = (
        target == "hermes"
        and not bool(getattr(args, "local_metal", False))
        and getattr(args, "home_dir", None) is None
        and not bool(getattr(args, "create_missing", False))
    )
    if use_legacy_hermes:
        from whole_body_compute.integrations.hermes_connect import (
            connect_hermes,
            format_hermes_connect_report,
            format_hermes_rollback_report,
            format_hermes_status_report,
            get_hermes_connect_status,
            rollback_hermes_connect,
        )

        hermes_home = getattr(args, "hermes_home", None)
        if bool(getattr(args, "status", False)):
            st = get_hermes_connect_status(hermes_home=hermes_home)
            if as_json:
                print(json.dumps(st, indent=2))
            else:
                print(format_hermes_status_report(st))
            return 0 if st.get("detected") else 1

        if bool(getattr(args, "rollback", False)):
            rb = rollback_hermes_connect(
                hermes_home=hermes_home,
                dry_run=bool(getattr(args, "dry_run", False)),
                restart=bool(getattr(args, "restart", False)),
            )
            if as_json:
                print(json.dumps(rb, indent=2))
            else:
                print(format_hermes_rollback_report(rb))
            return 0 if (rb.get("detected") and rb.get("status") != "error") else 1

        res = connect_hermes(
            hermes_home=hermes_home,
            local_first_profiles=getattr(args, "local_first_profiles", None),
            local_model=getattr(args, "local_model", None),
            local_base_url=getattr(args, "local_base_url", None),
            dry_run=bool(getattr(args, "dry_run", False)),
            restart=bool(getattr(args, "restart", False)),
            reset_baseline=bool(getattr(args, "reset_baseline", False)),
            tune=bool(getattr(args, "tune", False)),
            threshold_tokens=getattr(args, "threshold_tokens", None),
            wire_soul=bool(getattr(args, "wire_soul", False)),
        )
        if as_json:
            print(json.dumps(res, indent=2))
        else:
            print(format_hermes_connect_report(res))
            if res.get("spend_cliff"):
                from whole_body_compute.integrations.hermes_tuner import (
                    render_spend_cliff_report,
                )

                print()
                print(render_spend_cliff_report(res["spend_cliff"]))
        return 0 if (res.get("detected") and res.get("status") != "error") else 1

    from whole_body_compute.integrations.pilot_agents_connect import (
        connect_pilot_agents,
        format_pilot_connect_report,
        format_pilot_rollback_report,
        format_pilot_status_report,
        get_pilot_agents_status,
        rollback_pilot_agents,
    )

    home_dir = getattr(args, "home_dir", None)
    hermes_home = getattr(args, "hermes_home", None)

    if bool(getattr(args, "status", False)):
        st = get_pilot_agents_status(
            targets=target,
            home_dir=home_dir,
            hermes_home=hermes_home,
        )
        if as_json:
            print(json.dumps(st, indent=2))
        else:
            print(format_pilot_status_report(st))
        return 0 if st.get("detected") else 1

    if bool(getattr(args, "rollback", False)):
        rb = rollback_pilot_agents(
            targets=target,
            home_dir=home_dir,
            hermes_home=hermes_home,
            dry_run=bool(getattr(args, "dry_run", False)),
            restart=bool(getattr(args, "restart", False)),
        )
        if as_json:
            print(json.dumps(rb, indent=2))
        else:
            print(format_pilot_rollback_report(rb))
        return 0 if (rb.get("detected") and rb.get("status") != "error") else 1

    res = connect_pilot_agents(
        targets=target,
        home_dir=home_dir,
        hermes_home=hermes_home,
        local_metal=bool(getattr(args, "local_metal", False)),
        local_model=getattr(args, "local_model", None),
        local_base_url=getattr(args, "local_base_url", None),
        local_first_profiles=getattr(args, "local_first_profiles", None),
        dry_run=bool(getattr(args, "dry_run", False)),
        create_missing=bool(getattr(args, "create_missing", False)),
        restart=bool(getattr(args, "restart", False)),
        reset_baseline=bool(getattr(args, "reset_baseline", False)),
        tune=bool(getattr(args, "tune", False)),
        threshold_tokens=getattr(args, "threshold_tokens", None),
        wire_soul=bool(getattr(args, "wire_soul", False)),
    )
    if as_json:
        print(json.dumps(res, indent=2))
    else:
        print(format_pilot_connect_report(res))
    return 0 if (res.get("detected") and res.get("status") not in ("error", "partial_error")) else 1


def _cmd_split_context(args: argparse.Namespace) -> int:
    """Execute `body split-context <path> ...`."""
    from whole_body_compute.context_splitter import (
        render_split_report,
        split_context_file,
    )

    as_json = bool(getattr(args, "json", False))
    try:
        receipt = split_context_file(
            args.path,
            out_dir=getattr(args, "out_dir", None),
            max_kb=float(getattr(args, "max_kb", 15.0)),
            dry_run=bool(getattr(args, "dry_run", False)),
            branch=getattr(args, "branch", None),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        if as_json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        print(json.dumps(receipt, indent=2))
    else:
        print(render_split_report(receipt))
    return 0


def _cmd_support_bundle(args: argparse.Namespace) -> int:
    """Dispatch `body support-bundle [--out PATH] [--anonymize-paths] [--days N] [--json] [--send ...]`."""
    from whole_body_compute.support_bundle import (
        submit_support_feedback,
        write_support_bundle,
    )

    days = int(getattr(args, "days", 1) or 1)
    out_arg = getattr(args, "out", None)
    as_json = bool(getattr(args, "json", False))

    if bool(getattr(args, "send", False)):
        anonymize_paths = not bool(getattr(args, "no_anonymize_paths", False))
        local_res: dict[str, Any] | None = None
        if out_arg is not None:
            local_res = write_support_bundle(
                out_path=out_arg,
                days=days,
                anonymize_paths=anonymize_paths,
            )

        res = submit_support_feedback(
            category=str(getattr(args, "category", "diagnostics") or "diagnostics"),
            title=str(getattr(args, "title", "") or ""),
            description=str(getattr(args, "message", "") or ""),
            contact_email=str(getattr(args, "email", "") or ""),
            include_bundle=True,
            anonymize_paths=anonymize_paths,
            days=days,
        )
        if local_res is not None:
            res = dict(res)
            res.setdefault("markdown_path", local_res["markdown_path"])
            res.setdefault("json_path", local_res["json_path"])

        if as_json:
            print(json.dumps(res, indent=2))
        elif res.get("ok"):
            ticket_id = res.get("ticket_id") or res.get("id") or "submitted"
            print("\n[Whole Body Compute: Support Bundle Sent]")
            print(f"  - Ticket ID: {ticket_id}")
            if local_res is not None:
                print(f"  - Markdown (0600): {local_res['markdown_path']}")
                print(f"  - JSON     (0600): {local_res['json_path']}")
            print()
        else:
            print(f"\n[Whole Body Compute: Support Bundle Upload Failed]\n  - {res.get('error', 'Unknown error')}\n")
        return 0 if res.get("ok") else 1

    res = write_support_bundle(
        out_path=out_arg,
        days=days,
        anonymize_paths=bool(getattr(args, "anonymize_paths", False)),
    )
    if as_json:
        print(json.dumps(res, indent=2))
    else:
        anon_tag = "ON (paths hashed)" if res["anonymize_paths"] else "OFF ($HOME masked to ~)"
        print("\n[Whole Body Compute: Opt-In Diagnostic Support Bundle]")
        print(f"  - Markdown (0600): {res['markdown_path']}")
        print(f"  - JSON     (0600): {res['json_path']}")
        print(f"  - Window:          {res['window_days']} day(s)")
        print(f"  - Scrubbing:       secrets, emails, phones, $HOME -> ~ | anonymize-paths: {anon_tag}")
        print("  - Metadata only:   zero prompt or reply text included.\n")
    return 0


def _cmd_hygiene(args: argparse.Namespace) -> int:
    from pathlib import Path

    from whole_body_compute.hygiene_audit import (
        apply_hygiene_fixes,
        collect_hygiene_audit,
        format_hygiene_fix_report,
        format_hygiene_prompt,
        format_hygiene_report,
    )

    repo_arg = getattr(args, "repo", None)
    repo_dir = Path(repo_arg).expanduser() if repo_arg else Path.cwd()
    if getattr(args, "fix", False):
        fix_res = apply_hygiene_fixes(
            repo_dir=repo_dir,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
        if getattr(args, "json", False):
            print(json.dumps(fix_res, indent=2))
        else:
            print("\n" + format_hygiene_fix_report(fix_res) + "\n")
        return 0

    report = collect_hygiene_audit(
        days=max(1, int(getattr(args, "days", 7) or 7)),
        repo_dir=repo_dir,
        anonymize_paths=bool(getattr(args, "anonymize_paths", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
    elif getattr(args, "as_prompt", False):
        print(format_hygiene_prompt(report))
    else:
        print("\n" + format_hygiene_report(report, show_all=bool(getattr(args, "show_all", False))) + "\n")
    return 0
