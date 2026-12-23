"""Release readiness, preflight, UAT, draft, and ship commands."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _record_release_shield_event(
    *,
    action: str,
    rel_key: str,
    tokens_saved: int,
    t0: float,
    comp_tok: int = 120,
) -> None:
    """Record a completed local `body release` action in the shield ledger."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        from whole_body_compute.finops.shield import record_shield_event

        action_slug = action.replace("-", "_")
        record_shield_event(
            event_type="command_reflex",
            target=f"body release {action} ({rel_key})" if rel_key else f"body release {action}",
            raw_tokens_est=int(tokens_saved) + int(comp_tok),
            compressed_tokens_est=int(comp_tok),
            tokens_saved=int(tokens_saved),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            action_mode=f"native_body_release_{action_slug}",
        )
    except Exception:  # noqa: BLE001, S110
        pass


def dispatch_releases(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("release", "releases"):
        is_json = bool(getattr(args, "json", False))
        try:
            from whole_body_compute.releases import (
                add_release_item,
                backfill_releases_from_git,
                clear_active_release,
                create_release,
                format_release_detail,
                format_releases_table,
                get_active_release,
                get_release,
                group_work_into_release,
                list_releases,
                remove_release_item,
                use_release,
            )
        except ImportError:
            msg = "Release attribution ledger is not available in this build."
            if is_json:
                print(json.dumps({"status": "unavailable", "error": msg}, indent=2))
            else:
                print(msg, file=sys.stderr)
            return 1

        action = getattr(args, "action", "list") or "list"
        target_arg = getattr(args, "target_arg", None)
        feat_csv = [
            f.strip()
            for f in (getattr(args, "feature", None) or "").split(",")
            if f.strip()
        ]

        def _emit_err(message: str, code: int = 1, payload: dict | None = None) -> int:
            if is_json:
                out = dict(payload) if payload else {"status": "error", "error": message}
                out.setdefault("error", message)
                print(json.dumps(out, indent=2))
            else:
                print(message, file=sys.stderr)
            return code

        if action in ("status", "where", "readiness"):
            try:
                from whole_body_compute.release_status import (
                    format_release_status_report,
                    get_release_readiness_status,
                )
            except ImportError:
                return _emit_err(
                    "Release readiness inspector (`release_status.py`) is not available in this build.",
                    code=1,
                    payload={"status": "unavailable"},
                )
            res = get_release_readiness_status(
                network=not bool(getattr(args, "no_network", False)),
                use_local_llm=not bool(getattr(args, "no_local_llm", False)),
                model=getattr(args, "model", None),
            )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(format_release_status_report(res))
            return 0

        if action in ("new", "create"):
            if not target_arg:
                return _emit_err(
                    "Usage: body release new <version-or-name> [--channel site|app|pypi|full]",
                    code=2,
                )
            try:
                rel = create_release(
                    target_arg,
                    title=getattr(args, "title", None),
                    channel=getattr(args, "channel", None) or "full",
                    status=getattr(args, "release_status", None) or "planned",
                    base_ref=getattr(args, "base_ref", None),
                    activate=not bool(getattr(args, "no_activate", False)),
                )
                if feat_csv or getattr(args, "auto", False):
                    rel = group_work_into_release(
                        rel["release_key"],
                        feature_keys=feat_csv or None,
                        auto=bool(getattr(args, "auto", False)),
                        base_ref=getattr(args, "base_ref", None),
                        use_local_llm=bool(getattr(args, "local_llm", False)),
                    )
            except ValueError as exc:
                return _emit_err(str(exc), code=2)
            if is_json:
                print(json.dumps(rel, indent=2))
            else:
                print(
                    f"Created release: {rel['title']} (`{rel['release_key']}`, "
                    f"channel={rel['channel']}, status={rel['status']})"
                )
            return 0

        if action == "use":
            if not target_arg:
                return _emit_err("Usage: body release use <release-key>", code=2)
            try:
                act = use_release(target_arg)
            except ValueError as exc:
                return _emit_err(str(exc), code=1)
            if is_json:
                print(json.dumps({"status": "ok", "active": act}, indent=2))
            else:
                print(f"Active release: `{act['release_key']}`")
            return 0

        if action == "clear":
            cleared = bool(clear_active_release())
            if is_json:
                print(json.dumps({"status": "ok", "cleared": cleared}, indent=2))
            else:
                print("Cleared active release." if cleared else "No active release was set.")
            return 0

        if action == "backfill":
            res = backfill_releases_from_git(
                check_github=not bool(getattr(args, "no_github", False))
            )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"Backfilled {res.get('releases_upserted', 0)} release(s) "
                    f"(shipped={len(res.get('shipped_releases', []))}, "
                    f"partial={len(res.get('partial_releases', []))})."
                )
            return 0

        if action == "preflight":
            try:
                from whole_body_compute.release_runner import (
                    expand_release_targets,
                    run_release_preflight,
                )
            except ImportError:
                return _emit_err(
                    "Release runner is not available in this build.",
                    code=1,
                    payload={"status": "unavailable"},
                )
            rel_key = target_arg or (get_active_release() or {}).get("release_key")
            t0 = time.perf_counter()
            try:
                t_list = expand_release_targets(getattr(args, "target", "all") or "all")
                res = run_release_preflight(
                    rel_key,
                    targets=t_list,
                    allow_dirty=bool(getattr(args, "allow_dirty", False)),
                    allow_unreleased_appcast=bool(getattr(args, "allow_unreleased_appcast", False)),
                    will_upload_gh_release=("gh_release" in t_list),
                    require_uat=bool(getattr(args, "require_uat", False)),
                    skip_uat=bool(getattr(args, "skip_uat", False)),
                )
            except ValueError as exc:
                return _emit_err(str(exc), code=2)
            if res.get("ok"):
                _record_release_shield_event(
                    action="preflight",
                    rel_key=str(rel_key or ""),
                    tokens_saved=1_800,
                    t0=t0,
                )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                badge = "PASS" if res["ok"] else "FAIL"
                print(f"Release Preflight [{badge}] targets={','.join(res['targets'])}")
                for w in res.get("warnings", []):
                    print(f"  WARN: {w}")
                for e in res.get("errors", []):
                    print(f"  ERR : {e}", file=sys.stderr)
            return 0 if res["ok"] else 1

        if action == "show":
            rel_key = target_arg or (get_active_release() or {}).get("release_key")
            if not rel_key:
                return _emit_err("Usage: body release show <release-key>", code=2)
            rel = get_release(
                rel_key,
                include_items=True,
                include_events=bool(getattr(args, "events", False)),
            )
            if not rel:
                return _emit_err(f"Release not found: {rel_key}", code=1)
            if is_json:
                print(json.dumps(rel, indent=2))
            else:
                print(format_release_detail(rel))
            return 0

        if action in ("add", "remove"):
            rel_key = target_arg or (get_active_release() or {}).get("release_key")
            if not rel_key:
                return _emit_err(f"Usage: body release {action} <release-key> --feature <key>", code=2)
            commit_sha = getattr(args, "commit", None)
            item_kind = getattr(args, "kind", None)
            item_id = getattr(args, "item_id", None)
            pairs: list[tuple[str, str]] = []
            for fk in feat_csv:
                pairs.append(("feature", fk))
            if commit_sha:
                pairs.append(("commit", str(commit_sha).strip()))
            if item_kind and item_id:
                pairs.append((str(item_kind).strip(), str(item_id).strip()))
            if not pairs:
                return _emit_err(
                    f"Specify --feature <key>, --commit <sha>, or --kind <k> --id <id> for `{action}`.",
                    code=2,
                )
            try:
                if action == "add":
                    added = [
                        add_release_item(
                            rel_key,
                            item_kind=k,
                            item_id=i,
                            summary=getattr(args, "summary", "") or "",
                        )
                        for k, i in pairs
                    ]
                    if is_json:
                        print(json.dumps({"status": "ok", "release_key": rel_key, "items": added}, indent=2))
                    else:
                        print(f"Added {len(added)} item(s) to `{rel_key}`.")
                    return 0
                removed = [
                    {"kind": k, "id": i, "removed": bool(remove_release_item(rel_key, item_kind=k, item_id=i))}
                    for k, i in pairs
                ]
                any_removed = any(r["removed"] for r in removed)
                if is_json:
                    print(json.dumps({"status": "ok" if any_removed else "not_found", "results": removed}, indent=2))
                else:
                    print(f"Removed item(s) from `{rel_key}`." if any_removed else "Item not found on release.")
                return 0 if any_removed else 1
            except ValueError as exc:
                return _emit_err(str(exc), code=2)

        if action == "group":
            rel_key = target_arg or (get_active_release() or {}).get("release_key")
            if not rel_key:
                return _emit_err("Usage: body release group <release-key> [--auto] [--feature a,b]", code=2)
            try:
                res = group_work_into_release(
                    rel_key,
                    feature_keys=feat_csv or None,
                    auto=bool(getattr(args, "auto", False) or not feat_csv),
                    base_ref=getattr(args, "base_ref", None),
                    use_local_llm=bool(getattr(args, "local_llm", False)),
                )
            except ValueError as exc:
                return _emit_err(str(exc), code=2)
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"Grouped release `{res.get('release_key', rel_key)}`: "
                    f"features={res.get('feature_count', 0)}, commits={res.get('commit_count', 0)}."
                )
            return 0

        if action == "uat":
            rel_key = target_arg or (get_active_release() or {}).get("release_key")
            if not rel_key:
                return _emit_err(
                    "Usage: body release uat <release-key> [--host <name>|--local] [--profile release|upgrade]",
                    code=2,
                )
            try:
                from whole_body_compute.release_runner import run_release_uat
                from whole_body_compute.uat import format_uat_receipt
            except ImportError:
                return _emit_err(
                    "Release UAT runner is not available in this build.",
                    code=1,
                    payload={"status": "unavailable"},
                )
            t0 = time.perf_counter()
            try:
                res = run_release_uat(
                    rel_key,
                    host=getattr(args, "host", None) or getattr(args, "uat_host", None),
                    local=bool(getattr(args, "local", False) or getattr(args, "uat_local", False)),
                    profile=getattr(args, "profile", None) or getattr(args, "uat_profile", "release") or "release",
                    dmg_path=getattr(args, "dmg", None),
                    allow_unnotarized=bool(getattr(args, "allow_unnotarized", False)),
                    skip_license_gate=bool(getattr(args, "skip_license_gate", False)),
                    watch=bool(getattr(args, "watch", False)),
                )
            except ValueError as exc:
                return _emit_err(str(exc), code=2)
            if res.get("ok"):
                _record_release_shield_event(
                    action="uat",
                    rel_key=str(rel_key or ""),
                    tokens_saved=4_000,
                    t0=t0,
                )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(format_uat_receipt(res["receipt"]))
            return 0 if res["ok"] else 1

        if action == "ship":
            rel_key = target_arg or (get_active_release() or {}).get("release_key")
            if not rel_key:
                return _emit_err("Usage: body release ship <release-key> [--target all] [--yes]", code=2)
            try:
                from whole_body_compute.release_runner import (
                    ReleaseRunnerError,
                    ship_release,
                )
            except ImportError:
                return _emit_err(
                    "Release runner is not available in this build.",
                    code=1,
                    payload={"status": "unavailable"},
                )
            t0 = time.perf_counter()
            try:
                res = ship_release(
                    rel_key,
                    target=getattr(args, "target", "all") or "all",
                    execute=bool(getattr(args, "yes", False)),
                    resume=bool(getattr(args, "resume", False)),
                    reuse_dmg=bool(getattr(args, "reuse_dmg", False)),
                    adhoc=bool(getattr(args, "adhoc", False)),
                    allow_dirty=bool(getattr(args, "allow_dirty", False)),
                    allow_unreleased_appcast=bool(getattr(args, "allow_unreleased_appcast", False)),
                    require_uat=bool(getattr(args, "require_uat", False)),
                    skip_uat=bool(getattr(args, "skip_uat", False)),
                    uat_host=getattr(args, "uat_host", None) or getattr(args, "host", None),
                    uat_local=bool(getattr(args, "uat_local", False) or getattr(args, "local", False)),
                    uat_profile=getattr(args, "uat_profile", "release") or "release",
                )
            except ReleaseRunnerError as exc:
                return _emit_err(str(exc), code=1, payload=exc.result or {"status": "failed", "ok": False})
            except ValueError as exc:
                return _emit_err(str(exc), code=2)
            if res.get("status") != "dry_run":
                _record_release_shield_event(
                    action="ship",
                    rel_key=str(res.get("release_key") or rel_key or ""),
                    tokens_saved=6_500,
                    t0=t0,
                )

            if is_json:
                print(json.dumps(res, indent=2))
            else:
                mode = "DRY-RUN" if res["status"] == "dry_run" else res["status"].upper()
                print(f"Release Ship [{mode}] `{res['release_key']}`")
                for st in res.get("steps", []):
                    print(f"  - {st.get('stage')}: {', '.join(st.get('commands') or ['check'])}")
            return 0

        if action in ("draft", "update-site"):
            rel_key = target_arg or (get_active_release() or {}).get("release_key")
            if not rel_key:
                return _emit_err(f"Usage: body release {action} <release-key>", code=2)
            try:
                import inspect

                if sys.modules.get("whole_body_compute.release_ai", True) is None:
                    raise ImportError("whole_body_compute.release_ai is unavailable")
                from whole_body_compute import release_ai  # type: ignore[attr-defined]
            except ImportError:
                return _emit_err(
                    "Local AI release assistant (`release_ai.py`) is not available in this build.",
                    code=1,
                    payload={"status": "unavailable"},
                )
            fn_name = (
                "draft_release_notes_with_local_llm"
                if action == "draft"
                else "update_site_for_release"
            )
            fn = getattr(release_ai, fn_name, None)
            if fn is None:
                return _emit_err(f"{fn_name} is not available.", code=1, payload={"status": "unavailable"})
            candidate_kwargs = {
                "instruction": getattr(args, "instruction", None),
                "model": getattr(args, "model", None),
                "apply": bool(getattr(args, "apply", False)),
            }
            sig = inspect.signature(fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            call_kwargs = {
                k: v
                for k, v in candidate_kwargs.items()
                if v is not None and (has_var_kw or k in sig.parameters)
            }
            t0 = time.perf_counter()
            try:
                res = fn(rel_key, **call_kwargs)
            except (ValueError, RuntimeError) as exc:
                return _emit_err(str(exc), code=1)
            _record_release_shield_event(
                action=action,
                rel_key=str(rel_key or ""),
                tokens_saved=3_500,
                t0=t0,
            )
            if is_json:
                print(json.dumps(res if isinstance(res, dict) else {"result": res}, indent=2))
            else:
                print(res.get("notes_md") or res.get("summary") or json.dumps(res, indent=2) if isinstance(res, dict) else str(res))
            return 0

        rels = list_releases(
            status=getattr(args, "release_status", None),
            channel=getattr(args, "channel", None),
        )
        act = get_active_release()
        act_key = act.get("release_key") if isinstance(act, dict) else None
        if is_json:
            print(json.dumps({"active": act, "releases": rels}, indent=2))
        else:
            print("\n" + format_releases_table(rels, active_key=act_key) + "\n")
        return 0
    return None
