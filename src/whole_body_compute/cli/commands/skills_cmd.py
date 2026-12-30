"""Agent skill token audit, security scan, and install commands."""

from __future__ import annotations

import argparse
import json
from typing import Any


def dispatch_skills(cmd: str, args: argparse.Namespace) -> int | None:
    if cmd in ("skills", "skill"):
        from whole_body_compute.skills_telemetry import (
            audit_skills,
            format_skills_audit_table,
            get_skill_profile_status,
            list_archived_skills,
            prune_mcp_servers,
            prune_skills,
            restore_mcp_server,
            restore_skill,
            set_skill_profile,
        )

        action = getattr(args, "action", "audit") or "audit"
        targets = getattr(args, "targets", None) or []
        is_json = bool(getattr(args, "json", False))

        if action == "export":
            from whole_body_compute.integrations.pal_skill_exporter import (
                export_recipe_as_skill_bundle,
            )

            if not targets:
                if is_json:
                    print(json.dumps({"error": "Specify a recipe YAML path or name to export"}, indent=2))
                else:
                    print("Usage: body skills export <recipe_yaml_or_name> [--output-dir .agents/skills] [--dry-run]")
                return 1

            try:
                res = export_recipe_as_skill_bundle(
                    recipe_or_path=targets[0],
                    output_root=getattr(args, "output_dir", None),
                    zip_bundle=not bool(getattr(args, "no_zip", False)),
                    dry_run=bool(getattr(args, "dry_run", False)),
                )
            except Exception as exc:  # noqa: BLE001
                if is_json:
                    print(json.dumps({"exported": False, "error": str(exc)}, indent=2))
                else:
                    print(f"[FAIL] Skill export failed: {exc}")
                return 1

            if is_json:
                print(json.dumps(res, indent=2))
            elif res.get("exported"):
                port = res["portability"]
                print(
                    f"[OK] Exported portable skill `{res['skill_slug']}` "
                    f"({port['cloud_portable_steps']}/{port['total_steps']} cloud-portable steps) -> `{res['skill_dir']}`"
                )
                if res.get("zip_bundle_path"):
                    print(f"Claude Duet / Cloud Bot archive: `{res['zip_bundle_path']}`")
            else:
                port = res["portability"]
                print(
                    f"[Dry-Run Skill Preview: `{res['skill_slug']}` — "
                    f"{port['cloud_portable_steps']}/{port['total_steps']} cloud-portable steps, "
                    f"~${port['estimated_monthly_usd_saved']:.2f}/mo saved]"
                )
                if res.get("upgrade_nudge"):
                    print(f"  {res['upgrade_nudge']}")
            return 0

        if action == "prune":
            res = prune_skills(
                skill_names=targets or None,
                max_conversations=int(getattr(args, "max_convs", 0)),
                include_protected=bool(getattr(args, "include_protected", False)),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                mode = "[DRY-RUN] Would shelve" if res["dry_run"] else "Shelved"
                print(
                    f"\n{mode} {res['shelved_count']} dormant skills -> `{res['archive_dir']}` "
                    f"(reclaiming ~{res['tokens_saved_per_turn']:,} prompt tokens/turn, "
                    f"~{res['estimated_100_turn_token_savings']:,} tokens per 100 turns):"
                )
                for item in res["shelved"]:
                    print(
                        f"  • {item['name']:<26} [{item['source_label']}] "
                        f"(~{item['prompt_tokens_per_turn']} tok/turn)"
                    )
                if res["skipped_protected"]:
                    prot_names = ", ".join(x["name"] for x in res["skipped_protected"])
                    print(f"  Protected core skills kept active: {prot_names}")
                print("  Restore any skill anytime with: `body skills restore <name>` (or `all`)\n")
            return 0

        if action == "restore":
            if not targets:
                if is_json:
                    print(json.dumps({"error": "Specify skill name(s) or 'all' to restore"}, indent=2))
                else:
                    print("Usage: body skills restore <skill_name|all>")
                return 1
            results = [restore_skill(t) for t in targets]
            if is_json:
                print(json.dumps(results if len(results) > 1 else results[0], indent=2))
            else:
                for r in results:
                    if r.get("restored"):
                        if "items" in r:
                            print(f"[OK] Restored {r['restored_count']} archived skills:")
                            for sub in r["items"]:
                                print(f"  • {sub['skill_name']} -> `{sub['restored_to']}`")
                        else:
                            print(f"[OK] Restored `{r['skill_name']}` -> `{r['restored_to']}`")
                    else:
                        print(f"[FAIL] {r.get('error', 'Failed to restore skill')}")
            return 0 if all(r.get("restored") for r in results) else 1

        if action == "prune-mcp":
            res = prune_mcp_servers(
                server_names=targets or None,
                max_conversations=int(getattr(args, "max_convs", 0)),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                mode = "[DRY-RUN] Would shelve" if res["dry_run"] else "Shelved"
                print(
                    f"\n{mode} {res['shelved_count']} dormant MCP servers -> `{res['archive_dir']}` "
                    f"(reclaiming ~{res['turn0_tokens_saved_per_session']:,} Turn-0 tokens/session, "
                    f"~{res['quota_burn_saved_per_25_turn_session']:,} 5h-quota tokens/25-turn session):"
                )
                for item in res["shelved"]:
                    print(
                        f"  • {item['name']:<26} [{item['source']}] "
                        f"({item['tokens']:,} Turn-0 tok / ~{item['quota_burn_25_turns']:,} 25t-quota tok)"
                    )
                print("  Restore any MCP server anytime with: `body skills restore-mcp <name>` (or `all`)\n")
            return 0

        if action == "restore-mcp":
            if not targets:
                if is_json:
                    print(json.dumps({"error": "Specify MCP server name(s) or 'all' to restore"}, indent=2))
                else:
                    print("Usage: body skills restore-mcp <server_name|all>")
                return 1
            results = [restore_mcp_server(t) for t in targets]
            if is_json:
                print(json.dumps(results if len(results) > 1 else results[0], indent=2))
            else:
                for r in results:
                    if r.get("restored"):
                        if "items" in r:
                            print(f"[OK] Restored {r['restored_count']} archived MCP servers:")
                            for sub in r["items"]:
                                print(f"  • {sub['server_name']} -> `{sub.get('restored_schema_dir') or 'configs re-enabled'}`")
                        else:
                            print(f"[OK] Restored `{r['server_name']}` -> `{r.get('restored_schema_dir') or 'configs re-enabled'}`")
                    else:
                        print(f"[FAIL] {r.get('error', 'Failed to restore MCP server')}")
            return 0 if all(r.get("restored") for r in results) else 1

        if action == "archive":
            archived = list_archived_skills()
            if is_json:
                print(json.dumps({"archived_skills": archived}, indent=2))
            else:
                print(f"\n[Cold-Storage Skills Archive (`~/.gemini/config/skills_archive/`) — {len(archived)} skills]")
                for a in archived:
                    print(
                        f"  • {a['name']:<26} (from {a['source_label']}, saves ~{a['prompt_tokens_saved_per_turn']} tok/turn) "
                        f"-> `{a['original_skill_dir']}`"
                    )
                print()
            return 0

        if action == "vault":
            from whole_body_compute.skills_vault import (
                ROUTER_SKILL_NAME,
                SkillsVault,
                SkillVaultError,
            )

            vault_dir_arg = getattr(args, "vault_dir", None)
            skills_dirs_arg = getattr(args, "skills_dirs", None)
            vault = SkillsVault(vault_dir=vault_dir_arg, skills_dirs=skills_dirs_arg)
            sub = targets[0] if targets else ""
            sub_args = targets[1:] if len(targets) > 1 else []
            dry_run = bool(getattr(args, "dry_run", False))
            show_all = bool(getattr(args, "show_all", False))

            if sub == "init":
                res = vault.init()
                if is_json:
                    print(json.dumps(res, indent=2))
                else:
                    print(
                        f"[OK] SkillsVault initialized at `{res['vault_dir']}` "
                        f"(router ~{res['router_tokens']} tok, updated={res['router_updated']})"
                    )
                return 0

            if sub == "status":
                res = vault.status()
                if is_json:
                    print(json.dumps(res, indent=2))
                else:
                    print(
                        f"\n [SkillsVault] `{res['vault_dir']}` | "
                        f"shelved={res['shelved_count']}, active={res['active_count']}, "
                        f"Turn-0 saved ~{res['turn0_tokens_saved_per_turn']:,} tok/turn\n"
                    )
                    for s in res.get("shelved_skills", []):
                        print(
                            f"  • {s['skill_name']:<26} [{s['execution']}] "
                            f"({s['section_count']} sections, ~{s['prompt_tokens']} prompt tok)"
                        )
                    print()
                return 0

            if sub == "shelve":
                names = list(sub_args)
                if show_all and not names:
                    names = [
                        s["skill_name"]
                        for s in vault._scan_active_skills()
                        if s.get("skill_name") != ROUTER_SKILL_NAME
                    ]
                if not names:
                    if show_all:
                        empty_res = {
                            "dry_run": dry_run,
                            "vault_dir": str(vault.vault_dir),
                            "shelved_count": 0,
                            "planned_count": 0,
                            "items": [],
                        }
                        if is_json:
                            print(json.dumps(empty_res, indent=2))
                        else:
                            print("No active skills found to shelve.")
                        return 0
                    if is_json:
                        print(json.dumps({"error": "Specify skill name(s) or --all to shelve"}, indent=2))
                    else:
                        print("Usage: body skills vault shelve [<name>... | --all] [--dry-run]")
                    return 1

                if dry_run:
                    planned_items: list[dict[str, Any]] = []
                    for name in names:
                        try:
                            canon_name, src_dir = vault._resolve_skill_source_dir(name)
                            planned_items.append(
                                {
                                    "skill_name": canon_name,
                                    "source_path": str(src_dir),
                                    "dry_run": True,
                                    "would_shelve": True,
                                }
                            )
                        except SkillVaultError as exc:
                            if is_json:
                                print(json.dumps({"dry_run": True, "error": str(exc)}, indent=2))
                            else:
                                print(f"[FAIL] {exc}")
                            return 1
                    res = {
                        "dry_run": True,
                        "vault_dir": str(vault.vault_dir),
                        "planned_count": len(planned_items),
                        "shelved_count": 0,
                        "items": planned_items,
                    }
                    if is_json:
                        print(json.dumps(res, indent=2))
                    else:
                        print(f"[DRY-RUN] Would shelve {len(planned_items)} skill(s) into `{vault.vault_dir}`:")
                        for it in planned_items:
                            print(f"  • {it['skill_name']} <- `{it['source_path']}`")
                    return 0

                shelved_items: list[dict[str, Any]] = []
                for name in names:
                    try:
                        shelved_items.append(vault.shelve(name))
                    except SkillVaultError as exc:
                        if is_json:
                            print(json.dumps({"shelved": False, "error": str(exc)}, indent=2))
                        else:
                            print(f"[FAIL] {exc}")
                        return 1
                if is_json:
                    payload: Any = (
                        shelved_items[0]
                        if len(shelved_items) == 1 and not show_all
                        else {
                            "dry_run": False,
                            "vault_dir": str(vault.vault_dir),
                            "shelved_count": len(shelved_items),
                            "items": shelved_items,
                        }
                    )
                    print(json.dumps(payload, indent=2))
                else:
                    for it in shelved_items:
                        print(
                            f"Shelved `{it['skill_name']}` ({it['section_count']} sections, "
                            f"saves ~{it['prompt_tokens']} prompt tok/turn) -> `{it['vault_path']}`"
                        )
                return 0

            if sub == "restore":
                restore_all = show_all or ("all" in sub_args)
                if restore_all:
                    names = [s["skill_name"] for s in vault.status().get("shelved_skills", [])]
                else:
                    names = list(sub_args)
                if not names:
                    if restore_all:
                        empty_restore = {"restored": True, "restored_count": 0, "items": []}
                        if is_json:
                            print(json.dumps(empty_restore, indent=2))
                        else:
                            print("No shelved skills in vault to restore.")
                        return 0
                    if is_json:
                        print(json.dumps({"error": "Specify skill name or 'all' / --all to restore"}, indent=2))
                    else:
                        print("Usage: body skills vault restore <name|--all|all>")
                    return 1
                restored_items: list[dict[str, Any]] = []
                for name in names:
                    try:
                        restored_items.append(vault.restore(name))
                    except SkillVaultError as exc:
                        if is_json:
                            print(json.dumps({"restored": False, "error": str(exc)}, indent=2))
                        else:
                            print(f"[FAIL] {exc}")
                        return 1
                if is_json:
                    payload = (
                        restored_items[0]
                        if len(restored_items) == 1 and not restore_all
                        else {
                            "restored": True,
                            "restored_count": len(restored_items),
                            "items": restored_items,
                        }
                    )
                    print(json.dumps(payload, indent=2))
                else:
                    for it in restored_items:
                        print(f"[OK] Restored `{it['skill_name']}` -> `{it['restored_to']}`")
                return 0

            if sub == "query":
                query_text = " ".join(sub_args).strip()
                if not query_text:
                    if is_json:
                        print(json.dumps({"error": "Specify query text for `body skills vault query`"}, indent=2))
                    else:
                        print('Usage: body skills vault query "<query>" [--top-k N] [--skill <name>]')
                    return 1
                top_k = max(1, int(getattr(args, "top_k", 5) or 5))
                skill_filter = getattr(args, "skill_filter", None)
                try:
                    matches = vault.query(query_text, skill_name=skill_filter, limit=top_k)
                except SkillVaultError as exc:
                    if is_json:
                        print(json.dumps({"error": str(exc)}, indent=2))
                    else:
                        print(f"[FAIL] {exc}")
                    return 1
                if is_json:
                    print(json.dumps({"query": query_text, "count": len(matches), "matches": matches}, indent=2))
                else:
                    print(f"\nSkillsVault FTS5 query ({len(matches)} match(es)):\n")
                    for m in matches:
                        print(
                            f"  • [{m['skill_name']}] {m['heading']} "
                            f"(L{m['line_start']}-{m['line_end']}, ~{m['token_estimate']} tok)"
                        )
                        if m.get("snippet"):
                            print(f"    {m['snippet']}")
                    print()
                return 0

            msg = "Usage: body skills vault <init|shelve|restore|query|status> [options]"
            if is_json:
                print(json.dumps({"error": msg}, indent=2))
            else:
                print(msg)
            return 1

        if action == "run":
            from whole_body_compute.skills_vault import (
                DEFAULT_MAX_RECEIPT_TOKENS,
                SkillRunReceipt,
                SkillsVault,
                SkillVaultError,
                _clamp_receipt_to_budget,
                _validate_skill_name,
                estimate_tokens,
                parse_skill_frontmatter_text,
                split_markdown_sections,
            )

            if not targets:
                msg = 'Usage: body skills run <name> --goal "..." [--mode auto|local|slice|frontier]'
                if is_json:
                    print(json.dumps({"error": msg}, indent=2))
                else:
                    print(msg)
                return 1

            skill_name = targets[0]
            goal = (getattr(args, "goal", None) or "").strip()
            if not goal:
                msg = 'Specify --goal "..." for `body skills run`'
                if is_json:
                    print(json.dumps({"error": msg}, indent=2))
                else:
                    print(msg)
                return 1

            requested_mode = str(getattr(args, "mode", "auto") or "auto").lower()
            dry_run = bool(getattr(args, "dry_run", False))
            vault = SkillsVault(
                vault_dir=getattr(args, "vault_dir", None),
                skills_dirs=getattr(args, "skills_dirs", None),
            )
            try:
                if requested_mode == "auto":
                    receipt = vault.run_skill(skill_name, goal=goal, dry_run=dry_run)
                else:
                    skill_dir, is_shelved = vault._locate_skill_for_run(skill_name)
                    skill_md = skill_dir / "SKILL.md"
                    skill_text = skill_md.read_text(encoding="utf-8", errors="replace")
                    fm = parse_skill_frontmatter_text(skill_text, fallback_name=skill_name)
                    canon_name = _validate_skill_name(fm.name or skill_name)
                    if fm.execution == requested_mode:
                        receipt = vault.run_skill(skill_name, goal=goal, dry_run=dry_run)
                    else:
                        full_tokens = estimate_tokens(skill_text)
                        matched_sections = (
                            vault.query(goal, skill_name=canon_name, limit=2) if is_shelved else []
                        )
                        if not matched_sections:
                            all_secs = split_markdown_sections(
                                skill_text, skill_name=canon_name, execution=requested_mode
                            )
                            matched_sections = vault._rank_unindexed_sections(all_secs, goal, limit=2)
                        sections_used = [
                            f"{sec['heading']} (L{sec['line_start']}-{sec['line_end']})"
                            for sec in matched_sections
                        ]
                        section_text = "\n\n".join(
                            str(sec.get("content") or "") for sec in matched_sections
                        ).strip()
                        status = "ok"
                        executor_used = "fts5_slicer"
                        if requested_mode == "slice":
                            summary = section_text or fm.description or f"Sliced {canon_name} for {goal}"
                        elif requested_mode == "frontier":
                            top_span = sections_used[0] if sections_used else "L1"
                            summary = (
                                f"Frontier skill `{canon_name}`: read {skill_md} [{top_span}] "
                                f"only for goal '{goal[:60]}'."
                            )
                            executor_used = "frontier_pointer"
                        else:
                            if dry_run:
                                status = "dry_run"
                                executor_used = "dry_run"
                                summary = f"[dry-run] Would execute local skill `{canon_name}`."
                            else:
                                prompt = (
                                    f"Skill: {canon_name}\nGoal: {goal}\n"
                                    f"Instructions:\n{section_text[:1800]}\n\n"
                                    "Return a concise 1-2 sentence execution summary."
                                )
                                metal_res = vault._invoke_local_metal(prompt)
                                if metal_res is not None:
                                    summary, executor_used = metal_res
                                else:
                                    status = "ok_fallback"
                                    executor_used = "deterministic_offline"
                                    summary = section_text or fm.description or f"Local skill {canon_name} ready."
                        raw_receipt = SkillRunReceipt(
                            status=status,
                            skill_name=canon_name,
                            execution_mode=requested_mode,
                            goal=goal,
                            summary=summary,
                            sections_used=sections_used,
                            tokens_returned=0,
                            tokens_saved=0,
                            executor_used=executor_used,
                            skill_path=str(skill_md),
                        ).to_dict()
                        receipt = _clamp_receipt_to_budget(
                            raw_receipt,
                            full_tokens=full_tokens,
                            max_receipt_tokens=DEFAULT_MAX_RECEIPT_TOKENS,
                        )
            except SkillVaultError as exc:
                if is_json:
                    print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
                else:
                    print(f"[FAIL] {exc}")
                return 1

            if is_json:
                print(json.dumps(receipt, indent=2))
            else:
                print(
                    f"\n[{receipt['skill_name']}] mode={receipt['execution_mode']} "
                    f"executor={receipt['executor_used']} "
                    f"(~{receipt['tokens_returned']} tok returned, ~{receipt['tokens_saved']} saved)\n"
                    f"  {receipt['summary']}\n"
                )
            return 0

        if action == "profile":
            dry_run = bool(getattr(args, "dry_run", False))
            if not targets:
                status = get_skill_profile_status()
                if is_json:
                    print(json.dumps(status, indent=2))
                else:
                    print(
                        f"\n [Skill Profile] active={status['active_profile']} | "
                        f"available={', '.join(status['available_profiles'])}"
                    )
                    print(
                        f"  Non-coding skills: {len(status['active_non_coding'])} active, "
                        f"{len(status['shelved_non_coding'])} shelved"
                    )
                    print("  Usage: body skills profile <code|studio|all> [--dry-run]\n")
                return 0

            res = set_skill_profile(targets[0], dry_run=dry_run)
            if not res.get("ok"):
                if is_json:
                    print(json.dumps(res, indent=2))
                else:
                    print(f"[FAIL] {res.get('error', 'Failed to switch skill profile')}")
                return 1
            if is_json:
                print(json.dumps(res, indent=2))
            elif res["profile"] == "code":
                mode = "[DRY-RUN] Would shelve" if res["dry_run"] else "Shelved"
                print(
                    f"\n{mode} {res['shelved_count']} non-coding skill(s) for `code` profile "
                    f"(~{res['tokens_saved_per_turn']:,} tok/turn saved) -> `{res['archive_dir']}`"
                )
                for item in res["shelved"]:
                    print(f"  • {item['name']} (~{item['prompt_tokens_per_turn']} tok/turn)")
                print("  Restore anytime with: `body skills profile studio` or `body skills profile all`\n")
            else:
                mode = "[DRY-RUN] Would restore" if res["dry_run"] else "[OK] Restored"
                print(f"\n{mode} {res['restored_count']} skill(s) for `{res['profile']}` profile:")
                for item in res["restored"]:
                    print(f"  • {item['skill_name']} -> `{item.get('restored_to', '')}`")
                print()
            return 0

        report = audit_skills()
        if is_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_skills_audit_table(report, show_all=bool(getattr(args, "show_all", False))))
        return 0
    return None
