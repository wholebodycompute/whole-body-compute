"""Partners, MeMo v1 recall, subagent-stats, and Obsidian bridge handlers."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def handle_partners_command(args: argparse.Namespace) -> int:
    """Execute `body partners` (share card, local slug profile, batch payout export & settlement)."""
    from pathlib import Path

    from whole_body_compute.partners import (
        OFFER_HEADLINE,
        PARTNER_SITE_URL,
        _atomic_write_private,
        fetch_admin_payouts,
        format_admin_payouts_table,
        format_partner_share_card,
        load_partner_profile,
        mark_admin_payouts_paid,
        open_partner_portal,
        render_paypal_mass_payout_csv,
        render_wise_batch_csv,
        save_partner_profile,
    )

    is_json = bool(getattr(args, "json", False))
    set_slug = getattr(args, "set_slug", None)
    do_open = bool(getattr(args, "open", False))
    do_payouts = bool(getattr(args, "payouts", False))
    do_mark_paid = bool(getattr(args, "mark_paid", False))
    set_w9 = getattr(args, "set_w9", None)
    api_url = getattr(args, "api_url", None)
    admin_token = getattr(args, "admin_token", None)

    if set_slug:
        try:
            profile = save_partner_profile(str(set_slug))
        except ValueError as exc:
            if is_json:
                print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return 2
        except (RuntimeError, OSError) as exc:
            if is_json:
                print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return 1

        open_res = open_partner_portal(slug=profile["slug"]) if do_open else None
        if is_json:
            payload: dict[str, Any] = {"status": "ok", "profile": profile}
            if open_res is not None:
                payload["browser"] = open_res
            print(json.dumps(payload, indent=2))
        else:
            print(f"Saved partner handle `@{profile['slug']}` (0600).")
            print("\n" + format_partner_share_card(profile=profile) + "\n")
            if open_res and open_res.get("opened"):
                print(f"Opened {open_res['url']} in your browser.\n")
        return 0

    if do_payouts:
        try:
            data = fetch_admin_payouts(
                api_url=api_url,
                admin_token=admin_token,
                from_json=getattr(args, "from_json", None),
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            if is_json:
                print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return 1

        req_fmt = str(getattr(args, "format", "table") or "table").strip().lower()
        fmt = "json" if (is_json and req_fmt == "table") else req_fmt
        batch_id = getattr(args, "batch_id", None)

        if fmt == "paypal":
            rendered = render_paypal_mass_payout_csv(data, batch_id=batch_id)
        elif fmt == "wise":
            rendered = render_wise_batch_csv(data, batch_id=batch_id)
        elif fmt == "json":
            rendered = json.dumps(data, indent=2) + "\n"
        else:
            rendered = format_admin_payouts_table(data) + "\n"

        out_arg = getattr(args, "out", None)
        if out_arg:
            out_path = Path(str(out_arg)).expanduser()
            try:
                _atomic_write_private(out_path, rendered)
            except (ValueError, RuntimeError, OSError) as exc:
                if is_json:
                    print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
                else:
                    print(f"Error: {exc}", file=sys.stderr)
                return 1
            if is_json:
                print(
                    json.dumps(
                        {
                            "status": "ok",
                            "format": fmt,
                            "out": str(out_path),
                            "batch_id": data.get("batch_id"),
                            "cash_payable_count": len(data.get("cash_payable", [])),
                            "summary": data.get("summary", {}),
                        },
                        indent=2,
                    )
                )
            else:
                print(
                    f"Wrote {fmt} payout export ({len(data.get('cash_payable', []))} cash payout(s)) -> {out_path}"
                )
            return 0

        print(rendered, end="")
        return 0

    if do_mark_paid or set_w9:
        raw_slugs = getattr(args, "slugs", None)
        slug_list = [s.strip() for s in str(raw_slugs).split(",") if s.strip()] if raw_slugs else None
        try:
            res = mark_admin_payouts_paid(
                slugs=slug_list,
                batch_id=getattr(args, "batch_id", None),
                set_w9=str(set_w9) if set_w9 else None,
                api_url=api_url,
                admin_token=admin_token,
                settle=bool(do_mark_paid),
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            if is_json:
                print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return 1

        if is_json:
            print(json.dumps(res, indent=2))
        elif set_w9 and not do_mark_paid:
            print(f"Updated W-9 status for partner '{set_w9}': {json.dumps(res)}")
        else:
            print(
                f"Settled partner payout batch (batch_id={getattr(args, 'batch_id', None) or 'auto'}): "
                f"{json.dumps(res)}"
            )
        return 0

    try:
        profile = load_partner_profile()
        open_res = open_partner_portal(slug=profile.get("slug")) if do_open else None
    except (ValueError, RuntimeError, OSError) as exc:
        if is_json:
            print(json.dumps({"status": "error", "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1
    if is_json:
        payload = {
            "status": "ok",
            "offer": OFFER_HEADLINE,
            "claim_url": PARTNER_SITE_URL,
            "profile": profile,
        }
        if open_res is not None:
            payload["browser"] = open_res
        print(json.dumps(payload, indent=2))
    else:
        print("\n" + format_partner_share_card(profile=profile) + "\n")
        if open_res and open_res.get("opened"):
            print(f"Opened {open_res['url']} in your browser.\n")
    return 0


def cmd_memo(args: argparse.Namespace) -> int:
    """Delegate `body memo <action>` to the MeMo v1 recall CLI (`run_memo_cli`)."""
    try:
        from whole_body_compute.memory.memo_recall import run_memo_cli
    except ImportError:
        msg = (
            "MeMo v1 weight-native recall (`body memo`) is not bundled in the Open-Core Community build. "
            "Upgrade to Whole Body Compute Pro at https://wholebodycompute.com/pricing."
        )
        if getattr(args, "json", False):
            print(json.dumps({"status": "unavailable", "command": "memo", "message": msg}, indent=2))
        else:
            print(msg)
        return 0

    memo_argv: list[str] = []
    if getattr(args, "socket_path", None) is not None:
        memo_argv.extend(["--socket", str(args.socket_path)])
    if getattr(args, "adapters_dir", None) is not None:
        memo_argv.extend(["--adapters-dir", str(args.adapters_dir)])
    if getattr(args, "idle_ttl_sec", None) is not None:
        memo_argv.extend(["--idle-ttl", str(args.idle_ttl_sec)])

    action = str(getattr(args, "memo_action", "") or "")
    if not action:
        return 2
    memo_argv.append(action)

    if action == "ask":
        memo_argv.append(str(args.question))
        mode = getattr(args, "mode", None)
        if mode is not None:
            memo_argv.extend(["--mode", str(mode)])
        if getattr(args, "db_path", None) is not None:
            memo_argv.extend(["--db-path", str(args.db_path)])
        if getattr(args, "top_k", None) is not None:
            memo_argv.extend(["--top-k", str(args.top_k)])
        batch = list(getattr(args, "batch", None) or [])
        if batch:
            memo_argv.append("--batch")
            memo_argv.extend(str(q) for q in batch)
        if getattr(args, "cold", False):
            memo_argv.append("--cold")
        if getattr(args, "max_tokens", None) is not None:
            memo_argv.extend(["--max-tokens", str(args.max_tokens)])
    elif action == "sync":
        if getattr(args, "corpus_dir", None) is not None:
            memo_argv.extend(["--corpus-dir", str(args.corpus_dir)])
        if getattr(args, "db_path", None) is not None:
            memo_argv.extend(["--db-path", str(args.db_path)])

    if getattr(args, "json", False):
        memo_argv.append("--json")

    return int(run_memo_cli(memo_argv))


def cmd_subagent_stats(args: argparse.Namespace) -> int:
    """Display subagent context-offload & snowball token savings statistics."""
    try:
        from whole_body_compute.subagent_stats import (
            format_subagent_stats_table,
            get_subagent_stats,
        )
    except ImportError:
        msg = (
            "Subagent snowball telemetry (`body subagent-stats`) is not bundled in the Open-Core Community build. "
            "Use `body savings` or `body audit-spend` for Community token metrics."
        )
        if getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "status": "unavailable",
                        "command": "subagent-stats",
                        "message": msg,
                    },
                    indent=2,
                )
            )
        else:
            print(msg)
        return 0

    days: int | None = None if getattr(args, "all", False) else int(getattr(args, "days", 30))
    stats = get_subagent_stats(days=days)
    if getattr(args, "json", False):
        print(json.dumps(stats, indent=2))
    else:
        print("\n" + format_subagent_stats_table(stats) + "\n")
    return 0


def cmd_obsidian(args: argparse.Namespace) -> int:
    """Handle `body obsidian <install|sync|status|benchmark>`."""
    import importlib.util
    from pathlib import Path

    try:
        from whole_body_compute.integrations.obsidian import (
            get_or_create_obsidian_bridge_token,
            get_primary_vault,
            install_plugin_to_vault,
            is_plugin_installed,
        )
        from whole_body_compute.integrations.obsidian_memory_bridge import (
            ObsidianMemoryBridge,
        )
    except ImportError as exc:
        raise NotImplementedError("Obsidian two-way memory bridge requires Whole Body Compute Pro.") from exc

    action = str(getattr(args, "obsidian_action", "status") or "status").strip().lower()
    is_json = bool(getattr(args, "json", False))
    mirror_folder = str(getattr(args, "mirror_folder", "WBC Memory") or "WBC Memory")
    vault_arg = getattr(args, "vault", None)
    vault = Path(vault_arg).expanduser().resolve() if vault_arg else get_primary_vault()

    if action == "install":
        if vault is None:
            err = {"status": "error", "error": "No Obsidian vault found. Pass --vault <path>."}
            if is_json:
                print(json.dumps(err, indent=2))
            else:
                print(f"Error: {err['error']}", file=sys.stderr)
            return 1
        try:
            install_plugin_to_vault(vault)
        except FileNotFoundError as exc:
            err = {"status": "error", "vault_path": str(vault), "error": str(exc)}
            if is_json:
                print(json.dumps(err, indent=2))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return 1
        write_proj = bool(getattr(args, "project", False))
        bridge = ObsidianMemoryBridge(vault_path=vault, mirror_folder=mirror_folder)
        proj = bridge.project_memories_to_vault(write_files=write_proj)
        payload = {
            "status": "ok",
            "action": "install",
            "vault_path": str(vault),
            "plugin_installed": True,
            "bridge_token_ready": bool(get_or_create_obsidian_bridge_token()),
            "projection": proj,
        }
        if is_json:
            print(json.dumps(payload, indent=2))
        else:
            if write_proj:
                print(
                    f"✓ Installed wbc-memory plugin into {vault}/.obsidian/plugins/wbc-memory\n"
                    f"  Projected {proj.get('projected_count', 0)} memories -> {proj.get('hub_path')}"
                )
            else:
                print(
                    f"✓ Installed wbc-memory plugin into {vault}/.obsidian/plugins/wbc-memory\n"
                    f"  Ready with {proj.get('projected_count', 0)} human memories (vault untouched; pass --project or click 'Sync & Project to Graph' for mirror notes)"
                )
        return 0

    if action == "sync":
        if vault is None or not vault.is_dir():
            err = {"status": "error", "error": "No valid Obsidian vault found. Pass --vault <path>."}
            if is_json:
                print(json.dumps(err, indent=2))
            else:
                print(f"Error: {err['error']}", file=sys.stderr)
            return 1
        write_proj = bool(getattr(args, "project", False))
        bridge = ObsidianMemoryBridge(vault_path=vault, mirror_folder=mirror_folder)
        indexed_chunks = bridge.vault_index.index_vault(vault)
        proj = bridge.project_memories_to_vault(write_files=write_proj)
        payload = {
            "status": "ok",
            "action": "sync",
            "vault_path": str(vault),
            "indexed_chunks": indexed_chunks,
            "projection": proj,
        }
        if is_json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"✓ Synced Obsidian vault '{vault.name}': indexed {indexed_chunks} chunk(s), "
                f"projected {proj.get('projected_count', 0)} memories ({proj.get('written_count', 0)} written)."
            )
        return 0

    if action == "benchmark":
        _resolved = Path(__file__).resolve()
        _repo_root = next(
            (p for p in _resolved.parents if (p / "pyproject.toml").is_file()),
            _resolved.parents[4],
        )
        bench_candidates = [
            Path.cwd() / "benchmarks" / "obsidian_vs_wbc_memory_benchmark.py",
            _repo_root / "benchmarks" / "obsidian_vs_wbc_memory_benchmark.py",
        ]
        bench_path = next((p for p in bench_candidates if p.is_file()), None)
        if bench_path is None:
            res = {
                "status": "unavailable",
                "action": "benchmark",
                "message": "Benchmark script benchmarks/obsidian_vs_wbc_memory_benchmark.py is not present.",
            }
            if is_json:
                print(json.dumps(res, indent=2))
            else:
                print(res["message"])
            return 0

        spec = importlib.util.spec_from_file_location("obsidian_vs_wbc_memory_benchmark", bench_path)
        if spec is None or spec.loader is None:
            print("Failed to load benchmark module.", file=sys.stderr)
            return 1
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        run_fn = getattr(mod, "main", None) or getattr(mod, "run_benchmark", None)
        if callable(run_fn):
            bench_argv: list[str] = []
            if vault_arg and vault is not None and vault.is_dir():
                bench_argv.extend(["--skip-synth", "--private-vault", str(vault)])
            try:
                rc = run_fn(bench_argv)
                return int(rc) if isinstance(rc, int) else 0
            except TypeError:
                out = run_fn()
                if is_json and isinstance(out, dict):
                    print(json.dumps(out, indent=2))
                return 0
        print("Benchmark script loaded without a callable main()/run_benchmark().")
        return 0

    # Default: status
    bridge = ObsidianMemoryBridge(vault_path=vault, mirror_folder=mirror_folder)
    st = bridge.get_status()
    installed = bool(vault is not None and vault.is_dir() and is_plugin_installed(vault))
    payload = {
        "status": "ok",
        "action": "status",
        "vault_path": str(vault) if vault is not None else None,
        "plugin_installed": installed,
        "indexed_chunks": st["vault_chunks"],
        "dot_memory_count": st["total_memories"],
        "pinned_count": st["pinned_count"],
        "mirror_folder": st["mirror_folder"],
        "version": st["version"],
    }
    if is_json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Obsidian Bridge Status (v{st['version']})\n"
            f"  Vault:            {payload['vault_path'] or '(none)'}\n"
            f"  Plugin installed: {'yes' if installed else 'no'}\n"
            f"  Indexed chunks:   {st['vault_chunks']}\n"
            f"  DotMemory facts:  {st['total_memories']} (pinned: {st['pinned_count']})\n"
            f"  Mirror folder:    {st['mirror_folder']}"
        )
    return 0
