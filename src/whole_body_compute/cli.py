"""
Whole Body Compute CLI (`body` / `wbc`)
Unified entrypoint for the 5-Organ Sovereign Agent Runtime.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from whole_body_compute.cli_parser import SINGLE_ORGAN_DISPATCH

from whole_body_compute.cli_handlers import (
    cmd_checkpoint,
    cmd_commit,
    cmd_immune,
    cmd_implement,
    cmd_loop,
    cmd_subagent_stats,
    dispatch_organ_and_cognitive_command,
    render_pro_upgrade_card,
)

_LAZY_DOCTOR_ATTRS = frozenset(
    {
        "check_10_organs",
        "exercise_10_organ_reflex_loop",
        "format_organ_doctor_table",
        "format_reflex_exercise_table",
    }
)
_LAZY_PARSER_ATTRS = {
    "SINGLE_ORGAN_DISPATCH": "SINGLE_ORGAN_DISPATCH",
    "_raw_build_parser": "build_parser",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_DOCTOR_ATTRS:
        doc_mod = importlib.import_module("whole_body_compute.doctor")
        val = getattr(doc_mod, name)
        globals()[name] = val
        return val
    if name in _LAZY_PARSER_ATTRS:
        parser_mod = importlib.import_module("whole_body_compute.cli_parser")
        val = getattr(parser_mod, _LAZY_PARSER_ATTRS[name])
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["SINGLE_ORGAN_DISPATCH", "build_parser", "cmd_immune", "main", "setup_parser"]


def _ensure_savings_gaps_flags(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register `--gaps` and `--hours` on the `savings` subparser if not already present."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            p_sav = action.choices.get("savings")
            if p_sav is not None and "--gaps" not in p_sav._option_string_actions:
                p_sav.add_argument(
                    "--gaps",
                    action="store_true",
                    help="Mine shield coverage gaps from immune_audit.jsonl and reflex_gates.sqlite",
                )
                p_sav.add_argument(
                    "--hours",
                    type=float,
                    default=None,
                    help="Lookback window in hours (for `body savings` or `--gaps`, default 5.0 with `--gaps`)",
                )
            if p_sav is not None and "--record-workflow" not in p_sav._option_string_actions:
                p_sav.add_argument(
                    "--record-workflow",
                    dest="record_workflow",
                    default=None,
                    metavar="NAME",
                    help="Record a deterministic / compiled workflow run into `body savings` (separate from Shield totals)",
                )
                p_sav.add_argument(
                    "--wf-source",
                    dest="wf_source",
                    default="script",
                    help="Workflow source tag for `--record-workflow` (e.g. script, pal, ci; default: script)",
                )
                p_sav.add_argument(
                    "--steps",
                    type=int,
                    default=1,
                    help="Steps/gates executed for `--record-workflow` (default: 1)",
                )
                p_sav.add_argument(
                    "--ui-ops",
                    dest="ui_ops",
                    type=int,
                    default=0,
                    help="UI observation/actuation ops for `--record-workflow` (default: 0)",
                )
                p_sav.add_argument(
                    "--elapsed",
                    type=float,
                    default=0.0,
                    help="Actual wall-clock seconds for `--record-workflow` (default: 0.0)",
                )
                p_sav.add_argument(
                    "--baseline-tokens",
                    dest="baseline_tokens",
                    type=int,
                    default=None,
                    help="Optional recorded exact baseline tokens avoided for `--record-workflow`",
                )
                p_sav.add_argument(
                    "--baseline-sec",
                    dest="baseline_sec",
                    type=float,
                    default=None,
                    help="Optional recorded exact baseline wall-clock seconds for `--record-workflow`",
                )
                p_sav.add_argument(
                    "--wf-failed",
                    dest="wf_failed",
                    action="store_true",
                    help="Mark the `--record-workflow` run as failed",
                )
                p_sav.add_argument(
                    "--wf-notes",
                    dest="wf_notes",
                    default="",
                    help="Optional short notes for `--record-workflow`",
                )
            break
    return parser


def _ensure_subagent_stats_command(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the `subagent-stats` subparser if not already present."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            if "subagent-stats" not in action.choices:
                p_sub = action.add_parser(
                    "subagent-stats",
                    help="Show subagent context-offload and cumulative snowball token savings",
                )
                p_sub.add_argument(
                    "--days",
                    type=int,
                    default=30,
                    help="Lookback window in days (default: 30)",
                )
                p_sub.add_argument(
                    "--all",
                    action="store_true",
                    help="Include all historical subagent runs (ignores --days)",
                )
                p_sub.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit machine-readable JSON output",
                )
            break
    return parser


def _ensure_begin_hermes_flags(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register `--hermes`, `--no-hermes`, and `--hermes-profile` on the `begin` subparser."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            p_beg = action.choices.get("begin")
            if p_beg is not None and "--hermes" not in p_beg._option_string_actions:
                p_beg.add_argument(
                    "--hermes",
                    action="store_true",
                    default=None,
                    dest="hermes",
                    help="Configure Hermes Agent (~/.hermes) integration standalone (hook, allowlist, wbc-shield plugin, MCP)",
                )
                p_beg.add_argument(
                    "--no-hermes",
                    action="store_false",
                    dest="hermes",
                    help="Skip auto-detecting and wiring ~/.hermes during `body begin`",
                )
                p_beg.add_argument(
                    "--hermes-profile",
                    type=str,
                    default=None,
                    dest="hermes_profile",
                    help="Target Hermes profile name (e.g. engineering) for config.yaml",
                )
            break
    return parser


def _add_pilot_connect_flags(
    subparser: argparse.ArgumentParser,
    *,
    include_hermes_extras: bool = False,
) -> None:
    """Register shared flags for `body connect <all|opencode|pi|omp|openclaw|amp|fx>`."""
    subparser.add_argument(
        "--local-metal",
        action="store_true",
        dest="local_metal",
        help="Also wire $0.00 local Apple Silicon Metal endpoint (:9379/v1 MLX or :11434/v1 Ollama)",
    )
    subparser.add_argument(
        "--local-model",
        type=str,
        default=None,
        dest="local_model",
        metavar="MODEL",
        help="Override local model name (default: body-coder-mlx or probed /models id)",
    )
    subparser.add_argument(
        "--local-base-url",
        type=str,
        default=None,
        dest="local_base_url",
        metavar="URL",
        help="Override local OpenAI-compatible base URL (default: http://127.0.0.1:9379/v1)",
    )
    subparser.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="Preview planned changes without writing files, backups, or LaunchAgents",
    )
    subparser.add_argument(
        "--status",
        action="store_true",
        dest="status",
        help="Read-only status report across targeted pilot harnesses",
    )
    subparser.add_argument(
        "--rollback",
        action="store_true",
        dest="rollback",
        help="Restore the latest timestamped .bak-* backup for each targeted config",
    )
    subparser.add_argument(
        "--create-missing",
        action="store_true",
        dest="create_missing",
        help="Create parent dirs and missing config files even if the harness is not yet detected",
    )
    subparser.add_argument(
        "--home-dir",
        type=str,
        default=None,
        dest="home_dir",
        metavar="PATH",
        help="Override home directory root (useful for isolated sandboxes/tests)",
    )
    subparser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    if include_hermes_extras:
        subparser.add_argument(
            "--local-first-profiles",
            type=str,
            default=None,
            dest="local_first_profiles",
            metavar="CSV",
            help="Comma-separated Hermes profiles to flip to local-first with cloud fallback",
        )
        subparser.add_argument(
            "--hermes-home",
            type=str,
            default=None,
            dest="hermes_home",
            metavar="PATH",
            help="Path to Hermes home directory (default: $HERMES_HOME or ~/.hermes)",
        )
        subparser.add_argument(
            "--restart",
            action="store_true",
            dest="restart",
            help="Gracefully restart ai.hermes.gateway after updating or rolling back configs",
        )
        subparser.add_argument(
            "--reset-baseline",
            action="store_true",
            dest="reset_baseline",
            help="Overwrite ~/.whole_body_compute/run/hermes_baseline.json with a fresh snapshot",
        )
        subparser.add_argument(
            "--tune",
            action="store_true",
            dest="tune",
            help="Analyze Hermes state.db spend cliff and tune compression.threshold_tokens",
        )
        subparser.add_argument(
            "--threshold-tokens",
            type=int,
            default=None,
            dest="threshold_tokens",
            metavar="N",
            help="Override empirical compression.threshold_tokens cap when --tune is set",
        )
        subparser.add_argument(
            "--wire-soul",
            action="store_true",
            dest="wire_soul",
            help="Idempotently append reversible local_scout recon rule to SOUL.md",
        )


def _ensure_connect_command(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register `body connect <all|hermes|opencode|pi|omp|openclaw|amp|fx> ...` subcommands."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            p_conn = action.choices.get("connect")
            if p_conn is None:
                p_conn = action.add_parser(
                    "connect",
                    help="Turn-key integration wiring for external agent harnesses (`all`, `hermes`, `opencode`, `pi`, `omp`, `openclaw`, `amp`, `fx`)",
                )
                connect_sub = p_conn.add_subparsers(dest="connect_target")
            else:
                connect_sub = next(
                    (a for a in p_conn._actions if isinstance(a, argparse._SubParsersAction)),
                    None,
                )
                if connect_sub is None:
                    connect_sub = p_conn.add_subparsers(dest="connect_target")

            if "hermes" not in connect_sub.choices:
                p_hermes = connect_sub.add_parser(
                    "hermes",
                    help="1-Command Fleet Shield for Hermes Agent (~/.hermes): wbc-shield, MCP, local-first routing, observer",
                )
                p_hermes.add_argument(
                    "--local-first-profiles",
                    type=str,
                    default=None,
                    dest="local_first_profiles",
                    metavar="CSV",
                    help="Comma-separated Hermes profiles to flip to local-first with cloud fallback (e.g. admin,finance,growth)",
                )
                p_hermes.add_argument(
                    "--local-model",
                    type=str,
                    default=None,
                    dest="local_model",
                    metavar="MODEL",
                    help="Override local model name for --local-first-profiles (default: auto-detected or qwen2.5:14b)",
                )
                p_hermes.add_argument(
                    "--local-base-url",
                    type=str,
                    default=None,
                    dest="local_base_url",
                    metavar="URL",
                    help="Override local OpenAI-compatible base URL (default: auto-detected :9379/v1 or :11434/v1)",
                )
                p_hermes.add_argument(
                    "--hermes-home",
                    type=str,
                    default=None,
                    dest="hermes_home",
                    metavar="PATH",
                    help="Path to Hermes home directory (default: $HERMES_HOME or ~/.hermes)",
                )
                p_hermes.add_argument(
                    "--local-metal",
                    action="store_true",
                    dest="local_metal",
                    help="Flip all discovered Hermes profiles to local-first while preserving cloud fallbacks",
                )
                p_hermes.add_argument(
                    "--create-missing",
                    action="store_true",
                    dest="create_missing",
                    help="Create missing config directories if absent",
                )
                p_hermes.add_argument(
                    "--home-dir",
                    type=str,
                    default=None,
                    dest="home_dir",
                    metavar="PATH",
                    help="Override home directory root (useful for isolated sandboxes/tests)",
                )
                p_hermes.add_argument(
                    "--dry-run",
                    action="store_true",
                    dest="dry_run",
                    help="Preview planned changes without writing files, backups, or LaunchAgents",
                )
                p_hermes.add_argument(
                    "--status",
                    action="store_true",
                    dest="status",
                    help="Read-only fleet status report (profiles, wbc-shield, MCP, local-first routing, observer)",
                )
                p_hermes.add_argument(
                    "--restart",
                    action="store_true",
                    dest="restart",
                    help="Gracefully restart ai.hermes.gateway after updating or rolling back configs",
                )
                p_hermes.add_argument(
                    "--rollback",
                    action="store_true",
                    dest="rollback",
                    help="Restore the latest timestamped .bak-* backup for each Hermes config",
                )
                p_hermes.add_argument(
                    "--reset-baseline",
                    action="store_true",
                    dest="reset_baseline",
                    help="Overwrite ~/.whole_body_compute/run/hermes_baseline.json with a fresh pre-rollout snapshot",
                )
                p_hermes.add_argument(
                    "--tune",
                    action="store_true",
                    dest="tune",
                    help="Analyze Hermes state.db spend cliff and tune compression.threshold_tokens on cloud-first profiles",
                )
                p_hermes.add_argument(
                    "--threshold-tokens",
                    type=int,
                    default=None,
                    dest="threshold_tokens",
                    metavar="N",
                    help="Override empirical compression.threshold_tokens cap when --tune is set (default: auto knee or 65000)",
                )
                p_hermes.add_argument(
                    "--wire-soul",
                    action="store_true",
                    dest="wire_soul",
                    help="Idempotently append reversible local_scout recon rule to SOUL.md (restored on --rollback)",
                )
                p_hermes.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit machine-readable JSON output",
                )

            if "all" not in connect_sub.choices:
                p_all = connect_sub.add_parser(
                    "all",
                    help="Wire wbc-local-agents MCP (+ optional --local-metal) across all detected pilot harnesses",
                )
                _add_pilot_connect_flags(p_all, include_hermes_extras=True)

            for pilot_slug, pilot_desc in (
                ("opencode", "Wire OpenCode (~/.config/opencode/opencode.json) MCP & optional --local-metal"),
                ("pi", "Wire Pi (~/.pi/agent/mcp.json & models.json) MCP & optional --local-metal"),
                ("omp", "Wire omp (~/.omp/agent/mcp.json & models.yml/.json) MCP & optional --local-metal"),
                ("openclaw", "Wire OpenClaw (~/.openclaw/openclaw.json) MCP & optional --local-metal"),
                ("amp", "Wire Amp (~/.config/amp/settings.json) wbc-local-agents MCP offload"),
                ("fx", "Wire Vercel fx (~/.fx/mcp.json) wbc-local-agents MCP offload"),
            ):
                if pilot_slug not in connect_sub.choices:
                    p_pilot = connect_sub.add_parser(pilot_slug, help=pilot_desc)
                    _add_pilot_connect_flags(p_pilot, include_hermes_extras=False)
            break
    return parser


def _cmd_connect(args: argparse.Namespace) -> int:
    """Dispatch `body connect <all|hermes|opencode|pi|omp|openclaw|amp|fx>`."""
    as_json = bool(getattr(args, "json", False))
    target = getattr(args, "connect_target", None)
    valid_targets = ("all", "hermes", "opencode", "pi", "omp", "openclaw", "amp", "fx")
    if target not in valid_targets:
        msg = (
            "Usage: body connect <all|hermes|opencode|pi|omp|openclaw|amp|fx> "
            "[--local-metal] [--local-model MODEL] [--local-base-url URL] "
            "[--dry-run] [--status] [--rollback] [--create-missing] [--home-dir PATH] [--json]"
        )
        if as_json:
            print(json.dumps({"ok": False, "error": msg}, indent=2))
        else:
            print(msg, file=sys.stderr)
        return 2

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


def _ensure_split_context_command(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register `body split-context` subcommand if not already present."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            if "split-context" not in action.choices:
                p_sc = action.add_parser(
                    "split-context",
                    help="Deterministically split an oversized CLAUDE.md / AGENTS.md into a <15 KB index + topic docs ($0.00)",
                )
                p_sc.add_argument(
                    "path",
                    type=str,
                    help="Path to oversized Markdown context file (e.g. apps/practice/CLAUDE.md)",
                )
                p_sc.add_argument(
                    "--out-dir",
                    type=str,
                    default=None,
                    dest="out_dir",
                    metavar="DIR",
                    help="Output directory for extracted section files (default: <parent>/docs/context)",
                )
                p_sc.add_argument(
                    "--max-kb",
                    type=float,
                    default=15.0,
                    dest="max_kb",
                    help="Target max size in KB before splitting (default: 15.0)",
                )
                p_sc.add_argument(
                    "--branch",
                    type=str,
                    default=None,
                    dest="branch",
                    metavar="NAME",
                    help="Create and switch to a clean git branch before writing files",
                )
                p_sc.add_argument(
                    "--dry-run",
                    action="store_true",
                    dest="dry_run",
                    help="Preview split plan and projected token savings without modifying files",
                )
                p_sc.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit machine-readable JSON output",
                )
            break
    return parser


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


def _ensure_support_bundle_command(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register `body support-bundle` subcommand if not already present."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            if "support-bundle" not in action.choices:
                p_sb = action.add_parser(
                    "support-bundle",
                    help="Create an opt-in, scrubbed 0600 Markdown + JSON diagnostic support bundle",
                )
                p_sb.add_argument(
                    "--out",
                    type=str,
                    default=None,
                    dest="out",
                    metavar="PATH",
                    help="Output path (.md or .json; companion file written alongside). Defaults to ~/.whole_body_compute/run/support-bundle-YYYYMMDD-HHMM.md",
                )
                p_sb.add_argument(
                    "--anonymize-paths",
                    action="store_true",
                    dest="anonymize_paths",
                    help="Hash private directory/repo segments while preserving file class/extension",
                )
                p_sb.add_argument(
                    "--days",
                    type=int,
                    default=1,
                    help="Lookback window in days for Claude Code digest and savings (default: 1)",
                )
                p_sb.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit machine-readable JSON summary to stdout in addition to writing files",
                )
                p_sb.add_argument(
                    "--send",
                    action="store_true",
                    help="Send scrubbed diagnostic bundle directly to Whole Body Compute support intake",
                )
                p_sb.add_argument(
                    "--category",
                    choices=["bug", "feature", "diagnostics"],
                    default="diagnostics",
                    help="Feedback category when using --send (default: diagnostics)",
                )
                p_sb.add_argument(
                    "--title",
                    type=str,
                    default="",
                    help="Short title for feedback submission when using --send",
                )
                p_sb.add_argument(
                    "--message",
                    type=str,
                    default="",
                    help="Detailed description/message when using --send",
                )
                p_sb.add_argument(
                    "--email",
                    type=str,
                    default="",
                    help="Optional contact email for support follow-up when using --send",
                )
                p_sb.add_argument(
                    "--no-anonymize-paths",
                    action="store_true",
                    dest="no_anonymize_paths",
                    help="Disable path anonymization when using --send (enabled by default for uploads)",
                )
            break
    return parser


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


def _ensure_hygiene_command(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register `body hygiene` (alias `hygiene-audit`) subcommand if not present."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            if "hygiene" not in action.choices:
                p_hyg = action.add_parser(
                    "hygiene",
                    aliases=["hygiene-audit"],
                    help="Run a fast (<500ms), read-only local hygiene audit and optimization scorecard",
                )
                p_hyg.add_argument(
                    "--days",
                    type=int,
                    default=7,
                    help="Lookback window in days for repeated monster-file reads (default: 7)",
                )
                p_hyg.add_argument(
                    "--repo",
                    type=str,
                    default=None,
                    metavar="PATH",
                    help="Repository path for CLAUDE.md/AGENTS.md and git worktree checks (default: current directory)",
                )
                p_hyg.add_argument(
                    "--anonymize-paths",
                    action="store_true",
                    dest="anonymize_paths",
                    help="Hash private repo/project/LaunchAgent labels for safe sharing",
                )
                p_hyg.add_argument(
                    "--all",
                    action="store_true",
                    dest="show_all",
                    help="Show clean checks in addition to flagged findings",
                )
                p_hyg.add_argument(
                    "--prompt",
                    action="store_true",
                    dest="as_prompt",
                    help="Emit a copy-pasteable cleanup prompt for your AI agent grounded in measured findings",
                )
                p_hyg.add_argument(
                    "--fix",
                    action="store_true",
                    dest="fix",
                    help="Safely auto-fix missing wbc-local-agents-mcp wiring, autocompact override, and stale git worktree metadata",
                )
                p_hyg.add_argument(
                    "--dry-run",
                    action="store_true",
                    dest="dry_run",
                    help="Preview --fix actions without mutating any files or running prune",
                )
                p_hyg.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit machine-readable JSON report to stdout",
                )
            else:
                p_hyg = action.choices["hygiene"]
                if "--fix" not in p_hyg._option_string_actions:
                    p_hyg.add_argument(
                        "--fix",
                        action="store_true",
                        dest="fix",
                        help="Safely auto-fix missing wbc-local-agents-mcp wiring, autocompact override, and stale git worktree metadata",
                    )
                if "--dry-run" not in p_hyg._option_string_actions:
                    p_hyg.add_argument(
                        "--dry-run",
                        action="store_true",
                        dest="dry_run",
                        help="Preview --fix actions without mutating any files or running prune",
                    )
            break
    return parser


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


def build_parser() -> argparse.ArgumentParser:
    raw_fn = sys.modules[__name__]._raw_build_parser
    return _ensure_hygiene_command(
        _ensure_split_context_command(
            _ensure_support_bundle_command(
                _ensure_connect_command(
                    _ensure_begin_hermes_flags(
                        _ensure_subagent_stats_command(_ensure_savings_gaps_flags(raw_fn()))
                    )
                )
            )
        )
    )


def setup_parser() -> argparse.ArgumentParser:
    return build_parser()


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if (
        len(raw_argv) >= 2
        and raw_argv[0] in ("immune", "bbb")
        and any(tok == "--blob" or tok.startswith("--blob=") for tok in raw_argv[1:])
        and not any(tok in ("-h", "--help") for tok in raw_argv[1:])
    ):
        fast_p = argparse.ArgumentParser(prog=f"body {raw_argv[0]}", add_help=False)
        fast_p.add_argument("--blob", dest="blob", default=None)
        fast_p.add_argument("--lines", dest="lines", default=None)
        fast_p.add_argument("--json", action="store_true")
        known_args, unknown = fast_p.parse_known_args(raw_argv[1:])
        if not unknown and known_args.blob:
            return cmd_immune(known_args)

    parser = build_parser()
    args = parser.parse_args(argv)
    if "--json" in raw_argv:
        args.json = True
    cmd = args.command or "doctor"
    try:
        return _dispatch_main(cmd, args, parser)
    except NotImplementedError as exc:
        return render_pro_upgrade_card(
            cmd=cmd,
            exc=exc,
            is_json=bool(getattr(args, "json", False)),
        )


def _cmd_train(args: argparse.Namespace) -> int:
    """Dispatch `body train` flows (`compile`, `export`, `run`, `list`) and Teach-by-Showing sessions."""
    as_json = bool(getattr(args, "json", False))
    subcmd = getattr(args, "workflow_name", None)

    if subcmd in ("list", "compile", "run", "export"):
        from pathlib import Path

        from whole_body_compute.train_flows import (
            DEFAULT_FLOWS_DIR,
            TrainLicenseGateError,
            compile_trace,
            export_flow_python,
            list_flows,
            run_flow,
        )

        def _emit_gate_error(exc: TrainLicenseGateError) -> int:
            if as_json:
                print(json.dumps(exc.gate_receipt, indent=2))
            else:
                nudge = exc.gate_receipt.get("upgrade_nudge") or str(exc)
                checkout_url = exc.gate_receipt.get("checkout_url")
                print(f"Error: {nudge}", file=sys.stderr)
                if checkout_url:
                    print(f"Upgrade: {checkout_url}", file=sys.stderr)
            return 1

        flows_dir_arg = getattr(args, "flows_dir", None)
        flows_dir = Path(flows_dir_arg) if flows_dir_arg else None
        is_dry_run = bool(getattr(args, "dry_run", False))

        if subcmd == "list":
            entries = list_flows(flows_dir=flows_dir)
            if as_json:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "flows_dir": str(flows_dir or DEFAULT_FLOWS_DIR),
                            "flows": entries,
                        },
                        indent=2,
                    )
                )
            elif not entries:
                target_dir = flows_dir or DEFAULT_FLOWS_DIR
                print(
                    f"○ No compiled flows found in {target_dir} "
                    "(run `body train compile <transcript_or_log> --name <flow>`)"
                )
            else:
                for entry in entries:
                    if entry["valid"]:
                        app_tag = f" [{entry['app']}]" if entry["app"] else ""
                        print(f"● {entry['name']}{app_tag} - {entry['steps_count']} step(s) ({entry['path']})")
                    else:
                        print(f"✗ {entry['name']} - invalid ({entry['error']}) ({entry['path']})")
            return 0

        if subcmd == "compile":
            target = getattr(args, "target", None)
            flow_name = getattr(args, "name", None)
            if not target or not flow_name:
                err_msg = "Usage: body train compile <transcript_or_log> --name <flow_name> [-o <out.json>] [--dry-run]"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            out_arg = getattr(args, "out", None)
            try:
                receipt = compile_trace(
                    Path(target),
                    name=flow_name,
                    app=getattr(args, "app", None),
                    out_path=Path(out_arg) if out_arg else None,
                    flows_dir=flows_dir,
                    dry_run=is_dry_run,
                )
            except TrainLicenseGateError as exc:
                return _emit_gate_error(exc)
            except Exception as exc:  # noqa: BLE001
                if as_json:
                    print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                else:
                    print(f"Error: {exc}", file=sys.stderr)
                return 1
            if as_json:
                print(json.dumps(receipt, indent=2))
            else:
                ops_str = ", ".join(f"{k}:{v}" for k, v in receipt["ops_summary"].items())
                app_tag = f" for {receipt['app']}" if receipt["app"] else ""
                prefix = "✓ [dry-run] Validated" if receipt.get("dry_run") else "✓ Compiled"
                print(
                    f"{prefix} '{receipt['name']}'{app_tag} "
                    f"({receipt['steps_count']} step(s): {ops_str}) -> {receipt['output_path']}"
                )
            return 0

        if subcmd == "export":
            target = getattr(args, "target", None)
            if not target:
                err_msg = "Usage: body train export <flow_name_or_path> [-o <out.py>] [--dry-run] [--json]"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            out_arg = getattr(args, "out", None)
            try:
                receipt = export_flow_python(
                    target,
                    out_path=Path(out_arg) if out_arg else None,
                    flows_dir=flows_dir,
                    dry_run=is_dry_run,
                )
            except TrainLicenseGateError as exc:
                return _emit_gate_error(exc)
            except Exception as exc:  # noqa: BLE001
                if as_json:
                    print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
                else:
                    print(f"Error: {exc}", file=sys.stderr)
                return 1
            if as_json:
                print(json.dumps(receipt, indent=2))
            elif receipt.get("dry_run"):
                print(
                    f"✓ [dry-run] Previewed '{receipt['name']}' "
                    f"({receipt['steps_count']} step(s)) -> {receipt['output_path']}"
                )
            else:
                print(
                    f"✓ Exported '{receipt['name']}' "
                    f"({receipt['steps_count']} step(s)) -> {receipt['output_path']}"
                )
            return 0

        # subcmd == "run"
        target = getattr(args, "target", None)
        if not target:
            err_msg = (
                "Usage: body train run <flow_name_or_path> [--var key=value] "
                "[--var-env ENV_NAME|key=ENV_NAME] [--host <ssh_host>] [--heal-capsule] [--json]"
            )
            if as_json:
                print(json.dumps({"ok": False, "error": err_msg}, indent=2))
            else:
                print(f"Error: {err_msg}", file=sys.stderr)
            return 2

        variables: dict[str, str] = {}
        for raw_var in getattr(args, "var", None) or []:
            if "=" not in raw_var:
                err_msg = f"Invalid --var {raw_var!r}: expected key=value"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            key, val = raw_var.split("=", 1)
            key = key.strip()
            if not key:
                err_msg = f"Invalid --var {raw_var!r}: empty key"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            variables[key] = val

        secret_variables: dict[str, str] = {}
        for raw_ve in getattr(args, "var_env", None) or []:
            if "=" in raw_ve:
                flow_key, env_name = raw_ve.split("=", 1)
                flow_key = flow_key.strip()
                env_name = env_name.strip()
            else:
                env_name = raw_ve.strip()
                flow_key = env_name
            if not flow_key or not env_name:
                err_msg = f"Invalid --var-env {raw_ve!r}: expected ENV_NAME or key=ENV_NAME"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            env_val = os.environ.get(env_name, "")
            if not env_val:
                err_msg = f"Missing or empty environment variable {env_name!r} for --var-env"
                if as_json:
                    print(json.dumps({"ok": False, "error": err_msg}, indent=2))
                else:
                    print(f"Error: {err_msg}", file=sys.stderr)
                return 2
            secret_variables[flow_key] = env_val

        heal = bool(getattr(args, "heal_capsule", False))
        try:
            result = run_flow(
                target,
                app_override=getattr(args, "app", None),
                pid=getattr(args, "pid", None),
                variables=variables or None,
                secret_variables=secret_variables or None,
                flows_dir=flows_dir,
                heal_capsule=heal,
                default_timeout_s=float(getattr(args, "timeout", 5.0)),
                host=getattr(args, "host", None),
                wake=getattr(args, "wake", None),
                activate=bool(getattr(args, "activate", False)),
                body_bin=getattr(args, "body_bin", None),
            )
        except TrainLicenseGateError as exc:
            return _emit_gate_error(exc)
        except Exception as exc:  # noqa: BLE001
            from whole_body_compute.train_flows import _redact_secrets

            safe_err = _redact_secrets(str(exc), set(secret_variables.values()))
            if as_json:
                print(json.dumps({"ok": False, "error": safe_err}, indent=2))
            else:
                print(f"Error: {safe_err}", file=sys.stderr)
            return 1

        if as_json:
            print(json.dumps(result, indent=2))
        elif result["ok"]:
            print(
                f"✓ Flow '{result['name']}' passed "
                f"({result['steps_completed']}/{result['steps_total']} steps in {result['duration_s']}s, "
                f"0 tokens, $0.00)"
            )
        else:
            failed = result.get("failed_step") or {}
            print(
                f"✗ Flow '{result['name']}' failed at step {failed.get('index')} "
                f"({(failed.get('step') or {}).get('op')}): {failed.get('error')}",
                file=sys.stderr,
            )
            capsule = result.get("heal_capsule")
            if capsule:
                print("\n--- HEAL CAPSULE ---", file=sys.stderr)
                print(json.dumps(capsule, indent=2), file=sys.stderr)
        return 0 if result["ok"] else 1

    import time

    from whole_body_compute.integrations.pal_harness import PalHarness
    from whole_body_compute.integrations.pal_trainer import PalTrainer
    from whole_body_compute.integrations.pal_training_session import (
        read_running_training_pid,
        run_standalone_training_app,
        signal_standalone_training_process,
    )
    from whole_body_compute.procedural_telemetry import get_wbc_data_dir

    if getattr(args, "status", False):
        journal = PalTrainer.load_journal()
        ui_pid = read_running_training_pid()
        recording = bool(journal and journal.get("active"))
        lobby_open = bool(ui_pid is not None and not recording)
        steps = list(journal.get("steps") or []) if isinstance(journal, dict) else []
        voice_notes = list(journal.get("voice_notes") or []) if isinstance(journal, dict) else []
        wf_name = str(journal.get("workflow_name") or "") if isinstance(journal, dict) else ""
        wf_slug = str(journal.get("workflow_slug") or "") if isinstance(journal, dict) else ""
        auth_paused = bool(journal.get("auth_paused")) if isinstance(journal, dict) else False
        payload = {
            "active": bool(recording or lobby_open),
            "state": "recording" if recording else ("lobby" if lobby_open else "idle"),
            "ui_pid": ui_pid,
            "workflow_name": wf_name or None,
            "workflow_slug": wf_slug or None,
            "steps_count": len(steps),
            "voice_notes_count": len(voice_notes),
            "auth_paused": auth_paused,
        }
        if as_json:
            print(json.dumps(payload, indent=2))
        elif recording:
            pause_tag = " [AUTH PAUSED]" if auth_paused else ""
            pid_tag = f" (PID {ui_pid})" if ui_pid else ""
            print(
                f"● Recording '{wf_name}'{pid_tag}{pause_tag} - "
                f"{len(steps)} step(s), {len(voice_notes)} voice note(s)"
            )
        elif lobby_open:
            print(f"○ Training Notepad open in Ready lobby (PID {ui_pid})")
        else:
            print("○ No active training session (run `body train` to open Training Notepad)")
        return 0

    if getattr(args, "stop", False):
        prior_journal = PalTrainer.load_journal()
        prior_name = str((prior_journal or {}).get("workflow_name") or "")
        prior_slug = str((prior_journal or {}).get("workflow_slug") or "")
        prior_steps = len((prior_journal or {}).get("steps") or [])

        res = signal_standalone_training_process("stop", wait_timeout=2.5)
        if res is not None:
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline and PalTrainer.load_journal() is not None:
                time.sleep(0.08)
            if PalTrainer.load_journal() is not None:
                res = PalHarness.stop_training(_local_only=True)
        else:
            res = PalHarness.stop_training()

        saved_path: str | None = None
        if prior_slug:
            candidate = get_wbc_data_dir() / "workflows" / f"{prior_slug}.yaml"
            if candidate.is_file():
                saved_path = str(candidate)

        out = {
            "success": bool(res.success),
            "action_type": res.action_type,
            "workflow_name": prior_name or None,
            "steps_count": prior_steps,
            "saved_path": saved_path,
            "details": res.details,
        }
        if as_json:
            print(json.dumps(out, indent=2))
        elif res.success:
            if saved_path:
                print(f"✓ Saved workflow '{prior_name or prior_slug}' ({prior_steps} step(s)) -> {saved_path}")
            else:
                print(f"✓ {res.details}")
        else:
            print(f"○ {res.details}")
        return 0

    if getattr(args, "cancel", False):
        res = signal_standalone_training_process("cancel", wait_timeout=2.5)
        if res is None:
            res = PalHarness.cancel_training()
        out = {
            "success": bool(res.success),
            "action_type": res.action_type,
            "details": res.details,
        }
        if as_json:
            print(json.dumps(out, indent=2))
        else:
            print(f"○ {res.details}")
        return 0

    # Default:
    #   - `body train` -> opens Ready lobby (`default_name="New Workflow"`, `auto_start=False`)
    #   - `body train "Export CSV"` -> opens Ready lobby pre-filled with "Export CSV" (`auto_start=False`)
    #   - `body train "Export CSV" --start` (or `body train --start`) -> starts recording immediately (`auto_start=True`)
    workflow_name = getattr(args, "workflow_name", None)
    auto_start = bool(getattr(args, "start", False))
    return run_standalone_training_app(workflow_name=workflow_name, auto_start=auto_start)


def _dispatch_main(
    cmd: str,
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> int:
    if cmd not in ("immune-hook", "hud") and not (cmd in ("immune", "bbb") and getattr(args, "blob", None)):
        with contextlib.suppress(Exception):
            from whole_body_compute.procedural_telemetry import (
                maybe_emit_first_run_telemetry_notice,
                track_wbc_event,
            )

            if cmd not in ("telemetry", "dna", "learnings"):
                maybe_emit_first_run_telemetry_notice(is_json=bool(getattr(args, "json", False)))
            track_wbc_event("wbc_cli_command", {"command": cmd})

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
            print(f"🌐 Opened {DOCS_URL} in your browser.\n")
        return 0 if tips_list else 1

    if cmd == "subagent-stats":
        return cmd_subagent_stats(args)

    if cmd == "connect":
        return _cmd_connect(args)

    if cmd in ("train", "training"):
        return _cmd_train(args)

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
            try:
                res = fn(rel_key, **call_kwargs)
            except (ValueError, RuntimeError) as exc:
                return _emit_err(str(exc), code=1)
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
                local=bool(getattr(args, "local", False)),
                dmg_path=getattr(args, "dmg", None),
                allow_unnotarized=bool(getattr(args, "allow_unnotarized", False)),
                skip_license_gate=bool(getattr(args, "skip_license_gate", False)),
                no_restore=bool(getattr(args, "no_restore", False)),
                reset_tcc=bool(getattr(args, "reset_tcc", False)),
                watch=bool(getattr(args, "watch", False)),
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
                print(f"❌ `body lower` failed: {err_payload['error']}")
            return 1

        if is_json:
            print(json.dumps(res, indent=2))
        elif res.get("written"):
            print(
                f"⚡ Lowered `{res['category']}` ({res['step_count']} deterministic steps) -> `{res['out_path']}`"
            )
        else:
            print(
                f"🔍 [Dry-Run Lowering Preview: `{res['category']}` ({res['step_count']} steps) -> `{res['target_path']}`]"
            )
            if res.get("upgrade_nudge"):
                print(f"  {res['upgrade_nudge']}")
        return 0

    if cmd == "scout":
        from whole_body_compute.local.scout import main as scout_main

        if getattr(args, "slices", None):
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

    if cmd == "implement":
        return cmd_implement(args)

    if cmd == "loop":
        return cmd_loop(args)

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

    if cmd == "commit":
        return cmd_commit(args)

    if cmd == "checkpoint":
        return cmd_checkpoint(args)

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
                    print("❌ Cannot add an empty word to vocab.txt", file=sys.stderr)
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
                print(f"✅ Added '{term}' to {vocab_path} ({len(terms)} custom terms)")
            else:
                print(f"ℹ️  '{term}' is already in {vocab_path} ({len(terms)} custom terms)")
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
                print(f"✅ Installed {res['package']} ({res['model']}). Local Metal/Whisper turbo ready.")
            else:
                print(f"❌ Failed to install {res['package']}: {res.get('stderr', '').strip()}")
            return 0 if res.get("ok") else 1

        if getattr(args, "status", False):
            st = ears.status()
            if as_json:
                print(json.dumps(st, indent=2))
            else:
                fn = st.get("fn_key_check") or {}
                print(
                    f"🎙️  Organ 03 Ears  •  backend={st['backend']}  •  "
                    f"hotkey={st['hotkey']} (hands-free: {st['hands_free_chord']})\n"
                    f"   AST Vocab: {st['symbols_indexed']} symbols hydrated in {st['hydration_ms']}ms ({st['workspace']})"
                )
                if fn.get("conflict") and fn.get("tip"):
                    print(f"   ⚠️  Fn Key Note: macOS set to '{fn.get('label')}'. {fn['tip']}")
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

    if cmd in ("skills", "skill"):
        from whole_body_compute.skills_telemetry import (
            audit_skills,
            format_skills_audit_table,
            list_archived_skills,
            prune_mcp_servers,
            prune_skills,
            restore_mcp_server,
            restore_skill,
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
                    print(f"❌ Skill export failed: {exc}")
                return 1

            if is_json:
                print(json.dumps(res, indent=2))
            elif res.get("exported"):
                port = res["portability"]
                print(
                    f"✅ Exported portable skill `{res['skill_slug']}` "
                    f"({port['cloud_portable_steps']}/{port['total_steps']} cloud-portable steps) -> `{res['skill_dir']}`"
                )
                if res.get("zip_bundle_path"):
                    print(f"📦 Claude Duet / Cloud Bot archive: `{res['zip_bundle_path']}`")
            else:
                port = res["portability"]
                print(
                    f"🔍 [Dry-Run Skill Preview: `{res['skill_slug']}` — "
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
                mode = "[DRY-RUN] Would shelve" if res["dry_run"] else "📦 Shelved"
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
                    print(f"  🔒 Protected core skills kept active: {prot_names}")
                print("  💡 Restore any skill anytime with: `body skills restore <name>` (or `all`)\n")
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
                            print(f"✅ Restored {r['restored_count']} archived skills:")
                            for sub in r["items"]:
                                print(f"  • {sub['skill_name']} -> `{sub['restored_to']}`")
                        else:
                            print(f"✅ Restored `{r['skill_name']}` -> `{r['restored_to']}`")
                    else:
                        print(f"❌ {r.get('error', 'Failed to restore skill')}")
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
                mode = "[DRY-RUN] Would shelve" if res["dry_run"] else "📦 Shelved"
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
                print("  💡 Restore any MCP server anytime with: `body skills restore-mcp <name>` (or `all`)\n")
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
                            print(f"✅ Restored {r['restored_count']} archived MCP servers:")
                            for sub in r["items"]:
                                print(f"  • {sub['server_name']} -> `{sub.get('restored_schema_dir') or 'configs re-enabled'}`")
                        else:
                            print(f"✅ Restored `{r['server_name']}` -> `{r.get('restored_schema_dir') or 'configs re-enabled'}`")
                    else:
                        print(f"❌ {r.get('error', 'Failed to restore MCP server')}")
            return 0 if all(r.get("restored") for r in results) else 1

        if action == "archive":
            archived = list_archived_skills()
            if is_json:
                print(json.dumps({"archived_skills": archived}, indent=2))
            else:
                print(f"\n📦 [Cold-Storage Skills Archive (`~/.gemini/config/skills_archive/`) — {len(archived)} skills]")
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
                        f"✅ SkillsVault initialized at `{res['vault_dir']}` "
                        f"(router ~{res['router_tokens']} tok, updated={res['router_updated']})"
                    )
                return 0

            if sub == "status":
                res = vault.status()
                if is_json:
                    print(json.dumps(res, indent=2))
                else:
                    print(
                        f"\n🗄️  [SkillsVault] `{res['vault_dir']}` | "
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
                                print(f"❌ {exc}")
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
                            print(f"❌ {exc}")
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
                            f"📦 Shelved `{it['skill_name']}` ({it['section_count']} sections, "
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
                            print(f"❌ {exc}")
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
                        print(f"✅ Restored `{it['skill_name']}` -> `{it['restored_to']}`")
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
                        print(f"❌ {exc}")
                    return 1
                if is_json:
                    print(json.dumps({"query": query_text, "count": len(matches), "matches": matches}, indent=2))
                else:
                    print(f"\n🔍 SkillsVault FTS5 query ({len(matches)} match(es)):\n")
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
                    print(f"❌ {exc}")
                return 1

            if is_json:
                print(json.dumps(receipt, indent=2))
            else:
                print(
                    f"\n⚡ [{receipt['skill_name']}] mode={receipt['execution_mode']} "
                    f"executor={receipt['executor_used']} "
                    f"(~{receipt['tokens_returned']} tok returned, ~{receipt['tokens_saved']} saved)\n"
                    f"  {receipt['summary']}\n"
                )
            return 0

        report = audit_skills()
        if is_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_skills_audit_table(report, show_all=bool(getattr(args, "show_all", False))))
        return 0

    if cmd == "shield":
        from whole_body_compute.shield import (
            SUPPORTED_BOTS,
            ShieldInstaller,
            format_shield_status,
        )

        reset_gate_id = getattr(args, "reset_gate", None)
        prune_reflex = bool(getattr(args, "prune_reflex", False))
        bootstrap_reflex = bool(getattr(args, "bootstrap_reflex", False))
        if reset_gate_id or prune_reflex or bootstrap_reflex:
            from whole_body_compute.local.reflex_gate import (
                bootstrap_reflex_gates_from_logs,
                get_default_reflex_gate,
            )

            rg = get_default_reflex_gate()
            action_res: dict[str, object] = {}
            if prune_reflex:
                deleted_rows = rg.prune_test_repo_keys()
                action_res["pruned_rows"] = deleted_rows
                if not getattr(args, "json", False):
                    print(f"🧹 Pruned {deleted_rows} stale test/temp reflex gate row(s).")
            if bootstrap_reflex:
                boot_res = bootstrap_reflex_gates_from_logs(
                    gate=rg,
                    reset_existing=bool(getattr(args, "fresh_reflex", False)),
                )
                action_res["bootstrap"] = boot_res
                if not getattr(args, "json", False):
                    print(
                        f"⚡ Bootstrapped SpinalReflexGates: "
                        f"+{boot_res['recon_scout_samples']} recon_scout_sufficiency, "
                        f"+{boot_res.get('read_autoslice_samples', 0)} read_autoslice_window, "
                        f"+{boot_res['stdout_compaction_samples']} stdout_compaction sample(s)."
                    )
            if reset_gate_id:
                r_key = str(getattr(args, "repo_key", "__global__") or "__global__")
                rg.reset_circuit_breaker(reset_gate_id, repo_key=r_key)
                action_res["reset_gate"] = {"gate_id": reset_gate_id, "repo_key": r_key, "state": "SHADOW"}
                if not getattr(args, "json", False):
                    print(f"🔄 Reset SpinalReflexGate `{reset_gate_id}` [{r_key}] back to SHADOW.")
            if getattr(args, "json", False):
                print(json.dumps(action_res, indent=2))
            return 0

        installer = ShieldInstaller(workspace_dir=getattr(args, "workspace", None))
        scope = getattr(args, "scope", "workspace") or "workspace"
        bots_arg = getattr(args, "bots", None)
        all_bots = getattr(args, "all_bots", False)
        do_install = getattr(args, "install", False)
        dry_run = getattr(args, "dry_run", False)

        if all_bots:
            target_bots = list(SUPPORTED_BOTS.keys())
        elif bots_arg:
            target_bots = bots_arg
        else:
            target_bots = list(SUPPORTED_BOTS.keys()) if not do_install else ["antigravity", "claude-code"]

        if do_install:
            report = installer.install(bots=target_bots, scope=scope, dry_run=dry_run)
        else:
            report = installer.status(bots=target_bots, scope=scope)

        if getattr(args, "json", False):
            print(json.dumps(report, indent=2))
        else:
            print(format_shield_status(report))
        return 0  # [direct-edit]

    if cmd in ("savings", "leaderboard", "rank"):
        from whole_body_compute.shield import (
            ShieldTelemetryLedger,
            format_coverage_gaps,
            format_savings_leaderboard,
            format_savings_receipt,
            get_coverage_gaps,
            get_savings_summary,
            record_workflow_run,
        )

        if getattr(args, "record_workflow", None):
            wf_name = str(getattr(args, "record_workflow", "") or "").strip()
            ok = record_workflow_run(
                wf_name,
                source=str(getattr(args, "wf_source", "script") or "script"),
                steps_executed=int(getattr(args, "steps", 1) or 1),
                ui_ops=int(getattr(args, "ui_ops", 0) or 0),
                elapsed_sec=float(getattr(args, "elapsed", 0.0) or 0.0),
                passed=not bool(getattr(args, "wf_failed", False)),
                baseline_tokens=getattr(args, "baseline_tokens", None),
                baseline_sec=getattr(args, "baseline_sec", None),
                price_per_m=float(getattr(args, "price_per_m", None) or 3.0),
                notes=str(getattr(args, "wf_notes", "") or ""),
            )
            if getattr(args, "json", False):
                print(json.dumps({"recorded": bool(ok), "workflow_name": wf_name}, indent=2))
            elif ok:
                print(f"⚡ Recorded deterministic workflow run: {wf_name}")
            else:
                print(f"Failed to record workflow run: {wf_name}", file=sys.stderr)
            return 0 if ok else 1

        if getattr(args, "gaps", False):
            gaps_report = get_coverage_gaps(hours=float(getattr(args, "hours", 5.0) or 5.0))
            if getattr(args, "json", False):
                print(json.dumps(gaps_report, indent=2))
            else:
                print(format_coverage_gaps(gaps_report))
            return 0

        if getattr(args, "reset", False):
            ledger = ShieldTelemetryLedger()
            deleted = ledger.reset()
            if getattr(args, "json", False):
                print(json.dumps({"reset": True, "deleted_rows": deleted}, indent=2))
            else:
                print(f"🧹 Reset Shield Telemetry Ledger ({deleted} records cleared).")
            return 0

        eff_win = getattr(args, "window", None)
        if not eff_win:
            if getattr(args, "today", False):
                eff_win = "today"
            elif getattr(args, "last_24h", False):
                eff_win = "24h"
            elif getattr(args, "last_7d", False):
                eff_win = "7d"
            elif getattr(args, "hours", None) is not None and float(args.hours) > 0:
                _h = float(args.hours)
                eff_win = f"{int(_h)}h" if _h.is_integer() else f"{_h:g}h"

        top_n = int(getattr(args, "top", 15) or 15)
        summary = get_savings_summary(
            bot_filter=getattr(args, "bot", None),
            project_filter=getattr(args, "project", None),
            price_per_m=getattr(args, "price_per_m", None),
            window=eff_win,
            top_limit=top_n,
        )  # [direct-edit]
        if getattr(args, "json", False):
            print(json.dumps(summary, indent=2))
        elif cmd in ("leaderboard", "rank") or getattr(args, "leaderboard", False):
            print(format_savings_leaderboard(summary, top_n=top_n))
        else:
            print(format_savings_receipt(summary))
            with contextlib.suppress(Exception):
                from whole_body_compute.tips import get_contextual_tip_for_savings

                print(f"\n{get_contextual_tip_for_savings(summary)}")
            with contextlib.suppress(Exception):
                from whole_body_compute.updater import format_update_notice

                notice = format_update_notice()
                if notice:
                    print(f"\n{notice}")
        return 0

    if cmd == "update":
        from whole_body_compute.updater import run_self_update

        res = run_self_update(
            dry_run=bool(getattr(args, "dry_run", False)),
            check_only=bool(getattr(args, "check", False)),
        )
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
            return 0 if res.get("status") != "error" else 1
        if not res.get("update_available"):
            print(f"whole-body-compute {res.get('current_version')} is up to date.")
            return 0
        if getattr(args, "check", False) or getattr(args, "dry_run", False):
            print(
                f"Update available: {res.get('current_version')} -> {res.get('latest_version')} "
                f"({res.get('install_method')}: `{res.get('upgrade_command')}`)"
            )
            return 0
        if res.get("status") == "updated":
            if res.get("hooks_refreshed"):
                print(
                    f"Updated whole-body-compute to {res.get('latest_version')} "
                    "and refreshed global IDE hooks."
                )
            else:
                print(
                    f"Updated whole-body-compute to {res.get('latest_version')}. "
                    "Run `body begin --global-only` to refresh hooks."
                )
            return 0
        if res.get("status") == "editable_checkout":
            print(res.get("message"))
            return 0
        print(f"Update failed ({res.get('returncode')}): {res.get('stderr') or res.get('stdout')}", file=sys.stderr)
        return 1

    if cmd in ("doctor", "status", "organs"):
        if (
            getattr(args, "export", None) is not None
            or bool(getattr(args, "send", False))
            or bool(getattr(args, "fetch", None))
        ):
            from whole_body_compute.doctor import cmd_doctor

            return cmd_doctor(args)
        _self = sys.modules[__name__]
        report = _self.check_10_organs()
        is_json = bool(getattr(args, "json", False))
        if not is_json:
            print(_self.format_organ_doctor_table(report))
            with contextlib.suppress(Exception):
                from whole_body_compute.updater import format_update_notice

                notice = format_update_notice()
                if notice:
                    print(f"\n{notice}")

        if getattr(args, "exercise", False):
            reflex = _self.exercise_10_organ_reflex_loop()
            if is_json:
                report["exercise"] = reflex
            else:
                print()
                print(_self.format_reflex_exercise_table(reflex))

        if getattr(args, "chaos", False):
            from whole_body_compute.chaos import ChaosOrganFuzzer

            fuzzer = ChaosOrganFuzzer(verbose=not is_json)
            chaos_res = fuzzer.run_all(quiet=is_json)
            if is_json:
                report["chaos"] = chaos_res

        if is_json:
            print(json.dumps(report, indent=2))
        return 0 if report.get("overall_status") != "fail" else 1

    if cmd in ("exercise", "reflex"):
        if getattr(args, "action", None) == "stats":
            from whole_body_compute.local.reflex_gate import (
                build_reflex_stats_report,
                format_reflex_stats_table,
            )

            stats_report = build_reflex_stats_report()
            if getattr(args, "json", False):
                print(json.dumps(stats_report, indent=2))
            else:
                print(format_reflex_stats_table(stats_report))
            return 0
        _self = sys.modules[__name__]
        reflex = _self.exercise_10_organ_reflex_loop()
        if getattr(args, "json", False):
            print(json.dumps(reflex, indent=2))
        else:
            print(_self.format_reflex_exercise_table(reflex))
        return 0 if reflex.get("all_passed") else 1

    if cmd in ("chaos", "gauntlet"):
        from whole_body_compute.chaos import ChaosOrganFuzzer

        is_json = bool(getattr(args, "json", False))
        fuzzer = ChaosOrganFuzzer(verbose=not is_json)
        chaos_res = fuzzer.run_all(quiet=is_json)
        if is_json:
            print(json.dumps(chaos_res, indent=2))
        return 0 if chaos_res.get("all_passed") else 1

    if cmd in ("rem-sleep", "remsleep", "consolidate", "nightly"):
        from whole_body_compute.cli_handlers import _require_pro_cli_feature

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
        from whole_body_compute.cli_handlers import _require_pro_cli_feature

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

        from whole_body_compute.telemetry_server import (
            format_telemetry_history_table,
            serve_telemetry,
        )

        if getattr(args, "logs", False):
            print(format_telemetry_history_table(limit=getattr(args, "limit", 20)))
            return 0

        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 9383)
        if getattr(args, "open", False):
            subprocess.Popen(["open", f"http://{host}:{port}"])
        serve_telemetry(host=host, port=port)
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

    if cmd == "support-bundle":
        return _cmd_support_bundle(args)

    if cmd in ("hygiene", "hygiene-audit"):
        return _cmd_hygiene(args)

    if cmd == "split-context":
        return _cmd_split_context(args)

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

    prev_inc_bench = os.environ.get("WBC_AUDIT_INCLUDE_BENCHMARKS")
    set_inc_bench = cmd in ("audit-spend", "audit", "roi", "finops") and bool(
        getattr(args, "include_benchmarks", False)
    )
    if set_inc_bench:
        os.environ["WBC_AUDIT_INCLUDE_BENCHMARKS"] = "1"
    try:
        dispatched = dispatch_organ_and_cognitive_command(cmd, args)
    finally:
        if set_inc_bench:
            if prev_inc_bench is None:
                os.environ.pop("WBC_AUDIT_INCLUDE_BENCHMARKS", None)
            else:
                os.environ["WBC_AUDIT_INCLUDE_BENCHMARKS"] = prev_inc_bench
    if dispatched is not None:
        return dispatched

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
