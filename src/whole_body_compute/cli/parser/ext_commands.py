"""Parser extensions for split-context, support-bundle, hygiene, and obsidian."""

from __future__ import annotations

import argparse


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


def _ensure_obsidian_command(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register `body obsidian` (`install`, `sync`, `status`, `benchmark`) subcommand if not present."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            if "obsidian" not in action.choices:
                p_obs = action.add_parser(
                    "obsidian",
                    help="Manage the two-way Obsidian <-> WBC Memory Bridge (`install`, `sync`, `status`, `benchmark`)",
                )
                p_obs.add_argument(
                    "obsidian_action",
                    nargs="?",
                    choices=["install", "sync", "status", "benchmark"],
                    default="status",
                    help="Obsidian bridge action (default: status)",
                )
                p_obs.add_argument(
                    "--vault",
                    type=str,
                    default=None,
                    metavar="PATH",
                    help="Target Obsidian vault path (defaults to primary/open vault)",
                )
                p_obs.add_argument(
                    "--mirror-folder",
                    type=str,
                    default="WBC Memory",
                    dest="mirror_folder",
                    help="Vault folder for projected WBC memories (default: 'WBC Memory')",
                )
                p_obs.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit machine-readable JSON output",
                )
            break
    return parser
