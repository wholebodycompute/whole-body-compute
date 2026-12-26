"""Airlock, BBB shield, savings, and local Metal dev subparsers."""

from __future__ import annotations

import argparse


def register_shield_and_local_dev(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # body airlock <skeleton|zoom|bundle|classify|benchmark|learn|mastery> [target] [-q query] [--symbol sym]
    p_airlock = subparsers.add_parser(
        "airlock",
    )
    p_airlock.add_argument(
        "action",
        nargs="?",
        default="benchmark",
        choices=["skeleton", "zoom", "bundle", "classify", "benchmark", "learn", "mastery"],
        help="Airlock action (skeleton, zoom, bundle, classify, benchmark, learn, mastery)",
    )
    p_airlock.add_argument("target", nargs="?", default=None, help="Target file or directory path")
    p_airlock.add_argument("-q", "--query", default="", help="Task query or search objective")
    p_airlock.add_argument("--symbol", "-s", default="", help="Symbol name to zoom into")
    p_airlock.add_argument("--files", type=int, default=1, help="Estimated file count for permeability classification")
    p_airlock.add_argument("--strikes", type=int, default=0, help="Prior retry strikes for permeability classification")
    p_airlock.add_argument("--json", action="store_true", help="Output structured JSON")

    # body shield [--status] [--install] [--bot <bot>] [--all] [--scope workspace|user] [--dry-run] [--json] # [direct-edit]
    p_shield = subparsers.add_parser(
        "shield",
        help="[Setup] Zero-schema BBB hook installer & status auditor (Antigravity, Claude Code, Cursor, Codex)",
    )
    p_shield.add_argument("--status", action="store_true", help="Audit zero-token hook installation status across bots (default)")
    p_shield.add_argument("--install", action="store_true", help="Idempotently wire PreToolUse and PostToolUse hooks into bot configs")
    p_shield.add_argument("--bot", action="append", dest="bots", metavar="BOT", help="Target bot (claude, antigravity, cursor, codex; repeatable)")
    p_shield.add_argument("--all", action="store_true", dest="all_bots", help="Install or audit across all supported bots")
    p_shield.add_argument("--scope", choices=["workspace", "user"], default="workspace", help="Target config scope (default: workspace)")
    p_shield.add_argument("--workspace", default=None, help="Target workspace directory (default: current directory)")
    p_shield.add_argument("--dry-run", action="store_true", help="Preview hook installation without modifying files")
    p_shield.add_argument("--reset-gate", default=None, metavar="GATE_ID", help="Reset a TRIPPED SpinalReflexGate back to SHADOW")
    p_shield.add_argument("--repo-key", default="__global__", metavar="REPO", help="Target repo_key for --reset-gate (default: __global__)")
    p_shield.add_argument("--prune-reflex", action="store_true", help="Prune stale pytest/temp repo_key rows from reflex_gates.sqlite")
    p_shield.add_argument("--bootstrap-reflex", action="store_true", help="Warm-bootstrap SpinalReflexGates from local audit/transcript history")
    p_shield.add_argument("--fresh-reflex", action="store_true", help="Clear existing reflex samples/models before --bootstrap-reflex")
    p_shield.add_argument("--json", action="store_true", help="Output structured JSON")

    # body savings [full] [--full] [--json] [--bot <bot>] [--project <name_or_path>] [--today] [--window <w>] [--leaderboard] [--reset] # [direct-edit]
    p_savings = subparsers.add_parser(
        "savings",
        help="[Metrics] Shareable savings card (`body savings`) or full telemetry receipt (`body savings full`)",
    )
    p_savings.add_argument(
        "view_mode",
        nargs="?",
        choices=["full", "simple", "card"],
        default=None,
        metavar="full",
        help="Pass `full` for the detailed internal organ, reflex gate ROI & workflow breakdown",
    )
    p_savings.add_argument(
        "--full",
        action="store_true",
        dest="full_view",
        help="Show full internal organ, reflex gate ROI & workflow breakdown (same as `body savings full`)",
    )
    p_savings.add_argument("--bot", default=None, help="Filter ledger by bot name (e.g. antigravity, claude-code, cursor, codex)")
    p_savings.add_argument("--project", "--workspace", dest="project", default=None, help="Filter ledger by project directory, name, or workspace substring")
    p_savings.add_argument("--price-per-m", type=float, default=None, dest="price_per_m", help="Override frontier input USD per 1M tokens (default: auto-detected active model rate)")
    p_savings.add_argument("--today", action="store_true", help="Filter to today since local midnight")
    p_savings.add_argument("--window", choices=["1h", "today", "24h", "7d", "14d", "30d", "all"], default=None, help="Time window filter (1h, today, 24h, 7d, 14d, 30d, all)")
    p_savings.add_argument("-l", "--leaderboard", action="store_true", help="Render ranked 4-board Savings Leaderboard (Organs, Files/Apps, Bots, Sessions)")
    p_savings.add_argument("--top", type=int, default=15, help="Number of top targets to display in leaderboard (default: 15)")
    p_savings.add_argument("--reset", action="store_true", help="Reset the shield savings ledger")
    p_savings.add_argument("--json", action="store_true", help="Output structured JSON")

    # body leaderboard (aliases: rank) # [direct-edit]
    p_lb = subparsers.add_parser(
        "leaderboard",
        aliases=["rank"],
        help="[Metrics] Ranked savings leaderboard across organs, files, bots & sessions",
    )
    p_lb.add_argument("--bot", default=None, help="Filter ledger by bot name (e.g. antigravity, claude-code, cursor, codex)")
    p_lb.add_argument("--project", "--workspace", dest="project", default=None, help="Filter ledger by project directory, name, or workspace substring")
    p_lb.add_argument("--price-per-m", type=float, default=None, dest="price_per_m", help="Override frontier input USD per 1M tokens")
    p_lb.add_argument("--today", action="store_true", help="Filter to today since local midnight")
    p_lb.add_argument("--24h", action="store_true", dest="last_24h", help="Filter to rolling last 24 hours")
    p_lb.add_argument("--7d", action="store_true", dest="last_7d", help="Filter to rolling last 7 days")
    p_lb.add_argument("--window", choices=["1h", "today", "24h", "7d", "14d", "30d", "all"], default=None, help="Time window filter (1h, today, 24h, 7d, 14d, 30d, all)")
    p_lb.add_argument("--top", type=int, default=15, help="Number of top targets to display (default: 15)")
    p_lb.add_argument("--json", action="store_true", help="Output structured JSON")

    # body scout <target> [-q <query>] [--slice <specs...>] [--budget <mode>] [--max-tokens <n>] [--json]
    p_scout = subparsers.add_parser(
        "scout",
        help="[Organ 02] On-device Local Metal ReconScout context digest & AST symbol slicer",
    )
    p_scout.add_argument("target", nargs="?", default=None, help="Target file or log path to scout")
    p_scout.add_argument(
        "--slice",
        "--slices",
        dest="slices",
        nargs="+",
        default=[],
        help="Multi-file batch AST symbol slices (e.g. file.py:Symbol file.py:10-50)",
    )
    p_scout.add_argument(
        "--localize",
        dest="localize_cmd",
        default=None,
        help="Failing test or reproducer command for zero-cost SBFL localization",
    )
    p_scout.add_argument(
        "--pass-cmd",
        dest="pass_cmds",
        action="append",
        default=[],
        help="Optional passing baseline command for SBFL spectrum contrast (repeatable)",
    )
    p_scout.add_argument(
        "--top",
        dest="top_k",
        type=int,
        default=6,
        help="Maximum ranked SBFL suspect slices to emit (default: 6)",
    )
    p_scout.add_argument("-q", "--query", default="Summarize key structure and findings", help="Question or objective")
    p_scout.add_argument("-m", "--model", default="qwen2.5-coder:1.5b", help="Local model identifier")
    p_scout.add_argument(
        "--budget",
        choices=["auto", "compact", "standard", "deep"],
        default="auto",
        help="Output digest budget mode (auto, compact ~800 tok, standard ~2k tok, deep ~4k tok)",
    )
    p_scout.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Explicit maximum output token budget override (~4 chars/token)",
    )
    p_scout.add_argument("--json", action="store_true", help="Output structured JSON")

    # body implement <target> -i <instruction> [--model-coder <model>] [--no-apply] [--json]
    p_impl = subparsers.add_parser(
        "implement",
    )
    p_impl.add_argument("target", help="Target file path to modify")
    p_impl.add_argument("-i", "--instruction", required=True, help="Surgical edit instruction")
    p_impl.add_argument("-m", "--model-coder", default="auto", help="Local coder model or 'auto'")
    p_impl.add_argument("--no-apply", "--dry-run", dest="no_apply", action="store_true", help="Preview diff without writing to disk")
    p_impl.add_argument("--json", action="store_true", help="Output structured JSON")

    # body loop [goal] [--cmd <command>] [-m <model>] [-t <max_turns>] [--json]
    p_loop = subparsers.add_parser(
        "loop",
    )
    p_loop.add_argument("goal", nargs="?", default="", help="Engineering goal or bug-fix objective")
    p_loop.add_argument("--cmd", default=None, help="Failing test/check command to run first and feed its traceback into Turn 1")
    p_loop.add_argument("-m", "--model", default="auto", help="Local model identifier or 'auto'")
    p_loop.add_argument("-t", "--max-turns", type=int, default=5, help="Maximum autonomous turns")
    p_loop.add_argument("--json", action="store_true", help="Output structured JSON")

    # body arena [--arena-dir <path>] [--setup-only] [--no-claude-parity] [--json]
    p_arena = subparsers.add_parser(
        "arena",
    )
    p_arena.add_argument("--arena-dir", default="/tmp/wbc_arena", help="Arena sandbox directory")
    p_arena.add_argument("--setup-only", action="store_true", help="Only create Arena fixtures")
    p_arena.add_argument("--no-claude-parity", action="store_true", help="Skip Claude Code parity check")
    p_arena.add_argument("--json", action="store_true", help="Output structured JSON")

    # body commit [paths...] [-m message] [-a] [--no-lint] [--no-llm] [--wip] [--session-id ID] [--json]
    p_commit = subparsers.add_parser(
        "commit",
    )
    p_commit.add_argument(
        "paths",
        nargs="*",
        default=[],
        help="Optional file paths to commit (auto-scoped if omitted)",
    )
    p_commit.add_argument(
        "-m",
        "--message",
        default=None,
        help="Explicit commit message (auto-synthesized if omitted)",
    )
    p_commit.add_argument(
        "-a",
        "--all-tracked",
        action="store_true",
        help="Stage all modified tracked files across the repo",
    )
    p_commit.add_argument(
        "--no-lint",
        action="store_true",
        help="Skip staged ruff lint check (secret & AST gates still run)",
    )
    p_commit.add_argument(
        "--no-llm",
        action="store_true",
        help="Use sub-15ms deterministic AST delta commit message without querying local LLM",
    )
    p_commit.add_argument(
        "--wip",
        action="store_true",
        help="Create a fast WIP snapshot commit on HEAD",
    )
    p_commit.add_argument(
        "--session-id",
        default=None,
        help="Optional session/agent ID for smart auto-scoping",
    )
    p_commit.add_argument(
        "-z",
        "--zone",
        default=None,
        help="Scope commit to a named zone in .wbc_reflex.json (e.g. core, site)",
    )
    p_commit.add_argument(
        "--feature",
        default=None,
        help="Explicitly attribute commit to a feature (and set it active)",
    )
    p_commit.add_argument(
        "--no-feature",
        action="store_true",
        help="Skip automatic feature attribution for this commit",
    )
    p_commit.add_argument(
        "--push",
        action="store_true",
        help="Push HEAD to its upstream remote after a successful commit",
    )
    p_commit.add_argument("--json", action="store_true", help="Emit JSON output")

    # body checkpoint [label] [--commit] [--list] [--restore REF] [--json]
    p_checkpoint = subparsers.add_parser(
        "checkpoint",
    )
    p_checkpoint.add_argument(
        "label",
        nargs="?",
        default=None,
        help="Optional label for the checkpoint",
    )
    p_checkpoint.add_argument(
        "--commit",
        action="store_true",
        help="Commit dirty state directly to HEAD (for pre-branch subagent prep) instead of refs/checkpoints/*",
    )
    p_checkpoint.add_argument(
        "--list",
        action="store_true",
        help="List saved checkpoints in refs/checkpoints/*",
    )
    p_checkpoint.add_argument(
        "--restore",
        default=None,
        metavar="REF",
        help="Restore a saved checkpoint ref into the working tree",
    )
    p_checkpoint.add_argument("--json", action="store_true", help="Emit JSON output")

    # 1-Way Trojan Horse migration from legacy Screenpipe DB to Sovereign Foveal Memory
    p_import_sp = subparsers.add_parser(
        "import-screenpipe",
    )
    p_import_sp.add_argument(
        "--source",
        default=None,
        help="Source Screenpipe SQLite DB path (default: ~/.screenpipe/db.sqlite)",
    )
    p_import_sp.add_argument(
        "--target",
        default=None,
        help="Target Foveal Memory SQLite DB path (default: ~/.whole_body/foveal_memory.sqlite)",
    )
    p_import_sp.add_argument(
        "--no-redact",
        action="store_true",
        help="Skip PII and secret redaction during import",
    )
    p_import_sp.add_argument("--json", action="store_true", help="Emit JSON output")
