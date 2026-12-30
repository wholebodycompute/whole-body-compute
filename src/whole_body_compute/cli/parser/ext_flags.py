"""Parser extensions for savings, subagent-stats, begin, and connect."""

from __future__ import annotations

import argparse


def _ensure_savings_gaps_flags(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register `--gaps` and `--hours` on the `savings` subparser if not already present."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            p_sav = action.choices.get("savings")
            if p_sav is not None and "--full" not in p_sav._option_string_actions:
                has_view_pos = any(a.dest == "view_mode" for a in p_sav._actions)
                if not has_view_pos:
                    p_sav.add_argument(
                        "view_mode",
                        nargs="?",
                        choices=["full", "simple", "card"],
                        default=None,
                        metavar="full",
                        help="Pass `full` for the detailed internal organ, reflex gate ROI & workflow breakdown",
                    )
                p_sav.add_argument(
                    "--full",
                    action="store_true",
                    dest="full_view",
                    help="Show full internal organ, reflex gate ROI & workflow breakdown (same as `body savings full`)",
                )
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
    """Register `body connect <all|antigravity|hermes|opencode|pi|omp|openclaw|amp|fx|headless> ...` subcommands."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            p_conn = action.choices.get("connect")
            if p_conn is None:
                p_conn = action.add_parser(
                    "connect",
                    help="Turn-key integration wiring for external agent harnesses (`all`, `antigravity`, `hermes`, `opencode`, `pi`, `omp`, `openclaw`, `amp`, `fx`, `headless`)",
                )
                connect_sub = p_conn.add_subparsers(dest="connect_target")
            else:
                connect_sub = next(
                    (a for a in p_conn._actions if isinstance(a, argparse._SubParsersAction)),
                    None,
                )
                if connect_sub is None:
                    connect_sub = p_conn.add_subparsers(dest="connect_target")

            if "antigravity" not in connect_sub.choices:
                p_agy = connect_sub.add_parser(
                    "antigravity",
                    help="Install and enable the bundled Whole Body Compute plugin in ~/.gemini/config/plugins/",
                )
                p_agy.add_argument(
                    "--home-dir",
                    type=str,
                    default=None,
                    dest="home_dir",
                    metavar="PATH",
                    help="Override home directory root (useful for isolated sandboxes/tests)",
                )
                p_agy.add_argument(
                    "--create-missing",
                    action="store_true",
                    dest="create_missing",
                    help="Create ~/.gemini/config directories even if Antigravity is not detected",
                )
                p_agy.add_argument(
                    "--dry-run",
                    action="store_true",
                    dest="dry_run",
                    help="Preview planned plugin install and config.json update without writing files",
                )
                p_agy.add_argument(
                    "--status",
                    action="store_true",
                    dest="status",
                    help="Read-only status check for the installed Antigravity plugin and MCP servers",
                )
                p_agy.add_argument(
                    "--rollback",
                    action="store_true",
                    dest="rollback",
                    help="Remove the installed plugin and restore config.json from the latest backup",
                )
                p_agy.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit machine-readable JSON output",
                )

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

            if "headless" not in connect_sub.choices:
                p_hl = connect_sub.add_parser(
                    "headless",
                    help="Install auto-tiering preset, local Ollama/MLX fallback & 429 circuit-breaker shims for codex exec / claude -p / grok",
                )
                p_hl.add_argument(
                    "--local-model",
                    type=str,
                    default=None,
                    dest="local_model",
                    metavar="MODEL",
                    help="Override local fallback model (default: auto-detected qwen2.5-14b-64k / qwen2.5-coder:14b / body-coder-mlx)",
                )
                p_hl.add_argument(
                    "--local-base-url",
                    type=str,
                    default=None,
                    dest="local_base_url",
                    metavar="URL",
                    help="Override local OpenAI-compatible base URL (default: auto-detected :11434/v1 or :9379/v1)",
                )
                p_hl.add_argument(
                    "--prefer-cloud-fast",
                    action="store_true",
                    dest="prefer_cloud_fast",
                    help="Route routine jobs to fast cloud tiers (gpt-6-luna / haiku / grok-4-fast) before local Ollama/MLX",
                )
                p_hl.add_argument(
                    "--fast-codex-model",
                    type=str,
                    default=None,
                    dest="fast_codex_model",
                    metavar="MODEL",
                    help="Override fast cloud tier for codex exec (default: gpt-6-luna)",
                )
                p_hl.add_argument(
                    "--fast-claude-model",
                    type=str,
                    default=None,
                    dest="fast_claude_model",
                    metavar="MODEL",
                    help="Override fast cloud tier for claude -p (default: haiku)",
                )
                p_hl.add_argument(
                    "--fast-grok-model",
                    type=str,
                    default=None,
                    dest="fast_grok_model",
                    metavar="MODEL",
                    help="Override fast cloud tier for grok CLI (default: grok-4-fast)",
                )
                p_hl.add_argument(
                    "--failure-threshold",
                    type=int,
                    default=3,
                    dest="failure_threshold",
                    metavar="N",
                    help="Consecutive 429/out-of-credits errors before opening circuit breaker (default: 3)",
                )
                p_hl.add_argument(
                    "--base-cooldown",
                    type=float,
                    default=60.0,
                    dest="base_cooldown",
                    metavar="SEC",
                    help="Initial circuit-breaker backoff seconds (default: 60)",
                )
                p_hl.add_argument(
                    "--max-cooldown",
                    type=float,
                    default=3600.0,
                    dest="max_cooldown",
                    metavar="SEC",
                    help="Maximum exponential circuit-breaker backoff seconds (default: 3600)",
                )
                p_hl.add_argument(
                    "--home-dir",
                    type=str,
                    default=None,
                    dest="home_dir",
                    metavar="PATH",
                    help="Override home directory root (useful for isolated sandboxes/tests)",
                )
                p_hl.add_argument(
                    "--dry-run",
                    action="store_true",
                    dest="dry_run",
                    help="Preview planned preset and shim writes without touching disk",
                )
                p_hl.add_argument(
                    "--status",
                    action="store_true",
                    dest="status",
                    help="Show headless tiering preset, installed shims, local backend, and live circuit-breaker state",
                )
                p_hl.add_argument(
                    "--rollback",
                    action="store_true",
                    dest="rollback",
                    help="Restore latest preset backup or remove headless tiering preset and wrapper shims",
                )
                p_hl.add_argument(
                    "--reset-breaker",
                    nargs="?",
                    const="all",
                    default=None,
                    dest="reset_breaker",
                    metavar="PROVIDER",
                    help="Reset circuit-breaker state for all providers or one provider (codex|claude|grok)",
                )
                p_hl.add_argument(
                    "--json",
                    action="store_true",
                    help="Emit machine-readable JSON output",
                )
            break
    return parser
