"""Daemon, audio, HUD, Cognitive Sentry, and FinOps subparsers."""

from __future__ import annotations

import argparse


def register_system_and_finops(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # body radix-cache (aliases: radix, prewarm, kv-cache)
    p_rad = subparsers.add_parser(
        "radix-cache",
        aliases=["radix", "prewarm", "kv-cache"],
    )
    p_rad.add_argument("--url", default="http://127.0.0.1:9379/v1/chat/completions", help="Target Metal GPU URL")
    p_rad.add_argument("--status", action="store_true", help="Display cached prefix metadata and warm TTFB status")
    p_rad.add_argument("--json", action="store_true", help="Output structured JSON")

    # body daemon [status|logs|install|uninstall] [--dry-run] [--json]
    p_daemon = subparsers.add_parser(
        "daemon",
        help="[Setup] Manage background LaunchAgents (Foveal Socket, REM Sleep & HUD)",
    )
    p_daemon.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=["status", "logs", "install", "uninstall"],
        help="Daemon action (default: status)",
    )
    p_daemon.add_argument("--dry-run", action="store_true", help="Preview LaunchAgent plist creation/removal without invoking launchctl")
    p_daemon.add_argument("--json", action="store_true", help="Output structured JSON")

    # body meeting [status|start|stop|list|show|self-test] [target]
    p_mtg = subparsers.add_parser(
        "meeting",
        aliases=["meetings", "calls"],
        help="[Workflow] Sovereign call & mic meeting text capture (~/.whole_body_compute/meetings)",
    )
    p_mtg.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=["status", "start", "stop", "list", "show", "self-test", "test"],
        help="Meeting memory action (default: status)",
    )
    p_mtg.add_argument(
        "target",
        nargs="?",
        default="latest",
        help="Target meeting ('latest', filename, or search query) when using `body meeting show`",
    )
    p_mtg.add_argument("--title", default=None, help="Optional title when manually starting a meeting session")
    p_mtg.add_argument("--target", dest="target_flag", default=None, help="Target meeting filename or query for `show`")
    p_mtg.add_argument("--json", action="store_true", help="Output structured JSON")

    # body ears (aliases: transcribe, dictate) - Community Free AST-grounded local dictation
    p_ears = subparsers.add_parser(
        "ears",
        aliases=["transcribe", "dictate"],
        help="[Organ 03] Community Free 100%% local dictation & transcription grounded in symbols.db AST vocab",
    )
    p_ears.add_argument("audio_path", nargs="?", default=None, help="Optional audio file path (.wav/.m4a) for offline transcription")
    p_ears.add_argument("--status", action="store_true", help="Show active local STT backend, hotkey, macOS Fn check, and indexed AST symbol count")
    p_ears.add_argument("--hotkey", default="fn", help="Push-to-talk hotkey (default: fn; override e.g. opt+space)")
    p_ears.add_argument("--backend", default="auto", choices=["auto", "ane", "mlx", "faster_whisper"], help="Local STT backend (default: auto)")
    p_ears.add_argument("--workspace", "-w", default=None, help="Target repo directory for symbols.db AST vocab hydration (default: cwd)")
    p_ears.add_argument("--active-file", default=None, help="Explicit active file path to prioritize in P0 AST vocab")
    p_ears.add_argument("--paste", action="store_true", help="Paste AST-grounded transcript into the focused macOS app without stealing focus")
    p_ears.add_argument("--upgrade-model", action="store_true", help="Opt-in 1-command install of mlx-whisper (Apple Silicon) or faster-whisper")
    p_ears.add_argument("--add-word", dest="add_word", default=None, help="Add a custom term to ~/.whole_body_compute/vocab.txt for AST vocab fusion")
    p_ears.add_argument("--daemon", action="store_true", help="Run silently in background as a LaunchAgent (used by com.wholebodycompute.ears)")
    p_ears.add_argument("--install", action="store_true", help="Install & start com.wholebodycompute.ears background LaunchAgent (no terminal needed)")
    p_ears.add_argument("--uninstall", action="store_true", help="Stop & remove com.wholebodycompute.ears background LaunchAgent")
    p_ears.add_argument("--silence", type=float, default=1.4, help="Silence timeout in seconds for one-shot mic capture (default: 1.4)")
    p_ears.add_argument("--max-seconds", type=float, default=30.0, help="Maximum utterance duration in seconds (default: 30)")
    p_ears.add_argument("--no-highlight", action="store_true", help="Disable the visual highlight border around the active text box or window while dictating")
    p_ears.add_argument("--highlight-target", choices=["auto", "text_box", "window"], default="auto", help="Highlight target mode: focused text box with window fallback ('auto') or always window ('window')")
    p_ears.add_argument("--json", action="store_true", help="Output structured JSON receipt including AST snap proofs")

    # body hud (aliases: dashboard) # [direct-edit]
    p_tel = subparsers.add_parser(
        "hud",
        aliases=["dashboard"],
        help="[Setup] Launch living health telemetry dashboard & WebSocket server (:9383)",
    )
    p_tel.add_argument("--port", type=int, default=9383, help="Server port (default: 9383)")
    p_tel.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    p_tel.add_argument("--open", action="store_true", help="Automatically open dashboard in default browser")
    p_tel.add_argument("--logs", action="store_true", help="Print historical Readiness & Biometric state logs")
    p_tel.add_argument("--limit", type=int, default=20, help="Number of log entries to display")
    p_tel.add_argument("--json", action="store_true", help="Output structured JSON")

    # body coach (aliases: progress)
    p_coach = subparsers.add_parser(
        "coach",
        aliases=["progress"],
        help="[Metrics] Adaptive Progress & Coach scorecard (Trial vs Power Builder, Zero-RAM safe)",
    )
    p_coach.add_argument("--mode", choices=["auto", "trial", "power"], default="auto", help="Coach mode (default: auto)")
    p_coach.add_argument("--days", type=int, default=30, help="Historical audit lookback days (default: 30)")
    p_coach.add_argument("--window", default="all", help="Shield savings window (all, 24h, 7d, 30d; default: all)")
    p_coach.add_argument("--hours", type=float, default=5.0, help="Coverage gap lookback hours (default: 5.0)")
    p_coach.add_argument("--include-benchmarks", action="store_true", help="Include benchmark/test artifacts")
    p_coach.add_argument("--json", action="store_true", help="Output structured JSON")

    # body logs (aliases: history)
    p_hist = subparsers.add_parser(
        "logs",
        aliases=["history"],
    )
    p_hist.add_argument("--limit", "-n", type=int, default=25, help="Number of entries to show (default: 25)")
    p_hist.add_argument("--transitions", "-t", action="store_true", help="Only show state transition events")
    p_hist.add_argument("--json", action="store_true", help="Output structured JSON")

    # body perfusion (aliases: glymphatic, ram-hygiene)
    p_perf = subparsers.add_parser(
        "perfusion",
        aliases=["glymphatic", "ram-hygiene"],
    )
    p_perf.add_argument("--evict", action="store_true", help="Evict idle Tier-1/Tier-2 model servers into Darwin Inactive File Cache")
    p_perf.add_argument("--recycle-tachycardic", "--recycle", action="store_true", help="Recycle Tier-0 autonomic processes exhibiting tachycardia (>120%% CPU)")
    p_perf.add_argument("--dry-run", action="store_true", help="Preview evictable model RAM without terminating processes")
    p_perf.add_argument("--prewarm", metavar="MODEL", help="Trigger Cephalic Phase Predictive Pre-Warm for a specific model")
    p_perf.add_argument("--ttl", default="auto", help="Idle keep_alive TTL for pre-warmed model (default: auto)")
    p_perf.add_argument("--cold-starts", action="store_true", help="Display cold-start telemetry and adaptive keep-warm policies")
    p_perf.add_argument("--json", action="store_true", help="Output structured JSON")

    # body immune-hook --phase [pre|post]
    p_ihook = subparsers.add_parser(
        "immune-hook",
    )
    p_ihook.add_argument("--phase", choices=["pre", "post"], default="pre", help="Hook lifecycle phase")

    # body context (aliases: csi, watchdog) - Drill-down bloat & step debugger
    p_ctx = subparsers.add_parser(
        "context",
        aliases=["csi", "watchdog"],
        help="[Metrics] Thread saturation (CSI), bloat debugger & model leaderboard (--by-model)",
    )
    p_ctx.add_argument("--conv-id", metavar="CONV_ID", help="Target conversation ID or prefix")
    p_ctx.add_argument("--all", action="store_true", help="Inspect all recent conversations")
    p_ctx.add_argument("--limit", type=int, default=5, help="Number of recent conversations to inspect (default: 5)")
    p_ctx.add_argument("--auto", action="store_true", help="Automatically trigger 'body flush --auto' if context is YELLOW or RED")
    p_ctx.add_argument("--insights", "--analytics", action="store_true", dest="insights", help="Generate longitudinal root-cause bloat attribution and continuous improvement insights")
    p_ctx.add_argument("--by-model", "--models", action="store_true", dest="by_model", help="Empirical multi-model leaderboard across transcript.jsonl logs")
    p_ctx.add_argument("--include-subagents", action="store_true", dest="include_subagents", help="Merge invoke_subagent child cohorts into the main model table")
    p_ctx.add_argument("--window", default=None, help="Reporting window for --by-model (1h, 24h, 7d, 30d, all; default: 30d)")
    p_ctx.add_argument("--receipt", action="store_true", help="Print compact Markdown receipt when paired with --by-model")
    p_ctx.add_argument("--output", dest="output_path", metavar="PATH", help="Optional output path to write Markdown leaderboard report")
    p_ctx.add_argument("--json", action="store_true", help="Output structured JSON")

    # body flush (aliases: handoff)
    p_fl = subparsers.add_parser(
        "flush",
        aliases=["handoff"],
        help="[Metrics] Glymphatic state capsule handoff & zero-click thread reset",
    )
    p_fl.add_argument("--conv-id", metavar="CONV_ID", help="Target conversation ID or prefix")
    p_fl.add_argument("--goal", help="Active goal override")
    p_fl.add_argument("--milestone", help="Active milestone override")
    p_fl.add_argument("--next-step", help="Immediate next action override")
    p_fl.add_argument("--artifact", action="append", dest="artifacts", help="Additional artifact file path to SHA-256 hash (repeatable)")
    p_fl.add_argument("--slack-thread", help="External Slack thread URL or thread_ts")
    p_fl.add_argument("--auto", action="store_true", help="Zero-Click Handoff (now the default for `body flush`; kept as a backwards-compatible alias)")
    p_fl.add_argument("--spawn", dest="spawn", action="store_true", default=None, help="Explicitly spawn a fresh conversation and paste/submit the handoff prompt (default unless --no-spawn)")
    p_fl.add_argument("--no-spawn", dest="no_spawn", action="store_true", help="Copy to clipboard without opening/submitting a new conversation tab")
    p_fl.add_argument("--no-submit", dest="no_submit", action="store_true", help="Paste into the new conversation composer without pressing Enter")
    p_fl.add_argument("--app", dest="spawn_app", default="Antigravity", help="Target IDE/Agent app for auto-handoff / --spawn (default: Antigravity)")
    p_fl.add_argument("--model", dest="model", default=None, help="Model tier or ID for spawned conversation (default: inherit active conversation model)")
    p_fl.add_argument("--evict-models", action="store_true", help="Also trigger Selective Vascular Perfusion idle model eviction")
    p_fl.add_argument("--feature", default=None, help="Explicitly attribute flush to a feature (and set it active)")
    p_fl.add_argument("--no-feature", action="store_true", help="Skip automatic feature attribution for this flush")
    p_fl.add_argument("--json", action="store_true", help="Output structured JSON")

    # body scorecard (aliases: report, metrics, kpi) - Primary Consolidated Evaluation Command
    p_rep = subparsers.add_parser(
        "scorecard",
        aliases=["report", "metrics", "kpi"],
        help="[Metrics] Primary 5-pillar KPI scorecard (Turn Inflation, CSI, BBB Shield, Local %%, FTR)",
    )
    p_rep.add_argument("--window", default=None, help="Primary reporting window (1h, 24h, 7d, 30d, all; default: 24h, or 30d with --by-model)")
    p_rep.add_argument("--trend", default="7d", help="Trend comparison window (default: 7d)")
    p_rep.add_argument("--conv-id", dest="conv_id", metavar="CONV_ID", help="Target conversation ID or prefix")
    p_rep.add_argument("--by-model", "--models", action="store_true", dest="by_model", help="Empirical multi-model leaderboard across transcript.jsonl logs")
    p_rep.add_argument("--subscriptions", "--quota", action="store_true", dest="subscriptions", help="Subscription tier & 5-hour burst right-sizing check ($200 20x vs $100 5x vs $20 Pro)")
    p_rep.add_argument("--days", type=int, default=28, help="Historical lookback window in days for --subscriptions (default: 28)")
    p_rep.add_argument("--no-benchmarks", action="store_false", dest="include_benchmarks", default=True, help="Exclude benchmark sessions from --subscriptions burst rollup")
    p_rep.add_argument("--include-subagents", action="store_true", dest="include_subagents", help="Merge invoke_subagent child cohorts into the main model table")
    p_rep.add_argument("--write", "--sync", dest="write_ledger", action="store_true", default=True, help="Write .agents/METRICS.md ledger (default: True)")
    p_rep.add_argument("--no-write", dest="write_ledger", action="store_false", help="Do not write .agents/METRICS.md")
    p_rep.add_argument("--output", dest="output_path", metavar="PATH", help="Optional custom output path for Markdown ledger")
    p_rep.add_argument("--receipt", action="store_true", help="Print compact End-of-Session Handoff Receipt format")
    p_rep.add_argument("--json", action="store_true", help="Output structured JSON")

    # body audit-spend (aliases: audit, roi, finops) - Cross-Harness Spend, Shield Sync & Opportunity Audit
    p_fin = subparsers.add_parser(
        "audit-spend",
        aliases=["audit", "roi", "finops"],
        help="[Metrics] Cross-harness agent spend, verified WBC shield & opportunity audit",
    )
    p_fin.add_argument("--days", type=int, default=30, help="Historical window in days to scan (default: 30)")
    p_fin.add_argument(
        "--price-per-m",
        type=float,
        default=None,
        dest="price_per_m",
        help="Override input USD per 1M tokens (default: logged per-model API rates, $5/1M fallback)",
    )
    p_fin.add_argument(
        "--seats",
        type=int,
        default=None,
        help="Number of seats for team annual projection (default: 1 personal; pass >1 for team rows)",
    )
    p_fin.add_argument("--top", type=int, default=5, help="Number of costliest sessions to display (default: 5)")
    p_fin.add_argument(
        "--unshielded-only",
        action="store_true",
        dest="unshielded_only",
        help="Analyze only unshielded sessions as if WBC were not yet active",
    )
    p_fin.add_argument(
        "--include-benchmarks",
        action="store_true",
        dest="include_benchmarks",
        help="Include synthetic benchmark, SWE-bench, AgentDojo, and /tmp test sessions in spend audit",
    )
    p_fin.add_argument("--no-color", action="store_true", dest="no_color", help="Disable ANSI terminal colors")
    p_fin.add_argument(
        "--no-telemetry",
        "--offline",
        action="store_true",
        dest="no_telemetry",
        help="Skip anonymous audit completion telemetry",
    )
    p_fin.add_argument(
        "--import",
        dest="import_paths",
        action="append",
        default=[],
        metavar="PATH",
        help="Opt-in offline cloud export to include (`conversations.json`, `.zip`, Anthropic billing `.csv`, or `auto`)",
    )
    p_fin.add_argument(
        "--auto-downloads",
        dest="auto_downloads",
        action="store_true",
        help="Opt-in: auto-discover recent Claude.ai `.zip`/`conversations.json` & Anthropic Console `.csv` files in ~/Downloads",
    )
    p_fin.add_argument(
        "--cloud",
        action="store_true",
        help="Opt-in: also query Anthropic Admin API (requires ANTHROPIC_ADMIN_API_KEY or --anthropic-admin-key)",
    )
    p_fin.add_argument(
        "--anthropic-admin-key",
        dest="anthropic_admin_key",
        default=None,
        metavar="KEY",
        help="Anthropic Organization Admin API key for cloud usage/cost report",
    )
    p_fin.add_argument(
        "--lowering",
        action="store_true",
        help="Analyze deterministic Bash/tool loops for Tier 0/1 code lowering vs WBC Linux Shield savings",
    )
    p_fin.add_argument(
        "--ci-dir",
        dest="ci_dir",
        default=None,
        metavar="PATH",
        help="Optional path to exported CI Claude Code JSONL transcripts to audit exclusively",
    )
    p_fin.add_argument(
        "--grok",
        action="store_true",
        dest="grok",
        help="Include deep Grok Bot (sand) weekly quota, per-bot activity & Task-to-Code / $0 Metal offload audit",
    )
    p_fin.add_argument(
        "--grok-dir",
        dest="grok_dir",
        default=None,
        metavar="PATH",
        help="Optional custom Grok Bot persistence directory",
    )
    p_fin.add_argument(
        "--by-client",
        action="store_true",
        dest="by_client",
        help="Include per-client FinOps API Proxy cost, savings & retainer margin breakdown",
    )
    p_fin.add_argument(
        "--client",
        dest="client_slug",
        default=None,
        metavar="SLUG",
        help="Filter FinOps API Proxy breakdown to a single client slug",
    )
    p_fin.add_argument(
        "--sync-edge",
        action="store_true",
        dest="sync_edge",
        help="Pull zero-prompt numeric usage receipts from gateway.wholebodycompute.com before auditing",
    )
    p_fin.add_argument(
        "--edge-url",
        dest="edge_url",
        default="https://gateway.wholebodycompute.com",
        help="Override FinOps Edge Gateway URL for --sync-edge",
    )
    p_fin.add_argument("--export-receipt", dest="export_receipt", metavar="PATH", help="Optional path to write a shareable Markdown FinOps ROI receipt")
    p_fin.add_argument("--json", action="store_true", help="Output structured JSON")

    # body replay [--last 7d | --days N] [--sync] [--bench] [--mine-leaks] [--export-fixtures PATH] [--json]
    p_rep = subparsers.add_parser(
        "replay",
        help="[FinOps] Deterministic $0.00 offline trace replay, corpus sync & leak-mining engine",
    )
    p_rep.add_argument(
        "--last",
        "--window",
        dest="window",
        default=None,
        help="Lookback window (e.g. 24h, 7d, 30d, all; default: 7d for trace replay, all for corpus commands)",
    )
    p_rep.add_argument(
        "--days",
        type=float,
        default=None,
        help="Explicit lookback window in days (overrides --last/--window)",
    )
    p_rep.add_argument(
        "--harness",
        choices=["antigravity", "claude_code", "codex", "hermes"],
        default=None,
        help="Optional harness filter",
    )
    p_rep.add_argument(
        "--top",
        type=int,
        default=None,
        help="Max leaky threads/leaks/fixtures to return (default: 5 for trace replay, 10 for leak mining)",
    )
    p_rep.add_argument(
        "--max-sessions",
        dest="max_sessions",
        type=int,
        default=200,
        help="Maximum recent sessions to scan (default: 200)",
    )
    p_rep.add_argument("--claude-dir", dest="claude_dir", default=None, help="Override Claude Code projects dir")
    p_rep.add_argument("--codex-dir", dest="codex_dir", default=None, help="Override Codex sessions dir")
    p_rep.add_argument("--hermes-dir", dest="hermes_dir", default=None, help="Override Hermes sessions dir")
    p_rep.add_argument("--brain-dir", dest="brain_dir", default=None, help="Override Antigravity brain dir")
    p_rep.add_argument(
        "--sync",
        action="store_true",
        help="Incrementally index new immune_audit.jsonl + transcripts into replay_corpus.db",
    )
    p_rep.add_argument(
        "--bench",
        action="store_true",
        help="Run <300ms zero-model hook/slicer evaluation over the indexed corpus",
    )
    p_rep.add_argument(
        "--mine-leaks",
        dest="mine_leaks",
        action="store_true",
        help="Surface top unintercepted bloat & high-bounce false positives",
    )
    p_rep.add_argument(
        "--export-fixtures",
        dest="export_fixtures",
        default=None,
        metavar="PATH",
        help="Export anonymized top leak cases as deterministic pytest JSON fixtures",
    )
    p_rep.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Max events to evaluate for --bench (default: 1000)",
    )
    p_rep.add_argument(
        "--tool",
        default=None,
        help="Optional tool name filter for --bench",
    )
    p_rep.add_argument("--json", action="store_true", help="Output structured JSON")

    # body spend [--window 7d|30d|all] [--sync-providers] [--open] [--json]
    p_spend = subparsers.add_parser(
        "spend",
        help="[Metrics] Universal AI spend, 3-tier savings range & compute conditioning receipt",
    )
    p_spend.add_argument(
        "--window",
        choices=["7d", "30d", "all"],
        default="30d",
        help="Lookback window (7d, 30d, all; default: 30d)",
    )
    p_spend.add_argument(
        "--sync-providers",
        action="store_true",
        dest="sync_providers",
        help="Sync configured read-only Provider Usage APIs (Anthropic, OpenAI, OpenRouter)",
    )
    p_spend.add_argument(
        "--open",
        action="store_true",
        help="Open the live Spend & Savings dashboard tab in default browser",
    )
    p_spend.add_argument("--json", action="store_true", help="Output structured JSON")

    # body lower - Transcript-to-Code Scaffolder
    p_low = subparsers.add_parser(
        "lower",
        help="[FinOps] Lower recurring Claude Code Bash loops into a deterministic Tier 0/1 Python runner",
    )
    p_low.add_argument(
        "session",
        nargs="?",
        default=None,
        help="Optional path to a Claude Code session .jsonl transcript to lower",
    )
    p_low.add_argument(
        "--from-audit",
        action="store_true",
        dest="from_audit",
        help="Scan transcripts via `audit-spend --lowering` and scaffold the top recurring procedural loop",
    )
    p_low.add_argument(
        "--ci-dir",
        dest="ci_dir",
        default=None,
        metavar="PATH",
        help="Optional path to exported CI Claude Code JSONL transcripts",
    )
    p_low.add_argument(
        "--out",
        dest="out",
        default=None,
        metavar="PATH",
        help="Output path for the generated Tier 0/1 Python runner (default: scripts/<workflow>_runner.py)",
    )
    p_low.add_argument(
        "--name",
        dest="name",
        default=None,
        help="Optional workflow name/slug override for the generated runner",
    )
    p_low.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="Preview the generated Python runner without writing to disk",
    )
    p_low.add_argument("--json", action="store_true", help="Output structured JSON")

    # body team-sync (aliases: hive-sync, share-exemplars)
    p_sync = subparsers.add_parser(
        "team-sync",
        aliases=["hive-sync", "share-exemplars"],
    )
    p_sync.add_argument("--path", default=".agents/team_exemplars.jsonl", help="Path to shared team exemplars JSONL ledger")
    p_sync.add_argument("--json", action="store_true", help="Output structured JSON")

    # body update
    p_upd = subparsers.add_parser(
        "update",
        help="[Core] Check PyPI for a newer version of whole-body-compute and upgrade in-place",
    )
    p_upd.add_argument("--check", action="store_true", help="Only check if an update is available")
    p_upd.add_argument("--dry-run", action="store_true", help="Print the upgrade command without running it")
    p_upd.add_argument("--json", action="store_true", help="Emit JSON output")
