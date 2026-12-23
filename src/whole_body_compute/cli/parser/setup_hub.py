"""Setup, doctor, reflex, and PalWorkflow Hub subparsers."""

from __future__ import annotations

import argparse


def register_setup_and_hub(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_beg = subparsers.add_parser(
        "begin",
        aliases=["init", "awaken", "start"],
        help="[Setup] 60s workspace awakening: wire Blood-Brain Barrier hooks & FinOps ROI receipt",
    )
    p_beg.add_argument("target", nargs="?", default=None, help="Target workspace directory (default: current directory)")
    p_beg.add_argument("--workspace", "-w", dest="workspace_opt", default=None, help="Target workspace directory (alias for target)")
    p_beg.add_argument("--dry-run", action="store_true", help="Preview hook & rule wiring without writing files")
    p_beg.add_argument("--skip-audit", action="store_true", help="Skip retroactive 30-day FinOps spend audit")
    p_beg.add_argument("--force", "--force-rules", dest="force_rules", action="store_true", help="Force refresh existing hook configurations")
    p_beg.add_argument("--days", type=int, default=30, help="Historical window in days for FinOps receipt (default: 30)")
    p_beg.add_argument("--price-per-m", type=float, default=5.0, dest="price_per_m", help="Frontier input USD per 1M tokens (default: 5.0)")
    p_beg.add_argument("--seats", type=int, default=10, help="Number of team seats for annual projection (default: 10)")
    p_beg.add_argument(
        "--telemetry-tier",
        type=int,
        choices=[0, 1, 2],
        default=None,
        dest="telemetry_tier",
        help="Sovereign telemetry consent tier (0=Local 100%% on-device, 1=Vitals daily rollup, 2=Procedural DNA learning cards)",
    )
    p_beg.add_argument("--no-daemon", action="store_true", dest="no_daemon", help="Skip auto-installing background LaunchAgents")
    p_beg.add_argument("--global-only", action="store_true", dest="global_only", help="Refresh only global user-level hooks without touching cwd")
    p_beg.add_argument(
        "--ci",
        action="store_true",
        default=None,
        dest="ci_mode",
        help="Force zero-dependency headless CI/container bootstrap mode (<200ms)",
    )
    p_beg.add_argument(
        "--no-ci",
        action="store_false",
        dest="ci_mode",
        help="Disable headless CI/container auto-detection even when CI env vars are set",
    )
    p_beg.add_argument(
        "--headless-claude",
        action="store_true",
        dest="headless_claude",
        help="Alias for --ci: wire headless Claude Code hooks & emit CI FinOps receipt",
    )
    p_beg.add_argument(
        "--claude-desktop",
        action="store_true",
        default=None,
        dest="claude_desktop",
        help="Wire ultra-lean (<450-tok) MCP Quota Bouncer into Claude Desktop config",
    )
    p_beg.add_argument(
        "--no-claude-desktop",
        action="store_false",
        dest="claude_desktop",
        help="Skip auto-wiring Claude Desktop MCP Quota Bouncer during `body begin`",
    )
    p_beg.add_argument(
        "--autocompact-pct",
        type=int,
        default=None,
        dest="autocompact_pct",
        help="Set CLAUDE_AUTOCOMPACT_PCT_OVERRIDE in ~/.claude/settings.json (default: 40 if unset; 0 to opt out)",
    )
    p_beg.add_argument("--json", action="store_true", help="Output structured JSON")

    # body doctor (aliases: status, organs)
    p_doc = subparsers.add_parser(
        "doctor",
        aliases=["status", "organs"],
        help="[Setup] Concurrent 5-Organ anatomical health audit (--exercise, --chaos, --export)",
    )
    p_doc.add_argument("--json", action="store_true", help="Output structured JSON")
    p_doc.add_argument("--exercise", action="store_true", help="Also run closed-loop 5-step reflex exercise")
    p_doc.add_argument("--chaos", "--gauntlet", dest="chaos", action="store_true", help="Also run adversarial ChaosOrganFuzzer stress suite")
    p_doc.add_argument(
        "--fix-hooks",
        action="store_true",
        dest="fix_hooks",
        help="Deduplicate redundant workspace .cursor/hooks.json WBC entries when global hooks are wired",
    )
    p_doc.add_argument(
        "--export",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Export sanitized 0600 diagnostic bundle (.json + .md) to PATH or ~/.whole_body_compute/diagnostics/",
    )
    p_doc.add_argument(
        "--send",
        action="store_true",
        help="Upload sanitized diagnostic bundle to Whole Body Compute support intake and print WBC-DIAG-XXXXXX receipt ID",
    )
    p_doc.add_argument(
        "--fetch",
        dest="fetch",
        default=None,
        metavar="RECEIPT_ID",
        help="Fetch a submitted diagnostic bundle by receipt ID (WBC-DIAG-XXXXXX)",
    )
    p_doc.add_argument(
        "--anonymize-paths",
        dest="anonymize_paths",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Hash private repo/directory segments (defaults to true when --send is active)",
    )
    p_doc.add_argument(
        "--days",
        type=int,
        default=7,
        help="Lookback window in days for savings, per-gate telemetry, and hygiene audit (default: 7)",
    )

    # body tips (aliases: pro-tips, guide, playbook)
    p_tips = subparsers.add_parser(
        "tips",
        aliases=["pro-tips", "guide", "playbook"],
        help="[Setup] Power-user Pro Tips playbook, CLAUDE.md rules snippet & web docs link",
    )
    p_tips.add_argument(
        "topic",
        nargs="?",
        default=None,
        help="Optional topic filter (git, context, desktop, voice, metal, bbb, workflows, skills)",
    )
    p_tips.add_argument("--random", "-r", action="store_true", help="Show a single random Pro Tip")
    p_tips.add_argument("--rules", action="store_true", help="Print copy-paste CLAUDE.md / agent rules snippet")
    p_tips.add_argument("--open", action="store_true", help="Open https://wholebodycompute.com/docs in default browser")
    p_tips.add_argument("--json", action="store_true", help="Output structured JSON")

    # body exercise (aliases: reflex) - hidden (use `body doctor --exercise` or `body reflex stats`)
    p_ex = subparsers.add_parser(
        "exercise",
        aliases=["reflex"],
    )
    p_ex.add_argument("action", nargs="?", choices=["stats"], default=None, help="Optional sub-action (e.g. 'stats' for SpinalReflexGate scorecard)")
    p_ex.add_argument("--json", action="store_true", help="Output structured JSON")

    # body chaos (aliases: gauntlet) - hidden (use `body doctor --chaos`)
    p_chaos = subparsers.add_parser(
        "chaos",
        aliases=["gauntlet"],
    )
    p_chaos.add_argument("--json", action="store_true", help="Output structured JSON")

    # body rem-sleep (aliases: remsleep, consolidate, nightly) - hidden power-user command
    p_rem = subparsers.add_parser(
        "rem-sleep",
        aliases=["remsleep", "consolidate", "nightly"],
    )
    p_rem.add_argument("--dry-run", action="store_true", help="Run without triggering long GPU training runs")
    p_rem.add_argument("--force-lora", action="store_true", help="Force full Metal GPU LoRA distillation even if 0 new pairs were harvested")
    p_rem.add_argument("--min-eval", type=float, default=1.0, help="Minimum LocalBench SMB gate threshold")
    p_rem.add_argument("--json", action="store_true", help="Output structured JSON")

    # body candidates (aliases: candidate, recipes) # [direct-edit]
    p_cand = subparsers.add_parser(
        "candidates",
        aliases=["candidate", "recipes"],
        help="[Workflow] Inspect, discover, or promote staged ambient workflow candidates",
    )
    p_cand.add_argument("--discover", action="store_true", help="Run on-demand motif discovery across ambient transitions journal & Foveal Memory OCR")
    p_cand.add_argument("--promote", metavar="CANDIDATE_ID", help="Validate and promote a candidate YAML into active recipes/")
    p_cand.add_argument("--as-skill", action="store_true", dest="as_skill", help="Also export the promoted recipe as a portable Skill Bundle (.agents/skills/ + .skill.zip)")
    p_cand.add_argument("--share", action="store_true", help="Also harvest & export sanitized Procedural DNA learning card to telemetry outbox")
    p_cand.add_argument("--json", action="store_true", help="Output structured JSON")

    # body pull <org/recipe> (covered by `body hub pull`)
    p_pull = subparsers.add_parser(
        "pull",
    )
    p_pull.add_argument("recipe_ref", help="Recipe reference (<org>/<recipe> or <recipe>, e.g. wbc/github-pr-triage)")
    p_pull.add_argument("--version", dest="version_pin", default=None, help="Pin exact semver version to pull")
    p_pull.add_argument("--hub-url", dest="hub_url", default=None, help="Override Hub index.json URL or local path")
    p_pull.add_argument("--install-dir", dest="install_dir", default=None, help="Custom installation directory")
    p_pull.add_argument("--trust-key", dest="trust_key", default=None, help="Trust third-party publisher key (<key_id>=<public_key_b64>)")
    p_pull.add_argument("--ignore-compat", dest="ignore_compat", action="store_true", help="Allow pulling recipes targeting another OS")
    p_pull.add_argument("--force", action="store_true", help="Re-verify and overwrite even if already installed")
    p_pull.add_argument("--dry-run", action="store_true", help="Verify cryptographic signatures without writing to disk")
    p_pull.add_argument("--offline", action="store_true", help="Resolve strictly against bundled offline signed Hub seed catalog")
    p_pull.add_argument("--json", action="store_true", help="Output structured JSON")

    # body search [query...] (covered by `body hub search`)
    p_search = subparsers.add_parser(
        "search",
    )
    p_search.add_argument("query", nargs="*", default=[], help="Search keywords (e.g. github, linear, stripe, slack)")
    p_search.add_argument("--tag", default=None, help="Filter by recipe tag (e.g. git, finops, devops, browser)")
    p_search.add_argument("--app", default=None, help="Filter by macOS bundle ID, app name, or CLI binary")
    p_search.add_argument("--tier", default=None, help="Filter by dominant execution tier (TIER_0_LOCAL, TIER_1_HEADLESS_API, TIER_2_SEMANTIC_UI)")
    p_search.add_argument("--hub-url", dest="hub_url", default=None, help="Override Hub index.json URL or local path")
    p_search.add_argument("--offline", action="store_true", help="Search bundled offline signed Hub seed catalog")
    p_search.add_argument("--json", action="store_true", help="Output structured JSON")

    # body publish <recipe.yaml> (covered by `body hub publish`)
    p_pub = subparsers.add_parser(
        "publish",
    )
    p_pub.add_argument("recipe_path", help="Path to PalWorkflow YAML/JSON file to validate and sign")
    p_pub.add_argument("--namespace", "-n", default=None, help="Publisher namespace/org slug (default: recipe namespace or 'community')")
    p_pub.add_argument("--out-dir", dest="out_dir", default=None, help="Output directory for signed bundle (.yaml + .manifest.json)")
    p_pub.add_argument("--key-path", dest="key_path", default=None, help="Custom Ed25519 publisher key JSON path")
    p_pub.add_argument("--no-keygen", dest="no_keygen", action="store_true", help="Fail instead of auto-generating a publisher key if none exists")
    p_pub.add_argument("--sanitize", action="store_true", help="Run Procedural DNA text sanitizer on notes/descriptions before Zero-PII audit")
    p_pub.add_argument("--upload", action="store_true", help="POST signed recipe bundle to remote registry endpoint")
    p_pub.add_argument("--registry-url", dest="registry_url", default=None, help="Remote registry publish endpoint URL")
    p_pub.add_argument("--dry-run", action="store_true", help="Validate and sign in-memory without writing files")
    p_pub.add_argument("--json", action="store_true", help="Output structured JSON")

    # body hub <list|search|pull|publish|verify|installed|keygen|trust> [targets...]
    p_hub = subparsers.add_parser(
        "hub",
        help="[Workflow] Signed $0.00 PalWorkflow Recipe Hub (list, search, pull, publish, verify)",
    )
    p_hub.add_argument(
        "hub_action",
        nargs="?",
        default="list",
        choices=["list", "search", "pull", "publish", "verify", "installed", "keygen", "trust"],
        help="Hub subcommand (default: list)",
    )
    p_hub.add_argument("targets", nargs="*", default=[], help="Target arguments for the selected Hub subcommand")
    p_hub.add_argument("--namespace", "-n", default=None, help="Publisher namespace/org slug")
    p_hub.add_argument("--version", dest="version_pin", default=None, help="Exact semver version pin")
    p_hub.add_argument("--tag", default=None, help="Tag filter")
    p_hub.add_argument("--app", default=None, help="App/bundle_id/CLI filter")
    p_hub.add_argument("--tier", default=None, help="Execution tier filter")
    p_hub.add_argument("--hub-url", dest="hub_url", default=None, help="Override Hub index.json URL or local path")
    p_hub.add_argument("--install-dir", dest="install_dir", default=None, help="Custom installation directory")
    p_hub.add_argument("--out-dir", dest="out_dir", default=None, help="Output directory for signed publish bundle")
    p_hub.add_argument("--key-path", dest="key_path", default=None, help="Custom Ed25519 publisher key JSON path")
    p_hub.add_argument("--trust-key", dest="trust_key", default=None, help="Trust third-party publisher key (<key_id>=<public_key_b64>)")
    p_hub.add_argument("--allow-untrusted-key", dest="allow_untrusted_key", action="store_true", help="Verify cryptographic self-consistency without requiring keyring pin")
    p_hub.add_argument("--ignore-compat", dest="ignore_compat", action="store_true", help="Allow pulling recipes targeting another OS")
    p_hub.add_argument("--sanitize", action="store_true", help="Sanitize descriptions/notes during publish")
    p_hub.add_argument("--upload", action="store_true", help="Upload signed bundle to registry endpoint")
    p_hub.add_argument("--registry-url", dest="registry_url", default=None, help="Remote registry publish endpoint")
    p_hub.add_argument("--force", action="store_true", help="Force overwrite on pull")
    p_hub.add_argument("--dry-run", action="store_true", help="Dry-run verification without disk writes")
    p_hub.add_argument("--offline", action="store_true", help="Use bundled offline signed Hub seed catalog")
    p_hub.add_argument("--json", action="store_true", help="Output structured JSON")

    # body telemetry (aliases: dna, learnings) # [direct-edit]
    p_dna = subparsers.add_parser(
        "telemetry",
        aliases=["dna", "learnings"],
    )
    p_dna.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=[
            "status",
            "show",
            "stats",
            "harvest",
            "sync",
            "flush",
            "inspect",
            "generalize",
            "compact",
            "opt-in",
            "opt-out",
            "enable",
            "disable",
            "reset-id",
        ],
        help="Telemetry action (default: status)",
    )
    p_dna.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Recipe ID or YAML path for 'generalize' (e.g. ambient_client_package_upload)",
    )
    p_dna.add_argument(
        "--tier",
        type=int,
        choices=[0, 1, 2],
        default=None,
        help="Consent tier for opt-in/opt-out (0=Local, 1=Vitals, 2=Procedural DNA)",
    )
    p_dna.add_argument(
        "--max-mb",
        dest="max_mb",
        type=float,
        default=15.0,
        help="Maximum telemetry storage budget in MB for compact (default: 15.0)",
    )
    p_dna.add_argument(
        "--retention-days",
        dest="retention_days",
        type=int,
        default=7,
        help="Retention window in days for compact (default: 7)",
    )
    p_dna.add_argument("--port", type=int, default=9383, help="Dashboard server port (default: 9383)")
    p_dna.add_argument("--host", default="127.0.0.1", help="Dashboard server host (default: 127.0.0.1)")
    p_dna.add_argument(
        "--cloud",
        action="store_true",
        help="Include live PostHog Cloud Project #730830 external funnel, limit-hit, and conversion stats",
    )
    p_dna.add_argument("--open", action="store_true", help="Automatically open dashboard in default browser")
    p_dna.add_argument("--logs", action="store_true", help="Print historical Readiness & Biometric state logs")
    p_dna.add_argument("--limit", type=int, default=20, help="Number of log entries to display")
    p_dna.add_argument("--json", action="store_true", help="Output structured JSON")

    # body stats (aliases: usage, analytics)
    p_stats = subparsers.add_parser(
        "stats",
        aliases=["usage", "analytics"],
    )
    p_stats.add_argument("--json", action="store_true", help="Output structured JSON")
    p_stats.add_argument(
        "--cloud",
        action="store_true",
        help="Include live PostHog Cloud Project #730830 external funnel, limit-hit, and conversion stats",
    )
