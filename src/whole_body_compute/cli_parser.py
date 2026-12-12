"""
Argument parser and subcommand definitions for the Whole Body Compute CLI (`body` / `wbc`).
"""

from __future__ import annotations

import argparse
import importlib.util

from whole_body_compute import __version__
from whole_body_compute.doctor import (
    check_organ_brainstem,
    check_organ_circadian,
    check_organ_heart,
    check_organ_hippocampus,
    check_organ_immune_system,
    check_organ_mouth_and_ears,
    check_organ_nervous_system,
    check_organ_prefrontal,
    check_organ_skeleton,
    check_organ_the_eyes,
    check_organ_the_hands,
)

SINGLE_ORGAN_DISPATCH = {
    "heart": check_organ_heart,
    "skeleton": check_organ_skeleton,
    "brainstem": check_organ_brainstem,
    "prefrontal": check_organ_prefrontal,
    "nervous": check_organ_nervous_system,
    "voice": check_organ_mouth_and_ears,
    "eyes": check_organ_the_eyes,
    "hippocampus": check_organ_hippocampus,
    "memory": check_organ_hippocampus,
    "hands": check_organ_the_hands,
    "bbb": check_organ_immune_system,
    "immune": check_organ_immune_system,
    "circadian": check_organ_circadian,
    "sleep": check_organ_circadian,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="body",
        description="Whole Body Compute - 5-Organ Sovereign Agent Runtime",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Power-user & plumbing commands (all active, run `body <cmd> --help`):\n"
            "  Local Metal & Git : implement, loop, commit, checkpoint, rem-sleep, radix-cache, perfusion\n"
            "  Telemetry & Hub   : stats, telemetry, logs, team-sync, search, pull, publish, airlock\n"
            "  Diagnostics/Hooks : exercise, chaos, arena, immune-hook, import-screenpipe\n"
            "  Legacy Organ Alias: skeleton, brainstem, prefrontal, nervous, voice, hippocampus, immune, circadian, sleep"
        ),
    )
    parser.add_argument("--version", action="version", version=f"body (whole-body-compute) {__version__}")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # body begin (aliases: init, awaken, start)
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

    # body people (aliases: contacts, relationships)
    p_people = subparsers.add_parser(
        "people",
        aliases=["contacts", "relationships"],
        help="[Organ 04] Sovereign Relationship Memory (5-Gate warm builder & circle search)",
    )
    p_people.add_argument("query", nargs="*", help="Optional topic or name query (e.g. 'local models', 'mcp')")
    p_people.add_argument(
        "--circle",
        default="tech_builder",
        help="Relationship circle filter (tech_builder, personal_sacred, sparring_partner, all, or custom circle)",
    )
    p_people.add_argument("--limit", type=int, default=10, help="Max contacts to return (Community: top 5, Pro: unlimited)")
    p_people.add_argument("--copy", type=int, default=None, help="Copy rank #N's 2-line DM opener to clipboard")
    p_people.add_argument("--cta", default=None, help="Custom CTA line (or '' for no link) for DM opener")
    p_people.add_argument("--import", dest="import_path", default=None, help="Import archive (.jsonl, .csv, or .zip) and save path to people_config.json")
    p_people.add_argument("--sent", default=None, help="Mark a person as contacted today (30-day cooldown)")
    p_people.add_argument("--allow", default=None, help="Explicitly allow/un-quarantine a person")
    p_people.add_argument("--quarantine", default=None, help="Explicitly quarantine a person from suggestions")
    p_people.add_argument("--note", default="", help="Optional note when marking sent or updating a contact")
    p_people.add_argument("--include-contacted", action="store_true", help="Include people already DM'd recently")
    p_people.add_argument("--sync", action="store_true", help="Re-sync relationship graph from configured archive")
    p_people.add_argument("--capture", action="store_true", help="[Pro] Capture live browser reply from Organ 03 Foveal DOM")
    p_people.add_argument("--json", action="store_true", help="Output structured JSON")

    # body feature (alias: features)
    if importlib.util.find_spec("whole_body_compute.features") is not None:
        p_feat = subparsers.add_parser(
            "feature",
            aliases=["features"],
            help="[Organ 04] Feature attribution ledger (track, list, show, log, status, tag)",
        )
        p_feat.add_argument(
            "action",
            nargs="?",
            default="list",
            choices=["track", "untrack", "active", "list", "show", "log", "status", "tag", "discover", "delete"],
            help="Feature action (default: list)",
        )
        p_feat.add_argument("target", nargs="?", default=None, help="Feature name/key (or new status for `status`)")
        p_feat.add_argument("extra", nargs="?", default=None, help="Optional extra argument (e.g. new status)")
        p_feat.add_argument("--repo", default=None, help="Repository name")
        p_feat.add_argument("--tags", default="", help="Comma-separated feature tags")
        p_feat.add_argument("--status", dest="filter_status", default=None, help="Filter or set feature status")
        p_feat.add_argument("--summary", default="", help="Event summary for `log`")
        p_feat.add_argument("--source-kind", default="manual", help="Source kind for `log`")
        p_feat.add_argument("--source-id", default=None, help="Source ID for `log`")
        p_feat.add_argument("--tokens", type=int, default=0, help="Tokens to attribute")
        p_feat.add_argument("--tokens-saved", type=int, default=0, help="Tokens saved to attribute")
        p_feat.add_argument("--cost", type=float, default=0.0, help="Cost USD to attribute")
        p_feat.add_argument("--csi", type=float, default=None, help="CSI score to attribute")
        p_feat.add_argument("--duration", type=float, default=0.0, help="Duration seconds to attribute")
        p_feat.add_argument("--since-hours", type=int, default=24, help="Lookback window for `tag`")
        p_feat.add_argument("--no-llm", action="store_true", help="Disable local LLM classifier during `tag`")
        p_feat.add_argument(
            "--sort",
            choices=["status", "tokens", "cost", "time", "events", "bbb", "recent"],
            default="status",
            help="Sort order for `list` (default: status - active first, then tokens saved)",
        )
        p_feat.add_argument(
            "--compact",
            action="store_true",
            help="Fold 0-delta commit-only shipped features into a single summary line",
        )
        p_feat.add_argument("--json", action="store_true", help="Output structured JSON")

    # body release (alias: releases) - internal-only via open-core module check
    if importlib.util.find_spec("whole_body_compute.releases") is not None:
        p_rel = subparsers.add_parser(
            "release",
            aliases=["releases"],
            help="[Organ 04] Release attribution ledger & deterministic ship runner",
        )
        p_rel.add_argument(
            "action",
            nargs="?",
            default="list",
            choices=[
                "list",
                "status",
                "where",
                "readiness",
                "show",
                "new",
                "create",
                "use",
                "clear",
                "add",
                "remove",
                "group",
                "backfill",
                "preflight",
                "uat",
                "ship",
                "draft",
                "update-site",
            ],
            help="Release action (default: list)",
        )
        p_rel.add_argument("target_arg", nargs="?", default=None, help="Release key or version (e.g. 0.1.14)")
        p_rel.add_argument("--title", default=None, help="Human-readable release title")
        p_rel.add_argument(
            "--channel",
            choices=["site", "app", "pypi", "full"],
            default=None,
            help="Release channel (site|app|pypi|full)",
        )
        p_rel.add_argument("--status", dest="release_status", default=None, help="Filter or set release status")
        p_rel.add_argument("--base-ref", dest="base_ref", default=None, help="Base git tag/ref for commit grouping")
        p_rel.add_argument("--no-activate", action="store_true", help="Do not set new release as active")
        p_rel.add_argument("--feature", default=None, help="Feature key or comma-separated feature keys")
        p_rel.add_argument("--commit", default=None, help="Commit SHA to attach or remove")
        p_rel.add_argument("--kind", default=None, help="Item kind (feature|commit|site_change|app_change|manual)")
        p_rel.add_argument("--id", dest="item_id", default=None, help="Item identifier for `add` / `remove`")
        p_rel.add_argument("--summary", default="", help="Summary text for `add`")
        p_rel.add_argument("--auto", action="store_true", help="Auto-discover git commits/features since base ref")
        p_rel.add_argument("--local-llm", action="store_true", help="Use local Metal LLM classification during `group`")
        p_rel.add_argument(
            "--target",
            default="all",
            help="Deploy target: site|app|app-uat|pypi|uat|all|full-uat or comma-separated list (default: all)",
        )
        p_rel.add_argument("--yes", action="store_true", help="Execute live release mutations (default: dry-run)")
        p_rel.add_argument("--resume", action="store_true", help="Skip targets already marked ok on this release")
        p_rel.add_argument("--reuse-dmg", action="store_true", help="Reuse existing dist/Whole-Body-Compute.dmg")
        p_rel.add_argument("--adhoc", action="store_true", help="Build ad-hoc native DMG instead of notarizing")
        p_rel.add_argument("--allow-dirty", action="store_true", help="Allow uncommitted edits in target-owned paths")
        p_rel.add_argument(
            "--allow-unreleased-appcast",
            action="store_true",
            help="Allow site deploy when site/appcast.xml points to an unpublished GitHub release",
        )
        p_rel.add_argument(
            "--require-uat",
            action="store_true",
            help="Fail preflight/ship if no verified UAT receipt matches the current DMG",
        )
        p_rel.add_argument(
            "--skip-uat",
            action="store_true",
            help="Bypass UAT verification checks in preflight/ship",
        )
        p_rel.add_argument("--uat-host", default=None, help="Named UAT host for `ship --target full-uat|app-uat`")
        p_rel.add_argument("--uat-local", action="store_true", help="Run UAT locally during `ship`")
        p_rel.add_argument("--uat-profile", default="release", help="UAT profile for `ship` (default: release)")
        p_rel.add_argument("--host", default=None, help="Named UAT host for `release uat`")
        p_rel.add_argument("--local", action="store_true", help="Run `release uat` on the local Mac")
        p_rel.add_argument("--profile", default="release", help="UAT profile for `release uat` (release|upgrade)")
        p_rel.add_argument("--dmg", default=None, help="Explicit DMG path for `release uat`")
        p_rel.add_argument(
            "--allow-unnotarized",
            action="store_true",
            help="Allow ad-hoc/unnotarized DMG during `release uat`",
        )
        p_rel.add_argument(
            "--skip-license-gate",
            action="store_true",
            help="Skip license activation gate during `release uat`",
        )
        p_rel.add_argument("--watch", action="store_true", help="Stream UAT output while running")
        p_rel.add_argument("--no-github", action="store_true", help="Skip GitHub release lookup during `backfill`")
        p_rel.add_argument("--no-network", action="store_true", help="Skip PyPI/GitHub network checks during `status`")
        p_rel.add_argument(
            "--no-local-llm",
            action="store_true",
            help="Skip local Metal (:9379) readiness summary during `status`",
        )
        p_rel.add_argument("--events", action="store_true", help="Include release_events audit log in `show`")
        p_rel.add_argument("-i", "--instruction", default=None, help="Instruction for `draft` or `update-site`")
        p_rel.add_argument("--model", default=None, help="Local model override for `status`, `draft`, or `update-site`")
        p_rel.add_argument("--apply", action="store_true", help="Apply drafted notes or site updates")
        p_rel.add_argument("--json", action="store_true", help="Output structured JSON")

    # body uat - internal-only via open-core module check
    if importlib.util.find_spec("whole_body_compute.uat") is not None:
        p_uat = subparsers.add_parser(
            "uat",
            help="[Internal] Standardized macOS UAT runner and named SSH host management",
        )
        p_uat.add_argument(
            "action",
            nargs="?",
            default="run",
            choices=["run", "check-host", "list", "host"],
            help="UAT action (default: run)",
        )
        p_uat.add_argument(
            "subaction",
            nargs="?",
            default=None,
            help="Sub-action (e.g. `add` or `list` for `host`, or host name for `check-host`)",
        )
        p_uat.add_argument(
            "target_name",
            nargs="?",
            default=None,
            help="Host name for `body uat host add <name>`",
        )
        p_uat.add_argument(
            "--profile",
            default="release",
            help="UAT profile or suite (release|upgrade|chaos|feature:<suite>, default: release)",
        )
        p_uat.add_argument("--host", default=None, help="Named UAT host (from ~/.whole_body_compute/uat_hosts.toml)")
        p_uat.add_argument("--local", action="store_true", help="Run UAT on the local Mac instead of SSH")
        p_uat.add_argument("--dmg", default=None, help="Path to Whole-Body-Compute.dmg")
        p_uat.add_argument("--allow-unnotarized", action="store_true", help="Allow ad-hoc/unnotarized DMG")
        p_uat.add_argument("--skip-license-gate", action="store_true", help="Skip license activation gate")
        p_uat.add_argument("--no-restore", action="store_true", help="Skip post-UAT state restore (lab hosts only)")
        p_uat.add_argument("--reset-tcc", action="store_true", help="Reset TCC permissions (explicit lab hosts only)")
        p_uat.add_argument("--watch", action="store_true", help="Stream UAT output live")
        p_uat.add_argument("--ssh", default=None, help="SSH host/alias for `body uat host add <name>`")
        p_uat.add_argument(
            "--personal",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Mark host as personal (enforces always_restore=True; default: --personal)",
        )
        p_uat.add_argument(
            "--allow-reset-tcc",
            action="store_true",
            help="Allow --reset-tcc on this host (dedicated lab Mac only)",
        )
        p_uat.add_argument("--license-key-file", default=None, help="Path to UAT license key file")
        p_uat.add_argument("--notes", default="", help="Optional notes for the named UAT host")
        p_uat.add_argument("--default", action="store_true", help="Set host as the default UAT host")
        p_uat.add_argument("--json", action="store_true", help="Output structured JSON")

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
    p_fl.add_argument("--auto", action="store_true", help="Zero-Click Handoff: spawn fresh conversation + paste & submit prompt, pbcopy, IPC, TTS")
    p_fl.add_argument("--spawn", dest="spawn", action="store_true", default=None, help="Explicitly spawn a fresh conversation and paste/submit the handoff prompt")
    p_fl.add_argument("--no-spawn", dest="no_spawn", action="store_true", help="Copy to clipboard without opening/submitting a new conversation tab")
    p_fl.add_argument("--no-submit", dest="no_submit", action="store_true", help="Paste into the new conversation composer without pressing Enter")
    p_fl.add_argument("--app", dest="spawn_app", default="Antigravity", help="Target IDE/Agent app for --auto / --spawn (default: Antigravity)")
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

    # body license (aliases: tier, pricing, upgrade, plan, activate)
    p_lic = subparsers.add_parser(
        "license",
        aliases=["tier", "pricing", "upgrade", "plan", "activate"],
        help="[Account] Inspect or activate Whole Body Compute Pro / Team / Enterprise license tier",
    )
    p_lic.add_argument(
        "license_key_pos",
        nargs="?",
        default=None,
        metavar="POLAR_KEY",
        help="Optional Polar.sh license key for `body activate <POLAR_KEY>` or `activate` sub-action for `body license activate <POLAR_KEY>`",
    )
    p_lic.add_argument(
        "license_key_extra",
        nargs="?",
        default=None,
        help=argparse.SUPPRESS,
    )
    p_lic.add_argument(
        "--set-tier",
        dest="set_tier",
        choices=["community", "pro", "team", "enterprise"],
        help="Switch active PLG tier (community, pro, team, enterprise)",
    )
    p_lic.add_argument(
        "--activate",
        "--key",
        dest="activate_key",
        metavar="POLAR_KEY",
        help="Activate a Polar.sh license key (e.g. WBC-PRO-XXXX-YYYY)",
    )
    p_lic.add_argument(
        "--org-id",
        dest="polar_org_id",
        metavar="ORG_UUID",
        help="Polar.sh Organization UUID (or set WBC_POLAR_ORG_ID)",
    )
    p_lic.add_argument(
        "--deactivate",
        dest="deactivate",
        action="store_true",
        help="Deactivate license on this machine and revert to Community tier",
    )
    p_lic.add_argument(
        "--offline",
        dest="offline",
        action="store_true",
        help="Verify license key offline without contacting api.polar.sh",
    )
    p_lic.add_argument(
        "--wheel-path",
        dest="wheel_path",
        metavar="WHEEL_PATH",
        help="Install whole-body-compute-pro from a local .whl archive (air-gapped Enterprise support)",
    )
    p_lic.add_argument(
        "--wheel-url",
        dest="wheel_url",
        metavar="WHEEL_URL",
        help="Override Polar-gated wheel endpoint URL (default: https://pro.wholebodycompute.com/v1/wheel)",
    )
    p_lic.add_argument(
        "--no-install-wheel",
        dest="no_install_wheel",
        action="store_true",
        help="Activate license key without installing or downloading the Pro plugin wheel",
    )
    p_lic.add_argument(
        "--reinstall-wheel",
        dest="reinstall_wheel",
        action="store_true",
        help="Re-download or reinstall whole-body-compute-pro into the current Python environment",
    )
    p_lic.add_argument(
        "--check-feature",
        dest="check_feature",
        metavar="FEATURE",
        help="Check if a specific feature is allowed under the current tier",
    )
    p_lic.add_argument(
        "--daily-interceptions",
        dest="daily_interceptions",
        type=int,
        default=0,
        help="Simulated daily BBB interception count for feature gate check",
    )
    p_lic.add_argument(
        "--daily-silicon-offloads",
        dest="daily_silicon_offloads",
        type=int,
        default=0,
        help="Simulated daily local silicon offloads count for feature gate check",
    )
    p_lic.add_argument(
        "--daily-anti-cheat-blocks",
        dest="daily_anti_cheat_blocks",
        type=int,
        default=0,
        help="Simulated daily Anti-Reward-Hacking blocks count for feature gate check",
    )
    p_lic.add_argument(
        "--open",
        "--checkout",
        dest="open_checkout",
        nargs="?",
        const="pro",
        choices=["pro", "team", "enterprise"],
        help="Open Polar checkout link in browser (default: pro) and log upgrade checkout intent",
    )
    p_lic.add_argument(
        "--no-browser",
        dest="no_browser",
        action="store_true",
        help="Print tracked checkout URL without launching a browser window",
    )
    p_lic.add_argument(
        "--verbose",
        "-v",
        dest="verbose",
        action="store_true",
        help="Show full license details, quotas, ROI payback, and tier comparison table",
    )
    p_lic.add_argument("--json", action="store_true", help="Output structured JSON")

    # body brief [--channel <name>] [--speak] [--approve] [--yes] [--window <window>] [--json]
    p_brief = subparsers.add_parser(
        "brief",
        aliases=["duet", "morning"],
        help="[Workflow] <30s Local Metal morning/channel briefing (Eyes + Hippocampus + Git + FinOps)",
    )
    p_brief.add_argument(
        "--channel",
        "-c",
        default="morning",
        help="Optional channel/topic filter (e.g. morning, engineering, finops, security, all; default: morning)",
    )
    p_brief.add_argument(
        "--speak",
        action="store_true",
        help="Speak the <30-second briefing aloud via local neural TTS",
    )
    p_brief.add_argument(
        "--voice",
        default="Christopher",
        help="Local neural TTS persona for --speak (default: Christopher)",
    )
    p_brief.add_argument(
        "--speed",
        type=float,
        default=1.35,
        help="Spoken playback velocity for --speak (default: 1.35)",
    )
    p_brief.add_argument(
        "--approve",
        action="store_true",
        help="Run Human-in-the-Loop approval gate for suggested actions & staged PalWorkflow promotions",
    )
    p_brief.add_argument(
        "--yes",
        "-y",
        "--auto-approve",
        dest="auto_approve",
        action="store_true",
        help="Automatically approve suggested actions and candidate promotions when paired with --approve",
    )
    p_brief.add_argument(
        "--window",
        "-w",
        default="24h",
        help="FinOps/metrics window slice (default: 24h)",
    )
    p_brief.add_argument("--json", action="store_true", help="Output structured JSON")

    # body train [compile|export|run|list|<workflow_name>] [target] [...]
    p_train = subparsers.add_parser(
        "train",
        aliases=["training"],
        help="[Workflow] Compile/export/run zero-token desktop flows or open Teach-by-Showing notepad",
    )
    p_train.add_argument(
        "workflow_name",
        nargs="?",
        default=None,
        help="Subcommand (`compile`, `export`, `run`, `list`) or Teach-by-Showing workflow name (omit to open Ready lobby)",
    )
    p_train.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Source transcript/log/YAML path (for `compile`) or flow name/path (for `run` / `export`)",
    )
    p_train.add_argument(
        "--name",
        default=None,
        help="Compiled flow name (required for `body train compile`)",
    )
    p_train.add_argument(
        "--app",
        default=None,
        help="Target macOS application name override",
    )
    p_train.add_argument(
        "--pid",
        type=int,
        default=None,
        help="Optional target application PID",
    )
    p_train.add_argument(
        "--var",
        action="append",
        default=None,
        help="Variable override key=value (repeatable)",
    )
    p_train.add_argument(
        "--var-env",
        action="append",
        default=None,
        help="Secret variable from environment: ENV_NAME or flow_key=ENV_NAME (never passed in argv, redacted in output)",
    )
    p_train.add_argument(
        "--host",
        type=str,
        default=None,
        help="Run flow on remote Mac via multiplexed SSH ControlMaster (e.g. old-laptop)",
    )
    p_train.add_argument(
        "--wake",
        dest="wake",
        action="store_true",
        default=None,
        help="Wake display via caffeinate before running (default when --host is set)",
    )
    p_train.add_argument(
        "--no-wake",
        dest="wake",
        action="store_false",
        help="Disable automatic display wake on --host",
    )
    p_train.add_argument(
        "--activate",
        action="store_true",
        default=False,
        help="Activate target app before step 0",
    )
    p_train.add_argument(
        "--body-bin",
        type=str,
        default=None,
        help="Override path to body CLI binary (local or remote)",
    )
    p_train.add_argument(
        "--flows-dir",
        default=None,
        help="Directory for compiled flows (default: .wbc/flows)",
    )
    p_train.add_argument(
        "-o",
        "--out",
        default=None,
        help="Explicit output path for `body train compile` or `body train export`",
    )
    p_train.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview compiled JSON or exported Python script without writing files or consuming free quota",
    )
    p_train.add_argument(
        "--heal-capsule",
        action="store_true",
        help="Emit compact self-healing failure capsule with live candidate elements on step failure",
    )
    p_train.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Default per-step wait/assert timeout in seconds (default: 5.0)",
    )
    p_train.add_argument(
        "--start",
        action="store_true",
        help="Start recording immediately instead of opening the Ready lobby",
    )
    p_train.add_argument(
        "--stop",
        action="store_true",
        help="Stop active training session and save workflow YAML",
    )
    p_train.add_argument(
        "--cancel",
        action="store_true",
        help="Cancel active training session without saving",
    )
    p_train.add_argument(
        "--status",
        action="store_true",
        help="Show active training session status",
    )
    p_train.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output",
    )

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

    # body savings [--json] [--bot <bot>] [--project <name_or_path>] [--today] [--window <w>] [--leaderboard] [--reset] # [direct-edit]
    p_savings = subparsers.add_parser(
        "savings",
        help="[Metrics] Live Local Metal Shield ledger & token/USD/time receipt",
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

    # body loop <goal> [-m <model>] [-t <max_turns>] [--json]
    p_loop = subparsers.add_parser(
        "loop",
    )
    p_loop.add_argument("goal", help="Engineering goal or bug-fix objective")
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

    # Skills Telemetry, Token-Tax Audit & Cold-Storage Pruner
    p_skills = subparsers.add_parser(
        "skills",
        aliases=["skill"],
        help="[Workflow] Audit skill token tax, manage FTS5 skills vault, export recipes, and prune dormant skills",
    )
    p_skills.add_argument(
        "action",
        nargs="?",
        choices=[
            "audit",
            "prune",
            "restore",
            "archive",
            "export",
            "prune-mcp",
            "restore-mcp",
            "vault",
            "run",
        ],
        default="audit",
        help=(
            "Action: audit (default), vault (init|shelve|restore|query|status), "
            "run (<name> --goal ...), export (<recipe_or_id>), prune (shelve 0-use skills), "
            "prune-mcp (shelve 0-use MCP servers), restore (<name> or 'all'), "
            "restore-mcp (<name> or 'all'), archive (list shelf)"
        ),
    )
    p_skills.add_argument(
        "targets",
        nargs="*",
        help="Skill name(s) / vault subcommand & args, or recipe path/name to export",
    )
    p_skills.add_argument(
        "--vault-dir",
        dest="vault_dir",
        default=None,
        help="Override SkillsVault root directory (default: ~/.whole_body_compute/skills_vault)",
    )
    p_skills.add_argument(
        "--skills-dir",
        dest="skills_dirs",
        action="append",
        default=None,
        help="Active skills directory to scan/shelve from (repeatable)",
    )
    p_skills.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=5,
        help="Max FTS5 sections returned by `body skills vault query` (default: 5)",
    )
    p_skills.add_argument(
        "--skill",
        dest="skill_filter",
        default=None,
        help="Filter `body skills vault query` results to a specific skill name",
    )
    p_skills.add_argument(
        "--goal",
        dest="goal",
        default=None,
        help="Execution goal/query for `body skills run <name> --goal ...`",
    )
    p_skills.add_argument(
        "--mode",
        dest="mode",
        choices=["auto", "local", "slice", "frontier"],
        default="auto",
        help="Execution mode for `body skills run` (default: auto from frontmatter)",
    )
    p_skills.add_argument(
        "--output-dir",
        dest="output_dir",
        default=None,
        help="Output root directory for `body skills export` (default: .agents/skills)",
    )
    p_skills.add_argument(
        "--no-zip",
        dest="no_zip",
        action="store_true",
        help="Skip creating `<slug>.skill.zip` archive during `body skills export`",
    )
    p_skills.add_argument(
        "--max-convs",
        dest="max_convs",
        type=int,
        default=0,
        help="Maximum conversation count threshold for automatic pruning (default: 0)",
    )
    p_skills.add_argument(
        "--include-protected",
        dest="include_protected",
        action="store_true",
        help="Allow pruning protected core skills when 0-use",
    )
    p_skills.add_argument(
        "--all",
        dest="show_all",
        action="store_true",
        help="Include built-in Antigravity skills in audit, or shelve/restore all in vault",
    )
    p_skills.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Preview skills that would be shelved/run without mutating files",
    )
    p_skills.add_argument("--json", action="store_true", help="Emit structured JSON output")

    # Individual organ subcommands (canonical 5-Organ surface visible; legacy 10-organ aliases suppressed in --help)
    visible_organ_help = {
        "heart": "[Organ 01] Thermal pressure, Unified RAM, swap & hardware vitals",
        "eyes": "[Organ 03] Foveal AXUIElement DOM inspection & live app snapshots",
        "hands": "[Organ 03] Zero-cursor background GUI actuation & tactile verification",
        "memory": "[Organ 04] DotMemory WAL remember/recall, deja-vu & timeline rewind",
        "bbb": "[Organ 05] Blood-Brain Barrier shield audit (--tools, --blocked, --blob)",
    }
    for organ_key in SINGLE_ORGAN_DISPATCH:
        if organ_key in visible_organ_help:
            p_org = subparsers.add_parser(
                organ_key,
                help=visible_organ_help[organ_key],
            )
        else:
            p_org = subparsers.add_parser(organ_key)
        p_org.add_argument("--json", action="store_true", help="Output structured JSON")
        if organ_key in ("eyes", "hands"):
            p_org.add_argument("--app", type=str, default=None, help="Target application name (e.g. 'Claude', 'Muse', 'Google Chrome')")
            p_org.add_argument("--title", type=str, default=None, help="Target window or browser tab title substring")
            p_org.add_argument("--pid", type=int, default=None, help="Target process ID")
            p_org.add_argument("--max-elements", type=int, default=None, help="Maximum interactive elements to capture (default: 10 or 40)")
            p_org.add_argument("--filter", type=str, default=None, help="Filter elements by case-insensitive substring on role, title, value, or description")
            p_org.add_argument(
                "--click",
                "--click-title",
                "--act",
                dest="click",
                type=str,
                default=None,
                help="Click element by ID (e.g. 'e1') or label substring (aliases: --click-title, --act)",
            )
            p_org.add_argument(
                "--click-label",
                dest="click_label",
                type=str,
                default=None,
                help="Click element by label/title/description resolved fresh at actuation time (eliminates eN ID drift)",
            )
            p_org.add_argument(
                "--role",
                dest="role",
                type=str,
                default=None,
                help="Optional AXRole filter (e.g. AXButton, AXTextField, AXCheckBox) for --click-label / --type-into",
            )
            p_org.add_argument(
                "--click-xy",
                "--xy",
                dest="click_xy",
                type=str,
                default=None,
                help="Click exact coordinates 'x,y' (alias: --xy)",
            )
            p_org.add_argument("--hover", type=str, default=None, help="Hover over element ID ('e1') or coordinates 'x,y' to reveal context controls")
            p_org.add_argument("--right-click", dest="right_click", type=str, default=None, help="Right-click element ID or 'x,y' to open context menu")
            p_org.add_argument("--attach", type=str, default=None, help="Attach file via macOS NSOpenPanel Go-to-folder sheet injection")
            p_org.add_argument("--chain", type=str, default=None, help="Compound macro chain (e.g. 'click:e5,paste:Hello,hotkey:enter,wait-reply:5')")
            p_org.add_argument("--floating", action="store_true", help="Include floating windows, system dialogs, and popovers")
            p_org.add_argument("--status-bar", dest="status_bar", action="store_true", help="Include menu bar items and extras (AXExtrasMenuBar)")
            p_org.add_argument("--type", dest="type_text", type=str, default=None, help="Type text into targeted or focused input")
            p_org.add_argument(
                "--type-into",
                dest="type_into",
                nargs=2,
                metavar=("TARGET", "TEXT"),
                default=None,
                help="Atomically focus target (<e_id|label>), type/set text, and verify value changed",
            )
            p_org.add_argument("--paste", dest="paste_text", type=str, default=None, help="Atomically paste text via clipboard Cmd+V (fast React/ProseMirror injection)")
            p_org.add_argument(
                "--paste-stdin",
                dest="paste_stdin",
                action="store_true",
                help="Read paste text from stdin (zero argv/ps exposure; uses direct AXValue injection first)",
            )
            p_org.add_argument("--scroll", dest="scroll", choices=["up", "down", "top", "bottom"], default=None, help="Scroll window/view up/down/top/bottom via AXScroll + Quartz")
            p_org.add_argument("--scroll-amount", dest="scroll_amount", type=int, default=None, help="Number of scroll lines/ticks for --scroll (default: 5)")
            p_org.add_argument("--scroll-target", dest="scroll_target", type=str, default=None, help="Target element ID or label substring to scroll inside/at")
            p_org.add_argument("--hotkey", "--key", dest="hotkey", type=str, default=None, help="Dispatch key chord (e.g. 'cmd+n', 'cmd+shift+p', 'escape', 'enter')")
            p_org.add_argument("--menu", dest="menu", type=str, default=None, help="Trigger menu item (e.g. 'View > Hide Sidebar') via AXPress in <3ms")
            p_org.add_argument("--submit", action="store_true", help="Send Return/Enter keystroke after clicking or typing")
            p_org.add_argument("--read-last", dest="read_last", action="store_true", help="Extract latest meaningful text blocks from window")
            p_org.add_argument("--wait-reply", dest="wait_reply", type=float, default=None, help="Wait up to TIMEOUT seconds for target app response stream to settle")
            p_org.add_argument(
                "--no-cursor",
                "--background",
                dest="no_cursor",
                action="store_true",
                help="Lock actuation to zero-cursor background mode (AXPress, AXValue, CGEventPostToPid, Chrome DOM; never move physical cursor)",
            )
            p_org.add_argument(
                "--allow-cursor",
                "--allow-focus-steal",
                dest="allow_focus_steal",
                action="store_true",
                help="Allow physical Quartz cursor/focus fallback on background windows when human HID is idle",
            )
            p_org.add_argument("--daemon", dest="daemon", action="store_true", help="Run warm Unix socket daemon (~/.whole_body_compute/foveal.sock) + default-on AmbientWorkflowObserver")
            p_org.add_argument("--no-ambient", dest="no_ambient", action="store_true", help="Disable passive AmbientWorkflowObserver when running `body eyes --daemon`")
            p_org.add_argument(
                "--install-app",
                dest="install_app",
                action="store_true",
                help="Download, verify (pinned SHA-256 + Team ID Y25SHBA3P5), and install Whole Body Compute.app + wire LaunchAgents",
            )
            p_org.add_argument(
                "--from-source",
                dest="from_source",
                action="store_true",
                help="Build Whole Body Compute.app locally from macos/WholeBodyCompute during `--install-app`",
            )
            p_org.add_argument(
                "--system",
                dest="system",
                action="store_true",
                help="Install Whole Body Compute.app to /Applications instead of ~/Applications",
            )
            p_org.add_argument(
                "--app-url",
                dest="app_url",
                type=str,
                default=None,
                help="Override notarized Whole-Body-Compute zip URL for `--install-app`",
            )
            p_org.add_argument(
                "--app-sha256",
                dest="app_sha256",
                type=str,
                default=None,
                help="Override expected 64-char SHA-256 hex digest for `--install-app`",
            )
        if organ_key in ("memory", "hippocampus"):
            p_org.add_argument(
                "--remember",
                "--add",
                dest="remember",
                metavar="FACT",
                help="Store a technical fact or preference in Whole Body Compute Hippocampus DotMemory",
            )
            p_org.add_argument(
                "--recall",
                "--query",
                dest="recall",
                metavar="QUERY",
                help="Search and recall facts from Whole Body Compute Hippocampus DotMemory",
            )
            p_org.add_argument(
                "--deja-vu",
                dest="deja_vu",
                metavar="ERROR",
                help="Check memories and episodic timeline for prior bug occurrences",
            )
            p_org.add_argument(
                "--rewind",
                dest="rewind",
                metavar="QUERY",
                help="Rewind episodic timeline by query",
            )
            p_org.add_argument(
                "--decay",
                action="store_true",
                help="Apply Ebbinghaus salience decay and archive stale memories",
            )
            p_org.add_argument(
                "--decompose",
                dest="decompose",
                metavar="TRANSCRIPT",
                help="Decompose voice memo transcript into atomic notes, tickets, and questions",
            )
            p_org.add_argument(
                "--where",
                dest="where",
                metavar="SYMBOL_OR_CONCEPT",
                help="Locate a symbol or concept in symbols.db (read-only) and print file:line anchors",
            )
            p_org.add_argument(
                "--docs",
                dest="docs",
                metavar="QUERY",
                help="Search heading-chunked .agents/*.md doc sections and print file:Lx-Ly anchors",
            )
            p_org.add_argument(
                "--limit",
                dest="where_limit",
                type=int,
                default=10,
                help="Max results returned by --where / --docs (default: 10)",
            )
            p_org.add_argument(
                "--refresh-hot-map",
                dest="refresh_hot_map",
                action="store_true",
                help="Regenerate code-derived Hot-Map cards and print the compact reference block",
            )
            p_org.add_argument(
                "--stats",
                dest="stats",
                action="store_true",
                help="Show unified stats for Hippocampus DotMemory, body flush capsules, symbols.db, and reflex_gates.sqlite",
            )
        if organ_key in ("bbb", "immune"):
            p_org.add_argument(
                "--bot",
                default="all",
                help="Filter receipt to one bot/source (agy, claude, claude-desktop, desktop, cursor, codex, api) or all traffic (default: all)",
            )
            p_org.add_argument(
                "--hooks",
                action="store_true",
                help="Show expanded WBC pre/post hook trail with bot tags and gate reasons",
            )
            p_org.add_argument(
                "--watch",
                "--stream",
                dest="watch",
                action="store_true",
                help="Stream live Blood-Brain Barrier hook events in the terminal (Ctrl+C for session receipt)",
            )
            p_org.add_argument(
                "--prompt",
                dest="show_prompt",
                action="store_true",
                help="Include the first line / opening words of the prompt on live --watch events",
            )
            p_org.add_argument(
                "--window",
                default="all",
                help="Filter audit records by time window (e.g. 1h, 2h, 24h, all; default: all)",
            )
            p_org.add_argument(
                "--tools",
                action="store_true",
                help="Breakdown hook invocations by tool name (counts, allowed, intercepted, percentages)",
            )
            p_org.add_argument(
                "--blocked",
                action="store_true",
                help="Show top blocked files / commands and their reasons",
            )
            p_org.add_argument(
                "--blob",
                dest="blob",
                metavar="BLOB_ID",
                default=None,
                help="Recover lossless secret-redacted raw lines from the Airlock Blob Vault by SHA-256 prefix",
            )
            p_org.add_argument(
                "--lines",
                dest="lines",
                metavar="START:END",
                default=None,
                help="1-indexed inclusive line range for --blob recovery (e.g. 120:180; default: 1:160)",
            )
            p_org.add_argument(
                "--rotate-logs",
                dest="rotate_logs",
                action="store_true",
                help="Rotate oversized immune_audit.jsonl while preserving recent tail and .1/.2 archives",
            )

    # body proxy - Local FinOps API Proxy Gateway (127.0.0.1:9381)
    p_proxy = subparsers.add_parser(
        "proxy",
        help="[FinOps] Start or inspect the local 127.0.0.1:9381 Anthropic/OpenAI FinOps API Proxy",
    )
    p_proxy.add_argument(
        "proxy_action",
        nargs="?",
        default="start",
        choices=["start", "serve", "status", "report"],
        help="Proxy action (default: start)",
    )
    p_proxy.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_proxy.add_argument("--port", type=int, default=9381, help="Bind port (default: 9381)")
    p_proxy.add_argument("--anti-slop", action="store_true", dest="anti_slop", help="Enable opt-in prose em-dash & invisible-mark hygiene")
    p_proxy.add_argument("--chore-router", action="store_true", dest="chore_router", help="Enable Pro Bicameral Chore Router (Haiku / $0 Metal)")
    p_proxy.add_argument("--daemon", action="store_true", help="Install/start com.wholebodycompute.proxy LaunchAgent")
    p_proxy.add_argument("--tunnel", action="store_true", help="Expose via cloudflared quick tunnel for always-on Mac Studio hosts")
    p_proxy.add_argument("--window", default="30d", help="Reporting window for `status`/`report` (default: 30d)")
    p_proxy.add_argument("--client", dest="client_slug", default=None, help="Filter `report` to a single client slug")
    p_proxy.add_argument("--json", action="store_true", help="Output structured JSON")

    # body claude-desktop-mcp - Ultra-lean stdio MCP server for Claude.app
    p_cd_mcp = subparsers.add_parser(
        "claude-desktop-mcp",
        help="[MCP] Run the <450-tok Claude Desktop Quota Bouncer stdio MCP server",
    )
    p_cd_mcp.add_argument("--db-path", default=None, help="Optional shield ledger SQLite path")
    p_cd_mcp.add_argument("--memory-db", default=None, help="Optional client memory SQLite path")

    # body memo - MeMo v1 parametric memory recall & corpus management CLI
    p_memo = subparsers.add_parser(
        "memo",
        help="[Memory] MeMo v1 parametric memory recall daemon & corpus CLI (ask, status, unload, rollback, sync)",
    )
    p_memo.add_argument(
        "--socket",
        dest="socket_path",
        default=None,
        help="Override Unix socket path for the recall daemon",
    )
    p_memo.add_argument(
        "--adapters-dir",
        dest="adapters_dir",
        default=None,
        help="Override MeMo adapters directory",
    )
    p_memo.add_argument(
        "--idle-ttl",
        dest="idle_ttl_sec",
        type=float,
        default=None,
        help="Daemon idle TTL in seconds when auto-spawning (default: 90.0)",
    )
    p_memo.add_argument("--json", action="store_true", help="Output structured JSON")
    memo_sub = p_memo.add_subparsers(dest="memo_action", metavar="<action>", required=True)

    p_memo_ask = memo_sub.add_parser(
        "ask",
        help="Query local memory - defaults to Fast Local Search (BM25 + local Gemma-4-E4B RAG)",
    )
    p_memo_ask.add_argument("question", help="Primary question to ask")
    p_memo_ask.add_argument(
        "--mode",
        choices=("auto", "rag", "lora"),
        default="auto",
        help=(
            "Answering mode: auto/rag uses Fast Local Search (BM25 + local Gemma-4-E4B RAG); "
            "lora routes to the MeMo recall daemon (default: auto)"
        ),
    )
    p_memo_ask.add_argument(
        "--db-path",
        dest="db_path",
        default=None,
        help="Override MeMo SQLite database path for Fast Local Search",
    )
    p_memo_ask.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=None,
        help="Number of BM25 chunks to retrieve in Fast Local Search (default: 4)",
    )
    p_memo_ask.add_argument(
        "--batch",
        action="extend",
        nargs="+",
        default=[],
        metavar="QUESTION",
        help="Additional questions to evaluate in a single batch RPC",
    )
    p_memo_ask.add_argument("--json", action="store_true", help="Output structured JSON")
    p_memo_ask.add_argument(
        "--cold",
        action="store_true",
        help="Unload the daemon immediately after answering (0 MB residual RAM)",
    )
    p_memo_ask.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum generated tokens per answer (default: 96)",
    )

    p_memo_status = memo_sub.add_parser("status", help="Inspect recall daemon status (no spawn)")
    p_memo_status.add_argument("--json", action="store_true", help="Output structured JSON")

    p_memo_unload = memo_sub.add_parser("unload", help="Unload the running recall daemon")
    p_memo_unload.add_argument("--json", action="store_true", help="Output structured JSON")

    p_memo_rollback = memo_sub.add_parser(
        "rollback",
        help="Roll the current adapter symlink back to the previous retained build",
    )
    p_memo_rollback.add_argument("--json", action="store_true", help="Output structured JSON")

    p_memo_sync = memo_sub.add_parser(
        "sync",
        help="Synchronize curated corpus markdown/text files into the MeMo SQLite store",
    )
    p_memo_sync.add_argument(
        "--corpus-dir",
        dest="corpus_dir",
        default=None,
        help="Override corpus directory to sync",
    )
    p_memo_sync.add_argument(
        "--db-path",
        dest="db_path",
        default=None,
        help="Override MeMo SQLite database path",
    )
    p_memo_sync.add_argument("--json", action="store_true", help="Output structured JSON")

    return parser


def setup_parser() -> argparse.ArgumentParser:
    """Construct and return the CLI argument parser."""
    return build_parser()
