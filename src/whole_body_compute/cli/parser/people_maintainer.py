"""People CRM and maintainer feature/release/UAT subparsers."""

from __future__ import annotations

import argparse
import importlib.util
import sys


def _has_optional_module(module_name: str) -> bool:
    if sys.modules.get(module_name, True) is None:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def register_people_and_maintainer(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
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
    if _has_optional_module("whole_body_compute.features"):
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
    if _has_optional_module("whole_body_compute.releases"):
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
            help="Deploy target: site|app|app-uat|pro_wheel_r2|pro_wheel|pypi|python|uat|all|full-uat or CSV list (default: all)",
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
    if _has_optional_module("whole_body_compute.uat"):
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
            help="UAT profile or suite (release|upgrade|diagnostics|chaos|feature:<suite>, default: release)",
        )
        p_uat.add_argument("--host", default=None, help="Named UAT host (from ~/.whole_body_compute/uat_hosts.toml)")
        p_uat.add_argument(
            "--hosts",
            default=None,
            help="Comma-separated UAT host names or SSH targets for multi-login runs (e.g. alex,alex-user)",
        )
        p_uat.add_argument("--local", action="store_true", help="Run UAT on the local Mac instead of SSH")
        p_uat.add_argument("--dmg", default=None, help="Path to Whole-Body-Compute.dmg")
        p_uat.add_argument("--allow-unnotarized", action="store_true", help="Allow ad-hoc/unnotarized DMG")
        p_uat.add_argument("--skip-license-gate", action="store_true", help="Skip license activation gate")
        p_uat.add_argument("--no-restore", action="store_true", help="Skip post-UAT state restore (lab hosts only)")
        p_uat.add_argument("--reset-tcc", action="store_true", help="Reset TCC permissions (explicit lab hosts only)")
        p_uat.add_argument("--watch", action="store_true", help="Stream UAT output live")
        p_uat.add_argument("--dry-run", action="store_true", help="Run diagnostics UAT against a local mock server")
        p_uat.add_argument("--skip-ui", action="store_true", help="Skip live Dashboard UI click-through gate")
        p_uat.add_argument("--skip-github", action="store_true", help="Skip GitHub feedback issue verification gate")
        p_uat.add_argument(
            "--auto-close-issues",
            action="store_true",
            help="Auto-close matched [UAT] GitHub feedback issues after verification",
        )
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
