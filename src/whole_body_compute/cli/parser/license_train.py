"""License, morning brief, and Pal training subparsers."""

from __future__ import annotations

import argparse


def register_license_and_train(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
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
        "--status",
        dest="show_status",
        action="store_true",
        help="Show active license tier and activation status (default)",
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
