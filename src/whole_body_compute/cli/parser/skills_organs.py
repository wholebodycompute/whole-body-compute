"""Skills manager and 10-organ direct inspection subparsers."""

from __future__ import annotations

import argparse

from whole_body_compute.cli.parser import SINGLE_ORGAN_KEYS


def register_skills_and_organs(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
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
            "profile",
        ],
        default="audit",
        help=(
            "Action: audit (default), profile (<code|studio|all>), vault (init|shelve|restore|query|status), "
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

    # Right-Sized Planning Standard (`body plan check/register/next/set/done/audit`)
    # Supersede legacy `plan` alias on `license` without modifying license_train.py.
    if hasattr(subparsers, "_name_parser_map"):
        subparsers._name_parser_map.pop("plan", None)
    p_plan = subparsers.add_parser(
        "plan",
        help="[Workflow] Manage SQLite work-state (`next/spark/park/set/advance/done/audit`) and T0-T3 plans (`check/register`)",
    )
    p_plan.add_argument("--json", action="store_true", help="Emit structured JSON output")
    plan_sub = p_plan.add_subparsers(dest="plan_action", metavar="<action>")

    p_plan_check = plan_sub.add_parser(
        "check",
        help="Validate a plan markdown file against the WBC Right-Sized Planning Standard (T0-T3)",
    )
    p_plan_check.add_argument("plan_path", help="Path to plan markdown file")
    p_plan_check.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_reg = plan_sub.add_parser(
        "register",
        help="Validate P0-P3 IDs, upsert plan + phases into .agents/state.db, and render views",
    )
    p_plan_reg.add_argument("plan_path", help="Path to plan markdown file")
    p_plan_reg.add_argument(
        "--pipelines-path",
        dest="pipelines_path",
        default=None,
        help="Override target ACTIVE_PIPELINES.md path (default: .agents/ACTIVE_PIPELINES.md)",
    )
    p_plan_reg.add_argument(
        "--roadmap-id",
        dest="roadmap_ids",
        action="append",
        default=None,
        help="Link plan to ROADMAP.md / state.db slug ID(s) (repeatable or comma-separated)",
    )
    p_plan_reg.add_argument(
        "--priority",
        choices=["P0", "P1", "P2", "P3"],
        default=None,
        help="Priority tier override (P0-P3)",
    )
    p_plan_reg.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_reg.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_start = plan_sub.add_parser(
        "start",
        help="Register plan, mark active in .agents/state.db, and flush to a fresh execution thread (default: gemini-helium-medium)",
    )
    p_plan_start.add_argument("plan_path", help="Path to approved plan markdown file")
    p_plan_start.add_argument(
        "--model",
        default=None,
        help="Execution thread model (default: gemini-helium-medium; pass 'inherit' to keep planning model)",
    )
    p_plan_start.add_argument(
        "--roadmap-id",
        dest="roadmap_ids",
        action="append",
        default=None,
        help="Link plan to ROADMAP.md / state.db slug ID(s) (repeatable or comma-separated)",
    )
    p_plan_start.add_argument(
        "--priority",
        choices=["P0", "P1", "P2", "P3"],
        default=None,
        help="Priority tier override (P0-P3)",
    )
    p_plan_start.add_argument(
        "--no-flush",
        action="store_true",
        help="Register and mark active without flushing to a new thread",
    )
    p_plan_start.add_argument(
        "--no-spawn",
        action="store_true",
        help="Copy handoff prompt to clipboard without spawning a new thread",
    )
    p_plan_start.add_argument(
        "--no-submit",
        action="store_true",
        help="Paste handoff prompt into the new thread without pressing Enter",
    )
    p_plan_start.add_argument(
        "--app",
        dest="spawn_app",
        default="Antigravity",
        help="Target IDE/Agent app for spawned thread (default: Antigravity)",
    )
    p_plan_start.add_argument("--conv-id", default=None, help="Target conversation ID or prefix")
    p_plan_start.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_start.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_next = plan_sub.add_parser(
        "next",
        help="Return top unblocked, non-expired work items + resume_prompt from .agents/state.db",
    )
    p_plan_next.add_argument("--limit", type=int, default=5, help="Max ready items to return (default: 5)")
    p_plan_next.add_argument(
        "--mode",
        choices=["momentum", "strategic"],
        default="momentum",
        help="Ordering mode: momentum (recency-first, default) or strategic (priority-first)",
    )
    p_plan_next.add_argument(
        "--path",
        dest="touched_paths",
        action="append",
        default=None,
        help="Optional touched path(s) for momentum affinity",
    )
    p_plan_next.add_argument("--costs", action="store_true", help="Include attributed USD spend/savings from dot_memory.db")
    p_plan_next.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_next.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_spark = plan_sub.add_parser(
        "spark",
        help="Promote an existing item or create a new active task in Now",
    )
    p_plan_spark.add_argument("title_or_id", help="Existing item ID or new task title")
    p_plan_spark.add_argument(
        "--path",
        dest="paths",
        action="append",
        default=None,
        help="Optional touched/related repo path (repeatable)",
    )
    p_plan_spark.add_argument(
        "--priority",
        choices=["P0", "P1", "P2", "P3"],
        default="P1",
        help="Priority for newly sparked item (default: P1)",
    )
    p_plan_spark.add_argument("--pin", action="store_true", help="Pin item against 72h auto-cooling")
    p_plan_spark.add_argument("--resume-prompt", dest="resume_prompt", default="", help="Next-turn resume prompt")
    p_plan_spark.add_argument(
        "--feature",
        dest="features",
        action="append",
        default=None,
        help="Feature stream key(s) to pin onto the item (repeatable)",
    )
    p_plan_spark.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_spark.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_park = plan_sub.add_parser(
        "park",
        help="Park a work item into backlog while preserving its last_touched_at timestamp",
    )
    p_plan_park.add_argument("item_id", help="Work item ID in .agents/state.db")
    p_plan_park.add_argument(
        "--keep-pin",
        action="store_true",
        default=False,
        help="Preserve pinned flag while moving item to backlog",
    )
    p_plan_park.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_park.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_set = plan_sub.add_parser(
        "set",
        help="Atomically update a work item in .agents/state.db and regenerate views",
    )
    p_plan_set.add_argument("item_id", help="Work item ID in .agents/state.db")
    p_plan_set.add_argument(
        "--status",
        choices=["backlog", "queued", "active", "blocked", "frozen", "done"],
        default=None,
        help="New item status",
    )
    p_plan_set.add_argument(
        "--priority",
        choices=["P0", "P1", "P2", "P3"],
        default=None,
        help="New item priority (P0-P3)",
    )
    p_plan_set.add_argument("--due", dest="due_at", default=None, help="Due timestamp (ISO-8601 UTC)")
    p_plan_set.add_argument("--spec", dest="spec_path", default=None, help="Spec markdown path")
    p_plan_set.add_argument("--resume-prompt", dest="resume_prompt", default=None, help="Next-turn resume prompt")
    pin_grp = p_plan_set.add_mutually_exclusive_group()
    pin_grp.add_argument("--pin", dest="pinned", action="store_true", default=None, help="Pin item against 72h auto-cooling")
    pin_grp.add_argument("--unpin", dest="pinned", action="store_false", default=argparse.SUPPRESS, help="Unpin item")
    p_plan_set.add_argument(
        "--feature",
        dest="features",
        action="append",
        default=None,
        help="Feature stream key(s) to pin onto the item (repeatable)",
    )
    p_plan_set.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_set.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_done = plan_sub.add_parser(
        "done",
        help="Mark a work item or phase done in .agents/state.db and regenerate views",
    )
    p_plan_done.add_argument("item_id", help="Work item ID in .agents/state.db")
    p_plan_done.add_argument("--phase", default=None, help="1-indexed phase number or phase title substring")
    p_plan_done.add_argument("--ref", dest="receipt_ref", default="", help="Completion receipt ref (e.g. main@<sha>)")
    p_plan_done.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_done.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_adv = plan_sub.add_parser(
        "advance",
        help="Advance a phase on a work item in .agents/state.db and regenerate views",
    )
    p_plan_adv.add_argument("item_id", help="Work item ID in .agents/state.db")
    p_plan_adv.add_argument("--phase", default=None, help="1-indexed phase number or phase title substring")
    p_plan_adv.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_adv.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_audit = plan_sub.add_parser(
        "audit",
        help="Audit .agents/state.db health (foreign keys, missing spec_path, expired/past-due dates)",
    )
    p_plan_audit.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_audit.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plan_review = plan_sub.add_parser(
        "review",
        help="Build a Roadmap Review & Hormozi Limiting-Factor dossier for your agent",
    )
    p_plan_review.add_argument(
        "--days",
        type=int,
        default=30,
        help="Lookback window in days for git/effort analysis (default: 30)",
    )
    p_plan_review.add_argument(
        "--copy",
        action="store_true",
        default=False,
        help="Copy the formatted agent review prompt directly to clipboard",
    )
    p_plan_review.add_argument("--repo", default=None, help="Override workspace root (default: cwd)")
    p_plan_review.add_argument("--json", action="store_true", help="Emit structured JSON dossier + prompt")

    # Individual organ subcommands (canonical 5-Organ surface visible; legacy 10-organ aliases suppressed in --help)
    visible_organ_help = {
        "heart": "[Organ 01] Thermal pressure, Unified RAM, swap & hardware vitals",
        "eyes": "[Organ 03] Foveal AXUIElement DOM inspection & live app snapshots",
        "hands": "[Organ 03] Zero-cursor background GUI actuation & tactile verification",
        "memory": "[Organ 04] DotMemory WAL remember/recall, deja-vu & timeline rewind",
        "bbb": "[Organ 05] Blood-Brain Barrier shield audit (--tools, --blocked, --blob)",
    }
    for organ_key in SINGLE_ORGAN_KEYS:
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
            p_org.add_argument(
                "--double-click",
                "--dblclick",
                dest="double_click",
                type=str,
                default=None,
                help="Double-click element ID ('e1'), label, or 'x,y' (e.g. Figma cards, Finder items)",
            )
            p_org.add_argument(
                "--attach",
                type=str,
                default=None,
                help="Attach file (direct Chrome CDP DOM.setFileInputFiles/file-chooser intercept for Chrome; NSOpenPanel fallback for native macOS apps)",
            )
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
            p_org.add_argument(
                "--scroll-modal",
                dest="scroll_modal",
                nargs="?",
                const="down",
                choices=["up", "down", "top", "bottom"],
                default=None,
                help="Scroll inside an open web modal dialog (prioritizes modal AXScrollArea/DOM containers; optional direction: up|down|top|bottom, default: down)",
            )
            p_org.add_argument("--hotkey", "--key", dest="hotkey", type=str, default=None, help="Dispatch key chord (e.g. 'cmd+n', 'cmd+shift+p', 'escape', 'enter')")
            p_org.add_argument("--menu", dest="menu", type=str, default=None, help="Trigger menu item (e.g. 'View > Hide Sidebar') via AXPress in <3ms")
            p_org.add_argument("--submit", action="store_true", help="Send Return/Enter keystroke after clicking or typing")
            p_org.add_argument("--read-last", dest="read_last", action="store_true", help="Extract latest meaningful text blocks from window")
            p_org.add_argument("--wait-reply", dest="wait_reply", type=float, default=None, help="Wait up to TIMEOUT seconds for target app response stream to settle")
            p_org.add_argument(
                "--highlight",
                dest="highlight",
                type=str,
                default=None,
                help="Draw transient local HUD callout rings around elements (e.g. 'e1,e2', 'top5', 'all')",
            )
            p_org.add_argument(
                "--highlight-ms",
                dest="highlight_ms",
                type=int,
                default=1600,
                help="Duration in milliseconds for --highlight HUD callout rings (default: 1600)",
            )
            p_org.add_argument(
                "--screenshot",
                dest="screenshot",
                nargs="?",
                const="auto",
                default=None,
                metavar="PATH",
                help="Capture a PNG screenshot of the target window (optional output path; defaults to ~/.whole_body_compute/screenshots/)",
            )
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
                "--write-agents",
                dest="write_agents",
                action="store_true",
                help="Also update AGENTS.md inside its WBC-BBB-SHIELD block when refreshing Hot-Map",
            )
            p_org.add_argument(
                "--no-write-agents",
                dest="no_write_agents",
                action="store_true",
                help="Skip updating AGENTS.md when refreshing Hot-Map",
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
