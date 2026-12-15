"""Main parser assembly and lazy subcommand dispatch table for `whole_body_compute.cli`."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    from whole_body_compute.cli.parser.ext_commands import (
        _ensure_hygiene_command,
        _ensure_obsidian_command,
        _ensure_split_context_command,
        _ensure_support_bundle_command,
    )
    from whole_body_compute.cli.parser.ext_flags import (
        _ensure_begin_hermes_flags,
        _ensure_connect_command,
        _ensure_savings_gaps_flags,
        _ensure_subagent_stats_command,
    )

    cli_mod = sys.modules["whole_body_compute.cli"]
    raw_fn = cli_mod._raw_build_parser
    return _ensure_obsidian_command(
        _ensure_hygiene_command(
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
    )


def setup_parser() -> argparse.ArgumentParser:
    return sys.modules["whole_body_compute.cli"].build_parser()


def run_main(argv: list[str] | None = None) -> int:
    cli_mod = sys.modules["whole_body_compute.cli"]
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
            return cli_mod.cmd_immune(known_args)

    parser = cli_mod.build_parser()
    args = parser.parse_args(argv)
    if "--json" in raw_argv:
        args.json = True
    cmd = args.command or "doctor"
    try:
        return _dispatch_main(cmd, args, parser)
    except NotImplementedError as exc:
        from whole_body_compute.cli.commands.pro_and_immune import (
            render_pro_upgrade_card,
        )

        return render_pro_upgrade_card(
            cmd=cmd,
            exc=exc,
            is_json=bool(getattr(args, "json", False)),
        )


_SETUP_AUDIO_CMDS = frozenset(
    {
        "tips", "pro-tips", "guide", "playbook",
        "stats", "usage", "analytics",
        "begin", "init", "awaken", "start",
        "lower", "scout", "arena",
        "meeting", "meetings", "calls",
        "ears", "transcribe", "dictate",
        "import-screenpipe", "import_screenpipe",
    }
)
_SHIELD_DOCTOR_CMDS = frozenset(
    {
        "shield", "savings", "leaderboard", "rank", "update",
        "doctor", "status", "organs", "exercise", "reflex", "chaos", "gauntlet",
    }
)
_RUNTIME_OPS_CMDS = frozenset(
    {
        "rem-sleep", "remsleep", "consolidate", "nightly",
        "candidates", "candidate", "recipes",
        "pull", "search", "publish", "hub",
        "telemetry", "dna", "learnings",
        "radix-cache", "radix", "prewarm", "kv-cache",
        "perfusion", "glymphatic", "ram-hygiene",
        "daemon", "logs", "history", "hud", "dashboard",
        "coach", "progress", "immune-hook",
    }
)


def _dispatch_main(
    cmd: str,
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> int:
    cli_mod = sys.modules["whole_body_compute.cli"]
    if cmd not in ("immune-hook", "hud") and not (cmd in ("immune", "bbb") and getattr(args, "blob", None)):
        with contextlib.suppress(Exception):
            from whole_body_compute.procedural_telemetry import (
                maybe_emit_first_run_telemetry_notice,
                track_wbc_event,
            )

            if cmd not in ("telemetry", "dna", "learnings"):
                maybe_emit_first_run_telemetry_notice(is_json=bool(getattr(args, "json", False)))
            track_wbc_event("wbc_cli_command", {"command": cmd})

    if cmd == "subagent-stats":
        return cli_mod.cmd_subagent_stats(args)
    if cmd == "connect":
        return cli_mod._cmd_connect(args)
    if cmd in ("train", "training"):
        return cli_mod._cmd_train(args)
    if cmd == "implement":
        return cli_mod.cmd_implement(args)
    if cmd == "loop":
        return cli_mod.cmd_loop(args)
    if cmd == "commit":
        return cli_mod.cmd_commit(args)
    if cmd == "checkpoint":
        return cli_mod.cmd_checkpoint(args)
    if cmd == "support-bundle":
        return cli_mod._cmd_support_bundle(args)
    if cmd in ("hygiene", "hygiene-audit"):
        return cli_mod._cmd_hygiene(args)
    if cmd == "split-context":
        return cli_mod._cmd_split_context(args)

    res: int | None = None
    if cmd in ("feature", "features", "uat", "people", "contacts", "relationships"):
        from whole_body_compute.cli.commands.maintainer_features_uat import (
            dispatch_features_uat_people,
        )

        res = dispatch_features_uat_people(cmd, args)
    elif cmd in ("release", "releases"):
        from whole_body_compute.cli.commands.maintainer_releases import (
            dispatch_releases,
        )

        res = dispatch_releases(cmd, args)
    elif cmd in _SETUP_AUDIO_CMDS:
        from whole_body_compute.cli.commands.setup_audio_dev import (
            dispatch_setup_audio_dev,
        )

        res = dispatch_setup_audio_dev(cmd, args)
    elif cmd in ("skills", "skill"):
        from whole_body_compute.cli.commands.skills_cmd import dispatch_skills

        res = dispatch_skills(cmd, args)
    elif cmd in _SHIELD_DOCTOR_CMDS:
        from whole_body_compute.cli.commands.shield_doctor_ops import (
            dispatch_shield_and_doctor,
        )

        res = dispatch_shield_and_doctor(cmd, args)
    elif cmd in _RUNTIME_OPS_CMDS:
        from whole_body_compute.cli.commands.runtime_ops import dispatch_runtime_ops

        res = dispatch_runtime_ops(cmd, args)

    if res is not None:
        return res

    prev_inc_bench = os.environ.get("WBC_AUDIT_INCLUDE_BENCHMARKS")
    set_inc_bench = cmd in ("audit-spend", "audit", "roi", "finops") and bool(
        getattr(args, "include_benchmarks", False)
    )
    if set_inc_bench:
        os.environ["WBC_AUDIT_INCLUDE_BENCHMARKS"] = "1"
    try:
        dispatched = cli_mod.dispatch_organ_and_cognitive_command(cmd, args)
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
