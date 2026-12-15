"""
Whole Body Compute CLI (`body` / `wbc`)
Unified ultra-lazy PEP 562 entrypoint for the 5-Organ Sovereign Agent Runtime.
"""

from __future__ import annotations

import os
import sys

_LAZY_DOCTOR_ATTRS = frozenset(
    {
        "check_10_organs",
        "exercise_10_organ_reflex_loop",
        "format_organ_doctor_table",
        "format_reflex_exercise_table",
    }
)
_LAZY_PARSER_ATTRS = {
    "SINGLE_ORGAN_DISPATCH": "SINGLE_ORGAN_DISPATCH",
    "_raw_build_parser": "build_parser",
}

_CLI_ATTR_MAP: dict[str, tuple[str, str]] = {
    "build_parser": ("whole_body_compute.cli.entry", "build_parser"),
    "setup_parser": ("whole_body_compute.cli.entry", "setup_parser"),
    "_dispatch_main": ("whole_body_compute.cli.entry", "_dispatch_main"),
    "_ensure_savings_gaps_flags": ("whole_body_compute.cli.parser.ext_flags", "_ensure_savings_gaps_flags"),
    "_ensure_subagent_stats_command": ("whole_body_compute.cli.parser.ext_flags", "_ensure_subagent_stats_command"),
    "_ensure_begin_hermes_flags": ("whole_body_compute.cli.parser.ext_flags", "_ensure_begin_hermes_flags"),
    "_add_pilot_connect_flags": ("whole_body_compute.cli.parser.ext_flags", "_add_pilot_connect_flags"),
    "_ensure_connect_command": ("whole_body_compute.cli.parser.ext_flags", "_ensure_connect_command"),
    "_ensure_split_context_command": ("whole_body_compute.cli.parser.ext_commands", "_ensure_split_context_command"),
    "_ensure_support_bundle_command": ("whole_body_compute.cli.parser.ext_commands", "_ensure_support_bundle_command"),
    "_ensure_hygiene_command": ("whole_body_compute.cli.parser.ext_commands", "_ensure_hygiene_command"),
    "_ensure_obsidian_command": ("whole_body_compute.cli.parser.ext_commands", "_ensure_obsidian_command"),
    "_cmd_connect": ("whole_body_compute.cli.commands.connect_hygiene", "_cmd_connect"),
    "_cmd_split_context": ("whole_body_compute.cli.commands.connect_hygiene", "_cmd_split_context"),
    "_cmd_support_bundle": ("whole_body_compute.cli.commands.connect_hygiene", "_cmd_support_bundle"),
    "_cmd_hygiene": ("whole_body_compute.cli.commands.connect_hygiene", "_cmd_hygiene"),
    "_cmd_train": ("whole_body_compute.cli.commands.train_cmd", "_cmd_train"),
    "cmd_checkpoint": ("whole_body_compute.cli.handlers", "cmd_checkpoint"),
    "cmd_commit": ("whole_body_compute.cli.handlers", "cmd_commit"),
    "cmd_immune": ("whole_body_compute.cli.handlers", "cmd_immune"),
    "cmd_implement": ("whole_body_compute.cli.handlers", "cmd_implement"),
    "cmd_loop": ("whole_body_compute.cli.handlers", "cmd_loop"),
    "cmd_subagent_stats": ("whole_body_compute.cli.handlers", "cmd_subagent_stats"),
    "dispatch_organ_and_cognitive_command": ("whole_body_compute.cli.handlers", "dispatch_organ_and_cognitive_command"),
    "render_pro_upgrade_card": ("whole_body_compute.cli.handlers", "render_pro_upgrade_card"),
}

_ORIG_BUILD_PARSER: object = None
__all__ = ["SINGLE_ORGAN_DISPATCH", "build_parser", "cmd_immune", "main", "setup_parser"]


def _is_default_build_parser() -> bool:
    return "build_parser" not in globals() or globals()["build_parser"] is _ORIG_BUILD_PARSER


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if len(raw_argv) == 1 and _is_default_build_parser():
        arg0 = raw_argv[0]
        if arg0 in ("--help", "-h") and os.environ.get("COLUMNS", "80") == "80":
            from whole_body_compute.cli.fast_help import emit_fast_root_help

            emit_fast_root_help()
        if arg0 == "--version":
            from whole_body_compute import __version__

            sys.stdout.write(f"body (whole-body-compute) {__version__}\n")
            sys.stdout.flush()
            raise SystemExit(0)

    from whole_body_compute.cli.entry import run_main

    return run_main(argv)


def __getattr__(name: str) -> object:
    global _ORIG_BUILD_PARSER
    import importlib

    if name in _LAZY_DOCTOR_ATTRS:
        doc_mod = importlib.import_module("whole_body_compute.doctor")
        val = getattr(doc_mod, name)
        globals()[name] = val
        return val
    if name in _LAZY_PARSER_ATTRS:
        parser_mod = importlib.import_module("whole_body_compute.cli.parser")
        val = getattr(parser_mod, _LAZY_PARSER_ATTRS[name])
        globals()[name] = val
        return val
    target = _CLI_ATTR_MAP.get(name)
    if target is not None:
        mod = importlib.import_module(target[0])
        val = getattr(mod, target[1])
        if name == "build_parser" and _ORIG_BUILD_PARSER is None:
            _ORIG_BUILD_PARSER = val
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | set(_LAZY_DOCTOR_ATTRS)
        | set(_LAZY_PARSER_ATTRS)
        | set(_CLI_ATTR_MAP)
    )
