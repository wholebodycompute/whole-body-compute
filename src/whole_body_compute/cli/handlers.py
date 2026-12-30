"""Lazy PEP 562 facade and dispatcher for `whole_body_compute.cli_handlers` symbols."""

from __future__ import annotations

import argparse
import importlib
from typing import Any

_LAZY_DOCTOR_ATTRS = frozenset(
    {
        "check_organ_immune_system",
        "format_organ_doctor_table",
    }
)

_HANDLER_ATTR_MAP: dict[str, tuple[str, str]] = {
    "_raw_search_agents_docs": ("whole_body_compute.cli.commands.pro_and_immune", "_raw_search_agents_docs"),
    "_resolve_pro_gate_key_and_pitch": ("whole_body_compute.cli.commands.pro_and_immune", "_resolve_pro_gate_key_and_pitch"),
    "_build_local_roi_proof_lines": ("whole_body_compute.cli.commands.pro_and_immune", "_build_local_roi_proof_lines"),
    "render_pro_upgrade_card": ("whole_body_compute.cli.commands.pro_and_immune", "render_pro_upgrade_card"),
    "cmd_immune": ("whole_body_compute.cli.commands.pro_and_immune", "cmd_immune"),
    "cmd_bbb": ("whole_body_compute.cli.commands.pro_and_immune", "cmd_bbb"),
    "_require_pro_cli_feature": ("whole_body_compute.cli.commands.pro_and_immune", "_require_pro_cli_feature"),
    "_is_community_pro_gated": ("whole_body_compute.cli.commands.pro_and_immune", "_is_community_pro_gated"),
    "_render_community_context_banner": ("whole_body_compute.cli.commands.pro_and_immune", "_render_community_context_banner"),
    "_record_local_cli_file_touches": ("whole_body_compute.cli.commands.local_git_spend", "_record_local_cli_file_touches"),
    "cmd_implement": ("whole_body_compute.cli.commands.local_git_spend", "cmd_implement"),
    "cmd_loop": ("whole_body_compute.cli.commands.local_git_spend", "cmd_loop"),
    "cmd_commit": ("whole_body_compute.cli.commands.local_git_spend", "cmd_commit"),
    "cmd_checkpoint": ("whole_body_compute.cli.commands.local_git_spend", "cmd_checkpoint"),
    "_handle_by_model_leaderboard": ("whole_body_compute.cli.commands.local_git_spend", "_handle_by_model_leaderboard"),
    "_open_spend_dashboard": ("whole_body_compute.cli.commands.local_git_spend", "_open_spend_dashboard"),
    "cmd_spend": ("whole_body_compute.cli.commands.local_git_spend", "cmd_spend"),
    "_format_age": ("whole_body_compute.cli.commands.memory_stats", "_format_age"),
    "_safe_sqlite_table_counts": ("whole_body_compute.cli.commands.memory_stats", "_safe_sqlite_table_counts"),
    "_collect_unified_memory_stats": ("whole_body_compute.cli.commands.memory_stats", "_collect_unified_memory_stats"),
    "_print_hippocampus_scorecard": ("whole_body_compute.cli.commands.memory_stats", "_print_hippocampus_scorecard"),
    "_print_roi_scorecard": ("whole_body_compute.cli.commands.memory_stats", "_print_roi_scorecard"),
    "_print_unified_memory_stats": ("whole_body_compute.cli.commands.memory_stats", "_print_unified_memory_stats"),
    "handle_partners_command": ("whole_body_compute.cli.commands.partners_memo_obsidian", "handle_partners_command"),
    "cmd_memo": ("whole_body_compute.cli.commands.partners_memo_obsidian", "cmd_memo"),
    "cmd_subagent_stats": ("whole_body_compute.cli.commands.partners_memo_obsidian", "cmd_subagent_stats"),
    "cmd_obsidian": ("whole_body_compute.cli.commands.partners_memo_obsidian", "cmd_obsidian"),
    "cmd_plan": ("whole_body_compute.cli.commands.plan_cmd", "cmd_plan"),
    "wbc_is_headless": ("whole_body_compute.core.env", "wbc_is_headless"),
    "wbc_is_testing": ("whole_body_compute.core.env", "wbc_is_testing"),
    "connect_sqlite": ("whole_body_compute.core.sqlite_db", "connect_sqlite"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_DOCTOR_ATTRS:
        doc_mod = importlib.import_module("whole_body_compute.doctor")
        val = getattr(doc_mod, name)
        globals()[name] = val
        return val
    if name == "SINGLE_ORGAN_DISPATCH":
        parser_mod = importlib.import_module("whole_body_compute.cli.parser")
        val = parser_mod.SINGLE_ORGAN_DISPATCH
        globals()[name] = val
        return val
    target = _HANDLER_ATTR_MAP.get(name)
    if target is not None:
        mod = importlib.import_module(target[0])
        val = getattr(mod, target[1])
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_DOCTOR_ATTRS) | {"SINGLE_ORGAN_DISPATCH"} | set(_HANDLER_ATTR_MAP))


def dispatch_organ_and_cognitive_command(cmd: str, args: argparse.Namespace) -> int | None:
    """Dispatch Cognitive Sentry, FinOps, Airlock, Hippocampus, Foveal Eyes, and single-organ commands."""
    if cmd in ("context", "csi", "watchdog", "flush", "handoff", "brief", "duet", "morning", "report", "metrics", "scorecard", "kpi"):
        from whole_body_compute.cli.commands.cognitive_finops import (
            dispatch_cognitive_and_scorecard,
        )

        return dispatch_cognitive_and_scorecard(cmd, args)
    if cmd in ("bbb", "immune"):
        return __getattr__("cmd_immune")(args) if "cmd_immune" not in globals() else globals()["cmd_immune"](args)
    if cmd == "spend":
        return __getattr__("cmd_spend")(args) if "cmd_spend" not in globals() else globals()["cmd_spend"](args)
    if cmd in ("audit-spend", "audit", "roi", "finops", "replay", "team-sync", "hive-sync", "share-exemplars"):
        from whole_body_compute.cli.commands.audit_spend_cmd import (
            dispatch_audit_and_sync,
        )

        return dispatch_audit_and_sync(cmd, args)
    if cmd in ("license", "tier", "pricing", "upgrade", "activate", "airlock"):
        from whole_body_compute.cli.commands.license_airlock import (
            dispatch_license_and_airlock,
        )

        return dispatch_license_and_airlock(cmd, args)
    if cmd == "plan":
        return __getattr__("cmd_plan")(args) if "cmd_plan" not in globals() else globals()["cmd_plan"](args)
    if cmd in ("memory", "hippocampus"):
        from whole_body_compute.cli.commands.hippocampus_cmd import dispatch_hippocampus

        return dispatch_hippocampus(cmd, args)
    if cmd in ("eyes", "hands", "proxy", "claude-desktop-mcp"):
        from whole_body_compute.cli.commands.eyes_organs_proxy import (
            dispatch_eyes_organs_proxy,
        )

        return dispatch_eyes_organs_proxy(cmd, args)
    if cmd == "implement":
        return __getattr__("cmd_implement")(args) if "cmd_implement" not in globals() else globals()["cmd_implement"](args)
    if cmd == "loop":
        return __getattr__("cmd_loop")(args) if "cmd_loop" not in globals() else globals()["cmd_loop"](args)
    if cmd == "memo":
        return __getattr__("cmd_memo")(args) if "cmd_memo" not in globals() else globals()["cmd_memo"](args)
    if cmd == "obsidian":
        return __getattr__("cmd_obsidian")(args) if "cmd_obsidian" not in globals() else globals()["cmd_obsidian"](args)
    if cmd in ("doctor", "status", "organs"):
        from whole_body_compute.doctor import cmd_doctor

        return cmd_doctor(args)
    if cmd in ("partners", "affiliate", "share", "refer"):
        fn = __getattr__("handle_partners_command") if "handle_partners_command" not in globals() else globals()["handle_partners_command"]
        return fn(args)

    from whole_body_compute.cli.commands.eyes_organs_proxy import (
        dispatch_eyes_organs_proxy,
    )

    return dispatch_eyes_organs_proxy(cmd, args)
