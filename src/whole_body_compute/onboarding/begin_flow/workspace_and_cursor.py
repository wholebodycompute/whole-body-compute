# ruff: noqa: BLE001, SIM102, SIM118
"""Cursor hooks schema normalization/pruning and multi-harness workspace hook orchestrator."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from . import _fg
from .claude_and_antigravity import (
    _hook_entries_contain_wbc,
    _merge_claude_settings_hooks,
    _prune_duplicate_local_claude_hooks,
)
from .harnesses_and_secgate import (
    install_codex_hooks,
    install_goose_hooks,
    install_windsurf_hooks,
)
from .hook_core import (
    _find_persistent_binary,
    _is_ephemeral_uvx_path,
    _load_bbb_rule_body,
    _upsert_marked_rule_file,
    build_immune_gate_config,
    resolve_hook_command,
)

_CURSORRULES_AGENTS_POINTER_BODY = (
    "# Whole Body Compute: Blood-Brain Barrier\n"
    "See `AGENTS.md` for the canonical Whole Body Compute Blood-Brain Barrier rules, "
    "`local_scout` recipes, and repo hot-map."
)

_WBC_HOOK_CMD_MARKERS: tuple[str, ...] = (
    "body-immune-hook",
    "body_immune_hook",
    "immune-hook",
    "whole_body_compute.organs.immune",
    "whole-body-compute.organs.immune",
)

_CURSOR_LEGACY_TOP_KEYS: tuple[str, ...] = (
    "whole-body-immune-gate",
    "beforeReadFile",
    "beforeShellExecution",
    "PreToolUse",
    "PostToolUse",
)


def _is_wbc_cursor_hook_entry(entry: Any) -> bool:
    """Return True if a Cursor hook entry (flat or nested) references a WBC immune hook."""
    if not isinstance(entry, dict):
        return False
    cmd = str(entry.get("command", ""))
    if cmd and any(m in cmd for m in _WBC_HOOK_CMD_MARKERS):
        return True
    nested = entry.get("hooks")
    if isinstance(nested, list):
        for h in nested:
            if isinstance(h, dict):
                hcmd = str(h.get("command", ""))
                if hcmd and any(m in hcmd for m in _WBC_HOOK_CMD_MARKERS):
                    return True
    for sub_key in ("PreToolUse", "PostToolUse", "preToolUse", "postToolUse"):
        sub_val = entry.get(sub_key)
        if isinstance(sub_val, list) and any(_is_wbc_cursor_hook_entry(x) for x in sub_val):
            return True
    return False


def _cursor_list_has_wbc(entries: Any) -> bool:
    return isinstance(entries, list) and any(_is_wbc_cursor_hook_entry(item) for item in entries)


def _filter_non_wbc_cursor_entries(entries: Any) -> tuple[list[Any], bool]:
    """Filter out WBC immune hook entries from a list, preserving custom user entries."""
    if not isinstance(entries, list):
        return [], False
    kept = [item for item in entries if not _is_wbc_cursor_hook_entry(item)]
    return kept, len(kept) != len(entries)


def _prune_legacy_cursor_wbc_keys(data: dict[str, Any]) -> bool:
    """Remove legacy duplicate WBC keys from Cursor hooks dict while keeping custom hooks."""
    pruned = False
    gate_val = data.get("whole-body-immune-gate")
    if gate_val is not None:
        if not gate_val or _is_wbc_cursor_hook_entry(gate_val):
            data.pop("whole-body-immune-gate", None)
            pruned = True
    for legacy_key in ("beforeReadFile", "beforeShellExecution", "PreToolUse", "PostToolUse"):
        if legacy_key not in data:
            continue
        val = data[legacy_key]
        if isinstance(val, list):
            kept, removed = _filter_non_wbc_cursor_entries(val)
            if removed:
                pruned = True
                if kept:
                    data[legacy_key] = kept
                else:
                    data.pop(legacy_key, None)
        elif _is_wbc_cursor_hook_entry(val):
            data.pop(legacy_key, None)
            pruned = True
    nested_hooks = data.get("hooks")
    if isinstance(nested_hooks, dict):
        for stale_k in ("beforeReadFile", "beforeShellExecution", "PreToolUse", "PostToolUse"):
            if stale_k not in nested_hooks:
                continue
            sval = nested_hooks[stale_k]
            if isinstance(sval, list):
                kept, removed = _filter_non_wbc_cursor_entries(sval)
                if removed:
                    pruned = True
                    if kept:
                        nested_hooks[stale_k] = kept
                    else:
                        nested_hooks.pop(stale_k, None)
            elif _is_wbc_cursor_hook_entry(sval):
                nested_hooks.pop(stale_k, None)
                pruned = True
    return pruned


def _global_cursor_hooks_has_wbc(
    workspace: Path,
    global_home_dir: Path | None = None,
) -> bool:
    """Return True if global `~/.cursor/hooks.json` already wires WBC `body-immune-hook`."""
    effective_home = (
        global_home_dir
        if global_home_dir is not None
        else (None if os.environ.get("PYTEST_CURRENT_TEST") else Path.home())
    )
    if effective_home is None:
        return False
    try:
        resolved_home = effective_home.expanduser().resolve()
        if workspace.expanduser().resolve() == resolved_home:
            return False
    except OSError:
        return False
    global_hooks_path = resolved_home / ".cursor" / "hooks.json"
    if not global_hooks_path.is_file():
        return False
    try:
        gdata = json.loads(global_hooks_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(gdata, dict):
        return False
    ghooks = gdata.get("hooks")
    return isinstance(ghooks, dict) and (
        _cursor_list_has_wbc(ghooks.get("preToolUse"))
        or _cursor_list_has_wbc(ghooks.get("postToolUse"))
    )


def _wire_cursor_hooks_file(
    workspace: Path,
    hook_bin: str = "",
    dry_run: bool = False,
    force_rules: bool = False,
    global_home_dir: Path | None = None,
) -> dict[str, Any]:
    """Wire clean Cursor/Grok Build `version: 1` + `hooks: {preToolUse, postToolUse}` schema
    or deduplicate to global `~/.cursor/hooks.json` while preserving custom hooks."""
    cursor_dir = workspace / ".cursor"
    cursor_hooks_path = cursor_dir / "hooks.json"
    stale_cursor_mdc = cursor_dir / "rules" / "agent_efficiency.mdc"

    resolved_cmd = hook_bin.strip() if hook_bin else _fg('resolve_hook_command', resolve_hook_command)()
    existing_hooks: dict[str, Any] = {}
    if cursor_hooks_path.exists():
        try:
            loaded = json.loads(cursor_hooks_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_hooks = loaded
        except Exception:
            existing_hooks = {}

    merged: dict[str, Any] = json.loads(json.dumps(existing_hooks)) if existing_hooks else {}
    deduped_to_global = _global_cursor_hooks_has_wbc(workspace, global_home_dir=global_home_dir)

    if deduped_to_global:
        if cursor_hooks_path.exists():
            _prune_legacy_cursor_wbc_keys(merged)
            nested = merged.get("hooks")
            if isinstance(nested, dict):
                for hk in ("preToolUse", "postToolUse"):
                    if hk in nested and isinstance(nested[hk], list):
                        kept, _ = _filter_non_wbc_cursor_entries(nested[hk])
                        if kept:
                            nested[hk] = kept
                        else:
                            nested.pop(hk, None)
                if not nested:
                    merged.pop("hooks", None)
            if not dry_run and merged != existing_hooks:
                cursor_hooks_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        if not dry_run and stale_cursor_mdc.exists():
            try:
                stale_cursor_mdc.unlink()
            except OSError:
                pass
        return {
            "status": "deduped_to_global",
            "deduped_to_global": True,
            "path": str(cursor_hooks_path),
            "hooks_path": str(cursor_hooks_path),
            "hook_command": resolved_cmd,
            "preserved_keys": [k for k in existing_hooks.keys() if k in merged and k != "whole-body-immune-gate"],
            "dry_run": dry_run,
        }

    _prune_legacy_cursor_wbc_keys(merged)
    merged["version"] = 1
    nested_hooks = merged.get("hooks")
    if not isinstance(nested_hooks, dict):
        nested_hooks = {}
        merged["hooks"] = nested_hooks

    cursor_pre_entry = {
        "command": resolved_cmd,
        "matcher": "Read|Shell|Grep|Glob|Write|Edit|Task|MCP",
        "timeout": 10,
    }
    cursor_post_entry = {
        "command": f"{resolved_cmd} --phase post",
        "matcher": "Read|Shell|Grep|Write|Edit|Task|MCP",
        "timeout": 10,
    }
    for hk, entry in (("preToolUse", cursor_pre_entry), ("postToolUse", cursor_post_entry)):
        kept, _ = _filter_non_wbc_cursor_entries(nested_hooks.get(hk))
        nested_hooks[hk] = [*kept, entry]

    if not cursor_hooks_path.exists():
        status = "created"
    elif merged == existing_hooks and not force_rules:
        status = "verified"
    else:
        status = "updated"

    if not dry_run:
        cursor_dir.mkdir(parents=True, exist_ok=True)
        if stale_cursor_mdc.exists():
            try:
                stale_cursor_mdc.unlink()
            except OSError:
                pass
        cursor_hooks_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    return {
        "status": status,
        "deduped_to_global": False,
        "path": str(cursor_hooks_path),
        "hooks_path": str(cursor_hooks_path),
        "hook_command": resolved_cmd,
        "preserved_keys": [k for k in existing_hooks.keys() if k in merged and k != "whole-body-immune-gate"],
        "dry_run": dry_run,
    }


def wire_workspace_hooks(
    workspace: Path,
    dry_run: bool = False,
    force_rules: bool = False,
) -> dict[str, Any]:
    """
    Safely wire `.agents/hooks.json` and detected multi-harness configs
    (Claude Code, Cursor, Windsurf, Cline/Roo, GitHub Copilot, and AGENTS.md)
    inside `workspace` without overwriting user customizations or injecting
    redundant `.agents/rules/agent_efficiency.md` bloat.
    """
    agents_dir = workspace / ".agents"
    hooks_path = agents_dir / "hooks.json"
    stale_rule_path = agents_dir / "rules" / "agent_efficiency.md"

    hook_cmd = _fg('resolve_hook_command', resolve_hook_command)()
    gate_cfg = _fg('build_immune_gate_config', build_immune_gate_config)(hook_cmd)
    rule_body = _fg('_load_bbb_rule_body', _load_bbb_rule_body)(workspace)
    uvx_ephemeral_warning = _fg('_is_ephemeral_uvx_path', _is_ephemeral_uvx_path)(sys.executable) and _fg('_find_persistent_binary', _find_persistent_binary)(("body", "body-immune-hook")) is None

    existing_hooks: dict[str, Any] = {}
    hooks_status = "created"
    if hooks_path.exists():
        try:
            existing_hooks = json.loads(hooks_path.read_text(encoding="utf-8"))
            if not isinstance(existing_hooks, dict):
                existing_hooks = {}
            hooks_status = "updated" if "whole-body-immune-gate" not in existing_hooks else "verified"
        except Exception:
            existing_hooks = {}
            hooks_status = "repaired"

    merged_hooks = dict(existing_hooks)
    merged_hooks["whole-body-immune-gate"] = gate_cfg

    if not dry_run:
        agents_dir.mkdir(parents=True, exist_ok=True)
        hooks_path.write_text(json.dumps(merged_hooks, indent=2) + "\n", encoding="utf-8")

    # Clean up deprecated .agents/rules/agent_efficiency.md bloat if present
    rule_status = "removed" if stale_rule_path.exists() else "skipped"
    if stale_rule_path.exists() and not dry_run:
        try:
            stale_rule_path.unlink()
        except OSError:
            pass

    wired_harnesses: list[str] = ["antigravity"]

    # Claude Code (.claude/settings.local.json) wiring if .claude directory, ~/.claude, or `claude` CLI exists
    claude_dir = workspace / ".claude"
    claude_hooks_status = "skipped"
    claude_settings_path = claude_dir / "settings.local.json"
    has_claude_harness = claude_dir.exists() or (
        "PYTEST_CURRENT_TEST" not in os.environ
        and ((Path.home() / ".claude").exists() or _fg('shutil', shutil).which("claude") is not None)
    )
    if has_claude_harness:
        wired_harnesses.append("claude")
        # Avoid double-firing in Claude Code when global ~/.claude/settings.json already wires body-immune-hook
        global_claude_settings = Path.home() / ".claude" / "settings.json"
        global_already_wired = False
        if "PYTEST_CURRENT_TEST" not in os.environ and global_claude_settings.is_file():
            try:
                g_cfg = json.loads(global_claude_settings.read_text(encoding="utf-8"))
                g_hooks = g_cfg.get("hooks", {}) if isinstance(g_cfg, dict) else {}
                global_already_wired = _fg('_hook_entries_contain_wbc', _hook_entries_contain_wbc)(g_hooks.get("PreToolUse"))
            except Exception:
                global_already_wired = False
        if global_already_wired:
            claude_hooks_status = _fg('_prune_duplicate_local_claude_hooks', _prune_duplicate_local_claude_hooks)(
                claude_settings_path, dry_run=dry_run
            )
        else:
            local_merge = _fg('_merge_claude_settings_hooks', _merge_claude_settings_hooks)(
                settings_path=claude_settings_path,
                hook_cmd=None,
                dry_run=dry_run,
                force_rules=force_rules,
            )
            local_status = str(local_merge.get("status") or "verified")
            claude_hooks_status = "updated" if local_status in ("created", "updated") else local_status

    # Optional Cursor (.cursor/) wiring: .cursor/hooks.json (removes stale agent_efficiency.mdc bloat)
    cursor_dir = workspace / ".cursor"
    cursor_status = "skipped"
    if cursor_dir.exists():
        wired_harnesses.append("cursor")
        cursor_res = _fg('_wire_cursor_hooks_file', _wire_cursor_hooks_file)(
            workspace,
            hook_bin=hook_cmd,
            dry_run=dry_run,
            force_rules=force_rules,
        )
        cursor_status = cursor_res["status"]

    # Optional Windsurf (.windsurf/ or .windsurfrules) wiring
    windsurf_dir = workspace / ".windsurf"
    windsurfrules_path = workspace / ".windsurfrules"
    windsurf_status = "skipped"
    if windsurf_dir.exists() or windsurfrules_path.exists():
        wired_harnesses.append("windsurf")
        windsurf_status = _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(
            windsurfrules_path, rule_body, dry_run=dry_run, force_rules=force_rules
        )
        if windsurf_dir.exists():
            _fg('install_windsurf_hooks', install_windsurf_hooks)(
                workspace, hook_bin=hook_cmd, dry_run=dry_run, force_rules=force_rules
            )

    # Optional Block Goose (.goose/ or .goosehints) wiring
    goose_dir = workspace / ".goose"
    goosehints_path = workspace / ".goosehints"
    goose_status = "skipped"
    has_goose_harness = goose_dir.exists() or goosehints_path.exists()
    if has_goose_harness:
        wired_harnesses.append("goose")
        goose_res = _fg('install_goose_hooks', install_goose_hooks)(
            workspace, hook_bin=hook_cmd, dry_run=dry_run, force_rules=force_rules
        )
        goose_status = goose_res["status"]

    # Optional Cline / Roo Code (.clinerules or .roo/) wiring
    clinerules_path = workspace / ".clinerules"
    roo_dir = workspace / ".roo"
    cline_status = "skipped"
    if clinerules_path.exists() or roo_dir.exists():
        wired_harnesses.append("cline")
        if clinerules_path.exists() and clinerules_path.is_dir():
            stale_cline_rule = clinerules_path / "agent_efficiency.md"
            if stale_cline_rule.exists() and not dry_run:
                try:
                    stale_cline_rule.unlink()
                except OSError:
                    pass
            target_cline_file = clinerules_path / "wbc_shield.md"
        else:
            target_cline_file = clinerules_path
        cline_status = _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(
            target_cline_file, rule_body, dry_run=dry_run, force_rules=force_rules
        )

    # Optional GitHub Copilot (.github/) wiring: .github/copilot-instructions.md
    github_dir = workspace / ".github"
    copilot_status = "skipped"
    if github_dir.exists():
        wired_harnesses.append("copilot")
        copilot_path = github_dir / "copilot-instructions.md"
        copilot_status = _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(
            copilot_path, rule_body, dry_run=dry_run, force_rules=force_rules
        )

    # Optional Codex / Universal AGENTS.md wiring (.codex/hooks.json + AGENTS.md)
    codex_dir = workspace / ".codex"
    codex_hooks_status = "skipped"
    has_codex_harness = codex_dir.exists() or (
        "PYTEST_CURRENT_TEST" not in os.environ
        and ((Path.home() / ".codex").exists() or _fg('shutil', shutil).which("codex") is not None)
    )
    if has_codex_harness:
        wired_harnesses.append("codex")
        codex_res = _fg('install_codex_hooks', install_codex_hooks)(
            workspace, hook_bin=hook_cmd, dry_run=dry_run, force_rules=force_rules
        )
        codex_hooks_status = codex_res["status"]

    is_home_dir = (
        "PYTEST_CURRENT_TEST" not in os.environ
        and workspace == Path.home().expanduser().resolve()
    )

    agents_md_path = workspace / "AGENTS.md"
    agents_md_status = "skipped"
    if agents_md_path.exists() or (has_codex_harness and not is_home_dir):
        if "agents.md" not in wired_harnesses:
            wired_harnesses.append("agents.md")
        agents_md_status = _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(
            agents_md_path, rule_body, dry_run=dry_run, force_rules=force_rules
        )

    # Universal CLAUDE.md wiring (skip creating ~/CLAUDE.md when run directly in $HOME unless it already exists)
    claude_md_path = workspace / "CLAUDE.md"
    if claude_md_path.exists() or not is_home_dir:
        claude_md_status = _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(
            claude_md_path, rule_body, dry_run=dry_run, force_rules=force_rules
        )
    else:
        claude_md_status = "skipped_home_dir"
    if "claude" not in wired_harnesses:
        wired_harnesses.append("claude")

    # Universal .cursorrules wiring (skip creating ~/.cursorrules when run directly in $HOME unless it already exists)
    cursorrules_path = workspace / ".cursorrules"
    if cursorrules_path.exists() or not is_home_dir:
        cursorrules_body = (
            _CURSORRULES_AGENTS_POINTER_BODY
            if (agents_md_path.exists() or agents_md_status not in ("skipped", "skipped_home_dir"))
            else rule_body
        )
        cursorrules_status = _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(
            cursorrules_path, cursorrules_body, dry_run=dry_run, force_rules=force_rules
        )
    else:
        cursorrules_status = "skipped_home_dir"
    if "cursor" not in wired_harnesses:
        wired_harnesses.append("cursor")

    return {
        "workspace": str(workspace),
        "dry_run": dry_run,
        "hook_command": hook_cmd,
        "uvx_ephemeral_warning": uvx_ephemeral_warning,
        "hooks_path": str(hooks_path),
        "hooks_status": hooks_status,
        " preserved_hook_keys": [k for k in existing_hooks.keys() if k != "whole-body-immune-gate"],
        "rule_path": None,
        "rule_status": rule_status,
        "claude_hooks_status": claude_hooks_status,
        "claude_md_status": claude_md_status,
        "codex_hooks_status": codex_hooks_status,
        "cursor_status": cursor_status,
        "cursorrules_status": cursorrules_status,
        "windsurf_status": windsurf_status,
        "goose_status": goose_status,
        "cline_status": cline_status,
        "copilot_status": copilot_status,
        "agents_md_status": agents_md_status,
        "wired_harnesses": wired_harnesses,
    }
