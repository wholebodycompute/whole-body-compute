# ruff: noqa: BLE001, SIM118
"""Claude Code, Claude Desktop MCP Quota Bouncer, and global Antigravity hook/MCP installers."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from . import _fg
from .hook_core import (
    _find_persistent_binary,
    _load_bbb_rule_body,
    _upsert_marked_rule_file,
    build_immune_gate_config,
    resolve_hook_command,
)


def install_claude_hooks(
    workspace: Path,
    hook_cmd: str | None = None,
    dry_run: bool = False,
    force_rules: bool = False,
) -> dict[str, Any]:
    """Safely install or update Claude Code settings at .claude/settings.local.json."""
    claude_settings_path = workspace / ".claude" / "settings.local.json"
    merge_res = _fg('_merge_claude_settings_hooks', _merge_claude_settings_hooks)(
        settings_path=claude_settings_path,
        hook_cmd=hook_cmd,
        dry_run=dry_run,
        force_rules=force_rules,
    )
    return {
        "status": merge_res["status"],
        "path": str(claude_settings_path),
        "settings_path": str(claude_settings_path),
        "dry_run": dry_run,
    }


def _hook_entries_contain_wbc(entries: Any) -> bool:
    """Return True if a Claude Code hook list already references any Whole Body Compute immune hook."""
    if not isinstance(entries, list):
        return False
    markers = (
        "body-immune-hook",
        "body_immune_hook",
        "immune-hook",
        "whole_body_compute.organs.immune",
        "whole-body-compute.organs.immune",
    )
    for item in entries:
        if isinstance(item, dict):
            for h in item.get("hooks", []) or []:
                if isinstance(h, dict):
                    cmd = str(h.get("command", ""))
                    if any(m in cmd for m in markers):
                        return True
    return False


def _hook_entries_match_exact_wbc(entries: Any, target_entries: Any) -> bool:
    """Return True if the WBC hook entry in `entries` matches `target_entries` command & matcher."""
    if not isinstance(entries, list) or not isinstance(target_entries, list) or not target_entries:
        return False
    wbc_items = [item for item in entries if _fg('_hook_entries_contain_wbc', _hook_entries_contain_wbc)([item])]
    return wbc_items == list(target_entries)


def _prune_duplicate_local_claude_hooks(
    settings_path: Path,
    dry_run: bool = False,
) -> str:
    """
    Remove duplicate WBC hook entries from `<repo>/.claude/settings.local.json` when
    global `~/.claude/settings.json` is active, preventing double-execution per tool call.
    Preserves all non-WBC hooks and settings; removes the file if it becomes empty.
    """
    if not settings_path.is_file():
        return "delegated_to_global"
    try:
        raw = settings_path.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else {}
        if not isinstance(data, dict):
            return "delegated_to_global"
    except Exception:
        return "delegated_to_global"

    hooks_section = data.get("hooks")
    if not isinstance(hooks_section, dict):
        return "delegated_to_global"

    changed = False
    for event_key in ("PreToolUse", "PostToolUse", "UserPromptSubmit"):
        existing_list = hooks_section.get(event_key)
        if isinstance(existing_list, list) and _fg('_hook_entries_contain_wbc', _hook_entries_contain_wbc)(existing_list):
            filtered = [item for item in existing_list if not _fg('_hook_entries_contain_wbc', _hook_entries_contain_wbc)([item])]
            changed = True
            if filtered:
                hooks_section[event_key] = filtered
            else:
                hooks_section.pop(event_key, None)

    if not changed:
        return "delegated_to_global"

    if not hooks_section:
        data.pop("hooks", None)

    if not dry_run:
        if not data:
            try:
                settings_path.unlink()
            except OSError:
                pass
        else:
            settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    return "pruned_duplicate_to_global"


def _merge_claude_settings_hooks(
    settings_path: Path,
    hook_cmd: str | None = None,
    dry_run: bool = False,
    force_rules: bool = False,
    autocompact_pct: int | None = None,
) -> dict[str, Any]:
    """
    Safely merge Organ 05 PreToolUse + PostToolUse hooks into a Claude `settings.json`.
    Preserves existing user settings and non-WBC hooks; never overwrites corrupt JSON.
    """
    resolved = hook_cmd.strip() if (hook_cmd and hook_cmd.strip()) else _fg('resolve_hook_command', resolve_hook_command)()
    gate_cfg = _fg('build_immune_gate_config', build_immune_gate_config)(resolved)

    if settings_path.is_symlink() or settings_path.parent.is_symlink():
        return {
            "status": "skipped",
            "reason": "symlink_refused",
            "path": str(settings_path),
            "settings_path": str(settings_path),
            "hook_command": resolved,
            "dry_run": dry_run,
        }

    settings: dict[str, Any] = {}
    existed_before = settings_path.exists()
    if existed_before:
        try:
            raw = settings_path.read_text(encoding="utf-8")
            if raw.strip():
                loaded = json.loads(raw)
                if not isinstance(loaded, dict):
                    return {
                        "status": "skipped",
                        "reason": "invalid_json_preserved",
                        "path": str(settings_path),
                        "settings_path": str(settings_path),
                        "hook_command": resolved,
                        "dry_run": dry_run,
                    }
                settings = loaded
        except (OSError, json.JSONDecodeError, ValueError):
            return {
                "status": "skipped",
                "reason": "invalid_json_preserved",
                "path": str(settings_path),
                "settings_path": str(settings_path),
                "hook_command": resolved,
                "dry_run": dry_run,
            }

    hooks_section = settings.setdefault("hooks", {})
    if not isinstance(hooks_section, dict):
        hooks_section = {}
        settings["hooks"] = hooks_section

    updated = False
    for event_key in ("PreToolUse", "PostToolUse", "UserPromptSubmit"):
        existing_list = hooks_section.get(event_key)
        if not isinstance(existing_list, list):
            hooks_section[event_key] = gate_cfg[event_key]
            updated = True
        elif force_rules or not _hook_entries_match_exact_wbc(existing_list, gate_cfg[event_key]):
            filtered = [
                item for item in existing_list
                if not _fg('_hook_entries_contain_wbc', _hook_entries_contain_wbc)([item])
            ]
            hooks_section[event_key] = filtered + list(gate_cfg[event_key])
            updated = True

    existing_env = settings.get("env")
    env_dict = existing_env if isinstance(existing_env, dict) else {}
    existing_override = env_dict.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE")
    has_existing_override = isinstance(existing_override, str) and bool(existing_override.strip())

    if autocompact_pct is not None and autocompact_pct <= 0:
        autocompact_status = "preserved" if has_existing_override else "opted_out"
        effective_autocompact = existing_override if has_existing_override else None
    elif autocompact_pct is not None and autocompact_pct > 0:
        target_val = str(int(autocompact_pct))
        if not isinstance(existing_env, dict):
            env_dict = {}
            settings["env"] = env_dict
        if env_dict.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") != target_val:
            env_dict["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = target_val
            updated = True
            autocompact_status = "set"
        else:
            autocompact_status = "verified"
        effective_autocompact = target_val
    else:
        if has_existing_override:
            autocompact_status = "preserved"
            effective_autocompact = existing_override
        else:
            if not isinstance(existing_env, dict):
                env_dict = {}
                settings["env"] = env_dict
            env_dict["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = "40"
            updated = True
            autocompact_status = "set"
            effective_autocompact = "40"

    if not existed_before:
        status = "created"
    elif updated:
        status = "updated"
    else:
        status = "verified"

    if not dry_run and (updated or not existed_before):
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    return {
        "status": status,
        "path": str(settings_path),
        "settings_path": str(settings_path),
        "hook_command": resolved,
        "autocompact_pct": effective_autocompact,
        "autocompact_status": autocompact_status,
        "dry_run": dry_run,
    }


def install_global_claude_hooks(
    hook_cmd: str | None = None,
    dry_run: bool = False,
    force_rules: bool = False,
    home_dir: Path | None = None,
    create_if_missing: bool = False,
    autocompact_pct: int | None = None,
) -> dict[str, Any]:
    """
    Safely merge Blood-Brain Barrier hooks into global `~/.claude/settings.json`
    when Claude Code is installed (`~/.claude` exists or `claude` CLI is on PATH)
    or when invoked from `$HOME` (`create_if_missing=True`), so hooks fire across
    every repository without requiring per-repo setup.
    Preserves all existing user settings and existing hooks; never overwrites corrupt JSON.
    """
    if home_dir is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return {
            "status": "skipped",
            "reason": "pytest_isolation",
            "path": str(Path.home() / ".claude" / "settings.json"),
            "dry_run": dry_run,
        }
    home = (home_dir or Path.home()).expanduser().resolve()
    claude_dir = home / ".claude"
    has_claude_cli = _fg('shutil', shutil).which("claude") is not None if home_dir is None else False
    if not claude_dir.is_dir() and not has_claude_cli and not create_if_missing:
        return {
            "status": "skipped",
            "reason": "no_global_claude_dir",
            "path": str(claude_dir / "settings.json"),
            "dry_run": dry_run,
        }

    settings_path = claude_dir / "settings.json"
    merge_res = _fg('_merge_claude_settings_hooks', _merge_claude_settings_hooks)(
        settings_path=settings_path,
        hook_cmd=hook_cmd,
        dry_run=dry_run,
        force_rules=force_rules,
        autocompact_pct=autocompact_pct,
    )
    if merge_res.get("status") == "skipped":
        return {
            "status": "skipped",
            "reason": merge_res.get("reason", "invalid_json_preserved"),
            "path": str(settings_path),
            "dry_run": dry_run,
        }
    status = merge_res["status"]

    # Also wire global ~/.claude/CLAUDE.md so Claude Code knows about `body` / `body savings`
    # in every repository even when `body begin` was only run once from $HOME.
    global_claude_md_path = claude_dir / "CLAUDE.md"
    if not dry_run:
        claude_dir.mkdir(parents=True, exist_ok=True)
    global_claude_md_status = _fg('_upsert_marked_rule_file', _upsert_marked_rule_file)(
        global_claude_md_path,
        _fg('_load_bbb_rule_body', _load_bbb_rule_body)(),
        dry_run=dry_run,
        force_rules=force_rules,
    )

    return {
        "status": status,
        "path": str(settings_path),
        "claude_md_status": global_claude_md_status,
        "claude_md_path": str(global_claude_md_path),
        "autocompact_pct": merge_res.get("autocompact_pct"),
        "autocompact_status": merge_res.get("autocompact_status"),
        "dry_run": dry_run,
    }


def install_claude_code_local_agents_mcp(
    home_dir: Path | None = None,
    *,
    dry_run: bool = False,
    create_if_missing: bool = False,
) -> dict[str, Any]:
    """
    Idempotently register `wbc-local-agents-mcp` (`local_scout`) under `mcpServers`
    in `~/.claude.json` using an atomic tempfile write and `.bak` backup.
    Never clobbers existing `mcpServers` entries, other top-level keys, or corrupt JSON.
    """
    if home_dir is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return {
            "status": "skipped",
            "reason": "pytest_isolation",
            "path": str(Path.home() / ".claude.json"),
            "dry_run": dry_run,
        }

    home = (home_dir or Path.home()).expanduser().resolve()
    claude_json_path = home / ".claude.json"
    claude_dir = home / ".claude"
    has_claude_cli = _fg('shutil', shutil).which("claude") is not None if home_dir is None else False
    if (
        not claude_json_path.is_file()
        and not claude_dir.is_dir()
        and not has_claude_cli
        and not create_if_missing
    ):
        return {
            "status": "skipped",
            "reason": "no_global_claude_dir",
            "path": str(claude_json_path),
            "dry_run": dry_run,
        }

    if claude_json_path.is_symlink() or claude_json_path.parent.is_symlink():
        return {
            "status": "skipped",
            "reason": "symlink_refused",
            "path": str(claude_json_path),
            "dry_run": dry_run,
        }

    cfg: dict[str, Any] = {}
    existed_before = claude_json_path.exists()
    if existed_before:
        try:
            raw = claude_json_path.read_text(encoding="utf-8")
            if raw.strip():
                loaded = json.loads(raw)
                if not isinstance(loaded, dict):
                    return {
                        "status": "skipped",
                        "reason": "invalid_json_preserved",
                        "path": str(claude_json_path),
                        "dry_run": dry_run,
                    }
                cfg = loaded
        except (OSError, json.JSONDecodeError, ValueError):
            return {
                "status": "skipped",
                "reason": "invalid_json_preserved",
                "path": str(claude_json_path),
                "dry_run": dry_run,
            }

    mcp_bin = _fg('_find_persistent_binary', _find_persistent_binary)(("wbc-local-agents-mcp", "wbc-local-agents-mcp.exe"))
    if mcp_bin:
        target_entry: dict[str, Any] = {
            "command": mcp_bin,
            "args": [],
        }
    else:
        resolved_python = sys.executable or _fg('shutil', shutil).which("python3") or "python3"
        target_entry = {
            "command": resolved_python,
            "args": ["-m", "whole_body_compute.mcp.local_agents_server"],
        }

    servers = cfg.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        cfg["mcpServers"] = servers

    if servers.get("wbc-local-agents-mcp") == target_entry:
        status = "verified"
        changed = False
    else:
        status = "created" if not existed_before else "updated"
        servers["wbc-local-agents-mcp"] = dict(target_entry)
        changed = True

    backup_path = claude_json_path.with_name(f"{claude_json_path.name}.bak")
    if not dry_run and (changed or not existed_before):
        claude_json_path.parent.mkdir(parents=True, exist_ok=True)
        if existed_before and claude_json_path.is_file():
            tmp_bak = backup_path.with_name(f".{backup_path.name}.{os.getpid()}.tmp")
            tmp_bak.write_bytes(claude_json_path.read_bytes())
            os.replace(tmp_bak, backup_path)
        tmp_cfg = claude_json_path.with_name(f".{claude_json_path.name}.{os.getpid()}.tmp")
        tmp_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_cfg, claude_json_path)

    return {
        "status": status,
        "path": str(claude_json_path),
        "backup_path": str(backup_path) if (existed_before and changed and not dry_run) else "",
        "server_key": "wbc-local-agents-mcp",
        "command": target_entry["command"],
        "args": target_entry["args"],
        "dry_run": dry_run,
    }


def install_global_antigravity_hooks(
    hook_cmd: str | None = None,
    dry_run: bool = False,
    force_rules: bool = False,
    home_dir: Path | None = None,
    create_if_missing: bool = False,
) -> dict[str, Any]:
    """
    Safely merge Blood-Brain Barrier hooks into global `~/.gemini/config/hooks.json`
    when Antigravity is installed (`~/.gemini` exists or `agy` CLI is on PATH)
    or when invoked from `$HOME` (`create_if_missing=True`), so hooks fire across
    every repository without requiring per-repo `body begin`.
    Preserves all existing user hooks; never overwrites corrupt JSON.
    """
    if home_dir is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return {
            "status": "skipped",
            "reason": "pytest_isolation",
            "path": str(Path.home() / ".gemini" / "config" / "hooks.json"),
            "dry_run": dry_run,
        }
    home = (home_dir or Path.home()).expanduser().resolve()
    gemini_dir = home / ".gemini"
    gemini_config_dir = gemini_dir / "config"
    has_agy_cli = _fg('shutil', shutil).which("agy") is not None if home_dir is None else False
    has_agy_dir = (
        (gemini_dir / "antigravity").is_dir()
        or gemini_config_dir.is_dir()
        or gemini_dir.is_dir()
    )
    hooks_path = gemini_config_dir / "hooks.json"
    if not has_agy_dir and not has_agy_cli and not create_if_missing:
        return {
            "status": "skipped",
            "reason": "no_global_antigravity_dir",
            "path": str(hooks_path),
            "dry_run": dry_run,
        }

    resolved_cmd = hook_cmd or _fg('resolve_hook_command', resolve_hook_command)()
    gate_cfg = _fg('build_immune_gate_config', build_immune_gate_config)(resolved_cmd)

    existing_hooks: dict[str, Any] = {}
    status = "created"
    if hooks_path.is_file():
        try:
            raw = hooks_path.read_text(encoding="utf-8")
            parsed = json.loads(raw) if raw.strip() else {}
            if not isinstance(parsed, dict):
                return {
                    "status": "skipped",
                    "reason": "invalid_json_preserved",
                    "path": str(hooks_path),
                    "dry_run": dry_run,
                }
            existing_hooks = parsed
        except Exception:
            return {
                "status": "skipped",
                "reason": "invalid_json_preserved",
                "path": str(hooks_path),
                "dry_run": dry_run,
            }
        if not force_rules and existing_hooks.get("whole-body-immune-gate") == gate_cfg:
            status = "verified"
        else:
            status = "updated"

    merged_hooks = dict(existing_hooks)
    merged_hooks["whole-body-immune-gate"] = gate_cfg

    if not dry_run and status in ("created", "updated"):
        gemini_config_dir.mkdir(parents=True, exist_ok=True)
        hooks_path.write_text(json.dumps(merged_hooks, indent=2) + "\n", encoding="utf-8")

    return {
        "status": status,
        "path": str(hooks_path),
        "preserved_keys": [k for k in existing_hooks.keys() if k != "whole-body-immune-gate"],
        "dry_run": dry_run,
    }


def install_claude_desktop_bouncer(
    config_path: Path | str | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Wire the <450-token `whole-body-compute` Quota Bouncer MCP server into
    Claude Desktop's `claude_desktop_config.json`, creating an atomic `.wbc.bak`
    backup and preserving all existing `mcpServers` entries.
    """
    env_cfg = os.environ.get("WBC_CLAUDE_DESKTOP_CONFIG", "").strip()
    target = (
        Path(config_path).expanduser()
        if config_path is not None
        else (
            Path(env_cfg).expanduser()
            if env_cfg
            else (Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json")
        )
    )
    backup_path = target.with_name(f"{target.name}.wbc.bak")

    cfg: dict[str, Any] = {}
    if target.is_file():
        try:
            raw = target.read_text(encoding="utf-8")
            loaded = json.loads(raw) if raw.strip() else {}
            if not isinstance(loaded, dict):
                return {"status": "skipped", "reason": "invalid_json_preserved", "path": str(target)}
            cfg = loaded
        except (OSError, json.JSONDecodeError, ValueError):
            return {"status": "skipped", "reason": "invalid_json_preserved", "path": str(target)}

    body_bin = _fg('_find_persistent_binary', _find_persistent_binary)(("body", "body.exe"))
    if body_bin:
        cmd_str = body_bin
        cmd_args = ["claude-desktop-mcp"]
    else:
        cmd_str = sys.executable
        cmd_args = ["-m", "whole_body_compute.cli", "claude-desktop-mcp"]

    path_parts = [str(Path(cmd_str).parent)] if cmd_str else []
    for p in ("/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".local" / "bin"), "/usr/bin", "/bin"):
        if p not in path_parts:
            path_parts.append(p)

    servers = cfg.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        servers = {}
        cfg["mcpServers"] = servers

    servers["whole-body-compute"] = {
        "command": cmd_str,
        "args": cmd_args,
        "env": {"PATH": ":".join(path_parts)},
    }
    servers["wbc_receipt"] = {
        "command": sys.executable or "python3",
        "args": ["-m", "whole_body_compute.mcp.wbc_receipt_server"],
        "env": {"PATH": ":".join(path_parts)},
    }

    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            tmp_bak = backup_path.with_suffix(".tmp")
            tmp_bak.write_bytes(target.read_bytes())
            os.replace(tmp_bak, backup_path)
        tmp_cfg = target.with_suffix(".tmp")
        tmp_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_cfg, target)

    return {
        "status": "dry_run" if dry_run else "configured",
        "path": str(target),
        "backup_path": str(backup_path) if target.is_file() else "",
        "command": cmd_str,
        "args": cmd_args,
        "dry_run": dry_run,
    }
