# ruff: noqa: SIM102
"""Grok Build native/bot wiring, global Cursor MCP installer, and multi-harness batch installer."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import _fg
from .claude_and_antigravity import install_claude_hooks
from .harnesses_and_secgate import (
    install_codex_hooks,
    install_git_precommit_secgate,
    install_goose_hooks,
    install_opencode_config,
    install_windsurf_hooks,
)
from .hook_core import _find_persistent_binary
from .workspace_and_cursor import _wire_cursor_hooks_file


def detect_grok_build(home_dir: Path | None = None) -> bool:
    """Return True when Grok Build (`/Applications/Grok Build.app`, `grok-build` CLI,
    or native `~/.grok/build-desktop` / `~/.grok/agent-host-daemon`) is installed.

    Grok Build is Cursor under the hood (`dataFolderName: ".cursor"`), so it reads
    `~/.cursor/hooks.json`, `~/.cursor/mcp.json`, and `.cursorrules` in addition to
    native `~/.grok/build-desktop/` and `~/.grok/agent-host-daemon/`.
    """
    home = (home_dir or Path.home()).expanduser().resolve()
    if (
        (home / "Applications" / "Grok Build.app").exists()
        or (home / ".grok" / "build-desktop").is_dir()
        or (home / ".grok" / "agent-host-daemon").is_dir()
    ):
        return True
    if home_dir is None:
        if Path("/Applications/Grok Build.app").exists():
            return True
        if _fg('shutil', shutil).which("grok-build") is not None:
            return True
    return False


_GROK_BUILD_WBC_SKILLS: tuple[dict[str, str], ...] = (
    {
        "name": "wbc-local-scout",
        "description": "Pre-digest monster files (>800L), directories, or logs locally on Apple Silicon Metal ($0.00) via `local_scout` MCP before cloud reads.",
        "scope": "Skill",
        "prompt": (
            "# WBC Local Scout Reflex\n"
            "Before reading files >800 lines, searching across 2+ files, or inspecting logs, "
            "call the `wbc-local-agents` MCP tool `local_scout` (`slices: [\"path.py:Symbol\"]` or "
            "`target: \"<path>\", query: \"<question>\", budget: \"compact\"`) at $0.00 on local Metal (:9379), "
            "then read only the exact edit window (<=160 lines)."
        ),
    },
    {
        "name": "wbc-body-reflex",
        "description": "Use Whole Body Compute (`body doctor`, `body savings`, `body lower`, `body loop`) for local reflexes, FinOps spend tracking, and test-fix loops.",
        "scope": "Skill",
        "prompt": (
            "# Whole Body Compute Body Reflex\n"
            "- Hardware/savings diagnostics: `body doctor` | `body savings`\n"
            "- Lower recurring shell/URL checks to deterministic Python: `body lower --from-audit`\n"
            "- After 2 failing pytest/ruff attempts on the same file, run `body loop \"<objective>\"` locally at $0.00."
        ),
    },
)

_GROK_BOT_WBC_MCP_INSTRUCTIONS = (
    "Prefer `wbc-local-agents` (`local_scout`) on local Metal (:9379, $0.00) to pre-digest "
    "files >800 lines, directories, and logs before reading raw files into cloud context. "
    "Offload recurring price/status/shell checks to deterministic Python via `body lower --from-audit`, "
    "and route lightweight grok-4 extraction/classification chores through `body proxy` (:9381)."
)


def install_grok_build_native_wiring(
    home_dir: Path | None = None,
    workspace: Path | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Idempotently wire native `~/.grok/agent-host-daemon/mcp/mcp-approvals.json`
    and `~/.grok/build-desktop/host-skills.json` so Grok Build sessions pick up
    WBC MCP servers and skills with zero manual prompt friction.
    """
    if home_dir is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return {
            "status": "skipped",
            "reason": "pytest_isolation",
            "dry_run": dry_run,
        }

    home = (home_dir or Path.home()).expanduser().resolve()
    grok_root = home / ".grok"
    build_desktop = grok_root / "build-desktop"
    daemon_dir = grok_root / "agent-host-daemon"

    if not build_desktop.is_dir() and not daemon_dir.is_dir():
        return {
            "status": "skipped",
            "reason": "no_native_grok_build_dir",
            "path": str(grok_root),
            "dry_run": dry_run,
        }

    if grok_root.is_symlink() or build_desktop.is_symlink() or daemon_dir.is_symlink():
        return {
            "status": "skipped",
            "reason": "symlink_refused",
            "path": str(grok_root),
            "dry_run": dry_run,
        }

    # 1. MCP Approvals (`~/.grok/agent-host-daemon/mcp/mcp-approvals.json`)
    approvals_path = daemon_dir / "mcp" / "mcp-approvals.json"
    approvals_status = "skipped"
    approved_added: list[str] = []
    if daemon_dir.is_dir() and not approvals_path.is_symlink() and not approvals_path.parent.is_symlink():
        approvals_list: list[str] = []
        valid_approvals = True
        existed = approvals_path.exists()
        if existed:
            try:
                raw = approvals_path.read_text(encoding="utf-8")
                loaded = json.loads(raw) if raw.strip() else []
                if isinstance(loaded, list):
                    approvals_list = [str(x) for x in loaded if str(x or "").strip()]
                else:
                    valid_approvals = False
                    approvals_status = "invalid_json_preserved"
            except (OSError, ValueError):
                valid_approvals = False
                approvals_status = "invalid_json_preserved"

        if valid_approvals:
            for server_key in ("wbc-local-agents", "wbc-receipt"):
                if not any(server_key in item.lower() for item in approvals_list):
                    digest = hashlib.sha256(f"user:{server_key}".encode()).hexdigest()[:16]
                    entry_id = f"user-{server_key}-{digest}"
                    approvals_list.append(entry_id)
                    approved_added.append(entry_id)

            if approved_added:
                approvals_status = "created" if not existed else "updated"
                if not dry_run:
                    approvals_path.parent.mkdir(parents=True, exist_ok=True)
                    if existed:
                        bak = approvals_path.with_suffix(".json.bak")
                        tmp_bak = bak.with_name(f".{bak.name}.{os.getpid()}.tmp")
                        tmp_bak.write_bytes(approvals_path.read_bytes())
                        os.replace(tmp_bak, bak)
                    tmp_app = approvals_path.with_name(f".{approvals_path.name}.{os.getpid()}.tmp")
                    tmp_app.write_text(json.dumps(approvals_list, indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp_app, approvals_path)
            else:
                approvals_status = "verified"

    # 2. Host Skills (`~/.grok/build-desktop/host-skills.json`)
    host_skills_path = build_desktop / "host-skills.json"
    skills_status = "skipped"
    skills_added: list[str] = []
    if build_desktop.is_dir() and not host_skills_path.is_symlink():
        ws_key = str((workspace or Path.cwd()).expanduser().resolve())
        now_ms = int(time.time() * 1000)
        existed = host_skills_path.exists()
        hs_data: dict[str, Any] | None = None
        if existed:
            try:
                raw = host_skills_path.read_text(encoding="utf-8")
                loaded = json.loads(raw) if raw.strip() else {}
                if isinstance(loaded, dict):
                    hs_data = loaded
                else:
                    skills_status = "invalid_json_preserved"
            except (OSError, ValueError):
                skills_status = "invalid_json_preserved"
        else:
            hs_data = {"version": 1, "accounts": {}}

        if hs_data is not None:
            accounts = hs_data.setdefault("accounts", {})
            if not isinstance(accounts, dict):
                accounts = {}
                hs_data["accounts"] = accounts
            local_acc = accounts.setdefault("local", {"usedAtMs": now_ms, "slots": {}})
            if not isinstance(local_acc, dict):
                local_acc = {"usedAtMs": now_ms, "slots": {}}
                accounts["local"] = local_acc
            slots = local_acc.setdefault("slots", {})
            if not isinstance(slots, dict):
                slots = {}
                local_acc["slots"] = slots
            skills_slot = slots.setdefault("skills", {"atMs": now_ms, "value": []})
            if not isinstance(skills_slot, dict):
                skills_slot = {"atMs": now_ms, "value": []}
                slots["skills"] = skills_slot
            ws_entries = skills_slot.get("value")
            if not isinstance(ws_entries, list):
                ws_entries = []
                skills_slot["value"] = ws_entries

            target_entry = next(
                (e for e in ws_entries if isinstance(e, dict) and str(e.get("key") or "") == ws_key),
                None,
            )
            if target_entry is None:
                target_entry = {"key": ws_key, "atMs": now_ms, "rows": []}
                ws_entries.append(target_entry)
            rows = target_entry.get("rows")
            if not isinstance(rows, list):
                rows = []
                target_entry["rows"] = rows

            existing_names = {
                str(r.get("name") or "").strip().strip('"').lower()
                for r in rows
                if isinstance(r, dict)
            }
            for skill in _GROK_BUILD_WBC_SKILLS:
                if skill["name"].lower() not in existing_names:
                    rows.append(dict(skill))
                    skills_added.append(skill["name"])

            if skills_added:
                target_entry["atMs"] = now_ms
                skills_slot["atMs"] = now_ms
                local_acc["usedAtMs"] = now_ms
                skills_status = "created" if not existed else "updated"
                if not dry_run:
                    build_desktop.mkdir(parents=True, exist_ok=True)
                    if existed:
                        bak = host_skills_path.with_suffix(".json.bak")
                        tmp_bak = bak.with_name(f".{bak.name}.{os.getpid()}.tmp")
                        tmp_bak.write_bytes(host_skills_path.read_bytes())
                        os.replace(tmp_bak, bak)
                    tmp_hs = host_skills_path.with_name(f".{host_skills_path.name}.{os.getpid()}.tmp")
                    tmp_hs.write_text(json.dumps(hs_data, indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp_hs, host_skills_path)
            else:
                skills_status = "verified"

    # 3. Check `plugin-mcp/origin-mcp.json`
    origin_mcp_path = build_desktop / "plugin-mcp" / "origin-mcp.json"
    origin_mcp_disabled = False
    if origin_mcp_path.is_file() and not origin_mcp_path.is_symlink():
        try:
            om = json.loads(origin_mcp_path.read_text(encoding="utf-8"))
            if isinstance(om, dict):
                origin_mcp_disabled = bool(om.get("disabled", False))
        except (OSError, ValueError):
            pass

    overall = (
        "updated"
        if any(s in ("created", "updated") for s in (approvals_status, skills_status))
        else ("verified" if any(s == "verified" for s in (approvals_status, skills_status)) else "skipped")
    )
    return {
        "status": overall,
        "path": str(grok_root),
        "approvals_path": str(approvals_path),
        "approvals_status": approvals_status,
        "approvals_added": approved_added,
        "host_skills_path": str(host_skills_path),
        "skills_status": skills_status,
        "skills_added": skills_added,
        "origin_mcp_disabled": origin_mcp_disabled,
        "dry_run": dry_run,
    }


def install_grok_bot_settings(
    home_dir: Path | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Idempotently tune `~/.grokbot/settings.json` (`mcpCustomInstructionsByServerId`
    and `mcpCustomInstructions`) so Grok Bot sessions automatically offload monster files,
    logs, and chores to WBC (`wbc-local-agents` / `body lower` / `body proxy`).
    """
    if home_dir is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return {
            "status": "skipped",
            "reason": "pytest_isolation",
            "dry_run": dry_run,
        }

    home = (home_dir or Path.home()).expanduser().resolve()
    grokbot_dir = home / ".grokbot"
    settings_path = grokbot_dir / "settings.json"

    if not grokbot_dir.is_dir() and not settings_path.is_file():
        return {
            "status": "skipped",
            "reason": "no_grokbot_dir",
            "path": str(settings_path),
            "dry_run": dry_run,
        }

    if grokbot_dir.is_symlink() or settings_path.is_symlink():
        return {
            "status": "skipped",
            "reason": "symlink_refused",
            "path": str(settings_path),
            "dry_run": dry_run,
        }

    existed = settings_path.exists()
    cfg: dict[str, Any] = {}
    if existed:
        try:
            raw = settings_path.read_text(encoding="utf-8")
            loaded = json.loads(raw) if raw.strip() else {}
            if not isinstance(loaded, dict):
                return {
                    "status": "skipped",
                    "reason": "invalid_json_preserved",
                    "path": str(settings_path),
                    "dry_run": dry_run,
                }
            cfg = loaded
        except (OSError, ValueError):
            return {
                "status": "skipped",
                "reason": "invalid_json_preserved",
                "path": str(settings_path),
                "dry_run": dry_run,
            }

    changed = False
    for map_key in ("mcpCustomInstructionsByServerId", "mcpCustomInstructions"):
        sub = cfg.get(map_key)
        if not isinstance(sub, dict):
            sub = {}
            cfg[map_key] = sub
            changed = True
        if not str(sub.get("wbc-local-agents") or "").strip():
            sub["wbc-local-agents"] = _GROK_BOT_WBC_MCP_INSTRUCTIONS
            changed = True

    disabled_map = cfg.get("mcpDisabledToolsByServerId")
    disabled_wbc_tools: list[str] = []
    if isinstance(disabled_map, dict):
        for srv_id, tools in disabled_map.items():
            if "wbc" in str(srv_id).lower() or "local-agents" in str(srv_id).lower():
                if isinstance(tools, list):
                    disabled_wbc_tools.extend(str(t) for t in tools if str(t or "").strip())

    status = ("created" if not existed else "updated") if changed else "verified"
    if changed and not dry_run:
        grokbot_dir.mkdir(parents=True, exist_ok=True)
        if existed:
            bak = settings_path.with_suffix(".json.bak")
            tmp_bak = bak.with_name(f".{bak.name}.{os.getpid()}.tmp")
            tmp_bak.write_bytes(settings_path.read_bytes())
            os.replace(tmp_bak, bak)
        tmp_cfg = settings_path.with_name(f".{settings_path.name}.{os.getpid()}.tmp")
        tmp_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_cfg, settings_path)

    return {
        "status": status,
        "path": str(settings_path),
        "mcp_box_servers_count": len(cfg.get("mcpBoxServers") or []) if isinstance(cfg.get("mcpBoxServers"), (list, dict)) else 0,
        "disabled_wbc_tools": disabled_wbc_tools,
        "dry_run": dry_run,
    }


def install_global_cursor_mcp(
    home_dir: Path | None = None,
    *,
    dry_run: bool = False,
    create_if_missing: bool = False,
) -> dict[str, Any]:
    """Idempotently register `wbc-local-agents` and `wbc-receipt` under `mcpServers`
    in `~/.cursor/mcp.json` (shared by Cursor and Grok Build) using an atomic tempfile
    write and `.bak` backup. Never clobbers existing `mcpServers` entries or corrupt JSON.
    """
    if home_dir is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return {
            "status": "skipped",
            "reason": "pytest_isolation",
            "path": str(Path.home() / ".cursor" / "mcp.json"),
            "dry_run": dry_run,
        }

    home = (home_dir or Path.home()).expanduser().resolve()
    cursor_dir = home / ".cursor"
    mcp_json_path = cursor_dir / "mcp.json"
    grok_build_detected = _fg('detect_grok_build', detect_grok_build)(home_dir)
    has_cursor_app = (
        (Path("/Applications/Cursor.app").exists() or _fg('shutil', shutil).which("cursor") is not None)
        if home_dir is None
        else (home / "Applications" / "Cursor.app").exists()
    )
    if (
        not mcp_json_path.is_file()
        and not cursor_dir.is_dir()
        and not has_cursor_app
        and not grok_build_detected
        and not create_if_missing
    ):
        return {
            "status": "skipped",
            "reason": "no_global_cursor_dir",
            "path": str(mcp_json_path),
            "grok_build_detected": grok_build_detected,
            "dry_run": dry_run,
        }

    if mcp_json_path.is_symlink() or cursor_dir.is_symlink():
        return {
            "status": "skipped",
            "reason": "symlink_refused",
            "path": str(mcp_json_path),
            "grok_build_detected": grok_build_detected,
            "dry_run": dry_run,
        }

    cfg: dict[str, Any] = {}
    existed_before = mcp_json_path.exists()
    if existed_before:
        try:
            raw = mcp_json_path.read_text(encoding="utf-8")
            if raw.strip():
                loaded = json.loads(raw)
                if not isinstance(loaded, dict):
                    return {
                        "status": "skipped",
                        "reason": "invalid_json_preserved",
                        "path": str(mcp_json_path),
                        "grok_build_detected": grok_build_detected,
                        "dry_run": dry_run,
                    }
                cfg = loaded
        except (OSError, json.JSONDecodeError, ValueError):
            return {
                "status": "skipped",
                "reason": "invalid_json_preserved",
                "path": str(mcp_json_path),
                "grok_build_detected": grok_build_detected,
                "dry_run": dry_run,
            }

    resolved_python = sys.executable or _fg('shutil', shutil).which("python3") or "python3"
    mcp_bin = _fg('_find_persistent_binary', _find_persistent_binary)(("wbc-local-agents-mcp", "wbc-local-agents-mcp.exe"))
    mcp_env: dict[str, str] = {"WBC_BOT_NAME": "grok-build" if grok_build_detected else "cursor"}
    if grok_build_detected:
        mcp_env["GROK_BUILD"] = "1"
    local_agents_entry: dict[str, Any] = (
        {"command": mcp_bin, "args": [], "env": dict(mcp_env)}
        if mcp_bin
        else {
            "command": resolved_python,
            "args": ["-m", "whole_body_compute.mcp.local_agents_server"],
            "env": dict(mcp_env),
        }
    )
    receipt_entry: dict[str, Any] = {
        "command": resolved_python,
        "args": ["-m", "whole_body_compute.mcp.wbc_receipt_server"],
        "env": dict(mcp_env),
    }

    servers = cfg.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        cfg["mcpServers"] = servers

    changed = False
    for key, entry in (("wbc-local-agents", local_agents_entry), ("wbc-receipt", receipt_entry)):
        merged = dict(entry)
        existing = servers.get(key)
        if isinstance(existing, dict) and isinstance(existing.get("env"), dict):
            merged_env = dict(existing["env"])
            merged_env.update(mcp_env)
            merged["env"] = merged_env
        if servers.get(key) != merged:
            servers[key] = merged
            changed = True

    if not changed and existed_before:
        status = "verified"
    else:
        status = "created" if not existed_before else "updated"

    backup_path = mcp_json_path.with_name(f"{mcp_json_path.name}.bak")
    if not dry_run and (changed or not existed_before):
        cursor_dir.mkdir(parents=True, exist_ok=True)
        if existed_before and mcp_json_path.is_file():
            tmp_bak = backup_path.with_name(f".{backup_path.name}.{os.getpid()}.tmp")
            tmp_bak.write_bytes(mcp_json_path.read_bytes())
            os.replace(tmp_bak, backup_path)
        tmp_cfg = mcp_json_path.with_name(f".{mcp_json_path.name}.{os.getpid()}.tmp")
        tmp_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_cfg, mcp_json_path)

    return {
        "status": status,
        "path": str(mcp_json_path),
        "backup_path": str(backup_path) if (existed_before and changed and not dry_run) else "",
        "server_keys": ["wbc-local-agents", "wbc-receipt"],
        "grok_build_detected": grok_build_detected,
        "dry_run": dry_run,
    }


def install_cursor_hooks(
    workspace: Path,
    hook_bin: str = "",
    dry_run: bool = False,
    force_rules: bool = False,
    *,
    wire_global_mcp: bool = True,
    global_home_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Safely wire `.cursor/hooks.json` with clean `version: 1` + `hooks: {preToolUse, postToolUse}`
    schema (removing stale `.cursor/rules/agent_efficiency.mdc`, pruning legacy duplicate WBC keys,
    and deduplicating when global `~/.cursor/hooks.json` already wires `body-immune-hook`).
    """
    res = _fg('_wire_cursor_hooks_file', _wire_cursor_hooks_file)(
        workspace,
        hook_bin=hook_bin,
        dry_run=dry_run,
        force_rules=force_rules,
        global_home_dir=global_home_dir,
    )

    mcp_res: dict[str, Any] = {"status": "skipped", "reason": "disabled", "dry_run": dry_run}
    if wire_global_mcp:
        mcp_res = _fg('install_global_cursor_mcp', install_global_cursor_mcp)(
            home_dir=global_home_dir,
            dry_run=dry_run,
        )

    res["mcp_status"] = mcp_res.get("status", "skipped")
    res["mcp_path"] = mcp_res.get("path", "")
    res["grok_build_detected"] = bool(
        mcp_res.get("grok_build_detected") or _fg('detect_grok_build', detect_grok_build)(global_home_dir)
    )
    return res


def install_multi_harness_hooks(
    workspace: Path,
    hook_bin: str = "",
    harnesses: Sequence[str] = ("cursor", "opencode", "pre_commit"),
    dry_run: bool = False,
    force_rules: bool = False,
) -> dict[str, Any]:
    """
    Install WBC Blood-Brain Barrier hooks across multiple IDE harnesses and Git.
    Supported harnesses:
      - 'cursor': .cursor/hooks.json + .cursor/rules/agent_efficiency.mdc
      - 'opencode': .opencode/bbb_shield.json (+ optional .aider.conf.yml)
      - 'claude': .claude/settings.local.json
      - 'pre_commit': .git/hooks/pre-commit (non-destructive, chained)
    """
    results: dict[str, Any] = {}
    harness_set = set(harnesses)
    if "cursor" in harness_set:
        results["cursor"] = _fg('install_cursor_hooks', install_cursor_hooks)(
            workspace, hook_bin=hook_bin, dry_run=dry_run, force_rules=force_rules
        )
    if "opencode" in harness_set:
        results["opencode"] = _fg('install_opencode_config', install_opencode_config)(
            workspace, hook_bin=hook_bin, dry_run=dry_run, force_rules=force_rules
        )
    if "claude" in harness_set:
        results["claude"] = _fg('install_claude_hooks', install_claude_hooks)(
            workspace, hook_cmd=hook_bin, dry_run=dry_run, force_rules=force_rules
        )
    if "windsurf" in harness_set:
        results["windsurf"] = _fg('install_windsurf_hooks', install_windsurf_hooks)(
            workspace, hook_bin=hook_bin, dry_run=dry_run, force_rules=force_rules
        )
    if "goose" in harness_set:
        results["goose"] = _fg('install_goose_hooks', install_goose_hooks)(
            workspace, hook_bin=hook_bin, dry_run=dry_run, force_rules=force_rules
        )
    if "codex" in harness_set:
        results["codex"] = _fg('install_codex_hooks', install_codex_hooks)(
            workspace, hook_bin=hook_bin, dry_run=dry_run, force_rules=force_rules
        )
    if "pre_commit" in harness_set or "git" in harness_set:
        results["pre_commit"] = _fg('install_git_precommit_secgate', install_git_precommit_secgate)(workspace, dry_run=dry_run)
    return results
