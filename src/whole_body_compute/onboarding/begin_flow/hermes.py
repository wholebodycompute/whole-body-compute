# ruff: noqa: BLE001
"""Hermes (~/.hermes) integration wiring, atomic 0600 JSON backups/writes, and awakening banner."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import _fg
from .hook_core import resolve_hook_command

_HERMES_WBC_HOOK_MARKERS = (
    "body-immune-hook",
    "immune-hook",
    "whole_body_compute.organs.immune",
)


def _is_wbc_hermes_hook_cmd(cmd: Any, resolved_hook_cmd: str) -> bool:
    """Return True if a Hermes hook command string already references WBC's immune hook."""
    if not isinstance(cmd, str):
        return False
    stripped = cmd.strip()
    if not stripped:
        return False
    if stripped == resolved_hook_cmd.strip():
        return True
    return any(marker in stripped for marker in _HERMES_WBC_HOOK_MARKERS)


def _resolve_hook_script_mtime_iso(hook_cmd: str) -> str | None:
    """Return UTC ISO-8601 Z mtime of the hook script referenced by `hook_cmd`, or None."""
    import shlex
    from datetime import datetime, timezone

    try:
        tokens = shlex.split(hook_cmd)
    except ValueError:
        tokens = [hook_cmd.strip().strip("'\"")]
    if not tokens:
        return None
    candidate = Path(tokens[0]).expanduser()
    try:
        if candidate.is_file():
            mtime = candidate.stat().st_mtime
            return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        pass
    return None


def _create_timestamped_backup(config_path: Path) -> Path:
    """Copy `config_path` to `<config_path>.bak-YYYYMMDD-HHMM` (adding `-SS` if needed) without overwriting."""
    from datetime import datetime

    if config_path.is_symlink():
        raise OSError(f"Refusing to back up symlinked config path: {config_path}")

    now_dt = datetime.now()
    ts_min = now_dt.strftime("%Y%m%d-%H%M")
    backup_path = config_path.with_name(f"{config_path.name}.bak-{ts_min}")
    if backup_path.exists() or backup_path.is_symlink():
        ts_sec = now_dt.strftime("%Y%m%d-%H%M-%S")
        backup_path = config_path.with_name(f"{config_path.name}.bak-{ts_sec}")
        counter = 1
        while backup_path.exists() or backup_path.is_symlink():
            backup_path = config_path.with_name(f"{config_path.name}.bak-{ts_sec}-{counter}")
            counter += 1

    raw_bytes = config_path.read_bytes()
    fd, tmp_name = tempfile.mkstemp(
        dir=str(config_path.parent),
        prefix=f".{backup_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw_bytes)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, backup_path)
        os.chmod(backup_path, 0o600)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return backup_path


def _write_json_atomic_0600(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON file with 0o600 permissions."""
    if path.is_symlink():
        raise OSError(f"Refusing to overwrite symlinked file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def setup_hermes_integration(
    hermes_home: Path | None = None,
    profile: str | None = None,
    hook_cmd: str | None = None,
    dry_run: bool = False,
    run_observer: bool = True,
    install_observer_agent: bool = True,
    launch_agents_dir: Path | str | None = None,
) -> dict[str, Any]:
    """
    Wire Whole Body Compute into a Hermes Agent installation (`~/.hermes/`):
    1. Timestamped backup of target `config.yaml` before any modification.
    2. Safe YAML merge of `hooks.pre_tool_call` and `mcp_servers.wbc-local-agents`
       without touching `model:`, `fallback_providers:`, `gateway:`, or other MCP servers.
    3. Idempotent `0o600` allowlist approval in `<hermes_home>/shell-hooks-allowlist.json`.
    4. Install bundled `wbc-shield` plugin into `<hermes_home>/plugins/wbc-shield/`.
    5. Optional fail-open initial observer sweep via `collect_hermes_snapshot`.
    """
    import re
    from datetime import datetime, timezone

    import yaml

    if hermes_home is not None:
        resolved_home = Path(hermes_home).expanduser()
    elif os.environ.get("HERMES_HOME"):
        resolved_home = Path(os.environ["HERMES_HOME"]).expanduser()
    else:
        resolved_home = Path.home() / ".hermes"

    if not resolved_home.is_dir():
        return {
            "detected": False,
            "status": "not_found",
            "hermes_home": str(resolved_home),
        }

    clean_profile = profile.strip() if isinstance(profile, str) and profile.strip() else None
    if clean_profile is not None:
        if (
            clean_profile in (".", "..")
            or "/" in clean_profile
            or "\\" in clean_profile
            or not re.fullmatch(r"[A-Za-z0-9._-]+", clean_profile)
        ):
            return {
                "detected": True,
                "status": "error",
                "error": f"Invalid Hermes profile name: {clean_profile!r}",
                "hermes_home": str(resolved_home),
            }
        profiles_root = (resolved_home / "profiles").resolve()
        candidate_cfg = (profiles_root / clean_profile / "config.yaml").resolve()
        if not candidate_cfg.is_relative_to(profiles_root):
            return {
                "detected": True,
                "status": "error",
                "error": f"Hermes profile path escapes profiles directory: {clean_profile!r}",
                "hermes_home": str(resolved_home),
            }
        config_path = resolved_home / "profiles" / clean_profile / "config.yaml"
    else:
        config_path = resolved_home / "config.yaml"
    resolved_hook_cmd = str(hook_cmd) if hook_cmd else _fg('resolve_hook_command', resolve_hook_command)()
    resolved_python = sys.executable or _fg('shutil', shutil).which("python3") or "python3"

    # 1. Load existing YAML safely
    if config_path.is_symlink():
        return {
            "detected": True,
            "status": "error",
            "error": f"Refusing to operate on symlinked config path: {config_path}",
            "hermes_home": str(resolved_home),
            "config_path": str(config_path),
        }
    config_existed = config_path.is_file()
    if config_existed:
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            return {
                "detected": True,
                "status": "error",
                "error": f"Failed to parse {config_path}: {exc}",
                "hermes_home": str(resolved_home),
                "config_path": str(config_path),
            }
        if loaded is None:
            data: dict[str, Any] = {}
        elif isinstance(loaded, dict):
            data = loaded
        else:
            return {
                "detected": True,
                "status": "error",
                "error": f"Expected YAML mapping in {config_path}, got {type(loaded).__name__}",
                "hermes_home": str(resolved_home),
                "config_path": str(config_path),
            }
    else:
        data = {}

    config_changed = False

    # 2a. Wire hooks.pre_tool_call (deduplicated)
    target_hook_entry = {
        "command": resolved_hook_cmd,
        "timeout": 10,
        "fail_closed": False,
    }
    hooks_cfg = data.get("hooks")
    if hooks_cfg is None or not isinstance(hooks_cfg, dict):
        hooks_cfg = {}
        data["hooks"] = hooks_cfg

    raw_pre = hooks_cfg.get("pre_tool_call")
    if raw_pre is None:
        pre_list: list[Any] = []
        hooks_cfg["pre_tool_call"] = pre_list
    elif isinstance(raw_pre, list):
        pre_list = raw_pre
    elif isinstance(raw_pre, dict):
        pre_list = [raw_pre]
        hooks_cfg["pre_tool_call"] = pre_list
    else:
        pre_list = []
        hooks_cfg["pre_tool_call"] = pre_list

    existing_idx: int | None = None
    for idx, item in enumerate(pre_list):
        if isinstance(item, dict) and _is_wbc_hermes_hook_cmd(item.get("command"), resolved_hook_cmd):
            existing_idx = idx
            break

    if existing_idx is not None:
        existing_entry = pre_list[existing_idx]
        if (
            existing_entry.get("command") == target_hook_entry["command"]
            and existing_entry.get("timeout") == target_hook_entry["timeout"]
            and existing_entry.get("fail_closed") is target_hook_entry["fail_closed"]
        ):
            hook_status = "verified"
        else:
            existing_entry["command"] = target_hook_entry["command"]
            existing_entry["timeout"] = target_hook_entry["timeout"]
            existing_entry["fail_closed"] = target_hook_entry["fail_closed"]
            hook_status = "updated"
            config_changed = True
    else:
        pre_list.append(target_hook_entry)
        hook_status = "added"
        config_changed = True

    # 2b. Wire mcp_servers.wbc-local-agents (preserving all other mcp_servers)
    target_mcp_entry = {
        "command": resolved_python,
        "args": ["-m", "whole_body_compute.mcp.local_agents_server"],
    }
    mcp_cfg = data.get("mcp_servers")
    if mcp_cfg is None or not isinstance(mcp_cfg, dict):
        mcp_cfg = {}
        data["mcp_servers"] = mcp_cfg

    existing_mcp = mcp_cfg.get("wbc-local-agents")
    if existing_mcp == target_mcp_entry:
        mcp_status = "verified"
    else:
        mcp_status = "updated" if "wbc-local-agents" in mcp_cfg else "added"
        mcp_cfg["wbc-local-agents"] = target_mcp_entry
        config_changed = True

    # 2c. Enable wbc-shield in plugins.enabled (respecting explicit plugins.disabled)
    plugins_cfg = data.get("plugins")
    if plugins_cfg is None or not isinstance(plugins_cfg, dict):
        plugins_cfg = {}
        data["plugins"] = plugins_cfg
    disabled_plugins = plugins_cfg.get("disabled")
    disabled_set = {str(x) for x in disabled_plugins} if isinstance(disabled_plugins, list) else set()
    if "wbc-shield" not in disabled_set:
        enabled_plugins = plugins_cfg.get("enabled")
        if not isinstance(enabled_plugins, list):
            enabled_plugins = []
            plugins_cfg["enabled"] = enabled_plugins
        if "wbc-shield" not in enabled_plugins:
            enabled_plugins.append("wbc-shield")
            config_changed = True

    # 3. Backup & atomic YAML write
    backup_path: Path | None = None
    if config_changed and not dry_run:
        if config_path.is_symlink():
            return {
                "detected": True,
                "status": "error",
                "error": f"Refusing to operate on symlinked config path: {config_path}",
                "hermes_home": str(resolved_home),
                "config_path": str(config_path),
            }
        target_mode = 0o600
        if config_existed:
            try:
                target_mode = stat.S_IMODE(config_path.stat().st_mode) & 0o600
            except OSError:
                target_mode = 0o600
            backup_path = _create_timestamped_backup(config_path)
            if backup_path.is_symlink():
                return {
                    "detected": True,
                    "status": "error",
                    "error": f"Refusing to use symlinked backup path: {backup_path}",
                    "hermes_home": str(resolved_home),
                    "config_path": str(config_path),
                }
        config_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        dumped = yaml.safe_dump(
            data,
            sort_keys=False,
            default_flow_style=False,
            allow_unicode=True,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=str(config_path.parent),
            prefix=f".{config_path.name}.",
            suffix=".tmp",
        )
        tmp_cfg = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(dumped)
            os.chmod(tmp_cfg, target_mode)
            os.replace(tmp_cfg, config_path)
            os.chmod(config_path, target_mode)
        except Exception:
            try:
                tmp_cfg.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    # 4. Allowlist consent (<hermes_home>/shell-hooks-allowlist.json, 0o600)
    allowlist_path = resolved_home / "shell-hooks-allowlist.json"
    if allowlist_path.is_symlink():
        return {
            "detected": True,
            "status": "error",
            "error": f"Refusing to operate on symlinked allowlist path: {allowlist_path}",
            "hermes_home": str(resolved_home),
            "allowlist_path": str(allowlist_path),
        }
    allowlist_data: dict[str, Any] = {}
    if allowlist_path.is_file():
        try:
            parsed_al = json.loads(allowlist_path.read_text(encoding="utf-8"))
            if isinstance(parsed_al, dict):
                allowlist_data = parsed_al
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            allowlist_data = {}

    approvals = allowlist_data.get("approvals")
    if not isinstance(approvals, list):
        approvals = []
    allowlist_data["approvals"] = approvals

    script_mtime_iso = _resolve_hook_script_mtime_iso(resolved_hook_cmd)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    al_match_idx: int | None = None
    for idx, item in enumerate(approvals):
        if (
            isinstance(item, dict)
            and item.get("event") == "pre_tool_call"
            and _is_wbc_hermes_hook_cmd(item.get("command"), resolved_hook_cmd)
        ):
            al_match_idx = idx
            break

    allowlist_changed = False
    if al_match_idx is not None:
        existing_al = approvals[al_match_idx]
        if (
            existing_al.get("command") == resolved_hook_cmd
            and existing_al.get("script_mtime_at_approval") == script_mtime_iso
        ):
            allowlist_status = "verified"
        else:
            existing_al["command"] = resolved_hook_cmd
            existing_al["approved_at"] = now_iso
            existing_al["script_mtime_at_approval"] = script_mtime_iso
            allowlist_status = "updated"
            allowlist_changed = True
    else:
        approvals.append(
            {
                "event": "pre_tool_call",
                "command": resolved_hook_cmd,
                "approved_at": now_iso,
                "script_mtime_at_approval": script_mtime_iso,
            }
        )
        allowlist_status = "added"
        allowlist_changed = True

    if not dry_run:
        if allowlist_changed or not allowlist_path.is_file():
            _write_json_atomic_0600(allowlist_path, allowlist_data)
        else:
            try:
                os.chmod(allowlist_path, 0o600)
            except OSError:
                pass

    # 5. Install bundled wbc-shield plugin (<hermes_home>/plugins/wbc-shield/)
    plugin_src_dir = Path(__file__).resolve().parents[2] / "bundled" / "hermes_plugin"
    plugin_dest_dir = resolved_home / "plugins" / "wbc-shield"
    if plugin_dest_dir.is_symlink():
        return {
            "detected": True,
            "status": "error",
            "error": f"Refusing to operate on symlinked plugin directory: {plugin_dest_dir}",
            "hermes_home": str(resolved_home),
            "plugin_dir": str(plugin_dest_dir),
        }
    plugin_files = ("plugin.yaml", "__init__.py")
    plugin_created = 0
    plugin_updated = 0
    for fname in plugin_files:
        src_file = plugin_src_dir / fname
        if not src_file.is_file():
            continue
        dst_file = plugin_dest_dir / fname
        if dst_file.is_symlink():
            return {
                "detected": True,
                "status": "error",
                "error": f"Refusing to overwrite symlinked plugin file: {dst_file}",
                "hermes_home": str(resolved_home),
                "plugin_dir": str(plugin_dest_dir),
            }
        src_bytes = src_file.read_bytes()
        if dst_file.is_file():
            if dst_file.read_bytes() == src_bytes:
                continue
            plugin_updated += 1
        else:
            plugin_created += 1
        if not dry_run:
            plugin_dest_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(plugin_dest_dir),
                prefix=f".{fname}.",
                suffix=".tmp",
            )
            tmp_plugin = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(src_bytes)
                os.chmod(tmp_plugin, 0o644)
                os.replace(tmp_plugin, dst_file)
                os.chmod(dst_file, 0o644)
            except Exception:
                try:
                    tmp_plugin.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

    if plugin_created and not plugin_updated:
        plugin_status = "dry_run" if dry_run else "installed"
    elif plugin_created or plugin_updated:
        plugin_status = "dry_run" if dry_run else "updated"
    else:
        plugin_status = "verified"

    # 6. Initial observer sweep (fail-open)
    if run_observer and not dry_run:
        try:
            from whole_body_compute.integrations.hermes_observer import (
                collect_hermes_snapshot,
            )

            snap = collect_hermes_snapshot(hermes_home=resolved_home, persist=True)
            fleet = snap.get("fleet") or {}
            observer_summary: dict[str, Any] = {
                "status": "ok",
                "profiles_discovered": int(fleet.get("profiles_discovered", 0)),
                "sessions_total": int(fleet.get("sessions_total", 0)),
                "local_call_pct": float(fleet.get("local_call_pct", 0.0)),
                "cloud_cost_usd": float(fleet.get("cloud_cost_usd", 0.0)),
            }
        except Exception as exc:
            observer_summary = {"status": "error", "error": str(exc)}
    else:
        observer_summary = {"status": "skipped"}

    # 7. Auto-install hourly Hermes observer LaunchAgent on macOS (fail-open, hermetic in pytest)
    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("WBC_TESTING") == "1")
    should_install_la = (
        install_observer_agent
        and (sys.platform == "darwin" or launch_agents_dir is not None)
        and (not in_pytest or launch_agents_dir is not None)
    )
    if should_install_la:
        try:
            from whole_body_compute.integrations.hermes_connect import (
                install_observer_launchagent,
            )

            observer_la_summary: dict[str, Any] = install_observer_launchagent(
                hermes_home=resolved_home,
                launch_agents_dir=launch_agents_dir,
                dry_run=dry_run,
            )
        except Exception as exc:
            observer_la_summary = {"status": "error", "error": str(exc)}
    else:
        observer_la_summary = {"status": "skipped"}

    any_changed = config_changed or allowlist_changed or bool(plugin_created or plugin_updated)
    if dry_run:
        overall_status = "dry_run"
    elif any_changed:
        overall_status = "configured" if (not config_existed or hook_status == "added") else "updated"
    else:
        overall_status = "verified"

    return {
        "detected": True,
        "status": overall_status,
        "dry_run": dry_run,
        "hermes_home": str(resolved_home),
        "profile": clean_profile or "default",
        "config_path": str(config_path),
        "backup_path": str(backup_path) if backup_path else None,
        "hook_command": resolved_hook_cmd,
        "hook_status": hook_status,
        "mcp_status": mcp_status,
        "allowlist_path": str(allowlist_path),
        "allowlist_status": allowlist_status,
        "plugin_dir": str(plugin_dest_dir),
        "plugin_status": plugin_status,
        "observer": observer_summary,
        "observer_launchagent": observer_la_summary,
    }


def format_hermes_begin_banner(result: dict[str, Any]) -> str:
    """Format terminal summary for standalone `body begin --hermes`."""
    if not result.get("detected"):
        return (
            "\nWHOLE BODY COMPUTE - HERMES AGENT INTEGRATION\n"
            + "═" * 72
            + f"\n  • Status:     NOT FOUND ({result.get('hermes_home', '~/.hermes')} does not exist)\n"
            + "  • Next Step:  Install/initialize Hermes Agent first, then re-run `body begin --hermes`.\n"
            + "═" * 72
            + "\n"
        )
    if result.get("status") == "error":
        return (
            "\nWHOLE BODY COMPUTE - HERMES AGENT INTEGRATION\n"
            + "═" * 72
            + f"\n  • Status:     ERROR -> {result.get('error')}\n"
            + "═" * 72
            + "\n"
        )
    dry_tag = " [DRY-RUN]" if result.get("dry_run") else ""
    obs = result.get("observer") or {}
    if obs.get("status") == "ok":
        obs_str = (
            f"OK ({obs.get('profiles_discovered', 0)} profiles, "
            f"{obs.get('sessions_total', 0)} sessions, "
            f"{obs.get('local_call_pct', 0.0):.1f}% local, "
            f"${obs.get('cloud_cost_usd', 0.0):.2f} cloud)"
        )
    else:
        obs_str = str(obs.get("status", "skipped")).upper()

    lines = [
        "",
        f"WHOLE BODY COMPUTE - HERMES AGENT INTEGRATION (`body begin --hermes`){dry_tag}",
        "═" * 72,
        f"  • Hermes Home:    {result.get('hermes_home')} (profile: {result.get('profile', 'default')})",
        f"  • Config File:    {str(result.get('status', 'configured')).upper()} -> {result.get('config_path')}",
        f"  • Backup Path:    {result.get('backup_path') or 'none (no prior config modified)'}",
        f"  • PreToolCall:    {str(result.get('hook_status', 'verified')).upper()} -> {result.get('hook_command')}",
        f"  • Allowlist:      {str(result.get('allowlist_status', 'verified')).upper()} -> {result.get('allowlist_path')} (0600)",
        f"  • Shield Plugin:  {str(result.get('plugin_status', 'verified')).upper()} -> {result.get('plugin_dir')}",
        f"  • MCP Server:     {str(result.get('mcp_status', 'verified')).upper()} -> wbc-local-agents",
        f"  • Observer Sweep: {obs_str}",
        "═" * 72,
        "",
    ]
    return "\n".join(lines)
