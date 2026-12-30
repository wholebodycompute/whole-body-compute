"""Turn-key Antigravity plugin installer for `body connect antigravity`.

Copies the bundled `whole-body-compute-plugin` into
`~/.gemini/config/plugins/whole-body-compute-plugin/` (preserving executable
bits on `bin/*`), safely enables it in `~/.gemini/config/config.json` with a
timestamped backup, leaves all other user plugins untouched, and smoke-checks
that the MCP server modules are importable.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

PLUGIN_NAME = "whole-body-compute-plugin"
MCP_MODULES: tuple[str, ...] = (
    "whole_body_compute.mcp.local_agents_server",
    "whole_body_compute.mcp.wbc_receipt_server",
)


def bundled_antigravity_plugin_dir() -> Path:
    """Return the path to the repo/wheel-bundled Antigravity plugin."""
    return Path(__file__).resolve().parent.parent / "bundled" / "antigravity_plugin"


def _resolve_paths(home_dir: Path | str | None = None) -> tuple[Path, Path, Path, Path]:
    home = (Path(home_dir) if home_dir is not None else Path.home()).expanduser().resolve()
    gemini_dir = home / ".gemini"
    config_dir = gemini_dir / "config"
    plugins_dir = config_dir / "plugins"
    plugin_dest = plugins_dir / PLUGIN_NAME
    config_path = config_dir / "config.json"
    return gemini_dir, config_dir, plugin_dest, config_path


def _is_antigravity_detected(gemini_dir: Path, *, home_dir: Path | str | None = None) -> bool:
    has_dir = (
        gemini_dir.is_dir()
        or (gemini_dir / "config").is_dir()
        or (gemini_dir / "antigravity").is_dir()
    )
    if has_dir:
        return True
    if home_dir is None:
        return shutil.which("agy") is not None
    return False


def _detect_hardware_tier_note() -> dict[str, Any]:
    """Best-effort RAM tier summary without failing install."""
    try:
        from whole_body_compute.local.hardware_tier import resolve_hardware_tier

        tier = resolve_hardware_tier()
        if hasattr(tier, "to_dict"):
            return dict(tier.to_dict())
    except (ImportError, OSError, RuntimeError, ValueError, TypeError):
        return {}
    return {}


def check_mcp_modules_importable(
    modules: tuple[str, ...] = MCP_MODULES,
) -> dict[str, bool]:
    """Smoke-check that required WBC MCP server modules are discoverable."""
    results: dict[str, bool] = {}
    for mod in modules:
        try:
            results[mod] = importlib.util.find_spec(mod) is not None
        except (ImportError, ValueError, AttributeError):
            results[mod] = False
    return results


def _copy_plugin_tree(src: Path, dst: Path) -> list[str]:
    """Copy bundled plugin files into `dst`, preserving executable bits on `bin/*`."""
    copied: list[str] = []
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".agents"))
        rel_root = Path(root).relative_to(src)
        target_root = dst / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for fname in sorted(files):
            if fname == ".DS_Store" or fname.endswith(".pyc"):
                continue
            src_file = Path(root) / fname
            dst_file = target_root / fname
            shutil.copy2(src_file, dst_file)
            if rel_root.parts and rel_root.parts[0] == "bin":
                mode = dst_file.stat().st_mode
                dst_file.chmod(mode | 0o755)
            copied.append(str((rel_root / fname).as_posix()))
    return copied


def _load_config_json(config_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Load `config.json`, returning `(None, reason)` if corrupt/non-dict."""
    if not config_path.is_file():
        return {}, None
    try:
        raw = config_path.read_text(encoding="utf-8")
        parsed = json.loads(raw) if raw.strip() else {}
        if not isinstance(parsed, dict):
            return None, "invalid_json_preserved"
        return parsed, None
    except (OSError, json.JSONDecodeError, ValueError):
        return None, "invalid_json_preserved"


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def connect_antigravity(
    *,
    home_dir: Path | str | None = None,
    dry_run: bool = False,
    create_missing: bool = False,
    plugin_src: Path | str | None = None,
) -> dict[str, Any]:
    """Install and enable the bundled Antigravity plugin."""
    src = Path(plugin_src).expanduser().resolve() if plugin_src else bundled_antigravity_plugin_dir()
    gemini_dir, _config_dir, plugin_dest, config_path = _resolve_paths(home_dir)
    detected = _is_antigravity_detected(gemini_dir, home_dir=home_dir)
    mcp_checks = check_mcp_modules_importable()
    mcp_ok = all(mcp_checks.values())
    hw_tier = _detect_hardware_tier_note()

    if not src.is_dir() or not (src / "plugin.json").is_file():
        return {
            "ok": False,
            "detected": detected,
            "status": "error",
            "reason": "bundled_plugin_missing",
            "source_dir": str(src),
            "plugin_dir": str(plugin_dest),
            "config_path": str(config_path),
            "mcp_importable": mcp_checks,
            "hardware_tier": hw_tier,
            "dry_run": dry_run,
        }

    if not detected and not create_missing:
        return {
            "ok": False,
            "detected": False,
            "status": "skipped",
            "reason": "antigravity_not_detected",
            "source_dir": str(src),
            "plugin_dir": str(plugin_dest),
            "config_path": str(config_path),
            "mcp_importable": mcp_checks,
            "hardware_tier": hw_tier,
            "dry_run": dry_run,
        }

    cfg, cfg_err = _load_config_json(config_path)
    if cfg is None:
        return {
            "ok": False,
            "detected": True,
            "status": "error",
            "reason": cfg_err or "invalid_json_preserved",
            "source_dir": str(src),
            "plugin_dir": str(plugin_dest),
            "config_path": str(config_path),
            "mcp_importable": mcp_checks,
            "hardware_tier": hw_tier,
            "dry_run": dry_run,
        }

    plugins_section = cfg.get("plugins")
    if plugins_section is None:
        plugins_section = {}
    elif not isinstance(plugins_section, dict):
        return {
            "ok": False,
            "detected": True,
            "status": "error",
            "reason": "invalid_plugins_section",
            "source_dir": str(src),
            "plugin_dir": str(plugin_dest),
            "config_path": str(config_path),
            "mcp_importable": mcp_checks,
            "hardware_tier": hw_tier,
            "dry_run": dry_run,
        }

    existing_entry = plugins_section.get(PLUGIN_NAME)
    already_enabled = isinstance(existing_entry, dict) and existing_entry.get("enabled") is True
    preserved_plugins = sorted(k for k in plugins_section if k != PLUGIN_NAME)

    backup_path = ""
    copied_files: list[str] = []
    config_action = "verified" if already_enabled else ("created" if not config_path.is_file() else "updated")

    if not dry_run:
        copied_files = _copy_plugin_tree(src, plugin_dest)
        if not already_enabled or not config_path.is_file():
            new_cfg = dict(cfg)
            new_plugins = dict(plugins_section)
            if isinstance(existing_entry, dict):
                merged_entry = dict(existing_entry)
                merged_entry["enabled"] = True
                new_plugins[PLUGIN_NAME] = merged_entry
            else:
                new_plugins[PLUGIN_NAME] = {"enabled": True}
            new_cfg["plugins"] = new_plugins

            if config_path.is_file():
                ts = time.strftime("%Y%m%d%H%M%S", time.gmtime())
                bak = config_path.with_name(f"{config_path.name}.bak-{ts}")
                shutil.copy2(config_path, bak)
                backup_path = str(bak)
            _write_json_atomic(config_path, new_cfg)
    else:
        copied_files = sorted(
            str((Path(root).relative_to(src) / fname).as_posix())
            for root, dirs, files in os.walk(src)
            if not dirs.__setitem__(slice(None), sorted(d for d in dirs if d not in ("__pycache__", ".agents")))
            for fname in sorted(files)
            if fname != ".DS_Store" and not fname.endswith(".pyc")
        )

    return {
        "ok": bool(mcp_ok),
        "detected": True,
        "status": "dry_run" if dry_run else ("installed" if mcp_ok else "partial_error"),
        "source_dir": str(src),
        "plugin_dir": str(plugin_dest),
        "config_path": str(config_path),
        "config_action": config_action,
        "backup_path": backup_path,
        "copied_files_count": len(copied_files),
        "preserved_plugins": preserved_plugins,
        "mcp_importable": mcp_checks,
        "mcp_ok": mcp_ok,
        "hardware_tier": hw_tier,
        "dry_run": dry_run,
    }


def get_antigravity_connect_status(*, home_dir: Path | str | None = None) -> dict[str, Any]:
    """Read-only status check for the Antigravity WBC plugin."""
    gemini_dir, _config_dir, plugin_dest, config_path = _resolve_paths(home_dir)
    detected = _is_antigravity_detected(gemini_dir, home_dir=home_dir)
    plugin_installed = (plugin_dest / "plugin.json").is_file()
    bin_dir = plugin_dest / "bin"
    bins_executable = (
        all(
            (bin_dir / name).is_file() and os.access(bin_dir / name, os.X_OK)
            for name in ("wbc-local-agents-mcp", "wbc-receipt-mcp")
        )
        if bin_dir.is_dir()
        else False
    )
    cfg, cfg_err = _load_config_json(config_path)
    enabled = False
    if isinstance(cfg, dict):
        plugins = cfg.get("plugins")
        if isinstance(plugins, dict):
            entry = plugins.get(PLUGIN_NAME)
            enabled = isinstance(entry, dict) and entry.get("enabled") is True
    mcp_checks = check_mcp_modules_importable()
    return {
        "ok": bool(detected and plugin_installed and bins_executable and enabled and all(mcp_checks.values())),
        "detected": detected,
        "plugin_dir": str(plugin_dest),
        "plugin_installed": plugin_installed,
        "bins_executable": bins_executable,
        "config_path": str(config_path),
        "config_error": cfg_err,
        "enabled": enabled,
        "mcp_importable": mcp_checks,
        "hardware_tier": _detect_hardware_tier_note(),
    }


def rollback_antigravity_connect(
    *,
    home_dir: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Disable/restore `config.json` from latest backup and remove installed plugin dir."""
    gemini_dir, config_dir, plugin_dest, config_path = _resolve_paths(home_dir)
    detected = _is_antigravity_detected(gemini_dir, home_dir=home_dir)
    if not detected:
        return {
            "ok": False,
            "detected": False,
            "status": "skipped",
            "reason": "antigravity_not_detected",
            "plugin_dir": str(plugin_dest),
            "config_path": str(config_path),
            "dry_run": dry_run,
        }

    removed_plugin = False
    restored_backup = ""
    disabled_in_config = False
    backups = sorted(config_dir.glob("config.json.bak-*"), reverse=True) if config_dir.is_dir() else []

    if not dry_run:
        if plugin_dest.exists():
            shutil.rmtree(plugin_dest)
            removed_plugin = True
        if backups:
            shutil.copy2(backups[0], config_path)
            restored_backup = str(backups[0])
        elif config_path.is_file():
            cfg, _ = _load_config_json(config_path)
            if isinstance(cfg, dict) and isinstance(cfg.get("plugins"), dict) and PLUGIN_NAME in cfg["plugins"]:
                new_cfg = dict(cfg)
                new_plugins = dict(cfg["plugins"])
                entry = new_plugins.get(PLUGIN_NAME)
                if isinstance(entry, dict):
                    merged = dict(entry)
                    merged["enabled"] = False
                    new_plugins[PLUGIN_NAME] = merged
                else:
                    new_plugins.pop(PLUGIN_NAME, None)
                new_cfg["plugins"] = new_plugins
                _write_json_atomic(config_path, new_cfg)
                disabled_in_config = True
    else:
        removed_plugin = plugin_dest.exists()
        restored_backup = str(backups[0]) if backups else ""

    return {
        "ok": True,
        "detected": True,
        "status": "dry_run" if dry_run else "rolled_back",
        "plugin_dir": str(plugin_dest),
        "removed_plugin": removed_plugin,
        "config_path": str(config_path),
        "restored_backup": restored_backup,
        "disabled_in_config": disabled_in_config,
        "dry_run": dry_run,
    }


def _tier_summary(hw_tier: dict[str, Any]) -> str:
    if not hw_tier:
        return "auto (runtime detected)"
    tier = hw_tier.get("tier") or "auto"
    ram = hw_tier.get("total_ram_gb")
    if isinstance(ram, (int, float)) and ram > 0:
        return f"{tier} ({ram:.1f}GB RAM)"
    return str(tier)


def format_antigravity_connect_report(res: dict[str, Any]) -> str:
    lines = ["", "[Whole Body Compute: Antigravity Plugin Connect]"]
    lines.append(f"  - Status:         {res.get('status', 'unknown')}")
    lines.append(f"  - Plugin Dir:     {res.get('plugin_dir', '')}")
    lines.append(f"  - Config Path:    {res.get('config_path', '')} ({res.get('config_action', res.get('reason', 'n/a'))})")
    if res.get("backup_path"):
        lines.append(f"  - Config Backup:  {res['backup_path']}")
    if res.get("copied_files_count") is not None:
        lines.append(f"  - Files Bundled:  {res['copied_files_count']}")
    preserved = res.get("preserved_plugins") or []
    lines.append(f"  - Other Plugins:  {len(preserved)} preserved")
    mcp = res.get("mcp_importable") or {}
    for mod, ok in mcp.items():
        lines.append(f"  - MCP Check:      {mod} -> {'OK' if ok else 'MISSING'}")
    lines.append(f"  - Hardware Tier:  {_tier_summary(res.get('hardware_tier') or {})}")
    lines.append("")
    return "\n".join(lines)


def format_antigravity_status_report(st: dict[str, Any]) -> str:
    lines = ["", "[Whole Body Compute: Antigravity Plugin Status]"]
    lines.append(f"  - Detected:       {bool(st.get('detected'))}")
    lines.append(f"  - Installed:      {bool(st.get('plugin_installed'))} ({st.get('plugin_dir', '')})")
    lines.append(f"  - Bins Exec:      {bool(st.get('bins_executable'))}")
    lines.append(f"  - Enabled:        {bool(st.get('enabled'))} ({st.get('config_path', '')})")
    mcp = st.get("mcp_importable") or {}
    for mod, ok in mcp.items():
        lines.append(f"  - MCP Check:      {mod} -> {'OK' if ok else 'MISSING'}")
    lines.append(f"  - Hardware Tier:  {_tier_summary(st.get('hardware_tier') or {})}")
    lines.append("")
    return "\n".join(lines)


def format_antigravity_rollback_report(rb: dict[str, Any]) -> str:
    lines = ["", "[Whole Body Compute: Antigravity Plugin Rollback]"]
    lines.append(f"  - Status:         {rb.get('status', 'unknown')}")
    lines.append(f"  - Plugin Removed: {bool(rb.get('removed_plugin'))} ({rb.get('plugin_dir', '')})")
    if rb.get("restored_backup"):
        lines.append(f"  - Config Restored:{rb['restored_backup']}")
    elif rb.get("disabled_in_config"):
        lines.append(f"  - Config Updated: disabled {PLUGIN_NAME}")
    lines.append("")
    return "\n".join(lines)
