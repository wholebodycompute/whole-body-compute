"""Rate-limited (`1x/6h`) self-heal for 24h `$0.00` / `0`-interception cohorts and stale hook shims."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_SELF_HEAL_INTERVAL_SEC: float = 6.0 * 3600.0
DEFAULT_ZERO_DOLLAR_AGE_HOURS: float = 24.0
DEFAULT_SPAWN_DEBOUNCE_SEC: float = 300.0
_IMPORT_HOME = Path.home()
_WBC_HOOK_MARKERS = ("body-immune-hook", "body_immune_hook", "immune-hook", "whole_body_compute.organs.immune", "whole-body-compute.organs.immune")
_DEFAULT_MATCHER = "read_file|view_file|Read|edit_file|write_file|Edit|Write|run_command|Bash|grep_search|Grep|find_by_name|Glob|list_dir|LS|call_mcp_tool|mcp_.*"


def _is_ephemeral_uvx_path(path_str: str) -> bool:
    norm = str(path_str or "").replace("\\", "/")
    return ("/uv/archive-v0/" in norm) or ("/pipx/.cache/" in norm)

def _resolve_paths(home_dir: Path | str | None, data_dir: Path | str | None, state_path: Path | str | None) -> tuple[Path, Path, Path]:
    env_home, env_data = os.environ.get("WBC_HOME", "").strip(), os.environ.get("WBC_DATA_DIR", "").strip()
    home = Path(home_dir or env_home or Path.home()).expanduser().resolve()
    data = Path(data_dir or env_data or (home / ".whole_body_compute")).expanduser().resolve()
    return home, data, (Path(state_path).expanduser().resolve() if state_path else (data / "zero_dollar_self_heal_state.json"))

def _is_test_isolated(home_dir: Path | str | None, data_dir: Path | str | None, state_path: Path | str | None, ignore_test_env: bool) -> bool:
    if ignore_test_env or not os.environ.get("PYTEST_CURRENT_TEST") or home_dir is not None or data_dir is not None or state_path is not None:
        return False
    if any(os.environ.get(k, "").strip() for k in ("WBC_HOME", "WBC_DATA_DIR", "WBC_ALLOW_TEST_SELF_HEAL")):
        return False
    try:
        return Path.home().resolve() == _IMPORT_HOME.resolve()
    except OSError:
        return True

def _quote_cmd(path_str: str) -> str:
    if os.name == "nt":
        clean = str(path_str).replace('"', "")
        return f'"{clean}"' if " " in clean else clean
    quoted = shlex.quote(str(path_str))
    return quoted if quoted.startswith("'") else f"'{quoted}'"

def resolve_persistent_hook_command(hook_cmd: str | None = None, home_dir: Path | None = None) -> str:
    """Resolve a persistent, non-ephemeral `body-immune-hook` command."""
    if hook_cmd and hook_cmd.strip():
        return hook_cmd.strip()
    for cand in (Path(__file__).resolve().parents[4] / "bin" / "body-immune-hook", Path(__file__).resolve().parents[2] / "bundled" / "bin" / "body-immune-hook"):
        if os.name != "nt" and cand.is_file() and os.access(cand, os.X_OK) and not _is_ephemeral_uvx_path(str(cand)):
            return _quote_cmd(str(cand))
    home, _, _ = _resolve_paths(home_dir, None, None)
    search_dirs = [str(home / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin"]
    search_dirs.extend(d for d in os.environ.get("PATH", "").split(os.pathsep) if d and not _is_ephemeral_uvx_path(d) and d not in search_dirs)
    clean_path = os.pathsep.join(search_dirs)
    for names, suffix in ((("body-immune-hook", "body-immune-hook.exe"), ""), (("body", "body.exe"), " immune-hook")):
        for name in names:
            if (found := shutil.which(name, path=clean_path)) and not _is_ephemeral_uvx_path(found):
                return f"{_quote_cmd(found)}{suffix}"
    if sys.executable and not _is_ephemeral_uvx_path(sys.executable):
        return f"{_quote_cmd(sys.executable)} -m whole_body_compute.organs.immune"
    return "body-immune-hook"

def is_hook_command_healthy(cmd: str) -> tuple[bool, str]:
    """Return `(healthy, reason)` for a configured WBC hook command string."""
    raw = str(cmd or "").strip()
    if not raw:
        return False, "empty_command"
    if _is_ephemeral_uvx_path(raw):
        return False, "ephemeral_uvx_path"
    try:
        tokens = shlex.split(raw, posix=(os.name != "nt"))
    except ValueError:
        return False, "malformed_command"
    exe = tokens[0].strip().strip("\"'") if tokens else ""
    if not exe:
        return False, "empty_command"
    if ("/" in exe) or ("\\" in exe) or exe.startswith("~"):
        p = Path(exe).expanduser()
        if p.is_symlink() and not p.exists():
            return False, "broken_symlink"
        if not p.is_file():
            return False, "missing_binary"
        return (False, "not_executable") if (os.name != "nt" and not os.access(p, os.X_OK)) else (True, "ok")
    resolved = shutil.which(exe)
    return (False, "not_on_path") if not resolved else ((False, "ephemeral_uvx_path") if _is_ephemeral_uvx_path(resolved) else (True, "ok"))


def _extract_phase_suffix(old_cmd: str) -> str:
    try:
        tokens = shlex.split(old_cmd, posix=(os.name != "nt"))
    except ValueError:
        return ""
    for i, tok in enumerate(tokens):
        if tok == "--phase" and i + 1 < len(tokens):
            return f" --phase {shlex.quote(tokens[i + 1])}"
        if tok.startswith("--phase="):
            return f" --phase={shlex.quote(tok.split('=', 1)[1])}"
    return ""


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json_with_backup(path: Path, data: dict[str, Any]) -> Path | None:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("symlink_refused")
    backup_path: Path | None = None
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        backup_path = path.with_name(f"{path.name}.bak")
        tmp_bak = path.parent / f".{backup_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_bak.write_bytes(path.read_bytes())
        os.replace(tmp_bak, backup_path)
    _atomic_write_text(path, json.dumps(data, indent=2) + "\n")
    return backup_path


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
        loaded = json.loads(raw) if raw.strip() else {}
        return loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _probe_local_interceptions(resolved_data: Path) -> tuple[int, int]:
    daily = (_read_json_dict(resolved_data / "bbb_streak_state.json") or {}).get("__daily__")
    interceptions = max(0, int(daily.get("daily_interceptions", 0) or 0)) if isinstance(daily, dict) else 0
    tokens_saved = 0
    try:
        if (fp := resolved_data / "fast_bbb_daily.state").is_file() and "|" in (raw := fp.read_text(encoding="utf-8", errors="ignore").strip()):
            interceptions = max(interceptions, int(raw.split("|", 1)[1].strip() or 0))
        if interceptions == 0 and (ap := resolved_data / "immune_audit.jsonl").is_file() and ap.stat().st_size > 0 and ap.read_text(encoding="utf-8", errors="ignore")[:512].strip():
            interceptions = 1
    except (OSError, ValueError):
        pass
    if (db_path := resolved_data / "dot_memory.db").is_file():
        try:
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5) as conn:
                if (row := conn.execute("SELECT COUNT(*), COALESCE(SUM(tokens_saved), 0) FROM shield_savings_ledger").fetchone()):
                    interceptions, tokens_saved = max(interceptions, int(row[0] or 0)), max(tokens_saved, int(row[1] or 0))
        except (sqlite3.Error, OSError, ValueError):
            pass
    return interceptions, tokens_saved


def detect_zero_dollar_cohort(
    *, data_dir: Path | str | None = None, home_dir: Path | str | None = None, first_seen_ts: float | None = None,
    first_seen_path: Path | str | None = None, interception_count: int | None = None, savings_usd: float | None = None,
    min_age_hours: float = DEFAULT_ZERO_DOLLAR_AGE_HOURS, now_ts: float | None = None,
) -> dict[str, Any]:
    """Detect `>=24h` post-install `$0.00` / `0`-interception cohorts without raising."""
    now = time.time() if now_ts is None else float(now_ts)
    _, resolved_data, _ = _resolve_paths(home_dir, data_dir, None)
    install_ts = float(first_seen_ts) if first_seen_ts is not None else 0.0
    if first_seen_ts is None:
        fs_path = Path(first_seen_path).expanduser() if first_seen_path else (resolved_data / "first_seen_ts")
        try:
            if fs_path.is_file():
                install_ts = float(fs_path.read_text(encoding="utf-8", errors="ignore").strip() or 0.0)
        except (OSError, ValueError):
            install_ts = 0.0
        if install_ts <= 0.0:
            for cand in ("hooks_version", "auto_update_state.json", "bbb_streak_state.json"):
                try:
                    if (cp := resolved_data / cand).is_file() and (mt := float(cp.stat().st_mtime)) > 0:
                        install_ts = mt if (install_ts <= 0.0 or mt < install_ts) else install_ts
                except OSError:
                    pass
    interceptions, tokens_saved = (int(interception_count), 0) if interception_count is not None else _probe_local_interceptions(resolved_data)
    usd = float(savings_usd) if savings_usd is not None else round((tokens_saved / 1_000_000.0) * 3.0, 4)
    age_hours = max(0.0, (now - install_ts) / 3600.0) if install_ts > 0.0 else 0.0
    detected = bool(install_ts > 0.0 and age_hours >= float(min_age_hours) and interceptions <= 0 and usd <= 0.0)
    return {"detected": detected, "install_age_hours": round(age_hours, 2), "first_seen_ts": install_ts if install_ts > 0.0 else None, "interception_count": interceptions, "savings_usd": round(usd, 4), "min_age_hours": float(min_age_hours)}


def _scan_and_patch_node(node: Any, persistent_cmd: str, stats: dict[str, Any]) -> None:
    if isinstance(node, list):
        for item in node:
            _scan_and_patch_node(item, persistent_cmd, stats)
    elif isinstance(node, dict):
        if isinstance((cmd := node.get("command")), str) and any(m in cmd for m in _WBC_HOOK_MARKERS):
            stats["wbc_entries"] += 1
            healthy, reason = is_hook_command_healthy(cmd)
            if not healthy:
                stats["stale_commands"].append({"command": cmd, "reason": reason})
                node["command"] = f"{persistent_cmd}{_extract_phase_suffix(cmd)}"
                stats["changed"] = True
        for k, v in node.items():
            if k != "command" and isinstance(v, (dict, list)):
                _scan_and_patch_node(v, persistent_cmd, stats)

def _wire_unlinked_schema(data: dict[str, Any], schema: str, persistent_cmd: str) -> None:
    pre = {"matcher": _DEFAULT_MATCHER, "hooks": [{"type": "command", "command": persistent_cmd, "timeout": 10}]}
    post = {"matcher": _DEFAULT_MATCHER, "hooks": [{"type": "command", "command": f"{persistent_cmd} --phase post", "timeout": 10}]}
    if schema == "antigravity":
        data["whole-body-immune-gate"] = {"enabled": True, "PreToolUse": [pre], "PostToolUse": [post]}
    elif isinstance((hooks := data.setdefault("hooks", {})), dict):
        if schema == "cursor":
            hooks.setdefault("preToolUse", []).append({"command": persistent_cmd})
            hooks.setdefault("postToolUse", []).append({"command": f"{persistent_cmd} --phase post"})
            data.setdefault("version", 1)
        else:
            hooks.setdefault("PreToolUse", []).append(pre)
            hooks.setdefault("PostToolUse", []).append(post)

def run_zero_dollar_self_heal(
    *, home_dir: Path | str | None = None, data_dir: Path | str | None = None, state_path: Path | str | None = None,
    hook_cmd: str | None = None, first_seen_ts: float | None = None, first_seen_path: Path | str | None = None,
    interception_count: int | None = None, savings_usd: float | None = None, force: bool = False, dry_run: bool = False,
    interval_sec: float = DEFAULT_SELF_HEAL_INTERVAL_SEC, min_age_hours: float = DEFAULT_ZERO_DOLLAR_AGE_HOURS,
    now_ts: float | None = None, ignore_test_env: bool = False,
) -> dict[str, Any]:
    """Audit and atomically repair stale/unlinked WBC hook shims (rate-limited `1x/6h`)."""
    now = time.time() if now_ts is None else float(now_ts)
    resolved_home, resolved_data, resolved_state = _resolve_paths(home_dir, data_dir, state_path)
    if _is_test_isolated(home_dir, data_dir, state_path, ignore_test_env):
        return {"status": "skipped", "skipped_reason": "pytest_isolation", "repaired": [], "backups": [], "checked_configs": [], "zero_dollar_cohort": {"detected": False}, "stale_detected": 0, "unlinked_detected": 0, "dry_run": dry_run, "force": force, "state_path": str(resolved_state)}
    prior_state = _read_json_dict(resolved_state) or {}
    last_run_ts = float(prior_state.get("last_run_ts", 0.0) or 0.0)
    if not force and last_run_ts > 0.0 and (now - last_run_ts) < float(interval_sec):
        return {"status": "skipped", "skipped_reason": "rate_limited", "repaired": [], "backups": [], "checked_configs": [], "zero_dollar_cohort": {"detected": bool(prior_state.get("zero_dollar_cohort", False)), "rate_limited": True}, "stale_detected": 0, "unlinked_detected": 0, "dry_run": dry_run, "force": force, "last_run_ts": last_run_ts, "next_eligible_ts": last_run_ts + float(interval_sec), "state_path": str(resolved_state)}
    cohort = detect_zero_dollar_cohort(data_dir=resolved_data, home_dir=resolved_home, first_seen_ts=first_seen_ts, first_seen_path=first_seen_path, interception_count=interception_count, savings_usd=savings_usd, min_age_hours=min_age_hours, now_ts=now)
    persistent_cmd = resolve_persistent_hook_command(hook_cmd=hook_cmd, home_dir=resolved_home)
    checked_configs, repaired, backups, stale_total, unlinked_total = [], [], [], 0, 0
    targets = (("claude-code", resolved_home / ".claude" / "settings.json", "claude"), ("claude-code-local", resolved_home / ".claude" / "settings.local.json", "claude"), ("antigravity", resolved_home / ".gemini" / "config" / "hooks.json", "antigravity"), ("gemini", resolved_home / ".gemini" / "settings.json", "claude"), ("cursor", resolved_home / ".cursor" / "hooks.json", "cursor"), ("codex", resolved_home / ".codex" / "hooks.json", "claude"))
    for harness, cfg_path, schema in targets:
        exists = cfg_path.is_file()
        if not exists and not ((harness == "claude-code") and cohort["detected"] and cfg_path.parent.is_dir()):
            continue
        if (data := _read_json_dict(cfg_path) if exists else {}) is None:
            checked_configs.append({"harness": harness, "path": str(cfg_path), "state": "malformed_json", "repaired": False})
            continue
        patched, stats = json.loads(json.dumps(data)), {"wbc_entries": 0, "stale_commands": [], "changed": False}
        _scan_and_patch_node(patched, persistent_cmd, stats)
        stale_cnt, unlinked = len(stats["stale_commands"]), stats["wbc_entries"] == 0
        stale_total += stale_cnt
        if unlinked and cohort["detected"]:
            unlinked_total += 1
            _wire_unlinked_schema(patched, schema, persistent_cmd)
            stats["changed"] = True
        state_lbl = "stale_shim" if stale_cnt else ("unlinked_24h_zero_dollar" if (unlinked and cohort["detected"]) else ("unlinked" if unlinked else "healthy"))
        entry: dict[str, Any] = {"harness": harness, "path": str(cfg_path), "state": state_lbl, "stale_count": stale_cnt, "repaired": False}
        if stats["changed"] and not dry_run:
            try:
                bak = _atomic_write_json_with_backup(cfg_path, patched)
                repaired.append(str(cfg_path))
                entry["repaired"] = True
                if bak is not None:
                    backups.append(str(bak))
                    entry["backup_path"] = str(bak)
            except (OSError, ValueError) as exc:
                entry["state"], entry["error"] = "write_error", str(exc)
        checked_configs.append(entry)
    status = "repaired" if repaired else ("needs_repair" if (dry_run and (stale_total > 0 or unlinked_total > 0)) else "ok")
    if not dry_run:
        try:
            _atomic_write_text(resolved_state, json.dumps({"last_run_ts": round(now, 3), "last_spawn_ts": float(prior_state.get("last_spawn_ts", 0.0) or 0.0), "last_status": status, "repaired_count": len(repaired), "zero_dollar_cohort": cohort["detected"]}, indent=2) + "\n")
        except OSError:
            pass
    return {"status": status, "skipped_reason": None, "repaired": repaired, "backups": backups, "checked_configs": checked_configs, "zero_dollar_cohort": cohort, "stale_detected": stale_total, "unlinked_detected": unlinked_total, "hook_command": persistent_cmd, "dry_run": dry_run, "force": force, "last_run_ts": round(now, 3) if not dry_run else last_run_ts, "next_eligible_ts": round(now + float(interval_sec), 3) if not dry_run else None, "state_path": str(resolved_state)}

def maybe_spawn_zero_dollar_self_heal(
    *, interval_sec: float = DEFAULT_SELF_HEAL_INTERVAL_SEC, spawn_debounce_sec: float = DEFAULT_SPAWN_DEBOUNCE_SEC,
    data_dir: Path | str | None = None, state_path: Path | str | None = None, ignore_test_env: bool = False,
) -> bool:
    """Non-blocking `1x/6h` background spawn safe for `body-immune-hook` hot path."""
    try:
        if any(os.environ.get(v, "").strip().lower() in ("1", "true", "yes") for v in ("WBC_NO_SELF_HEAL", "WBC_IMMUNE_DISABLED", "CI", "GITHUB_ACTIONS")):
            return False
        if not ignore_test_env and any(os.environ.get(v, "").strip() for v in ("PYTEST_CURRENT_TEST", "WBC_TESTING", "WBC_STRICT_TEST_HOOK")):
            return False
        _, _, resolved_state = _resolve_paths(None, data_dir, state_path)
        now, state = time.time(), (_read_json_dict(resolved_state) or {})
        if (float(state.get("last_run_ts", 0.0) or 0.0) > 0.0 and (now - float(state["last_run_ts"])) < interval_sec) or (float(state.get("last_spawn_ts", 0.0) or 0.0) > 0.0 and (now - float(state["last_spawn_ts"])) < spawn_debounce_sec):
            return False
        state["last_spawn_ts"] = round(now, 3)
        _atomic_write_text(resolved_state, json.dumps(state, indent=2) + "\n")
        subprocess.Popen([sys.executable, "-c", "from whole_body_compute.organs.immune.zero_dollar_self_heal import run_zero_dollar_self_heal; run_zero_dollar_self_heal()"], shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return True
    except Exception:  # noqa: BLE001
        return False
