"""Post-update hook refresh, disk-version probing, and daemon restart helpers."""

from __future__ import annotations

import json
import logging
import os as _os
import re
import signal
import subprocess as _subprocess
import sys
import time as _time
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def read_installed_disk_version(
    *,
    body_cmd: list[str],
    is_safe_version: Callable[[Any], bool],
    timeout: float = 5.0,
    subprocess_mod: Any = _subprocess,
) -> str | None:
    """Probe the installed `whole-body-compute` version on disk via a fresh subprocess.

    Returns `None` if unavailable so callers can fall back to a bounded retry cap.
    """
    try:
        proc = subprocess_mod.run(
            [*body_cmd, "--version"],
            shell=False,
            stdin=subprocess_mod.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        match = re.search(
            r"([0-9]+(?:\.[0-9]+)+(?:[A-Za-z0-9._+-]{0,32})?)",
            proc.stdout or "",
        )
        if not match:
            return None
        ver = match.group(1).strip()
        return ver if is_safe_version(ver) else None
    except (OSError, subprocess_mod.SubprocessError) as exc:
        logger.debug("Installed disk version probe failed: %s", exc)
        return None


def refresh_global_hooks_after_update(
    *,
    body_cmd: list[str],
    record_hooks_version: Callable[[str], Any],
    timeout: float = 15.0,
    target_version: str,
    subprocess_mod: Any = _subprocess,
) -> bool:
    """Run `body begin --global-only --skip-audit --no-daemon` and refresh Antigravity plugin."""
    ok = False
    try:
        hook_proc = subprocess_mod.run(
            [*body_cmd, "begin", "--global-only", "--skip-audit", "--no-daemon"],
            shell=False,
            stdin=subprocess_mod.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        ok = hook_proc.returncode == 0
        if ok:
            record_hooks_version(target_version)
    except (OSError, subprocess_mod.SubprocessError) as exc:
        logger.debug("Auto-update hook refresh skipped: %s", exc)
    try:
        from whole_body_compute.integrations.antigravity_connect import (
            connect_antigravity,
        )

        connect_antigravity(create_missing=False)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Auto-update Antigravity plugin refresh skipped: %s", exc)
    return ok


def reinstall_pro_wheel_after_update(
    *,
    data_dir: Path,
    body_cmd: list[str],
    timeout: float = 60.0,
    subprocess_mod: Any = _subprocess,
) -> bool:
    """Reinstall `whole-body-compute-pro` after upgrading the core package."""
    license_path = data_dir / "license.json"
    if not license_path.is_file():
        return False
    try:
        doc = json.loads(license_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not str(doc.get("license_key") or "").strip():
            return False
    except (OSError, json.JSONDecodeError, ValueError):
        return False

    try:
        proc = subprocess_mod.run(
            [*body_cmd, "license", "--reinstall-wheel"],
            shell=False,
            stdin=subprocess_mod.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess_mod.SubprocessError) as exc:
        logger.debug("Auto-update Pro wheel reinstall skipped: %s", exc)
        return False


def restart_detached_hud_if_running(
    *,
    data_dir: Path,
    body_cmd: list[str],
    subprocess_mod: Any = _subprocess,
    os_mod: Any = _os,
    time_mod: Any = _time,
) -> bool:
    """Restart orphaned `body hud` processes when LaunchAgents aren't installed."""
    try:
        pgrep = subprocess_mod.run(
            ["pgrep", "-f", "body hud"],
            shell=False,
            stdin=subprocess_mod.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        pids: list[int] = []
        my_pid = os_mod.getpid()
        for raw in pgrep.stdout.splitlines():
            raw = raw.strip()
            if not raw.isdigit():
                continue
            pid = int(raw)
            if pid != my_pid and pid > 1:
                pids.append(pid)
        if not pids:
            return False

        for pid in pids:
            try:
                os_mod.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        time_mod.sleep(0.5)

        log_dir = data_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "hud_launch.log"
        with log_path.open("ab") as log_f:
            subprocess_mod.Popen(
                [*body_cmd, "hud", "--host", "127.0.0.1", "--port", "9383"],
                shell=False,
                stdin=subprocess_mod.DEVNULL,
                stdout=log_f,
                stderr=log_f,
                start_new_session=True,
                close_fds=True,
            )
        return True
    except (OSError, subprocess_mod.SubprocessError) as exc:
        logger.debug("Detached HUD restart skipped: %s", exc)
        return False


def restart_daemons_after_update(
    *,
    body_cmd: list[str],
    ignore_test_env: bool = False,
    is_env_var_truthy: Callable[[str], bool],
    test_env_vars: tuple[str, ...],
    restart_detached_hud: Callable[[], bool],
    subprocess_mod: Any = _subprocess,
) -> bool:
    """Spawn detached `body daemon install` on macOS if LaunchAgents exist, else restart HUD."""
    try:
        if sys.platform != "darwin":
            return False
        for env_var in ("WBC_SKIP_LAUNCHCTL", "CI", "GITHUB_ACTIONS"):
            if is_env_var_truthy(env_var):
                return False
        if not ignore_test_env:
            for env_var in test_env_vars:
                if is_env_var_truthy(env_var):
                    return False

        agents_dir = Path.home() / "Library" / "LaunchAgents"
        if not agents_dir.is_dir() or not any(agents_dir.glob("com.wholebodycompute.*.plist")):
            return restart_detached_hud()

        subprocess_mod.Popen(
            [*body_cmd, "daemon", "install"],
            stdin=subprocess_mod.DEVNULL,
            stdout=subprocess_mod.DEVNULL,
            stderr=subprocess_mod.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        return True
    except (OSError, subprocess_mod.SubprocessError) as exc:
        logger.debug("Auto-update daemon restart skipped: %s", exc)
        return False
