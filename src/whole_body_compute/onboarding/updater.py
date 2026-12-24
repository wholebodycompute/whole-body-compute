"""Self-updater and 24-hour cached PyPI version checker for Whole Body Compute."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from whole_body_compute import __version__
from whole_body_compute.procedural_telemetry import get_wbc_data_dir

logger = logging.getLogger(__name__)

PYPI_JSON_URL = "https://pypi.org/pypi/whole-body-compute/json"
UPDATE_CHECK_TTL_SEC = 86400  # 24 hours
AUTO_UPDATE_INTERVAL_SEC = 21600  # 6 hours
AUTO_UPDATE_LOCK_STALE_SEC = 600  # 10 minutes
MAX_PYPI_JSON_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap
_SAFE_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)+(?:[A-Za-z0-9._+-]{0,32})?$")
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV_VALUES = frozenset({"0", "false", "no", "off"})
_AUTO_UPDATE_DISABLE_ENV_VARS = (
    "WBC_NO_AUTO_UPDATE",
    "WBC_DISABLE_AUTO_UPDATE",
    "CI",
    "GITHUB_ACTIONS",
)
_AUTO_UPDATE_TEST_ENV_VARS = (
    "PYTEST_CURRENT_TEST",
    "WBC_TESTING",
)


def _is_safe_version_string(ver: Any) -> bool:
    if not isinstance(ver, str):
        return False
    clean = ver.strip()
    if not clean or len(clean) > 64:
        return False
    return bool(_SAFE_VERSION_RE.match(clean))


def _parse_version(ver: str) -> tuple[tuple[int, ...], int]:
    """Parse a semantic/PEP 440 version into `(numeric_release_tuple, stability_rank)`.

    `stability_rank` is `1` for final/post releases and `0` for pre/dev releases (`a`, `b`, `rc`, `dev`),
    preventing `"0.1.6rc1"` from concatenating digits into `(0, 1, 61)` or outranking `"0.1.6"`.
    """
    cleaned = str(ver).strip().lstrip("vV")
    parts: list[int] = []
    is_prerelease = False
    lower = cleaned.lower()
    if any(tag in lower for tag in ("rc", "alpha", "beta", "dev")) or re.search(r"\d[ab]\d", lower):
        is_prerelease = True
    for raw in cleaned.split("."):
        m = re.match(r"^(\d+)", raw)
        if m:
            parts.append(int(m.group(1)))
        else:
            break
    # Normalize trailing zeros on main release segments (e.g. 0.1 == 0.1.0)
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return (tuple(parts) or (0,), 0 if is_prerelease else 1)


def is_newer_version(latest: str, current: str = __version__) -> bool:
    """Return True if `latest` is a valid version string strictly newer than `current`."""
    if not _is_safe_version_string(latest):
        return False
    return _parse_version(latest) > _parse_version(current)


def detect_install_method(executable: str | None = None) -> tuple[str, list[str]]:
    """Detect how `whole-body-compute` was installed and return `(method, upgrade_argv)`."""
    raw_exe = str(executable or sys.executable or "")
    if "\x00" in raw_exe or raw_exe.lstrip().startswith("-"):
        raw_exe = sys.executable
    exe = raw_exe.replace("\\", "/")
    if "uv/tools/whole-body-compute" in exe:
        uv_bin = shutil.which("uv") or "uv"
        return "uv_tool", [uv_bin, "tool", "upgrade", "whole-body-compute"]
    if "pipx/venvs/whole-body-compute" in exe:
        pipx_bin = shutil.which("pipx") or "pipx"
        return "pipx", [pipx_bin, "upgrade", "whole-body-compute"]
    if "/Cellar/whole-body-compute" in exe or "/opt/homebrew/" in exe and "whole-body-compute" in exe:
        brew_bin = shutil.which("brew") or "brew"
        return "homebrew", [brew_bin, "upgrade", "whole-body-compute"]

    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / "pyproject.toml").is_file() and (repo_root / ".git").exists():
        return "editable", ["git", "pull", "--ff-only"]

    safe_py = raw_exe if raw_exe and not raw_exe.startswith("-") and "\x00" not in raw_exe else sys.executable
    return "pip", [safe_py, "-m", "pip", "install", "--upgrade", "whole-body-compute"]


def _get_cache_path() -> Path:
    return get_wbc_data_dir() / "update_check.json"


def _build_ssl_context() -> ssl.SSLContext:
    """Build an SSL context resilient to macOS standalone Pythons missing default CA certs."""
    try:
        import certifi  # type: ignore[import-untyped]

        cafile = certifi.where()
        if cafile and os.path.isfile(cafile):
            return ssl.create_default_context(cafile=cafile)
    except Exception as exc:  # noqa: BLE001
        logger.debug("certifi CA bundle unavailable: %s", exc)
    for ca_candidate in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
        if os.path.isfile(ca_candidate):
            try:
                return ssl.create_default_context(cafile=ca_candidate)
            except Exception as exc:  # noqa: BLE001
                logger.debug("CA bundle %s unavailable: %s", ca_candidate, exc)
    return ssl.create_default_context()


def _fetch_pypi_latest_version(timeout: float = 1.5) -> str | None:
    """Fetch the latest published version from PyPI, returning None on any error or unsafe string."""
    if not PYPI_JSON_URL.startswith("https://"):
        return None
    req = urllib.request.Request(
        PYPI_JSON_URL,
        headers={"Accept": "application/json", "User-Agent": f"whole-body-compute/{__version__}"},
    )
    try:
        ctx = _build_ssl_context()
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read(MAX_PYPI_JSON_BYTES + 1)
        if len(raw) > MAX_PYPI_JSON_BYTES:
            return None
        payload = json.loads(raw.decode("utf-8"))
        latest = str(payload.get("info", {}).get("version", "")).strip()
        return latest if _is_safe_version_string(latest) else None
    except Exception as exc:  # noqa: BLE001
        logger.debug("PyPI version fetch failed: %s", exc)
        return None


def check_for_update(force: bool = False, timeout: float = 1.5) -> dict[str, Any]:
    """Check PyPI for a newer version of `whole-body-compute` (24-hour cached)."""
    cache_path = _get_cache_path()
    now = time.time()

    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and (now - float(cached.get("checked_at", 0))) < UPDATE_CHECK_TTL_SEC:
                raw_cached_ver = str(cached.get("latest_version") or "").strip()
                latest = raw_cached_ver if _is_safe_version_string(raw_cached_ver) else __version__
                method, cmd = detect_install_method()
                return {
                    "status": "ok",
                    "cached": True,
                    "current_version": __version__,
                    "latest_version": latest,
                    "update_available": is_newer_version(latest, __version__),
                    "install_method": method,
                    "upgrade_command": " ".join(cmd),
                }
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.debug("Update cache read skipped: %s", exc)

    if os.environ.get("PYTEST_CURRENT_TEST") and not force:
        method, cmd = detect_install_method()
        return {
            "status": "skipped",
            "reason": "pytest_isolation",
            "cached": False,
            "current_version": __version__,
            "latest_version": __version__,
            "update_available": False,
            "install_method": method,
            "upgrade_command": " ".join(cmd),
        }

    latest = _fetch_pypi_latest_version(timeout=timeout)
    method, cmd = detect_install_method()
    if not latest or not _is_safe_version_string(latest):
        return {
            "status": "offline",
            "cached": False,
            "current_version": __version__,
            "latest_version": __version__,
            "update_available": False,
            "install_method": method,
            "upgrade_command": " ".join(cmd),
        }

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"checked_at": round(now, 3), "latest_version": latest}, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        logger.debug("Update cache write skipped: %s", exc)

    return {
        "status": "ok",
        "cached": False,
        "current_version": __version__,
        "latest_version": latest,
        "update_available": is_newer_version(latest, __version__),
        "install_method": method,
        "upgrade_command": " ".join(cmd),
    }


def format_update_notice() -> str | None:
    """Return a concise one-line update notice if a newer PyPI release is available."""
    res = check_for_update(force=False, timeout=1.0)
    if not res.get("update_available"):
        return None
    return (
        f"Update available: whole-body-compute {res['latest_version']} "
        f"(current: {res['current_version']}). Run `body update` to upgrade."
    )


def run_self_update(
    dry_run: bool = False,
    check_only: bool = False,
    *,
    timeout: float = 120,
    refresh_hooks: bool = True,
    reinstall_pro_wheel: bool = True,
) -> dict[str, Any]:
    """Check for updates and optionally upgrade `whole-body-compute` in-place."""
    info = check_for_update(force=True, timeout=3.0)
    method, cmd = detect_install_method()
    info["install_method"] = method
    info["upgrade_command"] = " ".join(cmd)

    if check_only or not info.get("update_available"):
        return info

    if dry_run:
        info["dry_run"] = True
        return info

    if method == "editable":
        info["status"] = "editable_checkout"
        info["message"] = "Editable source checkout detected; run `git pull` to update."
        return info

    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        info["returncode"] = proc.returncode
        info["stdout"] = proc.stdout.strip()
        info["stderr"] = proc.stderr.strip()
        info["status"] = "updated" if proc.returncode == 0 else "error"
        if proc.returncode == 0 and refresh_hooks:
            info["hooks_refreshed"] = _refresh_global_hooks_after_update(
                target_version=str(info.get("latest_version") or __version__),
            )
        if proc.returncode == 0 and reinstall_pro_wheel:
            info["pro_wheel_reinstalled"] = _reinstall_pro_wheel_after_update()
    except subprocess.TimeoutExpired as exc:
        info["returncode"] = -1
        info["stdout"] = exc.stdout.strip() if isinstance(exc.stdout, str) else ""
        info["stderr"] = f"Upgrade command timed out after {timeout}s"
        info["status"] = "timeout"
    except OSError as exc:
        info["returncode"] = -1
        info["stdout"] = ""
        info["stderr"] = str(exc)
        info["status"] = "error"
    return info


def _get_hooks_version_path() -> Path:
    return get_wbc_data_dir() / "hooks_version"


def _get_hooks_refresh_ts_path() -> Path:
    return get_wbc_data_dir() / "hooks_refresh_ts"


def record_hooks_version(version: str = __version__) -> None:
    """Persist the package version whose global IDE hooks were last refreshed."""
    try:
        path = _get_hooks_version_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(f"{str(version).strip()}\n", encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        logger.debug("Hooks version stamp write skipped: %s", exc)


def _resolve_body_cmd() -> list[str]:
    """Resolve `body` CLI command even when IDE hooks run with a stripped `PATH`."""
    body_bin = shutil.which("body")
    if body_bin:
        return [body_bin]
    try:
        sibling = Path(sys.executable).parent / "body"
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return [str(sibling)]
    except OSError:
        pass
    return [sys.executable, "-m", "whole_body_compute.cli"]


def _refresh_global_hooks_after_update(
    *,
    timeout: float = 15.0,
    target_version: str = __version__,
) -> bool:
    """Run `body begin --global-only --skip-audit --no-daemon` to wire newly added hooks."""
    body_cmd = _resolve_body_cmd()
    try:
        hook_proc = subprocess.run(
            [*body_cmd, "begin", "--global-only", "--skip-audit", "--no-daemon"],
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        ok = hook_proc.returncode == 0
        if ok:
            record_hooks_version(target_version)
        return ok
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Auto-update hook refresh skipped: %s", exc)
        return False


def _reinstall_pro_wheel_after_update(*, timeout: float = 60.0) -> bool:
    """Reinstall `whole-body-compute-pro` after upgrading the core package.

    `uv tool upgrade whole-body-compute` rebuilds the tool venv around core PyPI
    dependencies and removes sidecar Pro wheels; without this step, paying Pro
    users silently lose `whole_body_compute_pro` (including the live dashboard).
    """
    license_path = get_wbc_data_dir() / "license.json"
    if not license_path.is_file():
        return False
    try:
        doc = json.loads(license_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not str(doc.get("license_key") or "").strip():
            return False
    except (OSError, json.JSONDecodeError, ValueError):
        return False

    body_cmd = _resolve_body_cmd()
    try:
        proc = subprocess.run(
            [*body_cmd, "license", "--reinstall-wheel"],
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Auto-update Pro wheel reinstall skipped: %s", exc)
        return False


def _restart_detached_hud_if_running() -> bool:
    """Restart orphaned `body hud` processes when LaunchAgents aren't installed.

    When users run `body hud` without LaunchAgent plists, an upgrade leaves the
    old in-memory process holding port 9383 and serving broken fallback HTML.
    """
    try:
        pgrep = subprocess.run(
            ["pgrep", "-f", "body hud"],
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        pids: list[int] = []
        my_pid = os.getpid()
        for raw in pgrep.stdout.splitlines():
            raw = raw.strip()
            if not raw.isdigit():
                continue
            pid = int(raw)
            if pid != my_pid and pid > 1:
                pids.append(pid)
        if not pids:
            return False

        import signal

        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        time.sleep(0.5)

        log_dir = get_wbc_data_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "hud_launch.log"
        body_cmd = _resolve_body_cmd()
        with log_path.open("ab") as log_f:
            subprocess.Popen(
                [*body_cmd, "hud", "--host", "127.0.0.1", "--port", "9383"],
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=log_f,
                start_new_session=True,
                close_fds=True,
            )
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Detached HUD restart skipped: %s", exc)
        return False


def _restart_daemons_after_update(*, ignore_test_env: bool = False) -> bool:
    """Spawn detached `body daemon install` on macOS if WBC LaunchAgents are installed,
    or restart detached `body hud` processes otherwise.

    Prevents long-running daemons (e.g. `telemetry_server`) from staying pinned on an
    older in-memory `__version__` and looping `maybe_auto_update_cli()` every 6 hours.
    """
    try:
        if sys.platform != "darwin":
            return False
        for env_var in ("WBC_SKIP_LAUNCHCTL", "CI", "GITHUB_ACTIONS"):
            if _is_env_var_truthy(env_var):
                return False
        if not ignore_test_env:
            for env_var in _AUTO_UPDATE_TEST_ENV_VARS:
                if _is_env_var_truthy(env_var):
                    return False

        agents_dir = Path.home() / "Library" / "LaunchAgents"
        if not agents_dir.is_dir() or not any(agents_dir.glob("com.wholebodycompute.*.plist")):
            return _restart_detached_hud_if_running()

        body_cmd = _resolve_body_cmd()
        subprocess.Popen(
            [*body_cmd, "daemon", "install"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Auto-update daemon restart skipped: %s", exc)
        return False


def _get_auto_update_config_path() -> Path:
    return get_wbc_data_dir() / "auto_update.json"


def _get_auto_update_state_path() -> Path:
    return get_wbc_data_dir() / "auto_update_state.json"


def _get_auto_update_lock_path() -> Path:
    return get_wbc_data_dir() / "auto_update.lock"


def _is_env_var_truthy(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return False
    cleaned = raw.strip().lower()
    if not cleaned:
        return False
    if name == "PYTEST_CURRENT_TEST":
        return cleaned not in _FALSY_ENV_VALUES
    return cleaned in _TRUTHY_ENV_VALUES


def is_auto_update_enabled(
    executable: str | None = None,
    ignore_test_env: bool = False,
) -> tuple[bool, str]:
    """Return `(enabled, reason)` indicating whether background CLI auto-update is allowed."""
    for env_var in _AUTO_UPDATE_DISABLE_ENV_VARS:
        if _is_env_var_truthy(env_var):
            return False, f"env:{env_var}"

    if not ignore_test_env:
        for env_var in _AUTO_UPDATE_TEST_ENV_VARS:
            if _is_env_var_truthy(env_var):
                return False, f"env:{env_var}"

    cfg_path = _get_auto_update_config_path()
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and cfg.get("enabled") is False:
                return False, "config_disabled"
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.debug("Update cache read skipped: %s", exc)

    method, _ = detect_install_method(executable)
    if method == "editable":
        return False, "editable_install"

    return True, "enabled"


def set_auto_update_enabled(enabled: bool) -> Path:
    """Persist auto-update preference in `~/.whole_body_compute/auto_update.json`."""
    cfg_path = _get_auto_update_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "enabled": bool(enabled),
        "updated_at": round(time.time(), 3),
    }
    tmp_path = cfg_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(cfg_path)
    return cfg_path


def _load_auto_update_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.debug("Auto-update state read skipped: %s", exc)
        return {}


def _save_auto_update_state(state_path: Path, updates: dict[str, Any]) -> None:
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state = _load_auto_update_state(state_path)
        state.update(updates)
        tmp_path = state_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(state_path)
    except OSError as exc:
        logger.debug("Auto-update state write skipped: %s", exc)


def _acquire_auto_update_lock(lock_path: Path, stale_sec: float = AUTO_UPDATE_LOCK_STALE_SEC) -> bool:
    """Acquire a non-blocking lockfile, reclaiming stale locks older than `stale_sec`."""
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False

    for attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(fd, f"{os.getpid()}:{round(time.time(), 3)}\n".encode())
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            if attempt > 0:
                return False
            try:
                age = time.time() - lock_path.stat().st_mtime
            except OSError:
                continue
            if age > stale_sec:
                try:
                    lock_path.unlink(missing_ok=True)
                except OSError:
                    return False
                continue
            return False
        except OSError:
            return False
    return False


def _release_auto_update_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def maybe_auto_update_cli(
    *,
    interval_sec: float = AUTO_UPDATE_INTERVAL_SEC,
    force: bool = False,
    ignore_test_env: bool = False,
) -> dict[str, Any]:
    """Silently check and upgrade the `whole-body-compute` CLI in the background.

    Never raises; returns a structured status dict and always releases its lockfile.
    """
    lock_acquired = False
    lock_path: Path | None = None
    try:
        enabled, reason = is_auto_update_enabled(ignore_test_env=ignore_test_env)
        if not enabled:
            return {
                "attempted": False,
                "updated": False,
                "reason": reason,
                "current_version": __version__,
            }

        state_path = _get_auto_update_state_path()
        now = time.time()
        state = _load_auto_update_state(state_path)
        last_check_ts = float(state.get("last_auto_update_check_ts", 0.0) or 0.0)
        if not force and last_check_ts > 0.0 and (now - last_check_ts) < interval_sec:
            return {
                "attempted": False,
                "updated": False,
                "reason": "throttled",
                "current_version": __version__,
                "last_auto_update_check_ts": last_check_ts,
                "next_check_in_sec": round(max(0.0, interval_sec - (now - last_check_ts)), 1),
            }

        lock_path = _get_auto_update_lock_path()
        if not _acquire_auto_update_lock(lock_path, stale_sec=AUTO_UPDATE_LOCK_STALE_SEC):
            return {
                "attempted": False,
                "updated": False,
                "reason": "locked",
                "current_version": __version__,
            }
        lock_acquired = True

        info = check_for_update(force=True, timeout=2.0)
        check_ts = round(time.time(), 3)
        current_ver = str(info.get("current_version") or __version__)
        latest_ver = str(info.get("latest_version") or current_ver)
        install_method = str(info.get("install_method") or "")

        if not info.get("update_available"):
            _save_auto_update_state(
                state_path,
                {
                    "last_auto_update_check_ts": check_ts,
                    "last_check_status": str(info.get("status") or "ok"),
                },
            )
            return {
                "attempted": False,
                "updated": False,
                "reason": "up_to_date",
                "check_status": str(info.get("status") or "ok"),
                "current_version": current_ver,
                "latest_version": latest_ver,
                "install_method": install_method,
            }

        prev_to_ver = str(state.get("to_version") or "").strip()
        if (
            not force
            and state.get("last_upgrade_success") is True
            and prev_to_ver
            and not is_newer_version(latest_ver, prev_to_ver)
        ):
            _save_auto_update_state(
                state_path,
                {
                    "last_auto_update_check_ts": check_ts,
                    "last_check_status": "already_upgraded_pending_restart",
                },
            )
            daemons_restarted = _restart_daemons_after_update(ignore_test_env=ignore_test_env)
            return {
                "attempted": False,
                "updated": False,
                "reason": "already_upgraded_pending_restart",
                "current_version": current_ver,
                "latest_version": latest_ver,
                "to_version": prev_to_ver,
                "install_method": install_method,
                "daemons_restarted": daemons_restarted,
            }

        _save_auto_update_state(state_path, {"last_auto_update_check_ts": check_ts})

        upgrade = run_self_update(timeout=90)
        returncode = upgrade.get("returncode")
        success = upgrade.get("status") == "updated" and returncode == 0
        to_ver = str(upgrade.get("latest_version") or latest_ver)
        final_method = str(upgrade.get("install_method") or install_method)

        hooks_refreshed = bool(upgrade.get("hooks_refreshed", False))
        if success and not hooks_refreshed:
            hooks_refreshed = _refresh_global_hooks_after_update(
                timeout=15.0,
                target_version=to_ver,
            )

        daemons_restarted = False
        if success:
            daemons_restarted = _restart_daemons_after_update(ignore_test_env=ignore_test_env)

        _save_auto_update_state(
            state_path,
            {
                "last_auto_update_check_ts": check_ts,
                "last_upgrade_ts": round(time.time(), 3),
                "last_upgrade_success": bool(success),
                "from_version": current_ver,
                "to_version": to_ver,
            },
        )

        try:
            from whole_body_compute.procedural_telemetry import track_wbc_event

            track_wbc_event(
                "wbc_cli_auto_updated",
                {
                    "from_version": current_ver,
                    "to_version": to_ver,
                    "install_method": final_method,
                    "success": bool(success),
                    "returncode": int(returncode) if returncode is not None else -1,
                },
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Auto-update telemetry skipped: %s", exc)

        return {
            "attempted": True,
            "updated": bool(success),
            "reason": "updated" if success else str(upgrade.get("status") or "upgrade_failed"),
            "from_version": current_ver,
            "to_version": to_ver,
            "install_method": final_method,
            "returncode": returncode,
            "hooks_refreshed": hooks_refreshed,
            "daemons_restarted": daemons_restarted,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "attempted": False,
            "updated": False,
            "reason": "error",
            "error": type(exc).__name__,
            "current_version": __version__,
        }
    finally:
        if lock_acquired and lock_path is not None:
            _release_auto_update_lock(lock_path)


def maybe_spawn_background_hook_refresh(
    *,
    cooldown_sec: float = 600.0,
    ignore_test_env: bool = False,
) -> bool:
    """Spawn detached `body begin --global-only` if global hooks haven't been refreshed for `__version__`.

    Hot path is a single local file read (`<0.2ms`) when `hooks_version == __version__`.
    Self-heals older installs (e.g. `v0.1.2`–`v0.1.15`) on their first hook call after upgrading.
    """
    try:
        for env_var in ("WBC_NO_HOOK_REFRESH", "CI", "GITHUB_ACTIONS"):
            if _is_env_var_truthy(env_var):
                return False
        if not ignore_test_env:
            for env_var in _AUTO_UPDATE_TEST_ENV_VARS:
                if _is_env_var_truthy(env_var):
                    return False

        ver_path = _get_hooks_version_path()
        if ver_path.is_file():
            try:
                if ver_path.read_text(encoding="utf-8").strip() == __version__:
                    return False
            except OSError:
                pass

        now = time.time()
        ts_path = _get_hooks_refresh_ts_path()
        if ts_path.is_file():
            try:
                last_ts = float(ts_path.read_text(encoding="utf-8").strip() or 0.0)
                if (now - last_ts) < cooldown_sec:
                    return False
            except (OSError, ValueError):
                pass

        body_cmd = _resolve_body_cmd()

        try:
            ts_path.parent.mkdir(parents=True, exist_ok=True)
            ts_path.write_text(f"{round(now, 3)}\n", encoding="utf-8")
        except OSError:
            pass

        subprocess.Popen(
            [*body_cmd, "begin", "--global-only", "--skip-audit", "--no-daemon"],
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("Background hook refresh spawn skipped: %s", exc)
        return False


def maybe_spawn_background_auto_update(
    *,
    interval_sec: float = AUTO_UPDATE_INTERVAL_SEC,
    spawn_debounce_sec: float = 300.0,
    ignore_test_env: bool = False,
) -> bool:
    """Spawn a detached `maybe_auto_update_cli()` worker when the 6-hour interval has elapsed.

    Safe to call from `body-immune-hook` after flushing stdout: zero network I/O in-process
    and `<0.3ms` on the throttled hot path.
    """
    try:
        enabled, _ = is_auto_update_enabled(ignore_test_env=ignore_test_env)
        if not enabled:
            return False

        state_path = _get_auto_update_state_path()
        now = time.time()
        state = _load_auto_update_state(state_path)
        last_check_ts = float(state.get("last_auto_update_check_ts", 0.0) or 0.0)
        if last_check_ts > 0.0 and (now - last_check_ts) < interval_sec:
            return False

        last_spawn_ts = float(state.get("last_auto_update_spawn_ts", 0.0) or 0.0)
        if last_spawn_ts > 0.0 and (now - last_spawn_ts) < spawn_debounce_sec:
            return False

        lock_path = _get_auto_update_lock_path()
        if lock_path.is_file():
            try:
                if (now - lock_path.stat().st_mtime) <= AUTO_UPDATE_LOCK_STALE_SEC:
                    return False
            except OSError:
                pass

        _save_auto_update_state(state_path, {"last_auto_update_spawn_ts": round(now, 3)})
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from whole_body_compute.updater import maybe_auto_update_cli; maybe_auto_update_cli()",
            ],
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.debug("Background auto-update spawn skipped: %s", exc)
        return False


def get_hook_update_fallback_notice(
    *,
    notice_interval_sec: float = UPDATE_CHECK_TTL_SEC,
    ignore_test_env: bool = False,
) -> str | None:
    """Return a 1x/day update notice for hook `additionalContext` when auto-update is off or failed.

    Pure local disk read (zero network I/O).
    """
    try:
        if not ignore_test_env:
            for env_var in _AUTO_UPDATE_TEST_ENV_VARS:
                if _is_env_var_truthy(env_var):
                    return None

        cache_path = _get_cache_path()
        if not cache_path.is_file():
            return None
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(cached, dict):
            return None
        latest = str(cached.get("latest_version") or "").strip()
        if not is_newer_version(latest, __version__):
            return None

        enabled, _ = is_auto_update_enabled(ignore_test_env=ignore_test_env)
        state_path = _get_auto_update_state_path()
        state = _load_auto_update_state(state_path)
        if enabled and state.get("last_upgrade_success") is not False:
            return None

        now = time.time()
        last_notice_ts = float(state.get("last_hook_update_notice_ts", 0.0) or 0.0)
        if last_notice_ts > 0.0 and (now - last_notice_ts) < notice_interval_sec:
            return None

        _save_auto_update_state(state_path, {"last_hook_update_notice_ts": round(now, 3)})
        return f"⚡ WBC v{latest} available (current: v{__version__}) — run `body update` to upgrade."
    except Exception:  # noqa: BLE001
        return None
