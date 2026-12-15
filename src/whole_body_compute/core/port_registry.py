"""Per-user multi-login port registry and in-place log capping for WBC services.

Solves two multi-login macOS LaunchAgent / background daemon hazards:
1. Port collisions on loopback (`:9381` FinOps proxy, `:9382` Foveal Memory HTTP,
   `:9383` Telemetry HUD) when two macOS login sessions run concurrently on one Mac:
   - Same UID already listening -> exit cleanly (`already_running_same_uid`) instead
     of crash-looping.
   - Different UID (or unknown owner) listening -> deterministically step `+100`
     (`base + 100 .. base + 1500`), bind, and record in `~/.whole_body_compute/run/ports.json`.
2. Unbounded LaunchAgent stdout/stderr logs (`foveal_http.log`, `foveal_http_err.log`):
   - Cap in-place (`r+b`, preserving inode so launchd descriptors remain attached).
"""

from __future__ import annotations

import datetime
import errno
import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_path_env, wbc_str_env

DEFAULT_SERVICE_PORTS: dict[str, int] = {
    "proxy": 9381,
    "foveal_memory": 9382,
    "telemetry": 9383,
}

SERVICE_PORT_ENV_VARS: dict[str, str] = {
    "proxy": "WBC_PROXY_PORT",
    "foveal_memory": "WBC_FOVEAL_PORT",
    "telemetry": "WBC_TELEMETRY_PORT",
}

DEFAULT_PORTS_FILE: Path = Path.home() / ".whole_body_compute" / "run" / "ports.json"
DEFAULT_PORT_STEP: int = 100
MAX_PORT_STEP_COUNT: int = 15


def _is_valid_port(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        port = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= port <= 65535:
        return port
    return None


def resolve_ports_file(ports_file: Path | str | None = None) -> Path | None:
    """Resolve the active `ports.json` path while isolating pytest runs from real `~/.whole_body_compute`."""
    if ports_file is not None:
        return Path(ports_file).expanduser()

    env_path = wbc_path_env("WBC_PORTS_FILE")
    if env_path is not None:
        return env_path

    if "PYTEST_CURRENT_TEST" in os.environ:
        return None

    return Path.home() / ".whole_body_compute" / "run" / "ports.json"


def _read_registry_dict(path: Path | None) -> dict[str, Any]:
    if path is None or path.is_symlink() or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _write_registry_dict(path: Path | None, data: dict[str, Any]) -> None:
    if path is None or path.is_symlink():
        return
    run_dir = path.parent
    run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(run_dir, 0o700)
    except OSError:
        pass

    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".ports_", suffix=".tmp", dir=str(run_dir))
        tmp_path = Path(tmp_name)
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def record_service_port(
    service: str,
    port: int,
    ports_file: Path | str | None = None,
    pid: int | None = None,
) -> Path | None:
    """Record a bound/active service port for the current UID in `ports.json` atomically (`0o600`)."""
    valid_port = _is_valid_port(port)
    if valid_port is None:
        return None

    path = resolve_ports_file(ports_file)
    if path is None:
        return None

    current_uid = os.getuid() if hasattr(os, "getuid") else 0
    existing = _read_registry_dict(path)
    existing_uid = existing.get("uid")
    if existing_uid is not None:
        try:
            if int(existing_uid) != current_uid:
                existing = {}
        except (TypeError, ValueError):
            existing = {}

    services = existing.get("services")
    if not isinstance(services, dict):
        services = {}
    else:
        services = dict(services)

    services[service] = {
        "port": valid_port,
        "pid": int(pid) if pid is not None else os.getpid(),
        "updated_at": round(time.time(), 3),
    }

    payload = {
        "uid": current_uid,
        "services": services,
    }
    _write_registry_dict(path, payload)
    return path


def detect_listening_port_uid(port: int, host: str = "127.0.0.1") -> int | None:
    """Return the POSIX UID owning a TCP LISTEN socket on `port`, or `None` if unknown."""
    valid_port = _is_valid_port(port)
    if valid_port is None or os.name != "posix":
        return None
    _ = host  # reserved for future per-address filtering; lsof queries TCP port listeners

    try:
        proc = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{valid_port}", "-sTCP:LISTEN", "-F", "u"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    for line in proc.stdout.splitlines():
        if line.startswith("u") and len(line) > 1:
            try:
                return int(line[1:].strip())
            except ValueError:
                continue
    return None


def read_registered_service_port(
    service: str,
    ports_file: Path | str | None = None,
) -> int | None:
    """Return the recorded port for `service` in `ports.json` for the current UID, or `None`."""
    path = resolve_ports_file(ports_file)
    data = _read_registry_dict(path)
    if not data:
        return None
    current_uid = os.getuid() if hasattr(os, "getuid") else 0
    if "uid" in data and data["uid"] is not None:
        try:
            if int(data["uid"]) != current_uid:
                return None
        except (TypeError, ValueError):
            return None

    entry: Any = None
    services = data.get("services")
    if isinstance(services, dict):
        entry = services.get(service)
    if entry is None:
        entry = data.get(service)

    if isinstance(entry, dict):
        return _is_valid_port(entry.get("port"))
    return _is_valid_port(entry)


def resolve_service_port(
    service: str,
    default: int | None = None,
    ports_file: Path | str | None = None,
) -> int:
    """Resolve the active port for `service`: env var -> `ports.json` (same UID) -> fallback."""
    fallback = _is_valid_port(default) if default is not None else DEFAULT_SERVICE_PORTS.get(service)
    if fallback is None:
        raise ValueError(f"Unknown service {service!r} and no valid default port provided")

    env_var = SERVICE_PORT_ENV_VARS.get(service)
    if env_var:
        raw_env = wbc_str_env(env_var)
        if raw_env:
            parsed_env = _is_valid_port(raw_env)
            if parsed_env is not None:
                return parsed_env

    registered = read_registered_service_port(service, ports_file=ports_file)
    if registered is not None:
        return registered

    return fallback


def resolve_service_url(
    service: str,
    host: str = "127.0.0.1",
    default: int | None = None,
    ports_file: Path | str | None = None,
) -> str:
    """Return `http://{host}:{resolved_port}` for `service`."""
    port = resolve_service_port(service, default=default, ports_file=ports_file)
    return f"http://{host}:{port}"


def _try_bind_loopback(host: str, port: int) -> tuple[bool, int | None]:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True, None
        except OSError as exc:
            return False, exc.errno


def select_or_step_bind_port(
    service: str,
    preferred_port: int | None = None,
    host: str = "127.0.0.1",
    ports_file: Path | str | None = None,
) -> tuple[int, str]:
    """Select a bind port for `service`, handling same-UID duplicate starts and multi-login collisions.

    Returns `(port, status)` where `status` is one of:
      - `"bound_preferred"`: `preferred_port` is bindable and recorded in `ports.json`.
      - `"already_running_same_uid"`: `preferred_port` is already held by current UID (recorded).
      - `"stepped_multi_user"`: `preferred_port` held by another UID/unknown; stepped `+100..+1500`
        from canonical base port and recorded in `ports.json`.
    """
    base = DEFAULT_SERVICE_PORTS.get(service)
    if base is None:
        base = int(preferred_port) if preferred_port is not None else 0
    pref = int(preferred_port) if preferred_port is not None else base

    if pref == 0:
        return 0, "bound_preferred"

    can_bind, err_no = _try_bind_loopback(host, pref)
    if can_bind:
        record_service_port(service, pref, ports_file=ports_file)
        return pref, "bound_preferred"

    if err_no != errno.EADDRINUSE:
        raise OSError(err_no or errno.EIO, os.strerror(err_no or errno.EIO))

    owner_uid = detect_listening_port_uid(pref, host=host)
    current_uid = os.getuid() if hasattr(os, "getuid") else None
    if owner_uid is not None and current_uid is not None and owner_uid == current_uid:
        record_service_port(service, pref, ports_file=ports_file)
        return pref, "already_running_same_uid"

    step_base = base if base > 0 else pref
    for step_idx in range(1, MAX_PORT_STEP_COUNT + 1):
        cand = step_base + (step_idx * DEFAULT_PORT_STEP)
        if cand > 65535:
            break
        if cand == pref:
            continue
        ok, _ = _try_bind_loopback(host, cand)
        if ok:
            record_service_port(service, cand, ports_file=ports_file)
            return cand, "stepped_multi_user"

    raise OSError(
        errno.EADDRINUSE,
        f"No free port available for service {service!r} starting from base {step_base}",
    )


def cap_log_file_inplace(
    log_path: Path | str,
    max_bytes: int = 2 * 1024 * 1024,
    keep_bytes: int = 512 * 1024,
) -> bool:
    """Truncate `log_path` in-place when larger than `max_bytes`, preserving its inode for launchd."""
    path = Path(log_path).expanduser()
    if path.is_symlink() or not path.is_file():
        return False

    try:
        size = path.stat().st_size
    except OSError:
        return False

    if size <= max_bytes:
        return False

    keep = max(0, min(int(keep_bytes), size))
    with path.open("r+b") as fh:
        fh.seek(max(0, size - keep))
        tail = fh.read()
        nl_idx = tail.find(b"\n")
        if 0 <= nl_idx < len(tail) - 1:
            tail = tail[nl_idx + 1 :]
        ts_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        header = f"[WBC log truncated in-place at {ts_iso}]\n".encode()
        fh.seek(0)
        fh.write(header)
        fh.write(tail)
        fh.truncate()
        fh.flush()

    return True
