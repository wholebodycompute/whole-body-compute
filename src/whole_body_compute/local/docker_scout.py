"""Safe staging helper for scouting files/directories inside running Docker containers.

Supports `docker://<container>:/abs/path` and `docker://<container>/abs/path` URIs.
Strictly validates container names, blocks path traversal and sensitive credential paths,
uses `shell=False` `docker cp` into a temporary directory, and guarantees cleanup.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_DOCKER_CONTAINER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_DOCKER_URI_RE = re.compile(r"^docker://([^/:]+)(?::(/.*)|(/.*))$")

_BLOCKED_SEGMENTS = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".docker",
        "keychains",
    }
)
_BLOCKED_BASENAME_SUBSTRINGS = (
    ".env",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "authorized_keys",
    "credentials",
)
_BLOCKED_EXACT_PREFIXES = (
    "/etc/shadow",
    "/etc/gshadow",
    "/etc/master.passwd",
    "/root/.ssh",
    "/root/.aws",
    "/proc/",
    "/sys/",
)

MAX_DOCKER_SCOUT_BYTES = 100 * 1024 * 1024  # 100 MB safety ceiling


def is_docker_uri(raw_path: str) -> bool:
    """Return True if raw_path is a `docker://` container URI."""
    return isinstance(raw_path, str) and raw_path.strip().startswith("docker://")


def parse_docker_uri(raw_path: str) -> tuple[str | None, str | None, str | None, str | None]:
    """Parse and security-validate a `docker://` URI.

    Returns `(container, container_path, err_code, err_msg)`.
    """
    cleaned = (raw_path or "").strip()
    m = _DOCKER_URI_RE.match(cleaned)
    if not m:
        return (
            None,
            None,
            "invalid_docker_uri",
            f"Invalid docker:// URI '{cleaned}'. Expected 'docker://<container>:/abs/path'.",
        )
    container = m.group(1)
    container_path = m.group(2) or m.group(3) or ""

    if not _DOCKER_CONTAINER_RE.match(container):
        return (
            None,
            None,
            "invalid_container_name",
            f"Invalid Docker container name: '{container}'.",
        )

    if "\x00" in container_path or "\n" in container_path or "\r" in container_path:
        return None, None, "invalid_path", "Invalid control character in container path."

    # Reject traversal segments before normalization
    parts = [p for p in container_path.split("/") if p]
    if any(p == ".." for p in parts):
        return (
            None,
            None,
            "path_traversal_denied",
            f"Access denied: path traversal ('..') not allowed in '{container_path}'.",
        )

    norm_path = "/" + "/".join(parts)
    low_path = norm_path.lower()

    for prefix in _BLOCKED_EXACT_PREFIXES:
        if low_path == prefix or low_path.startswith(prefix.rstrip("/") + "/"):
            return (
                None,
                None,
                "sensitive_path_denied",
                f"Access denied: sensitive container path '{norm_path}'.",
            )

    if any(seg.lower() in _BLOCKED_SEGMENTS for seg in parts):
        return (
            None,
            None,
            "sensitive_path_denied",
            f"Access denied: sensitive credential directory in '{norm_path}'.",
        )

    basename_low = parts[-1].lower() if parts else ""
    if any(
        basename_low == pat or basename_low.endswith(pat) or pat in basename_low
        for pat in _BLOCKED_BASENAME_SUBSTRINGS
    ):
        return (
            None,
            None,
            "sensitive_path_denied",
            f"Access denied: sensitive credential file '{norm_path}'.",
        )

    return container, norm_path, None, None


def stage_docker_target(
    raw_uri: str,
    *,
    timeout_seconds: float = 15.0,
) -> tuple[Path | None, Path | None, str | None, str | None]:
    """Copy a file or directory from a running Docker container into a temp staging dir.

    Returns `(staged_path, temp_root_to_cleanup, err_code, err_msg)`.
    The caller MUST clean up `temp_root_to_cleanup` (e.g. `shutil.rmtree(tmp, ignore_errors=True)`).
    """
    container, container_path, err_code, err_msg = parse_docker_uri(raw_uri)
    if err_code or not container or not container_path:
        return None, None, err_code, err_msg

    docker_bin = shutil.which("docker")
    if not docker_bin:
        return None, None, "docker_not_found", "Docker CLI is not installed or not in PATH."

    tmp_root = Path(tempfile.mkdtemp(prefix="wbc_docker_scout_"))
    try:
        # Preserve original basename so AST / file-extension detection works identically
        basename = Path(container_path).name or "root"
        dest = tmp_root / basename
        proc = subprocess.run(
            [docker_bin, "cp", f"{container}:{container_path}", str(dest)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[:240]
            shutil.rmtree(tmp_root, ignore_errors=True)
            return (
                None,
                None,
                "docker_cp_failed",
                f"Failed to read {container}:{container_path} via docker cp: {err_tail}",
            )

        if not dest.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
            return (
                None,
                None,
                "not_found",
                f"Target path not found after docker cp: {container}:{container_path}",
            )

        # Enforce safety byte ceiling so a container root/gigabyte dump cannot OOM host
        total_bytes = 0
        if dest.is_file():
            total_bytes = dest.stat().st_size
        else:
            for root_dir, _dirs, files in os.walk(dest):
                for fname in files:
                    try:
                        total_bytes += (Path(root_dir) / fname).stat().st_size
                    except OSError:
                        pass
                    if total_bytes > MAX_DOCKER_SCOUT_BYTES:
                        shutil.rmtree(tmp_root, ignore_errors=True)
                        return (
                            None,
                            None,
                            "target_too_large",
                            f"Container target exceeds {MAX_DOCKER_SCOUT_BYTES // (1024 * 1024)} MB scout ceiling.",
                        )

        if total_bytes > MAX_DOCKER_SCOUT_BYTES:
            shutil.rmtree(tmp_root, ignore_errors=True)
            return (
                None,
                None,
                "target_too_large",
                f"Container target exceeds {MAX_DOCKER_SCOUT_BYTES // (1024 * 1024)} MB scout ceiling.",
            )

        return dest, tmp_root, None, None
    except subprocess.TimeoutExpired:
        shutil.rmtree(tmp_root, ignore_errors=True)
        return (
            None,
            None,
            "docker_timeout",
            f"Timed out ({timeout_seconds:.0f}s) reading {container}:{container_path}.",
        )
    except OSError as exc:
        shutil.rmtree(tmp_root, ignore_errors=True)
        return None, None, "docker_os_error", f"Docker scout staging error: {exc}"
