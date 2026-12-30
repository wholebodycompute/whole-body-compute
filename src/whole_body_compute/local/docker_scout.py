"""Safe staging helper for scouting files/directories inside running Docker containers.

Supports `docker://<container>:/abs/path` and `docker://<container>/abs/path` URIs.
Strictly validates container names, blocks path traversal and sensitive credential paths,
uses `shell=False` `docker cp` into a temporary directory, and guarantees cleanup.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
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
    ".token",
    "license.json",
    "posthog_personal_key",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "authorized_keys",
    "credentials",
)
_ALLOWED_ENV_EXAMPLE_NAMES = frozenset({".env.example", ".env.sample", ".env.template"})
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
    if basename_low and basename_low not in _ALLOWED_ENV_EXAMPLE_NAMES and any(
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


def _is_blocked_member_relpath(rel_parts: list[str]) -> bool:
    """Return True if any segment or basename in `rel_parts` matches a blocked credential path."""
    for seg in rel_parts:
        low = seg.lower()
        if low in _BLOCKED_SEGMENTS:
            return True
        if low in _ALLOWED_ENV_EXAMPLE_NAMES:
            continue
        if any(low == pat or low.endswith(pat) or pat in low for pat in _BLOCKED_BASENAME_SUBSTRINGS):
            return True
    return False


def _cleanup_proc_and_tmp(
    proc: subprocess.Popen[bytes] | None,
    tmp_root: Path,
    *,
    kill: bool = True,
) -> None:
    if proc is not None and kill:
        with contextlib.suppress(Exception):
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=2)
    shutil.rmtree(tmp_root, ignore_errors=True)


def stage_docker_target(
    raw_uri: str,
    *,
    timeout_seconds: float = 15.0,
) -> tuple[Path | None, Path | None, str | None, str | None]:
    """Stream a file or directory from a running Docker container via tar without symlinks/secrets.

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
    stage_base = tmp_root / "staged"
    stage_base.mkdir(mode=0o700, parents=True, exist_ok=True)
    stage_base_resolved = stage_base.resolve()

    proc: subprocess.Popen[bytes] | None = None
    timed_out = threading.Event()
    timer: threading.Timer | None = None

    def _on_timeout() -> None:
        timed_out.set()
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.kill()

    try:
        proc = subprocess.Popen(
            [docker_bin, "cp", f"{container}:{container_path}", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        timer = threading.Timer(timeout_seconds, _on_timeout)
        timer.daemon = True
        timer.start()

        total_bytes = 0
        extracted_entries = 0
        saw_symlink_or_special = False
        saw_blocked_secret = False
        tar_err: BaseException | None = None

        if proc.stdout is not None:
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|*") as tar:
                    for member in tar:
                        if timed_out.is_set():
                            _cleanup_proc_and_tmp(proc, tmp_root)
                            return (
                                None,
                                None,
                                "docker_timeout",
                                f"Timed out ({timeout_seconds:.0f}s) reading {container}:{container_path}.",
                            )

                        raw_name = member.name or ""
                        if "\x00" in raw_name:
                            _cleanup_proc_and_tmp(proc, tmp_root)
                            return (
                                None,
                                None,
                                "path_traversal_denied",
                                "Access denied: path traversal inside container tar stream.",
                            )

                        rel_parts = [p for p in raw_name.replace("\\", "/").split("/") if p and p != "."]
                        if not rel_parts:
                            continue
                        if any(p == ".." for p in rel_parts):
                            _cleanup_proc_and_tmp(proc, tmp_root)
                            return (
                                None,
                                None,
                                "path_traversal_denied",
                                "Access denied: path traversal inside container tar stream.",
                            )

                        if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                            saw_symlink_or_special = True
                            if len(rel_parts) == 1:
                                _cleanup_proc_and_tmp(proc, tmp_root)
                                return (
                                    None,
                                    None,
                                    "symlink_denied",
                                    f"Access denied: symbolic link, hard link, or special file '{member.name}' is not permitted.",
                                )
                            continue

                        if _is_blocked_member_relpath(rel_parts):
                            saw_blocked_secret = True
                            if len(rel_parts) == 1:
                                _cleanup_proc_and_tmp(proc, tmp_root)
                                return (
                                    None,
                                    None,
                                    "sensitive_path_denied",
                                    f"Access denied: sensitive credential file '{member.name}'.",
                                )
                            continue

                        if member.size < 0 or (total_bytes + member.size) > MAX_DOCKER_SCOUT_BYTES:
                            _cleanup_proc_and_tmp(proc, tmp_root)
                            return (
                                None,
                                None,
                                "target_too_large",
                                f"Container target exceeds {MAX_DOCKER_SCOUT_BYTES // (1024 * 1024)} MB scout ceiling.",
                            )

                        out_path = (stage_base / Path(*rel_parts)).resolve()
                        if not out_path.is_relative_to(stage_base_resolved):
                            _cleanup_proc_and_tmp(proc, tmp_root)
                            return (
                                None,
                                None,
                                "path_traversal_denied",
                                "Access denied: path traversal inside container tar stream.",
                            )

                        if member.isdir():
                            out_path.mkdir(parents=True, exist_ok=True, mode=0o700)
                            extracted_entries += 1
                            continue

                        out_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                        src = tar.extractfile(member)
                        if src is None:
                            continue
                        with src:
                            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                            fd = os.open(str(out_path), flags, 0o600)
                            with os.fdopen(fd, "wb") as dst:
                                while True:
                                    chunk = src.read(65536)
                                    if not chunk:
                                        break
                                    total_bytes += len(chunk)
                                    if total_bytes > MAX_DOCKER_SCOUT_BYTES:
                                        break
                                    dst.write(chunk)
                        if total_bytes > MAX_DOCKER_SCOUT_BYTES:
                            _cleanup_proc_and_tmp(proc, tmp_root)
                            return (
                                None,
                                None,
                                "target_too_large",
                                f"Container target exceeds {MAX_DOCKER_SCOUT_BYTES // (1024 * 1024)} MB scout ceiling.",
                            )
                        extracted_entries += 1
            except tarfile.TarError as exc:
                tar_err = exc

        if timed_out.is_set():
            _cleanup_proc_and_tmp(proc, tmp_root)
            return (
                None,
                None,
                "docker_timeout",
                f"Timed out ({timeout_seconds:.0f}s) reading {container}:{container_path}.",
            )

        with contextlib.suppress(Exception):
            proc.wait(timeout=max(0.5, timeout_seconds))

        if timed_out.is_set():
            _cleanup_proc_and_tmp(proc, tmp_root)
            return (
                None,
                None,
                "docker_timeout",
                f"Timed out ({timeout_seconds:.0f}s) reading {container}:{container_path}.",
            )

        stderr_bytes = b""
        if proc.stderr is not None:
            with contextlib.suppress(Exception):
                stderr_bytes = proc.stderr.read() or b""

        if proc.returncode not in (0, None) and extracted_entries == 0:
            err_tail = stderr_bytes.decode("utf-8", errors="replace").strip()[:240]
            _cleanup_proc_and_tmp(proc, tmp_root, kill=False)
            return (
                None,
                None,
                "docker_cp_failed",
                f"Failed to read {container}:{container_path} via docker cp: {err_tail}",
            )

        if tar_err is not None and extracted_entries == 0:
            _cleanup_proc_and_tmp(proc, tmp_root, kill=False)
            return (
                None,
                None,
                "docker_cp_failed",
                f"Failed to parse docker tar stream for {container}:{container_path}: {tar_err}",
            )

        if extracted_entries == 0:
            _cleanup_proc_and_tmp(proc, tmp_root, kill=False)
            if saw_symlink_or_special:
                return (
                    None,
                    None,
                    "symlink_denied",
                    f"Access denied: symbolic link, hard link, or special file in '{container_path}' is not permitted.",
                )
            if saw_blocked_secret:
                return (
                    None,
                    None,
                    "sensitive_path_denied",
                    f"Access denied: sensitive credential path in '{container_path}'.",
                )
            return (
                None,
                None,
                "not_found",
                f"Target path not found after docker cp: {container}:{container_path}",
            )

        top_entries = list(stage_base.iterdir())
        dest = top_entries[0] if len(top_entries) == 1 else stage_base
        return dest, tmp_root, None, None
    except OSError as exc:
        _cleanup_proc_and_tmp(proc, tmp_root)
        return None, None, "docker_os_error", f"Docker scout staging error: {exc}"
    finally:
        if timer is not None:
            timer.cancel()
        if proc is not None:
            if proc.stdout is not None:
                with contextlib.suppress(Exception):
                    proc.stdout.close()
            if proc.stderr is not None:
                with contextlib.suppress(Exception):
                    proc.stderr.close()
