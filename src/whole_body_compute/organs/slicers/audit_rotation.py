# ruff: noqa: BLE001, S110, UP006, UP035, UP045
"""
Blood-Brain Barrier (Organ 05): Immune Audit Event Append, Atomic Rotation, & Security Constants.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import wbc_bool_env
from whole_body_compute.organs.immune_hygiene import _get_wbc_data_dir
from whole_body_compute.organs.immune_vascular import _wbc_hermetic_path_env

BINARY_MEDIA_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico",
    ".mp4", ".mov", ".wav", ".mp3", ".ogg", ".flac",
    ".pdf", ".zip", ".tar", ".gz", ".safetensors", ".gguf",
    ".bin", ".onnx", ".pyc", ".pyo", ".so", ".dylib",
    ".xlsx", ".xls", ".xlsm", ".ods", ".docx", ".doc", ".pptx", ".ppt", ".odt", ".odp",
    ".woff", ".woff2", ".ttf", ".otf",
}

_FAST_SECRET_RE = lazy_compile(
    r"(?:sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{35}|-----BEGIN[ A-Z]*PRIVATE KEY-----)"
)


def _facade_get(name: str, default: Any) -> Any:
    facade = sys.modules.get("whole_body_compute.organs.immune_slicers")
    if facade is not None and name in facade.__dict__:
        return facade.__dict__[name]
    return default


def _get_audit_log_path(audit_log_path: Optional[Path | str] = None) -> Path:
    if audit_log_path is not None:
        return Path(audit_log_path)
    env_p = _wbc_hermetic_path_env("WBC_IMMUNE_AUDIT_PATH", expanduser=False)
    if env_p is not None:
        return env_p
    if os.environ.get("PYTEST_CURRENT_TEST") or wbc_bool_env("WBC_STRICT_TEST_HOOK"):
        return Path("/tmp/wbc_pytest_immune_audit.jsonl")
    return _get_wbc_data_dir() / "immune_audit.jsonl"


def append_immune_audit_event(
    event: Dict[str, Any],
    audit_log_path: Optional[Path | str] = None,
) -> None:
    """Append a single JSONL telemetry record to `immune_audit.jsonl` (best-effort, never raises)."""
    try:
        import time

        get_path_fn = _facade_get("_get_audit_log_path", _get_audit_log_path)
        log_path = get_path_fn(audit_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if log_path.is_symlink():
            return
        payload = dict(event)
        payload.setdefault("timestamp", time.time())
        line_bytes = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        fd = os.open(
            str(log_path),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "ab") as fh:
            fh.write(line_bytes)
    except Exception:
        pass


DEFAULT_MAX_AUDIT_LOG_BYTES = 64 * 1024 * 1024
DEFAULT_ROTATE_KEEP_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_AUDIT_ARCHIVES = 2


def _resolve_audit_rotation_thresholds(
    max_bytes: Optional[int] = None,
    keep_bytes: Optional[int] = None,
) -> Tuple[int, int]:
    eff_max = max_bytes
    if eff_max is None:
        raw_max = os.environ.get("WBC_MAX_AUDIT_LOG_BYTES", "").strip()
        try:
            eff_max = int(raw_max) if raw_max else DEFAULT_MAX_AUDIT_LOG_BYTES
        except ValueError:
            eff_max = DEFAULT_MAX_AUDIT_LOG_BYTES
    eff_max = max(1024, int(eff_max))

    eff_keep = keep_bytes
    if eff_keep is None:
        raw_keep = os.environ.get("WBC_ROTATE_KEEP_BYTES", "").strip()
        try:
            eff_keep = int(raw_keep) if raw_keep else min(DEFAULT_ROTATE_KEEP_BYTES, eff_max // 2)
        except ValueError:
            eff_keep = min(DEFAULT_ROTATE_KEEP_BYTES, eff_max // 2)
    eff_keep = max(0, min(int(eff_keep), eff_max))
    return eff_max, eff_keep


def rotate_immune_audit_log(
    audit_log_path: Optional[Path | str] = None,
    *,
    max_bytes: Optional[int] = None,
    keep_bytes: Optional[int] = None,
    max_archives: int = DEFAULT_MAX_AUDIT_ARCHIVES,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Atomically rotate an oversized `immune_audit.jsonl` with zero missing-file window:
      1. Refuses symlink targets and uses non-blocking `flock` on `<log>.rotate.lock`.
      2. Shifts `.jsonl.1 -> .jsonl.2` and hardlinks `<log> -> .jsonl.1` (preserving exact `st_ino`
         so `ShieldTelemetryLedger` drains any unconsumed tail bytes cleanly).
      3. Replaces `<log>` via `os.replace` (`0o600`, `fsync`) with the newest `keep_bytes` aligned
         to a clean JSON record newline boundary, and invalidates `.slim_cache.json`.
    """
    get_path_fn = _facade_get("_get_audit_log_path", _get_audit_log_path)
    log_path = get_path_fn(audit_log_path)
    log_str = str(log_path)
    eff_max, eff_keep = _resolve_audit_rotation_thresholds(max_bytes, keep_bytes)

    if os.path.islink(log_str):
        return {
            "rotated": False,
            "reason": "symlink_refused",
            "path": log_str,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
        }

    try:
        st_pre = os.stat(log_str)
    except FileNotFoundError:
        return {
            "rotated": False,
            "reason": "missing",
            "path": log_str,
            "size_bytes": 0,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
        }
    except OSError as exc:
        return {
            "rotated": False,
            "reason": f"stat_error:{exc}",
            "path": log_str,
            "size_bytes": 0,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
        }

    if not force and st_pre.st_size <= eff_max:
        return {
            "rotated": False,
            "reason": "below_threshold",
            "path": log_str,
            "size_bytes": st_pre.st_size,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
        }

    lock_path = log_path.with_name(f"{log_path.name}.rotate.lock")
    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    lock_fd: Optional[int] = None
    has_fcntl = False
    try:
        if os.path.islink(lock_path):
            return {"rotated": False, "reason": "symlink_refused", "path": log_str}
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow_flag, 0o600)
        try:
            import fcntl

            has_fcntl = True
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            has_fcntl = False
        except BlockingIOError:
            return {
                "rotated": False,
                "reason": "lock_busy",
                "path": log_str,
                "size_bytes": st_pre.st_size,
                "max_bytes": eff_max,
                "keep_bytes": eff_keep,
            }

        if os.path.islink(log_str):
            return {"rotated": False, "reason": "symlink_refused", "path": log_str}

        try:
            st = os.stat(log_str)
        except FileNotFoundError:
            return {"rotated": False, "reason": "missing", "path": log_str, "size_bytes": 0}

        if not force and st.st_size <= eff_max:
            return {
                "rotated": False,
                "reason": "below_threshold",
                "path": log_str,
                "size_bytes": st.st_size,
                "max_bytes": eff_max,
                "keep_bytes": eff_keep,
            }

        orig_size = st.st_size
        orig_ino = st.st_ino

        # Compute clean newline-aligned tail bytes (<= eff_keep)
        if eff_keep <= 0 or orig_size == 0:
            kept_bytes = b""
        elif orig_size <= eff_keep:
            with open(log_str, "rb") as rf:
                kept_bytes = rf.read()
        else:
            start_pos = orig_size - eff_keep
            with open(log_str, "rb") as rf:
                rf.seek(max(0, start_pos - 1))
                probe_and_tail = rf.read()
            if start_pos == 0:
                kept_bytes = probe_and_tail
            elif probe_and_tail[:1] == b"\n":
                kept_bytes = probe_and_tail[1:]
            else:
                nl_idx = probe_and_tail.find(b"\n", 1)
                kept_bytes = probe_and_tail[nl_idx + 1 :] if nl_idx != -1 else b""

        archives_written: list[str] = []
        eff_archives = max(0, int(max_archives))
        if eff_archives >= 1:
            # Shift older archives: .(N-1) -> .N ... .1 -> .2
            for idx in range(eff_archives, 1, -1):
                older = log_path.with_name(f"{log_path.name}.{idx - 1}")
                newer = log_path.with_name(f"{log_path.name}.{idx}")
                if os.path.islink(newer) or newer.exists():
                    try:
                        newer.unlink(missing_ok=True)
                    except OSError:
                        pass
                if older.is_file() and not os.path.islink(older):
                    os.replace(str(older), str(newer))
                    archives_written.append(str(newer))

            archive_1 = log_path.with_name(f"{log_path.name}.1")
            if os.path.islink(archive_1) or archive_1.exists():
                archive_1.unlink(missing_ok=True)
            try:
                os.link(log_str, str(archive_1))
            except OSError:
                import shutil

                shutil.copy2(log_str, str(archive_1))
            try:
                os.chmod(str(archive_1), 0o600)
            except OSError:
                pass
            archives_written.insert(0, str(archive_1))

        tmp_path = log_path.with_name(f"{log_path.name}.rotate.{os.getpid()}.tmp")
        if os.path.islink(tmp_path) or tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        tmp_fd = os.open(
            str(tmp_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | nofollow_flag,
            0o600,
        )
        try:
            with os.fdopen(tmp_fd, "wb") as tf:
                if kept_bytes:
                    tf.write(kept_bytes)
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(str(tmp_path), log_str)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        # Clean up stale *.slim_cache*.tmp and invalidate <log>.slim_cache.json
        cache_stem = log_path.stem if log_path.suffix else log_path.name
        slim_cache = (
            log_path.with_suffix(".slim_cache.json")
            if log_path.suffix
            else log_path.with_name(f"{log_path.name}.slim_cache.json")
        )
        try:
            if not os.path.islink(slim_cache):
                slim_cache.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            for stale_tmp in log_path.parent.glob(f"{cache_stem}*slim_cache*.tmp"):
                try:
                    if not stale_tmp.is_symlink():
                        stale_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        except OSError:
            pass
        try:
            sc_mod = sys.modules.get("whole_body_compute.organs.immune_scorecard")
            if sc_mod is not None:
                mem_cache = getattr(sc_mod, "_MEM_SLIM_CACHE", None)
                if isinstance(mem_cache, dict):
                    mem_cache.pop(str(log_path.resolve()), None)
        except Exception:
            pass

        new_st = os.stat(log_str)
        return {
            "rotated": True,
            "reason": "rotated",
            "path": log_str,
            "previous_size_bytes": orig_size,
            "previous_ino": orig_ino,
            "size_bytes": new_st.st_size,
            "new_ino": new_st.st_ino,
            "max_bytes": eff_max,
            "keep_bytes": eff_keep,
            "archives": archives_written,
        }
    finally:
        if lock_fd is not None:
            if has_fcntl:
                try:
                    import fcntl

                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except Exception:
                    pass
            try:
                os.close(lock_fd)
            except OSError:
                pass


_AUDIT_KNOWN_DIRS: set[str] = set()


def _append_immune_audit_event(
    event: Dict[str, Any],
    audit_log_path: Optional[Path | str] = None,
) -> None:
    try:
        get_path_fn = _facade_get("_get_audit_log_path", _get_audit_log_path)
        log_path_str = str(audit_log_path) if audit_log_path is not None else str(get_path_fn(None))
        log_path_obj = Path(log_path_str)
        parent_dir = str(log_path_obj.parent)
        if parent_dir and parent_dir not in _AUDIT_KNOWN_DIRS:
            os.makedirs(parent_dir, mode=0o700, exist_ok=True)
            _AUDIT_KNOWN_DIRS.add(parent_dir)
        if log_path_obj.is_symlink():
            return
        pos = 0
        line_bytes = (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")
        fd = os.open(
            log_path_str,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "ab") as f:
            f.write(line_bytes)
            pos = f.tell()
        if os.environ.get("WBC_DISABLE_AUTO_AUDIT_ROTATE") != "1":
            raw_max = os.environ.get("WBC_MAX_AUDIT_LOG_BYTES", "").strip()
            eff_max = int(raw_max) if raw_max else DEFAULT_MAX_AUDIT_LOG_BYTES
            if pos > max(1024, eff_max):
                rotate_fn = _facade_get("rotate_immune_audit_log", rotate_immune_audit_log)
                rotate_fn(log_path_str)
    except Exception:
        pass


try:
    _immune_parent = sys.modules.get("whole_body_compute.organs.immune")
    if _immune_parent is not None:
        for _export_name, _export_val in (
            ("rotate_immune_audit_log", rotate_immune_audit_log),
            ("DEFAULT_MAX_AUDIT_LOG_BYTES", DEFAULT_MAX_AUDIT_LOG_BYTES),
            ("DEFAULT_ROTATE_KEEP_BYTES", DEFAULT_ROTATE_KEEP_BYTES),
            ("DEFAULT_MAX_AUDIT_ARCHIVES", DEFAULT_MAX_AUDIT_ARCHIVES),
        ):
            if _export_name not in _immune_parent.__dict__:
                setattr(_immune_parent, _export_name, _export_val)
except Exception:
    pass
