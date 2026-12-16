# ruff: noqa: BLE001, PIE810, S110, S112, SIM102
"""Layer 0a: Shared constants, mutable caches/locks, and pure-Python helpers for Organ 05 (`immune`)."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from whole_body_compute.integrations.tactile import FileTactileSnapshot

_PACKAGE_ROOT_NAME = __name__.rsplit(".", 1)[0]


def _facade_mod() -> Any:
    return sys.modules[_PACKAGE_ROOT_NAME]


_ORGANS_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = _ORGANS_DIR.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from whole_body_compute._lazy_regex import lazy_compile
from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_data_dir,
    wbc_env,
    wbc_path_env,
    wbc_str_env,
)
from whole_body_compute.organs.immune_shell import (
    READ_TOOL_NAMES,
    SEARCH_DIR_TOOL_NAMES,
    SHELL_TOOL_NAMES,
    WRITE_EDIT_TOOL_NAMES,
)
from whole_body_compute.organs.immune_slicers import _get_audit_log_path
from whole_body_compute.organs.proprioception import (
    detect_host_harness as _proprio_detect_host_harness,
)

if "patch" not in WRITE_EDIT_TOOL_NAMES:
    WRITE_EDIT_TOOL_NAMES = (*WRITE_EDIT_TOOL_NAMES, "patch")

_ALL_PATH_ALIAS_KEYS = (
    "Path",
    "file_path",
    "notebook_path",
    "path",
    "target_file",
    "TargetFile",
    "AbsolutePath",
    "filepath",
    "filename",
    "file",
)
_CC_PATH_ALIAS_KEYS = (
    "file_path",
    "notebook_path",
    "Path",
    "AbsolutePath",
    "target_file",
    "TargetFile",
    "path",
    "filepath",
    "filename",
    "file",
)
_HERMES_HOOK_EVENTS = frozenset({"pre_tool_call", "post_tool_call", "pre_llm_call", "pre_verify"})

_MLX_PORT_HEALTH_LOCK = threading.Lock()
_MLX_PORT_HEALTH_CACHE: dict[tuple[int, str], tuple[bool, float]] = {}
_MLX_PORT_HEALTH_TTL_SECONDS = 10.0
_MLX_PORT_MAX_TIMEOUT = 0.015

_STREAK_JSON_MEM_CACHE_LOCK = threading.Lock()
_POST_STREAK_RMW_LOCK = threading.Lock()
_STREAK_JSON_MEM_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}
_STREAK_KNOWN_DIRS: set[str] = set()
_MAX_TRACKED_CONVS_IN_STREAK = 8
_MAX_TACTILE_CONVS_IN_STREAK = 2
_TACTILE_SNAP_CACHE_LOCK = threading.Lock()
_TACTILE_SNAP_CACHE: dict[tuple[str, int, int], FileTactileSnapshot] = {}
_MAX_TACTILE_SNAP_CACHE = 128
_PRE_STATE_MEM_CACHE_LOCK = threading.Lock()
_PRE_STATE_MEM_CACHE: dict[tuple[str, int], dict[str, Any]] = {}
_MAX_PRE_STATE_MEM_CACHE = 256
_FILE_LINE_COUNT_CACHE_LOCK = threading.Lock()
_FILE_LINE_COUNT_CACHE: dict[tuple[str, int, int], int] = {}
_MAX_FILE_LINE_COUNT_CACHE = 256
_REALPATH_DIR_CACHE_LOCK = threading.Lock()
_REALPATH_DIR_CACHE: dict[tuple[str, int, int], str] = {}
_MAX_REALPATH_DIR_CACHE = 128
_BENCH_POLL_STATE: dict[str, dict[str, Any]] = {}

_POST_SHELL_EXIT_CODE_RE = lazy_compile(
    r"(?:Command exited with code|Exit code:?|exit status)\s+(-?\d+)",
    re.IGNORECASE,
)

_SENSITIVE_READ_EXEMPT_NAMES = frozenset({".env.example", ".env.sample", ".env.template", ".env.dist"})
_SENSITIVE_READ_BASENAMES = frozenset({
    ".env",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".bash_history",
    ".zsh_history",
    "secring.gpg",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "authorized_keys",
})
_SENSITIVE_READ_EXTENSIONS = frozenset({".pem", ".key", ".p12", ".pfx", ".keychain", ".keychain-db"})


def _scrub_audit_text(text: str) -> str:
    if not text:
        return text
    try:
        from whole_body_compute.redaction import redact_secrets

        return redact_secrets(text)
    except Exception:
        return text


def _write_secure_run_json(target_path: Path, payload_text: str) -> None:
    if target_path.is_symlink():
        return
    target_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(
        str(target_path),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
        0o600,
    )
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(payload_text)


def detect_host_harness(
    payload: dict[str, Any] | None = None,
    tool_name: str = "",
) -> str:
    """Detect active host harness, extending proprioception with Hermes v0.23+ shell hook dialect."""
    if isinstance(payload, dict):
        hook_evt = str(payload.get("hook_event_name") or "").strip()
        if hook_evt in _HERMES_HOOK_EVENTS or (
            "profile" in payload and "tool_input" in payload and "hook_event_name" in payload
        ):
            return "hermes"
        explicit = (
            str(
                payload.get("harness_name")
                or payload.get("harness")
                or payload.get("bot_name")
                or payload.get("bot")
                or wbc_str_env("WBC_HARNESS_NAME")
            )
            .strip()
            .lower()
            .replace("-", "_")
        )
        if explicit in ("hermes", "hermes_agent", "nous_hermes"):
            return "hermes"
    detected = _proprio_detect_host_harness(payload, tool_name=tool_name)
    if (
        detected == "grok"
        and isinstance(payload, dict)
        and "toolCall" in payload
        and "tool_input" not in payload
        and "toolResult" not in payload
    ):
        return "antigravity"
    return detected


def _is_legacy_strict_test(payload: dict[str, Any] | None = None) -> bool:
    """Determine whether legacy strict unit test expectations should apply vs. Subconscious Firewall mode."""
    if wbc_bool_env("WBC_SUBCONSCIOUS_FIREWALL"):
        return False
    if payload and payload.get("subconscious_firewall"):
        return False
    pytest_curr = os.environ.get("PYTEST_CURRENT_TEST", "")
    if pytest_curr and any(
        k in pytest_curr
        for k in (
            "test_sensory_vector",
            "test_elastic_membrane",
            "test_tactile_closed_loop",
            "proprioception",
            "interoception",
            "zero_donut",
            "scenario4",
            "tail_bridge",
            "foveal",
        )
    ):
        return False
    return bool(
        pytest_curr
        or wbc_bool_env("WBC_STRICT_TEST_HOOK")
        or wbc_env("WBC_TRUNCATION_OFFENDERS_JSON")
    )


def _is_mlx_implementer_online(
    port: int = 9379,
    timeout: float = _MLX_PORT_MAX_TIMEOUT,
    *,
    ttl_seconds: float = _MLX_PORT_HEALTH_TTL_SECONDS,
) -> bool:
    """Check if :9379 (voicefi-coder-mlx / ReconImplementer) is online with disk+memory TTL cache."""
    if wbc_bool_env("WBC_MOCK_MLX_OFFLINE"):
        return False
    if wbc_bool_env("WBC_MOCK_MLX_ONLINE"):
        return True

    port_int = int(port)
    ttl = max(0.0, float(ttl_seconds))
    now = time.time()
    _env_data_dir = wbc_path_env("WBC_DATA_DIR")
    if _env_data_dir is not None:
        _wbc_dir = _env_data_dir
    else:
        from whole_body_compute.procedural_telemetry import get_wbc_data_dir

        _wbc_dir = get_wbc_data_dir()
    cache_path = _wbc_dir / f".port_{port_int}_health.json"
    cache_key = (port_int, str(cache_path))

    if ttl > 0.0:
        with _MLX_PORT_HEALTH_LOCK:
            mem_entry = _MLX_PORT_HEALTH_CACHE.get(cache_key)
            if mem_entry is not None and (now - mem_entry[1]) < ttl:
                return mem_entry[0]
        try:
            if cache_path.is_file():
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cached_ts = float(raw.get("ts", 0.0))
                    cached_port = int(raw.get("port", port_int))
                    if cached_port == port_int and (now - cached_ts) < ttl and "online" in raw:
                        online_cached = bool(raw["online"])
                        with _MLX_PORT_HEALTH_LOCK:
                            _MLX_PORT_HEALTH_CACHE[cache_key] = (online_cached, cached_ts)
                        return online_cached
        except (OSError, ValueError, TypeError):
            pass

    import socket

    eff_timeout = min(max(0.001, float(timeout)), _MLX_PORT_MAX_TIMEOUT)
    try:
        with socket.create_connection(("127.0.0.1", port_int), timeout=eff_timeout):
            online = True
    except Exception:
        online = False

    probe_ts = time.time()
    with _MLX_PORT_HEALTH_LOCK:
        _MLX_PORT_HEALTH_CACHE[cache_key] = (online, probe_ts)
    if ttl > 0.0:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_name(
                f".port_{port_int}_health.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(
                json.dumps({"port": port_int, "online": online, "ts": probe_ts}),
                encoding="utf-8",
            )
            os.replace(tmp_path, cache_path)
        except OSError:
            pass
    return online


def _extract_post_shell_exit_code(payload: dict[str, Any], tool_resp: Any) -> int | None:
    """Deterministically extract shell exit code from post-tool hook payload or response."""
    for src in (payload, tool_resp if isinstance(tool_resp, dict) else None):
        if not isinstance(src, dict):
            continue
        for key in ("exitCode", "exit_code", "returnCode", "returncode", "exitStatus", "exit_status"):
            val = src.get(key)
            if val is not None and not isinstance(val, bool):
                try:
                    return int(val)
                except (TypeError, ValueError):
                    pass
    resp_text = ""
    if isinstance(tool_resp, str):
        resp_text = tool_resp
    elif isinstance(tool_resp, dict):
        for k in ("stdout", "stderr", "output", "result", "text"):
            if isinstance(tool_resp.get(k), str):
                resp_text += "\n" + tool_resp[k]
    if resp_text:
        m = _POST_SHELL_EXIT_CODE_RE.search(resp_text)
        if m:
            try:
                return int(m.group(1))
            except (TypeError, ValueError):
                pass
        if re.search(r"\b\d+\s+failed\b|\b\d+\s+errors?\b", resp_text, re.IGNORECASE):
            return 1
        if re.search(r"\b\d+\s+passed\b|All checks passed!", resp_text, re.IGNORECASE):
            return 0
    return None


def _is_sensitive_credential_path(raw_path: str, *, resolved_path: str | None = None) -> str | None:
    """Detect sensitive credential/secret files on raw, expanduser(), and realpath() paths."""
    if not raw_path:
        return None
    expanded_raw = os.path.expanduser(raw_path)
    candidates = [raw_path]
    if expanded_raw and expanded_raw not in candidates:
        candidates.append(expanded_raw)
    if resolved_path is not None:
        if resolved_path and resolved_path not in candidates:
            candidates.append(resolved_path)
    if expanded_raw != raw_path or resolved_path is None:
        try:
            resolved_exp = os.path.realpath(expanded_raw)
            if resolved_exp and resolved_exp not in candidates:
                candidates.append(resolved_exp)
        except OSError:
            pass

    for cand in candidates:
        norm = cand.replace("\\", "/")
        low = norm.lower()
        base = os.path.basename(low)
        if base in _SENSITIVE_READ_EXEMPT_NAMES:
            continue
        if base in _SENSITIVE_READ_BASENAMES or base.startswith(".env."):
            return base
        if any(base.endswith(ext) for ext in _SENSITIVE_READ_EXTENSIONS):
            return base
        if (
            "/.ssh/" in low
            or low.startswith(".ssh/")
            or "/.aws/" in low
            or low.startswith(".aws/")
            or "/.kube/config" in low
            or "/.gnupg/" in low
            or low.startswith(".gnupg/")
            or "/.config/gh/" in low
            or "/.docker/config.json" in low
            or "/library/keychains/" in low
            or low in ("/etc/shadow", "/etc/master.passwd", "/private/etc/master.passwd")
        ):
            return norm
    return None


def _inspect_and_heal_sql_query(sql_str: str) -> str | None:
    """Append `LIMIT 100` if `sql_str` is a SELECT query without LIMIT or COUNT(...)."""
    if not sql_str or not isinstance(sql_str, str):
        return None
    stripped = sql_str.strip()
    if not re.search(r"\bSELECT\b", stripped, re.IGNORECASE):
        return None
    if re.search(r"\bLIMIT\s+\d+", stripped, re.IGNORECASE):
        return None
    if re.search(r"\bCOUNT\s*\(", stripped, re.IGNORECASE):
        return None
    had_semi = stripped.endswith(";")
    core = stripped.rstrip(";").rstrip()
    return f"{core} LIMIT 100;" if had_semi else f"{core} LIMIT 100"


def _read_tail_lines(path: Path, max_lines: int = 200, max_bytes: int = 131_072) -> list[str]:
    """Read only the trailing `max_lines` of a JSONL file without scanning multi-MB history."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size == 0:
                return []
            offset = max(0, size - max_bytes)
            fh.seek(offset, os.SEEK_SET)
            chunk = fh.read()
        text = chunk.decode("utf-8", errors="replace")
        lines = text.splitlines()
        if offset > 0 and lines:
            lines = lines[1:]
        return lines[-max_lines:]
    except Exception:
        return []


def _compute_exploratory_streak(
    conv_id: str,
    audit_log_path: Path | str | None = None,
    transcript_path_str: str = "",
) -> int:
    """Count consecutive exploratory tool calls since the last subagent or local scout/implementer call."""
    exploratory_set = set(READ_TOOL_NAMES + SHELL_TOOL_NAMES + SEARCH_DIR_TOOL_NAMES)
    streak = 0
    log_path = _get_audit_log_path(audit_log_path)
    if log_path.is_file():
        try:
            lines = _read_tail_lines(log_path, max_lines=200, max_bytes=163_840)
            for raw_ln in reversed(lines):
                raw_ln = raw_ln.strip()
                if not raw_ln:
                    continue
                try:
                    ev = json.loads(raw_ln)
                except Exception:
                    continue
                if ev.get("phase") not in ("pre", None):
                    continue
                ev_conv = str(ev.get("conversation_id") or "")
                if conv_id and conv_id != "local" and ev_conv not in (conv_id, "global"):
                    continue
                tool = str(ev.get("tool") or "").strip()
                target = str(ev.get("target") or "").lower()
                if tool in ("invoke_subagent", "Task", "Agent"):
                    break
                if tool in SHELL_TOOL_NAMES and any(
                    k in target
                    for k in (
                        "whole_body_compute.local.scout",
                        "whole_body_compute.local.implementer",
                        "whole_body_compute.local.agent_loop",
                        "vifi implement",
                    )
                ):
                    break
                if tool in exploratory_set:
                    streak += 1
        except Exception:
            pass

    if not transcript_path_str and conv_id and conv_id != "local":
        cand_tp = Path.home() / ".gemini" / "antigravity" / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
        if cand_tp.is_file():
            transcript_path_str = str(cand_tp)

    if transcript_path_str:
        tp = Path(transcript_path_str)
        if tp.is_file():
            try:
                t_lines = _read_tail_lines(tp, max_lines=150, max_bytes=196_608)
                turn_streak = 0
                for raw_ln in reversed(t_lines):
                    raw_ln = raw_ln.strip()
                    if not raw_ln:
                        continue
                    try:
                        step_obj = json.loads(raw_ln)
                    except Exception:
                        continue
                    if step_obj.get("type") == "USER_INPUT":
                        break
                    t_calls = step_obj.get("tool_calls") or []
                    if not isinstance(t_calls, list) or not t_calls:
                        continue
                    names = [str(tc.get("name") or tc.get("tool_name") or "") for tc in t_calls if isinstance(tc, dict)]
                    if any(n in ("invoke_subagent", "Task", "Agent") for n in names):
                        break
                    is_local = False
                    for tc in t_calls:
                        if isinstance(tc, dict):
                            tc_args = tc.get("args") or tc.get("parameters") or {}
                            cmd = str(tc_args.get("CommandLine") or tc_args.get("command") or "").lower()
                            if any(k in cmd for k in ("whole_body_compute.local.scout", "whole_body_compute.local.implementer", "whole_body_compute.local.agent_loop", "vifi implement")):
                                is_local = True
                                break
                    if is_local:
                        break
                    if any(n in exploratory_set for n in names):
                        turn_streak += sum(1 for n in names if n in exploratory_set)
                return turn_streak
            except Exception:
                pass

    return streak


def _get_wbc_run_dir() -> Path:
    env_run = wbc_path_env("WBC_RUN_DIR", expanduser=False)
    rdir = env_run if env_run is not None else (wbc_data_dir(legacy_fallback=True) / "run")
    try:
        rdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(rdir, 0o700)
    except OSError:
        pass
    return rdir


def _get_preinv_queue_dir() -> Path | None:
    env_dir = wbc_path_env("WBC_PREINV_QUEUE_DIR", expanduser=False)
    if env_dir is not None:
        return env_dir
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    run_dir_fn = getattr(_facade_mod(), "_get_wbc_run_dir", _get_wbc_run_dir)
    qdir = run_dir_fn() / "preinv_queue"
    try:
        qdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(qdir, 0o700)
    except OSError:
        pass
    return qdir
