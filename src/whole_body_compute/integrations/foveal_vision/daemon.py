# ruff: noqa: BLE001, S110
"""Unix domain socket IPC (`foveal.sock`), HMAC caller authentication, and daemon runner."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import socket
import time
from typing import Any

from whole_body_compute.core.env import wbc_env, wbc_path_env
from whole_body_compute.procedural_telemetry import get_wbc_data_dir

from .models import (
    _FOVEAL_ACT_BIND_KEYS,
    _FOVEAL_DAEMON_LOCAL,
    _INITIAL_FOVEAL_SOCKET_PATH,
    FOVEAL_SOCKET_PATH,
    FovealWindowSnapshot,
    _facade_attr,
    logger,
)


def _resolve_foveal_socket_path() -> str:
    cur_sock = _facade_attr("FOVEAL_SOCKET_PATH", FOVEAL_SOCKET_PATH)
    init_sock = _facade_attr("_INITIAL_FOVEAL_SOCKET_PATH", _INITIAL_FOVEAL_SOCKET_PATH)
    if cur_sock != init_sock:
        return cur_sock
    env_sock = wbc_path_env("WBC_FOVEAL_SOCKET_PATH")
    if env_sock is not None:
        return str(env_sock)
    from whole_body_compute.core.env import wbc_is_testing

    if wbc_is_testing(include_pytest=True) and wbc_env("WBC_DATA_DIR", strip=True) is None:
        return ""
    data_dir_fn = _facade_attr("get_wbc_data_dir", get_wbc_data_dir)
    return str(data_dir_fn() / "foveal.sock")


def _resolve_foveal_token_path(sock_path: str) -> str:
    env_tok = wbc_path_env("WBC_FOVEAL_TOKEN_PATH")
    if env_tok is not None:
        return str(env_tok)
    if sock_path.endswith(".sock"):
        return sock_path[:-5] + ".token"
    return sock_path + ".token"


def _compute_foveal_op_bind(req: dict[str, Any], method_override: str | None = None) -> str:
    op_str = method_override or (req.get("op") if isinstance(req.get("op"), str) else None) or "snapshot"
    app_str = req.get("app_name") if isinstance(req.get("app_name"), str) else ""
    raw_pid = req.get("pid")
    pid_str = str(int(raw_pid)) if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else ""
    act_parts = []
    for k in _FOVEAL_ACT_BIND_KEYS:
        val = req.get(k)
        if val is None:
            continue
        if isinstance(val, bool):
            if val:
                act_parts.append(f"{k}=true")
        elif isinstance(val, str):
            if val:
                act_parts.append(f"{k}={val}")
        elif isinstance(val, (int, float)):
            act_parts.append(f"{k}={val}")
        elif isinstance(val, (list, dict)):
            act_parts.append(f"{k}={json.dumps(val, separators=(',', ':'), sort_keys=True)}")
    return f"{op_str}:{app_str}:{pid_str}:{'|'.join(act_parts)}"


def _read_foveal_token_secret(sock_path: str) -> bytes | None:
    tok_path = _resolve_foveal_token_path(sock_path)
    try:
        st = os.lstat(tok_path)
        if st.st_uid != os.getuid() or (st.st_mode & 0o077) != 0:
            logger.warning("Refusing insecure foveal token file permissions/owner at %s", tok_path)
            return None
        with open(tok_path, "r", encoding="utf-8") as f:
            raw_hex = f.read().strip()
        if len(raw_hex) != 64:
            return None
        return bytes.fromhex(raw_hex)
    except Exception:
        return None


def _attach_foveal_socket_auth(payload: dict[str, Any], sock_path: str) -> dict[str, Any]:
    secret = _read_foveal_token_secret(sock_path)
    signed = dict(payload)
    if secret is None:
        return signed

    is_jsonrpc = signed.get("jsonrpc") == "2.0"
    if is_jsonrpc:
        params = dict(signed.get("params") or {})
        rpc_method = signed.get("method")
        method_override = (
            "status"
            if rpc_method in ("foveal.status", "foveal.ping", "vifi.ping")
            else ("ambient_status" if rpc_method == "foveal.ambient_status" else None)
        )
        op_bind = _compute_foveal_op_bind(params, method_override=method_override)
    else:
        params = signed
        op_bind = _compute_foveal_op_bind(params)

    caller_pid = os.getpid()
    ts_str = f"{time.time():.3f}"
    nonce = secrets.token_hex(16)
    canonical_msg = f"wbc-foveal-v1:{caller_pid}:{ts_str}:{nonce}:{op_bind}".encode()
    mac_hex = hmac.new(secret, canonical_msg, hashlib.sha256).hexdigest()
    auth_env = {
        "v": 1,
        "pid": caller_pid,
        "ts": ts_str,
        "nonce": nonce,
        "op_bind": op_bind,
        "hmac": mac_hex,
    }
    if is_jsonrpc:
        params["_auth"] = auth_env
        signed["params"] = params
    else:
        signed["_auth"] = auth_env
    return signed


def _is_safe_owner_unix_socket(sock_path: str) -> bool:
    """Verify `sock_path` is an actual Unix domain socket (never a symlink or regular file) owned by current UID."""
    if not sock_path:
        return False
    try:
        import stat as stat_mod

        st = os.lstat(sock_path)
        if stat_mod.S_ISLNK(st.st_mode) or not stat_mod.S_ISSOCK(st.st_mode):
            return False
        return not (hasattr(os, "getuid") and st.st_uid != os.getuid())
    except OSError:
        return False


def _sanitize_foveal_daemon_params(req: dict[str, Any], allowed_keys: set[str]) -> dict[str, Any]:
    """Validate and bound parameters forwarded into `FovealVisionEngine.capture_snapshot` over `foveal.sock`."""
    safe: dict[str, Any] = {}
    for k, v in req.items():
        if k not in allowed_keys or v is None:
            continue
        if k == "pid":
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                safe["pid"] = v
        elif k == "max_elements":
            if isinstance(v, int) and not isinstance(v, bool):
                safe["max_elements"] = max(1, min(500, v))
        elif k in ("include_floating", "include_status_bar", "read_last", "submit", "allow_focus_steal", "no_cursor", "scroll_modal"):
            safe[k] = bool(v)
        elif k == "wait_reply":
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                safe["wait_reply"] = max(0.0, min(60.0, float(v)))
        elif k == "scroll_amount":
            if isinstance(v, int) and not isinstance(v, bool):
                safe["scroll_amount"] = max(1, min(100, v))
        elif k == "type_into":
            if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, str) for x in v):
                safe["type_into"] = (v[0][:512], v[1][:4096])
        elif k == "chain":
            if isinstance(v, (str, list)):
                safe["chain"] = v
        elif isinstance(v, str):
            safe[k] = v[:4096]
    return safe


def send_foveal_socket_request(payload: dict[str, Any], timeout_sec: float = 2.0) -> dict[str, Any] | None:
    """Try forwarding authenticated request to ~/.whole_body_compute/foveal.sock (`WBC Eyes.app`)."""
    sock_path = _resolve_foveal_socket_path()
    if not sock_path:
        return None
    if not _is_safe_owner_unix_socket(sock_path):
        cur_sock = _facade_attr("FOVEAL_SOCKET_PATH", FOVEAL_SOCKET_PATH)
        init_sock = _facade_attr("_INITIAL_FOVEAL_SOCKET_PATH", _INITIAL_FOVEAL_SOCKET_PATH)
        if (
            cur_sock == init_sock
            and wbc_env("WBC_DATA_DIR", strip=True) is None
            and wbc_env("WBC_FOVEAL_SOCKET_PATH", strip=True) is None
        ):
            legacy_sock = os.path.expanduser("~/.voicefi/foveal.sock")
            if _is_safe_owner_unix_socket(legacy_sock):
                sock_path = legacy_sock
            else:
                return None
        else:
            return None

    eff_timeout = timeout_sec
    if isinstance(payload.get("wait_reply"), (int, float)):
        eff_timeout = max(eff_timeout, float(payload["wait_reply"]) + 3.0)
    elif payload.get("chain"):
        eff_timeout = max(eff_timeout, 8.0)

    try:
        signed_payload = _attach_foveal_socket_auth(payload, sock_path)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(eff_timeout)
        s.connect(sock_path)
        data = json.dumps(signed_payload).encode("utf-8")
        s.sendall(data + b"\n")
        resp_bytes = b""
        while len(resp_bytes) < 2 * 1024 * 1024:
            chunk = s.recv(4096)
            if not chunk or not isinstance(chunk, (bytes, bytearray)):
                break
            resp_bytes += chunk
            if b"\n" in chunk:
                break
        s.close()
        return json.loads(resp_bytes.decode("utf-8"))
    except Exception as exc:
        logger.debug("Socket forward failed: %s", exc)
        return None


def try_socket_foveal_capture(
    engine_cls: Any,
    *,
    pid: int | None,
    app_name: str | None,
    window_title_query: str | None,
    max_elements: int,
    filter_query: str | None,
    click: str | None,
    click_label: str | None,
    role: str | None,
    click_xy: str | None,
    hover: str | None,
    right_click: str | None,
    double_click: str | None = None,
    attach: str | None,
    chain: Any,
    include_floating: bool,
    include_status_bar: bool,
    type_text: str | None,
    type_into: tuple[str, str] | None,
    paste_text: str | None,
    scroll: str | None,
    scroll_amount: int | None,
    scroll_target: str | None,
    scroll_modal: bool = False,
    hotkey: str | None = None,
    menu: str | None,
    submit: bool,
    wait_reply: float | None,
    read_last: bool,
    allow_focus_steal: bool,
    no_cursor: bool,
    record_telemetry: bool,
    t0: float,
) -> FovealWindowSnapshot | None:
    """Delegate capture/actuation to signed `WBC Eyes.app` over `foveal.sock` when available."""
    if pid is None and app_name:
        _resolved_pid, _, _ = engine_cls.resolve_target_app(app_name=app_name)
        if _resolved_pid and _resolved_pid > 0:
            pid = _resolved_pid
    sock_payload: dict[str, Any] = {
        "pid": pid,
        "app_name": app_name,
        "window_title_query": window_title_query,
        "max_elements": max_elements,
        "filter_query": filter_query,
        "click": click,
        "click_label": click_label,
        "role": role,
        "click_xy": click_xy,
        "hover": hover,
        "right_click": right_click,
        "double_click": double_click,
        "attach": attach,
        "chain": chain,
        "include_floating": include_floating,
        "include_status_bar": include_status_bar,
        "type_text": type_text,
        "type_into": list(type_into) if type_into is not None else None,
        "paste_text": paste_text,
        "scroll": scroll,
        "scroll_amount": scroll_amount,
        "scroll_target": scroll_target,
        "scroll_modal": scroll_modal,
        "hotkey": hotkey,
        "menu": menu,
        "submit": submit,
        "wait_reply": wait_reply,
        "read_last": read_last,
    }
    if allow_focus_steal:
        sock_payload["allow_focus_steal"] = True
    if no_cursor:
        sock_payload["no_cursor"] = True
    send_fn = _facade_attr("send_foveal_socket_request", send_foveal_socket_request)
    if scroll_modal or attach:
        status_resp = send_fn({"op": "status"}, timeout_sec=0.5)
        if isinstance(status_resp, dict) and (status_resp.get("kill_switch") or status_resp.get("paused")):
            err_msg = str(status_resp.get("error") or "WBC Eyes Kill Switch is active (Paused).")
            return FovealWindowSnapshot(
                app_name=app_name or "WBC Eyes",
                bundle_id="com.wholebodycompute.eyes",
                pid=pid or 0,
                window_title="[PAUSED_KILL_SWITCH]",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                headless_route=f"PAUSED: {err_msg}",
                actuation={"status": "error", "paused": True, "kill_switch": True, "error": err_msg},
            )
        return None
    sock_timeout = max(2.5, float(wait_reply) + 3.0) if wait_reply is not None else (8.0 if chain else 2.5)
    sock_resp = send_fn(sock_payload, timeout_sec=sock_timeout)
    if not isinstance(sock_resp, dict):
        return None
    if sock_resp.get("kill_switch") or sock_resp.get("paused"):
        err_msg = str(sock_resp.get("error") or "WBC Eyes Kill Switch is active (Paused).")
        return FovealWindowSnapshot(
            app_name=app_name or "WBC Eyes",
            bundle_id="com.wholebodycompute.eyes",
            pid=pid or 0,
            window_title="[PAUSED_KILL_SWITCH]",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            headless_route=f"PAUSED: {err_msg}",
            actuation={"status": "error", "paused": True, "kill_switch": True, "error": err_msg},
        )
    if sock_resp.get("status") != "error":
        snap_from_sock = FovealWindowSnapshot.from_dict(sock_resp)
        if record_telemetry:
            from .telemetry import _record_foveal_shield_telemetry

            rec_fn = _facade_attr("_record_foveal_shield_telemetry", _record_foveal_shield_telemetry)
            rec_fn(snap_from_sock)
        return snap_from_sock
    return None


def _write_foveal_daemon_token(socket_path: str) -> tuple[str, bytes]:
    tok_path = _resolve_foveal_token_path(socket_path)
    tok_dir = os.path.dirname(tok_path)
    if tok_dir:
        os.makedirs(tok_dir, mode=0o700, exist_ok=True)
    secret = secrets.token_bytes(32)
    tmp_path = f"{tok_path}.tmp.{os.getpid()}"
    try:
        os.remove(tmp_path)
    except OSError:
        pass
    fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (secret.hex() + "\n").encode("ascii"))
    finally:
        os.close(fd)
    os.replace(tmp_path, tok_path)
    os.chmod(tok_path, 0o600)
    return tok_path, secret


def _verify_python_daemon_hmac(
    req: dict[str, Any],
    secret: bytes,
    seen_nonces: dict[str, float],
) -> None:
    auth = req.get("_auth")
    if not isinstance(auth, dict):
        raise ValueError("Caller authentication failed: missing '_auth' HMAC token envelope.")  # noqa: TRY004
    claimed_pid = auth.get("pid")
    ts_raw = auth.get("ts")
    nonce = auth.get("nonce")
    claimed_bind = auth.get("op_bind")
    mac_hex = auth.get("hmac")
    if not isinstance(claimed_pid, int) or claimed_pid <= 0:
        raise ValueError("Caller authentication failed: invalid '_auth.pid'.")
    try:
        ts_val = float(str(ts_raw))
    except Exception as exc:
        raise ValueError("Caller authentication failed: malformed '_auth.ts'.") from exc
    now = time.time()
    if abs(now - ts_val) > 30.0:
        raise ValueError("Caller authentication failed: expired '_auth.ts'.")
    if not isinstance(nonce, str) or len(nonce) < 16:
        raise ValueError("Caller authentication failed: invalid '_auth.nonce'.")
    expected_bind = _compute_foveal_op_bind(req)
    if claimed_bind != expected_bind:
        raise ValueError("Caller authentication failed: op_bind mismatch.")
    if not isinstance(mac_hex, str) or len(mac_hex) != 64:
        raise ValueError("Caller authentication failed: invalid HMAC format.")
    msg = f"wbc-foveal-v1:{claimed_pid}:{ts_raw}:{nonce}:{expected_bind}".encode()
    expected_mac = hmac.new(secret, msg, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac_hex.lower(), expected_mac.lower()):
        raise ValueError("Caller authentication failed: invalid HMAC-SHA256 signature.")
    cutoff = now - 65.0
    if len(seen_nonces) >= 4096:
        for k, v in list(seen_nonces.items()):
            if v < cutoff:
                seen_nonces.pop(k, None)
    if nonce in seen_nonces and seen_nonces[nonce] >= cutoff:
        raise ValueError("Caller authentication failed: replayed '_auth.nonce' rejected.")
    seen_nonces[nonce] = now


_ALLOWED_DAEMON_KEYS: set[str] = {
    "pid",
    "app_name",
    "window_title_query",
    "max_elements",
    "filter_query",
    "click",
    "click_label",
    "role",
    "click_xy",
    "hover",
    "right_click",
    "double_click",
    "attach",
    "chain",
    "include_floating",
    "include_status_bar",
    "type_text",
    "type_into",
    "paste_text",
    "scroll",
    "scroll_amount",
    "scroll_target",
    "scroll_modal",
    "hotkey",
    "menu",
    "submit",
    "wait_reply",
    "read_last",
    "allow_focus_steal",
    "no_cursor",
}


def run_foveal_daemon(
    socket_path: str | None = None,
    enable_ambient_discovery: bool | None = None,
) -> None:
    """
    Run persistent Unix socket daemon for zero-coldstart foveal vision (<5ms)
    plus default-on passive `AmbientWorkflowObserver` workflow discovery.
    """
    import stat as stat_mod

    init_sock = _facade_attr("_INITIAL_FOVEAL_SOCKET_PATH", _INITIAL_FOVEAL_SOCKET_PATH)
    data_dir_fn = _facade_attr("get_wbc_data_dir", get_wbc_data_dir)
    socket_path = (
        socket_path
        if (socket_path and socket_path != init_sock)
        else str(wbc_path_env("WBC_FOVEAL_SOCKET_PATH") or (data_dir_fn() / "foveal.sock"))
    )
    sock_parent = os.path.dirname(socket_path)
    if sock_parent:
        if os.path.islink(sock_parent) and sock_parent not in ("/tmp", "/var"):
            raise RuntimeError(f"Refusing to bind foveal.sock inside symlinked parent directory: {sock_parent}")
        real_parent = os.path.realpath(sock_parent)
        os.makedirs(real_parent, mode=0o700, exist_ok=True)
        if real_parent not in ("/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"):
            try:
                os.chmod(real_parent, 0o700)
            except OSError:
                pass
    if os.path.lexists(socket_path):
        st_existing = os.lstat(socket_path)
        if not (stat_mod.S_ISSOCK(st_existing.st_mode) or stat_mod.S_ISLNK(st_existing.st_mode)):
            raise RuntimeError(f"Refusing to overwrite non-socket file at {socket_path}")
        try:
            os.unlink(socket_path)
        except OSError:
            pass

    ambient_controller = None
    try:
        from whole_body_compute.integrations.ambient_discovery import (
            get_global_ambient_discovery,
            is_ambient_discovery_enabled,
        )

        should_run_ambient = (
            is_ambient_discovery_enabled()
            if enable_ambient_discovery is None
            else bool(enable_ambient_discovery)
        )
        if should_run_ambient:
            ambient_controller = get_global_ambient_discovery()
            ambient_controller.start_background_discovery()
            print(
                f"🧪 AmbientWorkflowObserver active -> staging motifs to {ambient_controller.stager.candidates_dir}"
            )
    except Exception as exc:
        logger.debug("AmbientWorkflowObserver startup notice: %s", exc)

    token_path, token_secret = _write_foveal_daemon_token(socket_path)
    seen_nonces: dict[str, float] = {}

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    try:
        server.bind(socket_path)
    finally:
        os.umask(old_umask)
    server.listen(5)
    logger.info("Foveal vision daemon listening on %s", socket_path)
    print(f"📡 Foveal Vision Daemon listening on {socket_path} (sub-5ms hot reflexes)")

    _FOVEAL_DAEMON_LOCAL.in_daemon = True
    try:
        while True:
            conn, _ = server.accept()
            try:
                data = b""
                while len(data) < 65536:
                    ch = conn.recv(4096)
                    if not ch:
                        break
                    data += ch
                    if b"\n" in ch:
                        break
                if len(data) >= 65536 and b"\n" not in data:
                    raise ValueError("Socket request exceeded 64 KiB limit")
                if data:
                    req = json.loads(data.decode("utf-8"))
                    if not isinstance(req, dict):
                        raise ValueError("Request must be a JSON object")
                    if req.get("op") == "ambient_status":
                        resp = {
                            "status": "ok",
                            "ambient_observer_running": bool(
                                ambient_controller and ambient_controller.observer.is_running
                            ),
                            "events_buffered": len(ambient_controller.observer.events)
                            if ambient_controller
                            else 0,
                            "staged_in_session": len(ambient_controller.stager.list_candidates())
                            if ambient_controller
                            else 0,
                        }
                    elif req.get("op") in ("status", "eyes_helper_status", "ping"):
                        _verify_python_daemon_hmac(req, token_secret, seen_nonces)
                        resp = {
                            "status": "ok",
                            "pong": True,
                            "provider": "python_foveal_daemon",
                            "pid": os.getpid(),
                            "paused": False,
                            "kill_switch": False,
                        }
                    else:
                        _verify_python_daemon_hmac(req, token_secret, seen_nonces)
                        safe_req = _sanitize_foveal_daemon_params(req, _ALLOWED_DAEMON_KEYS)
                        engine_cls = _facade_attr("FovealVisionEngine", None)
                        if engine_cls is None:
                            from .engine import FovealVisionEngine as engine_cls
                        snap = engine_cls.capture_snapshot(_skip_socket=True, **safe_req)
                        resp = snap.to_dict()
                    conn.sendall(json.dumps(resp).encode("utf-8") + b"\n")
            except Exception as exc:
                err_resp = {"status": "error", "error": str(exc)}
                conn.sendall(json.dumps(err_resp).encode("utf-8") + b"\n")
            finally:
                conn.close()
    finally:
        _FOVEAL_DAEMON_LOCAL.in_daemon = False
        if ambient_controller is not None:
            try:
                ambient_controller.stop_background_discovery()
            except Exception:
                pass
        server.close()
        for cleanup_p in (socket_path, token_path):
            if os.path.exists(cleanup_p):
                try:
                    os.remove(cleanup_p)
                except Exception:
                    pass
