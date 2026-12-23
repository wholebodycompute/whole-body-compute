# ruff: noqa: BLE001, S110
"""Direct Chrome DevTools Protocol (CDP) file upload (`DOM.setFileInputFiles` / `Page.setInterceptFileChooserDialog`).

Bypasses macOS `NSOpenPanel` and `Cmd+Shift+G` for Chrome/Chromium so file uploads complete
in <50ms with zero focus stealing and zero collision with Chrome's Find bar or Spotlight.
"""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import struct
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from whole_body_compute.core.env import wbc_str_env

from .models import logger

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_CDP_PORTS: tuple[int, ...] = (9222, 9223, 9229)

_DEVTOOLS_ACTIVE_PORT_PATHS: dict[str, tuple[str, ...]] = {
    "Google Chrome": (
        "~/Library/Application Support/Google/Chrome/DevToolsActivePort",
        "~/Library/Application Support/Google/Chrome Canary/DevToolsActivePort",
    ),
    "Brave Browser": (
        "~/Library/Application Support/BraveSoftware/Brave-Browser/DevToolsActivePort",
    ),
    "Microsoft Edge": (
        "~/Library/Application Support/Microsoft Edge/DevToolsActivePort",
    ),
    "Vivaldi": (
        "~/Library/Application Support/Vivaldi/DevToolsActivePort",
    ),
    "Chromium": (
        "~/Library/Application Support/Chromium/DevToolsActivePort",
    ),
}


def _strip_browser_suffix(window_title: str | None) -> str:
    raw = (window_title or "").strip()
    return re.sub(
        r"\s*(?:-|\u2013|\u2014)\s*(Google Chrome|Brave|Microsoft Edge|Vivaldi|Chromium).*$",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()


def _parse_devtools_active_port(path: Path) -> int | None:
    try:
        if not path.is_file():
            return None
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if not lines:
            return None
        port = int(lines[0].strip())
        if 1024 <= port <= 65535:
            return port
    except Exception:
        pass
    return None


def _candidate_cdp_endpoints(app_name: str | None = None, cdp_url: str | None = None) -> list[str]:
    """Return ordered list of loopback CDP HTTP base URLs to probe."""
    endpoints: list[str] = []
    seen: set[str] = set()

    def _add(url: str) -> None:
        cleaned = url.strip().rstrip("/")
        if not cleaned:
            return
        parsed = urllib.parse.urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS:
            return
        if cleaned not in seen:
            seen.add(cleaned)
            endpoints.append(cleaned)

    if cdp_url:
        _add(cdp_url)

    env_url = wbc_str_env("WBC_CHROME_CDP_URL", strip=True)
    if env_url:
        _add(env_url)

    env_port = wbc_str_env("WBC_CHROME_CDP_PORT", strip=True)
    if env_port and env_port.isdigit():
        _add(f"http://127.0.0.1:{int(env_port)}")

    # Check Chrome's DevToolsActivePort file for the requested browser first, then others
    ordered_apps: list[str] = []
    if app_name and app_name in _DEVTOOLS_ACTIVE_PORT_PATHS:
        ordered_apps.append(app_name)
    for k in _DEVTOOLS_ACTIVE_PORT_PATHS:
        if k not in ordered_apps:
            ordered_apps.append(k)

    for browser in ordered_apps:
        for raw_p in _DEVTOOLS_ACTIVE_PORT_PATHS[browser]:
            port = _parse_devtools_active_port(Path(raw_p).expanduser())
            if port is not None:
                _add(f"http://127.0.0.1:{port}")

    for port in _DEFAULT_CDP_PORTS:
        _add(f"http://127.0.0.1:{port}")

    return endpoints


def _fetch_cdp_targets(base_url: str, timeout_sec: float = 0.25) -> list[dict[str, Any]]:
    """Query `/json/list` on a loopback CDP endpoint."""
    parsed = urllib.parse.urlparse(base_url)
    if (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS:
        return []
    for path in ("/json/list", "/json"):
        req = urllib.request.Request(f"{base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read(512 * 1024)
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except Exception as exc:
            logger.debug("CDP target probe %s%s failed: %s", base_url, path, exc)
            continue
    return []


def discover_chrome_cdp_target(
    *,
    window_title: str | None = None,
    app_name: str | None = None,
    cdp_url: str | None = None,
    timeout_sec: float = 0.25,
) -> dict[str, Any] | None:
    """Find the best matching Chrome/Chromium CDP page target with a `webSocketDebuggerUrl`."""
    title_q = _strip_browser_suffix(window_title).lower()
    for base_url in _candidate_cdp_endpoints(app_name=app_name, cdp_url=cdp_url):
        targets = _fetch_cdp_targets(base_url, timeout_sec=timeout_sec)
        page_targets = [
            t
            for t in targets
            if t.get("type") == "page"
            and isinstance(t.get("webSocketDebuggerUrl"), str)
            and t["webSocketDebuggerUrl"].startswith("ws://")
            and not str(t.get("url") or "").startswith(("devtools://", "chrome-extension://"))
        ]
        if not page_targets:
            continue

        if title_q:
            # Exact title match first
            for t in page_targets:
                if str(t.get("title") or "").strip().lower() == title_q:
                    return t
            # Substring match on title or URL
            for t in page_targets:
                t_title = str(t.get("title") or "").lower()
                t_url = str(t.get("url") or "").lower()
                if title_q in t_title or title_q in t_url:
                    return t

        return page_targets[0]
    return None


class _CDPSession:
    """Minimal synchronous RFC 6455 WebSocket client for loopback Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout_sec: float = 1.5) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        if parsed.scheme != "ws":
            raise ValueError(f"Unsupported CDP WebSocket scheme: {parsed.scheme}")
        host = parsed.hostname or ""
        if host.lower() not in _LOOPBACK_HOSTS:
            raise ValueError(f"Refusing non-loopback CDP host: {host}")
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self._sock = socket.create_connection((host, port), timeout=timeout_sec)
        self._sock.settimeout(timeout_sec)
        self._buf = bytearray()
        self._next_id = 0
        self._events: list[dict[str, Any]] = []
        self._handshake(host, port, path)

    def _handshake(self, host: str, port: int, path: str) -> None:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        self._sock.sendall(req.encode("ascii"))
        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP WebSocket closed during handshake")
            self._buf.extend(chunk)
            if len(self._buf) > 65536:
                raise ConnectionError("CDP WebSocket handshake header too large")
        sep = self._buf.index(b"\r\n\r\n")
        header_block = bytes(self._buf[:sep]).decode("latin-1", errors="ignore")
        del self._buf[: sep + 4]
        status_line = header_block.splitlines()[0] if header_block else ""
        if " 101 " not in status_line:
            raise ConnectionError(f"CDP WebSocket upgrade failed: {status_line}")

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("CDP WebSocket closed unexpectedly")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, payload: bytes, opcode: int = 0x1) -> None:
        mask = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> dict[str, Any]:
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask_key = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length)
            if masked:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                raise ConnectionError("CDP WebSocket closed by peer")
            if opcode == 0x9:  # Ping -> Pong
                self._send_frame(payload, opcode=0xA)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode in (0x1, 0x2, 0x0):
                fragments.append(payload)
                if fin:
                    raw = b"".join(fragments)
                    return json.loads(raw.decode("utf-8", errors="ignore"))

    def send(self, method: str, params: dict[str, Any] | None = None, timeout_sec: float | None = None) -> dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        body = {"id": req_id, "method": method, "params": params or {}}
        if timeout_sec is not None:
            self._sock.settimeout(timeout_sec)
        self._send_frame(json.dumps(body).encode("utf-8"))

        deadline = time.perf_counter() + (timeout_sec or 1.5)
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError(f"CDP command '{method}' timed out")
            self._sock.settimeout(remaining)
            msg = self._recv_message()
            if msg.get("id") == req_id:
                if "error" in msg:
                    err = msg["error"]
                    raise RuntimeError(f"CDP {method} error: {err.get('message', err)}")
                return dict(msg.get("result") or {})
            if "method" in msg:
                self._events.append(msg)

    def wait_for_event(self, event_name: str, timeout_sec: float = 1.5) -> dict[str, Any] | None:
        for idx, ev in enumerate(self._events):
            if ev.get("method") == event_name:
                self._events.pop(idx)
                return dict(ev.get("params") or {})

        deadline = time.perf_counter() + timeout_sec
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return None
            self._sock.settimeout(remaining)
            try:
                msg = self._recv_message()
            except TimeoutError:
                return None
            if msg.get("method") == event_name:
                return dict(msg.get("params") or {})
            if "method" in msg:
                self._events.append(msg)

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


_FIND_FILE_INPUT_JS = """(function(){
  function collectInputs(root, out){
    if(!root) return;
    const inputs = root.querySelectorAll ? root.querySelectorAll('input[type="file"]') : [];
    for(const el of inputs){ out.push(el); }
    const all = root.querySelectorAll ? root.querySelectorAll('*') : [];
    for(const el of all){
      if(el.shadowRoot){ collectInputs(el.shadowRoot, out); }
    }
  }
  const allInputs = [];
  collectInputs(document, allInputs);
  if(!allInputs.length) return null;
  // Prefer file input inside an open dialog/modal, then visible/connected inputs, else last input
  const inModal = allInputs.filter(el => el.closest && el.closest('[role="dialog"],dialog,[aria-modal="true"]'));
  const pool = inModal.length ? inModal : allInputs;
  for(let i = pool.length - 1; i >= 0; i--){
    const el = pool[i];
    const r = el.getBoundingClientRect();
    if(r.width > 0 && r.height > 0) return el;
  }
  return pool[pool.length - 1];
})()"""


def _locate_file_input_node_id(session: _CDPSession) -> int | None:
    """Locate the active `<input type="file">` nodeId via Runtime (piercing shadow DOM) or DOM.querySelectorAll."""
    # 1. Runtime evaluation (handles open shadow roots + prioritizes open modal dialogs)
    try:
        eval_res = session.send(
            "Runtime.evaluate",
            {
                "expression": _FIND_FILE_INPUT_JS,
                "returnByValue": False,
            },
        )
        remote_obj = eval_res.get("result") or {}
        object_id = remote_obj.get("objectId")
        if object_id:
            req_node = session.send("DOM.requestNode", {"objectId": object_id})
            node_id = int(req_node.get("nodeId") or 0)
            if node_id > 0:
                return node_id
    except Exception as exc:
        logger.debug("CDP Runtime file-input lookup skipped: %s", exc)

    # 2. Fallback: DOM.getDocument(pierce=True) + DOM.querySelectorAll
    try:
        doc = session.send("DOM.getDocument", {"depth": -1, "pierce": True})
        root_id = int((doc.get("root") or {}).get("nodeId") or 0)
        if root_id > 0:
            q_res = session.send(
                "DOM.querySelectorAll",
                {"nodeId": root_id, "selector": 'input[type="file"]'},
            )
            node_ids = [int(n) for n in (q_res.get("nodeIds") or []) if int(n) > 0]
            if node_ids:
                return node_ids[-1]
    except Exception as exc:
        logger.debug("CDP DOM.querySelectorAll file-input lookup failed: %s", exc)

    return None


def cdp_attach_file(
    file_path: str,
    *,
    window_title: str | None = None,
    app_name: str | None = None,
    trigger_fn: Callable[[], Any] | None = None,
    cdp_url: str | None = None,
    timeout_sec: float = 1.5,
) -> dict[str, Any]:
    """
    Attach a local file directly to a Chrome/Chromium tab via CDP without opening macOS `NSOpenPanel`.

    Strategy:
      1. If `trigger_fn` is NOT provided, locate the active `<input type="file">` via
         `DOM.getDocument` / `DOM.querySelectorAll` / `Runtime.evaluate` and call `DOM.setFileInputFiles`.
      2. If `trigger_fn` IS provided (or no `<input type="file">` exists yet in the DOM), arm
         `Page.setInterceptFileChooserDialog(enabled=True)`, invoke `trigger_fn()`, await
         `Page.fileChooserOpened`, and inject via `DOM.setFileInputFiles(backendNodeId=...)`.
    """
    t0 = time.perf_counter()
    target = discover_chrome_cdp_target(
        window_title=window_title,
        app_name=app_name,
        cdp_url=cdp_url,
        timeout_sec=min(0.25, timeout_sec),
    )
    if target is None:
        return {
            "ok": False,
            "reason": "cdp_unavailable",
            "error": (
                "Chrome DevTools Protocol (CDP) endpoint not reachable on localhost. "
                "Launch Chrome with `--remote-debugging-port=9222` (or set WBC_CHROME_CDP_PORT) "
                "for <50ms zero-focus-steal file uploads without NSOpenPanel."
            ),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Security blindfold: refuse sensitive origins even over CDP
    from whole_body_compute.integrations.ambient_discovery import AmbientPrivacyGuard

    t_title = str(target.get("title") or "")
    t_url = str(target.get("url") or "")
    sens_hit, sens_reason = AmbientPrivacyGuard.is_sensitive_origin(window_title=t_title, url=t_url)
    if sens_hit:
        return {
            "ok": False,
            "security_blocked": True,
            "reason": "blocked_sensitive_origin",
            "error": f"Security violation: {sens_reason}",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ws_url = str(target["webSocketDebuggerUrl"])
    try:
        with _CDPSession(ws_url, timeout_sec=timeout_sec) as session:
            session.send("DOM.enable")

            # Strategy 1: Direct DOM.setFileInputFiles on existing <input type="file">
            if trigger_fn is None:
                node_id = _locate_file_input_node_id(session)
                if node_id is not None:
                    session.send("DOM.setFileInputFiles", {"nodeId": node_id, "files": [file_path]})
                    return {
                        "ok": True,
                        "method": "cdp_dom_setFileInputFiles",
                        "node_id": node_id,
                        "target_title": t_title,
                        "target_url": t_url,
                        "cursor_moved": False,
                        "focus_stolen": False,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                return {
                    "ok": False,
                    "reason": "no_file_input_found",
                    "target_title": t_title,
                    "target_url": t_url,
                    "error": (
                        "No `<input type=\"file\">` found in active Chrome tab DOM. "
                        "Pass `--click <upload_button>` alongside `--attach <path>` to intercept the file chooser via CDP."
                    ),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            # Strategy 2: Intercept file chooser before clicking trigger, or fall back to direct input
            session.send("Page.enable")
            session.send("Page.setInterceptFileChooserDialog", {"enabled": True})
            try:
                trigger_fn()
                ev = session.wait_for_event("Page.fileChooserOpened", timeout_sec=timeout_sec)
                if ev and ev.get("backendNodeId"):
                    backend_node_id = int(ev["backendNodeId"])
                    session.send(
                        "DOM.setFileInputFiles",
                        {"backendNodeId": backend_node_id, "files": [file_path]},
                    )
                    return {
                        "ok": True,
                        "method": "cdp_file_chooser_intercept",
                        "backend_node_id": backend_node_id,
                        "target_title": t_title,
                        "target_url": t_url,
                        "cursor_moved": False,
                        "focus_stolen": False,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }

                # If clicking the trigger revealed an <input type="file"> without opening chooser
                node_id = _locate_file_input_node_id(session)
                if node_id is not None:
                    session.send("DOM.setFileInputFiles", {"nodeId": node_id, "files": [file_path]})
                    return {
                        "ok": True,
                        "method": "cdp_dom_setFileInputFiles",
                        "node_id": node_id,
                        "target_title": t_title,
                        "target_url": t_url,
                        "cursor_moved": False,
                        "focus_stolen": False,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }

                return {
                    "ok": False,
                    "reason": "file_chooser_not_opened",
                    "target_title": t_title,
                    "target_url": t_url,
                    "error": "CDP file chooser interception timed out and no `<input type=\"file\">` was found",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            finally:
                try:
                    session.send("Page.setInterceptFileChooserDialog", {"enabled": False}, timeout_sec=0.3)
                except Exception:
                    pass
    except Exception as exc:
        return {
            "ok": False,
            "reason": "cdp_error",
            "error": f"CDP file upload failed: {exc}",
            "target_title": t_title,
            "target_url": t_url,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
