"""Loopback HTTP/aiohttp DNS-rebinding & Origin guards, servers, and health helpers."""

from __future__ import annotations

import contextlib
import json
import socket
import threading
from collections.abc import Callable, Iterable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

__all__ = [
    "LOOPBACK_HOSTS", "LoopbackJSONRequestHandler", "LoopbackThreadingHTTPServer",
    "build_health_payload", "close_http_server", "extract_host_only",
    "is_loopback_host", "is_loopback_origin", "make_aiohttp_health_handler",
    "make_aiohttp_loopback_middleware", "validate_loopback_headers",
]


def extract_host_only(host_header: str) -> str:
    """Extract lowercase hostname/IP without port from an HTTP `Host` header or bind host."""
    h = host_header.strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        if end == -1:
            return h
        rest = h[end + 1 :]
        if rest == "" or (rest.startswith(":") and (rest[1:] == "" or rest[1:].isdigit())):
            return h[1:end]
        return h
    if h.count(":") == 1:
        host_part, port_part = h.split(":", 1)
        return host_part if (port_part == "" or port_part.isdigit()) else h
    return h


def is_loopback_host(host_header: str, *, extra_allowed_hosts: Iterable[str] = ()) -> bool:
    """Return True if `host_header` resolves to a loopback host (or `extra_allowed_hosts`)."""
    host_only = extract_host_only(host_header)
    if not host_only:
        return False
    if host_only in LOOPBACK_HOSTS:
        return True
    return host_only in {extract_host_only(h) for h in extra_allowed_hosts if h and h.strip()}


def is_loopback_origin(origin: str) -> bool:
    """Return True if `origin` is an `http://` or `https://` loopback URL."""
    raw = origin.strip()
    if not raw:
        return False
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or parsed.username is not None or parsed.password is not None:
        return False
    return (parsed.hostname or "").lower() in LOOPBACK_HOSTS


def _get_header(headers: Mapping[str, str], name: str) -> str | None:
    if (val := headers.get(name)) is not None:
        return val
    low = name.lower()
    if (lval := headers.get(low)) is not None:
        return lval
    return next((v for k, v in headers.items() if k.lower() == low), None)


def validate_loopback_headers(
    headers: Mapping[str, str], *, path: str = "/", allow_missing_host: bool = True,
    allow_loopback_origin: bool = False,
    origin_validator: Callable[[str, str], tuple[bool, str]] | None = None,
    extra_allowed_hosts: Iterable[str] = (), check_sec_fetch_site: bool = False,
) -> tuple[bool, int, str]:
    """Validate `Host`, `Origin`, and optional `Sec-Fetch-Site` headers for loopback services."""
    host_hdr = _get_header(headers, "Host")
    if host_hdr is not None and host_hdr.strip() != "":
        host_only = extract_host_only(host_hdr)
        allowed = LOOPBACK_HOSTS | {extract_host_only(h) for h in extra_allowed_hosts if h and h.strip()}
        if host_only not in allowed:
            return (False, 403, f"Forbidden Host header: {host_only}")
    elif not allow_missing_host:
        return (False, 403, "Missing Host header")

    origin_hdr = _get_header(headers, "Origin")
    if origin_hdr is not None and origin_hdr.strip() != "":
        origin = origin_hdr.strip()
        if origin_validator is not None:
            ok, reason = origin_validator(origin, path)
            if not ok:
                return (False, 403, reason or "Forbidden Origin")
        elif not (allow_loopback_origin and is_loopback_origin(origin)):
            return (False, 403, "Browser cross-origin requests forbidden")

    if check_sec_fetch_site:
        sfs = (_get_header(headers, "Sec-Fetch-Site") or "").strip().lower()
        if sfs in ("cross-site", "same-site"):
            return (False, 403, "Browser fetch requests forbidden")
    return (True, 200, "ok")


def build_health_payload(service: str, *, status: str = "ok", **extra: Any) -> dict[str, Any]:
    """Construct a standardized JSON health payload."""
    return {"status": status, "service": service, **extra}


class LoopbackThreadingHTTPServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` refusing non-loopback binds unless `allow_non_loopback=True`."""

    allow_reuse_address = True
    daemon_threads = True
    _wbc_serving: bool = False

    def __init__(
        self, server_address: tuple[str, int], RequestHandlerClass: Any,
        bind_and_activate: bool = True, *, allow_non_loopback: bool = False,
    ) -> None:
        host_only = extract_host_only(str(server_address[0]))
        if not allow_non_loopback and host_only not in LOOPBACK_HOSTS:
            raise ValueError(f"Refusing non-loopback bind address: {server_address[0]!r}")
        if ":" in host_only:
            self.address_family = socket.AF_INET6
        super().__init__(server_address, RequestHandlerClass, bind_and_activate=bind_and_activate)

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        self._wbc_serving = True
        try:
            super().serve_forever(poll_interval=poll_interval)
        finally:
            self._wbc_serving = False

    def shutdown_and_close(self) -> None:
        if self._wbc_serving:
            with contextlib.suppress(Exception):
                self.shutdown()
        with contextlib.suppress(Exception):
            self.server_close()


def close_http_server(server: Any) -> None:
    """Safely tear down an HTTP server and close its socket without deadlocking or leaking FDs."""
    if server is None:
        return
    if isinstance(server, LoopbackThreadingHTTPServer):
        server.shutdown_and_close()
        return
    shut_evt = getattr(server, "_BaseServer__is_shut_down", None)
    if isinstance(shut_evt, threading.Event):
        with contextlib.suppress(Exception):
            server._BaseServer__shutdown_request = True
            shut_evt.wait(timeout=1.0)
    elif callable(getattr(server, "shutdown", None)):
        with contextlib.suppress(Exception):
            server.shutdown()
    for method_name in ("server_close", "close"):
        fn = getattr(server, method_name, None)
        if callable(fn):
            with contextlib.suppress(Exception):
                fn()
            break


class LoopbackJSONRequestHandler(BaseHTTPRequestHandler):
    """Quiet `BaseHTTPRequestHandler` with JSON response and loopback header guards."""

    def log_message(self, format: str, *args: Any) -> None:
        return

    def send_json(
        self, status: int, payload: Mapping[str, Any], extra_headers: Mapping[str, str] | None = None
    ) -> None:
        body = json.dumps(dict(payload)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def enforce_loopback_guard(self, **kwargs: Any) -> bool:
        req_path = kwargs.pop("path", getattr(self, "path", "/"))
        ok, code, reason = validate_loopback_headers(self.headers, path=req_path, **kwargs)
        if not ok:
            self.send_json(code, {"error": reason, "status": "error"})
        return ok


def make_aiohttp_loopback_middleware(
    *, allow_loopback_origin: bool = False,
    origin_validator: Callable[[str, str], tuple[bool, str]] | None = None,
    extra_allowed_hosts: Iterable[str] = (), check_sec_fetch_site: bool = False,
    allow_missing_host: bool = True,
) -> Any:
    """Create an `aiohttp` middleware enforcing `validate_loopback_headers` (lazy import)."""
    from aiohttp import web

    allowed_extra = tuple(extra_allowed_hosts)

    @web.middleware
    async def _loopback_middleware(request: Any, handler: Any) -> Any:
        ok, code, reason = validate_loopback_headers(
            request.headers, path=request.path, allow_missing_host=allow_missing_host,
            allow_loopback_origin=allow_loopback_origin, origin_validator=origin_validator,
            extra_allowed_hosts=allowed_extra, check_sec_fetch_site=check_sec_fetch_site,
        )
        if not ok:
            return web.json_response({"error": reason, "status": "error"}, status=code)
        return await handler(request)

    return _loopback_middleware


def make_aiohttp_health_handler(
    service: str, *, status: str = "ok", extra_fn: Callable[[Any], Mapping[str, Any]] | None = None
) -> Any:
    """Create an `aiohttp` `/health` route handler (lazy import)."""
    from aiohttp import web

    async def _health_handler(request: Any) -> Any:
        extra = dict(extra_fn(request)) if extra_fn is not None else {}
        eff_status = str(extra.pop("status", status))
        eff_service = str(extra.pop("service", service))
        return web.json_response(build_health_payload(eff_service, status=eff_status, **extra))

    return _health_handler
