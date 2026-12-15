"""Core zero-overhead primitives for Whole Body Compute."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._lazy_regex import LazyPattern, lazy_compile
    from .env import (
        wbc_bool_env,
        wbc_data_dir,
        wbc_env,
        wbc_float_env,
        wbc_int_env,
        wbc_is_headless,
        wbc_is_mock_audio,
        wbc_is_testing,
        wbc_path_env,
        wbc_str_env,
    )
    from .local_http import (
        LOOPBACK_HOSTS,
        LoopbackJSONRequestHandler,
        LoopbackThreadingHTTPServer,
        build_health_payload,
        close_http_server,
        extract_host_only,
        is_loopback_host,
        is_loopback_origin,
        make_aiohttp_health_handler,
        make_aiohttp_loopback_middleware,
        validate_loopback_headers,
    )
    from .port_registry import (
        DEFAULT_SERVICE_PORTS,
        SERVICE_PORT_ENV_VARS,
        cap_log_file_inplace,
        record_service_port,
        resolve_service_port,
        resolve_service_url,
        select_or_step_bind_port,
    )
    from .sqlite_db import ManagedSQLiteConnection, connect_sqlite, sqlite_session

_LAZY_EXPORTS: dict[str, str] = {
    "DEFAULT_SERVICE_PORTS": ".port_registry", "LOOPBACK_HOSTS": ".local_http",
    "LazyPattern": "._lazy_regex", "LoopbackJSONRequestHandler": ".local_http",
    "LoopbackThreadingHTTPServer": ".local_http", "ManagedSQLiteConnection": ".sqlite_db",
    "SERVICE_PORT_ENV_VARS": ".port_registry", "build_health_payload": ".local_http",
    "cap_log_file_inplace": ".port_registry", "close_http_server": ".local_http",
    "connect_sqlite": ".sqlite_db", "extract_host_only": ".local_http",
    "is_loopback_host": ".local_http", "is_loopback_origin": ".local_http",
    "lazy_compile": "._lazy_regex", "make_aiohttp_health_handler": ".local_http",
    "make_aiohttp_loopback_middleware": ".local_http", "record_service_port": ".port_registry",
    "resolve_service_port": ".port_registry", "resolve_service_url": ".port_registry",
    "select_or_step_bind_port": ".port_registry", "sqlite_session": ".sqlite_db",
    "validate_loopback_headers": ".local_http", "wbc_bool_env": ".env",
    "wbc_data_dir": ".env", "wbc_env": ".env", "wbc_float_env": ".env",
    "wbc_int_env": ".env", "wbc_is_headless": ".env", "wbc_is_mock_audio": ".env",
    "wbc_is_testing": ".env", "wbc_path_env": ".env", "wbc_str_env": ".env",
}

__all__ = [
    "DEFAULT_SERVICE_PORTS",
    "LOOPBACK_HOSTS",
    "SERVICE_PORT_ENV_VARS",
    "LazyPattern",
    "LoopbackJSONRequestHandler",
    "LoopbackThreadingHTTPServer",
    "ManagedSQLiteConnection",
    "build_health_payload",
    "cap_log_file_inplace",
    "close_http_server",
    "connect_sqlite",
    "extract_host_only",
    "is_loopback_host",
    "is_loopback_origin",
    "lazy_compile",
    "make_aiohttp_health_handler",
    "make_aiohttp_loopback_middleware",
    "record_service_port",
    "resolve_service_port",
    "resolve_service_url",
    "select_or_step_bind_port",
    "sqlite_session",
    "validate_loopback_headers",
    "wbc_bool_env",
    "wbc_data_dir",
    "wbc_env",
    "wbc_float_env",
    "wbc_int_env",
    "wbc_is_headless",
    "wbc_is_mock_audio",
    "wbc_is_testing",
    "wbc_path_env",
    "wbc_str_env",
]


def __getattr__(name: str) -> Any:
    mod_rel = _LAZY_EXPORTS.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(mod_rel, __name__), name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
