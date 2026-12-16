"""
VoiceFi Recon Scout Engine & Sovereign Airlock (Phase 1).
Pre-digests massive files, logs, and stack traces on-device using Local Metal
Daemons (:9380 gemma4-26b, :9379 voicefi-coder-mlx), Ollama, LiteRT, or
sub-5ms deterministic AST/trace slicing when thermally throttled.
"""

from __future__ import annotations

import importlib
from typing import Any

_MODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "whole_body_compute.local.scout.models_and_budget": (
        "CIRCUIT_BREAKER_TTL",
        "CODE_EXTENSIONS",
        "DEFAULT_SCOUT_INSTRUCTIONS",
        "LOG_EXTENSIONS",
        "SCOUT_BUDGET_CHARS",
        "SCOUT_MIN_BUDGET_CHARS",
        "ScoutResult",
        "_BACKEND_ERROR_PREFIXES",
        "_BROAD_DEFAULT_QUERIES",
        "_CIRCUIT_BREAKER_FILE",
        "_CIRCUIT_BREAKER_LOCK",
        "_DAEMON_CIRCUIT_BREAKER",
        "_DEFAULT_SCOUT_QUERY_SCOPES",
        "_LOG_AIRLOCK_ERROR_QUERY_RE",
        "_METAL_9379_ALIASES",
        "_METAL_9380_ALIASES",
        "_PREWARM_LOCK",
        "_SCOUT_PROSE_LOG_CTX",
        "_TARGETED_QUERY_PHRASE_RE",
        "_TARGETED_SYMBOL_RE",
        "_build_scout_cache_key",
        "_clear_daemon_circuit_breaker",
        "_connect_scout_db",
        "_ensure_scout_digest_cache_schema",
        "_expand_circuit_keys",
        "_is_backend_error_response",
        "_is_daemon_circuit_open",
        "_normalize_scout_query_scope",
        "_resolve_circuit_breaker_file",
        "_trip_daemon_circuit_breaker",
        "default_supervisor",
        "estimate_tokens",
        "get_fresh_file_digest",
        "logger",
        "reset_daemon_circuit_breaker",
        "resolve_scout_budget",
    ),
    "whole_body_compute.local.scout.docker_and_slices": (
        "_fetch_docker_target_via_exec",
        "scout_slices",
        "speculative_prescout",
    ),
    "whole_body_compute.local.scout.localize_and_logs": (
        "_LOG_ERROR_LINE_RE",
        "_LOG_LEVEL_RE",
        "_normalize_error_signature",
        "_truncate_sample",
        "build_jsonl_digest",
        "scout_json_log",
        "scout_localize",
    ),
    "whole_body_compute.local.scout.backends": (
        "prewarm_scout",
    ),
    "whole_body_compute.local.scout.engine": (
        "ReconScout",
    ),
    "whole_body_compute.local.scout.cli": (
        "main",
    ),
}

_LAZY_ATTR_MAP: dict[str, str] = {
    sym: mod for mod, syms in _MODULE_EXPORTS.items() for sym in syms
}

_STDLIB_LAZY_MODULES = frozenset({
    "ast", "asyncio", "contextvars", "inspect", "json", "logging",
    "os", "re", "shutil", "sqlite3", "subprocess", "sys", "tempfile",
    "threading", "time", "urllib",
})

__all__ = tuple(sorted(_LAZY_ATTR_MAP))


def __getattr__(name: str) -> Any:
    if name in _LAZY_ATTR_MAP:
        mod = importlib.import_module(_LAZY_ATTR_MAP[name])
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _STDLIB_LAZY_MODULES:
        mod = importlib.import_module(name)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))
