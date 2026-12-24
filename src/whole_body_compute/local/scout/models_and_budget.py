# ruff: noqa: BLE001, S110
"""
Data models, budget resolution, circuit breaker, and digest cache for ReconScout.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from whole_body_compute.core.sqlite_db import connect_sqlite
from whole_body_compute.local.supervisor import (
    HardwareTelemetry,
    ThermalSupervisor,
    default_supervisor,  # noqa: F401
)

logger = logging.getLogger("whole_body_compute.local.scout")
_PREWARM_LOCK = threading.Lock()

# Ensure ThermalSupervisor.check_health().should_throttle contract is always available
if not hasattr(HardwareTelemetry, "should_throttle"):
    HardwareTelemetry.should_throttle = property(lambda self: not self.is_safe)  # type: ignore[attr-defined]

if not hasattr(ThermalSupervisor, "check_health"):
    ThermalSupervisor.check_health = ThermalSupervisor.get_telemetry  # type: ignore[attr-defined]


def _pkg_attr(name: str, default: Any) -> Any:
    """Resolve an attribute through the `whole_body_compute.local.scout` package if loaded.

    Preserves `unittest.mock.patch("whole_body_compute.local.scout.<name>")` and
    `monkeypatch.setattr(scout_mod, "<name>", ...)` across split submodules.
    """
    pkg = sys.modules.get("whole_body_compute.local.scout")
    if pkg is not None and name in pkg.__dict__:
        return pkg.__dict__[name]
    return default


@dataclass
class ScoutResult:
    target: str
    query: str
    findings: str
    input_tokens_est: int
    output_tokens: int
    tokens_saved: int
    savings_pct: float
    duration_seconds: float
    model_name: str
    is_local: bool
    read_latency_ms: float = 0.0
    ingress_mode: str = "unified_ram"
    error: str | None = None
    budget: str = "auto"
    max_chars: int = 16_000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    """Rough estimation of token count (~4 characters per token)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


SCOUT_BUDGET_CHARS: dict[str, int] = {
    "compact": 3_200,   # ~800 tokens
    "standard": 8_000,  # ~2,000 tokens
    "deep": 16_000,     # ~4,000 tokens
}
SCOUT_MIN_BUDGET_CHARS: int = 400

_BROAD_DEFAULT_QUERIES = frozenset(
    {
        "",
        "summarize key structure and findings",
        "analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        "extract key functions and classes",
        "list functions and classes",
        "outline",
        "skeleton",
        "overview",
        "architecture",
    }
)

_TARGETED_QUERY_PHRASE_RE = re.compile(
    r"\b(?:where\s+is|how\s+does|what\s+does|find|line|lines|signature|return|returns|"
    r"locate|definition\s+of|implementation\s+of|who\s+calls|callers?\s+of|callees?\s+of|"
    r"def\s+\w+|class\s+\w+)\b",
    re.IGNORECASE,
)
_TARGETED_SYMBOL_RE = re.compile(
    r"(?:\b_?[a-z][a-z0-9]*_[a-z0-9_]+\b"          # snake_case / _private_fn
    r"|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b"        # CamelCase
    r"|\b[A-Za-z_][A-Za-z0-9_]*\(\)"               # foo()
    r"|`[A-Za-z_][A-Za-z0-9_.]*`)"                 # `symbol`
)

DEFAULT_SCOUT_INSTRUCTIONS = (
    "You are the VoiceFi Recon Scout. You run on-device to pre-digest raw files, logs, and code.\n"
    "Your mission is to find the exact root cause, key symbols, or answers requested.\n"
    "Be extremely concise, technical, and precise. Avoid fluff. Include relevant line numbers and code snippets."
)

CODE_EXTENSIONS = {
    ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".sh",
    ".bash", ".zsh", ".yaml", ".yml", ".rs", ".go", ".swift",
}
LOG_EXTENSIONS = {".log", ".err", ".out", ".jsonl", ".trace"}

_STRUCTURED_CODE_EXTS = {
    ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
    ".c", ".cpp", ".h", ".hpp", ".java", ".kt", ".swift",
    ".json", ".yaml", ".yml", ".toml", ".sql", ".sh",
}

_DEFAULT_STRUCTURAL_QUERIES = frozenset(
    {
        "",
        "summarize key structure and findings",
        "analyze this file, identify any errors or anomalies, and extract key functions/logic.",
        "extract key functions and classes",
        "list functions and classes",
        "outline",
        "skeleton",
    }
)


def resolve_scout_budget(
    target: str | Path | None,
    query: str = "",
    budget: str = "auto",
    max_tokens: int | None = None,
    slices: list[str] | None = None,
) -> tuple[str, int]:
    """Resolve query-adaptive output budget into `(resolved_budget, max_chars)`.

    - Explicit `max_tokens > 0` sets `max_chars = max(400, max_tokens * 4)`.
    - Explicit `budget` in `{"compact", "standard", "deep"}` maps to 3,200 / 8,000 / 16,000 chars.
    - `budget == "auto"` selects:
      * `compact` (3,200 chars / ~800 tok) for `--slice` or targeted single-file queries
      * `deep` (16,000 chars / ~4,000 tok) for directory / multi-file targets
      * `standard` (8,000 chars / ~2,000 tok) for broad single-file summaries
    """
    mode = (budget or "auto").strip().lower()
    if mode not in ("auto", "compact", "standard", "deep"):
        mode = "auto"

    if mode in SCOUT_BUDGET_CHARS:
        resolved_mode = mode
    else:
        is_dir = False
        if target is not None and str(target).strip():
            try:
                is_dir = Path(os.path.expanduser(str(target))).is_dir()
            except OSError:
                is_dir = False

        if slices:
            resolved_mode = "compact"
        elif is_dir:
            resolved_mode = "deep"
        else:
            q_stripped = (query or "").strip()
            q_low = q_stripped.lower()
            if q_low in _BROAD_DEFAULT_QUERIES:
                resolved_mode = "standard"
            elif _TARGETED_QUERY_PHRASE_RE.search(q_stripped) or _TARGETED_SYMBOL_RE.search(q_stripped):
                resolved_mode = "compact"
            else:
                resolved_mode = "standard"

    if max_tokens is not None and int(max_tokens) > 0:
        max_chars = max(SCOUT_MIN_BUDGET_CHARS, int(max_tokens) * 4)
        if mode == "auto":
            if max_chars <= SCOUT_BUDGET_CHARS["compact"]:
                resolved_mode = "compact"
            elif max_chars <= SCOUT_BUDGET_CHARS["standard"]:
                resolved_mode = "standard"
            else:
                resolved_mode = "deep"
        return resolved_mode, max_chars

    return resolved_mode, SCOUT_BUDGET_CHARS[resolved_mode]


def _resolve_circuit_breaker_file() -> Path:
    run_dir = Path.home() / ".whole_body_compute" / "run"
    try:
        run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(run_dir, 0o700)
    except OSError:
        pass
    return run_dir / "wbc_metal_circuit_breaker.json"


_DAEMON_CIRCUIT_BREAKER: dict[str, float] = {}
_CIRCUIT_BREAKER_FILE = _resolve_circuit_breaker_file()
_CIRCUIT_BREAKER_LOCK = threading.Lock()
CIRCUIT_BREAKER_TTL: float = 60.0


def reset_daemon_circuit_breaker() -> None:
    """Reset the daemon circuit breaker state in memory and on disk (for tests). # [direct-edit]"""
    with _CIRCUIT_BREAKER_LOCK:
        _DAEMON_CIRCUIT_BREAKER.clear()
        try:
            if _CIRCUIT_BREAKER_FILE.exists():
                _CIRCUIT_BREAKER_FILE.unlink(missing_ok=True)
        except OSError:
            pass


_METAL_9379_ALIASES = frozenset({"body-coder-mlx", "voicefi-coder-mlx"})
_METAL_9380_ALIASES = frozenset({"gemma4-26b", "localbench-specialist-router"})
_SCOUT_PROSE_LOG_CTX: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "_SCOUT_PROSE_LOG_CTX", default=None
)

_BACKEND_ERROR_PREFIXES = (
    "error generating from ",
    "invalid_argument:",
    "resource_exhausted:",
    "deadline_exceeded:",
    "failed_precondition:",
)


def _is_backend_error_response(text: str | None) -> bool:
    """Detect LiteRT / local-server error strings returned inside HTTP 200 message content."""
    if not isinstance(text, str):
        return False
    cleaned = text.strip()
    if not cleaned:
        return False
    head = cleaned[:260].lower()
    if any(head.startswith(prefix) for prefix in _BACKEND_ERROR_PREFIXES):
        return True
    return "exceeding the maximum number of tokens allowed" in head and "invalid_argument" in head


def _expand_circuit_keys(model_id: str) -> tuple[str, ...]:
    if model_id in _METAL_9379_ALIASES:
        return ("body-coder-mlx", "voicefi-coder-mlx")
    if model_id in _METAL_9380_ALIASES:
        return ("gemma4-26b", "localbench-specialist-router")
    return (model_id,)


def _is_daemon_circuit_open(model_id: str) -> bool:
    """Return True if daemon tripped circuit breaker within the last 60 seconds."""
    now = time.time()
    keys = _expand_circuit_keys(model_id)
    with _CIRCUIT_BREAKER_LOCK:
        for k in keys:
            ts = _DAEMON_CIRCUIT_BREAKER.get(k)
            if ts and (now - ts) < CIRCUIT_BREAKER_TTL:
                return True
        try:
            if _CIRCUIT_BREAKER_FILE.is_file():
                data = json.loads(_CIRCUIT_BREAKER_FILE.read_text(encoding="utf-8"))
                for k in keys:
                    disk_ts = float(data.get(k, 0.0))
                    if (now - disk_ts) < CIRCUIT_BREAKER_TTL:
                        _DAEMON_CIRCUIT_BREAKER[k] = disk_ts
                        return True
        except Exception:
            pass
    return False


def _trip_daemon_circuit_breaker(model_id: str) -> None:
    """Trip circuit breaker for model_id for 60 seconds with atomic disk persistence."""
    now = time.time()
    keys = _expand_circuit_keys(model_id)
    with _CIRCUIT_BREAKER_LOCK:
        for k in keys:
            _DAEMON_CIRCUIT_BREAKER[k] = now
        try:
            data = {}
            if _CIRCUIT_BREAKER_FILE.is_file():
                try:
                    data = json.loads(_CIRCUIT_BREAKER_FILE.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
            for k in keys:
                data[k] = now
            _tmp = Path(f"/tmp/wbc_cb_{os.getpid()}_{time.time_ns()}.tmp")
            _tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(str(_tmp), str(_CIRCUIT_BREAKER_FILE))
        except Exception:
            pass


def _clear_daemon_circuit_breaker(model_id: str) -> None:
    """Clear tripped circuit breaker on successful response with atomic disk persistence."""
    keys = _expand_circuit_keys(model_id)
    with _CIRCUIT_BREAKER_LOCK:
        for k in keys:
            _DAEMON_CIRCUIT_BREAKER.pop(k, None)
        try:
            if _CIRCUIT_BREAKER_FILE.is_file():
                try:
                    data = json.loads(_CIRCUIT_BREAKER_FILE.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
                changed = False
                for k in keys:
                    if k in data:
                        del data[k]
                        changed = True
                if changed:
                    _tmp = Path(f"/tmp/wbc_cb_{os.getpid()}_{time.time_ns()}.tmp")
                    _tmp.write_text(json.dumps(data), encoding="utf-8")
                    os.replace(str(_tmp), str(_CIRCUIT_BREAKER_FILE))
        except Exception:
            pass


def _connect_scout_db(db_path: Path, timeout: float = 10.0) -> sqlite3.Connection:
    """Connect to SQLite with WAL mode and robust busy timeout for concurrent dogpiling."""
    return connect_sqlite(db_path, busy_timeout_ms=max(1, int(timeout * 1000)))


_DEFAULT_SCOUT_QUERY_SCOPES = frozenset({
    "",
    "default",
    "::default",
    "summarize key structure and findings",
    "analyze this file, identify any errors or anomalies, and extract key functions/logic.",
})


def _normalize_scout_query_scope(query: str | None = None) -> str:
    """Normalize a scout query into a stable `query_scope` token (`'default'` for generic queries)."""
    norm = (query or "").strip().lower()
    if norm in _DEFAULT_SCOUT_QUERY_SCOPES:
        return "default"
    return norm


_LOG_AIRLOCK_ERROR_QUERY_RE = re.compile(
    r"\b(error|errors|exception|traceback|crash|fail|failed|failure|incident|bug|stack)\b",
    re.IGNORECASE,
)


_SCOUT_DIGEST_FORMAT_VERSION = "v2"


def _build_scout_cache_key(
    raw_content: str,
    query: str,
    resolved_budget: str,
    resolved_max_chars: int,
) -> str:
    """Build the canonical SHA-256 cache key for `scout_digest_cache`."""
    import hashlib

    norm_query = re.sub(r"\s+", " ", str(query or "").strip().lower()).rstrip("?!.,;:")
    return hashlib.sha256(
        f"{_SCOUT_DIGEST_FORMAT_VERSION}\0{raw_content}\0{norm_query}\0{resolved_budget}\0{resolved_max_chars}".encode(
            "utf-8", errors="replace"
        )
    ).hexdigest()


def _ensure_scout_digest_cache_schema(conn: sqlite3.Connection) -> None:
    """Idempotently ensure `scout_digest_cache` has v2 path+mtime+size+query_scope columns & index."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scout_digest_cache (
            cache_key TEXT PRIMARY KEY,
            findings TEXT NOT NULL,
            model_name TEXT NOT NULL,
            input_tokens_est INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            tokens_saved INTEGER NOT NULL,
            savings_pct REAL NOT NULL,
            is_local INTEGER NOT NULL,
            updated_at REAL NOT NULL,
            target_path TEXT,
            file_mtime_ns INTEGER,
            file_size INTEGER,
            query_scope TEXT
        );
        """
    )
    cols = {row[1] for row in conn.execute("PRAGMA table_info(scout_digest_cache);").fetchall()}
    for col_name, col_def in (
        ("target_path", "target_path TEXT"),
        ("file_mtime_ns", "file_mtime_ns INTEGER"),
        ("file_size", "file_size INTEGER"),
        ("query_scope", "query_scope TEXT"),
        ("format_version", "format_version TEXT"),
    ):
        if col_name not in cols:
            conn.execute(f"ALTER TABLE scout_digest_cache ADD COLUMN {col_def};")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_scout_path_mtime_size "
        "ON scout_digest_cache(target_path, file_mtime_ns, file_size, query_scope);"
    )


def get_fresh_file_digest(
    file_path: str | Path,
    query_scope: str = "default",
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """
    Zero-read path+mtime+size lookup into `scout_digest_cache` (<0.5ms).

    Calls `os.path.realpath()` and `os.stat()` ONLY (0 bytes read from `file_path`).
    Returns the freshest matching digest dict or `None` on miss/error.
    """
    try:
        real_path = os.path.realpath(os.path.expanduser(str(file_path)))
        st = os.stat(real_path)
    except OSError:
        return None

    norm_scope = _normalize_scout_query_scope(query_scope)
    try:
        if db_path is not None:
            db_p = Path(os.path.expanduser(str(db_path)))
        else:
            from whole_body_compute.shield import get_default_shield_db_path

            db_p = get_default_shield_db_path()
        if not db_p.is_file() or db_p.stat().st_size <= 0:
            return None
        with connect_sqlite(db_p, readonly=True, busy_timeout_ms=500) as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(scout_digest_cache);").fetchall()}
            if "format_version" not in cols:
                return None
            row = conn.execute(
                """
                SELECT cache_key, findings, model_name, input_tokens_est, output_tokens,
                       tokens_saved, target_path, file_mtime_ns, file_size, query_scope, updated_at
                FROM scout_digest_cache
                WHERE target_path = ? AND file_mtime_ns = ? AND file_size = ? AND query_scope = ?
                  AND format_version = ?
                ORDER BY updated_at DESC LIMIT 1;
                """,
                (real_path, int(st.st_mtime_ns), int(st.st_size), norm_scope, _SCOUT_DIGEST_FORMAT_VERSION),
            ).fetchone()
            if not row:
                return None
            findings = str(row[1])
            if _is_backend_error_response(findings):
                return None
            return {
                "cache_key": str(row[0]),
                "findings": findings,
                "model_name": str(row[2]),
                "input_tokens_est": int(row[3]),
                "output_tokens": int(row[4]),
                "tokens_saved": int(row[5]),
                "target_path": str(row[6]),
                "file_mtime_ns": int(row[7]),
                "file_size": int(row[8]),
                "query_scope": str(row[9]),
                "updated_at": float(row[10]),
            }
    except Exception as exc:
        logger.debug("get_fresh_file_digest failed: %s", exc)
        return None


def make_savings_result(
    *,
    target: str,
    query: str,
    findings: str,
    input_tokens: int,
    start_time: float,
    model_name: str,
    is_local: bool,
    read_latency_ms: float,
    ingress_mode: str,
    duration_ndigits: int = 4,
    zero_savings: bool = False,
) -> ScoutResult:
    out_tok = estimate_tokens(findings)
    saved = max(0, input_tokens - out_tok)
    pct = 0.0 if zero_savings else round((saved / max(1, input_tokens)) * 100, 1)
    return ScoutResult(
        target=target,
        query=query,
        findings=findings,
        input_tokens_est=input_tokens,
        output_tokens=out_tok,
        tokens_saved=saved,
        savings_pct=pct,
        duration_seconds=round(time.perf_counter() - start_time, duration_ndigits),
        model_name=model_name,
        is_local=is_local,
        read_latency_ms=read_latency_ms,
        ingress_mode=ingress_mode,
    )


def lookup_warm_digest_cache(
    mem_cache: dict[str, dict[str, Any]],
    *,
    raw_content: str,
    target_path: str | Path,
    query: str,
    cache_key: str,
    def_cache_key: str,
    skip_jsonl_log_airlock: bool,
    is_log_or_trace: bool,
    read_latency_ms: float,
    start_time: float,
) -> ScoutResult | None:
    from whole_body_compute.shield import get_default_shield_db_path

    cached_entry = mem_cache.get(cache_key) or mem_cache.get(def_cache_key)
    if cached_entry is None:
        try:
            db_p = get_default_shield_db_path()
            if db_p.is_file() and db_p.stat().st_size > 0:
                with connect_sqlite(db_p, readonly=True, busy_timeout_ms=1000) as conn:
                    row = conn.execute(
                        """
                        SELECT findings, model_name, input_tokens_est, output_tokens, tokens_saved, savings_pct, is_local
                        FROM scout_digest_cache
                        WHERE cache_key = ? OR cache_key = ?
                        ORDER BY (cache_key = ?) DESC LIMIT 1;
                        """,
                        (cache_key, def_cache_key, cache_key),
                    ).fetchone()
                    if row:
                        cached_entry = {
                            "findings": str(row[0]),
                            "model_name": str(row[1]),
                            "input_tokens_est": int(row[2]),
                            "output_tokens": int(row[3]),
                            "tokens_saved": int(row[4]),
                            "savings_pct": float(row[5]),
                            "is_local": bool(row[6]),
                        }
                        mem_cache[cache_key] = cached_entry
                        mem_cache[def_cache_key] = cached_entry
        except Exception as exc:
            logger.debug("warm cache db lookup skipped: %s", exc)

    if cached_entry is not None and _is_backend_error_response(cached_entry.get("findings")):
        cached_entry = None
        mem_cache.pop(cache_key, None)
        mem_cache.pop(def_cache_key, None)

    if (
        cached_entry is not None
        and skip_jsonl_log_airlock
        and "deterministic-log-airlock" in str(cached_entry.get("model_name", ""))
    ):
        cached_entry = None

    if cached_entry is not None and (
        not (raw_content.strip() and is_log_or_trace)
        or "deterministic-log-airlock" in str(cached_entry.get("model_name", ""))
    ):
        base_m = str(cached_entry["model_name"]).replace(" [warm-cache]", "")
        return ScoutResult(
            target=str(target_path),
            query=query,
            findings=cached_entry["findings"],
            input_tokens_est=cached_entry["input_tokens_est"],
            output_tokens=cached_entry["output_tokens"],
            tokens_saved=cached_entry["tokens_saved"],
            savings_pct=cached_entry["savings_pct"],
            duration_seconds=round(time.perf_counter() - start_time, 4),
            model_name=f"{base_m} [warm-cache]",
            is_local=cached_entry["is_local"],
            read_latency_ms=read_latency_ms,
            ingress_mode="warm_digest_cache",
        )
    return None


def store_warm_digest_cache(
    mem_cache: dict[str, dict[str, Any]],
    result: ScoutResult,
    *,
    target_path: str | Path,
    query: str,
    cache_key: str,
    def_cache_key: str,
) -> None:
    if result.error is not None or not result.findings or _is_backend_error_response(result.findings):
        return
    entry = {
        "findings": result.findings,
        "model_name": result.model_name,
        "input_tokens_est": result.input_tokens_est,
        "output_tokens": result.output_tokens,
        "tokens_saved": result.tokens_saved,
        "savings_pct": result.savings_pct,
        "is_local": result.is_local,
    }
    mem_cache[cache_key] = entry
    mem_cache[def_cache_key] = entry
    try:
        from whole_body_compute.shield import get_default_shield_db_path

        db_p = get_default_shield_db_path()
        resolved_file_path: str | None = None
        file_mtime_ns: int | None = None
        file_size_bytes: int | None = None
        try:
            real_p = os.path.realpath(os.path.expanduser(str(target_path)))
            if os.path.isfile(real_p):
                st = os.stat(real_p)
                resolved_file_path = real_p
                file_mtime_ns = int(st.st_mtime_ns)
                file_size_bytes = int(st.st_size)
        except OSError:
            pass
        norm_q_scope = _normalize_scout_query_scope(query)
        with _connect_scout_db(db_p, timeout=5.0) as conn:
            _ensure_scout_digest_cache_schema(conn)
            now_ts = time.time()
            for ck, q_scope in ((cache_key, norm_q_scope), (def_cache_key, "default")):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO scout_digest_cache (
                        cache_key, findings, model_name, input_tokens_est,
                        output_tokens, tokens_saved, savings_pct, is_local, updated_at,
                        target_path, file_mtime_ns, file_size, query_scope, format_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        ck, result.findings, result.model_name,
                        int(result.input_tokens_est), int(result.output_tokens),
                        int(result.tokens_saved), float(result.savings_pct),
                        1 if result.is_local else 0, now_ts,
                        resolved_file_path, file_mtime_ns, file_size_bytes, q_scope,
                        _SCOUT_DIGEST_FORMAT_VERSION,
                    ),
                )
            conn.commit()
    except Exception as exc:
        logger.debug("warm cache db store skipped: %s", exc)
